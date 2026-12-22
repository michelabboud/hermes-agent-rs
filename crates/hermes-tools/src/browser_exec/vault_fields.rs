//! Page-bound credential fill over the shared CDP session (Plan 08 G2e).
//!
//! Upstream contract: Python `tools/browser_vault_tool.py`
//! (`_bound_page_origin`, `_pinned_page_session`, `_fill_bound_page`,
//! `_js_write`, `_read_back`, `_confirm_payment_fill`) plus
//! `agent/vault_login_classifier.py` (`build_inspection_js`,
//! `classify_login_control`, `classify_checkout_control`,
//! `select_password_fill`, `select_checkout_fills`, `build_fill_js`,
//! `build_fill_verify_js`, `build_focus_js`, `build_unstamp_js`).
//! The classifier does not exist in the Rust tree, so a minimal port
//! of its scoring/exclusion rules and JS templates lives here.
//!
//! Security shape, mirroring upstream:
//!
//! * The page is selected on the current authenticated browser
//!   session and bound to target + CDP session + main frame +
//!   document generation + normalized origin before anything
//!   resolves. Origin must be in the item's stored allowlist
//!   (exact match, never inferred by domain).
//! * No credential resolution happens when any binding check
//!   fails, when the user-takeover fence reports a human holding
//!   the browser, or (for payments) before fresh human consent
//!   on the checked origin. The fence is rechecked before resolve
//!   and again before every write, because a takeover can land
//!   during a human-length prompt.
//! * Inspection stamps only visible, eligible controls under a
//!   random per-operation nonce; fill/verify scripts address only
//!   the classified target controls by that stamp, re-assert the
//!   origin inside the same script and document, and write through
//!   native setters with `input`/`change` events. Only the login
//!   identifier may use the pinned trusted-typing path
//!   (focus-asserted `Input.insertText` on the bound session);
//!   passwords, card numbers, CVC and codes never travel by
//!   simulated keystroke. Nothing ever clicks submit.
//! * Secrets ride only the driver's private, no-log CDP channel:
//!   driver errors are fixed generic text, result payloads carry
//!   counts/kind/origin/token names only, read-back compares
//!   values in-page and returns booleans/counts, and every exit
//!   path removes only this operation's stamps.
//!
//! `enter_code` (Plan 08 G2f) shares the same binding and
//! write/verify path: it selects a single OTP input or the
//! segmented set before resolving anything, then mints from the
//! stored seed, takes the manager's current code, or asks through
//! the masked prompt, pins again, and writes count-only. Codes
//! never travel by simulated keystroke and nothing submits.
//!
//! The `turn_factory` wiring lane binds [`BoundVaultFill`] into
//! `BrowserExecConfig::vault_fill` via [`BoundVaultFill::from_config`];
//! until that lane lands the fill is exercised by this module's
//! tests only, hence the module-level dead-code allowance.

#![allow(dead_code)]

use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use hermes_browser::{CdpSession, CredentialVaultError, VaultItemMeta, VaultKind, VaultSecret};
use secrecy::{ExposeSecret, SecretString};
use serde_json::{Value, json};
use tokio::time::Instant;

use super::vault::{
    CodeRequest, VaultBackend, VaultEnterCodeRequest, VaultFill, VaultFillRequest, VaultPrompt,
    VaultPromptReply, VaultTarget,
};

/// Stamp attribute prefix (upstream `INSPECTION_STAMP_ATTR`).
pub const INSPECTION_STAMP_ATTR: &str = "data-hermes-vault-slot";
/// Cap on any error string leaving this module (upstream `[:200]`).
const ERROR_MAX_CHARS: usize = 200;
/// Read-back polling (upstream `_FILL_VERIFY_*`): poll every 10ms,
/// give up at 500ms, and trust a value only once every field held
/// it for a continuous 200ms window.
const VERIFY_INTERVAL: Duration = Duration::from_millis(10);
const VERIFY_CEILING: Duration = Duration::from_millis(500);
const VERIFY_STABLE: Duration = Duration::from_millis(200);
/// Page targets scanned when selecting a bound page (bounded work
/// on an untrusted tab list).
const MAX_PAGE_TARGETS: usize = 32;

// ---------------------------------------------------------------------------
// Control descriptors + classification (minimal classifier port)
// ---------------------------------------------------------------------------

/// One visible input control as inspected in the page (upstream
/// `LoginControl`). Field names mirror the inspection script's JSON.
#[derive(Debug, Clone, PartialEq)]
pub struct LoginControl {
    pub autocomplete: String,
    pub form_index: Option<usize>,
    pub index: usize,
    pub label: String,
    pub name: String,
    pub input_type: String,
    pub max_length: Option<usize>,
}

impl LoginControl {
    /// Parse one inspection row; `None` for a malformed row (the
    /// caller skips it, never guesses at its shape).
    pub fn from_value(raw: &Value) -> Option<Self> {
        let obj = raw.as_object()?;
        let text = |key: &str| {
            obj.get(key)
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned()
        };
        let form_index = obj
            .get("formIndex")
            .and_then(Value::as_u64)
            .map(|v| v as usize);
        Some(Self {
            autocomplete: text("autocomplete"),
            form_index,
            index: obj.get("index").and_then(Value::as_u64).unwrap_or(0) as usize,
            label: text("label"),
            name: text("name"),
            input_type: text("type"),
            max_length: obj
                .get("maxLength")
                .and_then(Value::as_u64)
                .map(|v| v as usize),
        })
    }
}

/// A control plus its classification score/token (upstream
/// `ClassifiedLoginControl`).
#[derive(Debug, Clone)]
pub struct ClassifiedControl {
    pub control: LoginControl,
    pub score: i32,
    pub token: String,
}

/// Login autocomplete tokens in declaration-priority order.
const LOGIN_AUTOFILL_TOKENS: [&str; 4] = ["username", "email", "tel", "current-password"];
/// Payment autocomplete tokens (WHATWG) the checkout fill targets.
const PAYMENT_AUTOFILL_TOKENS: [&str; 6] = [
    "cc-number",
    "cc-name",
    "cc-exp",
    "cc-exp-month",
    "cc-exp-year",
    "cc-csc",
];
/// Address autocomplete tokens (WHATWG).
const ADDRESS_AUTOFILL_TOKENS: [&str; 7] = [
    "address-line1",
    "address-line2",
    "address-level2",
    "address-level1",
    "postal-code",
    "country-name",
    "country",
];

/// Normalize label/name text for heuristic matching (upstream
/// `_normalize_text`: NFKD, lowercase, non-alphanumerics to single
/// spaces). Accent folding covers the common Latin-1 ranges; rarer
/// decompositions degrade to a separator, which only costs a
/// heuristic match, never a wrong one (the autocomplete token and
/// input type checks run before any heuristic).
fn normalize_text(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    let mut last_space = true;
    for ch in value.chars() {
        let folded: Option<char> = match ch {
            'À'..='Å' | 'à'..='å' => Some('a'),
            'È'..='Ë' | 'è'..='ë' => Some('e'),
            'Ì'..='Ï' | 'ì'..='ï' => Some('i'),
            'Ò'..='Ö' | 'ò'..='ö' => Some('o'),
            'Ù'..='Ü' | 'ù'..='ü' => Some('u'),
            'Ý' | 'ý' | 'ÿ' => Some('y'),
            'Ñ' | 'ñ' => Some('n'),
            'Ç' | 'ç' => Some('c'),
            _ => None,
        };
        let mapped = folded.unwrap_or(ch);
        for low in mapped.to_lowercase() {
            if low.is_ascii_alphanumeric() {
                out.push(low);
                last_space = false;
            } else if !last_space {
                out.push(' ');
                last_space = true;
            }
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

fn tokens_of(normalized: &str) -> Vec<&str> {
    normalized.split(' ').filter(|t| !t.is_empty()).collect()
}

fn has_token(tokens: &[&str], want: &str) -> bool {
    tokens.contains(&want)
}

/// Whether `phrase` occurs as consecutive tokens.
fn has_phrase(tokens: &[&str], phrase: &[&str]) -> bool {
    !phrase.is_empty() && tokens.windows(phrase.len()).any(|window| window == phrase)
}

fn searchable(control: &LoginControl) -> String {
    normalize_text(&format!("{} {}", control.name, control.label))
}

/// Hard exclusions (upstream `is_excluded_login_control`):
/// `new-password` / `one-time-code` autocomplete tokens, or a
/// "(new|confirm|create|repeat) password" label/name.
pub fn is_excluded_login_control(control: &LoginControl) -> bool {
    let lower = control.autocomplete.to_lowercase();
    let autocomplete: Vec<&str> = lower.split_whitespace().collect();
    if autocomplete
        .iter()
        .any(|t| *t == "new-password" || *t == "one-time-code")
    {
        return true;
    }
    let text = searchable(control);
    let tokens = tokens_of(&text);
    tokens
        .windows(2)
        .any(|w| matches!(w[0], "new" | "confirm" | "create" | "repeat") && w[1] == "password")
}

/// Classify one control as a login target, or `None`. Scoring is
/// upstream's: declared login autocomplete token 100, password
/// type 90, email/tel type 85, label/name heuristics 70-75. A
/// declared login token outranks the exclusion label (upstream
/// checks exclusions after the token loop).
pub fn classify_login_control(control: &LoginControl) -> Option<ClassifiedControl> {
    let lower = control.autocomplete.to_lowercase();
    let autocomplete: Vec<&str> = lower.split_whitespace().collect();
    if autocomplete
        .iter()
        .any(|t| *t == "new-password" || *t == "one-time-code")
    {
        return None;
    }
    for token in LOGIN_AUTOFILL_TOKENS {
        if autocomplete.contains(&token) {
            return Some(ClassifiedControl {
                control: control.clone(),
                score: 100,
                token: token.to_owned(),
            });
        }
    }
    if is_excluded_login_control(control) {
        return None;
    }
    let text = searchable(control);
    let tokens = tokens_of(&text);
    let classified = |score: i32, token: &str| {
        Some(ClassifiedControl {
            control: control.clone(),
            score,
            token: token.to_owned(),
        })
    };
    match control.input_type.as_str() {
        "password" => classified(90, "current-password"),
        "email" => classified(85, "email"),
        "tel" => classified(85, "tel"),
        _ => {
            if has_token(&tokens, "email")
                || has_phrase(&tokens, &["e", "mail"])
                || has_phrase(&tokens, &["email", "address"])
            {
                classified(75, "email")
            } else if tokens
                .iter()
                .any(|t| matches!(*t, "phone" | "telephone" | "mobile"))
            {
                classified(75, "tel")
            } else if has_phrase(&tokens, &["user", "name"])
                || tokens.iter().any(|t| {
                    matches!(
                        *t,
                        "username" | "login" | "account" | "member" | "membership" | "mileageplus"
                    )
                })
            {
                classified(70, "username")
            } else {
                None
            }
        }
    }
}

/// Whether a control takes a one-time code (upstream
/// `classify_otp_controls` for a single control; G2f writes codes,
/// G2e only needs the exclusion for identifier selection).
pub fn is_otp_control(control: &LoginControl) -> bool {
    let lower = control.autocomplete.to_lowercase();
    let autocomplete: Vec<&str> = lower.split_whitespace().collect();
    if autocomplete.contains(&"one-time-code") {
        return true;
    }
    if !matches!(
        control.input_type.as_str(),
        "text" | "tel" | "number" | "password" | ""
    ) {
        return false;
    }
    let text = searchable(control);
    let tokens = tokens_of(&text);
    // Upstream `_RE_OTP`: "(one-time|verification|...) (code|pin|token)"
    // or a bare otp/totp/2fa/mfa/passcode/verification-code token.
    let lead = tokens.iter().any(|t| {
        matches!(
            *t,
            "one"
                | "verification"
                | "security"
                | "auth"
                | "authentication"
                | "authenticator"
                | "2fa"
                | "two"
                | "factor"
                | "mfa"
                | "totp"
                | "otp"
                | "passcode"
                | "sms"
        )
    });
    let tail = tokens
        .iter()
        .any(|t| matches!(*t, "code" | "pin" | "token"));
    (lead && tail)
        || tokens
            .iter()
            .any(|t| matches!(*t, "otp" | "totp" | "2fa" | "mfa" | "passcode"))
        || has_phrase(&tokens, &["verification", "code"])
}

/// Checkout heuristic rules in upstream order: token-phrase
/// predicates over the normalized name/label. First match wins,
/// exactly like the upstream regex tuple order (address-line2
/// before address-line1, combined cc-exp after month/year).
fn checkout_heuristic_token(tokens: &[&str]) -> Option<&'static str> {
    let any = |words: &[&str]| words.iter().any(|w| has_token(tokens, w));
    if has_phrase(tokens, &["card", "number"])
        || any(&["cardnumber", "ccnumber", "pan"])
        || has_phrase(tokens, &["cc", "num"])
    {
        return Some("cc-number");
    }
    if has_phrase(tokens, &["name", "on", "card"])
        || any(&["cardholder", "ccname"])
        || has_phrase(tokens, &["cc", "name"])
    {
        return Some("cc-name");
    }
    if any(&["cvc", "cvv", "csc"])
        || has_phrase(tokens, &["security", "code"])
        || has_phrase(tokens, &["card", "code"])
    {
        return Some("cc-csc");
    }
    if has_phrase(tokens, &["exp", "month"])
        || has_phrase(tokens, &["expiry", "month"])
        || has_phrase(tokens, &["expiration", "month"])
        || has_phrase(tokens, &["exp", "mm"])
        || has_token(tokens, "ccmonth")
    {
        return Some("cc-exp-month");
    }
    if has_phrase(tokens, &["exp", "year"])
        || has_phrase(tokens, &["expiry", "year"])
        || has_phrase(tokens, &["expiration", "year"])
        || has_phrase(tokens, &["exp", "yy"])
        || has_phrase(tokens, &["exp", "yyyy"])
        || has_token(tokens, "ccyear")
    {
        return Some("cc-exp-year");
    }
    if any(&["exp", "expiry", "expiration"])
        || has_phrase(tokens, &["mm", "yy"])
        || has_phrase(tokens, &["valid", "thru"])
    {
        return Some("cc-exp");
    }
    if has_phrase(tokens, &["address", "2"])
        || has_phrase(tokens, &["address", "line", "2"])
        || any(&["apt", "suite", "unit"])
    {
        return Some("address-line2");
    }
    if has_token(tokens, "address")
        || has_phrase(tokens, &["address", "line", "1"])
        || has_token(tokens, "street")
    {
        return Some("address-line1");
    }
    if any(&["city", "town", "locality"]) {
        return Some("address-level2");
    }
    if any(&["state", "province", "region", "county"]) {
        return Some("address-level1");
    }
    if any(&["zip", "postal", "postcode"]) {
        return Some("postal-code");
    }
    if has_token(tokens, "country") {
        return Some("country-name");
    }
    None
}

/// Classify one control as a payment/address target (autocomplete
/// exact match 100, heuristic 70); password/email inputs are never
/// checkout targets. `country` normalizes to `country-name`.
pub fn classify_checkout_control(control: &LoginControl) -> Option<ClassifiedControl> {
    let lower = control.autocomplete.to_lowercase();
    let autocomplete: Vec<&str> = lower.split_whitespace().collect();
    for token in PAYMENT_AUTOFILL_TOKENS
        .into_iter()
        .chain(ADDRESS_AUTOFILL_TOKENS)
    {
        if autocomplete.contains(&token) {
            return Some(ClassifiedControl {
                control: control.clone(),
                score: 100,
                token: if token == "country" {
                    "country-name".to_owned()
                } else {
                    token.to_owned()
                },
            });
        }
    }
    if matches!(control.input_type.as_str(), "password" | "email") {
        return None;
    }
    let text = searchable(control);
    let tokens = tokens_of(&text);
    checkout_heuristic_token(&tokens).map(|token| ClassifiedControl {
        control: control.clone(),
        score: 70,
        token: token.to_owned(),
    })
}

/// A selected target control before any secret value exists
/// (upstream's `{"index", "token"}` fill shape).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TargetSpec {
    pub index: usize,
    pub token: String,
}

/// The single best current-password target (highest score, DOM
/// order breaks ties), or `None` — upstream
/// `select_password_fill` without the value.
pub fn select_password_target(classified: &[ClassifiedControl]) -> Option<TargetSpec> {
    classified
        .iter()
        .filter(|c| c.token == "current-password")
        .min_by_key(|c| (-c.score, c.control.index))
        .map(|c| TargetSpec {
            index: c.control.index,
            token: c.token.clone(),
        })
}

/// Best control per checkout token for the tokens `kind` fills
/// (upstream `select_checkout_fills` target selection; values are
/// attached after resolution). A combined `cc-exp` target is kept
/// alongside month/year here and resolved at value time.
pub fn select_checkout_targets(
    classified: &[ClassifiedControl],
    kind: VaultKind,
) -> Vec<TargetSpec> {
    let wanted: &[&str] = match kind {
        VaultKind::Payment => &[
            "cc-number",
            "cc-name",
            "cc-exp",
            "cc-exp-month",
            "cc-exp-year",
            "cc-csc",
            "postal-code",
        ],
        VaultKind::Address => &[
            "address-line1",
            "address-line2",
            "address-level2",
            "address-level1",
            "postal-code",
            "country-name",
        ],
        VaultKind::Login => return Vec::new(),
    };
    let mut targets = Vec::new();
    for token in wanted {
        if let Some(best) = classified
            .iter()
            .filter(|c| c.token == *token)
            .min_by_key(|c| (-c.score, c.control.index))
        {
            targets.push(TargetSpec {
                index: best.control.index,
                token: (*token).to_owned(),
            });
        }
    }
    targets
}

/// The login identifier target (upstream `_identifier_fill`
/// selection): with a password anchor, only same-form candidates;
/// code boxes are excluded unless they declare a login token
/// (score 100); ties break by form match, score, DOM order. Falls
/// back to the single unclassified text box in the password's form.
fn identifier_target(
    classified: &[ClassifiedControl],
    raw_controls: &[LoginControl],
    password: Option<&TargetSpec>,
    identifier_type: Option<&str>,
) -> Option<TargetSpec> {
    let anchor = password.map(|p| p.index);
    let anchor_form = anchor.and_then(|index| {
        classified
            .iter()
            .find(|c| c.control.index == index)
            .and_then(|c| c.control.form_index)
    });
    let token_for = |token: &str| -> String {
        if identifier_type == Some("phone") {
            "tel".to_owned()
        } else {
            token.to_owned()
        }
    };
    let mut fields: Vec<&ClassifiedControl> = classified
        .iter()
        .filter(|c| {
            matches!(c.token.as_str(), "username" | "email" | "tel")
                && (anchor.is_none() || c.control.form_index == anchor_form)
                && (c.score == 100 || !is_otp_control(&c.control))
        })
        .collect();
    if !fields.is_empty() {
        fields.sort_by_key(|c| {
            (
                c.control.form_index != anchor_form,
                -c.score,
                c.control.index,
            )
        });
        let best = fields[0];
        return Some(TargetSpec {
            index: best.control.index,
            token: token_for(&best.token),
        });
    }
    anchor?;
    let taken: BTreeSet<usize> = password.map(|p| p.index).into_iter().collect();
    let mut candidates: Vec<usize> = raw_controls
        .iter()
        .filter(|c| {
            !taken.contains(&c.index)
                && matches!(c.input_type.as_str(), "text" | "tel" | "email")
                && c.form_index == anchor_form
                && !is_excluded_login_control(c)
                && !is_otp_control(c)
        })
        .map(|c| c.index)
        .collect();
    if candidates.len() == 1 {
        let index = candidates.pop().expect("len checked");
        Some(TargetSpec {
            index,
            token: token_for("username"),
        })
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// JS script builders (ported classifier scripts)
// ---------------------------------------------------------------------------

/// Render `s` as a JSON string literal for embedding in a script.
fn js_string(s: &str) -> String {
    serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_owned())
}

/// One approved field write: target index/token plus the resolved
/// value. `Debug` redacts the value so a panic/log can never carry
/// it; values exist only between resolution and the write.
#[derive(Clone)]
pub struct FillValue {
    pub index: usize,
    pub token: String,
    pub value: String,
    /// Whether this fill may travel the pinned trusted-typing path
    /// (login identifier only — upstream types nothing else).
    pub trusted_typable: bool,
}

impl std::fmt::Debug for FillValue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FillValue")
            .field("index", &self.index)
            .field("token", &self.token)
            .field("trusted_typable", &self.trusted_typable)
            .finish_non_exhaustive()
    }
}

fn fills_payload(fills: &[FillValue], with_values: bool) -> String {
    let rows: Vec<Value> = fills
        .iter()
        .map(|f| {
            if with_values {
                json!({ "index": f.index, "token": f.token, "value": f.value })
            } else {
                json!({ "index": f.index, "token": f.token })
            }
        })
        .collect();
    serde_json::to_string(&rows).unwrap_or_else(|_| "[]".to_owned())
}

/// Origin guard opening every secret-bearing script (upstream
/// `_ORIGIN_GUARD_JS`): strict mode, origin asserted against the
/// unforgeable `window.location` before any value is referenced,
/// verdict as a null-prototype literal.
fn origin_guard(expected_origin: &str) -> String {
    format!(
        "\"use strict\";\n  if (window.location.origin !== {}) {{\n    \
         return {{ __proto__: null, refused: \"origin_changed\", found: window.location.origin }};\n  }}",
        js_string(expected_origin)
    )
}

const INSPECTION_STAMP_PREFIX: &str = "data-hermes-vault-slot-";

/// Script collecting visible, eligible controls (upstream
/// `build_inspection_js`): walks open shadow roots, stamps every
/// collected input/select under this operation's nonce attribute,
/// and returns descriptors as a JSON string. Only visible,
/// enabled, writable controls are reported; the fill scripts then
/// address classified targets by stamp, so neither a DOM reflow
/// nor a second inspection can redirect a secret.
pub fn build_inspection_js(nonce: &str) -> String {
    format!(
        r####"(() => {{
  const nonce = {nonce};
  const elements = [];
  const forms = [];
  (function walk(root) {{
    for (const e of root.querySelectorAll("*")) {{
      if (e.tagName === "INPUT" || e.tagName === "SELECT") elements.push(e);
      else if (e.tagName === "FORM") forms.push(e);
      if (e.shadowRoot) walk(e.shadowRoot);
    }}
  }})(document);
  elements.forEach((element, index) => element.setAttribute("{prefix}" + nonce, String(index)));
  const out = elements.flatMap((element, index) => {{
    if (element.disabled || element.readOnly) return [];
    if (["hidden", "submit", "button", "reset", "file", "image", "checkbox", "radio"].includes(element.type)) return [];
    const style = getComputedStyle(element);
    if (style.display === "none" || style.visibility === "hidden" || element.getClientRects().length === 0) return [];
    const labels = element.labels ? Array.from(element.labels, (l) => l.textContent || "") : [];
    const ariaText = (element.getAttribute("aria-labelledby") || "")
      .split(/\s+/).filter(Boolean)
      .map((id) => {{ const r = element.getRootNode(); const n = (r.getElementById ? r.getElementById(id) : null) || document.getElementById(id); return n ? (n.textContent || "") : ""; }})
      .join(" ");
    const resolvedFormIndex = element.form ? forms.indexOf(element.form) : -1;
    return [{{
      autocomplete: element.getAttribute("autocomplete") || "",
      formIndex: resolvedFormIndex >= 0 ? resolvedFormIndex : null,
      index,
      maxLength: element.maxLength > 0 ? element.maxLength : null,
      label: [
        ...labels,
        element.getAttribute("aria-label") || "",
        ariaText,
        element.getAttribute("placeholder") || "",
        element.getAttribute("title") || "",
      ].join(" "),
      name: [element.name, element.id].join(" "),
      type: element.tagName === "SELECT" ? "select" : (element.type || ""),
    }}];
  }});
  return JSON.stringify(out);
}})()"####,
        nonce = js_string(nonce),
        prefix = INSPECTION_STAMP_PREFIX,
    )
}

const OPTION_MATCH_JS: &str = r####"const norm = (t) => String(t || "").trim().toLowerCase();
  const optionMatches = (o, value) => {
    const want = norm(value);
    return [o.value, o.textContent].some((t) => norm(t) === want || norm(t) === want.replace(/^0/, ""));
  };"####;

/// Script writing approved fills by stamp and reporting only a
/// count (upstream `build_fill_js`). The origin guard runs first,
/// in the same script/document as the write; a
/// `current-password` fill additionally requires `type=password`;
/// `<select>` matches an option by value or visible text. Native
/// setters plus `input` (carrying `data:`) and `change` events so
/// framework handlers observe the value. Stamps stay on for the
/// read-back; the caller unstamps afterwards.
pub fn build_fill_js(fills: &[FillValue], expected_origin: &str, nonce: &str) -> String {
    format!(
        r####"(() => {{
{guard}
  const fills = {payload};
  const nonce = {nonce};
  const slot = "{prefix}" + nonce;
  const roots = [];
  (function walk(root) {{
    roots.push(root);
    for (const e of root.querySelectorAll("*")) if (e.shadowRoot) walk(e.shadowRoot);
  }})(document);
  const find = (selector) => roots.flatMap((r) => Array.from(r.querySelectorAll(selector)));
  let filled = 0;
  {option_match}
  for (const f of fills) {{
    const el = find("[" + slot + '="' + f.index + '"]')[0];
    if (!el || (f.token === "current-password" && el.type !== "password")) continue;
    try {{
      if (el.tagName === "SELECT") {{
        const opt = Array.from(el.options).find((o) => optionMatches(o, f.value));
        if (opt) {{ el.value = opt.value; el.dispatchEvent(new Event("change", {{ bubbles: true, composed: true }})); filled += 1; }}
        continue;
      }}
      el.focus();
      const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value");
      if (setter && setter.set) {{ setter.set.call(el, f.value); }} else {{ el.value = f.value; }}
      el.dispatchEvent(new InputEvent("input", {{ bubbles: true, composed: true, data: f.value, inputType: "insertText" }}));
      el.dispatchEvent(new Event("change", {{ bubbles: true, composed: true }}));
      if (el.value.length > 0) filled += 1;
    }} catch (e) {{ /* skip */ }}
  }}
  return {{ __proto__: null, filled }};
}})()"####,
        guard = origin_guard(expected_origin),
        payload = fills_payload(fills, true),
        nonce = js_string(nonce),
        prefix = INSPECTION_STAMP_PREFIX,
        option_match = OPTION_MATCH_JS,
    )
}

/// Script reading filled controls back as counts only (upstream
/// `build_fill_verify_js`). Carries expected values, so it opens
/// with the same origin guard. With `unstamp`, removes this
/// operation's stamps after reading. Digit-only values accept a
/// mask's regrouping (same digits / month+year) for card, postal,
/// tel and combined-expiry tokens; everything else is exact.
pub fn build_fill_verify_js(
    fills: &[FillValue],
    nonce: &str,
    expected_origin: &str,
    unstamp: bool,
) -> String {
    format!(
        r####"(() => {{
{guard}
  const fills = {payload};
  const nonce = {nonce};
  const slot = "{prefix}" + nonce;
  const roots = [];
  (function walk(root) {{
    roots.push(root);
    for (const e of root.querySelectorAll("*")) if (e.shadowRoot) walk(e.shadowRoot);
  }})(document);
  const find = (selector) => roots.flatMap((r) => Array.from(r.querySelectorAll(selector)));
  {option_match}
  const digitsAndSeparators = (v) => /^[\d\s()+\-./]*$/.test(v) && /\d/.test(v);
  const digits = (v) => v.replace(/\D/g, "");
  const groups = (v) => v.match(/\d+/g) || [];
  const sameDigits = (want, shown) => digits(want) === digits(shown);
  const international = (v) => /^\s*\(?\s*\+/.test(v);
  const plusOnlyLeads = (v) => (v.match(/\+/g) || []).length === (international(v) ? 1 : 0);
  const sameMeaning = {{
    "cc-number": sameDigits,
    "postal-code": sameDigits,
    "tel": (want, shown) => plusOnlyLeads(want) && plusOnlyLeads(shown)
      && international(want) === international(shown) && sameDigits(want, shown),
    "cc-exp": (want, shown) => {{
      const w = groups(want), g = groups(shown);
      if (g.length === 1) return g[0] === digits(want);
      return g.length === w.length && w.every((part, i) => Number(part) === Number(g[i]));
    }},
  }};
  const holds = (f, shown) => {{
    const want = String(f.value);
    if (shown === want) return true;
    const same = sameMeaning[f.token];
    return Boolean(same) && digitsAndSeparators(want) && digitsAndSeparators(shown) && same(want, shown);
  }};
  let landed = 0;
  let reverted = 0;
  const missing = [];
  for (const f of fills) {{
    const el = find("[" + slot + '="' + f.index + '"]')[0];
    if (!el) {{ missing.push(f.index); continue; }}
    if (el.tagName === "SELECT") {{
      const selected = el.options[el.selectedIndex];
      if (selected && optionMatches(selected, f.value)) landed += 1; else reverted += 1;
      continue;
    }}
    if (holds(f, String(el.value))) landed += 1; else reverted += 1;
  }}
  if ({unstamp}) find("[" + slot + "]").forEach((n) => n.removeAttribute(slot));
  return {{ __proto__: null, landed, reverted, missing }};
}})()"####,
        guard = origin_guard(expected_origin),
        payload = fills_payload(fills, true),
        nonce = js_string(nonce),
        prefix = INSPECTION_STAMP_PREFIX,
        option_match = OPTION_MATCH_JS,
        unstamp = if unstamp { "true" } else { "false" },
    )
}

/// Script focusing ONE stamped field and asserting it really holds
/// focus (upstream `build_focus_js`), for the pinned identifier
/// typing path. Returns `{focused}` or a `refused` verdict
/// (`focus_lost` / `not_found` / `origin_changed` /
/// `frame_on_page`); a frame can take focus before a keystroke
/// lands, so its presence refuses the typed path.
pub fn build_focus_js(
    fill: &FillValue,
    nonce: &str,
    expected_origin: &str,
    refocus: bool,
) -> String {
    format!(
        r####"(() => {{
{guard}
  const fills = {payload};
  const nonce = {nonce};
  const slot = "{prefix}" + nonce;
  const f = fills[0];
  if (!f) return {{ __proto__: null, refused: "not_found" }};
  const roots = [];
  (function walk(root) {{
    roots.push(root);
    for (const e of root.querySelectorAll("*")) if (e.shadowRoot) walk(e.shadowRoot);
  }})(document);
  const find = (selector) => roots.flatMap((r) => Array.from(r.querySelectorAll(selector)));
  const el = find("[" + slot + '="' + f.index + '"]')[0];
  if (!el) return {{ __proto__: null, refused: "not_found" }};
  if ({refocus}) {{ try {{ el.focus(); el.select(); }} catch (e) {{ /* detached node */ }} }}
  let active = document.activeElement;
  while (active && active.shadowRoot && active.shadowRoot.activeElement) active = active.shadowRoot.activeElement;
  if (active !== el) return {{ __proto__: null, refused: "focus_lost", tag: el.tagName, found: active ? active.tagName : null }};
  const frameTags = ["IFRAME", "FRAME", "OBJECT", "EMBED"];
  if (find("*").some((e) => frameTags.includes(e.tagName))) return {{ __proto__: null, refused: "frame_on_page" }};
  return {{ __proto__: null, focused: f.index }};
}})()"####,
        guard = origin_guard(expected_origin),
        payload = fills_payload(std::slice::from_ref(fill), false),
        nonce = js_string(nonce),
        prefix = INSPECTION_STAMP_PREFIX,
        refocus = if refocus { "true" } else { "false" },
    )
}

/// Script asserting the page origin in-page (upstream
/// `build_origin_check_js`) for the typed path, which writes
/// outside any page script.
pub fn build_origin_check_js(expected_origin: &str) -> String {
    format!(
        "(() => {{ if (window.location.origin !== {}) \
         return {{ __proto__: null, refused: 'origin_changed', found: window.location.origin }}; \
         return {{ __proto__: null, ok: true }}; }})()",
        js_string(expected_origin)
    )
}

/// Script removing only this operation's stamps (upstream
/// `build_unstamp_js`): one attribute per operation, so a
/// concurrent operation's stamps on the same page survive.
pub fn build_unstamp_js(nonce: &str) -> String {
    format!(
        r####"(() => {{ const slot = {}; const roots = []; \
(function walk(root) {{ roots.push(root); \
for (const e of root.querySelectorAll('*')) if (e.shadowRoot) walk(e.shadowRoot); \
}})(document); const find = (s) => roots.flatMap((r) => Array.from(r.querySelectorAll(s))); \
find('[' + slot + ']').forEach((n) => n.removeAttribute(slot)); \
return {{ __proto__: null, unstamped: true }}; }})()"####,
        js_string(&format!("{INSPECTION_STAMP_PREFIX}{nonce}"))
    )
}

// ---------------------------------------------------------------------------
// Page binding + driver seam
// ---------------------------------------------------------------------------

/// The exact page a fill is bound to: target, CDP session, main
/// frame, document generation and normalized origin. Any drift in
/// session/target invalidates as `session_changed`; any drift in
/// frame/document/origin (including same-origin navigation)
/// invalidates as `origin_changed`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PageBinding {
    pub target_id: String,
    pub session_id: String,
    pub main_frame_id: Option<String>,
    pub document_generation: u64,
    pub origin: String,
}

impl PageBinding {
    /// The refusal error_type when `now` no longer matches this
    /// binding, or `None` when the binding still holds.
    pub fn invalid_reason(&self, now: &PageBinding) -> Option<&'static str> {
        if now.session_id != self.session_id || now.target_id != self.target_id {
            return Some("session_changed");
        }
        if now.document_generation != self.document_generation
            || now.main_frame_id != self.main_frame_id
            || now.origin != self.origin
        {
            return Some("origin_changed");
        }
        None
    }
}

/// Pick the bound page among candidates (production selection and
/// tests share this rule): prefer a candidate on an allowed origin
/// that probes as holding the form kind, preferring the session
/// the browser tools currently drive; failing that, the current
/// session's candidate (so the caller reports `origin_mismatch`
/// against the real current origin); failing that, the first.
pub fn pick_page_binding(
    candidates: &[(PageBinding, bool)],
    allowed_origins: &[String],
    current_session: Option<&str>,
) -> Option<PageBinding> {
    let is_current = |b: &PageBinding| current_session.is_some_and(|sid| sid == b.session_id);
    let matching: Vec<&PageBinding> = candidates
        .iter()
        .filter(|(b, probe)| *probe && allowed_origins.contains(&b.origin))
        .map(|(b, _)| b)
        .collect();
    if let Some(current) = matching.iter().find(|b| is_current(b)) {
        return Some((*current).clone());
    }
    if let Some(first) = matching.first() {
        return Some((*first).clone());
    }
    if let Some(current) = candidates.iter().find(|(b, _)| is_current(b)) {
        return Some(current.0.clone());
    }
    candidates.first().map(|(b, _)| b.clone())
}

/// The page channel a bound fill runs on. Implementations pin
/// every script to the bound session, keep secret-bearing errors
/// generic (fixed text, never echoing the expression), and never
/// log evaluated values. `insert_text` is the pinned
/// trusted-typing path and is only ever called by the fill with
/// the login identifier.
#[async_trait]
pub trait VaultPageDriver: Send + Sync {
    /// Select the page to bind: on an allowed origin holding a
    /// `kind` form when one is open, else the current page.
    async fn select_page(&self, allowed_origins: &[String], kind: VaultKind)
    -> Option<PageBinding>;
    /// Select the page to bind for one-time-code entry: the same
    /// scan with the OTP probe instead of a form-kind probe. The
    /// default reuses the login probe; the CDP driver overrides.
    async fn select_code_page(&self, allowed_origins: &[String]) -> Option<PageBinding> {
        self.select_page(allowed_origins, VaultKind::Login).await
    }
    /// Re-read the binding of `bound`'s session (target/frame/
    /// document generation/origin as observable now).
    async fn binding_now(&self, bound: &PageBinding) -> Option<PageBinding>;
    /// Run the inspection script; returns raw control rows.
    async fn inspect(&self, binding: &PageBinding, nonce: &str) -> Result<Vec<Value>, String>;
    /// Run a secret-bearing script on the bound page. Errors are
    /// fixed generic text chosen by the implementation.
    async fn eval_secret(&self, binding: &PageBinding, expression: &str) -> Result<Value, String>;
    /// Trusted-type `text` into the bound page session (CDP
    /// `Input.insertText`). Identifier only.
    async fn insert_text(&self, binding: &PageBinding, text: &str) -> Result<(), String>;
    /// Remove this operation's stamps on the bound page.
    async fn unstamp(&self, binding: &PageBinding, nonce: &str);
}

/// User-takeover fence: whether a human currently holds the
/// browser (upstream Bot Desktop lease). Checked before any
/// resolution and before every write; `true` refuses the fill
/// before any secret exists in this process's fill path.
pub trait VaultTakeoverFence: Send + Sync {
    fn human_has_control(&self) -> bool;
}

/// No takeover signal: the managed-browser default (upstream
/// `_human_lease_refusal` answers `None` outside a Bot Desktop
/// session). Surfaces that can be taken over inject a real fence.
pub struct NoHumanTakeover;

impl VaultTakeoverFence for NoHumanTakeover {
    fn human_has_control(&self) -> bool {
        false
    }
}

static NONCE_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Random per-operation nonce (upstream `secrets.token_hex(8)`):
/// 16 lowercase hex chars from the OS-seeded `RandomState` hasher
/// fed with a process counter, the pid and the wall clock. The
/// nonce only namespaces stamps; it never protects a value.
fn random_nonce() -> String {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let count = NONCE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut hasher = RandomState::new().build_hasher();
    hasher.write_u64(count);
    hasher.write_u64(nanos);
    hasher.write_u32(std::process::id());
    format!("{:016x}", hasher.finish())
}

/// Truncate to at most `max_chars` Unicode characters.
fn truncate_chars(text: &str, max_chars: usize) -> String {
    text.chars().take(max_chars).collect()
}

/// Remove every secret value from `text` (upstream
/// `scrub_secret_from_text`): defensive, for any error string a
/// driver or backend produced near resolved values.
fn scrub_secrets(text: &str, secrets: &[String]) -> String {
    let mut out = text.to_owned();
    for secret in secrets {
        if !secret.is_empty() {
            out = out.replace(secret.as_str(), "***");
        }
    }
    truncate_chars(&out, ERROR_MAX_CHARS)
}

/// Fixed generic text for any secret-script failure: the page's
/// own exception text can quote the script (and its values), so
/// it never leaves the driver.
const EVAL_FAILED_ERROR: &str = "The browser could not run the vault script.";

/// The exact origins a vault item may be filled on (upstream
/// `saved_origins`): stored allowlist, else the saved origin.
fn saved_origins(meta: &VaultItemMeta) -> Vec<String> {
    if !meta.allowed_origins.is_empty() {
        meta.allowed_origins.clone()
    } else {
        meta.origin.iter().cloned().collect()
    }
}

// ---------------------------------------------------------------------------
// Bound fill (VaultFill seam implementation)
// ---------------------------------------------------------------------------

/// Page-bound credential fill (G2e) over the G2c [`VaultFill`]
/// seam. Holds the vault backends, the masked prompt (payment
/// consent), the page driver and the takeover fence captured at
/// construction; every fill re-derives its binding from the live
/// session so a stale handle can never write to a moved page.
pub struct BoundVaultFill {
    backends: Vec<Arc<dyn VaultBackend>>,
    prompt: Arc<dyn VaultPrompt>,
    driver: Arc<dyn VaultPageDriver>,
    fence: Arc<dyn VaultTakeoverFence>,
}

impl BoundVaultFill {
    pub fn new(
        backends: Vec<Arc<dyn VaultBackend>>,
        prompt: Arc<dyn VaultPrompt>,
        driver: Arc<dyn VaultPageDriver>,
        fence: Arc<dyn VaultTakeoverFence>,
    ) -> Self {
        Self {
            backends,
            prompt,
            driver,
            fence,
        }
    }

    /// Production wiring from a resolved browser config: the
    /// config's backends and prompt, the CDP page driver over the
    /// shared session, and the no-takeover-signal fence (the
    /// managed browser has no Bot Desktop lease reachable from
    /// this config; surfaces that can be taken over inject a real
    /// fence through [`Self::new`]).
    pub fn from_config(config: &super::BrowserExecConfig) -> Self {
        Self::new(
            config.vault_backends.clone(),
            config.vault_prompt.clone(),
            Arc::new(CdpVaultPage::new(
                config.session.clone(),
                config.cdp_ws_url.clone(),
                config.dialog_settings(),
                config.timeout,
            )),
            Arc::new(NoHumanTakeover),
        )
    }

    /// Metadata lookup across backends on a blocking worker
    /// (backends do file/CLI work). Returns the owning backend
    /// index so resolution and the snapshot re-read stay pinned
    /// to the backend that answered first.
    async fn lookup_meta(
        &self,
        handle: &str,
    ) -> Result<Option<(usize, VaultItemMeta)>, CredentialVaultError> {
        let backends = self.backends.clone();
        let handle = handle.to_owned();
        match tokio::task::spawn_blocking(move || {
            for (index, backend) in backends.iter().enumerate() {
                let meta = backend.metadata_item(&handle)?;
                if let Some(meta) = meta {
                    return Ok(Some((index, meta)));
                }
            }
            Ok(None)
        })
        .await
        {
            Ok(result) => result,
            Err(_) => Err(CredentialVaultError::Backend(
                "vault lookup task failed".to_owned(),
            )),
        }
    }

    /// Fresh metadata from one pinned backend (snapshot re-read).
    async fn fresh_meta(
        &self,
        index: usize,
        handle: &str,
    ) -> Result<Option<VaultItemMeta>, CredentialVaultError> {
        let backend = self.backends[index].clone();
        let handle = handle.to_owned();
        match tokio::task::spawn_blocking(move || backend.metadata_item(&handle)).await {
            Ok(result) => result,
            Err(_) => Err(CredentialVaultError::Backend(
                "vault lookup task failed".to_owned(),
            )),
        }
    }

    /// Resolve one secret on a pinned backend (blocking worker;
    /// called only after every binding check passed).
    async fn resolve_with(
        &self,
        index: usize,
        handle: &str,
    ) -> Result<VaultSecret, CredentialVaultError> {
        let backend = self.backends[index].clone();
        let handle = handle.to_owned();
        match tokio::task::spawn_blocking(move || backend.resolve_secret(&handle)).await {
            Ok(result) => result,
            Err(_) => Err(CredentialVaultError::Backend(
                "vault resolve task failed".to_owned(),
            )),
        }
    }

    /// Resolve the current one-time code on a pinned backend
    /// (blocking worker; called only after binding and field
    /// selection). `Ok(None)` means no seed/code is stored.
    async fn resolve_code_with(
        &self,
        index: usize,
        handle: &str,
    ) -> Result<Option<SecretString>, CredentialVaultError> {
        let backend = self.backends[index].clone();
        let handle = handle.to_owned();
        match tokio::task::spawn_blocking(move || backend.resolve_otp_code(&handle)).await {
            Ok(result) => result,
            Err(_) => Err(CredentialVaultError::Backend(
                "vault code resolve task failed".to_owned(),
            )),
        }
    }

    /// The takeover refusal when a human holds the browser.
    fn takeover_refusal(&self) -> Option<Value> {
        self.fence.human_has_control().then(|| {
            json!({
                "success": false, "error_type": "human_has_control", "filled_fields": 0,
                "error": "Refused: a human currently holds the browser. \
                          Nothing was resolved or written.",
            })
        })
    }

    /// Re-read the bound page and refuse when the binding moved:
    /// session/target drift is `session_changed`, frame/document/
    /// origin drift (same-origin navigation included) is
    /// `origin_changed`. Never re-runs a fill after a page change.
    async fn recheck_binding(&self, bound: &PageBinding) -> Result<(), Value> {
        let Some(now) = self.driver.binding_now(bound).await else {
            return Err(session_changed_payload());
        };
        match bound.invalid_reason(&now) {
            None => Ok(()),
            Some("session_changed") => Err(session_changed_payload()),
            Some(_) => Err(json!({
                "success": false, "error_type": "origin_changed", "filled_fields": 0,
                "error": format!(
                    "Refused: the page navigated away from the bound origin ({}) \
                     before the fill completed. Nothing further was written.",
                    bound.origin
                ),
            })),
        }
    }
}

/// Attach resolved values to approved targets (upstream
/// `select_password_fill`/`select_checkout_fills` value stage):
/// only targeted fields whose secret field exists receive a
/// value. A combined `cc-exp` target synthesizes `MM/YY` and
/// suppresses the separate month/year fills. The login identifier
/// (metadata, not secret) is the only trusted-typable fill, and
/// only on a text-like control.
fn build_fill_values(
    meta: &VaultItemMeta,
    secret: &VaultSecret,
    targets: &[TargetSpec],
    raw_controls: &[LoginControl],
) -> Vec<FillValue> {
    let type_by_index: std::collections::HashMap<usize, &str> = raw_controls
        .iter()
        .map(|c| (c.index, c.input_type.as_str()))
        .collect();
    let value_of = |field: &str| {
        secret
            .get(field)
            .map(|value| value.expose_secret().to_owned())
    };
    let mut fills = Vec::new();
    match meta.kind {
        VaultKind::Login => {
            for target in targets {
                if target.token == "current-password" {
                    if let Some(password) = value_of("password") {
                        fills.push(FillValue {
                            index: target.index,
                            token: target.token.clone(),
                            value: password,
                            trusted_typable: false,
                        });
                    }
                } else if let Some(identifier) = &meta.identifier {
                    let trusted = matches!(
                        type_by_index.get(&target.index).copied(),
                        Some("text" | "tel" | "email" | "")
                    );
                    fills.push(FillValue {
                        index: target.index,
                        token: target.token.clone(),
                        value: identifier.clone(),
                        trusted_typable: trusted,
                    });
                }
            }
        }
        VaultKind::Payment | VaultKind::Address => {
            let field_tokens: &[(&str, &str)] = if meta.kind == VaultKind::Payment {
                &[
                    ("card_number", "cc-number"),
                    ("cardholder_name", "cc-name"),
                    ("exp_month", "cc-exp-month"),
                    ("exp_year", "cc-exp-year"),
                    ("cvc", "cc-csc"),
                    ("billing_postal_code", "postal-code"),
                ]
            } else {
                &[
                    ("address_line1", "address-line1"),
                    ("address_line2", "address-line2"),
                    ("city", "address-level2"),
                    ("state", "address-level1"),
                    ("postal_code", "postal-code"),
                    ("country", "country-name"),
                ]
            };
            let combined_expiry = match (value_of("exp_month"), value_of("exp_year")) {
                (Some(month), Some(year)) => {
                    let month = if month.chars().count() < 2 {
                        format!("0{month}")
                    } else {
                        month
                    };
                    let short_year: String = year
                        .chars()
                        .rev()
                        .take(2)
                        .collect::<String>()
                        .chars()
                        .rev()
                        .collect();
                    Some(format!("{month}/{short_year}"))
                }
                _ => None,
            };
            let has_combined =
                combined_expiry.is_some() && targets.iter().any(|t| t.token == "cc-exp");
            for target in targets {
                let value = if target.token == "cc-exp" {
                    combined_expiry.clone()
                } else if has_combined
                    && matches!(target.token.as_str(), "cc-exp-month" | "cc-exp-year")
                {
                    None
                } else {
                    field_tokens
                        .iter()
                        .find(|(_, token)| *token == target.token)
                        .and_then(|(field, _)| value_of(field))
                };
                if let Some(value) = value {
                    fills.push(FillValue {
                        index: target.index,
                        token: target.token.clone(),
                        value,
                        trusted_typable: false,
                    });
                }
            }
        }
    }
    fills
}

/// Upstream `_login_next` guidance after a landed login fill.
fn login_next(meta: &VaultItemMeta, identifier_filled: bool) -> String {
    let first = if meta.identifier.as_deref().is_some_and(|id| !id.is_empty()) && !identifier_filled
    {
        "Type the identifier into the username field if the form has one, then submit."
    } else {
        "Submit."
    };
    format!(
        "{first} If the site then asks for a verification code, call browser_vault \
         action=enter_code with this handle{}",
        if meta.has_otp {
            " (a code will be generated automatically)."
        } else {
            "."
        }
    )
}

/// No selectable code field on the bound page (upstream
/// `no_code_field`): the site's own device/passkey path is the
/// honest next step, never a code pasted into chat.
fn no_code_field_payload() -> Value {
    json!({
        "success": false, "error_type": "no_code_field", "filled_fields": 0,
        "error": "No one-time-code field was found on this page. If the site is asking \
                  for a verification code, check your authenticator app or device, use \
                  a passkey or security key if offered, or type the code yourself on \
                  the page — never paste it into chat.",
    })
}

/// The user declined the masked code prompt (upstream
/// `code_declined` shape, mirroring `payment_declined`). Distinct
/// from `prompt_unavailable`: the user answered and said no.
fn code_declined_payload() -> Value {
    json!({
        "success": false, "error_type": "code_declined",
        "error": "The user declined to enter a one-time code. Do not retry; ask them instead.",
    })
}

/// Strip grouping from a user-entered code: all whitespace and
/// hyphens go (upstream prompt cleanup), so "123 456" and
/// "123-456" write identically.
fn clean_code(raw: &str) -> String {
    raw.chars()
        .filter(|c| !c.is_whitespace() && *c != '-')
        .collect()
}

/// Selected code-field shape before any code exists (upstream
/// `classify_otp_controls`): either the single OTP input or the
/// segmented one-character set in its form, in DOM order.
enum CodePlan {
    Single(usize),
    Segmented(Vec<usize>),
}

/// Pick the code-field shape from inspected controls, or `None`
/// when no field qualifies. One OTP-classified control is the
/// single box; several mean the segmented set: every
/// one-character text-like control in the first OTP control's
/// form (the remaining boxes often carry no OTP label of their
/// own). Anything else refuses rather than guessing a target.
fn code_plan(raw_controls: &[LoginControl]) -> Option<CodePlan> {
    let mut otp: Vec<&LoginControl> = raw_controls.iter().filter(|c| is_otp_control(c)).collect();
    if otp.is_empty() {
        return None;
    }
    otp.sort_by_key(|c| c.index);
    if otp.len() == 1 {
        return Some(CodePlan::Single(otp[0].index));
    }
    let anchor = otp[0];
    let mut group: Vec<usize> = raw_controls
        .iter()
        .filter(|c| {
            c.form_index == anchor.form_index
                && c.max_length == Some(1)
                && matches!(c.input_type.as_str(), "text" | "tel" | "number" | "")
        })
        .map(|c| c.index)
        .collect();
    group.sort_unstable();
    (group.len() >= 2).then_some(CodePlan::Segmented(group))
}

/// Attach the resolved code to the selected plan (upstream
/// `build_otp_fills` value stage): the whole code into the single
/// box, or one character per segmented box. A segmented length
/// mismatch refuses (`None`) instead of writing a partial code.
/// Code fills are never trusted-typable.
fn code_fills(plan: &CodePlan, code: &str) -> Option<Vec<FillValue>> {
    match plan {
        CodePlan::Single(index) => Some(vec![FillValue {
            index: *index,
            token: "one-time-code".to_owned(),
            value: code.to_owned(),
            trusted_typable: false,
        }]),
        CodePlan::Segmented(indexes) => {
            let chars: Vec<char> = code.chars().collect();
            if chars.len() != indexes.len() {
                return None;
            }
            Some(
                indexes
                    .iter()
                    .zip(chars)
                    .map(|(index, ch)| FillValue {
                        index: *index,
                        token: "one-time-code".to_owned(),
                        value: ch.to_string(),
                        trusted_typable: false,
                    })
                    .collect(),
            )
        }
    }
}

/// Refusal for a moved/reconnected browser session (upstream
/// `_MOVED` text).
fn session_changed_payload() -> Value {
    json!({
        "success": false, "error_type": "session_changed", "filled_fields": 0,
        "error": "The browser moved to another tab or is reconnecting since the page \
                  origin was checked. Nothing was written; retry in a moment.",
    })
}

/// Refusal for a backend/metadata failure near resolution:
/// `Locked` names the unlock action; anything else is capped,
/// value-free text.
fn backend_failure_payload(error: &CredentialVaultError, display_name: &str) -> Value {
    match error {
        CredentialVaultError::Locked => json!({
            "success": false, "error_type": "unlock_required",
            "error": format!("{display_name} locked again; call browser_vault action=unlock."),
        }),
        _ => json!({
            "success": false,
            "error": truncate_chars(&error.to_string(), ERROR_MAX_CHARS),
        }),
    }
}

impl BoundVaultFill {
    /// One-time-code entry (Plan 08 G2f; upstream
    /// `browser_vault_enter_code` + `_enter_code_on_page`). Shares
    /// the fill binding discipline: exact-origin pin, rendered
    /// control inspection, field selection BEFORE any code is
    /// resolved, pin recheck before writing, count-only reply.
    /// A code is minted from the stored seed, taken from the
    /// manager, or asked through the masked prompt — in that
    /// order — and never travels by trusted typing. Nothing
    /// submits: a form that auto-submits on the last digit simply
    /// advances, and the accepted fill is reported as-is.
    async fn enter_code_inner(
        &self,
        request: &VaultEnterCodeRequest,
        inspected: &mut Option<(PageBinding, String)>,
    ) -> Value {
        // Preview pages cannot establish the session/frame/
        // document binding over their transport: refuse before
        // resolving anything, exactly like the credential fill.
        if request.target == VaultTarget::Preview {
            return super::vault::preview_unavailable_payload();
        }
        let handle = request.handle.trim();
        let display_handle = truncate_chars(handle, 128);
        let (backend_index, meta) = match self.lookup_meta(handle).await {
            Ok(Some(found)) => found,
            Ok(None) => {
                return json!({
                    "success": false,
                    "error": format!(
                        "No vault item with handle {display_handle:?}. \
                         Use browser_vault action=list. To save a credential: \
                         run `hermes vault add` in a terminal, or in the desktop \
                         app open Settings → Credential Vault."
                    ),
                });
            }
            Err(error) => {
                let name = self
                    .backends
                    .first()
                    .map(|b| b.display_name().to_owned())
                    .unwrap_or_else(|| "The vault".to_owned());
                return backend_failure_payload(&error, &name);
            }
        };
        let backend = &self.backends[backend_index];
        let allowed = saved_origins(&meta);
        if allowed.is_empty() {
            return json!({
                "success": false, "error_type": "no_origin",
                "error": format!(
                    "Vault item {display_handle:?} has no bound origin; {} items are \
                     filled only on the site they were saved for.",
                    meta.kind.as_str()
                ),
            });
        }
        if let Some(refusal) = self.takeover_refusal() {
            return refusal;
        }
        let Some(bound) = self.driver.select_code_page(&allowed).await else {
            return json!({
                "success": false,
                "error": "Could not determine the current page origin on the supervised \
                          browser session. Open the page with browser_exec first.",
            });
        };
        if !allowed.contains(&bound.origin) {
            return json!({
                "success": false, "error_type": "origin_mismatch",
                "error": format!(
                    "Refused: current page origin ({}) does not match the vault item's \
                     bound origin(s) ({}). Vault fills only run on the exact origin(s) \
                     the credential was saved for.",
                    bound.origin,
                    allowed.join(", ")
                ),
            });
        }
        if let Err(refusal) = self.recheck_binding(&bound).await {
            return refusal;
        }
        if let Some(refusal) = self.takeover_refusal() {
            return refusal;
        }
        let nonce = random_nonce();
        // Record the stamp slot BEFORE inspecting, so every exit
        // below removes this operation's stamps (and only its).
        *inspected = Some((bound.clone(), nonce.clone()));
        let rows = match self.driver.inspect(&bound, &nonce).await {
            Ok(rows) => rows,
            Err(error) => {
                return json!({
                    "success": false,
                    "error": format!(
                        "Could not inspect page inputs: {}",
                        truncate_chars(&error, ERROR_MAX_CHARS)
                    ),
                });
            }
        };
        let raw_controls: Vec<LoginControl> =
            rows.iter().filter_map(LoginControl::from_value).collect();
        // Field selection happens before resolution: no code is
        // minted, resolved or prompted for a page with nowhere
        // safe to write it.
        let Some(plan) = code_plan(&raw_controls) else {
            return no_code_field_payload();
        };
        if backend.needs_unlock() && !backend.is_unlocked() {
            return backend_failure_payload(&CredentialVaultError::Locked, backend.display_name());
        }
        let resolved = match self.resolve_code_with(backend_index, handle).await {
            Ok(resolved) => resolved,
            Err(error) => return backend_failure_payload(&error, backend.display_name()),
        };
        let (code, source) = match resolved {
            Some(code) => (code.expose_secret().trim().to_owned(), "automatic"),
            None => {
                if !self.prompt.can_prompt() {
                    return super::vault::prompt_unavailable_payload(
                        "one-time-code",
                        "read the code from your authenticator app or device and enter \
                         it on the page yourself, or retry from an interactive Hermes \
                         session",
                    );
                }
                let host = bound
                    .origin
                    .split("://")
                    .nth(1)
                    .unwrap_or(&bound.origin)
                    .to_owned();
                let reply = self
                    .prompt
                    .code_prompt(&CodeRequest {
                        site: host,
                        hint: format!(
                            "Enter the one-time code for {} (spaces and hyphens are ignored)",
                            meta.label
                        ),
                    })
                    .await;
                match reply {
                    VaultPromptReply::Answered(answer) => {
                        let cleaned = clean_code(answer.expose_secret());
                        if cleaned.is_empty() {
                            return code_declined_payload();
                        }
                        (cleaned, "prompted")
                    }
                    VaultPromptReply::Declined => return code_declined_payload(),
                    VaultPromptReply::Unavailable => {
                        return super::vault::prompt_unavailable_payload(
                            "one-time-code",
                            "read the code from your authenticator app or device and \
                             enter it on the page yourself, or retry from an \
                             interactive Hermes session",
                        );
                    }
                }
            }
        };
        if code.is_empty() {
            return code_declined_payload();
        }
        let Some(fills) = code_fills(&plan, &code) else {
            return json!({
                "success": false, "error_type": "code_length_mismatch", "filled_fields": 0,
                "error": "The code length does not match the segmented code fields on \
                          this page. Nothing was written.",
            });
        };
        // Pin again immediately before writing: a human-length
        // prompt may have outlived the page (and the saved item
        // may have been edited under it).
        if let Some(refusal) = self.takeover_refusal() {
            return refusal;
        }
        if let Err(refusal) = self.recheck_binding(&bound).await {
            return refusal;
        }
        match self.fresh_meta(backend_index, handle).await {
            Ok(Some(fresh)) if saved_origins(&fresh).contains(&bound.origin) => {}
            Ok(_) => {
                return json!({
                    "success": false, "error_type": "origin_mismatch",
                    "error": format!(
                        "Refused: the saved item changed before the code was written \
                         and no longer binds {}. Nothing was written.",
                        bound.origin
                    ),
                });
            }
            Err(error) => return backend_failure_payload(&error, backend.display_name()),
        }
        let secret_values = vec![code];
        match self.js_write(&bound, &nonce, &fills, &secret_values).await {
            Ok(0) => {
                return json!({
                    "success": false, "error_type": "fill_not_written", "filled_fields": 0,
                    "error": "No field accepted the write: nothing was filled on this page.",
                });
            }
            Ok(_) => {}
            Err(refusal) => return refusal,
        }
        let landed = match self.poll_verify(&bound, &nonce, &fills).await {
            Ok(landed) => landed,
            Err(refusal) => return refusal,
        };
        json!({
            "success": true, "filled_fields": landed, "origin": bound.origin,
            "source": source,
            "next": "If the page has not advanced on its own, submit the code on the \
                     page yourself.",
        })
    }

    /// Bound-fill orchestration (upstream `browser_vault_fill` +
    /// `_fill_bound_page`). `inspected` receives the binding +
    /// nonce once inspection stamps the page, so the caller can
    /// remove exactly this operation's stamps on every exit.
    async fn fill_inner(
        &self,
        request: &VaultFillRequest,
        inspected: &mut Option<(PageBinding, String)>,
    ) -> Value {
        // Preview pages cannot establish the session/frame/
        // document binding or the takeover fence over their
        // transport: refuse before resolving anything (G2e "If").
        if request.target == VaultTarget::Preview {
            return super::vault::preview_unavailable_payload();
        }
        let handle = request.handle.trim();
        let display_handle = truncate_chars(handle, 128);
        let (backend_index, meta) = match self.lookup_meta(handle).await {
            Ok(Some(found)) => found,
            Ok(None) => {
                return json!({
                    "success": false,
                    "error": format!(
                        "No vault item with handle {display_handle:?}. \
                         Use browser_vault action=list. To save a credential: \
                         run `hermes vault add` in a terminal, or in the desktop \
                         app open Settings → Credential Vault."
                    ),
                });
            }
            Err(error) => {
                let name = self
                    .backends
                    .first()
                    .map(|b| b.display_name().to_owned())
                    .unwrap_or_else(|| "The vault".to_owned());
                return backend_failure_payload(&error, &name);
            }
        };
        let backend = &self.backends[backend_index];
        let allowed = saved_origins(&meta);
        if allowed.is_empty() {
            return json!({
                "success": false, "error_type": "no_origin",
                "error": format!(
                    "Vault item {display_handle:?} has no bound origin; {} items are \
                     filled only on the site they were saved for.",
                    meta.kind.as_str()
                ),
            });
        }
        if let Some(refusal) = self.takeover_refusal() {
            // Nothing resolved yet; drop the filled_fields marker
            // shape matches the write-phase refusal.
            return refusal;
        }
        let Some(bound) = self.driver.select_page(&allowed, meta.kind).await else {
            return json!({
                "success": false,
                "error": "Could not determine the current page origin on the supervised \
                          browser session. Open the page with browser_exec first.",
            });
        };
        if !allowed.contains(&bound.origin) {
            return json!({
                "success": false, "error_type": "origin_mismatch",
                "error": format!(
                    "Refused: current page origin ({}) does not match the vault item's \
                     bound origin(s) ({}). Vault fills only run on the exact origin(s) \
                     the credential was saved for.",
                    bound.origin,
                    allowed.join(", ")
                ),
            });
        }
        // Payment: fresh human consent on the checked origin,
        // always before any resolution (upstream
        // `_confirm_payment_fill`).
        if meta.kind == VaultKind::Payment {
            match self
                .prompt
                .confirm_payment(&super::vault::PaymentConfirmationRequest {
                    label: meta.label.clone(),
                    origin: bound.origin.clone(),
                })
                .await
            {
                VaultPromptReply::Answered(()) => {}
                VaultPromptReply::Declined => {
                    return json!({
                        "success": false, "error_type": "payment_declined",
                        "error": "The user did not confirm filling this payment card. \
                                  Do not retry; ask them instead.",
                    });
                }
                VaultPromptReply::Unavailable => {
                    return super::vault::prompt_unavailable_payload(
                        "payment-confirmation",
                        "confirm filling this card from an interactive Hermes session \
                         or the Desktop app",
                    );
                }
            }
        }
        // Approval may have taken minutes: the page and the
        // takeover fence are rechecked before anything is stamped.
        if let Err(refusal) = self.recheck_binding(&bound).await {
            return refusal;
        }
        if let Some(refusal) = self.takeover_refusal() {
            return refusal;
        }
        let nonce = random_nonce();
        // Record the stamp slot BEFORE inspecting, so every exit
        // below removes this operation's stamps (and only its).
        *inspected = Some((bound.clone(), nonce.clone()));
        let rows = match self.driver.inspect(&bound, &nonce).await {
            Ok(rows) => rows,
            Err(error) => {
                return json!({
                    "success": false,
                    "error": format!(
                        "Could not inspect page inputs: {}",
                        truncate_chars(&error, ERROR_MAX_CHARS)
                    ),
                });
            }
        };
        let raw_controls: Vec<LoginControl> =
            rows.iter().filter_map(LoginControl::from_value).collect();
        let classified: Vec<ClassifiedControl> = raw_controls
            .iter()
            .filter_map(|control| match meta.kind {
                VaultKind::Login => classify_login_control(control),
                _ => classify_checkout_control(control),
            })
            .collect();
        if classified.is_empty() {
            return json!({
                "success": false,
                "error": format!(
                    "No {} form fields were found on the current page.",
                    meta.kind.as_str()
                ),
            });
        }
        // Target selection happens before resolution: only
        // approved (classified, selected) fields ever receive a
        // resolved value.
        let password_target = (meta.kind == VaultKind::Login)
            .then(|| select_password_target(&classified))
            .flatten();
        let identifier_target = if meta.kind == VaultKind::Login {
            meta.identifier
                .as_deref()
                .filter(|id| !id.trim().is_empty())
                .and_then(|_| {
                    identifier_target(
                        &classified,
                        &raw_controls,
                        password_target.as_ref(),
                        meta.identifier_type.as_deref(),
                    )
                })
        } else {
            None
        };
        let mut targets: Vec<TargetSpec> = Vec::new();
        if let Some(target) = &password_target {
            targets.push(target.clone());
        }
        if let Some(target) = &identifier_target {
            targets.push(target.clone());
        }
        if meta.kind != VaultKind::Login {
            targets = select_checkout_targets(&classified, meta.kind);
        }
        if targets.is_empty() {
            return json!({
                "success": false,
                "error": format!(
                    "No fillable {} field matched the saved item on this page.",
                    meta.kind.as_str()
                ),
            });
        }
        // Post-approval recheck: page binding, metadata snapshot
        // and takeover fence must all still hold before resolve.
        if let Err(refusal) = self.recheck_binding(&bound).await {
            return refusal;
        }
        match self.fresh_meta(backend_index, handle).await {
            Ok(Some(fresh))
                if fresh.kind == meta.kind
                    && fresh.identifier == meta.identifier
                    && saved_origins(&fresh).contains(&bound.origin) => {}
            Ok(_) => {
                return json!({
                    "success": false, "error_type": "origin_mismatch",
                    "error": format!(
                        "Refused: the saved item changed before the fill and no longer \
                         binds {}. Nothing was resolved or written.",
                        bound.origin
                    ),
                });
            }
            Err(error) => return backend_failure_payload(&error, backend.display_name()),
        }
        if let Some(refusal) = self.takeover_refusal() {
            return refusal;
        }
        if backend.needs_unlock() && !backend.is_unlocked() {
            return backend_failure_payload(&CredentialVaultError::Locked, backend.display_name());
        }
        let secret = match self.resolve_with(backend_index, handle).await {
            Ok(secret) => secret,
            Err(error) => return backend_failure_payload(&error, backend.display_name()),
        };
        let fills = build_fill_values(&meta, &secret, &targets, &raw_controls);
        if fills.is_empty() {
            return json!({
                "success": false, "error_type": "fill_not_written", "filled_fields": 0,
                "error": "No field accepted the write: nothing was filled on this page.",
            });
        }
        let identifier_filled = fills.iter().any(|f| f.token != "current-password");
        self.write_and_verify(
            &bound,
            &nonce,
            &meta,
            backend.name(),
            &fills,
            identifier_filled,
        )
        .await
    }

    /// JS-write one batch of fills on the bound page; returns the
    /// page-reported written count or the refusal payload
    /// (scrubbed, capped — upstream `_js_write`).
    async fn js_write(
        &self,
        bound: &PageBinding,
        nonce: &str,
        fills: &[FillValue],
        secret_values: &[String],
    ) -> Result<usize, Value> {
        let expression = build_fill_js(fills, &bound.origin, nonce);
        match self.driver.eval_secret(bound, &expression).await {
            Err(error) => Err(json!({
                "success": false, "error_type": "eval_failed",
                "error": scrub_secrets(&error, secret_values),
            })),
            Ok(value) => {
                if value.get("refused").and_then(Value::as_str) == Some("origin_changed") {
                    let found = value
                        .get("found")
                        .and_then(Value::as_str)
                        .unwrap_or("unknown");
                    return Err(json!({
                        "success": false, "error_type": "origin_changed", "filled_fields": 0,
                        "error": format!(
                            "Refused: the page navigated away from the bound origin ({}) \
                             before the fill could run (now on {}). Nothing was written.",
                            bound.origin,
                            truncate_chars(found, ERROR_MAX_CHARS)
                        ),
                    }));
                }
                Ok(value.get("filled").and_then(Value::as_u64).unwrap_or(0) as usize)
            }
        }
    }

    /// Write approved fills and verify by read-back (upstream
    /// `_trusted_typing_fill` + `_js_write` + `_read_back`):
    /// JS fills (password/card/address/select) go by the guarded
    /// stamped write; the login identifier goes focus-asserted
    /// trusted typing on the pinned session (a `frame_on_page`
    /// refusal falls back to the guarded JS write for that field
    /// only — never a keystroke into an unasserted focus). Nothing
    /// here clicks submit, and a page change aborts instead of
    /// re-running.
    async fn write_and_verify(
        &self,
        bound: &PageBinding,
        nonce: &str,
        meta: &VaultItemMeta,
        backend_name: &str,
        fills: &[FillValue],
        identifier_filled: bool,
    ) -> Value {
        let secret_values: Vec<String> = fills
            .iter()
            .map(|f| f.value.clone())
            .filter(|v| !v.is_empty())
            .collect();
        if let Some(refusal) = self.takeover_refusal() {
            return refusal;
        }
        if let Err(refusal) = self.recheck_binding(bound).await {
            return refusal;
        }
        let js_fills: Vec<FillValue> = fills
            .iter()
            .filter(|f| !f.trusted_typable)
            .cloned()
            .collect();
        let type_fills: Vec<FillValue> = fills
            .iter()
            .filter(|f| f.trusted_typable)
            .cloned()
            .collect();
        let mut written: usize = 0;
        if !js_fills.is_empty() {
            match self.js_write(bound, nonce, &js_fills, &secret_values).await {
                Ok(count) => written += count,
                Err(refusal) => return refusal,
            }
        }
        for fill in &type_fills {
            let focus = match self
                .driver
                .eval_secret(bound, &build_focus_js(fill, nonce, &bound.origin, true))
                .await
            {
                Ok(value) => value,
                Err(error) => {
                    return json!({
                        "success": false, "error_type": "eval_failed", "filled_fields": 0,
                        "error": scrub_secrets(&error, &secret_values),
                    });
                }
            };
            match focus.get("refused").and_then(Value::as_str) {
                Some("origin_changed") => {
                    return json!({
                        "success": false, "error_type": "origin_changed", "filled_fields": 0,
                        "error": format!(
                            "Refused: the page navigated away from the bound origin ({}) \
                             while the value was being typed. Nothing further was typed.",
                            bound.origin
                        ),
                    });
                }
                Some("frame_on_page") => {
                    // A frame can steal the keystroke: the stamped,
                    // origin-guarded JS write addresses the control
                    // itself, so it stays safe where typing is not.
                    match self
                        .js_write(bound, nonce, std::slice::from_ref(fill), &secret_values)
                        .await
                    {
                        Ok(count) => written += count,
                        Err(refusal) => return refusal,
                    }
                    continue;
                }
                Some(_) | None
                    if focus.get("focused").and_then(Value::as_u64) != Some(fill.index as u64) =>
                {
                    return json!({
                        "success": false, "error_type": "focus_lost", "filled_fields": 0,
                        "error": "Refused: focus moved off the target field before the \
                                  value could be typed. Nothing further was typed.",
                    });
                }
                _ => {}
            }
            // Same write-time admissions as every secret script:
            // takeover fence and binding recheck immediately
            // before the keystroke leaves this process.
            if let Some(refusal) = self.takeover_refusal() {
                return refusal;
            }
            if let Err(refusal) = self.recheck_binding(bound).await {
                return refusal;
            }
            if let Err(error) = self.driver.insert_text(bound, &fill.value).await {
                return json!({
                    "success": false, "error_type": "fill_unverified", "filled_fields": 0,
                    "error": format!(
                        "The browser refused the trusted input for one field: {}",
                        scrub_secrets(&error, &secret_values)
                    ),
                });
            }
            written += 1;
        }
        if written == 0 {
            return json!({
                "success": false, "error_type": "fill_not_written", "filled_fields": 0,
                "error": "No field accepted the write: nothing was filled on this page.",
            });
        }
        // Read-back polling: counts only (see `poll_verify`).
        let landed = match self.poll_verify(bound, nonce, fills).await {
            Ok(landed) => landed,
            Err(refusal) => return refusal,
        };
        let mut out = json!({
            "success": true, "filled_fields": landed, "backend": backend_name,
            "kind": meta.kind.as_str(), "origin": bound.origin,
        });
        if meta.kind == VaultKind::Login {
            out["identifier_filled"] = json!(identifier_filled);
            out["next"] = json!(login_next(meta, identifier_filled));
        } else {
            let mut tokens: Vec<String> = fills.iter().map(|f| f.token.clone()).collect();
            tokens.sort();
            tokens.dedup();
            out["fields"] = json!(tokens);
        }
        out
    }

    /// Read-back polling shared by credential and code writes
    /// (upstream `_read_back`): counts only, origin re-asserted in
    /// every script, binding rechecked every poll. A value is
    /// trusted only once every field held it for a continuous
    /// stability window. `Err` carries the refusal payload.
    async fn poll_verify(
        &self,
        bound: &PageBinding,
        nonce: &str,
        fills: &[FillValue],
    ) -> Result<usize, Value> {
        let expected = fills.len();
        let started = Instant::now();
        let mut held_since: Option<Instant> = None;
        let (landed, reverted) = loop {
            tokio::time::sleep(VERIFY_INTERVAL).await;
            if let Some(refusal) = self.takeover_refusal() {
                return Err(refusal);
            }
            self.recheck_binding(bound).await?;
            let verified = match self
                .driver
                .eval_secret(
                    bound,
                    &build_fill_verify_js(fills, nonce, &bound.origin, false),
                )
                .await
            {
                Ok(value) => value,
                Err(_) => {
                    return Err(json!({
                        "success": false, "error_type": "fill_unverified", "filled_fields": 0,
                        "error": "The page could not be read back; treating the fill as \
                                  failed rather than claiming it landed.",
                    }));
                }
            };
            if verified.get("refused").and_then(Value::as_str) == Some("origin_changed") {
                return Err(json!({
                    "success": false, "error_type": "origin_changed", "filled_fields": 0,
                    "error": format!(
                        "The page left the bound origin ({}) before the fill could be \
                         read back; treating it as failed.",
                        bound.origin
                    ),
                }));
            }
            let landed_now = verified.get("landed").and_then(Value::as_u64).unwrap_or(0) as usize;
            let reverted_now = verified
                .get("reverted")
                .and_then(Value::as_u64)
                .unwrap_or(0) as usize;
            let now = Instant::now();
            if landed_now < expected {
                held_since = None;
                if now.duration_since(started) >= VERIFY_CEILING {
                    break (landed_now, reverted_now);
                }
                continue;
            }
            let held = *held_since.get_or_insert(now);
            if now.duration_since(held) >= VERIFY_STABLE {
                break (landed_now, reverted_now);
            }
        };
        if landed < expected {
            return Err(json!({
                "success": false, "error_type": "fill_reverted", "filled_fields": 0,
                "error": format!(
                    "The page did not keep the value: {reverted} of {expected} field(s) \
                     reverted or were re-rendered. Nothing is filled."
                ),
            }));
        }
        Ok(landed)
    }
}

#[async_trait]
impl VaultFill for BoundVaultFill {
    async fn fill(&self, request: &VaultFillRequest) -> Value {
        let mut inspected: Option<(PageBinding, String)> = None;
        let out = self.fill_inner(request, &mut inspected).await;
        if let Some((binding, nonce)) = &inspected {
            self.driver.unstamp(binding, nonce).await;
        }
        out
    }

    async fn enter_code(&self, request: &VaultEnterCodeRequest) -> Value {
        let mut inspected: Option<(PageBinding, String)> = None;
        let out = self.enter_code_inner(request, &mut inspected).await;
        if let Some((binding, nonce)) = &inspected {
            self.driver.unstamp(binding, nonce).await;
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Production driver over the shared CDP session
// ---------------------------------------------------------------------------

/// Form-presence probe per kind (upstream `_TAB_PROBES`): truthy
/// when a rendered control the fill could use exists in the
/// document or any open shadow root.
const PROBE_JS: &str = r#"((s) => { const shown = (e) => { const st = getComputedStyle(e); return st.display !== 'none' && st.visibility !== 'hidden' && e.getClientRects().length !== 0; }; const w = (r) => Array.from(r.querySelectorAll(s)).some(shown) || Array.from(r.querySelectorAll('*')).some((e) => e.shadowRoot && w(e.shadowRoot)); return w(document); })(__SEL__)"#;

fn probe_js(kind: VaultKind) -> String {
    let selector = match kind {
        VaultKind::Login => "input[type=password]",
        VaultKind::Payment => {
            "input[autocomplete^=cc-], [name*=card i], [placeholder*=card i], [name*=cvc i], [name*=cvv i]"
        }
        VaultKind::Address => {
            "input[autocomplete^=address-], [autocomplete=postal-code], [name*=address i], [name*=zip i], [name*=postal i]"
        }
    };
    PROBE_JS.replace("__SEL__", &js_string(selector))
}

/// OTP-presence probe for code-page selection (G2f): a rendered
/// one-time-code control in the document or any open shadow root.
fn code_probe_js() -> String {
    let selector = "input[autocomplete~=\"one-time-code\"], input[name*=otp i], \
                    input[name*=code i], input[placeholder*=code i], \
                    input[aria-label*=code i]";
    PROBE_JS.replace("__SEL__", &js_string(selector))
}

/// `Runtime.evaluate` over a bound session returning the value
/// only. Secret-bearing expressions run inside an in-page
/// try/catch answering a fixed failure marker, so a page
/// exception (whose text can quote the script) never reaches a
/// Rust error string. `awaitPromise` stays off: a page-defined
/// `then` must never answer for a vault verdict.
async fn eval_value(
    session: &CdpSession,
    sid: &str,
    expression: &str,
    deadline: Instant,
    wrap_secret: bool,
) -> Result<Value, String> {
    let expr = if wrap_secret {
        format!(
            "(() => {{ try {{ return ({expression}); }} catch (_) {{ \
             return {{ __proto__: null, hermes_vault_eval_failed: true }}; }} }})()"
        )
    } else {
        expression.to_owned()
    };
    let result = session
        .call(
            Some(sid),
            "Runtime.evaluate",
            json!({ "expression": expr, "returnByValue": true, "awaitPromise": false }),
            deadline,
        )
        .await
        .map_err(|_| EVAL_FAILED_ERROR.to_owned())?;
    if result.get("exceptionDetails").is_some() {
        return Err(EVAL_FAILED_ERROR.to_owned());
    }
    let value = result
        .get("result")
        .and_then(|r| r.get("value"))
        .cloned()
        .unwrap_or(Value::Null);
    if value
        .get("hermes_vault_eval_failed")
        .and_then(Value::as_bool)
        == Some(true)
    {
        return Err(EVAL_FAILED_ERROR.to_owned());
    }
    Ok(value)
}

/// Normalized origin of a session's page, or `None` when
/// unreadable (blank page, evaluate failure, unparseable href).
async fn read_origin(session: &CdpSession, sid: &str, deadline: Instant) -> Option<String> {
    let value = eval_value(session, sid, "window.location.href", deadline, false)
        .await
        .ok()?;
    super::vault::origin_from_href(&value)
}

/// Production [`VaultPageDriver`] over the shared
/// [`super::dialogs::BrowserSession`]: selects the bound page by
/// scanning page targets on the authenticated session (current
/// page first), attaches flatten sessions, and pins every script
/// to the bound session id. Secret errors are fixed generic
/// text; nothing evaluated is ever logged.
pub struct CdpVaultPage {
    session: super::dialogs::BrowserSession,
    cdp_ws_url: Option<String>,
    settings: super::dialogs::DialogSettings,
    timeout: Duration,
}

impl CdpVaultPage {
    pub fn new(
        session: super::dialogs::BrowserSession,
        cdp_ws_url: Option<String>,
        settings: super::dialogs::DialogSettings,
        timeout: Duration,
    ) -> Self {
        Self {
            session,
            cdp_ws_url,
            settings,
            timeout,
        }
    }

    fn deadline(&self) -> Instant {
        Instant::now() + self.timeout
    }

    fn binding(session: &CdpSession, target_id: &str, sid: &str, origin: String) -> PageBinding {
        PageBinding {
            target_id: target_id.to_owned(),
            session_id: sid.to_owned(),
            main_frame_id: session.main_frame_of_session(sid),
            document_generation: session.document_generation(sid),
            origin,
        }
    }
}

impl CdpVaultPage {
    /// Scan page targets and pick the bound page by `probe`.
    async fn select_page_with_probe(
        &self,
        allowed_origins: &[String],
        probe: &str,
    ) -> Option<PageBinding> {
        let session = self
            .session
            .ensure_connected(
                self.cdp_ws_url.as_deref(),
                self.settings,
                super::BROWSER_VAULT_NAME,
                self.timeout,
            )
            .await
            .ok()?;
        let deadline = self.deadline();
        let targets = session
            .call(None, "Target.getTargets", json!({}), deadline)
            .await
            .ok()?;
        let mut page_targets: Vec<String> = targets
            .get("targetInfos")
            .and_then(Value::as_array)
            .map(|infos| {
                infos
                    .iter()
                    .filter(|t| t.get("type").and_then(Value::as_str) == Some("page"))
                    .filter_map(|t| t.get("targetId").and_then(Value::as_str).map(str::to_owned))
                    .collect()
            })
            .unwrap_or_default();
        let current_sid = self.session.page_session_id().await;
        let current_target = current_sid
            .as_deref()
            .and_then(|sid| session.target_of_session(sid));
        if let Some(current) = &current_target {
            page_targets.retain(|t| t != current);
            page_targets.insert(0, current.clone());
        }
        let mut candidates: Vec<(PageBinding, bool)> = Vec::new();
        for target_id in page_targets.into_iter().take(MAX_PAGE_TARGETS) {
            let sid = if current_target.as_deref() == Some(target_id.as_str()) {
                match &current_sid {
                    Some(sid) => sid.clone(),
                    None => match session.attach_to_target(&target_id, deadline).await {
                        Ok(sid) => sid,
                        Err(_) => continue,
                    },
                }
            } else {
                match session.attach_to_target(&target_id, deadline).await {
                    Ok(sid) => sid,
                    Err(_) => continue,
                }
            };
            let Some(origin) = read_origin(&session, &sid, deadline).await else {
                continue;
            };
            let probe_ok = eval_value(&session, &sid, probe, deadline, false)
                .await
                .map(|v| v.as_bool() == Some(true))
                .unwrap_or(false);
            candidates.push((Self::binding(&session, &target_id, &sid, origin), probe_ok));
        }
        pick_page_binding(&candidates, allowed_origins, current_sid.as_deref())
    }
}

#[async_trait]
impl VaultPageDriver for CdpVaultPage {
    async fn select_page(
        &self,
        allowed_origins: &[String],
        kind: VaultKind,
    ) -> Option<PageBinding> {
        self.select_page_with_probe(allowed_origins, &probe_js(kind))
            .await
    }

    async fn select_code_page(&self, allowed_origins: &[String]) -> Option<PageBinding> {
        self.select_page_with_probe(allowed_origins, &code_probe_js())
            .await
    }

    async fn binding_now(&self, bound: &PageBinding) -> Option<PageBinding> {
        let session = self.session.live_session().await?;
        if session.is_closed() {
            return None;
        }
        let target_id = session.target_of_session(&bound.session_id)?;
        if session.is_target_closed(&target_id) {
            return None;
        }
        let origin = read_origin(&session, &bound.session_id, self.deadline()).await?;
        Some(Self::binding(
            &session,
            &target_id,
            &bound.session_id,
            origin,
        ))
    }

    async fn inspect(&self, binding: &PageBinding, nonce: &str) -> Result<Vec<Value>, String> {
        let session = self
            .session
            .live_session()
            .await
            .ok_or_else(|| "evaluate failed".to_owned())?;
        let value = eval_value(
            &session,
            &binding.session_id,
            &build_inspection_js(nonce),
            self.deadline(),
            false,
        )
        .await
        .map_err(|_| "evaluate failed".to_owned())?;
        let text = value.as_str().ok_or_else(|| "evaluate failed".to_owned())?;
        let parsed: Value = serde_json::from_str(text)
            .map_err(|_| "inspection returned no usable controls".to_owned())?;
        parsed
            .as_array()
            .cloned()
            .ok_or_else(|| "inspection returned no usable controls".to_owned())
    }

    async fn eval_secret(&self, binding: &PageBinding, expression: &str) -> Result<Value, String> {
        let session = self
            .session
            .live_session()
            .await
            .ok_or_else(|| EVAL_FAILED_ERROR.to_owned())?;
        eval_value(
            &session,
            &binding.session_id,
            expression,
            self.deadline(),
            true,
        )
        .await
        .map_err(|_| EVAL_FAILED_ERROR.to_owned())
    }

    async fn insert_text(&self, binding: &PageBinding, text: &str) -> Result<(), String> {
        let session = self
            .session
            .live_session()
            .await
            .ok_or_else(|| "trusted input refused".to_owned())?;
        session
            .call(
                Some(&binding.session_id),
                "Input.insertText",
                json!({ "text": text }),
                self.deadline(),
            )
            .await
            .map(|_| ())
            .map_err(|_| "trusted input refused".to_owned())
    }

    async fn unstamp(&self, binding: &PageBinding, nonce: &str) {
        if let Some(session) = self.session.live_session().await {
            let _ = eval_value(
                &session,
                &binding.session_id,
                &build_unstamp_js(nonce),
                self.deadline(),
                false,
            )
            .await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::browser_exec::vault::{
        CodeRequest, NoVaultPrompt, PaymentConfirmationRequest, SaveLoginAnswer, SaveLoginRequest,
        UnlockRequest, VaultEnterCodeRequest,
    };
    use secrecy::SecretString;
    use std::collections::BTreeMap;
    use std::sync::Mutex as StdMutex;
    use std::sync::atomic::{AtomicBool, AtomicUsize};

    const PASSWORD: &str = "s3cr3t-p@ssw0rd-9917";
    const CARD: &str = "4111111111111111";

    fn secret(value: &str) -> SecretString {
        SecretString::new(value.to_owned().into_boxed_str())
    }

    fn binding(target: &str, session: &str, origin: &str, generation: u64) -> PageBinding {
        PageBinding {
            target_id: target.to_owned(),
            session_id: session.to_owned(),
            main_frame_id: Some(format!("frame-{target}")),
            document_generation: generation,
            origin: origin.to_owned(),
        }
    }

    fn login_meta() -> VaultItemMeta {
        VaultItemMeta {
            handle: "vault_0123456789ab".to_owned(),
            label: "Example".to_owned(),
            kind: VaultKind::Login,
            origin: Some("https://example.com".to_owned()),
            allowed_origins: Vec::new(),
            identifier: Some("user@example.com".to_owned()),
            identifier_type: Some("email".to_owned()),
            has_otp: false,
        }
    }

    fn payment_meta() -> VaultItemMeta {
        VaultItemMeta {
            handle: "vault_pay123456789".to_owned(),
            label: "Visa".to_owned(),
            kind: VaultKind::Payment,
            origin: Some("https://shop.example.com".to_owned()),
            allowed_origins: Vec::new(),
            identifier: None,
            identifier_type: None,
            has_otp: false,
        }
    }

    /// Instrumented backend: counts every resolution.
    struct CountingBackend {
        meta: VaultItemMeta,
        resolve_calls: Arc<AtomicUsize>,
    }

    impl CountingBackend {
        fn counted_resolve(&self) -> Result<VaultSecret, CredentialVaultError> {
            self.resolve_calls.fetch_add(1, Ordering::SeqCst);
            match self.meta.kind {
                VaultKind::Login => VaultSecret::login(secret(PASSWORD), None),
                VaultKind::Payment => {
                    let mut fields = BTreeMap::new();
                    fields.insert("card_number".to_owned(), secret(CARD));
                    fields.insert("exp_month".to_owned(), secret("12"));
                    fields.insert("exp_year".to_owned(), secret("2030"));
                    fields.insert("cvc".to_owned(), secret("314"));
                    VaultSecret::payment(fields)
                }
                VaultKind::Address => {
                    let mut fields = BTreeMap::new();
                    fields.insert("address_line1".to_owned(), secret("1 Main St"));
                    fields.insert("city".to_owned(), secret("Springfield"));
                    fields.insert("postal_code".to_owned(), secret("12345"));
                    fields.insert("country".to_owned(), secret("US"));
                    VaultSecret::address(fields)
                }
            }
        }
    }

    impl VaultBackend for CountingBackend {
        fn name(&self) -> &str {
            "local"
        }
        fn display_name(&self) -> &str {
            "Hermes vault"
        }
        fn list_items(&self) -> Result<Vec<VaultItemMeta>, CredentialVaultError> {
            Ok(vec![self.meta.clone()])
        }
        fn metadata_item(
            &self,
            handle: &str,
        ) -> Result<Option<VaultItemMeta>, CredentialVaultError> {
            Ok((self.meta.handle == handle).then(|| self.meta.clone()))
        }
        fn resolve_secret(&self, _handle: &str) -> Result<VaultSecret, CredentialVaultError> {
            self.counted_resolve()
        }
    }

    #[derive(Default)]
    struct FakeCalls {
        selects: usize,
        inspect_nonces: Vec<String>,
        eval_exprs: Vec<String>,
        inserts: Vec<String>,
        unstamps: Vec<String>,
    }

    struct FakeDriver {
        tabs: Vec<(PageBinding, bool)>,
        current_session: Option<String>,
        inspect_rows: Vec<Value>,
        fill_value: Value,
        verify_value: Value,
        focus_value: Value,
        calls: Arc<StdMutex<FakeCalls>>,
        inspected: Arc<AtomicBool>,
        pending_mutation: Option<PageBinding>,
        mutation: Arc<StdMutex<Option<PageBinding>>>,
    }

    impl FakeDriver {
        fn login_page() -> Self {
            Self {
                tabs: vec![(binding("T1", "S1", "https://example.com", 7), true)],
                current_session: Some("S1".to_owned()),
                inspect_rows: vec![
                    json!({ "autocomplete": "username", "formIndex": 0, "index": 0,
                            "label": "Email", "name": "email", "type": "email", "maxLength": null }),
                    json!({ "autocomplete": "current-password", "formIndex": 0, "index": 1,
                            "label": "Password", "name": "password", "type": "password", "maxLength": null }),
                ],
                fill_value: json!({ "filled": 1 }),
                verify_value: json!({ "landed": 2, "reverted": 0, "missing": [] }),
                focus_value: json!({ "focused": 0 }),
                calls: Arc::new(StdMutex::new(FakeCalls::default())),
                inspected: Arc::new(AtomicBool::new(false)),
                pending_mutation: None,
                mutation: Arc::new(StdMutex::new(None)),
            }
        }

        fn checkout_page() -> Self {
            let mut driver = Self::login_page();
            driver.tabs = vec![(binding("T1", "S1", "https://shop.example.com", 3), true)];
            driver.inspect_rows = vec![
                json!({ "autocomplete": "cc-number", "formIndex": 0, "index": 0,
                        "label": "Card number", "name": "cc", "type": "text", "maxLength": null }),
                json!({ "autocomplete": "cc-exp-month", "formIndex": 0, "index": 1,
                        "label": "Month", "name": "ccmonth", "type": "text", "maxLength": null }),
                json!({ "autocomplete": "cc-exp-year", "formIndex": 0, "index": 2,
                        "label": "Year", "name": "ccyear", "type": "text", "maxLength": null }),
                json!({ "autocomplete": "cc-csc", "formIndex": 0, "index": 3,
                        "label": "CVC", "name": "cvc", "type": "text", "maxLength": null }),
            ];
            driver.fill_value = json!({ "filled": 4 });
            driver.verify_value = json!({ "landed": 4, "reverted": 0, "missing": [] });
            driver
        }

        fn segmented_code_page() -> Self {
            let mut driver = Self::login_page();
            driver.inspect_rows = (0..6)
                .map(|i| {
                    json!({
                        "autocomplete": if i == 0 { "one-time-code" } else { "" },
                        "formIndex": 0, "index": i,
                        "label": format!("Verification code digit {}", i + 1),
                        "name": "otp", "type": "text", "maxLength": 1,
                    })
                })
                .collect();
            driver.fill_value = json!({ "filled": 6 });
            driver.verify_value = json!({ "landed": 6, "reverted": 0, "missing": [] });
            driver
        }

        fn single_code_page() -> Self {
            let mut driver = Self::login_page();
            driver.inspect_rows = vec![json!({
                "autocomplete": "one-time-code", "formIndex": 0, "index": 0,
                "label": "Verification code", "name": "otp", "type": "text", "maxLength": 6,
            })];
            driver.fill_value = json!({ "filled": 1 });
            driver.verify_value = json!({ "landed": 1, "reverted": 0, "missing": [] });
            driver
        }
    }

    #[async_trait]
    impl VaultPageDriver for FakeDriver {
        async fn select_page(
            &self,
            allowed_origins: &[String],
            _kind: VaultKind,
        ) -> Option<PageBinding> {
            self.calls.lock().unwrap().selects += 1;
            pick_page_binding(&self.tabs, allowed_origins, self.current_session.as_deref())
        }

        async fn binding_now(&self, bound: &PageBinding) -> Option<PageBinding> {
            if self.inspected.load(Ordering::SeqCst)
                && let Some(m) = self.mutation.lock().unwrap().clone()
            {
                return Some(m);
            }
            self.tabs
                .iter()
                .find(|(b, _)| b.session_id == bound.session_id)
                .map(|(b, _)| b.clone())
                .or_else(|| Some(bound.clone()))
        }

        async fn inspect(&self, _binding: &PageBinding, nonce: &str) -> Result<Vec<Value>, String> {
            self.calls
                .lock()
                .unwrap()
                .inspect_nonces
                .push(nonce.to_owned());
            self.inspected.store(true, Ordering::SeqCst);
            if let Some(m) = &self.pending_mutation {
                *self.mutation.lock().unwrap() = Some(m.clone());
            }
            Ok(self.inspect_rows.clone())
        }

        async fn eval_secret(
            &self,
            _binding: &PageBinding,
            expression: &str,
        ) -> Result<Value, String> {
            self.calls
                .lock()
                .unwrap()
                .eval_exprs
                .push(expression.to_owned());
            if expression.contains("let landed = 0") {
                Ok(self.verify_value.clone())
            } else if expression.contains("const f = fills[0]") {
                Ok(self.focus_value.clone())
            } else {
                Ok(self.fill_value.clone())
            }
        }

        async fn insert_text(&self, _binding: &PageBinding, text: &str) -> Result<(), String> {
            self.calls.lock().unwrap().inserts.push(text.to_owned());
            Ok(())
        }

        async fn unstamp(&self, _binding: &PageBinding, nonce: &str) {
            self.calls.lock().unwrap().unstamps.push(nonce.to_owned());
        }
    }

    struct FakePrompt {
        payment_reply: VaultPromptReply<()>,
        payment_origins: Arc<StdMutex<Vec<String>>>,
    }

    #[async_trait]
    impl VaultPrompt for FakePrompt {
        fn can_prompt(&self) -> bool {
            true
        }
        async fn save_login_prompt(
            &self,
            _request: &SaveLoginRequest,
        ) -> VaultPromptReply<SaveLoginAnswer> {
            VaultPromptReply::Declined
        }
        async fn code_prompt(&self, _request: &CodeRequest) -> VaultPromptReply<SecretString> {
            VaultPromptReply::Declined
        }
        async fn unlock_prompt(&self, _request: &UnlockRequest) -> VaultPromptReply<SecretString> {
            VaultPromptReply::Declined
        }
        async fn confirm_payment(
            &self,
            request: &PaymentConfirmationRequest,
        ) -> VaultPromptReply<()> {
            self.payment_origins
                .lock()
                .unwrap()
                .push(request.origin.clone());
            self.payment_reply.clone()
        }
    }

    struct Fence(bool);

    impl VaultTakeoverFence for Fence {
        fn human_has_control(&self) -> bool {
            self.0
        }
    }

    fn fill_with(
        meta: VaultItemMeta,
        driver: FakeDriver,
        prompt: Arc<FakePrompt>,
        taken_over: bool,
    ) -> (BoundVaultFill, Arc<AtomicUsize>, Arc<StdMutex<FakeCalls>>) {
        let resolve_calls = Arc::new(AtomicUsize::new(0));
        let calls = driver.calls.clone();
        let backend = Arc::new(CountingBackend {
            meta,
            resolve_calls: resolve_calls.clone(),
        });
        let fill = BoundVaultFill::new(
            vec![backend],
            prompt,
            Arc::new(driver),
            Arc::new(Fence(taken_over)),
        );
        (fill, resolve_calls, calls)
    }

    fn request(handle: &str) -> VaultFillRequest {
        VaultFillRequest {
            handle: handle.to_owned(),
            target: VaultTarget::Browser,
        }
    }

    #[tokio::test]
    async fn vault_origin_mismatch_never_resolves_credential() {
        let mut driver = FakeDriver::login_page();
        driver.tabs = vec![(binding("T1", "S1", "https://evil.example.com", 7), true)];
        let prompt = Arc::new(FakePrompt {
            payment_reply: VaultPromptReply::Declined,
            payment_origins: Arc::new(StdMutex::new(Vec::new())),
        });
        let (fill, resolves, calls) = fill_with(login_meta(), driver, prompt, false);

        let out = fill.fill(&request("vault_0123456789ab")).await;
        assert_eq!(out["success"], false, "{out}");
        assert_eq!(out["error_type"], "origin_mismatch", "{out}");
        assert_eq!(
            resolves.load(Ordering::SeqCst),
            0,
            "origin mismatch must never resolve"
        );
        let calls = calls.lock().unwrap();
        assert!(
            calls.eval_exprs.is_empty(),
            "no script ran: {:?}",
            calls.eval_exprs
        );
        assert!(calls.inserts.is_empty(), "no typing: {:?}", calls.inserts);
    }

    #[tokio::test]
    async fn vault_two_tabs_and_same_origin_navigation_reject_stale_binding() {
        // Two tabs: the driven tab is on the wrong origin; the
        // bound tab holds the login form. Selection picks the
        // bound tab and the fill lands there.
        let mut driver = FakeDriver::login_page();
        driver.tabs = vec![
            (binding("T1", "S1", "https://other.example.com", 1), true),
            (binding("T2", "S2", "https://example.com", 4), true),
        ];
        let prompt = Arc::new(FakePrompt {
            payment_reply: VaultPromptReply::Declined,
            payment_origins: Arc::new(StdMutex::new(Vec::new())),
        });
        let (fill, resolves, _calls) = fill_with(login_meta(), driver, prompt.clone(), false);
        let out = fill.fill(&request("vault_0123456789ab")).await;
        assert_eq!(out["success"], true, "bound tab fill: {out}");
        assert_eq!(out["origin"], "https://example.com", "{out}");
        assert_eq!(resolves.load(Ordering::SeqCst), 1, "{out}");

        // Same-origin navigation after inspection: generation
        // moves, origin does not. The stale binding must refuse
        // before resolution and never re-run the write.
        let mut driver = FakeDriver::login_page();
        driver.pending_mutation = Some(binding("T1", "S1", "https://example.com", 8));
        let (fill, resolves, calls) = fill_with(login_meta(), driver, prompt, false);
        let out = fill.fill(&request("vault_0123456789ab")).await;
        assert_eq!(out["success"], false, "{out}");
        assert_eq!(out["error_type"], "origin_changed", "{out}");
        assert_eq!(
            resolves.load(Ordering::SeqCst),
            0,
            "stale binding must never resolve"
        );
        let calls = calls.lock().unwrap();
        assert!(
            calls
                .eval_exprs
                .iter()
                .all(|e| !e.contains("let filled = 0")),
            "fill script never ran: {:?}",
            calls.eval_exprs
        );
        assert_eq!(
            calls.unstamps.len(),
            1,
            "own stamps removed: {:?}",
            calls.unstamps
        );
    }

    #[tokio::test]
    async fn vault_fill_counts_without_values_or_submit() {
        let prompt = Arc::new(FakePrompt {
            payment_reply: VaultPromptReply::Declined,
            payment_origins: Arc::new(StdMutex::new(Vec::new())),
        });
        let (fill, resolves, calls) =
            fill_with(login_meta(), FakeDriver::login_page(), prompt, false);

        let out = fill.fill(&request("vault_0123456789ab")).await;
        assert_eq!(out["success"], true, "{out}");
        assert_eq!(out["filled_fields"], 2, "{out}");
        assert_eq!(out["kind"], "login", "{out}");
        assert_eq!(out["origin"], "https://example.com", "{out}");
        assert_eq!(out["identifier_filled"], true, "{out}");
        assert!(
            out["next"].as_str().unwrap().contains("enter_code"),
            "upstream next guidance: {out}"
        );
        assert_eq!(resolves.load(Ordering::SeqCst), 1, "{out}");
        let rendered = out.to_string();
        assert!(!rendered.contains(PASSWORD), "password in output: {out}");
        assert!(!rendered.contains("user@example.com"), "{out}");

        let calls = calls.lock().unwrap();
        // Identifier travels only the pinned typed path; the
        // password never does.
        assert_eq!(calls.inserts, vec!["user@example.com".to_owned()]);
        // No script clicks or submits anything.
        for expr in &calls.eval_exprs {
            assert!(!expr.contains(".click()"), "submit click in script");
            assert!(!expr.contains(".submit("), "form submit in script");
        }
        // The JS write carries the native setter and asserts the
        // origin in the same script/document.
        let fill_expr = calls
            .eval_exprs
            .iter()
            .find(|e| e.contains("let filled = 0"))
            .expect("fill script ran");
        assert!(
            fill_expr.contains("HTMLInputElement.prototype"),
            "native setter used"
        );
        assert!(
            fill_expr.contains("window.location.origin !=="),
            "in-script origin guard"
        );
        assert_eq!(calls.inspect_nonces.len(), 1, "{:?}", calls.inspect_nonces);
        assert_eq!(
            calls.unstamps,
            vec![calls.inspect_nonces[0].clone()],
            "only this operation's stamps removed"
        );
    }

    #[tokio::test]
    async fn vault_checkout_requires_fresh_payment_consent() {
        for reply in [VaultPromptReply::Declined, VaultPromptReply::Unavailable] {
            let origins = Arc::new(StdMutex::new(Vec::new()));
            let prompt = Arc::new(FakePrompt {
                payment_reply: reply,
                payment_origins: origins.clone(),
            });
            let (fill, resolves, calls) =
                fill_with(payment_meta(), FakeDriver::checkout_page(), prompt, false);
            let out = fill.fill(&request("vault_pay123456789")).await;
            assert_eq!(out["success"], false, "{out}");
            assert!(
                ["payment_declined", "prompt_unavailable"]
                    .contains(&out["error_type"].as_str().unwrap()),
                "consent refusal named: {out}"
            );
            assert_eq!(
                resolves.load(Ordering::SeqCst),
                0,
                "no consent, no resolution"
            );
            assert!(
                calls.lock().unwrap().eval_exprs.is_empty(),
                "nothing written without consent"
            );
            assert_eq!(
                origins.lock().unwrap().as_slice(),
                ["https://shop.example.com"],
                "consent asked on the checked origin"
            );
        }

        // Fresh consent on the checked origin: resolve once, fill
        // the checkout fields, report tokens/counts only.
        let prompt = Arc::new(FakePrompt {
            payment_reply: VaultPromptReply::Answered(()),
            payment_origins: Arc::new(StdMutex::new(Vec::new())),
        });
        let (fill, resolves, calls) =
            fill_with(payment_meta(), FakeDriver::checkout_page(), prompt, false);
        let out = fill.fill(&request("vault_pay123456789")).await;
        assert_eq!(out["success"], true, "{out}");
        assert_eq!(out["filled_fields"], 4, "{out}");
        assert_eq!(out["kind"], "payment", "{out}");
        let fields: Vec<&str> = out["fields"]
            .as_array()
            .expect("fields")
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert!(fields.contains(&"cc-number"), "{out}");
        assert!(fields.contains(&"cc-csc"), "{out}");
        let rendered = out.to_string();
        assert!(!rendered.contains(CARD), "card in output: {out}");
        assert!(!rendered.contains("314"), "cvc in output: {out}");
        assert_eq!(resolves.load(Ordering::SeqCst), 1, "{out}");
        let calls = calls.lock().unwrap();
        assert!(
            calls.inserts.is_empty(),
            "cards never typed: {:?}",
            calls.inserts
        );
        for expr in &calls.eval_exprs {
            assert!(!expr.contains(".click()"), "no submit click");
        }
    }

    #[tokio::test]
    async fn vault_fill_human_takeover_never_resolves() {
        let prompt = Arc::new(FakePrompt {
            payment_reply: VaultPromptReply::Answered(()),
            payment_origins: Arc::new(StdMutex::new(Vec::new())),
        });
        let (fill, resolves, _calls) =
            fill_with(login_meta(), FakeDriver::login_page(), prompt, true);
        let out = fill.fill(&request("vault_0123456789ab")).await;
        assert_eq!(out["success"], false, "{out}");
        assert_eq!(out["error_type"], "human_has_control", "{out}");
        assert_eq!(resolves.load(Ordering::SeqCst), 0, "{out}");
    }

    #[tokio::test]
    async fn vault_fill_preview_never_resolves_without_bind() {
        let prompt = Arc::new(FakePrompt {
            payment_reply: VaultPromptReply::Answered(()),
            payment_origins: Arc::new(StdMutex::new(Vec::new())),
        });
        let (fill, resolves, calls) =
            fill_with(login_meta(), FakeDriver::login_page(), prompt, false);
        let out = fill
            .fill(&VaultFillRequest {
                handle: "vault_0123456789ab".to_owned(),
                target: VaultTarget::Preview,
            })
            .await;
        assert_eq!(out["success"], false, "{out}");
        assert_eq!(out["error_type"], "preview_unavailable", "{out}");
        assert_eq!(resolves.load(Ordering::SeqCst), 0, "{out}");
        assert_eq!(
            calls.lock().unwrap().selects,
            0,
            "preview never touches CDP"
        );
    }

    #[test]
    fn vault_fields_classifier_scoring_and_exclusions() {
        let control = |ty: &str, ac: &str, label: &str| LoginControl {
            autocomplete: ac.to_owned(),
            form_index: Some(0),
            index: 0,
            label: label.to_owned(),
            name: String::new(),
            input_type: ty.to_owned(),
            max_length: None,
        };
        // Declared token outranks everything (100).
        let c = classify_login_control(&control("text", "username", "Whatever")).unwrap();
        assert_eq!((c.score, c.token.as_str()), (100, "username"));
        // new-password is hard-excluded even as type=password.
        assert!(classify_login_control(&control("password", "new-password", "Password")).is_none());
        assert!(classify_login_control(&control("password", "", "New password")).is_none());
        // Plain password field scores 90.
        let c = classify_login_control(&control("password", "", "Password")).unwrap();
        assert_eq!((c.score, c.token.as_str()), (90, "current-password"));
        // Checkout: password inputs are never targets; cvc label hits.
        assert!(classify_checkout_control(&control("password", "", "CVC")).is_none());
        let c = classify_checkout_control(&control("text", "", "Security code")).unwrap();
        assert_eq!(c.token, "cc-csc");
        // Password selection: highest score, DOM order breaks ties.
        let mk = |index: usize, score: i32| ClassifiedControl {
            control: LoginControl {
                index,
                ..control("password", "", "")
            },
            score,
            token: "current-password".to_owned(),
        };
        let picked = select_password_target(&[mk(5, 90), mk(2, 90), mk(9, 100)]).unwrap();
        assert_eq!(picked.index, 9);
        let picked = select_password_target(&[mk(5, 90), mk(2, 90)]).unwrap();
        assert_eq!(picked.index, 2);
    }

    // ── G2f one-time codes ──────────────────────────────────────────

    /// RFC 6238 Appendix B SHA-1 vector at T=59s (published 8-digit
    /// value 94287082; dummy test material, never a real seed's code).
    const RFC6238_CODE: &str = "287082";
    /// Base32 of the published RFC 6238 seed "12345678901234567890".
    const RFC6238_SEED_B32: &str = "GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQ";

    /// Backend whose code seam is counted directly (the manager shape:
    /// `resolve_otp_code` overrides, `resolve_secret` stays untouched).
    struct CodeBackend {
        meta: VaultItemMeta,
        code: Option<String>,
        code_calls: Arc<AtomicUsize>,
        resolve_calls: Arc<AtomicUsize>,
    }

    impl VaultBackend for CodeBackend {
        fn name(&self) -> &str {
            "local"
        }
        fn display_name(&self) -> &str {
            "Hermes vault"
        }
        fn list_items(&self) -> Result<Vec<VaultItemMeta>, CredentialVaultError> {
            Ok(vec![self.meta.clone()])
        }
        fn metadata_item(
            &self,
            handle: &str,
        ) -> Result<Option<VaultItemMeta>, CredentialVaultError> {
            Ok((self.meta.handle == handle).then(|| self.meta.clone()))
        }
        fn resolve_secret(&self, _handle: &str) -> Result<VaultSecret, CredentialVaultError> {
            self.resolve_calls.fetch_add(1, Ordering::SeqCst);
            VaultSecret::login(secret(PASSWORD), None)
        }
        fn resolve_otp_code(
            &self,
            _handle: &str,
        ) -> Result<Option<SecretString>, CredentialVaultError> {
            self.code_calls.fetch_add(1, Ordering::SeqCst);
            Ok(self.code.clone().map(|c| secret(&c)))
        }
    }

    /// Backend with a stored seed and no code override, exercising the
    /// trait-default TOTP mint from `resolve_secret`.
    struct SeedMintBackend {
        meta: VaultItemMeta,
        seed: String,
        resolve_calls: Arc<AtomicUsize>,
    }

    impl VaultBackend for SeedMintBackend {
        fn name(&self) -> &str {
            "local"
        }
        fn display_name(&self) -> &str {
            "Hermes vault"
        }
        fn list_items(&self) -> Result<Vec<VaultItemMeta>, CredentialVaultError> {
            Ok(vec![self.meta.clone()])
        }
        fn metadata_item(
            &self,
            handle: &str,
        ) -> Result<Option<VaultItemMeta>, CredentialVaultError> {
            Ok((self.meta.handle == handle).then(|| self.meta.clone()))
        }
        fn resolve_secret(&self, _handle: &str) -> Result<VaultSecret, CredentialVaultError> {
            self.resolve_calls.fetch_add(1, Ordering::SeqCst);
            VaultSecret::login(secret(PASSWORD), Some(secret(&self.seed)))
        }
    }

    struct ScriptedCodePrompt {
        can_prompt: bool,
        code_reply: VaultPromptReply<SecretString>,
        code_requests: Arc<StdMutex<Vec<CodeRequest>>>,
    }

    #[async_trait]
    impl VaultPrompt for ScriptedCodePrompt {
        fn can_prompt(&self) -> bool {
            self.can_prompt
        }
        async fn save_login_prompt(
            &self,
            _request: &SaveLoginRequest,
        ) -> VaultPromptReply<SaveLoginAnswer> {
            VaultPromptReply::Declined
        }
        async fn code_prompt(&self, request: &CodeRequest) -> VaultPromptReply<SecretString> {
            self.code_requests.lock().unwrap().push(request.clone());
            self.code_reply.clone()
        }
        async fn unlock_prompt(&self, _request: &UnlockRequest) -> VaultPromptReply<SecretString> {
            VaultPromptReply::Declined
        }
        async fn confirm_payment(
            &self,
            _request: &PaymentConfirmationRequest,
        ) -> VaultPromptReply<()> {
            VaultPromptReply::Declined
        }
    }

    fn code_meta(has_otp: bool) -> VaultItemMeta {
        VaultItemMeta {
            has_otp,
            ..login_meta()
        }
    }

    fn code_fill_with(
        backend: Arc<dyn VaultBackend>,
        driver: FakeDriver,
        prompt: Arc<dyn VaultPrompt>,
    ) -> (BoundVaultFill, Arc<StdMutex<FakeCalls>>) {
        let calls = driver.calls.clone();
        (
            BoundVaultFill::new(
                vec![backend],
                prompt,
                Arc::new(driver),
                Arc::new(Fence(false)),
            ),
            calls,
        )
    }

    fn code_request(handle: &str) -> VaultEnterCodeRequest {
        VaultEnterCodeRequest {
            handle: handle.to_owned(),
            target: VaultTarget::Browser,
        }
    }

    fn counted_code_backend(
        code: Option<String>,
    ) -> (Arc<dyn VaultBackend>, Arc<AtomicUsize>, Arc<AtomicUsize>) {
        let code_calls = Arc::new(AtomicUsize::new(0));
        let resolve_calls = Arc::new(AtomicUsize::new(0));
        let backend: Arc<dyn VaultBackend> = Arc::new(CodeBackend {
            meta: code_meta(code.is_some()),
            code,
            code_calls: code_calls.clone(),
            resolve_calls: resolve_calls.clone(),
        });
        (backend, code_calls, resolve_calls)
    }

    #[tokio::test]
    async fn vault_code_multi_box_reply_is_count_only() {
        let (backend, code_calls, resolve_calls) =
            counted_code_backend(Some(RFC6238_CODE.to_owned()));
        let prompt = Arc::new(ScriptedCodePrompt {
            can_prompt: true,
            code_reply: VaultPromptReply::Declined,
            code_requests: Arc::new(StdMutex::new(Vec::new())),
        });
        let (fill, calls) = code_fill_with(backend, FakeDriver::segmented_code_page(), prompt);

        let out = fill.enter_code(&code_request("vault_0123456789ab")).await;
        assert_eq!(out["success"], true, "{out}");
        assert_eq!(out["filled_fields"], 6, "{out}");
        assert_eq!(out["origin"], "https://example.com", "{out}");
        assert_eq!(out["source"], "automatic", "{out}");
        assert!(
            !out.to_string().contains(RFC6238_CODE),
            "code must never appear in the reply: {out}"
        );
        assert_eq!(code_calls.load(Ordering::SeqCst), 1, "{out}");
        assert_eq!(
            resolve_calls.load(Ordering::SeqCst),
            0,
            "code seam used directly, no seed resolve: {out}"
        );
        let calls = calls.lock().unwrap();
        assert!(
            calls.inserts.is_empty(),
            "codes are never typed: {:?}",
            calls.inserts
        );
        for expr in &calls.eval_exprs {
            assert!(!expr.contains(".click()"), "no submit click");
            assert!(!expr.contains(".submit("), "no form submit");
        }
        assert!(
            calls
                .eval_exprs
                .iter()
                .any(|e| e.contains("let filled = 0")),
            "segmented write ran"
        );
        assert_eq!(
            calls.unstamps.len(),
            1,
            "own stamps removed: {:?}",
            calls.unstamps
        );
    }

    #[tokio::test]
    async fn vault_code_never_mints_on_wrong_origin() {
        let (backend, code_calls, resolve_calls) =
            counted_code_backend(Some(RFC6238_CODE.to_owned()));
        let mut driver = FakeDriver::segmented_code_page();
        driver.tabs = vec![(binding("T1", "S1", "https://evil.example.com", 7), true)];
        let prompt = Arc::new(ScriptedCodePrompt {
            can_prompt: true,
            code_reply: VaultPromptReply::Answered(secret(RFC6238_CODE)),
            code_requests: Arc::new(StdMutex::new(Vec::new())),
        });
        let (fill, calls) = code_fill_with(backend, driver, prompt);

        let out = fill.enter_code(&code_request("vault_0123456789ab")).await;
        assert_eq!(out["success"], false, "{out}");
        assert_eq!(out["error_type"], "origin_mismatch", "{out}");
        assert_eq!(
            code_calls.load(Ordering::SeqCst),
            0,
            "never mint on the wrong origin: {out}"
        );
        assert_eq!(resolve_calls.load(Ordering::SeqCst), 0, "{out}");
        let calls = calls.lock().unwrap();
        assert!(
            calls.eval_exprs.is_empty(),
            "no script ran: {:?}",
            calls.eval_exprs
        );
        assert!(calls.inserts.is_empty(), "no typing: {:?}", calls.inserts);
        assert!(
            calls.inspect_nonces.is_empty(),
            "page never inspected: {:?}",
            calls.inspect_nonces
        );
    }

    #[tokio::test]
    async fn vault_code_prompt_decline_and_headless_are_distinct() {
        // Declined: the user said no → `code_declined`, nothing written.
        let (backend, code_calls, _resolve) = counted_code_backend(None);
        let requests = Arc::new(StdMutex::new(Vec::new()));
        let prompt = Arc::new(ScriptedCodePrompt {
            can_prompt: true,
            code_reply: VaultPromptReply::Declined,
            code_requests: requests.clone(),
        });
        let (fill, calls) = code_fill_with(backend, FakeDriver::single_code_page(), prompt);
        let out = fill.enter_code(&code_request("vault_0123456789ab")).await;
        assert_eq!(out["success"], false, "{out}");
        assert_eq!(out["error_type"], "code_declined", "{out}");
        assert_eq!(
            code_calls.load(Ordering::SeqCst),
            1,
            "seed tried first: {out}"
        );
        assert!(
            calls.lock().unwrap().eval_exprs.is_empty(),
            "decline writes nothing"
        );
        {
            let asked = requests.lock().unwrap();
            assert_eq!(asked.len(), 1, "one masked prompt: {asked:?}");
            assert_eq!(
                asked[0].site, "example.com",
                "prompt names the checked host"
            );
        }

        // Headless: nobody can answer → `prompt_unavailable`, never
        // reported as a decline.
        let (backend, _code, _resolve) = counted_code_backend(None);
        let (fill, calls) = code_fill_with(
            backend,
            FakeDriver::single_code_page(),
            Arc::new(NoVaultPrompt),
        );
        let out = fill.enter_code(&code_request("vault_0123456789ab")).await;
        assert_eq!(out["success"], false, "{out}");
        assert_eq!(out["error_type"], "prompt_unavailable", "{out}");
        assert!(
            calls.lock().unwrap().eval_exprs.is_empty(),
            "headless writes nothing"
        );

        // Answered: spaces and hyphens are trimmed before the write,
        // and the reply stays count-only.
        let (backend, _code, _resolve) = counted_code_backend(None);
        let prompt = Arc::new(ScriptedCodePrompt {
            can_prompt: true,
            code_reply: VaultPromptReply::Answered(secret(" 123-456 ")),
            code_requests: Arc::new(StdMutex::new(Vec::new())),
        });
        let (fill, calls) = code_fill_with(backend, FakeDriver::single_code_page(), prompt);
        let out = fill.enter_code(&code_request("vault_0123456789ab")).await;
        assert_eq!(out["success"], true, "{out}");
        assert_eq!(out["filled_fields"], 1, "{out}");
        assert_eq!(out["source"], "prompted", "{out}");
        assert!(
            !out.to_string().contains("123456"),
            "prompted code must not appear in the reply: {out}"
        );
        let calls = calls.lock().unwrap();
        let joined = calls.eval_exprs.join("\n");
        assert!(
            joined.contains("\"123456\""),
            "trimmed code written to the single box"
        );
        assert!(
            calls.inserts.is_empty(),
            "codes are never typed: {:?}",
            calls.inserts
        );
    }

    #[tokio::test]
    async fn vault_code_mints_from_saved_seed_after_binding() {
        // No code field on the page: refuse before resolving anything,
        // with the device/passkey guidance.
        let resolve_calls = Arc::new(AtomicUsize::new(0));
        let backend: Arc<dyn VaultBackend> = Arc::new(SeedMintBackend {
            meta: code_meta(true),
            seed: RFC6238_SEED_B32.to_owned(),
            resolve_calls: resolve_calls.clone(),
        });
        let prompt = Arc::new(ScriptedCodePrompt {
            can_prompt: true,
            code_reply: VaultPromptReply::Declined,
            code_requests: Arc::new(StdMutex::new(Vec::new())),
        });
        let (fill, _calls) = code_fill_with(backend, FakeDriver::login_page(), prompt);
        let out = fill.enter_code(&code_request("vault_0123456789ab")).await;
        assert_eq!(out["success"], false, "{out}");
        assert_eq!(out["error_type"], "no_code_field", "{out}");
        assert_eq!(
            resolve_calls.load(Ordering::SeqCst),
            0,
            "no field, no resolution: {out}"
        );
        assert!(
            out["error"].as_str().unwrap().contains("passkey"),
            "device/passkey guidance: {out}"
        );
        assert!(
            !out.to_string().contains(RFC6238_SEED_B32),
            "seed must never appear in the reply: {out}"
        );

        // Segmented page: the default seam mints from the saved seed
        // after binding; the reply is count-only.
        let resolve_calls = Arc::new(AtomicUsize::new(0));
        let backend: Arc<dyn VaultBackend> = Arc::new(SeedMintBackend {
            meta: code_meta(true),
            seed: RFC6238_SEED_B32.to_owned(),
            resolve_calls: resolve_calls.clone(),
        });
        let prompt = Arc::new(ScriptedCodePrompt {
            can_prompt: true,
            code_reply: VaultPromptReply::Declined,
            code_requests: Arc::new(StdMutex::new(Vec::new())),
        });
        let (fill, calls) = code_fill_with(backend, FakeDriver::segmented_code_page(), prompt);
        let out = fill.enter_code(&code_request("vault_0123456789ab")).await;
        assert_eq!(out["success"], true, "{out}");
        assert_eq!(out["filled_fields"], 6, "{out}");
        assert_eq!(out["source"], "automatic", "{out}");
        assert_eq!(resolve_calls.load(Ordering::SeqCst), 1, "{out}");
        assert!(
            !out.to_string().contains(RFC6238_SEED_B32),
            "seed must never appear in the reply: {out}"
        );
        let calls = calls.lock().unwrap();
        assert!(
            calls.inserts.is_empty(),
            "codes are never typed: {:?}",
            calls.inserts
        );
        for expr in &calls.eval_exprs {
            assert!(!expr.contains(".click()"), "no submit click");
        }
    }
}
