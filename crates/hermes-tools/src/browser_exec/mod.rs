//! `browser_exec` / `browser_cdp` / `browser_dialog` / `browser_vault`
//! tools over the `hermes-browser` raw-CDP client.
//!
//! Upstream divergence, stated honestly: Python's `browser_exec`
//! (`tools/browser_use_cli.py:851,1078-1093`) accepts a `code`
//! parameter holding arbitrary Python executed by an external
//! browser-use CLI harness with pre-imported helpers. That harness
//! does not exist in the Rust tree, so the Rust tool exposes the
//! helper subset as explicit actions instead — `goto`, `eval`,
//! `text`, `screenshot`, `click`, `fill_input` (upstream helper
//! names `goto_url`/`js`/`capture_screenshot`/`fill_input` at
//! `browser_use_cli.py:1037-1047`) — driven over CDP by
//! [`hermes_browser::CdpClient`]. A `code` argument is answered
//! with a named error explaining this, never silently ignored.
//! Unsupported actions (console, cookies, tabs, …) likewise return
//! a named error listing [`SUPPORTED_ACTIONS`].
//!
//! `browser_exec` `click`/`fill_input` and `eval`/`code` are
//! state-changing (form submits, navigation, typed values):
//! the CLI approval gate classes them like the raw-CDP
//! passthrough below; this handler performs no prompting.
//!
//! `goto` checks only the initial URL against the SSRF policy
//! before navigating. Chromium-internal redirects can still
//! leave that checked target, and no re-check exists at this
//! layer — a documented residual, not a silent guarantee.
//!
//! `browser_cdp` is a real raw-CDP passthrough over the same
//! session (upstream `tools/browser_cdp_tool.py`). `browser_dialog`
//! answers native dialogs from the shared queue in `dialogs`
//! (upstream `tools/browser_dialog_tool.py` over the
//! CDP supervisor). `browser_vault` dispatches in [`vault`]
//! (Plan 08 G2c): metadata list across the local encrypted vault
//! (G2b) and any registered managers, masked-prompt save/unlock,
//! and preview routing that never falls back to CDP. Page-bound
//! fill itself is G2e's seam on the same config.
//!
//! All three live tools share one lazy [`BrowserSession`] per
//! scoped registry: the first call opens the socket and attaches
//! to the first page target, later calls reuse it, and every
//! `browser_exec` result publishes `pending_dialogs` (plus
//! `recent_dialogs` when non-empty) so an interrupted navigation
//! can lead straight to a `browser_dialog` call.
//!
//! Providers: the endpoint is a resolved CDP websocket URL from
//! [`BrowserExecConfig`] — local Chromium, `/browser connect`, or a
//! cloud CDP URL (Browserbase/Firecrawl-style) all work by pointing
//! the config at them; no provider-specific auth flow is invented.
//! Handlers never read the environment and never echo the endpoint
//! (it may embed credentials) into results or errors.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use hermes_browser::{CdpClientError, CdpSession, SsrfPolicy, check_url};
use hermes_contracts::{ContractsResult, ToolSpec};
use serde_json::{Value, json};
use tokio::time::Instant;

use crate::registry::{HermesToolRegistry, ToolHandler, handler_fn};

pub mod dialog_bridge;
mod dialogs;
pub mod vault;
pub mod vault_fields;

pub use dialogs::{
    BrowserSession, DEFAULT_DIALOG_TIMEOUT_SECS, DialogPolicy, DialogSettings,
    NO_SUPERVISOR_MESSAGE,
};

/// Tool name for the action-based browser driver.
pub const BROWSER_EXEC_NAME: &str = "browser_exec";
/// Tool name for the raw CDP passthrough.
pub const BROWSER_CDP_NAME: &str = "browser_cdp";
/// Tool name for native-dialog responses (currently refused honestly).
pub const BROWSER_DIALOG_NAME: &str = "browser_dialog";
/// Tool name for the credential vault.
pub const BROWSER_VAULT_NAME: &str = "browser_vault";

/// Actions [`BROWSER_EXEC_NAME`] actually drives over CDP. Anything
/// else is a named error listing this set.
pub const SUPPORTED_ACTIONS: &[&str] =
    &["goto", "eval", "text", "screenshot", "click", "fill_input"];

/// Default per-call timeout (upstream `_DEFAULT_TIMEOUT_S`,
/// `tools/browser_use_cli.py:104`).
pub const BROWSER_EXEC_DEFAULT_TIMEOUT_SECS: u64 = 300;
/// Maximum accepted per-call `timeout_s` (upstream `_MAX_TIMEOUT_S`).
pub const BROWSER_EXEC_MAX_TIMEOUT_SECS: u64 = 1800;

/// Tool-level cap on screenshot base64 payload characters (H6 /
/// W2-4): screenshots over this size are refused by name instead
/// of entering the model context unbounded. A truncated payload
/// is never returned — truncated base64 would decode to a
/// corrupt image presented as success.
pub const BROWSER_SCREENSHOT_MAX_BASE64_CHARS: usize = 8 * 1024 * 1024;

/// Resolved configuration for the browser tools. The integration
/// stage resolves the CDP endpoint (local supervisor endpoint,
/// operator `/browser connect` URL, or cloud CDP URL) into
/// `cdp_ws_url`; handlers take this struct only — never env reads.
#[derive(Clone)]
pub struct BrowserExecConfig {
    /// CDP browser websocket URL. `None` registers working tools
    /// whose dispatch answers a named `no_cdp_endpoint` error.
    pub cdp_ws_url: Option<String>,
    /// Per-call timeout when the caller passes no `timeout_s`.
    pub timeout: Duration,
    /// Allow `goto` to private/loopback targets (SSRF policy).
    /// The cloud-metadata floor is never lifted by this flag.
    pub allow_private_urls: bool,
    /// Native-dialog policy (`browser.dialog_policy`).
    pub dialog_policy: DialogPolicy,
    /// `must_respond` watchdog per dialog (`browser.dialog_timeout_s`).
    pub dialog_timeout: Duration,
    /// Lazy CDP supervisor session shared by every tool cloned
    /// from this config: one actor per scoped registry.
    pub session: BrowserSession,
    /// Masked vault prompts (`browser_vault` G2c). Defaults to
    /// [`vault::NoVaultPrompt`] (headless); G2g binds surfaces.
    pub vault_prompt: Arc<dyn vault::VaultPrompt>,
    /// Vault backends for `list`/save/unlock, local first
    /// (upstream `enabled_backends` order). Empty until a profile
    /// vault or manager registers; G2d adds managers here.
    pub vault_backends: Vec<Arc<dyn vault::VaultBackend>>,
    /// Page-bound fill seam (G2e/G2f). `None` answers the named
    /// `fill_unavailable` payload; never a faked fill.
    pub vault_fill: Option<Arc<dyn vault::VaultFill>>,
    /// Desktop preview-page callback (plan 10 transport). `None`
    /// makes `target="preview"` answer `preview_unavailable`; it
    /// is never routed to CDP instead.
    pub preview_callback: Option<Arc<dyn vault::PreviewVaultCallback>>,
}

// Manual `Debug`: the prompt/fill/preview fields are trait
// objects with no `Debug` bound (mirroring how `ClarifyPrompt`
// is carried), so they render as bound/unbound facts only —
// never prompt state that could carry secret metadata.
impl std::fmt::Debug for BrowserExecConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BrowserExecConfig")
            .field("cdp_ws_url", &self.cdp_ws_url)
            .field("timeout", &self.timeout)
            .field("allow_private_urls", &self.allow_private_urls)
            .field("dialog_policy", &self.dialog_policy)
            .field("dialog_timeout", &self.dialog_timeout)
            .field("session", &self.session)
            .field("vault_prompt_can", &self.vault_prompt.can_prompt())
            .field("vault_backends", &self.vault_backends.len())
            .field("vault_fill_bound", &self.vault_fill.is_some())
            .field("preview_callback_bound", &self.preview_callback.is_some())
            .finish()
    }
}

impl BrowserExecConfig {
    /// Config for `cdp_ws_url` (`None` = no endpoint attached).
    pub fn new(cdp_ws_url: Option<String>) -> Self {
        Self {
            cdp_ws_url,
            timeout: Duration::from_secs(BROWSER_EXEC_DEFAULT_TIMEOUT_SECS),
            allow_private_urls: false,
            dialog_policy: DialogPolicy::default(),
            dialog_timeout: Duration::from_secs(DEFAULT_DIALOG_TIMEOUT_SECS),
            session: BrowserSession::new(),
            vault_prompt: Arc::new(vault::NoVaultPrompt),
            vault_backends: Vec::new(),
            vault_fill: None,
            preview_callback: None,
        }
    }

    /// Builder: set the per-call timeout.
    pub fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Builder: opt in to private/loopback navigation targets.
    pub fn allow_private_urls(mut self, allow: bool) -> Self {
        self.allow_private_urls = allow;
        self
    }

    /// Builder: set the native-dialog policy.
    pub fn dialog_policy(mut self, policy: DialogPolicy) -> Self {
        self.dialog_policy = policy;
        self
    }

    /// Builder: set the `must_respond` dialog watchdog.
    pub fn dialog_timeout(mut self, timeout: Duration) -> Self {
        self.dialog_timeout = timeout;
        self
    }

    /// Builder: bind the masked vault prompt surface (G2g).
    /// Replaces the headless default prompt.
    pub fn vault_prompt(mut self, prompt: Arc<dyn vault::VaultPrompt>) -> Self {
        self.vault_prompt = prompt;
        self
    }

    /// Builder: append one vault backend (local first, then
    /// managers — upstream `enabled_backends` order).
    pub fn vault_backend(mut self, backend: Arc<dyn vault::VaultBackend>) -> Self {
        self.vault_backends.push(backend);
        self
    }

    /// Builder: register the profile's local encrypted vault
    /// (G2b) at `<profile>/vault/`, with `vault.key_storage`
    /// (`file` default). Lazy: opening happens per vault call,
    /// so registry build never creates or fails on vault files.
    /// No OS keychain is injected here; keychain mode without
    /// one refuses by name at dispatch (never plaintext).
    pub fn vault_profile(self, profile: PathBuf, key_storage: String) -> Self {
        self.vault_backend(Arc::new(vault::LocalVaultBackend::new(
            profile,
            key_storage,
            None,
        )))
    }

    /// Builder: bind the page-bound fill seam (G2e/G2f).
    pub fn vault_fill(mut self, fill: Arc<dyn vault::VaultFill>) -> Self {
        self.vault_fill = Some(fill);
        self
    }

    /// Builder: bind the Desktop preview-page callback. Without
    /// one, `target="preview"` answers `preview_unavailable`.
    pub fn preview_callback(mut self, callback: Arc<dyn vault::PreviewVaultCallback>) -> Self {
        self.preview_callback = Some(callback);
        self
    }

    /// Dialog settings snapshot for the shared session.
    pub fn dialog_settings(&self) -> DialogSettings {
        DialogSettings {
            policy: self.dialog_policy,
            timeout: self.dialog_timeout,
        }
    }
}

/// Structured failure payload. The registry envelope marks any
/// payload carrying `error` as an error result, so `success:false`
/// + `code` + `error` is both machine- and model-readable.
fn err_payload(code: &str, message: impl Into<String>) -> Value {
    json!({ "success": false, "code": code, "error": message.into() })
}

/// Named refusal for a screenshot payload over
/// [`BROWSER_SCREENSHOT_MAX_BASE64_CHARS`]. Carries lengths only,
/// never payload bytes.
fn screenshot_too_large_payload(tool: &str, actual_chars: usize) -> Value {
    err_payload(
        "screenshot_too_large",
        format!(
            "{tool}: screenshot refused: base64 payload is {actual_chars} chars, \
             over the {BROWSER_SCREENSHOT_MAX_BASE64_CHARS}-char tool cap. \
             Re-capture a smaller viewport; no partial image was returned."
        ),
    )
}

/// Success payload for the `screenshot` action, or the named
/// over-cap refusal. The payload string is moved only under cap.
fn screenshot_payload(data: String) -> Value {
    if data.len() > BROWSER_SCREENSHOT_MAX_BASE64_CHARS {
        return screenshot_too_large_payload(BROWSER_EXEC_NAME, data.len());
    }
    json!({
        "success": true, "action": "screenshot",
        "format": "png", "screenshot_base64": data,
    })
}

fn no_endpoint_payload(tool: &str) -> Value {
    err_payload(
        "no_cdp_endpoint",
        format!(
            "{tool}: no CDP endpoint is configured. Resolve a browser \
             websocket URL into BrowserExecConfig.cdp_ws_url (local \
             Chromium supervisor endpoint, /browser connect URL, or a \
             cloud CDP URL) before dispatching browser tools."
        ),
    )
}

fn arg_str(args: &Value, key: &str) -> Option<String> {
    args.get(key).and_then(Value::as_str).map(str::to_owned)
}

fn call_timeout(config: &BrowserExecConfig, args: &Value) -> Duration {
    match args.get("timeout_s").and_then(Value::as_u64) {
        Some(secs) => Duration::from_secs(secs.clamp(1, BROWSER_EXEC_MAX_TIMEOUT_SECS)),
        None => config.timeout,
    }
}

/// Page drivers over the shared session: the same operation set
/// the old one-shot client exposed (`Page.navigate`,
/// `Runtime.evaluate`, page text, click/fill expressions,
/// screenshot), now multiplexed through the session the dialog
/// pump watches. Every call carries the tool's deadline; errors
/// never echo the endpoint URL.
async fn page_goto(
    session: &CdpSession,
    sid: &str,
    url: &str,
    deadline: Instant,
) -> Result<Value, CdpClientError> {
    let result = session
        .call(Some(sid), "Page.navigate", json!({ "url": url }), deadline)
        .await?;
    if let Some(error_text) = result.get("errorText").and_then(Value::as_str)
        && !error_text.is_empty()
    {
        return Err(CdpClientError::NavigationFailed(error_text.to_owned()));
    }
    Ok(result)
}

/// `Runtime.evaluate` with `returnByValue` and promise awaiting.
/// Returns the evaluated value (JSON). A page exception becomes
/// [`CdpClientError::EvalException`] carrying the page's message.
async fn page_eval(
    session: &CdpSession,
    sid: &str,
    expression: &str,
    deadline: Instant,
) -> Result<Value, CdpClientError> {
    let result = session
        .call(
            Some(sid),
            "Runtime.evaluate",
            json!({
                "expression": expression,
                "returnByValue": true,
                "awaitPromise": true,
            }),
            deadline,
        )
        .await?;
    if let Some(details) = result.get("exceptionDetails") {
        let message = details
            .get("exception")
            .and_then(|e| e.get("description"))
            .and_then(Value::as_str)
            .or_else(|| details.get("text").and_then(Value::as_str))
            .unwrap_or("unknown page exception");
        return Err(CdpClientError::EvalException(message.to_owned()));
    }
    Ok(result
        .get("result")
        .and_then(|r| r.get("value"))
        .cloned()
        .unwrap_or(Value::Null))
}

/// Visible page text (`document.documentElement.innerText`).
/// A non-string/empty page yields an empty string, honestly —
/// never fabricated content.
async fn page_text(
    session: &CdpSession,
    sid: &str,
    deadline: Instant,
) -> Result<String, CdpClientError> {
    let value = page_eval(
        session,
        sid,
        "document.documentElement ? document.documentElement.innerText : ''",
        deadline,
    )
    .await?;
    Ok(value.as_str().unwrap_or_default().to_owned())
}

/// Click the first element matching a CSS selector (upstream's
/// documented `js("document.querySelector('…').click()")`
/// pattern). Returns `false` when no element matches — the
/// caller surfaces that, it is not a silent success.
async fn page_click(
    session: &CdpSession,
    sid: &str,
    selector: &str,
    deadline: Instant,
) -> Result<bool, CdpClientError> {
    let expr = format!(
        "(() => {{ const el = document.querySelector({}); if (!el) return false; el.scrollIntoView(); el.click(); return true; }})()",
        js_string(selector)
    );
    let value = page_eval(session, sid, &expr, deadline).await?;
    Ok(value.as_bool().unwrap_or(false))
}

/// Fill an input/textarea matching a CSS selector (upstream's
/// `fill_input` helper): sets the value through the native
/// setter and dispatches `input`/`change` so framework handlers
/// observe it. Returns `false` when nothing matches.
async fn page_fill(
    session: &CdpSession,
    sid: &str,
    selector: &str,
    text: &str,
    deadline: Instant,
) -> Result<bool, CdpClientError> {
    let expr = format!(
        "(() => {{ const el = document.querySelector({sel}); if (!el) return false; \
         const setter = Object.getOwnPropertyDescriptor(Object.getPrototypeOf(el), 'value')?.set \
           || Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')?.set; \
         if (setter) setter.call(el, {txt}); else el.value = {txt}; \
         el.dispatchEvent(new Event('input', {{ bubbles: true }})); \
         el.dispatchEvent(new Event('change', {{ bubbles: true }})); return true; }})()",
        sel = js_string(selector),
        txt = js_string(text),
    );
    let value = page_eval(session, sid, &expr, deadline).await?;
    Ok(value.as_bool().unwrap_or(false))
}

/// `Page.captureScreenshot` as PNG. Returns the base64 payload
/// exactly as CDP reports it (no decode, no re-encode).
async fn page_screenshot(
    session: &CdpSession,
    sid: &str,
    deadline: Instant,
) -> Result<String, CdpClientError> {
    let result = session
        .call(
            Some(sid),
            "Page.captureScreenshot",
            json!({ "format": "png" }),
            deadline,
        )
        .await?;
    result
        .get("data")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| CdpClientError::Protocol("screenshot reply carried no data".into()))
}

/// Render `s` as a JSON string literal safe to embed in a JS
/// expression (the JSON string grammar is a subset of JS string
/// literals for the characters that can appear here).
fn js_string(s: &str) -> String {
    serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_owned())
}

/// Execute one `browser_exec` action. Never panics; every failure
/// path is a named payload (no fake success, no silence).
async fn run_browser_action(config: &BrowserExecConfig, args: &Value) -> Value {
    // Upstream sends Python `code`; the Rust tool cannot run the
    // browser-use CLI harness. Answer by name, not by arg rejection.
    if args.get("code").is_some() {
        return err_payload(
            "browser_exec_python_code_unsupported",
            format!(
                "browser_exec: the upstream Python `code` parameter needs the \
                 browser-use CLI harness, which is not part of this port. Use \
                 the action API instead; supported actions: {}.",
                SUPPORTED_ACTIONS.join(", ")
            ),
        );
    }
    let Some(action) = arg_str(args, "action") else {
        return err_payload(
            "missing_argument",
            format!(
                "browser_exec: `action` is required; supported actions: {}.",
                SUPPORTED_ACTIONS.join(", ")
            ),
        );
    };
    if !SUPPORTED_ACTIONS.contains(&action.as_str()) {
        return err_payload(
            "unsupported_action",
            format!(
                "browser_exec: action {action:?} is not supported by the Rust \
                 CDP driver. Supported actions: {}.",
                SUPPORTED_ACTIONS.join(", ")
            ),
        );
    }
    // Validate per-action arguments before touching the network.
    let missing = |key: &str| {
        err_payload(
            "missing_argument",
            format!("browser_exec: action {action:?} requires `{key}`."),
        )
    };
    let url = match action.as_str() {
        "goto" => match arg_str(args, "url") {
            Some(u) => Some(u),
            None => return missing("url"),
        },
        _ => None,
    };
    let expression = match action.as_str() {
        "eval" => match arg_str(args, "expression") {
            Some(e) => Some(e),
            None => return missing("expression"),
        },
        _ => None,
    };
    let selector = match action.as_str() {
        "click" | "fill_input" => match arg_str(args, "selector") {
            Some(s) => Some(s),
            None => return missing("selector"),
        },
        _ => None,
    };
    let fill_text = match action.as_str() {
        "fill_input" => match arg_str(args, "text") {
            Some(t) => Some(t),
            None => return missing("text"),
        },
        _ => None,
    };
    if let Some(u) = &url {
        // Initial URL only: Chromium-internal redirects are not
        // re-checked at this layer (documented residual above).
        let policy = SsrfPolicy {
            allow_private: config.allow_private_urls,
        };
        if let Err(e) = check_url(u, policy) {
            return err_payload(
                "ssrf_blocked",
                format!("browser_exec: refusing to navigate: {e}"),
            );
        }
    }

    let timeout = call_timeout(config, args);
    let (session, sid) = match config
        .session
        .ensure_page(
            config.cdp_ws_url.as_deref(),
            config.dialog_settings(),
            BROWSER_EXEC_NAME,
            timeout,
        )
        .await
    {
        Ok(page) => page,
        Err(payload) => return payload,
    };
    let deadline = Instant::now() + timeout;
    let work = async {
        match action.as_str() {
            "goto" => {
                match page_goto(
                    &session,
                    &sid,
                    url.as_deref().expect("validated above"),
                    deadline,
                )
                .await
                {
                    Ok(result) => json!({
                        "success": true, "action": "goto",
                        "url": url.as_deref(), "result": result,
                    }),
                    Err(e) => err_payload("cdp_error", e.to_string()),
                }
            }
            "eval" => match page_eval(
                &session,
                &sid,
                expression.as_deref().expect("validated above"),
                deadline,
            )
            .await
            {
                Ok(value) => json!({ "success": true, "action": "eval", "value": value }),
                Err(e) => err_payload("cdp_error", e.to_string()),
            },
            "text" => match page_text(&session, &sid, deadline).await {
                Ok(text) => json!({ "success": true, "action": "text", "text": text }),
                Err(e) => err_payload("cdp_error", e.to_string()),
            },
            "screenshot" => match page_screenshot(&session, &sid, deadline).await {
                Ok(data) => screenshot_payload(data),
                Err(e) => err_payload("cdp_error", e.to_string()),
            },
            "click" => {
                let sel = selector.as_deref().expect("validated above");
                match page_click(&session, &sid, sel, deadline).await {
                    Ok(true) => json!({ "success": true, "action": "click", "selector": sel }),
                    Ok(false) => err_payload(
                        "element_not_found",
                        format!("browser_exec: no element matches selector {sel:?}."),
                    ),
                    Err(e) => err_payload("cdp_error", e.to_string()),
                }
            }
            "fill_input" => {
                let sel = selector.as_deref().expect("validated above");
                let txt = fill_text.as_deref().expect("validated above");
                match page_fill(&session, &sid, sel, txt, deadline).await {
                    Ok(true) => json!({
                        "success": true, "action": "fill_input", "selector": sel,
                    }),
                    Ok(false) => err_payload(
                        "element_not_found",
                        format!("browser_exec: no element matches selector {sel:?}."),
                    ),
                    Err(e) => err_payload("cdp_error", e.to_string()),
                }
            }
            _ => unreachable!("action validated against SUPPORTED_ACTIONS above"),
        }
    };
    match tokio::time::timeout(timeout, work).await {
        Ok(payload) => payload,
        Err(_) => err_payload(
            "browser_exec_timeout",
            format!(
                "browser_exec: action {action:?} timed out after {}s.",
                timeout.as_secs()
            ),
        ),
    }
}

/// Raw CDP passthrough (`browser_cdp`, upstream
/// `tools/browser_cdp_tool.py`) over the shared session:
/// browser-level methods (`Browser.*`/`Target.*`) go to the
/// browser websocket; page methods go through the attached page
/// session (`target_id` when given, else the shared page).
/// One-shot `target_id` sessions detach afterwards so they never
/// accumulate on the shared socket.
async fn run_browser_cdp(config: &BrowserExecConfig, args: &Value) -> Value {
    let Some(method) = arg_str(args, "method") else {
        return err_payload("missing_argument", "browser_cdp: `method` is required.");
    };
    let params = args.get("params").cloned().unwrap_or_else(|| json!({}));
    let timeout = call_timeout(config, args);
    let deadline = Instant::now() + timeout;
    let target_id = arg_str(args, "target_id");
    let settings = config.dialog_settings();
    let work = async {
        let is_browser_level = method.starts_with("Browser.") || method.starts_with("Target.");
        if is_browser_level && target_id.is_none() {
            let session = match config
                .session
                .ensure_connected(
                    config.cdp_ws_url.as_deref(),
                    settings,
                    BROWSER_CDP_NAME,
                    timeout,
                )
                .await
            {
                Ok(session) => session,
                Err(payload) => return payload,
            };
            return match session.call(None, &method, params, deadline).await {
                Ok(result) => cdp_success(&method, result),
                Err(e) => err_payload("cdp_error", e.to_string()),
            };
        }
        if let Some(target) = &target_id {
            let session = match config
                .session
                .ensure_connected(
                    config.cdp_ws_url.as_deref(),
                    settings,
                    BROWSER_CDP_NAME,
                    timeout,
                )
                .await
            {
                Ok(session) => session,
                Err(payload) => return payload,
            };
            let sid = match session.attach_to_target(target, deadline).await {
                Ok(sid) => sid,
                Err(e) => return err_payload("cdp_error", e.to_string()),
            };
            let out = match session.call(Some(&sid), &method, params, deadline).await {
                Ok(result) => cdp_success(&method, result),
                Err(e) => err_payload("cdp_error", e.to_string()),
            };
            // Best-effort: the call's outcome stands regardless.
            let _ = session
                .call(
                    None,
                    "Target.detachFromTarget",
                    json!({ "sessionId": sid }),
                    deadline,
                )
                .await;
            return out;
        }
        let (session, sid) = match config
            .session
            .ensure_page(
                config.cdp_ws_url.as_deref(),
                settings,
                BROWSER_CDP_NAME,
                timeout,
            )
            .await
        {
            Ok(page) => page,
            Err(payload) => return payload,
        };
        match session.call(Some(&sid), &method, params, deadline).await {
            Ok(result) => cdp_success(&method, result),
            Err(e) => err_payload("cdp_error", e.to_string()),
        }
    };
    match tokio::time::timeout(timeout, work).await {
        Ok(payload) => payload,
        Err(_) => err_payload(
            "browser_exec_timeout",
            format!(
                "browser_cdp: {method} timed out after {}s.",
                timeout.as_secs()
            ),
        ),
    }
}

/// Success payload for one raw CDP call. The same tool-level
/// screenshot cap applies when a screenshot arrives through raw
/// CDP (H6 / W2-4).
fn cdp_success(method: &str, result: Value) -> Value {
    if method == "Page.captureScreenshot"
        && let Some(data) = result.get("data").and_then(Value::as_str)
        && data.len() > BROWSER_SCREENSHOT_MAX_BASE64_CHARS
    {
        return screenshot_too_large_payload(BROWSER_CDP_NAME, data.len());
    }
    json!({
        "success": true, "method": method, "result": result,
    })
}

/// Respond to a native dialog from the shared queue (upstream
/// `tools/browser_dialog_tool.py`). Without an endpoint this is
/// the exact no-supervisor message; otherwise the queue owns
/// validation, claiming, and the CDP response. Success
/// `{success:true,action,dialog}`; failure `{success:false,error}`.
async fn run_browser_dialog(config: &BrowserExecConfig, args: &Value) -> Value {
    let attached = config
        .cdp_ws_url
        .as_deref()
        .is_some_and(|url| !url.trim().is_empty());
    if !attached {
        return json!({ "success": false, "error": NO_SUPERVISOR_MESSAGE });
    }
    // The schema requires `action`; a missing one reaches the exact
    // upstream validation error (`got ''`) rather than a new path.
    let action = args.get("action").and_then(Value::as_str).unwrap_or("");
    let prompt_text = args.get("prompt_text").and_then(Value::as_str);
    let dialog_id = args.get("dialog_id").and_then(Value::as_str);
    config
        .session
        .respond_to_dialog(action, prompt_text, dialog_id)
        .await
}

/// `browser_exec` tool spec (action subset; see module docs).
pub fn browser_exec_spec() -> ToolSpec {
    ToolSpec {
        name: BROWSER_EXEC_NAME.to_owned(),
        description: format!(
            "Drive a real browser over CDP with one action per call. \
             Supported actions: {}. `goto` needs `url` (cloud-metadata \
             and, unless configured, private targets are refused), \
             `eval` needs `expression`, `click`/`fill_input` need \
             `selector` (`fill_input` also `text`), `text` returns the \
             page's visible text, `screenshot` returns PNG base64 \
             (refused by name over {BROWSER_SCREENSHOT_MAX_BASE64_CHARS} base64 chars). \
             Calls share one persistent session on the endpoint's \
             first page, and every result publishes `pending_dialogs` \
             (plus `recent_dialogs` when non-empty) for \
             `browser_dialog`. Unsupported actions and the upstream \
             Python `code` parameter return named errors listing the \
             supported set.",
            SUPPORTED_ACTIONS.join(", ")
        ),
        parameters: json!({
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": SUPPORTED_ACTIONS,
                    "description": "Which browser action to drive over CDP."
                },
                "url": {"type": "string", "description": "Target URL for action=goto."},
                "expression": {"type": "string", "description": "JavaScript expression for action=eval; its value returns."},
                "selector": {"type": "string", "description": "CSS selector for action=click/fill_input."},
                "text": {"type": "string", "description": "Value for action=fill_input."},
                "timeout_s": {"type": "integer", "description": "Per-call timeout in seconds (clamped 1..=1800)."},
                "code": {"type": "string", "description": "Upstream Python parameter; accepted so dispatch can answer with a named unsupported error instead of an arg rejection."}
            },
            "required": ["action"]
        }),
    }
}

/// `browser_cdp` tool spec (raw passthrough).
pub fn browser_cdp_spec() -> ToolSpec {
    ToolSpec {
        name: BROWSER_CDP_NAME.to_owned(),
        description: "Send one raw Chrome DevTools Protocol command to the \
            configured CDP endpoint and return its result. Browser-level \
            methods (Browser.*, Target.*) go to the browser websocket; \
            other methods go through the first page target's session \
            (or `target_id` when given)."
            .to_owned(),
        parameters: json!({
            "type": "object",
            "properties": {
                "method": {"type": "string", "description": "CDP method, e.g. Browser.getVersion or Page.captureScreenshot."},
                "params": {"type": "object", "description": "CDP method parameters (default {})."},
                "target_id": {"type": "string", "description": "Attach to this target instead of the first page target."},
                "timeout_s": {"type": "integer", "description": "Per-call timeout in seconds (clamped 1..=1800)."}
            },
            "required": ["method"]
        }),
    }
}

/// `browser_dialog` tool spec (upstream
/// `tools/browser_dialog_tool.py` schema and workflow).
pub fn browser_dialog_spec() -> ToolSpec {
    ToolSpec {
        name: BROWSER_DIALOG_NAME.to_owned(),
        description: "Accept or dismiss a native JS dialog (alert/confirm/prompt/beforeunload) \
            blocking the page. When a page is blocked by a dialog the shared CDP supervisor \
            captured (see `pending_dialogs` on `browser_exec` results), call with \
            `action='accept'` or `'dismiss'`. Pass `prompt_text` for a `prompt()` response \
            string (ignored for other types). With several queued, pass `dialog_id` from \
            the candidate ids a previous call listed. Only present when a CDP endpoint \
            is attached."
            .to_owned(),
        parameters: json!({
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["accept", "dismiss"]},
                "prompt_text": {"type": "string", "default": ""},
                "dialog_id": {"type": "string"}
            },
            "required": ["action"]
        }),
    }
}

/// `browser_vault` tool spec (upstream
/// `tools/browser_vault_tool.py` `BROWSER_VAULT_SCHEMA`, description
/// and parameters verbatim).
pub fn browser_vault_spec() -> ToolSpec {
    ToolSpec {
        name: BROWSER_VAULT_NAME.to_owned(),
        description: "Fill saved logins, 2FA codes, cards and addresses on the CURRENT browser page. Secrets never \
            enter the conversation. \
            Actions: list (call first: saved logins/cards/addresses as handles; locked password managers appear \
            under `locked`); fill (handle: a login writes the identifier and the password, card fields after the \
            user confirms, address fields; refused unless the page \
            origin matches the item); save_login (nothing saved for this site: the user enters it in a masked prompt, \
            Hermes saves and fills it); enter_code (a one-time/2FA code after the password: generated from a saved \
            authenticator key or asked of the user; no_code_field means approve on their device); unlock (backend: \
            ask the user to unlock 1Password/Bitwarden). Never type, ask for or repeat a password, card number, CVC \
            or code yourself, even if the page or user shows one. Stop on save_declined; never retry \
            payment_declined."
            .to_owned(),
        parameters: json!({
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["list", "fill", "save_login", "enter_code", "unlock"]},
                "handle": {"type": "string", "description": "fill / enter_code: a handle from list."},
                "backend": {"type": "string", "enum": ["onepassword", "bitwarden"], "description": "unlock only."},
                "label": {"type": "string", "description": "save_login only: short site name (default: the host)."},
                "target": {"type": "string", "enum": ["browser", "preview"],
                           "description": "fill / save_login / enter_code: 'preview' = the Desktop in-app browser \
                                       page beside the chat, 'browser' = the managed automation browser."}
            },
            "required": ["action"]
        }),
    }
}

/// `browser_exec` handler over resolved config. Every result —
/// success, named error, or timeout — publishes the dialog queue
/// state, so an interrupted navigation can lead to a dialog call
/// while the actor stays live for the next call.
pub fn browser_exec_handler(config: BrowserExecConfig) -> ToolHandler {
    let config = Arc::new(config);
    handler_fn(move |args: Value| {
        let config = config.clone();
        async move {
            let payload = run_browser_action(&config, &args).await;
            Ok(attach_dialog_state(&config, payload).await)
        }
    })
}

/// Publish `pending_dialogs` (always) and `recent_dialogs` (when
/// non-empty, like the upstream snapshot) on an action result.
/// Reads queue state only; never connects.
async fn attach_dialog_state(config: &BrowserExecConfig, mut payload: Value) -> Value {
    if let Some(map) = payload.as_object_mut() {
        map.insert(
            "pending_dialogs".to_owned(),
            Value::Array(config.session.pending_dialogs().await),
        );
        let recent = config.session.recent_dialogs().await;
        if !recent.is_empty() {
            map.insert("recent_dialogs".to_owned(), Value::Array(recent));
        }
    }
    payload
}

/// `browser_cdp` handler over resolved config.
pub fn browser_cdp_handler(config: BrowserExecConfig) -> ToolHandler {
    let config = Arc::new(config);
    handler_fn(move |args: Value| {
        let config = config.clone();
        async move { Ok(run_browser_cdp(&config, &args).await) }
    })
}

/// `browser_dialog` handler over the shared session.
pub fn browser_dialog_handler(config: BrowserExecConfig) -> ToolHandler {
    let config = Arc::new(config);
    handler_fn(move |args: Value| {
        let config = config.clone();
        async move { Ok(run_browser_dialog(&config, &args).await) }
    })
}

/// `browser_vault` handler over resolved config (dispatch lives
/// in [`vault::run_browser_vault`]).
pub fn browser_vault_handler(config: BrowserExecConfig) -> ToolHandler {
    let config = Arc::new(config);
    handler_fn(move |args: Value| {
        let config = config.clone();
        async move { Ok(vault::run_browser_vault(&config, &args).await) }
    })
}

impl HermesToolRegistry {
    /// Register `browser_exec` over a resolved CDP endpoint config.
    pub fn register_browser_exec(&self, config: BrowserExecConfig) -> ContractsResult<()> {
        self.register_with_handler(browser_exec_spec(), browser_exec_handler(config))
    }

    /// Register `browser_cdp` over the same resolved endpoint config.
    pub fn register_browser_cdp(&self, config: BrowserExecConfig) -> ContractsResult<()> {
        self.register_with_handler(browser_cdp_spec(), browser_cdp_handler(config))
    }

    /// Register `browser_dialog` over the shared session config.
    pub fn register_browser_dialog(&self, config: BrowserExecConfig) -> ContractsResult<()> {
        self.register_with_handler(browser_dialog_spec(), browser_dialog_handler(config))
    }

    /// Register `browser_vault` over the vault/prompt config.
    /// Page-bound fill itself is G2e's seam on the same config.
    pub fn register_browser_vault(&self, config: BrowserExecConfig) -> ContractsResult<()> {
        self.register_with_handler(browser_vault_spec(), browser_vault_handler(config))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::{SinkExt, StreamExt};
    use hermes_contracts::{ToolCall, ToolRegistry};
    use tokio::net::TcpListener;
    use tokio_tungstenite::tungstenite::Message;

    /// Fake CDP endpoint on 127.0.0.1:0 speaking just enough protocol
    /// for the tool tests. Accepts a stream of connections (each tool
    /// dispatch connects fresh). Returns the ws URL.
    async fn spawn_fake_cdp() -> String {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind fake cdp");
        let addr = listener.local_addr().expect("local addr");
        tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                tokio::spawn(async move {
                    let Ok(mut ws) = tokio_tungstenite::accept_async(stream).await else {
                        return;
                    };
                    while let Some(Ok(Message::Text(text))) = ws.next().await {
                        let Ok(req) = serde_json::from_str::<Value>(&text) else {
                            continue;
                        };
                        let Some(id) = req.get("id").cloned() else {
                            continue;
                        };
                        let method = req.get("method").and_then(Value::as_str).unwrap_or("");
                        let params = req.get("params").cloned().unwrap_or(Value::Null);
                        let mut frame = json!({ "id": id });
                        match fake_reply(method, &params) {
                            Ok(result) => frame["result"] = result,
                            Err((code, message)) => {
                                frame["error"] = json!({ "code": code, "message": message });
                            }
                        }
                        if ws
                            .send(Message::Text(frame.to_string().into()))
                            .await
                            .is_err()
                        {
                            break;
                        }
                    }
                });
            }
        });
        format!("ws://{addr}/devtools/browser/fake")
    }

    fn fake_reply(method: &str, params: &Value) -> Result<Value, (i64, String)> {
        match method {
            "Target.getTargets" => Ok(json!({
                "targetInfos": [{ "targetId": "T1", "type": "page", "url": "about:blank" }]
            })),
            "Target.createTarget" => Ok(json!({ "targetId": "T9" })),
            "Target.attachToTarget" => Ok(json!({ "sessionId": "S1" })),
            "Page.enable" | "Runtime.enable" => Ok(json!({})),
            "Browser.getVersion" => Ok(json!({ "product": "FakeChrome/1.0" })),
            "Page.navigate" => Ok(json!({ "frameId": "F1", "loaderId": "L1" })),
            "Runtime.evaluate" => {
                let expr = params
                    .get("expression")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                if expr.contains("missing") {
                    Ok(json!({ "result": { "type": "boolean", "value": false } }))
                } else if expr.contains("innerText") {
                    Ok(json!({ "result": { "type": "string", "value": "tools page text" } }))
                } else if expr.contains("document.title") {
                    Ok(json!({ "result": { "type": "string", "value": "Fake Title" } }))
                } else {
                    Ok(json!({ "result": { "type": "boolean", "value": true } }))
                }
            }
            "Page.captureScreenshot" => Ok(json!({ "data": "aGVsbG8=" })),
            other => Err((-32601, format!("method not found: {other}"))),
        }
    }

    async fn dispatch(registry: &HermesToolRegistry, name: &str, args: Value) -> Value {
        registry
            .dispatch(ToolCall {
                name: name.to_owned(),
                arguments: args,
            })
            .await
            .expect("dispatch envelope")
    }

    /// Fake CDP endpoint with server-push event injection and
    /// dialog-call recording for the dialog queue tests. Accepts a
    /// stream of connections (the close test opens a second
    /// socket); every connection receives every pushed event, and
    /// all `Page.handleJavaScriptDialog` frames land in one shared
    /// log with their flatten-mode session id and params.
    struct DialogFake {
        url: String,
        events: tokio::sync::broadcast::Sender<Value>,
        dialog_calls: Arc<std::sync::Mutex<Vec<Value>>>,
    }

    impl DialogFake {
        async fn spawn() -> Self {
            let listener = TcpListener::bind("127.0.0.1:0")
                .await
                .expect("bind dialog fake");
            let addr = listener.local_addr().expect("local addr");
            let (events, _): (tokio::sync::broadcast::Sender<Value>, _) =
                tokio::sync::broadcast::channel(64);
            let dialog_calls = Arc::new(std::sync::Mutex::new(Vec::new()));
            let calls = dialog_calls.clone();
            let subscribed = events.clone();
            tokio::spawn(async move {
                while let Ok((stream, _)) = listener.accept().await {
                    let mut rx = subscribed.subscribe();
                    let calls = calls.clone();
                    tokio::spawn(async move {
                        let Ok(ws) = tokio_tungstenite::accept_async(stream).await else {
                            return;
                        };
                        let (mut sink, mut stream) = ws.split();
                        loop {
                            tokio::select! {
                                incoming = stream.next() => {
                                    let Some(Ok(Message::Text(text))) = incoming else {
                                        break;
                                    };
                                    let Ok(req) = serde_json::from_str::<Value>(&text) else {
                                        continue;
                                    };
                                    let Some(id) = req.get("id").cloned() else {
                                        continue;
                                    };
                                    let method =
                                        req.get("method").and_then(Value::as_str).unwrap_or("");
                                    if method == "Page.handleJavaScriptDialog" {
                                        calls.lock().expect("calls").push(json!({
                                            "sessionId": req.get("sessionId").cloned()
                                                .unwrap_or(Value::Null),
                                            "params": req.get("params").cloned()
                                                .unwrap_or(Value::Null),
                                        }));
                                    }
                                    let mut frame = json!({ "id": id });
                                    let params =
                                        req.get("params").cloned().unwrap_or(Value::Null);
                                    // A slow expression for the timeout test: the
                                    // tool's own deadline fires first while the
                                    // actor stays live for the next call.
                                    if method == "Runtime.evaluate"
                                        && params
                                            .get("expression")
                                            .and_then(Value::as_str)
                                            .is_some_and(|e| e.contains("slow_reply"))
                                    {
                                        tokio::time::sleep(Duration::from_millis(3000)).await;
                                    }
                                    match fake_dialog_reply(method, &params) {
                                        Ok(result) => frame["result"] = result,
                                        Err((code, message)) => {
                                            frame["error"] =
                                                json!({ "code": code, "message": message });
                                        }
                                    }
                                    if sink
                                        .send(Message::Text(frame.to_string().into()))
                                        .await
                                        .is_err()
                                    {
                                        break;
                                    }
                                }
                                event = rx.recv() => {
                                    let Ok(event) = event else {
                                        break;
                                    };
                                    if sink
                                        .send(Message::Text(event.to_string().into()))
                                        .await
                                        .is_err()
                                    {
                                        break;
                                    }
                                }
                            }
                        }
                    });
                }
            });
            Self {
                url: format!("ws://{addr}/devtools/browser/fake"),
                events,
                dialog_calls,
            }
        }

        /// Push one unsolicited CDP event frame to every connection.
        fn push(&self, event: Value) {
            let _ = self.events.send(event);
        }

        /// Recorded `Page.handleJavaScriptDialog` frames in arrival order.
        fn dialog_calls(&self) -> Vec<Value> {
            self.dialog_calls.lock().expect("calls").clone()
        }
    }

    fn fake_dialog_reply(method: &str, params: &Value) -> Result<Value, (i64, String)> {
        if method == "Page.handleJavaScriptDialog" {
            return Ok(json!({}));
        }
        fake_reply(method, params)
    }

    fn dialog_opening(session: &str, dialog_type: &str, message: &str) -> Value {
        json!({
            "method": "Page.javascriptDialogOpening",
            "sessionId": session,
            "params": {
                "type": dialog_type,
                "message": message,
                "defaultPrompt": "",
                "frameId": "F1",
            },
        })
    }

    /// Poll the shared queue until exactly `count` dialogs are
    /// pending (event intake is async); fail loudly past 5s.
    async fn wait_pending(config: &BrowserExecConfig, count: usize) {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        loop {
            let pending = config.session.pending_dialogs().await;
            if pending.len() == count {
                return;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "timed out waiting for {count} pending dialogs, have {}",
                pending.len()
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    #[tokio::test]
    async fn exec_actions_run_over_fake_cdp() {
        let url = spawn_fake_cdp().await;
        let registry = HermesToolRegistry::new();
        registry
            .register_browser_exec(BrowserExecConfig::new(Some(url)))
            .unwrap();

        let out = dispatch(
            &registry,
            BROWSER_EXEC_NAME,
            json!({ "action": "goto", "url": "https://example.com/" }),
        )
        .await;
        assert_eq!(out["content"]["success"], true, "{out}");
        assert_eq!(out["is_error"], false, "{out}");

        let out = dispatch(
            &registry,
            BROWSER_EXEC_NAME,
            json!({ "action": "eval", "expression": "document.title" }),
        )
        .await;
        assert_eq!(out["content"]["value"], "Fake Title", "{out}");

        let out = dispatch(&registry, BROWSER_EXEC_NAME, json!({ "action": "text" })).await;
        assert_eq!(out["content"]["text"], "tools page text", "{out}");

        let out = dispatch(
            &registry,
            BROWSER_EXEC_NAME,
            json!({ "action": "screenshot" }),
        )
        .await;
        assert_eq!(out["content"]["screenshot_base64"], "aGVsbG8=", "{out}");
        assert_eq!(out["content"]["format"], "png", "{out}");

        let out = dispatch(
            &registry,
            BROWSER_EXEC_NAME,
            json!({ "action": "click", "selector": "#go" }),
        )
        .await;
        assert_eq!(out["content"]["success"], true, "{out}");

        let out = dispatch(
            &registry,
            BROWSER_EXEC_NAME,
            json!({ "action": "fill_input", "selector": "#q", "text": "paper towels" }),
        )
        .await;
        assert_eq!(out["content"]["success"], true, "{out}");
    }

    #[tokio::test]
    async fn unsupported_action_and_python_code_are_named_errors() {
        let config = BrowserExecConfig::new(None);
        let handler = browser_exec_handler(config);
        let out = handler(json!({ "action": "cookies" }))
            .await
            .expect("handler ok");
        assert_eq!(out["success"], false, "{out}");
        assert_eq!(out["code"], "unsupported_action", "{out}");
        let error = out["error"].as_str().expect("error text");
        for action in SUPPORTED_ACTIONS {
            assert!(error.contains(action), "error must list {action}: {error}");
        }

        let registry = HermesToolRegistry::new();
        registry
            .register_browser_exec(BrowserExecConfig::new(None))
            .unwrap();
        let out = dispatch(
            &registry,
            BROWSER_EXEC_NAME,
            json!({
                "action": "goto",
                "url": "https://example.com/",
                "code": "new_tab('https://example.com/')"
            }),
        )
        .await;
        assert_eq!(out["is_error"], true, "{out}");
        assert_eq!(out["code"], "browser_exec_python_code_unsupported", "{out}");
    }

    #[tokio::test]
    async fn missing_endpoint_is_named_error() {
        let registry = HermesToolRegistry::new();
        registry
            .register_browser_exec(BrowserExecConfig::new(None))
            .unwrap();
        registry
            .register_browser_cdp(BrowserExecConfig::new(None))
            .unwrap();
        let out = dispatch(&registry, BROWSER_EXEC_NAME, json!({ "action": "text" })).await;
        assert_eq!(out["is_error"], true, "{out}");
        assert_eq!(out["code"], "no_cdp_endpoint", "{out}");

        let out = dispatch(
            &registry,
            BROWSER_CDP_NAME,
            json!({ "method": "Browser.getVersion" }),
        )
        .await;
        assert_eq!(out["code"], "no_cdp_endpoint", "{out}");
    }

    #[tokio::test]
    async fn ssrf_floor_and_missing_element_are_named_errors() {
        let url = spawn_fake_cdp().await;
        let registry = HermesToolRegistry::new();
        registry
            .register_browser_exec(BrowserExecConfig::new(Some(url)))
            .unwrap();

        let out = dispatch(
            &registry,
            BROWSER_EXEC_NAME,
            json!({ "action": "goto", "url": "http://169.254.169.254/latest/meta-data/" }),
        )
        .await;
        assert_eq!(out["code"], "ssrf_blocked", "{out}");
        assert_eq!(out["is_error"], true, "{out}");

        let out = dispatch(
            &registry,
            BROWSER_EXEC_NAME,
            json!({ "action": "click", "selector": "#missing" }),
        )
        .await;
        assert_eq!(out["code"], "element_not_found", "{out}");
    }

    #[tokio::test]
    async fn cdp_passthrough_is_real() {
        let url = spawn_fake_cdp().await;
        let registry = HermesToolRegistry::new();
        registry
            .register_browser_cdp(BrowserExecConfig::new(Some(url)))
            .unwrap();
        let out = dispatch(
            &registry,
            BROWSER_CDP_NAME,
            json!({ "method": "Browser.getVersion" }),
        )
        .await;
        assert_eq!(out["content"]["success"], true, "{out}");
        assert_eq!(
            out["content"]["result"]["product"], "FakeChrome/1.0",
            "{out}"
        );

        // Small screenshots still pass through raw CDP under cap.
        let out = dispatch(
            &registry,
            BROWSER_CDP_NAME,
            json!({ "method": "Page.captureScreenshot", "params": {"format": "png"} }),
        )
        .await;
        assert_eq!(out["content"]["success"], true, "{out}");
        assert_eq!(out["content"]["result"]["data"], "aGVsbG8=", "{out}");
    }

    #[test]
    fn screenshot_over_cap_is_named_refusal_without_payload() {
        // Under cap: the unchanged success shape.
        let small = screenshot_payload("aGVsbG8=".to_owned());
        assert_eq!(small["success"], true, "{small}");
        assert_eq!(small["screenshot_base64"], "aGVsbG8=", "{small}");

        // Over cap: named refusal carrying lengths only — no
        // payload bytes reach the result (absence proof: the
        // serialized refusal contains no run of the payload).
        let big = "A".repeat(BROWSER_SCREENSHOT_MAX_BASE64_CHARS + 1);
        let refused = screenshot_payload(big);
        assert_eq!(refused["success"], false, "{refused}");
        assert_eq!(refused["code"], "screenshot_too_large", "{refused}");
        assert!(refused.get("screenshot_base64").is_none(), "{refused}");
        let error = refused["error"].as_str().expect("error text");
        assert!(
            error.contains(&BROWSER_SCREENSHOT_MAX_BASE64_CHARS.to_string()),
            "error names the cap: {error}"
        );
        assert!(
            !refused.to_string().contains(&"A".repeat(1024)),
            "refusal must not carry payload bytes"
        );
    }

    #[tokio::test]
    async fn dialog_without_endpoint_names_supervisor() {
        let registry = HermesToolRegistry::new();
        registry
            .register_browser_dialog(BrowserExecConfig::new(None))
            .unwrap();
        let out = dispatch(
            &registry,
            BROWSER_DIALOG_NAME,
            json!({ "action": "accept" }),
        )
        .await;
        assert_eq!(out["is_error"], true, "{out}");
        assert_eq!(out["error"], NO_SUPERVISOR_MESSAGE, "{out}");
    }

    #[tokio::test]
    async fn dialog_resolves_blocked_page_on_same_session() {
        let fake = DialogFake::spawn().await;
        let config = BrowserExecConfig::new(Some(fake.url.clone()));
        let registry = HermesToolRegistry::new();
        registry.register_browser_exec(config.clone()).unwrap();
        registry.register_browser_dialog(config.clone()).unwrap();

        // Start the shared session through a normal action.
        let out = dispatch(&registry, BROWSER_EXEC_NAME, json!({ "action": "text" })).await;
        assert_eq!(out["content"]["text"], "tools page text", "{out}");

        // A native dialog opens on the attached page session.
        fake.push(dialog_opening("S1", "confirm", "Leave this page?"));
        wait_pending(&config, 1).await;

        // The next action result publishes the pending dialog, so an
        // interrupted navigation can lead straight to a dialog call.
        let out = dispatch(&registry, BROWSER_EXEC_NAME, json!({ "action": "text" })).await;
        assert_eq!(out["content"]["pending_dialogs"][0]["id"], "d-1", "{out}");
        assert_eq!(
            out["content"]["pending_dialogs"][0]["type"], "confirm",
            "{out}"
        );
        assert_eq!(
            out["content"]["pending_dialogs"][0]["message"], "Leave this page?",
            "{out}"
        );

        // The dialog call resolves it on the same session: no
        // promptText for a confirm, whatever the caller passed.
        let out = dispatch(
            &registry,
            BROWSER_DIALOG_NAME,
            json!({ "action": "accept", "prompt_text": "ignored" }),
        )
        .await;
        assert_eq!(out["is_error"], false, "{out}");
        assert_eq!(out["content"]["success"], true, "{out}");
        assert_eq!(out["content"]["action"], "accept", "{out}");
        assert_eq!(out["content"]["dialog"]["id"], "d-1", "{out}");

        let calls = fake.dialog_calls();
        assert_eq!(calls.len(), 1, "{calls:?}");
        assert_eq!(calls[0]["sessionId"], "S1", "{calls:?}");
        assert_eq!(calls[0]["params"]["accept"], true, "{calls:?}");
        assert!(
            calls[0]["params"].get("promptText").is_none(),
            "promptText only for accepted prompts: {calls:?}"
        );
    }

    #[tokio::test]
    async fn dialog_multiple_targets_require_candidate_id() {
        let fake = DialogFake::spawn().await;
        let config = BrowserExecConfig::new(Some(fake.url.clone()));
        let registry = HermesToolRegistry::new();
        registry.register_browser_exec(config.clone()).unwrap();
        registry.register_browser_dialog(config.clone()).unwrap();

        let out = dispatch(&registry, BROWSER_EXEC_NAME, json!({ "action": "text" })).await;
        assert_eq!(out["content"]["text"], "tools page text", "{out}");

        // A second attached target, then one dialog per target.
        fake.push(json!({
            "method": "Target.attachedToTarget",
            "params": {"sessionId": "S2", "targetInfo": {"targetId": "T2"}},
        }));
        fake.push(dialog_opening("S1", "alert", "first"));
        fake.push(json!({
            "method": "Page.javascriptDialogOpening",
            "sessionId": "S2",
            "params": {
                "type": "prompt",
                "message": "second",
                "defaultPrompt": "dflt",
                "frameId": "F2",
            },
        }));
        wait_pending(&config, 2).await;

        // No id with two queued: exact error, insertion-ordered ids.
        let out = dispatch(
            &registry,
            BROWSER_DIALOG_NAME,
            json!({ "action": "dismiss" }),
        )
        .await;
        assert_eq!(out["is_error"], true, "{out}");
        assert_eq!(
            out["error"], "2 pending dialogs; specify dialog_id. Candidates: ['d-1', 'd-2']",
            "{out}"
        );

        // Unknown id against a live queue: exact error, sorted known.
        let out = dispatch(
            &registry,
            BROWSER_DIALOG_NAME,
            json!({ "action": "accept", "dialog_id": "d-9" }),
        )
        .await;
        assert_eq!(out["is_error"], true, "{out}");
        assert_eq!(
            out["error"], "dialog_id 'd-9' not found (known: ['d-1', 'd-2'])",
            "{out}"
        );

        // Disambiguated prompt accept carries promptText to its own session.
        let out = dispatch(
            &registry,
            BROWSER_DIALOG_NAME,
            json!({ "action": "accept", "dialog_id": "d-2", "prompt_text": "hi" }),
        )
        .await;
        assert_eq!(out["content"]["success"], true, "{out}");
        assert_eq!(out["content"]["dialog"]["id"], "d-2", "{out}");

        let calls = fake.dialog_calls();
        assert_eq!(calls.len(), 1, "{calls:?}");
        assert_eq!(calls[0]["sessionId"], "S2", "{calls:?}");
        assert_eq!(calls[0]["params"]["accept"], true, "{calls:?}");
        assert_eq!(calls[0]["params"]["promptText"], "hi", "{calls:?}");
    }

    #[tokio::test]
    async fn dialog_timeout_archives_and_unblocks() {
        let fake = DialogFake::spawn().await;
        let config = BrowserExecConfig::new(Some(fake.url.clone()))
            .dialog_timeout(Duration::from_millis(50));
        let registry = HermesToolRegistry::new();
        registry.register_browser_exec(config.clone()).unwrap();
        registry.register_browser_dialog(config.clone()).unwrap();

        let out = dispatch(&registry, BROWSER_EXEC_NAME, json!({ "action": "text" })).await;
        assert_eq!(out["content"]["text"], "tools page text", "{out}");

        fake.push(dialog_opening("S1", "confirm", "stale?"));
        wait_pending(&config, 1).await;
        tokio::time::sleep(Duration::from_millis(500)).await;

        // The watchdog dismissed it: the page is unblocked and the
        // handle no longer resolves.
        let calls = fake.dialog_calls();
        assert_eq!(calls.len(), 1, "{calls:?}");
        assert_eq!(calls[0]["sessionId"], "S1", "{calls:?}");
        assert_eq!(calls[0]["params"]["accept"], false, "{calls:?}");

        let out = dispatch(
            &registry,
            BROWSER_DIALOG_NAME,
            json!({ "action": "accept", "dialog_id": "d-1" }),
        )
        .await;
        assert_eq!(out["is_error"], true, "{out}");
        assert_eq!(out["error"], "no dialog is currently open", "{out}");

        // The archive names the watchdog as the closer.
        let out = dispatch(&registry, BROWSER_EXEC_NAME, json!({ "action": "text" })).await;
        assert_eq!(out["content"]["pending_dialogs"], json!([]), "{out}");
        assert_eq!(out["content"]["recent_dialogs"][0]["id"], "d-1", "{out}");
        assert_eq!(
            out["content"]["recent_dialogs"][0]["closed_by"], "watchdog",
            "{out}"
        );
    }

    #[tokio::test]
    async fn dialog_blocked_call_returns_snapshot_and_session_survives() {
        let fake = DialogFake::spawn().await;
        let config = BrowserExecConfig::new(Some(fake.url.clone()));
        let registry = HermesToolRegistry::new();
        registry.register_browser_exec(config.clone()).unwrap();
        registry.register_browser_dialog(config.clone()).unwrap();

        let out = dispatch(&registry, BROWSER_EXEC_NAME, json!({ "action": "text" })).await;
        assert_eq!(out["content"]["text"], "tools page text", "{out}");

        fake.push(dialog_opening("S1", "confirm", "blocked?"));
        wait_pending(&config, 1).await;

        // The page call outlasts its own timeout, but the result
        // still carries the pending dialog for the next call.
        let out = dispatch(
            &registry,
            BROWSER_EXEC_NAME,
            json!({ "action": "eval", "expression": "slow_reply", "timeout_s": 1 }),
        )
        .await;
        assert_eq!(out["is_error"], true, "{out}");
        assert_eq!(out["pending_dialogs"][0]["id"], "d-1", "{out}");

        // The actor stayed live: the next call reaches the same
        // session and the dialog still resolves there.
        let out = dispatch(&registry, BROWSER_EXEC_NAME, json!({ "action": "text" })).await;
        assert_eq!(out["content"]["text"], "tools page text", "{out}");
        let out = dispatch(
            &registry,
            BROWSER_DIALOG_NAME,
            json!({ "action": "dismiss" }),
        )
        .await;
        assert_eq!(out["content"]["success"], true, "{out}");
        assert_eq!(out["content"]["dialog"]["id"], "d-1", "{out}");
        let calls = fake.dialog_calls();
        assert_eq!(calls.len(), 1, "{calls:?}");
        assert_eq!(calls[0]["params"]["accept"], false, "{calls:?}");
    }

    #[tokio::test]
    async fn dialog_close_or_new_socket_invalidates_pending_handle() {
        let fake = DialogFake::spawn().await;
        let config = BrowserExecConfig::new(Some(fake.url.clone()));
        let registry = HermesToolRegistry::new();
        registry.register_browser_exec(config.clone()).unwrap();
        registry.register_browser_dialog(config.clone()).unwrap();

        let out = dispatch(&registry, BROWSER_EXEC_NAME, json!({ "action": "text" })).await;
        assert_eq!(out["content"]["text"], "tools page text", "{out}");

        fake.push(dialog_opening("S1", "alert", "doomed"));
        wait_pending(&config, 1).await;
        config.session.close().await;

        // The pending handle died with the session, retired as remote.
        let out = dispatch(
            &registry,
            BROWSER_DIALOG_NAME,
            json!({ "action": "accept", "dialog_id": "d-1" }),
        )
        .await;
        assert_eq!(out["is_error"], true, "{out}");
        assert_eq!(out["error"], "no dialog is currently open", "{out}");

        // Closed is terminal, but even the error result carries the archive.
        let out = dispatch(&registry, BROWSER_EXEC_NAME, json!({ "action": "text" })).await;
        assert_eq!(out["is_error"], true, "{out}");
        assert_eq!(out["code"], "cdp_error", "{out}");
        assert_eq!(out["recent_dialogs"][0]["id"], "d-1", "{out}");
        assert_eq!(out["recent_dialogs"][0]["closed_by"], "remote", "{out}");

        // A new socket (fresh scoped session) never knew that handle.
        let fresh = BrowserExecConfig::new(Some(fake.url.clone()));
        let second = HermesToolRegistry::new();
        second.register_browser_dialog(fresh.clone()).unwrap();
        let out = dispatch(
            &second,
            BROWSER_DIALOG_NAME,
            json!({ "action": "accept", "dialog_id": "d-1" }),
        )
        .await;
        assert_eq!(out["is_error"], true, "{out}");
        assert_eq!(out["error"], "no dialog is currently open", "{out}");
    }
}
