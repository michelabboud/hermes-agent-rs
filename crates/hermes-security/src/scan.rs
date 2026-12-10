//! Multi-pass secret scanning and redaction.
//!
//! The frozen scan contract (coordinator F2a) is [`ScanFinding`] /
//! [`SecretScanner`] below; consumers must use exactly these shapes.
//!
//! Pass order mirrors Python `agent/redact.py`'s
//! `redact_credential_shapes`: exact registered values and private-key
//! blocks first, then prefixed tokens, assignments, CLI flags, headers,
//! URL credentials, and JWTs. Every regex pass sits behind an
//! aho-corasick pre-screen over its literal prefixes, so a pass only runs
//! when a literal it could match is present (the Python
//! `_PREFIX_SUBSTRINGS` gate). Overlapping findings resolve to the
//! earliest start, then the highest-priority pass.
//!
//! `redact_text` deliberately differs from Python's head/tail
//! [`mask_token`] surface: findings are replaced whole with
//! `[REDACTED:<kind>]` markers (the package contract), which never
//! re-match any pass, so redaction is idempotent. `mask_token` is kept
//! for display surfaces that want Python's 6-head/4-tail mask.
//!
//! `fancy-regex` is used for exactly one pattern family (SendGrid keys,
//! which need negative lookahead). Its ReDoS guards are hard caps:
//! inputs over [`MAX_FANCY_INPUT_BYTES`] skip the fancy passes, at most
//! [`MAX_FANCY_MATCHES`] matches are collected, and collection stops
//! after [`MAX_FANCY_BUDGET_MS`] milliseconds of wall time (checked
//! every 32 iterations). The linear `regex` passes always still run.

use std::sync::OnceLock;
use std::time::{Duration, Instant};

use aho_corasick::AhoCorasick;
use regex::Regex;

/// One located secret inside scanned text. `start`/`end` are byte offsets
/// into the scanned `&str` (start inclusive, end exclusive).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScanFinding {
    pub kind: String,
    pub start: usize,
    pub end: usize,
}

/// Frozen F2a scan contract. Implementations must be usable through a
/// trait object (`Box<dyn SecretScanner>`).
pub trait SecretScanner: Send + Sync {
    fn scan_text(&self, text: &str) -> Vec<ScanFinding>;
    fn redact_text(&self, text: &str) -> String;
}

/// Hard cap on `fancy-regex` input size; larger inputs skip fancy passes.
pub const MAX_FANCY_INPUT_BYTES: usize = 512 * 1024;
/// Hard cap on matches collected from any single fancy pass.
pub const MAX_FANCY_MATCHES: usize = 1_000;
/// Wall-clock budget per fancy pass, in milliseconds.
pub const MAX_FANCY_BUDGET_MS: u64 = 250;
/// Hard cap on findings returned by one scan (after overlap resolution).
pub const MAX_FINDINGS: usize = 10_000;

/// Python `redact.py` `_mask_token`: empty or <18 chars (after stripping
/// control characters) becomes `***`; longer tokens keep head 6 / tail 4.
pub fn mask_token(token: &str) -> String {
    let cleaned: String = token
        .chars()
        .filter(|c| !c.is_control() || *c == '\t')
        .collect();
    // Python strips every control char including tab; mirror that here.
    let cleaned: String = cleaned.chars().filter(|c| !c.is_control()).collect();
    if cleaned.chars().count() < 18 {
        return "***".to_string();
    }
    let head: String = cleaned.chars().take(6).collect();
    let tail: String = cleaned.chars().skip(cleaned.chars().count() - 4).collect();
    format!("{head}...{tail}")
}

fn is_redaction_marker(value: &str) -> bool {
    value == "***" || value.starts_with("[REDACTED") || value.starts_with("«redacted")
}

const SECRET_WORDS: &[&str] = &[
    "api",
    "key",
    "token",
    "secret",
    "password",
    "passwd",
    "pass",
    "pw",
    "credential",
    "credentials",
    "auth",
    "bearer",
    "apikey",
    "authtoken",
    "accesstoken",
    "refreshtoken",
    "sessiontoken",
];

/// Split a field name into lowercase words at non-alphanumerics and at
/// camelCase transitions (`clientSecret` -> client, secret).
fn key_segments(key: &str) -> Vec<String> {
    let mut segments = Vec::new();
    let mut current = String::new();
    let mut prev: Option<char> = None;
    for ch in key.chars() {
        if !ch.is_ascii_alphanumeric() {
            if !current.is_empty() {
                segments.push(std::mem::take(&mut current).to_lowercase());
            }
            prev = None;
            continue;
        }
        let camel = matches!(prev, Some(p) if p.is_ascii_lowercase() && ch.is_ascii_uppercase());
        if camel && !current.is_empty() {
            segments.push(std::mem::take(&mut current).to_lowercase());
        }
        current.push(ch);
        prev = Some(ch);
    }
    if !current.is_empty() {
        segments.push(current.to_lowercase());
    }
    segments
}

fn segment_is_secret_word(segment: &str) -> bool {
    SECRET_WORDS.contains(&segment)
        // trailing plural s: PYTHON _is_word_end absorbs one `s` (tokens -> token)
        || segment
            .strip_suffix('s')
            .is_some_and(|s| SECRET_WORDS.contains(&s))
}

/// Python `_key_has_secret_keyword` subset: a secret word at a word
/// boundary (segment equality after snake/camel splitting), a
/// `password`/`passwd` word ending (concatenations like `dbpassword`),
/// glued credential env names, or — for all-caps keys only — an embedded
/// keyword (`MYTOKEN=` counts, `KEYBOARD=`/`PASSAGE=` do not).
fn key_has_secret_keyword(key: &str) -> bool {
    let trimmed = key.trim_matches(|c| c == '"' || c == '\'');
    let lower = trimmed.to_lowercase();
    if matches!(lower.as_str(), "pgpassword" | "mysql_pwd" | "sshpass") {
        return true;
    }
    if key_segments(trimmed)
        .iter()
        .any(|s| segment_is_secret_word(s))
    {
        return true;
    }
    // Concatenated password words: a segment ending in password/passwd.
    if key_segments(trimmed)
        .iter()
        .any(|s| (s.ends_with("password") || s.ends_with("passwd")) && s.len() > 8)
    {
        return true;
    }
    let all_caps = trimmed.chars().any(|c| c.is_ascii_uppercase())
        && !trimmed.chars().any(|c| c.is_ascii_lowercase());
    if all_caps {
        let upper = trimmed.to_ascii_uppercase();
        if upper.contains("KEYBOARD") || upper.contains("PASSAGE") {
            return false;
        }
        return [
            "API_KEY",
            "APIKEY",
            "TOKEN",
            "SECRET",
            "PASSWORD",
            "PASSWD",
            "CREDENTIAL",
            "AUTH",
        ]
        .iter()
        .any(|kw| upper.contains(kw));
    }
    false
}

fn has_password_keyword(key: &str) -> bool {
    key_segments(key).iter().any(|s| {
        matches!(s.as_str(), "password" | "passwd")
            || ((s.ends_with("password") || s.ends_with("passwd")) && s.len() > 8)
    })
}

fn key_is_strong(key: &str) -> bool {
    if has_password_keyword(key) {
        return true;
    }
    let segments = key_segments(key);
    if segments.iter().any(|s| {
        matches!(
            s.as_str(),
            "secret"
                | "credential"
                | "credentials"
                | "auth"
                | "bearer"
                | "apikey"
                | "authtoken"
                | "accesstoken"
                | "refreshtoken"
                | "sessiontoken"
                | "passwd"
                | "password"
        )
    }) {
        return true;
    }
    // Qualified key names: secret/private/signing/... + key, api/access + key|token.
    if segments.last().is_some_and(|l| l == "key" || l == "keys") {
        return segments[..segments.len().saturating_sub(1)]
            .iter()
            .any(|s| {
                matches!(
                    s.as_str(),
                    "secret"
                        | "private"
                        | "signing"
                        | "encryption"
                        | "encrypt"
                        | "master"
                        | "hmac"
                        | "symmetric"
                        | "access"
                        | "api"
                )
            });
    }
    segments.windows(2).any(|w| {
        (w[0] == "api" || w[0] == "access" || w[0] == "refresh" || w[0] == "session")
            && (w[1] == "key" || w[1] == "token" || w[1] == "keys" || w[1] == "tokens")
    })
}

fn looks_like_opaque_credential(value: &str) -> bool {
    if is_redaction_marker(value) {
        return true;
    }
    if value.len() >= 16 && value.chars().all(|c| c.is_ascii_hexdigit()) {
        return true;
    }
    if value.len() >= 20
        && value
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || "_./+=-".contains(c))
    {
        return true;
    }
    if value.len() < 12 {
        return false;
    }
    let classes = [
        value.chars().any(|c| c.is_ascii_lowercase()),
        value.chars().any(|c| c.is_ascii_uppercase()),
        value.chars().any(|c| c.is_ascii_digit()),
    ]
    .iter()
    .filter(|b| **b)
    .count();
    classes >= 2
}

fn value_has_opaque_path_segment(value: &str) -> bool {
    value.split('/').any(|seg| {
        seg.len() >= 16
            && seg.chars().any(|c| c.is_ascii_lowercase())
            && seg.chars().any(|c| c.is_ascii_uppercase())
            && seg.chars().any(|c| c.is_ascii_digit())
            && !seg.contains('.')
    })
}

/// Shared assignment gate (Python `_should_redact_assignment` subset).
fn should_redact_assignment(key: &str, value: &str) -> bool {
    if value.is_empty() || is_redaction_marker(value) {
        return false;
    }
    if ["true", "false", "yes", "no", "on", "off", "null", "none"]
        .contains(&value.to_lowercase().as_str())
    {
        return false;
    }
    if value.starts_with("os.getenv")
        || value.starts_with("os.environ")
        || value.starts_with("process.env")
        || value.starts_with("$ENV{")
    {
        return false;
    }
    if !key_has_secret_keyword(key) {
        return false;
    }
    let password_key = has_password_keyword(key);
    if value.chars().all(|c| c.is_ascii_digit()) {
        return password_key;
    }
    if (value.starts_with('$') || value.starts_with("~/") || value.starts_with('/'))
        && !password_key
        && !value_has_opaque_path_segment(value)
    {
        return false;
    }
    password_key || key_is_strong(key) || looks_like_opaque_credential(value)
}

struct RegexPass {
    kind: &'static str,
    pattern: &'static str,
    prescreen: &'static [&'static str],
    priority: u32,
}

/// Vendor-prefix families: a curated subset of Python `_PREFIX_PATTERNS`
/// (the families named in the package plus the common vendor prefixes from
/// slices 14/30). Patterns intentionally mirror Python's shapes; the
/// lookbehind guard is applied as a post-filter on the preceding byte.
const PREFIX_PASSES: &[RegexPass] = &[
    RegexPass {
        kind: "api_key",
        pattern: r"sk-[A-Za-z0-9_-](?:\.?[A-Za-z0-9_-]){9,}",
        prescreen: &["sk-"],
        priority: 20,
    },
    RegexPass {
        kind: "api_key",
        pattern: r"sk_[A-Za-z0-9_]{10,}",
        prescreen: &["sk_"],
        priority: 20,
    },
    RegexPass {
        kind: "github_token",
        pattern: r"ghp_[A-Za-z0-9]{10,}",
        prescreen: &["ghp_"],
        priority: 20,
    },
    RegexPass {
        kind: "github_token",
        pattern: r"github_pat_[A-Za-z0-9_]{10,}",
        prescreen: &["github_pat_"],
        priority: 20,
    },
    RegexPass {
        kind: "github_token",
        pattern: r"gho_[A-Za-z0-9]{10,}",
        prescreen: &["gho_"],
        priority: 20,
    },
    RegexPass {
        kind: "github_token",
        pattern: r"ghu_[A-Za-z0-9]{10,}",
        prescreen: &["ghu_"],
        priority: 20,
    },
    RegexPass {
        kind: "github_token",
        pattern: r"ghs_[A-Za-z0-9]{10,}",
        prescreen: &["ghs_"],
        priority: 20,
    },
    RegexPass {
        kind: "github_token",
        pattern: r"ghr_[A-Za-z0-9]{10,}",
        prescreen: &["ghr_"],
        priority: 20,
    },
    RegexPass {
        kind: "slack_token",
        pattern: r"xox[baprs]-[A-Za-z0-9-]{10,}",
        prescreen: &["xox"],
        priority: 20,
    },
    RegexPass {
        kind: "slack_token",
        pattern: r"xapp-\d+-[A-Za-z0-9-]{10,}",
        prescreen: &["xapp-"],
        priority: 20,
    },
    RegexPass {
        kind: "google_api_key",
        pattern: r"AIza[A-Za-z0-9_-]{30,}",
        prescreen: &["AIza"],
        priority: 20,
    },
    RegexPass {
        kind: "google_api_key",
        pattern: r"GOCSPX-[A-Za-z0-9_-]{8,}",
        prescreen: &["GOCSPX-"],
        priority: 20,
    },
    RegexPass {
        kind: "google_api_key",
        pattern: r"ya29\.(?:[a-z]\.)?[A-Za-z0-9_-]{20,}",
        prescreen: &["ya29."],
        priority: 20,
    },
    RegexPass {
        kind: "google_api_key",
        pattern: r"1//0[A-Za-z0-9_-]{20,}",
        prescreen: &["1//0"],
        priority: 20,
    },
    RegexPass {
        kind: "aws_access_key",
        pattern: r"(?:AKIA|ASIA)[A-Z0-9]{16}",
        prescreen: &["AKIA", "ASIA"],
        priority: 15,
    },
    RegexPass {
        kind: "stripe_key",
        pattern: r"(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{10,}",
        prescreen: &["sk_live_", "sk_test_", "rk_live_"],
        priority: 20,
    },
    RegexPass {
        kind: "huggingface_token",
        pattern: r"hf_[A-Za-z0-9]{10,}",
        prescreen: &["hf_"],
        priority: 20,
    },
    RegexPass {
        kind: "npm_token",
        pattern: r"npm_[A-Za-z0-9]{10,}",
        prescreen: &["npm_"],
        priority: 20,
    },
    RegexPass {
        kind: "pypi_token",
        pattern: r"pypi-[A-Za-z0-9_-]{10,}",
        prescreen: &["pypi-"],
        priority: 20,
    },
    RegexPass {
        kind: "gitlab_token",
        pattern: r"glpat-[A-Za-z0-9_-]{10,}",
        prescreen: &["glpat-"],
        priority: 20,
    },
    RegexPass {
        kind: "api_key",
        pattern: r"pplx-[A-Za-z0-9]{10,}",
        prescreen: &["pplx-"],
        priority: 20,
    },
    RegexPass {
        kind: "api_key",
        pattern: r"dop_v1_[A-Za-z0-9]{10,}",
        prescreen: &["dop_v1_"],
        priority: 20,
    },
    RegexPass {
        kind: "api_key",
        pattern: r"gsk_[A-Za-z0-9]{10,}",
        prescreen: &["gsk_"],
        priority: 20,
    },
    RegexPass {
        kind: "api_key",
        pattern: r"xai-[A-Za-z0-9]{30,}",
        prescreen: &["xai-"],
        priority: 20,
    },
    RegexPass {
        kind: "api_key",
        pattern: r"fal_[A-Za-z0-9_-]{10,}",
        prescreen: &["fal_"],
        priority: 20,
    },
    RegexPass {
        kind: "api_key",
        pattern: r"ntn_[A-Za-z0-9]{10,}",
        prescreen: &["ntn_"],
        priority: 20,
    },
    RegexPass {
        kind: "private_key",
        pattern: r"AGE-SECRET-KEY-1[0-9A-Z]{20,}",
        prescreen: &["AGE-SECRET-KEY-1"],
        priority: 5,
    },
];

fn prescreen_automaton() -> &'static AhoCorasick {
    static AC: OnceLock<AhoCorasick> = OnceLock::new();
    AC.get_or_init(|| {
        let mut literals: Vec<&str> = Vec::new();
        for pass in PREFIX_PASSES {
            literals.extend(pass.prescreen.iter().copied());
        }
        literals.extend([
            "-----BEGIN",
            "-----END",
            "eyJ",
            "SG.",
            "=",
            "://",
            "Authorization",
            "authorization",
            "Cookie",
            "cookie",
            "-password",
            "--password",
            "--token",
            "--secret",
            "--api",
            "-api",
            "docker",
            "hooks.slack.com",
            "discord",
            "discordapp.com",
            "Bearer",
            "bearer",
        ]);
        AhoCorasick::new(literals).expect("static prescreen literals")
    })
}

fn present_literals(text: &str) -> Vec<String> {
    let ac = prescreen_automaton();
    let mut found: Vec<String> = Vec::new();
    for hit in ac.find_iter(text) {
        let lit = &text[hit.start()..hit.end()];
        if !found.iter().any(|f| f == lit) {
            found.push(lit.to_string());
            if found.len() >= ac.patterns_len() {
                break;
            }
        }
    }
    found
}

fn has_any(literals: &[String], needles: &[&str]) -> bool {
    needles.iter().any(|n| literals.iter().any(|l| l == n))
}

fn compiled(pattern: &'static str) -> Regex {
    // Leak-free per-pattern cache keyed by pattern text via a static map.
    static CACHE: OnceLock<std::sync::Mutex<std::collections::HashMap<&'static str, Regex>>> =
        OnceLock::new();
    let cache = CACHE.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
    cache
        .lock()
        .unwrap()
        .entry(pattern)
        .or_insert_with(|| Regex::new(pattern).expect("static pattern compiles"))
        .clone()
}

fn prev_is_word_char(text: &str, start: usize) -> bool {
    text[..start]
        .chars()
        .next_back()
        .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

fn push_candidate(
    out: &mut Vec<(u32, ScanFinding)>,
    priority: u32,
    kind: &str,
    start: usize,
    end: usize,
    text: &str,
) {
    if start >= end || end > text.len() {
        return;
    }
    if is_redaction_marker(&text[start..end]) {
        return;
    }
    out.push((
        priority,
        ScanFinding {
            kind: kind.to_string(),
            start,
            end,
        },
    ));
}

fn scan_pem_blocks(text: &str, out: &mut Vec<(u32, ScanFinding)>) {
    // Terminated PEM + PGP blocks (Python _PRIVATE_KEY_RE shapes).
    let pem = compiled(r"-----BEGIN[A-Z ]*PRIVATE KEY-----[\s\S]*?-----END[A-Z ]*PRIVATE KEY-----");
    for m in pem.find_iter(text) {
        push_candidate(out, 5, "private_key", m.start(), m.end(), text);
    }
    let pgp = compiled(
        r"-----BEGIN PGP PRIVATE KEY BLOCK-----[\s\S]*?-----END PGP PRIVATE KEY BLOCK-----",
    );
    for m in pgp.find_iter(text) {
        push_candidate(out, 5, "private_key", m.start(), m.end(), text);
    }
    // Unterminated BEGIN ... PRIVATE KEY header with no END after it:
    // mask to end of input (Python partial-key pass, fail-closed).
    let mut search_from = 0usize;
    while let Some(rel) = text[search_from..].find("PRIVATE KEY-----") {
        let header_start = text[..search_from + rel]
            .rfind("-----BEGIN")
            .unwrap_or(search_from + rel);
        let after = search_from + rel + "PRIVATE KEY-----".len();
        if !text[after..].contains("PRIVATE KEY-----") {
            push_candidate(out, 6, "private_key", header_start, text.len(), text);
            break;
        }
        search_from = after;
    }
}

fn scan_jwt(text: &str, out: &mut Vec<(u32, ScanFinding)>) {
    let jwt = compiled(r"eyJ[A-Za-z0-9_-]{10,}(?:\.[A-Za-z0-9_-]{4,}){0,2}");
    for m in jwt.find_iter(text) {
        if !prev_is_word_char(text, m.start()) {
            push_candidate(out, 20, "jwt", m.start(), m.end(), text);
        }
    }
}

fn strip_quotes(value: &str) -> &str {
    value
        .strip_prefix(['"', '\''])
        .and_then(|v| v.strip_suffix(['"', '\'']))
        .unwrap_or(value)
}

fn is_env_lookup(value: &str) -> bool {
    value.starts_with("os.getenv")
        || value.starts_with("os.environ")
        || value.starts_with("process.env")
        || value.starts_with("$ENV{")
}

fn in_url_token(text: &str, key_start: usize) -> bool {
    let token_start = text[..key_start]
        .rfind(|c: char| c.is_whitespace())
        .map(|i| i + 1)
        .unwrap_or(0);
    let segment = &text[token_start..key_start];
    segment.contains("://") || segment.ends_with('?') || segment.contains('&')
}

fn scan_assignments(text: &str, out: &mut Vec<(u32, ScanFinding)>) {
    let re =
        compiled(r#"([A-Za-z_][A-Za-z0-9_.\-]{0,100}?)\s*=\s*(?:'([^'\n]*)'|"([^"\n]*)"|(\S+))"#);
    for caps in re.captures_iter(text) {
        let key = caps.get(1).unwrap();
        let value = caps
            .get(2)
            .or_else(|| caps.get(3))
            .or_else(|| caps.get(4))
            .unwrap();
        if in_url_token(text, key.start()) {
            continue;
        }
        let raw = &text[value.start()..value.end()];
        if is_env_lookup(raw) {
            continue;
        }
        // Trailing punctuation is not part of quoted/bare values in prose
        // like `password=hunter2.`; the bare branch is \S+ so trim a final
        // '.' or ',' only when the value also has other credential shape.
        let (v_start, v_end) = (value.start(), value.end());
        if should_redact_assignment(key.as_str(), raw) {
            push_candidate(out, 30, "env_assignment", v_start, v_end, text);
        }
    }
}

fn scan_json_fields(text: &str, out: &mut Vec<(u32, ScanFinding)>) {
    let re = compiled(r#"\"([A-Za-z0-9_.\-]{1,128})\"\s*:\s*\"((?:\\.|[^"\\\n])*)\""#);
    for caps in re.captures_iter(text) {
        let key = caps.get(1).unwrap().as_str();
        // Python skips the exact `apiKey` field name (config fixtures).
        if key.eq_ignore_ascii_case("apikey") {
            continue;
        }
        let value = caps.get(2).unwrap();
        let raw = value.as_str().replace("\\/", "/").replace("\\\"", "\"");
        if should_redact_assignment(key, &raw) {
            push_candidate(out, 30, "json_field", value.start(), value.end(), text);
        }
    }
}

fn flag_value_is_placeholder(inner: &str, quoted: bool) -> bool {
    if quoted || inner.is_empty() {
        return false;
    }
    if inner.chars().all(|c| c.is_ascii_uppercase() || c == '_') && inner.len() >= 2 {
        return true; // TOKEN / DB_PASSWORD metavars
    }
    if inner.chars().all(|c| c.is_ascii_lowercase()) && inner.len() <= 8 {
        return true; // short prose word after a space-separated flag
    }
    // one-hump camelCase type name (cobra stringArray)
    let mut humps = 0;
    let mut prev_lower = false;
    for c in inner.chars() {
        if c.is_ascii_uppercase() && prev_lower {
            humps += 1;
        }
        prev_lower = c.is_ascii_lowercase();
    }
    humps == 1 && inner.chars().all(|c| c.is_ascii_alphanumeric())
}

fn scan_cli_flags(text: &str, out: &mut Vec<(u32, ScanFinding)>) {
    let re = compiled(
        r#"(?i)(--(?:password|passwd|passphrase|pass|token|api[-_]?key|apikey|client[-_]?secret|access[-_]?key|account[-_]?key|auth[-_]?token|session[-_]?token|secret|bearer|credential)s?|\-[A-Za-z]*(?:password|passwd|passphrase|pass|token|api[-_]?key|apikey|client[-_]?secret|auth[-_]?token|secret)s?)(?P<sep>\s*=\s*|\s+)(?P<val>'[^'\n]*'|\"[^\"\n]*\"|\S+)"#,
    );
    for caps in re.captures_iter(text) {
        let value = caps.name("val").unwrap();
        let sep = caps.name("sep").unwrap().as_str();
        let raw = value.as_str();
        let inner = strip_quotes(raw);
        let quoted = inner.len() != raw.len();
        if inner.is_empty() || is_redaction_marker(inner) {
            continue;
        }
        if inner.starts_with(['$', '<', '{', '%']) {
            continue;
        }
        if !sep.contains('=') {
            if inner.chars().all(|c| c.is_ascii_digit()) {
                continue; // --token 60 is a timeout
            }
            if flag_value_is_placeholder(inner, quoted) {
                continue;
            }
        }
        push_candidate(out, 30, "cli_flag", value.start(), value.end(), text);
    }
    // docker/podman login -p <value>
    let login = compiled(
        r#"(?i)\b(?:docker|podman|nerdctl)\s+login\b[^\n;|&]*?\s-p\s+(?P<val>'[^'\n]*'|\"[^\"\n]*\"|\S+)"#,
    );
    for caps in login.captures_iter(text) {
        let value = caps.name("val").unwrap();
        let inner = strip_quotes(value.as_str());
        if inner.is_empty() || is_redaction_marker(inner) || inner.starts_with('$') {
            continue;
        }
        push_candidate(out, 30, "cli_flag", value.start(), value.end(), text);
    }
}

fn is_userinfo_placeholder(password: &str) -> bool {
    password.starts_with(['{', '$', '<', '%'])
        || is_redaction_marker(password)
        || password.eq_ignore_ascii_case("password")
        || password.eq_ignore_ascii_case("placeholder")
        || password.eq_ignore_ascii_case("yourpassword")
}

fn scan_url_credentials(text: &str, out: &mut Vec<(u32, ScanFinding)>) {
    // scheme://user:password@host — password span only.
    let userinfo = compiled(
        r#"(?P<scheme>[A-Za-z][A-Za-z0-9+.\-]*://)(?P<user>[^/\s:@\"']+):(?P<pw>[^/\s@\"']+)@"#,
    );
    for caps in userinfo.captures_iter(text) {
        let pw = caps.name("pw").unwrap();
        let user = caps.name("user").unwrap().as_str();
        // An already-redacted bare token (`[REDACTED:url_token]@host`) must
        // not re-match as user/password on a second pass.
        if user.starts_with("[REDACTED") || pw.as_str().contains("[REDACTED") {
            continue;
        }
        if !is_userinfo_placeholder(pw.as_str()) {
            push_candidate(out, 25, "url_password", pw.start(), pw.end(), text);
        }
    }
    // scheme://BARETOKEN@host (no colon) for credential-bearing schemes.
    let bare = compiled(
        r#"(?P<scheme>(?:https?|wss?|git|ssh|ftp|ftps|sftp)://)(?P<tok>[^\s:@\"'/]{8,})(?P<at>@[^\s\"']+)"#,
    );
    for caps in bare.captures_iter(text) {
        let tok = caps.name("tok").unwrap();
        let raw = tok.as_str();
        // A hostname-shaped token (all-alpha dotted labels) is a host, not a credential.
        let hostname_shaped = raw.contains('.')
            && raw
                .split('.')
                .all(|seg| !seg.is_empty() && seg.chars().all(|c| c.is_ascii_alphabetic()));
        if !hostname_shaped && !is_redaction_marker(raw) {
            push_candidate(out, 25, "url_token", tok.start(), tok.end(), text);
        }
    }
    // Incoming-webhook URLs: the secret path segment is the credential.
    let slack = compiled(
        r"(https?://hooks\.slack(?:-gov)?\.com/(?:services|workflows|triggers)/[A-Za-z0-9]+/[A-Za-z0-9]+/)([A-Za-z0-9]{8,})",
    );
    for caps in slack.captures_iter(text) {
        let m = caps.get(2).unwrap();
        push_candidate(out, 25, "url_token", m.start(), m.end(), text);
    }
    let discord = compiled(
        r"(https?://(?:canary\.|ptb\.|www\.)?discord(?:app)?\.com/api/(?:v\d+/)?webhooks/\d+/)([\w-]{8,})",
    );
    for caps in discord.captures_iter(text) {
        let m = caps.get(2).unwrap();
        push_candidate(out, 25, "url_token", m.start(), m.end(), text);
    }
}

fn scan_headers(text: &str, out: &mut Vec<(u32, ScanFinding)>) {
    let auth = compiled(r"(?i)\b(authorization\s*:\s*(?:bearer|basic|digest|token)?\s*)(\S{8,})");
    for caps in auth.captures_iter(text) {
        let m = caps.get(2).unwrap();
        if !is_redaction_marker(m.as_str()) {
            push_candidate(out, 25, "authorization_header", m.start(), m.end(), text);
        }
    }
    let cookie = compiled(r"(?i)\b(cookie\s*:\s*)(\S[^\n]*?)(\s*$|\s{2,}|\n|$)");
    for caps in cookie.captures_iter(text) {
        let m = caps.get(2).unwrap();
        let value = m.as_str().trim_end();
        if value.len() >= 8 && !is_redaction_marker(value) {
            push_candidate(
                out,
                25,
                "cookie_header",
                m.start(),
                m.start() + value.len(),
                text,
            );
        }
    }
    // Bare Bearer residue (egress sweep): opaque token after the scheme word.
    let bearer = compiled(r"(?i)(^|[^A-Za-z0-9_])(Bearer\s+)([A-Za-z0-9._~+/-]{20,}=*)");
    for caps in bearer.captures_iter(text) {
        let m = caps.get(3).unwrap();
        push_candidate(out, 25, "bearer_token", m.start(), m.end(), text);
    }
}

fn scan_telegram(text: &str, out: &mut Vec<(u32, ScanFinding)>) {
    let re = compiled(r"(\d{8,}):([A-Za-z0-9_-]{30,})");
    for caps in re.captures_iter(text) {
        let whole = caps.get(0).unwrap();
        let body = caps.get(2).unwrap();
        // Optional literal `bot` immediately before the id (api.telegram.org/bot<id>:<token>).
        let before = &text[..whole.start()];
        if before
            .chars()
            .next_back()
            .is_some_and(|c| c.is_ascii_alphanumeric() && !before.ends_with("bot"))
        {
            continue;
        }
        push_candidate(out, 25, "telegram_token", body.start(), body.end(), text);
    }
}

fn scan_sendgrid_fancy(text: &str, out: &mut Vec<(u32, ScanFinding)>) {
    if text.len() > MAX_FANCY_INPUT_BYTES {
        return; // hard cap: fancy passes are skipped on oversized input
    }
    // SendGrid keys need negative lookahead (not expressible in `regex`):
    // a bare key id masks unless it reads as a snake_case/UPPER_SNAKE name
    // or a call `SG.name(`. Bounded by the caps documented at module level.
    static SENDGRID: OnceLock<fancy_regex::Regex> = OnceLock::new();
    let re = SENDGRID.get_or_init(|| {
        fancy_regex::Regex::new(
            r"SG\.(?:[A-Za-z0-9_-]{22,}\.[A-Za-z0-9_-]{10,}|(?![a-z0-9_]{22,}(?![A-Za-z0-9_-]))(?![A-Z0-9_]{22,}(?![A-Za-z0-9_-]))[A-Za-z0-9_-]{22,}(?!\())",
        )
        .expect("sendgrid pattern compiles")
    });
    let started = Instant::now();
    let budget = Duration::from_millis(MAX_FANCY_BUDGET_MS);
    let mut matches = re.find_iter(text);
    let mut count = 0usize;
    loop {
        if count >= MAX_FANCY_MATCHES {
            break;
        }
        if count.is_multiple_of(32) && started.elapsed() > budget {
            break;
        }
        match matches.next() {
            Some(Ok(m)) => {
                count += 1;
                if !prev_is_word_char(text, m.start()) {
                    push_candidate(out, 20, "sendgrid_key", m.start(), m.end(), text);
                }
            }
            Some(Err(_)) => break, // backtracking fuse: stop this pass, others still run
            None => break,
        }
    }
}

fn resolve_overlaps(mut candidates: Vec<(u32, ScanFinding)>) -> Vec<ScanFinding> {
    candidates.sort_by(|a, b| {
        a.1.start
            .cmp(&b.1.start)
            .then(a.0.cmp(&b.0))
            .then(b.1.end.cmp(&a.1.end))
    });
    let mut accepted: Vec<ScanFinding> = Vec::new();
    let mut last_end = 0usize;
    for (_, finding) in candidates {
        if finding.start >= last_end {
            last_end = finding.end;
            accepted.push(finding);
            if accepted.len() >= MAX_FINDINGS {
                break;
            }
        }
    }
    accepted
}

/// Default multi-pass secret scanner. Construct once and reuse; regexes
/// are compiled once into a process-wide cache.
#[derive(Debug, Default)]
pub struct RegexSecretScanner {
    exact_values: Vec<String>,
    exact_automaton: Option<AhoCorasick>,
}

impl RegexSecretScanner {
    pub fn new() -> Self {
        Self::default()
    }

    /// Scanner that additionally scrubs exact registered values (the
    /// Python vault/scope scrub). Values shorter than 8 chars are ignored,
    /// mirroring Python's secret-source floor.
    pub fn with_exact_values(values: Vec<String>) -> Self {
        let kept: Vec<String> = values
            .into_iter()
            .filter(|v| v.chars().count() >= 8)
            .collect();
        let automaton = if kept.is_empty() {
            None
        } else {
            AhoCorasick::new(&kept).ok()
        };
        RegexSecretScanner {
            exact_values: kept,
            exact_automaton: automaton,
        }
    }
}

impl SecretScanner for RegexSecretScanner {
    fn scan_text(&self, text: &str) -> Vec<ScanFinding> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut candidates: Vec<(u32, ScanFinding)> = Vec::new();
        if let Some(ac) = &self.exact_automaton {
            for hit in ac.find_iter(text) {
                let _ = self.exact_values.len();
                push_candidate(
                    &mut candidates,
                    1,
                    "exact_secret",
                    hit.start(),
                    hit.end(),
                    text,
                );
            }
        }
        let literals = present_literals(text);
        if text.contains("PRIVATE KEY-----") || text.contains("AGE-SECRET-KEY-1") {
            scan_pem_blocks(text, &mut candidates);
        }
        for pass in PREFIX_PASSES {
            if !has_any(&literals, pass.prescreen) {
                continue;
            }
            let re = compiled(pass.pattern);
            for m in re.find_iter(text) {
                if prev_is_word_char(text, m.start()) {
                    continue;
                }
                push_candidate(
                    &mut candidates,
                    pass.priority,
                    pass.kind,
                    m.start(),
                    m.end(),
                    text,
                );
            }
        }
        if literals.iter().any(|l| l == "SG.") {
            scan_sendgrid_fancy(text, &mut candidates);
        }
        if text.contains("eyJ") {
            scan_jwt(text, &mut candidates);
        }
        if has_any(
            &literals,
            &[
                "=",
                "--password",
                "--token",
                "--secret",
                "--api",
                "-password",
                "-api",
                "docker",
            ],
        ) {
            scan_assignments(text, &mut candidates);
            scan_cli_flags(text, &mut candidates);
        }
        if text.contains('"') && text.contains(':') {
            scan_json_fields(text, &mut candidates);
        }
        if has_any(
            &literals,
            &["://", "hooks.slack.com", "discord", "discordapp.com"],
        ) {
            scan_url_credentials(text, &mut candidates);
        }
        if has_any(
            &literals,
            &[
                "Authorization",
                "authorization",
                "Cookie",
                "cookie",
                "Bearer",
                "bearer",
            ],
        ) {
            scan_headers(text, &mut candidates);
        }
        if text.contains(':') {
            scan_telegram(text, &mut candidates);
        }
        resolve_overlaps(candidates)
    }

    fn redact_text(&self, text: &str) -> String {
        let findings = self.scan_text(text);
        if findings.is_empty() {
            return text.to_string();
        }
        let mut out = String::with_capacity(text.len());
        let mut cursor = 0usize;
        for finding in &findings {
            out.push_str(&text[cursor..finding.start]);
            out.push_str("[REDACTED:");
            out.push_str(&finding.kind);
            out.push(']');
            cursor = finding.end;
        }
        out.push_str(&text[cursor..]);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mask_token_mirrors_python() {
        assert_eq!(mask_token(""), "***");
        assert_eq!(mask_token("short"), "***");
        assert_eq!(mask_token("sk-1234567890abcdefghij"), "sk-123...ghij");
    }

    #[test]
    fn key_keyword_boundaries() {
        assert!(key_has_secret_keyword("API_KEY"));
        assert!(key_has_secret_keyword("MYTOKEN"));
        assert!(key_has_secret_keyword("dbpassword"));
        assert!(!key_has_secret_keyword("KEYBOARD"));
        assert!(!key_has_secret_keyword("secretary"));
        assert!(!key_has_secret_keyword("tokenizer"));
    }
}
