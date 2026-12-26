//! Desktop preview pane open, close, read, drive, and annotate tools (plan 10 D08b).
//!
//! Ports the Python `desktop_ui` preview tool schemas, validation rules, error
//! messages, target normalization, and probe-timeout/cooldown ladder from:
//! - `tools/open_preview_tool.py` (`_normalize_target`, `open_preview_tool`)
//! - `tools/preview_tool.py` (`PREVIEW_SCHEMA`, `preview_close`, `_handle_preview`)
//! - `tools/read_preview_tool.py` (`read_preview_tool`)
//! - `tools/drive_preview_tool.py` (`ACT_PREVIEW_SCHEMA`, `drive_preview_tool`)
//! - `tools/annotate_preview_tool.py` (`ANNOTATE_PREVIEW_SCHEMA`, `annotate_preview_tool`, `WIRE`)
//! - `gateway/local_desktop_ui.py` (10s probe, 45s subsequent, 30s failed-probe cooldown)
//!
//! Registration runs exclusively through [`HermesToolRegistry::register_desktop_preview`]
//! (or [`HermesToolRegistry::register_desktop_preview_with_state`] when the host needs to
//! reset probe state on renderer reattach). Local file targets are allowed only when a
//! trusted `workspace_root` is provided and the canonicalized target is strictly contained
//! inside it, exists, and is a regular file (never a directory). No raw script execution,
//! vault operations, or alternate browser protocols are exposed through this bridge.

use std::net::Ipv6Addr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use hermes_contracts::{ContractsResult, ToolSpec};
use hermes_security::{RegexSecretScanner, SecretScanner};
use serde_json::{Map, Value, json};

use crate::desktop_ui::{DesktopUi, passthrough_json};
use crate::registry::{HermesToolRegistry, RegistrationOptions, ToolHandler, handler_fn};

/// Canonical tool name for opening, closing, or reading the preview pane.
pub const DESKTOP_PREVIEW_NAME: &str = "desktop_preview";
/// Canonical tool name for interacting with the preview-pane page.
pub const DRIVE_PREVIEW_NAME: &str = "drive_preview";
/// Canonical tool name for placing persistent annotations on the preview page.
pub const ANNOTATE_PREVIEW_NAME: &str = "annotate_preview";

/// Supported `drive_preview` verbs (Python `drive_preview_tool.ACTIONS`).
pub const DRIVE_ACTIONS: &[&str] = &[
    "elements", "click", "hover", "type", "scroll", "press", "strobe", "back", "forward", "reload",
];
/// Supported `drive_preview` scroll jump endpoints (Python `SCROLL_TO`).
pub const SCROLL_TO: &[&str] = &["top", "bottom"];
/// Verbs that require a `ref` or CSS `selector` (Python `NEEDS_TARGET`).
const NEEDS_TARGET: &[&str] = &["click", "hover", "type", "press"];
/// Supported `annotate_preview` verbs (Python `annotate_preview_tool.ACTIONS`).
pub const ANNOTATE_ACTIONS: &[&str] = &["add", "hold", "remove", "clear"];

/// Deadline for `preview.read` requests (Python `_PREVIEW_READ_TIMEOUT_S`).
pub const PREVIEW_READ_TIMEOUT: Duration = Duration::from_secs(45);
/// Deadline for `preview.act` once an owner renderer has answered (Python `_PREVIEW_ACTION_TIMEOUT_S`).
pub const PREVIEW_ACTION_TIMEOUT: Duration = Duration::from_secs(45);
/// Short probe deadline until a renderer answers `preview.act` (Python `_PREVIEW_ACTION_PROBE_TIMEOUT_S`).
pub const PREVIEW_ACTION_PROBE_TIMEOUT: Duration = Duration::from_secs(10);
/// Cooldown after an unanswered `preview.act` probe (Python `_PREVIEW_ACTION_REPROBE_COOLDOWN_S`).
pub const PREVIEW_ACTION_REPROBE_COOLDOWN: Duration = Duration::from_secs(30);

const PREVIEW_UNAVAILABLE: &str = "The preview pane is only available in the Hermes desktop app.";
const PREVIEW_URL_REQUIRED: &str = "url is required — a web URL (https://…), a localhost dev server, or a file path to show in the preview pane.";
const READ_PREVIEW_NOT_INTEGERS: &str = "start and count must be integers.";
const READ_PREVIEW_FAIL_PREFIX: &str = "Failed to read the preview pane: ";
const READ_PREVIEW_EMPTY: &str = "No preview tab answered: no page is loaded (call open_preview first), or the bridge timed out. If the pane IS open, the desktop app may be older than this backend — update it and retry.";
const DRIVE_PREVIEW_FAIL_PREFIX: &str = "Failed to act on the in-app browser: ";
const ANNOTATE_PREVIEW_FAIL_PREFIX: &str = "Failed to annotate the in-app browser: ";
const PREVIEW_ACTION_BRIDGE_UNAVAILABLE: &str = "No Hermes Desktop window answered the preview action request. The drive_preview / annotate_preview bridge is served by the desktop app's renderer, which updates separately from this backend, so an app build older than the tool has nothing listening. Update the Hermes Desktop app, open a page with open_preview, and try again in this session after a short cooldown.";

/// Match Python `tools/registry.py::_MAX_TOOL_ERROR_CHARS`.
const MAX_TOOL_ERROR_CHARS: usize = 2048;
const TOOL_ERROR_TRUNCATION_MARKER: &str = "… [truncated]";
const REDACT_WALK_MAX_DEPTH: usize = 32;
const REDACT_WALK_DEPTH_MARKER: &str = "[REDACTED:depth]";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BridgeStatus {
    Unprobed,
    Answered,
    Unanswered,
}

struct ProbeInner {
    status: BridgeStatus,
    retry_at: Option<Instant>,
    reprobing: bool,
}

/// Shared `preview.act` probe timeout and cooldown state across
/// `drive_preview` and `annotate_preview` for one desktop registration.
///
/// Mirrors Python `gateway/local_desktop_ui.py`'s ladder: a 10s initial
/// probe until an owner renderer answers once, 45s deadlines thereafter,
/// and a 30s cooldown after an unanswered probe so stale or headless
/// hosts fail fast instead of stacking waits. Hosts can call
/// [`PreviewProbeState::reset_probe_state`] when a renderer reattaches.
pub struct PreviewProbeState {
    inner: Mutex<ProbeInner>,
}

impl Default for PreviewProbeState {
    fn default() -> Self {
        Self::new()
    }
}

impl PreviewProbeState {
    /// Create unprobed bridge state (first `preview.act` uses a 10s probe).
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(ProbeInner {
                status: BridgeStatus::Unprobed,
                retry_at: None,
                reprobing: false,
            }),
        }
    }

    /// Clear answered/unanswered probe memory and cooldown (e.g., on renderer reattach).
    pub fn reset_probe_state(&self) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.status = BridgeStatus::Unprobed;
        inner.retry_at = None;
        inner.reprobing = false;
    }

    /// Reserve a `preview.act` attempt at `now`. Returns `None` while the
    /// failed-probe cooldown is active or another reprobe is in flight;
    /// otherwise returns `(timeout, is_reprobe)`.
    fn begin(&self, now: Instant) -> Option<(Duration, bool)> {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        match inner.status {
            BridgeStatus::Unprobed => Some((PREVIEW_ACTION_PROBE_TIMEOUT, false)),
            BridgeStatus::Answered => Some((PREVIEW_ACTION_TIMEOUT, false)),
            BridgeStatus::Unanswered => {
                if inner.reprobing || inner.retry_at.is_some_and(|at| now < at) {
                    return None;
                }
                inner.reprobing = true;
                inner.retry_at = Some(now + PREVIEW_ACTION_REPROBE_COOLDOWN);
                Some((PREVIEW_ACTION_PROBE_TIMEOUT, true))
            }
        }
    }

    fn finish(&self, answered: bool, was_reprobe: bool, now: Instant) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if was_reprobe {
            inner.reprobing = false;
        }
        if answered {
            inner.status = BridgeStatus::Answered;
            inner.retry_at = None;
        } else if inner.status != BridgeStatus::Answered {
            inner.status = BridgeStatus::Unanswered;
            inner.retry_at = Some(now + PREVIEW_ACTION_REPROBE_COOLDOWN);
        }
    }

    fn release_reprobe(&self) {
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.reprobing = false;
    }
}

struct ReprobeGuard<'a> {
    state: &'a PreviewProbeState,
    active: bool,
}

impl Drop for ReprobeGuard<'_> {
    fn drop(&mut self) {
        if self.active {
            self.state.release_reprobe();
        }
    }
}

impl HermesToolRegistry {
    /// Register `desktop_preview`, `drive_preview`, and `annotate_preview`
    /// bound to `ui` with `parallel_safe: false` and a shared probe state.
    ///
    /// Local file targets passed to `desktop_preview(action="open")` are
    /// accepted only when `workspace_root` is `Some` and the canonicalized
    /// target is strictly contained inside it, exists, and is a regular file.
    pub fn register_desktop_preview(
        &self,
        ui: Arc<dyn DesktopUi>,
        workspace_root: Option<PathBuf>,
    ) -> ContractsResult<()> {
        self.register_desktop_preview_with_state(
            ui,
            workspace_root,
            Arc::new(PreviewProbeState::new()),
        )
    }

    /// Like [`HermesToolRegistry::register_desktop_preview`], using a
    /// caller-held [`PreviewProbeState`] so the host can call
    /// [`PreviewProbeState::reset_probe_state`] on renderer reattach.
    pub fn register_desktop_preview_with_state(
        &self,
        ui: Arc<dyn DesktopUi>,
        workspace_root: Option<PathBuf>,
        probe_state: Arc<PreviewProbeState>,
    ) -> ContractsResult<()> {
        let opts = RegistrationOptions {
            parallel_safe: false,
        };
        self.register_with_handler_opts(
            desktop_preview_spec(),
            desktop_preview_handler(Arc::clone(&ui), workspace_root),
            opts,
        )?;
        self.register_with_handler_opts(
            drive_preview_spec(),
            drive_preview_handler(Arc::clone(&ui), Arc::clone(&probe_state)),
            opts,
        )?;
        self.register_with_handler_opts(
            annotate_preview_spec(),
            annotate_preview_handler(ui, probe_state),
            opts,
        )?;
        Ok(())
    }
}

fn secret_scanner() -> &'static RegexSecretScanner {
    static SCANNER: OnceLock<RegexSecretScanner> = OnceLock::new();
    SCANNER.get_or_init(RegexSecretScanner::new)
}

fn redact_value(value: Value) -> Value {
    redact_value_depth(value, 0)
}

fn redact_value_depth(value: Value, depth: usize) -> Value {
    if depth >= REDACT_WALK_MAX_DEPTH {
        return Value::String(REDACT_WALK_DEPTH_MARKER.to_string());
    }
    let scanner = secret_scanner();
    match value {
        Value::String(text) => Value::String(scanner.redact_text(&text)),
        Value::Array(items) => Value::Array(
            items
                .into_iter()
                .map(|item| redact_value_depth(item, depth + 1))
                .collect(),
        ),
        Value::Object(map) => {
            let mut out = Map::with_capacity(map.len());
            for (k, v) in map {
                out.insert(scanner.redact_text(&k), redact_value_depth(v, depth + 1));
            }
            Value::Object(out)
        }
        other => other,
    }
}

fn bound_error_text(text: &str) -> String {
    if text.chars().count() <= MAX_TOOL_ERROR_CHARS {
        return text.to_string();
    }
    let prefix: String = text.chars().take(MAX_TOOL_ERROR_CHARS).collect();
    format!("{prefix}{TOOL_ERROR_TRUNCATION_MARKER}")
}

fn tool_error(message: impl AsRef<str>) -> Value {
    json!({"error": bound_error_text(message.as_ref())})
}

fn preview_action_unavailable() -> Value {
    json!({
        "success": false,
        "error": PREVIEW_ACTION_BRIDGE_UNAVAILABLE,
    })
}

fn is_empty_answer(raw: &Value) -> bool {
    match raw {
        Value::Null => true,
        Value::String(text) => text.is_empty(),
        Value::Object(map) => {
            matches!(map.get("value"), None | Some(Value::Null))
                || matches!(map.get("value"), Some(Value::String(text)) if text.is_empty())
        }
        _ => false,
    }
}

fn parse_int(value: &Value) -> Option<i64> {
    match value {
        Value::Number(num) => num.as_i64(),
        Value::String(text) => text.trim().parse::<i64>().ok(),
        _ => None,
    }
}

fn parse_floored_int(value: &Value, floor: i64) -> Option<Value> {
    match value {
        Value::Number(num) => {
            if let Some(i) = num.as_i64() {
                Some(json!(i.max(floor)))
            } else if let Some(u) = num.as_u64() {
                let min = u64::try_from(floor).unwrap_or(0);
                Some(json!(u.max(min)))
            } else {
                None
            }
        }
        Value::String(text) => text.trim().parse::<i64>().ok().map(|i| json!(i.max(floor))),
        _ => None,
    }
}

fn strip_prefix_ignore_ascii_case<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    let head = s.get(..prefix.len())?;
    if head.eq_ignore_ascii_case(prefix) {
        s.get(prefix.len()..)
    } else {
        None
    }
}

fn is_localhost_target(v: &str) -> bool {
    for prefix in ["localhost", "127.0.0.1", "0.0.0.0", "[::1]"] {
        if let Some(rest) = strip_prefix_ignore_ascii_case(v, prefix) {
            if rest.is_empty() || rest.starts_with('/') {
                return true;
            }
            if let Some(after_colon) = rest.strip_prefix(':') {
                let digits_len = after_colon
                    .bytes()
                    .take_while(|b| b.is_ascii_digit())
                    .count();
                if digits_len > 0 {
                    let tail = &after_colon[digits_len..];
                    return tail.is_empty() || tail.starts_with('/');
                }
            }
            return false;
        }
    }
    false
}

fn is_bare_domain_target(v: &str) -> bool {
    let authority = v.split('/').next().unwrap_or(v);
    let host = match authority.split_once(':') {
        Some((h, port)) => {
            if port.is_empty() || !port.bytes().all(|b| b.is_ascii_digit()) {
                return false;
            }
            h
        }
        None => authority,
    };
    let Some((prefix, tld)) = host.rsplit_once('.') else {
        return false;
    };
    if prefix.is_empty() || tld.len() < 2 {
        return false;
    }
    prefix
        .chars()
        .all(|c| c.is_alphanumeric() || matches!(c, '_' | '.' | '-'))
        && tld.bytes().all(|b| b.is_ascii_alphabetic())
}

/// Port of Python `tools/open_preview_tool.py::_normalize_target`.
///
/// Coaxes bare domains to `https://` and loopback dev servers to `http://`,
/// leaving explicit schemes and filesystem path prefixes intact for validation.
fn normalize_target(raw: &str) -> String {
    let v = raw.trim().trim_matches('`').trim();
    if v.is_empty()
        || v.contains("://")
        || v.starts_with('/')
        || v.starts_with("./")
        || v.starts_with("../")
        || v.starts_with('~')
        || strip_prefix_ignore_ascii_case(v, "file:").is_some()
    {
        return v.to_string();
    }
    if is_localhost_target(v) {
        return format!("http://{v}");
    }
    if is_bare_domain_target(v) {
        return format!("https://{v}");
    }
    v.to_string()
}

/// Detect an RFC 3986 scheme prefix (`[A-Za-z][A-Za-z0-9+.-]*:`) before any
/// `/`, `?`, or `#`. Returns `(lowercase_scheme, remainder_after_colon)`.
fn detect_scheme(target: &str) -> Option<(String, &str)> {
    let colon = target.find(':')?;
    let head = &target[..colon];
    if head.is_empty() || head.contains(['/', '?', '#']) {
        return None;
    }
    let mut chars = head.bytes();
    let first = chars.next()?;
    if !first.is_ascii_alphabetic() {
        return None;
    }
    if !chars.all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.')) {
        return None;
    }
    Some((head.to_ascii_lowercase(), &target[colon + 1..]))
}

fn validate_http_url(rest: &str, target: &str) -> Result<String, String> {
    let Some(after_slashes) = rest.strip_prefix("//") else {
        return Err("preview URL must include '://'.".to_string());
    };
    let authority_end = after_slashes
        .find(['/', '?', '#'])
        .unwrap_or(after_slashes.len());
    let authority = &after_slashes[..authority_end];
    if authority.is_empty() {
        return Err("preview URL has no host.".to_string());
    }
    if authority.contains('@') {
        return Err("preview URL must not contain credentials (userinfo).".to_string());
    }
    if authority.contains('\\') || authority.chars().any(char::is_whitespace) {
        return Err("preview URL host is empty or malformed.".to_string());
    }
    if let Some(bracketed) = authority.strip_prefix('[') {
        let Some((host, tail)) = bracketed.split_once(']') else {
            return Err("preview URL host is empty or malformed.".to_string());
        };
        if host.parse::<Ipv6Addr>().is_err() {
            return Err("preview URL host is empty or malformed.".to_string());
        }
        if !tail.is_empty() {
            let Some(port) = tail.strip_prefix(':') else {
                return Err("preview URL host is empty or malformed.".to_string());
            };
            if port.is_empty()
                || !port.bytes().all(|b| b.is_ascii_digit())
                || port.parse::<u16>().is_err()
            {
                return Err("preview URL host is empty or malformed.".to_string());
            }
        }
    } else {
        if authority.contains(['[', ']']) {
            return Err("preview URL host is empty or malformed.".to_string());
        }
        if let Some((host, port)) = authority.split_once(':')
            && (host.is_empty()
                || port.is_empty()
                || port.contains(':')
                || !port.bytes().all(|b| b.is_ascii_digit())
                || port.parse::<u16>().is_err())
        {
            return Err("preview URL host is empty or malformed.".to_string());
        }
    }
    Ok(target.to_string())
}

fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

fn percent_decode_utf8(input: &str) -> Result<String, String> {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return Err("malformed percent-encoding in file URL.".to_string());
            }
            let hi = hex_nibble(bytes[i + 1])
                .ok_or_else(|| "malformed percent-encoding in file URL.".to_string())?;
            let lo = hex_nibble(bytes[i + 2])
                .ok_or_else(|| "malformed percent-encoding in file URL.".to_string())?;
            let byte = (hi << 4) | lo;
            if byte == 0 {
                return Err("unsafe file URL: NUL byte is not allowed.".to_string());
            }
            out.push(byte);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).map_err(|_| "file URL path is not valid UTF-8.".to_string())
}

fn percent_encode_url_path(path: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::with_capacity(path.len());
    for byte in path.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~' | b'/') {
            out.push(char::from(byte));
        } else {
            out.push('%');
            out.push(char::from(HEX[usize::from(byte >> 4)]));
            out.push(char::from(HEX[usize::from(byte & 0x0f)]));
        }
    }
    out
}

fn validate_local_file_path(
    candidate_path: &Path,
    workspace_root: Option<&Path>,
    original_target: &str,
) -> Result<PathBuf, String> {
    let Some(root) = workspace_root else {
        return Err("local file targets are only allowed inside a shared workspace.".to_string());
    };
    let Ok(canon_root) = std::fs::canonicalize(root) else {
        return Err(
            "shared workspace root is unavailable; cannot preview local files.".to_string(),
        );
    };
    if !canon_root.is_dir() {
        return Err("shared workspace root is not a directory.".to_string());
    }
    let resolved = if candidate_path.is_absolute() {
        candidate_path.to_path_buf()
    } else {
        canon_root.join(candidate_path)
    };
    let Ok(canon_target) = std::fs::canonicalize(&resolved) else {
        return Err(format!(
            "preview file does not exist or is not accessible: {original_target}"
        ));
    };
    if !canon_target.starts_with(&canon_root) || canon_target == canon_root {
        return Err(format!(
            "local file path is outside the shared workspace: {original_target}"
        ));
    }
    if canon_target.is_dir() {
        return Err(format!(
            "directories are not previewable — pass a file path or a URL. {original_target} is a directory."
        ));
    }
    if !canon_target.is_file() {
        return Err(format!(
            "preview target must be a regular file inside the shared workspace: {original_target}"
        ));
    }
    Ok(canon_target)
}

fn validate_file_url(
    rest: &str,
    workspace_root: Option<&Path>,
    original_target: &str,
) -> Result<String, String> {
    let path_with_suffix = if let Some(after_slashes) = rest.strip_prefix("//") {
        let Some(slash) = after_slashes.find('/') else {
            return Err("file URL must include an absolute path.".to_string());
        };
        let netloc = &after_slashes[..slash];
        if netloc.contains('@') {
            return Err("preview URL must not contain credentials (userinfo).".to_string());
        }
        if !netloc.is_empty() && !netloc.eq_ignore_ascii_case("localhost") {
            return Err("file:// URLs targeting remote hosts are not allowed.".to_string());
        }
        &after_slashes[slash..]
    } else if rest.starts_with('/') {
        rest
    } else {
        return Err("file URL must include an absolute path.".to_string());
    };
    let (path_raw, suffix) = match path_with_suffix.find(['?', '#']) {
        Some(idx) => (&path_with_suffix[..idx], &path_with_suffix[idx..]),
        None => (path_with_suffix, ""),
    };
    if suffix.to_ascii_lowercase().contains("%00") {
        return Err("unsafe file URL: NUL byte is not allowed.".to_string());
    }
    let decoded = percent_decode_utf8(path_raw)?;
    let canon = validate_local_file_path(Path::new(&decoded), workspace_root, original_target)?;
    let canon_str = canon
        .to_str()
        .ok_or_else(|| "preview file path is not valid UTF-8.".to_string())?;
    Ok(format!(
        "file://{}{suffix}",
        percent_encode_url_path(canon_str)
    ))
}

fn validate_open_target(target: &str, workspace_root: Option<&Path>) -> Result<String, String> {
    if target.is_empty() {
        return Err(PREVIEW_URL_REQUIRED.to_string());
    }
    if target.chars().any(char::is_control) {
        return Err("unsafe preview URL: control characters are not allowed.".to_string());
    }
    if target.starts_with("//") {
        return Err("network or protocol-relative preview URLs are not allowed.".to_string());
    }
    if let Some((scheme, rest)) = detect_scheme(target) {
        return match scheme.as_str() {
            "http" | "https" => validate_http_url(rest, target),
            "file" => validate_file_url(rest, workspace_root, target),
            _ => Err(format!(
                "unsupported or unsafe preview URL scheme '{scheme}:' — only http://, https://, and workspace files are allowed."
            )),
        };
    }
    let local_path = if target == "~" || target.starts_with("~/") {
        if workspace_root.is_none() {
            return Err(
                "local file targets are only allowed inside a shared workspace.".to_string(),
            );
        }
        let home = std::env::var_os("HOME")
            .filter(|h| !h.is_empty())
            .ok_or_else(|| format!("preview file does not exist or is not accessible: {target}"))?;
        let mut expanded = PathBuf::from(home);
        if let Some(sub) = target.strip_prefix("~/") {
            expanded.push(sub);
        }
        expanded
    } else {
        PathBuf::from(target)
    };
    let canon = validate_local_file_path(&local_path, workspace_root, target)?;
    canon
        .to_str()
        .map(str::to_string)
        .ok_or_else(|| "preview file path is not valid UTF-8.".to_string())
}

async fn run_preview_action(
    ui: &dyn DesktopUi,
    probe_state: &PreviewProbeState,
    payload: Value,
    fail_prefix: &str,
) -> Value {
    let Some((timeout, is_reprobe)) = probe_state.begin(Instant::now()) else {
        return preview_action_unavailable();
    };
    let mut reprobe_guard = ReprobeGuard {
        state: probe_state,
        active: is_reprobe,
    };
    match ui.ask("preview.act", payload, timeout).await {
        Ok(raw) => {
            reprobe_guard.active = false;
            if is_empty_answer(&raw) {
                probe_state.finish(false, is_reprobe, Instant::now());
                preview_action_unavailable()
            } else {
                probe_state.finish(true, is_reprobe, Instant::now());
                redact_value(passthrough_json(raw))
            }
        }
        Err(err) => redact_value(tool_error(format!("{fail_prefix}{err}"))),
    }
}

fn desktop_preview_spec() -> ToolSpec {
    ToolSpec {
        name: DESKTOP_PREVIEW_NAME.to_string(),
        description: "Open, close, or read the preview pane beside the chat. open: show a web URL (bare domains fine), a localhost dev server, or a file path (HTML renders live) — opens for the current window only. close: dismiss the whole pane, or one tab via url. read: what the pane currently shows — returns {kind, url, title, text, start, end, total_chars}; a Browser tab's text is the rendered page's visible text, paged with start/count (char offsets); a file tab answers identity only (read the file with read_file).".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["open", "close", "read"]},
                "url": {
                    "type": "string",
                    "description": "open: the target. close: one tab (omit for the whole pane).",
                },
                "label": {"type": "string", "description": "open: optional tab label."},
                "start": {"type": "integer", "description": "read: 0-indexed char offset."},
                "count": {"type": "integer", "description": "read: chars to return (capped per read)."},
            },
            "required": ["action"],
        }),
    }
}

fn desktop_preview_open(ui: &dyn DesktopUi, workspace_root: Option<&Path>, args: &Value) -> Value {
    let raw_url = args.get("url").and_then(Value::as_str).unwrap_or("");
    let normalized = normalize_target(raw_url);
    let target = match validate_open_target(&normalized, workspace_root) {
        Ok(url) => url,
        Err(msg) => return tool_error(msg),
    };
    let label = args
        .get("label")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_string();
    if ui.emit("preview.open", json!({"url": target, "label": label})) {
        json!({"success": true, "url": target, "label": label})
    } else {
        tool_error(PREVIEW_UNAVAILABLE)
    }
}

fn desktop_preview_close(ui: &dyn DesktopUi, args: &Value) -> Value {
    let raw_url = args.get("url").and_then(Value::as_str).unwrap_or("");
    let target = normalize_target(raw_url);
    let closed = if target.is_empty() {
        "all".to_string()
    } else {
        target.clone()
    };
    if ui.emit("preview.close", json!({"url": target})) {
        json!({"success": true, "closed": closed})
    } else {
        tool_error(PREVIEW_UNAVAILABLE)
    }
}

async fn desktop_preview_read(ui: &dyn DesktopUi, args: &Value) -> Value {
    let mut params = Map::new();
    for (wire_key, floor) in [("start", 0_i64), ("count", 1_i64)] {
        let Some(raw) = args.get(wire_key) else {
            continue;
        };
        if raw.is_null() {
            continue;
        }
        let Some(clamped) = parse_floored_int(raw, floor) else {
            return tool_error(READ_PREVIEW_NOT_INTEGERS);
        };
        params.insert(wire_key.to_string(), clamped);
    }
    match ui
        .ask("preview.read", Value::Object(params), PREVIEW_READ_TIMEOUT)
        .await
    {
        Ok(raw) if is_empty_answer(&raw) => tool_error(READ_PREVIEW_EMPTY),
        Ok(raw) => redact_value(passthrough_json(raw)),
        Err(err) => redact_value(tool_error(format!("{READ_PREVIEW_FAIL_PREFIX}{err}"))),
    }
}

fn desktop_preview_handler(ui: Arc<dyn DesktopUi>, workspace_root: Option<PathBuf>) -> ToolHandler {
    handler_fn(move |args: Value| {
        let ui = Arc::clone(&ui);
        let workspace_root = workspace_root.clone();
        async move {
            let action = args
                .get("action")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim();
            let result = match action {
                "open" => desktop_preview_open(ui.as_ref(), workspace_root.as_deref(), &args),
                "close" => desktop_preview_close(ui.as_ref(), &args),
                "read" => desktop_preview_read(ui.as_ref(), &args).await,
                _ => tool_error("action must be one of: open, close, read."),
            };
            Ok(result)
        }
    })
}

fn drive_preview_spec() -> ToolSpec {
    ToolSpec {
        name: DRIVE_PREVIEW_NAME.to_string(),
        description: "Use the desktop preview-pane page: log in, fill forms, click through flows. It is the page `desktop_preview` opens. ALWAYS start with action='elements' — it inventories clickable/typable things as refs ('btn-sign-in') with role/label/value; act by ref, not guessed selectors. Refs survive re-renders and only die on navigation (you'll be told they're stale — call elements again). After the first full inventory, actions answer with a DELTA: 'added' in full, 'changed' as ref + moved fields, 'removed'/'rebound' as ref lists ('rebound' needs nothing from you — the ref already follows the rebuilt element). Anything unmentioned is unchanged; do not re-read to check. Input is real (pointer travels, hover menus open). Actions: elements, click, hover (park the pointer — opens dropdowns before clicking in), type (submit=true also presses Enter), scroll, press, strobe (visual flourish only — one call runs a multi-second burst; never loop it), back/forward/reload. Moves draw live and fade; annotate_preview leaves a lasting mark. A printable press on body/html is refused unless allow_shortcut is true. Page text only: desktop_preview action=read. Separate automated browser: browser_* tools.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": DRIVE_ACTIONS,
                    "description": "Start with 'elements'.",
                },
                "ref": {
                    "type": "string",
                    "description": "Element ref from an earlier elements call.",
                },
                "selector": {
                    "type": "string",
                    "description": "CSS selector fallback. Prefer ref.",
                },
                "text": {"type": "string", "description": "type: the text."},
                "submit": {
                    "type": "boolean",
                    "description": "type: press Enter + submit the form after.",
                },
                "key": {
                    "type": "string",
                    "description": "press: key name ('Enter', 'Escape', 'ArrowDown').",
                },
                "allow_shortcut": {
                    "type": "boolean",
                    "description": "press: allow a printable key on body/html.",
                    "default": false,
                },
                "amount": {
                    "type": "integer",
                    "description": "scroll: pixels (negative = up; default ~one screen).",
                },
                "to": {
                    "type": "string",
                    "enum": SCROLL_TO,
                    "description": "scroll: jump to top/bottom instead.",
                },
                "max": {
                    "type": "integer",
                    "description": "elements: cap the inventory.",
                },
                "full": {
                    "type": "boolean",
                    "description": "elements: full re-read instead of a delta. Rarely needed.",
                },
            },
            "required": ["action"],
        }),
    }
}

fn non_null_value<'a>(args: &'a Value, key: &str) -> Option<&'a Value> {
    args.get(key).filter(|v| !v.is_null())
}

fn is_truthy_str(value: Option<&Value>) -> bool {
    value.and_then(Value::as_str).is_some_and(|s| !s.is_empty())
}

fn build_drive_preview_payload(args: &Value) -> Result<Value, Value> {
    let verb = args
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_lowercase();
    if !DRIVE_ACTIONS.contains(&verb.as_str()) {
        return Err(tool_error(format!(
            "action must be one of: {}.",
            DRIVE_ACTIONS.join(", ")
        )));
    }
    let ref_val = non_null_value(args, "ref");
    let selector_val = non_null_value(args, "selector");
    if NEEDS_TARGET.contains(&verb.as_str())
        && !is_truthy_str(ref_val)
        && !is_truthy_str(selector_val)
    {
        return Err(tool_error(format!(
            "{verb} needs a ref from action='elements' (e.g. 'btn-sign-in') or a CSS selector."
        )));
    }
    let text_val = non_null_value(args, "text");
    if verb == "type" && text_val.and_then(Value::as_str).is_none() {
        return Err(tool_error("type needs the text to enter."));
    }
    let key_val = non_null_value(args, "key");
    if verb == "press" && !is_truthy_str(key_val) {
        return Err(tool_error("press needs a key, e.g. 'Enter' or 'Escape'."));
    }
    let to_val = non_null_value(args, "to");
    if let Some(to) = to_val
        && to.as_str().is_none_or(|s| !SCROLL_TO.contains(&s))
    {
        return Err(tool_error(format!(
            "to must be one of: {}.",
            SCROLL_TO.join(", ")
        )));
    }
    let amount = non_null_value(args, "amount")
        .map(|raw| parse_int(raw).ok_or_else(|| tool_error("amount and max must be integers.")))
        .transpose()?;
    let max = non_null_value(args, "max")
        .or_else(|| non_null_value(args, "limit"))
        .map(|raw| parse_int(raw).ok_or_else(|| tool_error("amount and max must be integers.")))
        .transpose()?;

    let mut payload = Map::new();
    payload.insert("action".to_string(), Value::String(verb));
    for (wire_key, val) in [
        ("ref", ref_val),
        ("selector", selector_val),
        ("text", text_val),
        ("key", key_val),
        ("submit", non_null_value(args, "submit")),
        ("full", non_null_value(args, "full")),
        ("to", to_val),
        ("allow_shortcut", non_null_value(args, "allow_shortcut")),
    ] {
        if let Some(v) = val {
            payload.insert(wire_key.to_string(), v.clone());
        }
    }
    if let Some(val) = amount {
        payload.insert("amount".to_string(), json!(val));
    }
    if let Some(val) = max {
        payload.insert("max".to_string(), json!(val));
    }
    Ok(Value::Object(payload))
}

fn drive_preview_handler(
    ui: Arc<dyn DesktopUi>,
    probe_state: Arc<PreviewProbeState>,
) -> ToolHandler {
    handler_fn(move |args: Value| {
        let ui = Arc::clone(&ui);
        let probe_state = Arc::clone(&probe_state);
        async move {
            let payload = match build_drive_preview_payload(&args) {
                Ok(payload) => payload,
                Err(err) => return Ok(err),
            };
            Ok(run_preview_action(
                ui.as_ref(),
                probe_state.as_ref(),
                payload,
                DRIVE_PREVIEW_FAIL_PREFIX,
            )
            .await)
        }
    })
}

fn annotate_preview_spec() -> ToolSpec {
    ToolSpec {
        name: ANNOTATE_PREVIEW_NAME.to_string(),
        description: "Highlight preview-pane elements with lasting marks (drive_preview's fade). Point at findings, flag what you're about to change, keep your place. Use the refs from drive_preview action='elements'. add: outline one element (optional short label — a word or two, drawn on the page). hold: freeze the whole visible field, every element outlined and named. remove/clear: take one/all down. Marks follow their element on scroll; navigation clears them.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ANNOTATE_ACTIONS,
                    "default": "add",
                },
                "ref": {
                    "type": "string",
                    "description": "Ref from drive_preview elements.",
                },
                "selector": {
                    "type": "string",
                    "description": "CSS selector fallback. Prefer ref.",
                },
                "label": {
                    "type": "string",
                    "description": "Optional caption, e.g. 'cheapest'.",
                },
            },
            "required": [],
        }),
    }
}

fn build_annotate_preview_payload(args: &Value) -> Result<Value, Value> {
    let raw_action = args.get("action").and_then(Value::as_str).unwrap_or("");
    let verb = if raw_action.is_empty() {
        "add".to_string()
    } else {
        raw_action.trim().to_lowercase()
    };
    let wire_action = match verb.as_str() {
        "add" => "pin",
        "hold" => "hold",
        "remove" | "clear" => "unpin",
        _ => {
            return Err(tool_error(format!(
                "action must be one of: {}.",
                ANNOTATE_ACTIONS.join(", ")
            )));
        }
    };
    let ref_val = non_null_value(args, "ref");
    let selector_val = non_null_value(args, "selector");
    if matches!(verb.as_str(), "add" | "remove")
        && !is_truthy_str(ref_val)
        && !is_truthy_str(selector_val)
    {
        return Err(tool_error(format!(
            "{verb} needs a ref from drive_preview action='elements' (e.g. 'btn-sign-in') or a CSS selector."
        )));
    }
    let targeted = !matches!(verb.as_str(), "clear" | "hold");
    let mut payload = Map::new();
    payload.insert("action".to_string(), Value::String(wire_action.to_string()));
    if targeted {
        if let Some(v) = ref_val {
            payload.insert("ref".to_string(), v.clone());
        }
        if let Some(v) = selector_val {
            payload.insert("selector".to_string(), v.clone());
        }
    }
    if let Some(label) = non_null_value(args, "label") {
        payload.insert("text".to_string(), label.clone());
    }
    Ok(Value::Object(payload))
}

fn annotate_preview_handler(
    ui: Arc<dyn DesktopUi>,
    probe_state: Arc<PreviewProbeState>,
) -> ToolHandler {
    handler_fn(move |args: Value| {
        let ui = Arc::clone(&ui);
        let probe_state = Arc::clone(&probe_state);
        async move {
            let payload = match build_annotate_preview_payload(&args) {
                Ok(payload) => payload,
                Err(err) => return Ok(err),
            };
            Ok(run_preview_action(
                ui.as_ref(),
                probe_state.as_ref(),
                payload,
                ANNOTATE_PREVIEW_FAIL_PREFIX,
            )
            .await)
        }
    })
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    use async_trait::async_trait;
    use hermes_contracts::{ToolCall, ToolRegistry};
    use serde_json::{Value, json};

    use super::{
        ANNOTATE_PREVIEW_NAME, DESKTOP_PREVIEW_NAME, DRIVE_PREVIEW_NAME,
        PREVIEW_ACTION_BRIDGE_UNAVAILABLE, PREVIEW_ACTION_PROBE_TIMEOUT,
        PREVIEW_ACTION_REPROBE_COOLDOWN, PREVIEW_ACTION_TIMEOUT, PREVIEW_READ_TIMEOUT,
        PREVIEW_UNAVAILABLE, PreviewProbeState, READ_PREVIEW_EMPTY,
    };
    use crate::desktop_ui::DesktopUi;
    use crate::registry::HermesToolRegistry;

    #[derive(Default)]
    struct FakeDesktopUi {
        emit_ok: Mutex<bool>,
        emitted: Mutex<Vec<(String, Value)>>,
        asks: Mutex<Vec<(String, Value, Duration)>>,
        replies: Mutex<VecDeque<Result<Value, String>>>,
    }

    impl FakeDesktopUi {
        fn new(emit_ok: bool) -> Arc<Self> {
            Arc::new(Self {
                emit_ok: Mutex::new(emit_ok),
                ..Self::default()
            })
        }

        fn set_emit_ok(&self, ok: bool) {
            *self.emit_ok.lock().unwrap() = ok;
        }

        fn push_reply(&self, reply: Result<Value, String>) {
            self.replies.lock().unwrap().push_back(reply);
        }

        fn take_emitted(&self) -> Vec<(String, Value)> {
            std::mem::take(&mut *self.emitted.lock().unwrap())
        }

        fn take_asks(&self) -> Vec<(String, Value, Duration)> {
            std::mem::take(&mut *self.asks.lock().unwrap())
        }
    }

    #[async_trait]
    impl DesktopUi for FakeDesktopUi {
        fn emit(&self, event: &str, payload: Value) -> bool {
            let ok = *self.emit_ok.lock().unwrap();
            if ok {
                self.emitted
                    .lock()
                    .unwrap()
                    .push((event.to_string(), payload));
            }
            ok
        }

        async fn ask(
            &self,
            method: &str,
            payload: Value,
            timeout: Duration,
        ) -> Result<Value, String> {
            self.asks
                .lock()
                .unwrap()
                .push((method.to_string(), payload, timeout));
            self.replies
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or_else(|| Err("no queued reply".to_string()))
        }

        fn owns_terminal(&self, _process_id: &str) -> bool {
            false
        }
    }

    fn call(name: &str, arguments: Value) -> ToolCall {
        ToolCall {
            name: name.to_string(),
            arguments,
        }
    }

    #[tokio::test]
    async fn preview_open_uses_preview_event() {
        let ui = FakeDesktopUi::new(true);
        let registry = HermesToolRegistry::new();
        registry
            .register_desktop_preview(Arc::clone(&ui) as Arc<dyn DesktopUi>, None)
            .unwrap();

        for name in [
            DESKTOP_PREVIEW_NAME,
            DRIVE_PREVIEW_NAME,
            ANNOTATE_PREVIEW_NAME,
        ] {
            assert!(
                !registry.is_parallel_safe(name),
                "{name} must not be parallel_safe"
            );
        }

        let opened = registry
            .dispatch(call(
                "desktop_preview",
                json!({"action": "open", "url": "example.test", "label": "  Docs  "}),
            ))
            .await
            .unwrap();
        assert_eq!(opened["is_error"], json!(false), "{opened}");
        assert_eq!(
            opened["content"],
            json!({"success": true, "url": "https://example.test", "label": "Docs"}),
            "{opened}"
        );
        assert_eq!(
            ui.take_emitted(),
            vec![(
                "preview.open".to_string(),
                json!({"url": "https://example.test", "label": "Docs"}),
            )]
        );

        let local = registry
            .dispatch(call(
                "desktop_preview",
                json!({"action": "open", "url": "localhost:3000/app"}),
            ))
            .await
            .unwrap();
        assert_eq!(local["is_error"], json!(false), "{local}");
        assert_eq!(
            ui.take_emitted(),
            vec![(
                "preview.open".to_string(),
                json!({"url": "http://localhost:3000/app", "label": ""}),
            )]
        );

        let closed = registry
            .dispatch(call("desktop_preview", json!({"action": "close"})))
            .await
            .unwrap();
        assert_eq!(closed["is_error"], json!(false), "{closed}");
        assert_eq!(closed["content"], json!({"success": true, "closed": "all"}));
        assert_eq!(
            ui.take_emitted(),
            vec![("preview.close".to_string(), json!({"url": ""}))]
        );

        ui.set_emit_ok(false);
        let unavailable = registry
            .dispatch(call(
                "desktop_preview",
                json!({"action": "open", "url": "https://example.test"}),
            ))
            .await
            .unwrap();
        assert_eq!(unavailable["is_error"], json!(true), "{unavailable}");
        assert_eq!(unavailable["error"], json!(PREVIEW_UNAVAILABLE));

        ui.push_reply(Ok(json!({
            "value": "{\"kind\":\"browser\",\"url\":\"https://example.test\",\"text\":\"ok\"}"
        })));
        let read = registry
            .dispatch(call(
                "desktop_preview",
                json!({"action": "read", "start": -3, "count": 0}),
            ))
            .await
            .unwrap();
        assert_eq!(read["is_error"], json!(false), "{read}");
        assert_eq!(
            read["content"],
            json!({"kind": "browser", "url": "https://example.test", "text": "ok"})
        );
        assert_eq!(
            ui.take_asks(),
            vec![(
                "preview.read".to_string(),
                json!({"start": 0, "count": 1}),
                PREVIEW_READ_TIMEOUT,
            )]
        );

        let bad_int = registry
            .dispatch(call(
                "desktop_preview",
                json!({"action": "read", "start": 1.5}),
            ))
            .await
            .unwrap();
        assert_eq!(bad_int["is_error"], json!(true), "{bad_int}");
        assert_eq!(bad_int["error"], json!("start and count must be integers."));
        assert!(ui.take_asks().is_empty());

        ui.push_reply(Ok(json!({"value": ""})));
        let empty = registry
            .dispatch(call("desktop_preview", json!({"action": "read"})))
            .await
            .unwrap();
        assert_eq!(empty["is_error"], json!(true), "{empty}");
        assert_eq!(empty["error"], json!(READ_PREVIEW_EMPTY));
    }

    #[tokio::test]
    async fn preview_rejects_unowned_file() {
        let workspace = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let owned_file = workspace.path().join("index.html");
        let subdir = workspace.path().join("sub");
        let outside_file = outside.path().join("secret.html");
        std::fs::write(&owned_file, "<h1>ok</h1>").unwrap();
        std::fs::create_dir(&subdir).unwrap();
        std::fs::write(&outside_file, "<h1>secret</h1>").unwrap();
        #[cfg(unix)]
        let escape_link = {
            let link = workspace.path().join("escape.html");
            std::os::unix::fs::symlink(&outside_file, &link).unwrap();
            link
        };

        let ui = FakeDesktopUi::new(true);
        let registry = HermesToolRegistry::new();
        registry
            .register_desktop_preview(
                Arc::clone(&ui) as Arc<dyn DesktopUi>,
                Some(workspace.path().to_path_buf()),
            )
            .unwrap();

        let mut bad_targets = vec![
            "../secret.html".to_string(),
            outside_file.to_string_lossy().into_owned(),
            format!("file://{}", outside_file.display()),
            "file://evil.example/etc/passwd".to_string(),
            subdir.to_string_lossy().into_owned(),
            "javascript:alert(1)".to_string(),
            "data:text/html,<h1>x</h1>".to_string(),
            "ftp://example.test/file".to_string(),
            "https://user:pass@example.test/".to_string(),
            "http://token@localhost:3000/".to_string(),
            "//evil.example/page.html".to_string(),
        ];
        #[cfg(unix)]
        bad_targets.push(escape_link.to_string_lossy().into_owned());

        for bad in bad_targets {
            let res = registry
                .dispatch(call(
                    "desktop_preview",
                    json!({"action": "open", "url": bad}),
                ))
                .await
                .unwrap();
            assert_eq!(
                res["is_error"],
                json!(true),
                "expected refusal for {bad}: {res}"
            );
        }
        assert!(
            ui.take_emitted().is_empty(),
            "refused targets must emit 0 frames"
        );

        let ok = registry
            .dispatch(call(
                "desktop_preview",
                json!({"action": "open", "url": "./index.html"}),
            ))
            .await
            .unwrap();
        assert_eq!(ok["is_error"], json!(false), "{ok}");
        let canon = std::fs::canonicalize(&owned_file).unwrap();
        assert_eq!(
            ui.take_emitted(),
            vec![(
                "preview.open".to_string(),
                json!({"url": canon.to_string_lossy(), "label": ""}),
            )]
        );

        // Without a shared workspace root, even an existing file path is rejected.
        let ui_no_ws = FakeDesktopUi::new(true);
        let reg_no_ws = HermesToolRegistry::new();
        reg_no_ws
            .register_desktop_preview(Arc::clone(&ui_no_ws) as Arc<dyn DesktopUi>, None)
            .unwrap();
        let refused_no_ws = reg_no_ws
            .dispatch(call(
                "desktop_preview",
                json!({"action": "open", "url": owned_file.to_string_lossy()}),
            ))
            .await
            .unwrap();
        assert_eq!(refused_no_ws["is_error"], json!(true), "{refused_no_ws}");
        assert!(ui_no_ws.take_emitted().is_empty());
    }

    #[tokio::test]
    async fn drive_preview_validates_before_sending() {
        let ui = FakeDesktopUi::new(true);
        let registry = HermesToolRegistry::new();
        registry
            .register_desktop_preview(Arc::clone(&ui) as Arc<dyn DesktopUi>, None)
            .unwrap();

        let missing_text = registry
            .dispatch(call(
                "drive_preview",
                json!({"action": "type", "ref": "input-email"}),
            ))
            .await
            .unwrap();
        assert_eq!(missing_text["is_error"], json!(true), "{missing_text}");
        assert_eq!(
            missing_text["error"],
            json!("type needs the text to enter.")
        );
        assert!(ui.take_asks().is_empty());

        let missing_target = registry
            .dispatch(call("drive_preview", json!({"action": "click"})))
            .await
            .unwrap();
        assert_eq!(missing_target["is_error"], json!(true), "{missing_target}");
        assert_eq!(
            missing_target["error"],
            json!(
                "click needs a ref from action='elements' (e.g. 'btn-sign-in') or a CSS selector."
            )
        );

        let vault_refused = registry
            .dispatch(call("drive_preview", json!({"action": "vault"})))
            .await
            .unwrap();
        assert_eq!(vault_refused["is_error"], json!(true), "{vault_refused}");
        assert!(ui.take_asks().is_empty());

        // First answered call uses 10s probe deadline, maps limit -> max, omits nulls,
        // and redacts credential-shaped values returned by the renderer.
        let secret_header = format!("{}{} abc123def456ghi789jkl012", "Bear", "er");
        let secret_value = format!("{}-{}{}", "sk", "proj", "_0123456789abcdef0123456789");
        ui.push_reply(Ok(json!({
            "value": json!({"elements": [], "echo": secret_value, "hdr": secret_header}).to_string()
        })));
        let res = registry
            .dispatch(call(
                "drive_preview",
                json!({
                    "action": "elements",
                    "limit": 12,
                    "ref": null,
                    "selector": null,
                    "text": null,
                }),
            ))
            .await
            .unwrap();
        assert_eq!(res["is_error"], json!(false), "{res}");
        let echo = res["content"]["echo"].as_str().unwrap_or("");
        assert!(
            !echo.contains(&secret_value),
            "secret must be redacted: {res}"
        );
        let hdr = res["content"]["hdr"].as_str().unwrap_or("");
        assert!(
            !hdr.contains("abc123def456ghi789jkl012"),
            "auth header must be redacted: {res}"
        );
        assert_eq!(
            ui.take_asks(),
            vec![(
                "preview.act".to_string(),
                json!({"action": "elements", "max": 12}),
                PREVIEW_ACTION_PROBE_TIMEOUT,
            )]
        );

        // Subsequent call after answering switches to the 45s deadline.
        ui.push_reply(Ok(json!({"value": "{\"ok\":true}"})));
        let follow = registry
            .dispatch(call(
                "drive_preview",
                json!({"action": "scroll", "amount": -120}),
            ))
            .await
            .unwrap();
        assert_eq!(follow["is_error"], json!(false), "{follow}");
        assert_eq!(
            ui.take_asks(),
            vec![(
                "preview.act".to_string(),
                json!({"action": "scroll", "amount": -120}),
                PREVIEW_ACTION_TIMEOUT,
            )]
        );
    }

    #[tokio::test]
    async fn annotate_clear_sends_unpin_without_target() {
        let ui = FakeDesktopUi::new(true);
        let registry = HermesToolRegistry::new();
        registry
            .register_desktop_preview(Arc::clone(&ui) as Arc<dyn DesktopUi>, None)
            .unwrap();

        ui.push_reply(Ok(json!({"value": "{\"ok\":true}"})));
        let cleared = registry
            .dispatch(call(
                "annotate_preview",
                json!({"action": "clear", "ref": "old-ref", "selector": "#stale"}),
            ))
            .await
            .unwrap();
        assert_eq!(cleared["is_error"], json!(false), "{cleared}");
        assert_eq!(
            ui.take_asks(),
            vec![(
                "preview.act".to_string(),
                json!({"action": "unpin"}),
                PREVIEW_ACTION_PROBE_TIMEOUT,
            )]
        );

        ui.push_reply(Ok(json!({"value": "{\"ok\":true}"})));
        let added = registry
            .dispatch(call(
                "annotate_preview",
                json!({"action": "add", "ref": "btn-buy", "label": "cheapest"}),
            ))
            .await
            .unwrap();
        assert_eq!(added["is_error"], json!(false), "{added}");
        assert_eq!(
            ui.take_asks(),
            vec![(
                "preview.act".to_string(),
                json!({"action": "pin", "ref": "btn-buy", "text": "cheapest"}),
                PREVIEW_ACTION_TIMEOUT,
            )]
        );

        ui.push_reply(Ok(json!({"value": "{\"ok\":true}"})));
        let held = registry
            .dispatch(call(
                "annotate_preview",
                json!({"action": "hold", "ref": "ignored", "label": "all"}),
            ))
            .await
            .unwrap();
        assert_eq!(held["is_error"], json!(false), "{held}");
        assert_eq!(
            ui.take_asks(),
            vec![(
                "preview.act".to_string(),
                json!({"action": "hold", "text": "all"}),
                PREVIEW_ACTION_TIMEOUT,
            )]
        );

        let missing = registry
            .dispatch(call("annotate_preview", json!({"action": "remove"})))
            .await
            .unwrap();
        assert_eq!(missing["is_error"], json!(true), "{missing}");
        assert_eq!(
            missing["error"],
            json!(
                "remove needs a ref from drive_preview action='elements' (e.g. 'btn-sign-in') or a CSS selector."
            )
        );
        assert!(ui.take_asks().is_empty());
    }

    #[tokio::test]
    async fn preview_action_probe_ladder_and_cooldown() {
        let state = Arc::new(PreviewProbeState::new());
        let t0 = Instant::now();

        // First probe uses 10s timeout.
        assert_eq!(state.begin(t0), Some((PREVIEW_ACTION_PROBE_TIMEOUT, false)));
        state.finish(false, false, t0);

        // Cooldown suppresses retries before 30s elapse.
        assert_eq!(state.begin(t0 + Duration::from_secs(10)), None);

        // At cooldown expiry exactly one reprobe is admitted; a sibling fails fast.
        let t_reprobe = t0 + PREVIEW_ACTION_REPROBE_COOLDOWN;
        assert_eq!(
            state.begin(t_reprobe),
            Some((PREVIEW_ACTION_PROBE_TIMEOUT, true))
        );
        assert_eq!(state.begin(t_reprobe), None);

        // Answering promotes to 45s deadlines.
        state.finish(true, true, t_reprobe);
        assert_eq!(
            state.begin(t_reprobe),
            Some((PREVIEW_ACTION_TIMEOUT, false))
        );

        // Reset restores unprobed 10s behavior (reattach).
        state.reset_probe_state();
        assert_eq!(
            state.begin(t_reprobe),
            Some((PREVIEW_ACTION_PROBE_TIMEOUT, false))
        );

        // End-to-end tool call returns Python's unavailable message during cooldown
        // without issuing a second renderer request.
        let ui = FakeDesktopUi::new(true);
        let reg = HermesToolRegistry::new();
        reg.register_desktop_preview_with_state(
            Arc::clone(&ui) as Arc<dyn DesktopUi>,
            None,
            Arc::clone(&state),
        )
        .unwrap();
        ui.push_reply(Ok(json!({"value": ""})));
        let first = reg
            .dispatch(call("drive_preview", json!({"action": "elements"})))
            .await
            .unwrap();
        assert_eq!(first["is_error"], json!(true), "{first}");
        assert_eq!(first["error"], json!(PREVIEW_ACTION_BRIDGE_UNAVAILABLE));
        assert_eq!(ui.take_asks().len(), 1);

        let second = reg
            .dispatch(call("annotate_preview", json!({"action": "clear"})))
            .await
            .unwrap();
        assert_eq!(second["is_error"], json!(true), "{second}");
        assert_eq!(second["error"], json!(PREVIEW_ACTION_BRIDGE_UNAVAILABLE));
        assert!(ui.take_asks().is_empty(), "cooldown must suppress ask");
    }
}
