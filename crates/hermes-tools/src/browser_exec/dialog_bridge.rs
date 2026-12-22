//! Browserbase dialog bridge (plan 08 G1c).
//!
//! Some cloud CDP backends (Browserbase) auto-dismiss native JS
//! dialogs server-side, so `Page.javascriptDialogOpening` never
//! fires there. The bridge replaces `window.alert` / `confirm` /
//! `prompt` in every new document with a script that makes a
//! synchronous XHR to the synthetic host
//! `http://hermes-dialog-bridge.invalid/`; the supervisor enables
//! the CDP `Fetch` domain for that exact URL pattern only,
//! materializes each paused request as an ordinary G1b dialog
//! correlated by `(cdp_session_id, requestId)`, and answers the
//! page's blocked JS thread with `Fetch.fulfillRequest` carrying a
//! base64 JSON body. `onbeforeunload` is deliberately not
//! overridden: it stays on the native path.
//!
//! Everything downstream is the G1b queue unchanged: same policy
//! (`must_respond` / auto), claim-once retirement, watchdog, recent
//! ring, and the single `send_dialog_response` funnel, which now
//! routes by `dialog_response_wire_call`. A bridge request is only
//! ever a dialog to be answered; it grants no approval for any
//! unrelated browser or vault action, and nothing here calls an
//! approval seam.
//!
//! Provenance: the script constant and the install / pause /
//! fulfill shapes are verbatim upstream
//! `browser/supervisor_dialogs.py` (`_DIALOG_BRIDGE_SCRIPT`,
//! `_install_dialog_bridge`, `_on_fetch_paused`, `_respond`).
//! Stated divergences, per the plan body: origin matching is exact
//! (scheme + host + delimiter) where upstream substring-matches the
//! host anywhere in the URL; only `alert`/`confirm`/`prompt` kinds
//! are admitted (unknown kinds, `beforeunload` included, continue
//! as unrelated requests); fields are capped at capture; fulfills
//! reuse G1b's 10s deadline; and install is attempted on every
//! admitted page attach exactly as upstream attaches its
//! supervisor, with failure recorded in the session snapshot
//! instead of raised, keeping native capture live.

use std::collections::{HashSet, VecDeque};
use std::time::Duration;

use base64::Engine;
use hermes_browser::CdpSession;
use serde_json::{Value, json};
use tokio::time::Instant;

use super::dialogs::{
    AdmitDialogParams, BrowserSession, DIALOG_SNAPSHOT_MAX_CHARS, DialogSettings,
};

/// Magic host the bridge XHRs to (upstream `DIALOG_BRIDGE_HOST`).
/// Intercepted via `Fetch` before any network resolution, so it
/// never has to exist; ASCII + URL-safe so patterns can gate on it.
pub const DIALOG_BRIDGE_HOST: &str = "hermes-dialog-bridge.invalid";
/// The one `Fetch.enable` URL pattern (upstream
/// `DIALOG_BRIDGE_URL_PATTERN`): the synthetic origin only, so
/// unrelated page requests are never paused by the bridge.
pub const DIALOG_BRIDGE_URL_PATTERN: &str = "http://hermes-dialog-bridge.invalid/*";

/// Char cap on the bridge `kind` field at capture. The genuine
/// kinds are at most 8 chars (`beforeunload` is 12); anything past
/// this is not a bridge dialog.
const BRIDGE_KIND_MAX_CHARS: usize = 64;
/// Bounded ring of correlated `(session, requestId)` pairs kept
/// for replay protection after a dialog has been answered.
const BRIDGE_SEEN_REQUESTS_MAX: usize = 128;
/// Char cap on a recorded install-failure message.
const BRIDGE_ERROR_MAX_CHARS: usize = 200;
/// Quiet deadlines for the install steps (upstream 5s / 5s / 3s).
const BRIDGE_INSTALL_TIMEOUT_SECS: u64 = 5;
const BRIDGE_INJECT_TIMEOUT_SECS: u64 = 3;
/// Quiet deadline for passing an unrelated paused request through
/// (upstream `_on_fetch_paused` passthrough, 3s).
const BRIDGE_PASSTHROUGH_TIMEOUT_SECS: u64 = 3;

/// Upstream `_DIALOG_BRIDGE_SCRIPT`, verbatim.
pub const DIALOG_BRIDGE_SCRIPT: &str = r##"
(() => {
  if (window.__hermesDialogBridgeInstalled) return;
  window.__hermesDialogBridgeInstalled = true;
  const ENDPOINT = "http://hermes-dialog-bridge.invalid/";
  function ask(kind, message, defaultPrompt) {
    try {
      const xhr = new XMLHttpRequest();
      const params = new URLSearchParams({
        kind: String(kind || ""),
        message: String(message == null ? "" : message),
        default_prompt: String(defaultPrompt == null ? "" : defaultPrompt),
      });
      xhr.open("GET", ENDPOINT + "?" + params.toString(), false);  // sync
      xhr.send(null);
      if (xhr.status !== 200) return null;
      let parsed;
      try { parsed = JSON.parse(xhr.responseText || ""); } catch (e) { return null; }
      if (kind === "alert") return undefined;
      if (kind === "confirm") return Boolean(parsed && parsed.accept);
      if (kind === "prompt") {
        if (!parsed || !parsed.accept) return null;
        return parsed.prompt_text == null ? "" : String(parsed.prompt_text);
      }
      return null;
    } catch (e) {
      return null;
    }
  }
  window.alert   = function(message) { ask("alert",   message, ""); };
  window.confirm = function(message) {
    const r = ask("confirm", message, "");
    return r === null ? false : Boolean(r);
  };
  window.prompt  = function(message, def) {
    const r = ask("prompt", message, def == null ? "" : def);
    return r === null ? null : String(r);
  };
})();
"##;

/// One bridge capture, fields already capped for the queue.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct BridgeCapture {
    pub(super) dialog_type: String,
    pub(super) message: String,
    pub(super) default_prompt: String,
}

/// Parse a paused request URL as a bridge capture. Exact-origin
/// discipline: the URL must start with `http://` + the synthetic
/// host followed by end/`/`/`?`, so suffix hosts, userinfo tricks,
/// ports, `https`, and host strings carried in another URL's query
/// never parse. Only `alert`/`confirm`/`prompt` kinds admit (empty
/// kind defaults to `alert`, upstream parity); every other kind —
/// `beforeunload` included, which stays native — returns `None`
/// and the caller continues the request unchanged. Message and
/// default prompt are capped at the snapshot cap at capture.
pub(super) fn parse_bridge_capture(url: &str) -> Option<BridgeCapture> {
    let after_host = url
        .strip_prefix("http://")
        .and_then(|rest| rest.strip_prefix(DIALOG_BRIDGE_HOST))?;
    match after_host.chars().next() {
        None | Some('/') | Some('?') => {}
        Some(_) => return None,
    }
    let query = match url.split_once('?') {
        Some((_, query)) => query.split('#').next().unwrap_or_default(),
        None => "",
    };
    let mut kind: Option<String> = None;
    let mut message: Option<String> = None;
    let mut default_prompt: Option<String> = None;
    for pair in query.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (raw_key, raw_value) = match pair.split_once('=') {
            Some((key, value)) => (key, value),
            None => (pair, ""),
        };
        // First occurrence wins (upstream `parse_qs` takes `v[0]`).
        match form_decode(raw_key).as_str() {
            "kind" if kind.is_none() => kind = Some(form_decode(raw_value)),
            "message" if message.is_none() => message = Some(form_decode(raw_value)),
            "default_prompt" if default_prompt.is_none() => {
                default_prompt = Some(form_decode(raw_value));
            }
            _ => {}
        }
    }
    let kind = kind.unwrap_or_default();
    if kind.chars().count() > BRIDGE_KIND_MAX_CHARS {
        return None;
    }
    let dialog_type = match kind.as_str() {
        "alert" | "confirm" | "prompt" => kind,
        "" => "alert".to_owned(),
        _ => return None,
    };
    Some(BridgeCapture {
        dialog_type,
        message: truncate_chars(&message.unwrap_or_default(), DIALOG_SNAPSHOT_MAX_CHARS),
        default_prompt: truncate_chars(
            &default_prompt.unwrap_or_default(),
            DIALOG_SNAPSHOT_MAX_CHARS,
        ),
    })
}

/// Decode one `application/x-www-form-urlencoded` component as
/// `URLSearchParams` encodes it: `+` is a space, `%XX` is a byte,
/// malformed escapes stay literal, bytes decode lossily as UTF-8.
fn form_decode(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        match bytes[index] {
            b'+' => {
                out.push(b' ');
                index += 1;
            }
            b'%' => {
                let decoded = bytes
                    .get(index + 1..index + 3)
                    .and_then(|hex| std::str::from_utf8(hex).ok())
                    .and_then(|hex| u8::from_str_radix(hex, 16).ok());
                match decoded {
                    Some(byte) => {
                        out.push(byte);
                        index += 3;
                    }
                    None => {
                        out.push(b'%');
                        index += 1;
                    }
                }
            }
            byte => {
                out.push(byte);
                index += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Truncate to at most `max` chars (no marker: capture caps are a
/// safety bound, and the snapshot cap/marker applies later).
fn truncate_chars(text: &str, max: usize) -> String {
    text.chars().take(max).collect()
}

/// Bridge bookkeeping inside `DialogState`: install attempts and
/// outcome, plus the bounded ring of correlated
/// `(cdp_session_id, requestId)` pairs.
#[derive(Debug, Clone, Default)]
pub(super) struct BridgeState {
    attempted: HashSet<String>,
    error: Option<String>,
    seen: VecDeque<(String, String)>,
}

impl BridgeState {
    pub(super) fn new() -> Self {
        Self::default()
    }

    /// Record one correlation, evicting oldest past the ring cap.
    pub(super) fn record_seen(&mut self, cdp_session_id: &str, request_id: &str) {
        let key = (cdp_session_id.to_owned(), request_id.to_owned());
        if self.seen.contains(&key) {
            return;
        }
        self.seen.push_back(key);
        while self.seen.len() > BRIDGE_SEEN_REQUESTS_MAX {
            self.seen.pop_front();
        }
    }

    pub(super) fn seen_contains(&self, cdp_session_id: &str, request_id: &str) -> bool {
        self.seen
            .iter()
            .any(|(session, request)| session == cdp_session_id && request == request_id)
    }

    pub(super) fn clear_seen(&mut self) {
        self.seen.clear();
    }

    pub(super) fn install_attempted(&self, session_id: &str) -> bool {
        self.attempted.contains(session_id)
    }

    /// Record one install attempt. The first failure wins and is
    /// capped; later attempts never mask it, and a later success on
    /// another session does not erase an earlier failure.
    pub(super) fn record_install(&mut self, session_id: &str, error: Option<String>) {
        self.attempted.insert(session_id.to_owned());
        if self.error.is_none() {
            self.error = error.map(|e| truncate_chars(&e, BRIDGE_ERROR_MAX_CHARS));
        }
    }

    /// `not_attempted` before any attach, `failed` when an install
    /// recorded an error, else `installed`.
    pub(super) fn status(&self) -> &'static str {
        if self.attempted.is_empty() {
            "not_attempted"
        } else if self.error.is_some() {
            "failed"
        } else {
            "installed"
        }
    }

    pub(super) fn error(&self) -> Option<&str> {
        self.error.as_deref()
    }
}

/// What handling one `Fetch.requestPaused` came to. The pump calls
/// `handle_fetch_paused` for every pause; only `Admitted` creates a
/// dialog, and only an admitted dialog is ever fulfilled.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum FetchPausedOutcome {
    /// Not a bridge capture: the request was continued unchanged.
    ContinueRequest { request_id: String },
    /// Admitted as this pending dialog; its blocked page thread
    /// waits for the G1b response funnel.
    Admitted { dialog_id: String },
    /// Same session/requestId already correlated: dropped, so the
    /// one genuine pause is answered exactly once.
    DuplicateIgnored { request_id: String },
    /// No usable `requestId`: nothing to correlate or continue.
    IgnoredNoRequestId,
}

/// `Fetch.continueRequest` params for a passthrough pause.
pub(super) fn fetch_continue_params(request_id: &str) -> Value {
    json!({ "requestId": request_id })
}

/// `Fetch.fulfillRequest` params answering a bridge dialog
/// (upstream `_respond` bridge branch): JSON body
/// `{accept, dialog_id, prompt_text}` base64-encoded, status 200,
/// exact `application/json` content type plus the CORS header the
/// cross-origin sync XHR needs to read the reply. As on the native
/// path, `prompt_text` is carried only when accepting a prompt.
pub(super) fn bridge_fulfill_params(
    request_id: &str,
    dialog_id: &str,
    dialog_type: &str,
    accept: bool,
    prompt_text: Option<&str>,
) -> Value {
    let prompt_text = if accept && dialog_type == "prompt" {
        prompt_text.unwrap_or("")
    } else {
        ""
    };
    let body = json!({
        "accept": accept,
        "dialog_id": dialog_id,
        "prompt_text": prompt_text,
    });
    let encoded = base64::engine::general_purpose::STANDARD
        .encode(serde_json::to_vec(&body).unwrap_or_default());
    json!({
        "requestId": request_id,
        "responseCode": 200,
        "responseHeaders": [
            { "name": "Content-Type", "value": "application/json" },
            { "name": "Access-Control-Allow-Origin", "value": "*" },
        ],
        "body": encoded,
    })
}

/// The wire call for one dialog response: bridge dialogs fulfill
/// their captured `Fetch` request, native dialogs keep the exact
/// G1b `Page.handleJavaScriptDialog` shape (`promptText` only when
/// accepting a prompt). Single source for both shapes; the G1b
/// funnel in `dialogs` sends whatever this returns.
pub(super) fn dialog_response_wire_call(
    dialog_id: &str,
    dialog_type: &str,
    bridge_request_id: Option<&str>,
    accept: bool,
    prompt_text: Option<&str>,
) -> (&'static str, Value) {
    if let Some(request_id) = bridge_request_id {
        return (
            "Fetch.fulfillRequest",
            bridge_fulfill_params(request_id, dialog_id, dialog_type, accept, prompt_text),
        );
    }
    let mut params = json!({ "accept": accept });
    if accept && dialog_type == "prompt" {
        params["promptText"] = Value::String(prompt_text.unwrap_or("").to_owned());
    }
    ("Page.handleJavaScriptDialog", params)
}

/// One quiet install step: method, params, and its deadline.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct BridgeInstallStep {
    pub(super) method: &'static str,
    pub(super) params: Value,
    pub(super) timeout: Duration,
}

/// The install sequence (upstream `_install_dialog_bridge`), in
/// order: the constant new-document script, `Fetch.enable` scoped
/// to the synthetic pattern only, then an immediate evaluate so
/// the already-loaded document picks the override up on attach.
pub(super) fn bridge_install_steps() -> Vec<BridgeInstallStep> {
    vec![
        BridgeInstallStep {
            method: "Page.addScriptToEvaluateOnNewDocument",
            params: json!({
                "source": DIALOG_BRIDGE_SCRIPT,
                "runImmediately": true,
            }),
            timeout: Duration::from_secs(BRIDGE_INSTALL_TIMEOUT_SECS),
        },
        BridgeInstallStep {
            method: "Fetch.enable",
            params: json!({
                "patterns": [{
                    "urlPattern": DIALOG_BRIDGE_URL_PATTERN,
                    "requestStage": "Request",
                }],
                "handleAuthRequests": false,
            }),
            timeout: Duration::from_secs(BRIDGE_INSTALL_TIMEOUT_SECS),
        },
        BridgeInstallStep {
            method: "Runtime.evaluate",
            params: json!({
                "expression": DIALOG_BRIDGE_SCRIPT,
                "returnByValue": true,
            }),
            timeout: Duration::from_secs(BRIDGE_INJECT_TIMEOUT_SECS),
        },
    ]
}

impl BrowserSession {
    /// Session snapshot of the bridge half: install status
    /// (`not_attempted` / `installed` / `failed`), the first
    /// install failure when there is one (method + error only,
    /// never the endpoint), and the single URL pattern the
    /// interceptor is scoped to. Native capture is unaffected by
    /// any value here.
    pub async fn dialog_bridge_snapshot(&self) -> Value {
        let state = self.bridge_state().await;
        json!({
            "status": state.status(),
            "error": state
                .error()
                .map(|e| Value::String(e.to_owned()))
                .unwrap_or(Value::Null),
            "url_pattern": DIALOG_BRIDGE_URL_PATTERN,
        })
    }

    /// Install the bridge on one admitted page session, once.
    /// Steps are quiet and bounded (upstream `_cdp_quiet`): a step
    /// failure is recorded for the snapshot and the sequence
    /// continues; it never fails the attach or disables native
    /// capture. Chromium de-dupes the identical add-script call
    /// and `Fetch.enable` replaces prior patterns, and the
    /// attempted-set makes repeats on this session no-ops anyway.
    pub(super) async fn install_dialog_bridge(&self, session: &CdpSession, session_id: &str) {
        if self.bridge_install_attempted(session_id).await {
            return;
        }
        let mut first_error: Option<String> = None;
        for step in bridge_install_steps() {
            let deadline = Instant::now() + step.timeout;
            if let Err(error) = session
                .call(Some(session_id), step.method, step.params, deadline)
                .await
                && first_error.is_none()
            {
                first_error = Some(format!("{}: {error}", step.method));
            }
        }
        self.record_bridge_install(session_id, first_error).await;
    }

    /// Handle one `Fetch.requestPaused` (upstream
    /// `_on_fetch_paused`): exact-origin bridge captures admit a
    /// G1b dialog correlated by `(session, requestId, frameId)`;
    /// everything else continues unchanged and is never fulfilled.
    /// A bridge capture is only ever a dialog to queue — it is not
    /// an approval for any other browser or vault action. The
    /// continue send is quiet and bounded like upstream; the pump
    /// awaits it, delaying later events by at most that deadline
    /// on a genuinely unrelated pause (which the pattern-scoped
    /// enable should never produce).
    pub(super) async fn handle_fetch_paused(
        &self,
        settings: DialogSettings,
        params: &Value,
        session_id: Option<&str>,
    ) -> FetchPausedOutcome {
        let Some(request_id) = params
            .get("requestId")
            .and_then(Value::as_str)
            .map(str::to_owned)
            .filter(|id| !id.is_empty())
        else {
            return FetchPausedOutcome::IgnoredNoRequestId;
        };
        let url = params
            .get("request")
            .and_then(|request| request.get("url"))
            .and_then(Value::as_str)
            .unwrap_or_default();
        let Some(capture) = parse_bridge_capture(url) else {
            self.continue_fetch_request(&request_id, session_id).await;
            return FetchPausedOutcome::ContinueRequest { request_id };
        };
        // Same session fallback as the native pump arm.
        let effective_session = match session_id {
            Some(session_id) if !session_id.is_empty() => session_id.to_owned(),
            _ => self.page_session_id().await.unwrap_or_default(),
        };
        if self
            .bridge_request_seen(&effective_session, &request_id)
            .await
        {
            return FetchPausedOutcome::DuplicateIgnored { request_id };
        }
        self.record_bridge_request(&effective_session, &request_id)
            .await;
        let frame_id = params
            .get("frameId")
            .and_then(Value::as_str)
            .map(str::to_owned);
        let dialog_id = self
            .admit_dialog(
                settings,
                AdmitDialogParams {
                    dialog_type: capture.dialog_type,
                    message: capture.message,
                    default_prompt: capture.default_prompt,
                    cdp_session_id: effective_session,
                    frame_id,
                    bridge_request_id: Some(request_id),
                },
            )
            .await;
        FetchPausedOutcome::Admitted { dialog_id }
    }

    /// Best-effort `Fetch.continueRequest` on the pause's own
    /// session (upstream passthrough): failures are swallowed so a
    /// dead socket cannot wedge the pump on an unrelated request.
    async fn continue_fetch_request(&self, request_id: &str, session_id: Option<&str>) {
        let Some(session) = self.live_session().await else {
            return;
        };
        let deadline = Instant::now() + Duration::from_secs(BRIDGE_PASSTHROUGH_TIMEOUT_SECS);
        let _ = session
            .call(
                session_id,
                "Fetch.continueRequest",
                fetch_continue_params(request_id),
                deadline,
            )
            .await;
    }
}

#[cfg(test)]
mod tests {
    use super::super::dialogs::DialogPolicy;
    use super::*;
    use futures_util::{SinkExt, StreamExt};
    use std::sync::Arc;
    use tokio::net::TcpListener;
    use tokio::sync::broadcast;
    use tokio_tungstenite::tungstenite::Message;

    fn settings() -> DialogSettings {
        DialogSettings {
            policy: DialogPolicy::MustRespond,
            timeout: Duration::from_secs(3600),
        }
    }

    fn fetch_paused(request_id: &str, url: &str, frame: &str) -> Value {
        json!({
            "requestId": request_id,
            "frameId": frame,
            "request": { "url": url, "method": "GET" },
        })
    }

    fn bridge_url(query: &str) -> String {
        format!("http://hermes-dialog-bridge.invalid/?{query}")
    }

    fn fetch_paused_event(session: &str, request_id: &str, frame: &str, url: &str) -> Value {
        json!({
            "method": "Fetch.requestPaused",
            "sessionId": session,
            "params": fetch_paused(request_id, url, frame),
        })
    }

    #[tokio::test]
    async fn dialog_bridge_only_intercepts_exact_synthetic_origin() {
        let session = BrowserSession::new();
        // Unrelated paused request: continue it, never fulfill it,
        // and never materialize a dialog.
        let out = session
            .handle_fetch_paused(
                settings(),
                &fetch_paused("r-unrelated", "https://example.com/script.js", "F1"),
                Some("S1"),
            )
            .await;
        assert_eq!(
            out,
            FetchPausedOutcome::ContinueRequest {
                request_id: "r-unrelated".to_owned()
            },
            "{out:?}"
        );
        assert_eq!(
            fetch_continue_params("r-unrelated"),
            json!({ "requestId": "r-unrelated" })
        );
        assert!(session.pending_dialogs().await.is_empty());

        // Origin lookalikes never parse as the bridge (exact origin
        // discipline; upstream's substring check would admit the
        // query-carried and suffix-host forms below).
        let lookalike_urls = [
            "http://hermes-dialog-bridge.invalid.evil.example/?kind=prompt&message=x",
            "http://hermes-dialog-bridge.invalid@evil.example/?kind=prompt&message=x",
            "https://hermes-dialog-bridge.invalid/?kind=prompt&message=x",
            "http://sub.hermes-dialog-bridge.invalid/?kind=prompt&message=x",
            "http://hermes-dialog-bridge.invalid:8080/?kind=prompt&message=x",
            "http://evil.example/?next=http://hermes-dialog-bridge.invalid/?kind=prompt",
        ];
        for url in lookalike_urls {
            assert!(parse_bridge_capture(url).is_none(), "{url}");
        }
        for (index, url) in lookalike_urls.iter().enumerate() {
            let request_id = format!("r-look-{index}");
            let out = session
                .handle_fetch_paused(
                    settings(),
                    &fetch_paused(&request_id, url, "F1"),
                    Some("S1"),
                )
                .await;
            assert_eq!(
                out,
                FetchPausedOutcome::ContinueRequest { request_id },
                "{url}"
            );
        }
        assert!(session.pending_dialogs().await.is_empty());

        // Exact origin but a kind the bridge never carries (including
        // `beforeunload`, which stays native): continue, do not admit.
        for (index, kind) in ["beforeunload", "Prompt", "alertx"].iter().enumerate() {
            let url = bridge_url(&format!("kind={kind}&message=x"));
            let request_id = format!("r-kind-{index}");
            let out = session
                .handle_fetch_paused(
                    settings(),
                    &fetch_paused(&request_id, &url, "F1"),
                    Some("S1"),
                )
                .await;
            assert_eq!(
                out,
                FetchPausedOutcome::ContinueRequest { request_id },
                "{kind}"
            );
        }
        assert!(session.pending_dialogs().await.is_empty());

        // No requestId: nothing can be correlated or continued.
        let out = session
            .handle_fetch_paused(
                settings(),
                &json!({ "request": { "url": bridge_url("kind=alert&message=x") } }),
                Some("S1"),
            )
            .await;
        assert_eq!(out, FetchPausedOutcome::IgnoredNoRequestId, "{out:?}");

        // The exact synthetic origin admits a prompt dialog carrying
        // the decoded fields and frame correlation.
        let params = fetch_paused(
            "r-prompt",
            &bridge_url("kind=prompt&message=Your+name%3F&default_prompt=Ada%20L"),
            "F1",
        );
        let out = session
            .handle_fetch_paused(settings(), &params, Some("S1"))
            .await;
        assert_eq!(
            out,
            FetchPausedOutcome::Admitted {
                dialog_id: "d-1".to_owned()
            },
            "{out:?}"
        );
        let pending = session.pending_dialogs().await;
        assert_eq!(pending.len(), 1, "{pending:?}");
        assert_eq!(pending[0]["type"], "prompt", "{pending:?}");
        assert_eq!(pending[0]["message"], "Your name?", "{pending:?}");
        assert_eq!(pending[0]["default_prompt"], "Ada L", "{pending:?}");
        assert_eq!(pending[0]["frame_id"], "F1", "{pending:?}");

        // A replayed pause for the same session/requestId is a
        // duplicate: no second dialog, no second response.
        let out = session
            .handle_fetch_paused(settings(), &params, Some("S1"))
            .await;
        assert_eq!(
            out,
            FetchPausedOutcome::DuplicateIgnored {
                request_id: "r-prompt".to_owned()
            },
            "{out:?}"
        );
        assert_eq!(session.pending_dialogs().await.len(), 1);

        // Fields are capped at capture, before they enter the queue.
        let long = "m".repeat(3000);
        let url = bridge_url(&format!("kind=alert&message={long}"));
        let out = session
            .handle_fetch_paused(settings(), &fetch_paused("r-long", &url, "F9"), Some("S1"))
            .await;
        assert_eq!(
            out,
            FetchPausedOutcome::Admitted {
                dialog_id: "d-2".to_owned()
            },
            "{out:?}"
        );
        let pending = session.pending_dialogs().await;
        let message = pending[1]["message"].as_str().expect("message");
        assert_eq!(message.chars().count(), 2000, "{message}");
    }

    fn decode_fulfill_body(params: &Value) -> Value {
        let body = params["body"].as_str().expect("fulfill body");
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(body)
            .expect("body is base64");
        serde_json::from_slice(&bytes).expect("body is JSON")
    }

    /// Minimal fake CDP endpoint for the bridge wire tests: records
    /// every command frame, replies `{}` (or a named error for
    /// `fail_methods`), and forwards pushed events to connections.
    struct BridgeFake {
        url: String,
        events: broadcast::Sender<Value>,
        frames: Arc<std::sync::Mutex<Vec<Value>>>,
    }

    impl BridgeFake {
        async fn spawn() -> Self {
            Self::spawn_inner(&[]).await
        }

        async fn spawn_failing(fail_methods: &[&str]) -> Self {
            Self::spawn_inner(fail_methods).await
        }

        async fn spawn_inner(fail_methods: &[&str]) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0")
                .await
                .expect("bind bridge fake");
            let addr = listener.local_addr().expect("local addr");
            let (events, _): (broadcast::Sender<Value>, _) = broadcast::channel(64);
            let frames = Arc::new(std::sync::Mutex::new(Vec::new()));
            let recorded = frames.clone();
            let fail_methods: HashSet<String> =
                fail_methods.iter().map(|m| (*m).to_owned()).collect();
            let subscribed = events.clone();
            tokio::spawn(async move {
                while let Ok((stream, _)) = listener.accept().await {
                    let mut rx = subscribed.subscribe();
                    let recorded = recorded.clone();
                    let fail_methods = fail_methods.clone();
                    tokio::spawn(async move {
                        let Ok(mut ws) = tokio_tungstenite::accept_async(stream).await else {
                            return;
                        };
                        loop {
                            tokio::select! {
                                incoming = ws.next() => {
                                    let Some(Ok(Message::Text(text))) = incoming else {
                                        break;
                                    };
                                    let Ok(req) = serde_json::from_str::<Value>(&text) else {
                                        continue;
                                    };
                                    let Some(id) = req.get("id").cloned() else {
                                        continue;
                                    };
                                    let method = req
                                        .get("method")
                                        .and_then(Value::as_str)
                                        .unwrap_or("")
                                        .to_owned();
                                    recorded.lock().expect("frames").push(req.clone());
                                    let mut frame = json!({ "id": id });
                                    if fail_methods.contains(&method) {
                                        frame["error"] = json!({
                                            "code": -32601,
                                            "message": format!("method not found: {method}"),
                                        });
                                    } else {
                                        // Just enough attach surface for
                                        // `ensure_page` to register S1 (the
                                        // session actor drops events for
                                        // unattached sessions).
                                        frame["result"] = match method.as_str() {
                                            "Target.getTargets" => json!({
                                                "targetInfos": [{
                                                    "targetId": "T1",
                                                    "type": "page",
                                                    "url": "about:blank",
                                                }]
                                            }),
                                            "Target.attachToTarget" => {
                                                json!({ "sessionId": "S1" })
                                            }
                                            "Target.createTarget" => {
                                                json!({ "targetId": "T9" })
                                            }
                                            _ => json!({}),
                                        };
                                    }
                                    if ws
                                        .send(Message::Text(frame.to_string().into()))
                                        .await
                                        .is_err()
                                    {
                                        break;
                                    }
                                }
                                event = rx.recv() => {
                                    let Ok(event) = event else { break };
                                    if ws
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
                frames,
            }
        }

        fn push(&self, event: Value) {
            let _ = self.events.send(event);
        }

        fn calls(&self, method: &str) -> Vec<Value> {
            self.frames
                .lock()
                .expect("frames")
                .iter()
                .filter(|f| f.get("method").and_then(Value::as_str) == Some(method))
                .cloned()
                .collect()
        }
    }

    async fn wait_pending(session: &BrowserSession, count: usize) {
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            if session.pending_dialogs().await.len() == count {
                return;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for {count} pending dialogs"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    async fn wait_call(fake: &BridgeFake, method: &str) -> Value {
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            if let Some(call) = fake.calls(method).into_iter().next() {
                return call;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for {method} frame"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    }

    #[tokio::test]
    async fn dialog_bridge_prompt_and_timeout_use_fetch_response() {
        // Wire-call selection: a bridge prompt accepted by the agent
        // fulfills its exact requestId with the typed prompt_text.
        let (method, params) =
            dialog_response_wire_call("d-7", "prompt", Some("req-42"), true, Some("typed-answer"));
        assert_eq!(method, "Fetch.fulfillRequest");
        assert_eq!(params["requestId"], "req-42", "{params}");
        assert_eq!(params["responseCode"], 200, "{params}");
        assert!(
            params["responseHeaders"]
                .as_array()
                .expect("headers")
                .iter()
                .any(|h| h["name"] == "Content-Type" && h["value"] == "application/json"),
            "{params}"
        );
        assert_eq!(
            decode_fulfill_body(&params),
            json!({ "accept": true, "dialog_id": "d-7", "prompt_text": "typed-answer" }),
            "{params}"
        );
        // Timeout dismissal: accept=false and an empty prompt_text.
        let (method, params) =
            dialog_response_wire_call("d-9", "prompt", Some("req-9"), false, None);
        assert_eq!(method, "Fetch.fulfillRequest");
        assert_eq!(
            decode_fulfill_body(&params),
            json!({ "accept": false, "dialog_id": "d-9", "prompt_text": "" }),
            "{params}"
        );
        // Non-prompt bridge dialogs never carry prompt text.
        let (_, params) =
            dialog_response_wire_call("d-5", "confirm", Some("req-5"), true, Some("x"));
        assert_eq!(decode_fulfill_body(&params)["prompt_text"], "", "{params}");
        // Native dialogs keep the G1b wire shape exactly.
        let (method, params) = dialog_response_wire_call("d-3", "prompt", None, true, Some("hi"));
        assert_eq!(method, "Page.handleJavaScriptDialog");
        assert_eq!(params, json!({ "accept": true, "promptText": "hi" }));
        let (method, params) = dialog_response_wire_call("d-3", "prompt", None, false, Some("hi"));
        assert_eq!(method, "Page.handleJavaScriptDialog");
        assert_eq!(params, json!({ "accept": false }));

        // Prompt accept over a live (fake) socket through the pump.
        // `ensure_page` attaches S1 (registering it with the session
        // actor) and installs the bridge on it.
        let fake = BridgeFake::spawn().await;
        let session = BrowserSession::new();
        session
            .ensure_page(
                Some(&fake.url),
                settings(),
                "browser_exec",
                Duration::from_secs(5),
            )
            .await
            .expect("attach");
        // Unrelated pause passes through on the wire as continue only.
        fake.push(fetch_paused_event(
            "S1",
            "r-open",
            "F1",
            "https://example.com/app.js",
        ));
        let continued = wait_call(&fake, "Fetch.continueRequest").await;
        assert_eq!(continued["params"]["requestId"], "r-open", "{continued}");
        assert!(fake.calls("Fetch.fulfillRequest").is_empty());

        fake.push(fetch_paused_event(
            "S1",
            "req-42",
            "F1",
            &bridge_url("kind=prompt&message=Your+name%3F&default_prompt=Ada"),
        ));
        wait_pending(&session, 1).await;
        let pending = session.pending_dialogs().await;
        let dialog_id = pending[0]["id"].as_str().expect("id").to_owned();
        let out = session
            .respond_to_dialog("accept", Some("typed-answer"), Some(&dialog_id))
            .await;
        assert_eq!(out["success"], true, "{out}");
        let fulfilled = wait_call(&fake, "Fetch.fulfillRequest").await;
        assert_eq!(fulfilled["sessionId"], "S1", "{fulfilled}");
        assert_eq!(fulfilled["params"]["requestId"], "req-42", "{fulfilled}");
        assert_eq!(
            decode_fulfill_body(&fulfilled["params"]),
            json!({
                "accept": true,
                "dialog_id": dialog_id,
                "prompt_text": "typed-answer",
            }),
            "{fulfilled}"
        );
        assert!(
            fake.calls("Page.handleJavaScriptDialog").is_empty(),
            "bridge dialogs never take the native path"
        );
        session.close().await;

        // Watchdog timeout dismisses through the same Fetch response.
        let fake = BridgeFake::spawn().await;
        let session = BrowserSession::new();
        let watchdog = DialogSettings {
            policy: DialogPolicy::MustRespond,
            timeout: Duration::from_millis(100),
        };
        session
            .ensure_page(
                Some(&fake.url),
                watchdog,
                "browser_exec",
                Duration::from_secs(5),
            )
            .await
            .expect("attach");
        fake.push(fetch_paused_event(
            "S1",
            "req-99",
            "F1",
            &bridge_url("kind=confirm&message=Sure%3F"),
        ));
        let fulfilled = wait_call(&fake, "Fetch.fulfillRequest").await;
        assert_eq!(fulfilled["params"]["requestId"], "req-99", "{fulfilled}");
        let body = decode_fulfill_body(&fulfilled["params"]);
        assert_eq!(body["accept"], false, "{body}");
        assert_eq!(body["prompt_text"], "", "{body}");
        let recent = session.recent_dialogs().await;
        assert_eq!(recent.len(), 1, "{recent:?}");
        assert_eq!(recent[0]["id"], body["dialog_id"], "{recent:?}");
        assert_eq!(recent[0]["closed_by"], "watchdog", "{recent:?}");
        session.close().await;
    }

    #[tokio::test]
    async fn dialog_bridge_install_steps_and_failure_snapshot() {
        assert_eq!(
            DIALOG_BRIDGE_URL_PATTERN,
            "http://hermes-dialog-bridge.invalid/*"
        );
        let steps = bridge_install_steps();
        assert_eq!(steps.len(), 3, "{steps:?}");
        assert_eq!(steps[0].method, "Page.addScriptToEvaluateOnNewDocument");
        assert_eq!(steps[0].params["source"], DIALOG_BRIDGE_SCRIPT);
        assert_eq!(steps[0].params["runImmediately"], true);
        assert_eq!(steps[0].timeout, Duration::from_secs(5));
        assert_eq!(steps[1].method, "Fetch.enable");
        assert_eq!(
            steps[1].params,
            json!({
                "patterns": [{
                    "urlPattern": DIALOG_BRIDGE_URL_PATTERN,
                    "requestStage": "Request",
                }],
                "handleAuthRequests": false,
            })
        );
        assert_eq!(steps[1].timeout, Duration::from_secs(5));
        assert_eq!(steps[2].method, "Runtime.evaluate");
        assert_eq!(steps[2].params["expression"], DIALOG_BRIDGE_SCRIPT);
        assert_eq!(steps[2].params["runImmediately"], Value::Null);
        assert_eq!(steps[2].timeout, Duration::from_secs(3));
        // The constant script is the upstream bridge verbatim:
        // alert/confirm/prompt overrides, no beforeunload override.
        assert!(DIALOG_BRIDGE_SCRIPT.contains("__hermesDialogBridgeInstalled"));
        assert!(DIALOG_BRIDGE_SCRIPT.contains("window.alert"));
        assert!(DIALOG_BRIDGE_SCRIPT.contains("window.confirm"));
        assert!(DIALOG_BRIDGE_SCRIPT.contains("window.prompt"));
        assert!(!DIALOG_BRIDGE_SCRIPT.contains("onbeforeunload"));

        // Before any attach the snapshot reports not-attempted.
        let session = BrowserSession::new();
        let snapshot = session.dialog_bridge_snapshot().await;
        assert_eq!(snapshot["status"], "not_attempted", "{snapshot}");
        assert_eq!(snapshot["error"], Value::Null, "{snapshot}");
        assert_eq!(
            snapshot["url_pattern"], DIALOG_BRIDGE_URL_PATTERN,
            "{snapshot}"
        );

        // An endpoint that refuses Fetch.enable: install records the
        // failure (never the endpoint) and native capture stays live.
        let fake = BridgeFake::spawn_failing(&["Fetch.enable"]).await;
        let cdp = session
            .ensure_connected(
                Some(&fake.url),
                settings(),
                "browser_exec",
                Duration::from_secs(5),
            )
            .await
            .expect("connect");
        session.install_dialog_bridge(&cdp, "S1").await;
        // Idempotent per session: a second call sends nothing more.
        session.install_dialog_bridge(&cdp, "S1").await;
        assert_eq!(fake.calls("Page.addScriptToEvaluateOnNewDocument").len(), 1);
        assert_eq!(fake.calls("Fetch.enable").len(), 1);
        let enable = &fake.calls("Fetch.enable")[0];
        assert_eq!(enable["sessionId"], "S1", "{enable}");
        let snapshot = session.dialog_bridge_snapshot().await;
        assert_eq!(snapshot["status"], "failed", "{snapshot}");
        let error = snapshot["error"].as_str().expect("bridge error");
        assert!(error.contains("Fetch.enable"), "{error}");
        assert!(!error.contains(&fake.url), "{error}");
        session.close().await;
    }
}
