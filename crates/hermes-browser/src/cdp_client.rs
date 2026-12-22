//! Minimal raw CDP client (feature `cdp`) for the `browser_*` tools.
//!
//! Connects to a Chrome DevTools Protocol websocket endpoint (a local
//! Chromium launched by [`crate::supervisor`], an operator-supplied
//! `/browser connect` URL, or a remote cloud-browser CDP URL — the
//! client is endpoint-agnostic), attaches to a page target in flatten
//! mode, and drives the small operation set the tools expose:
//! navigate (`Page.navigate`), evaluate JS (`Runtime.evaluate`),
//! page text (via evaluate), and screenshot
//! (`Page.captureScreenshot`, base64 passthrough).
//!
//! Deliberately NOT here (honest seams, named by callers):
//! browser lifecycle/supervision beyond connect (that is
//! [`crate::supervisor`]), dialog capture (Python's CDP supervisor
//! holds native dialogs; no Rust equivalent exists), console-event
//! streaming, cookies/storage access, and tab management beyond
//! attaching to an existing page (or creating one `about:blank`
//! target when none exists).
//!
//! Errors never echo the endpoint URL — cloud CDP URLs commonly
//! embed credentials. Messages carry reasons only.

use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tokio_tungstenite::WebSocketStream;
use tokio_tungstenite::tungstenite::Message;

use crate::supervisor::CdpEndpoint;

/// Failures of the raw CDP client. No variant carries the endpoint URL.
#[derive(Debug, Clone, thiserror::Error)]
pub enum CdpClientError {
    /// Websocket handshake/connect failed (reason only, no URL).
    #[error("cdp connect failed: {0}")]
    Connect(String),
    /// Transport send/receive failed mid-session.
    #[error("cdp transport failed: {0}")]
    Transport(String),
    /// Peer closed the connection before a response arrived.
    #[error("cdp connection closed by peer")]
    Closed,
    /// A frame was not valid CDP JSON.
    #[error("cdp protocol error: {0}")]
    Protocol(String),
    /// The browser answered with a CDP `error` object.
    #[error("cdp error {code}: {message}")]
    Remote { code: i64, message: String },
    /// No page target exists and creating one failed / was not possible.
    #[error("cdp: no page target available")]
    NoPageTarget,
    /// `Runtime.evaluate` reported an exception in the page.
    #[error("page evaluation failed: {0}")]
    EvalException(String),
    /// `Page.navigate` reported an `errorText` (e.g. ERR_NAME_NOT_RESOLVED).
    #[error("navigation failed: {0}")]
    NavigationFailed(String),
    /// A multiplexed call passed its deadline (method name only, never params).
    #[error("cdp call timed out: {0}")]
    Timeout(String),
    /// The multiplexed command queue or pending-request table is full.
    #[error("cdp command queue saturated")]
    Saturated,
    /// The event consumer fell behind; its derived snapshot is invalid.
    #[error("cdp event consumer lagged; derived snapshot is invalid")]
    Lagged,
}

pub(crate) type BoxWs = WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

/// A connected raw-CDP session over one browser websocket.
///
/// One instance = one websocket. Page operations go through the
/// flatten-mode `sessionId` obtained by [`Self::attach_page`];
/// browser-level operations (Target.*) go without a session.
pub struct CdpClient {
    ws: BoxWs,
    next_id: u64,
    session_id: Option<String>,
}

impl CdpClient {
    /// Connect to a CDP browser websocket URL (`ws://` or `wss://`).
    /// The URL is never echoed into errors (it may carry credentials).
    pub async fn connect(ws_url: &str) -> Result<Self, CdpClientError> {
        let (ws, _resp) = tokio_tungstenite::connect_async(ws_url)
            .await
            .map_err(|e| CdpClientError::Connect(reason(&e)))?;
        Ok(Self {
            ws,
            next_id: 1,
            session_id: None,
        })
    }

    /// Connect to a supervisor-discovered local endpoint.
    pub async fn connect_endpoint(endpoint: &CdpEndpoint) -> Result<Self, CdpClientError> {
        Self::connect(&endpoint.ws_url()).await
    }

    /// The flatten-mode session id, once [`Self::attach_page`] ran.
    pub fn session_id(&self) -> Option<&str> {
        self.session_id.as_deref()
    }

    /// Browser-level CDP call (no sessionId). Returns the `result`.
    pub async fn call(&mut self, method: &str, params: Value) -> Result<Value, CdpClientError> {
        self.call_inner(method, params, None).await
    }

    /// Session-scoped CDP call against the attached page. Requires a
    /// prior [`Self::attach_page`]; without one this is a protocol
    /// error, never a silent browser-level fallback.
    pub async fn call_page(
        &mut self,
        method: &str,
        params: Value,
    ) -> Result<Value, CdpClientError> {
        let session = self
            .session_id
            .clone()
            .ok_or_else(|| CdpClientError::Protocol("page not attached".to_owned()))?;
        self.call_inner(method, params, Some(&session)).await
    }

    /// Attach (flatten mode) to the first existing page target, or
    /// create an `about:blank` page when none exists. Enables the
    /// `Page` domain afterwards. Returns the target id.
    pub async fn attach_page(&mut self) -> Result<String, CdpClientError> {
        let targets = self.call("Target.getTargets", json!({})).await?;
        let infos = targets
            .get("targetInfos")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let page = infos
            .iter()
            .find(|t| t.get("type").and_then(Value::as_str) == Some("page"));
        let target_id = match page {
            Some(t) => t
                .get("targetId")
                .and_then(Value::as_str)
                .map(str::to_owned)
                .ok_or(CdpClientError::NoPageTarget)?,
            None => {
                let created = self
                    .call("Target.createTarget", json!({ "url": "about:blank" }))
                    .await?;
                created
                    .get("targetId")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
                    .ok_or(CdpClientError::NoPageTarget)?
            }
        };
        self.attach_to_target(&target_id).await?;
        Ok(target_id)
    }

    /// Attach (flatten mode) to a specific target and enable the
    /// `Page` domain on its session.
    pub async fn attach_to_target(&mut self, target_id: &str) -> Result<(), CdpClientError> {
        let attached = self
            .call(
                "Target.attachToTarget",
                json!({ "targetId": target_id, "flatten": true }),
            )
            .await?;
        let session_id = attached
            .get("sessionId")
            .and_then(Value::as_str)
            .map(str::to_owned)
            .ok_or_else(|| CdpClientError::Protocol("attach reply carried no sessionId".into()))?;
        self.session_id = Some(session_id);
        // Page domain must be enabled before navigate/capture behave.
        let _ = self.call_page("Page.enable", json!({})).await?;
        Ok(())
    }

    /// `Page.navigate`. Returns the raw result (frameId/loaderId);
    /// a CDP `errorText` becomes [`CdpClientError::NavigationFailed`].
    /// Load completion is not awaited — callers use `eval`/`text`
    /// afterwards, mirroring upstream's `wait_for_load` being
    /// separate from navigation.
    pub async fn goto(&mut self, url: &str) -> Result<Value, CdpClientError> {
        let result = self
            .call_page("Page.navigate", json!({ "url": url }))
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
    pub async fn eval(&mut self, expression: &str) -> Result<Value, CdpClientError> {
        let result = self
            .call_page(
                "Runtime.evaluate",
                json!({
                    "expression": expression,
                    "returnByValue": true,
                    "awaitPromise": true,
                }),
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
    pub async fn text(&mut self) -> Result<String, CdpClientError> {
        let value = self
            .eval("document.documentElement ? document.documentElement.innerText : ''")
            .await?;
        Ok(value.as_str().unwrap_or_default().to_owned())
    }

    /// Click the first element matching a CSS selector (upstream's
    /// documented `js("document.querySelector('…').click()")`
    /// pattern). Returns `false` when no element matches — the
    /// caller surfaces that, it is not a silent success.
    pub async fn click_selector(&mut self, selector: &str) -> Result<bool, CdpClientError> {
        let expr = format!(
            "(() => {{ const el = document.querySelector({}); if (!el) return false; el.scrollIntoView(); el.click(); return true; }})()",
            js_string(selector)
        );
        let value = self.eval(&expr).await?;
        Ok(value.as_bool().unwrap_or(false))
    }

    /// Fill an input/textarea matching a CSS selector (upstream's
    /// `fill_input` helper): sets the value through the native
    /// setter and dispatches `input`/`change` so framework handlers
    /// observe it. Returns `false` when nothing matches.
    pub async fn fill_selector(
        &mut self,
        selector: &str,
        text: &str,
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
        let value = self.eval(&expr).await?;
        Ok(value.as_bool().unwrap_or(false))
    }

    /// `Page.captureScreenshot` as PNG. Returns the base64 payload
    /// exactly as CDP reports it (no decode, no re-encode).
    pub async fn screenshot_png_b64(&mut self) -> Result<String, CdpClientError> {
        let result = self
            .call_page("Page.captureScreenshot", json!({ "format": "png" }))
            .await?;
        result
            .get("data")
            .and_then(Value::as_str)
            .map(str::to_owned)
            .ok_or_else(|| CdpClientError::Protocol("screenshot reply carried no data".into()))
    }

    async fn call_inner(
        &mut self,
        method: &str,
        params: Value,
        session_id: Option<&str>,
    ) -> Result<Value, CdpClientError> {
        let id = self.next_id;
        self.next_id += 1;
        let mut frame = json!({ "id": id, "method": method, "params": params });
        if let Some(session) = session_id {
            frame["sessionId"] = Value::String(session.to_owned());
        }
        self.ws
            .send(Message::Text(frame.to_string().into()))
            .await
            .map_err(|e| CdpClientError::Transport(reason(&e)))?;
        loop {
            let Some(frame) = self.ws.next().await else {
                return Err(CdpClientError::Closed);
            };
            let frame = frame.map_err(|e| CdpClientError::Transport(reason(&e)))?;
            let Message::Text(text) = frame else {
                continue; // Binary/ping/pong/close frames carry no CDP replies here.
            };
            let value: Value = serde_json::from_str(&text)
                .map_err(|e| CdpClientError::Protocol(format!("invalid frame JSON: {e}")))?;
            // Events (no id) and other calls' replies are skipped —
            // this client awaits one reply at a time by construction.
            if value.get("id").and_then(Value::as_u64) != Some(id) {
                continue;
            }
            if let Some(error) = value.get("error") {
                return Err(CdpClientError::Remote {
                    code: error.get("code").and_then(Value::as_i64).unwrap_or(-1),
                    message: error
                        .get("message")
                        .and_then(Value::as_str)
                        .unwrap_or("unknown cdp error")
                        .to_owned(),
                });
            }
            return Ok(value.get("result").cloned().unwrap_or(Value::Null));
        }
    }
}

/// Render `s` as a JSON string literal safe to embed in a JS
/// expression (the JSON string grammar is a subset of JS string
/// literals for the characters that can appear here).
fn js_string(s: &str) -> String {
    serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_owned())
}

/// Short reason string for transport errors. tungstenite errors do
/// not contain the URL; keep them single-line.
pub(crate) fn reason<E: std::fmt::Display>(e: &E) -> String {
    let text = e.to_string();
    text.lines().next().unwrap_or("unknown").to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::net::TcpListener;

    /// Minimal fake CDP endpoint: speaks just enough protocol for
    /// the client tests (targets/attach/navigate/evaluate/screenshot)
    /// over a loopback websocket bound to port 0. Returns the ws URL.
    /// Sends one unsolicited event frame up front so tests prove the
    /// client skips events instead of mistaking them for replies.
    async fn spawn_fake_cdp() -> String {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind fake cdp");
        let addr = listener.local_addr().expect("local addr");
        tokio::spawn(async move {
            let Ok((stream, _)) = listener.accept().await else {
                return;
            };
            let Ok(mut ws) = tokio_tungstenite::accept_async(stream).await else {
                return;
            };
            let _ = ws
                .send(Message::Text(
                    r#"{"method":"Target.targetCreated","params":{}}"#.into(),
                ))
                .await;
            while let Some(Ok(Message::Text(text))) = ws.next().await {
                let Ok(req) = serde_json::from_str::<Value>(&text) else {
                    continue;
                };
                let Some(id) = req.get("id").cloned() else {
                    continue;
                };
                let method = req.get("method").and_then(Value::as_str).unwrap_or("");
                let params = req.get("params").cloned().unwrap_or(Value::Null);
                let reply = fake_reply(method, &params);
                let mut frame = json!({ "id": id });
                match reply {
                    Ok(result) => frame["result"] = result,
                    Err((code, message)) => {
                        frame["error"] = json!({ "code": code, "message": message });
                    }
                }
                if let Some(session) = req.get("sessionId") {
                    frame["sessionId"] = session.clone();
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
        format!("ws://{addr}/devtools/browser/fake")
    }

    fn fake_reply(method: &str, params: &Value) -> Result<Value, (i64, String)> {
        match method {
            "Target.getTargets" => Ok(json!({
                "targetInfos": [
                    { "targetId": "T1", "type": "page", "url": "about:blank" }
                ]
            })),
            "Target.createTarget" => Ok(json!({ "targetId": "T2" })),
            "Target.attachToTarget" => Ok(json!({ "sessionId": "S1" })),
            "Page.enable" | "Runtime.enable" => Ok(json!({})),
            "Page.navigate" => {
                let url = params.get("url").and_then(Value::as_str).unwrap_or("");
                if url.contains("unreachable.invalid") {
                    Ok(json!({ "frameId": "F1", "errorText": "net::ERR_NAME_NOT_RESOLVED" }))
                } else {
                    Ok(json!({ "frameId": "F1", "loaderId": "L1" }))
                }
            }
            "Runtime.evaluate" => {
                let expr = params
                    .get("expression")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                if expr.contains("throw") {
                    Ok(json!({
                        "exceptionDetails": {
                            "text": "Uncaught Error: boom",
                            "exception": { "description": "Error: boom" }
                        }
                    }))
                } else if expr.contains("innerText") {
                    Ok(json!({ "result": { "type": "string", "value": "hello from fake page" } }))
                } else if expr.contains("document.title") {
                    Ok(json!({ "result": { "type": "string", "value": "Fake Title" } }))
                } else if expr.contains("1+1") {
                    Ok(json!({ "result": { "type": "number", "value": 2 } }))
                } else {
                    Ok(json!({ "result": { "type": "boolean", "value": true } }))
                }
            }
            "Page.captureScreenshot" => Ok(json!({ "data": "aGVsbG8=" })),
            other => Err((-32601, format!("method not found: {other}"))),
        }
    }

    #[tokio::test]
    async fn attach_goto_eval_text_screenshot_over_fake_cdp() {
        let url = spawn_fake_cdp().await;
        let mut client = CdpClient::connect(&url).await.expect("connect");
        let target = client.attach_page().await.expect("attach");
        assert_eq!(target, "T1");
        assert_eq!(client.session_id(), Some("S1"));

        let nav = client.goto("https://example.com/").await.expect("goto");
        assert_eq!(nav["frameId"], "F1");

        assert_eq!(client.text().await.expect("text"), "hello from fake page");
        assert_eq!(
            client.eval("document.title").await.expect("eval"),
            json!("Fake Title")
        );
        assert_eq!(client.eval("1+1").await.expect("eval2"), json!(2));
        assert!(client.click_selector("#go").await.expect("click"));
        assert!(
            client
                .fill_selector("#q", "paper towels")
                .await
                .expect("fill")
        );
        assert_eq!(client.screenshot_png_b64().await.expect("shot"), "aGVsbG8=");
    }

    #[tokio::test]
    async fn eval_exception_and_navigation_error_are_named() {
        let url = spawn_fake_cdp().await;
        let mut client = CdpClient::connect(&url).await.expect("connect");
        client.attach_page().await.expect("attach");

        let err = client.eval("(() => { throw new Error('boom') })()").await;
        match err {
            Err(CdpClientError::EvalException(msg)) => assert!(msg.contains("boom"), "{msg}"),
            other => panic!("expected EvalException, got {other:?}"),
        }
        let err = client.goto("https://unreachable.invalid/").await;
        match err {
            Err(CdpClientError::NavigationFailed(msg)) => {
                assert!(msg.contains("ERR_NAME_NOT_RESOLVED"), "{msg}");
            }
            other => panic!("expected NavigationFailed, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn unknown_method_surfaces_remote_error() {
        let url = spawn_fake_cdp().await;
        let mut client = CdpClient::connect(&url).await.expect("connect");
        let err = client.call("NoSuch.method", json!({})).await;
        match err {
            Err(CdpClientError::Remote { code, message }) => {
                assert_eq!(code, -32601);
                assert!(message.contains("method not found"), "{message}");
            }
            other => panic!("expected Remote error, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn connect_to_refused_port_is_named_error_without_url() {
        // Bind then drop to get a closed loopback port.
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        drop(listener);
        let url = format!("ws://{addr}/devtools/browser/fake");
        match CdpClient::connect(&url).await {
            Err(CdpClientError::Connect(_)) => {}
            Err(e) => panic!("expected Connect error, got {e:?}"),
            Ok(_) => panic!("expected Connect error, got a live client"),
        }
    }
}
