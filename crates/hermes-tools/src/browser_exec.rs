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
//! client (upstream `tools/browser_cdp_tool.py`). `browser_dialog`
//! and `browser_vault` have no Rust seam yet (no dialog-supervisor
//! capture in `hermes-browser`; its `vault` module is profile-path
//! confinement, not Python's credential vault in
//! `tools/browser_vault_tool.py`), so they register handlers that
//! return named not-implemented payloads at dispatch.
//!
//! Providers: the endpoint is a resolved CDP websocket URL from
//! [`BrowserExecConfig`] — local Chromium, `/browser connect`, or a
//! cloud CDP URL (Browserbase/Firecrawl-style) all work by pointing
//! the config at them; no provider-specific auth flow is invented.
//! Handlers never read the environment and never echo the endpoint
//! (it may embed credentials) into results or errors.

use std::sync::Arc;
use std::time::Duration;

use hermes_browser::{CdpClient, SsrfPolicy, check_url};
use hermes_contracts::{ContractsResult, ToolSpec};
use serde_json::{Value, json};

use crate::registry::{HermesToolRegistry, ToolHandler, handler_fn};

/// Tool name for the action-based browser driver.
pub const BROWSER_EXEC_NAME: &str = "browser_exec";
/// Tool name for the raw CDP passthrough.
pub const BROWSER_CDP_NAME: &str = "browser_cdp";
/// Tool name for native-dialog responses (currently refused honestly).
pub const BROWSER_DIALOG_NAME: &str = "browser_dialog";
/// Tool name for the credential vault (currently refused honestly).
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
#[derive(Debug, Clone)]
pub struct BrowserExecConfig {
    /// CDP browser websocket URL. `None` registers working tools
    /// whose dispatch answers a named `no_cdp_endpoint` error.
    pub cdp_ws_url: Option<String>,
    /// Per-call timeout when the caller passes no `timeout_s`.
    pub timeout: Duration,
    /// Allow `goto` to private/loopback targets (SSRF policy).
    /// The cloud-metadata floor is never lifted by this flag.
    pub allow_private_urls: bool,
}

impl BrowserExecConfig {
    /// Config for `cdp_ws_url` (`None` = no endpoint attached).
    pub fn new(cdp_ws_url: Option<String>) -> Self {
        Self {
            cdp_ws_url,
            timeout: Duration::from_secs(BROWSER_EXEC_DEFAULT_TIMEOUT_SECS),
            allow_private_urls: false,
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

/// Connect and attach to a page, bounded by `timeout`. Errors are
/// already display-safe (the client never echoes the endpoint URL).
async fn connected_page(config: &BrowserExecConfig, timeout: Duration) -> Result<CdpClient, Value> {
    let Some(url) = config.cdp_ws_url.as_deref() else {
        return Err(no_endpoint_payload(BROWSER_EXEC_NAME));
    };
    let work = async {
        let mut client = CdpClient::connect(url).await?;
        client.attach_page().await?;
        Ok::<CdpClient, hermes_browser::CdpClientError>(client)
    };
    match tokio::time::timeout(timeout, work).await {
        Ok(Ok(client)) => Ok(client),
        Ok(Err(e)) => Err(err_payload("cdp_error", e.to_string())),
        Err(_) => Err(err_payload(
            "browser_exec_timeout",
            format!(
                "browser_exec: timed out after {}s attaching to the CDP endpoint.",
                timeout.as_secs()
            ),
        )),
    }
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
    let mut client = match connected_page(config, timeout).await {
        Ok(client) => client,
        Err(payload) => return payload,
    };
    let work = async {
        match action.as_str() {
            "goto" => match client.goto(url.as_deref().expect("validated above")).await {
                Ok(result) => json!({
                    "success": true, "action": "goto",
                    "url": url.as_deref(), "result": result,
                }),
                Err(e) => err_payload("cdp_error", e.to_string()),
            },
            "eval" => match client
                .eval(expression.as_deref().expect("validated above"))
                .await
            {
                Ok(value) => json!({ "success": true, "action": "eval", "value": value }),
                Err(e) => err_payload("cdp_error", e.to_string()),
            },
            "text" => match client.text().await {
                Ok(text) => json!({ "success": true, "action": "text", "text": text }),
                Err(e) => err_payload("cdp_error", e.to_string()),
            },
            "screenshot" => match client.screenshot_png_b64().await {
                Ok(data) => screenshot_payload(data),
                Err(e) => err_payload("cdp_error", e.to_string()),
            },
            "click" => {
                let sel = selector.as_deref().expect("validated above");
                match client.click_selector(sel).await {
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
                match client.fill_selector(sel, txt).await {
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
/// `tools/browser_cdp_tool.py`): browser-level methods
/// (`Browser.*`/`Target.*`) go to the browser websocket; page
/// methods go through the attached page session (`target_id` when
/// given, else the first page target).
async fn run_browser_cdp(config: &BrowserExecConfig, args: &Value) -> Value {
    let Some(method) = arg_str(args, "method") else {
        return err_payload("missing_argument", "browser_cdp: `method` is required.");
    };
    let params = args.get("params").cloned().unwrap_or_else(|| json!({}));
    let Some(url) = config.cdp_ws_url.as_deref() else {
        return no_endpoint_payload(BROWSER_CDP_NAME);
    };
    let timeout = call_timeout(config, args);
    let target_id = arg_str(args, "target_id");
    let work = async {
        let mut client = CdpClient::connect(url).await?;
        let is_browser_level = method.starts_with("Browser.") || method.starts_with("Target.");
        if is_browser_level && target_id.is_none() {
            return client.call(&method, params).await;
        }
        if let Some(target) = &target_id {
            client.attach_to_target(target).await?;
            return client.call_page(&method, params).await;
        }
        client.attach_page().await?;
        client.call_page(&method, params).await
    };
    match tokio::time::timeout(timeout, work).await {
        Ok(Ok(result)) => {
            // The same tool-level screenshot cap applies when a
            // screenshot arrives through raw CDP (H6 / W2-4).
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
        Ok(Err(e)) => err_payload("cdp_error", e.to_string()),
        Err(_) => err_payload(
            "browser_exec_timeout",
            format!(
                "browser_cdp: {method} timed out after {}s.",
                timeout.as_secs()
            ),
        ),
    }
}

/// Honest refusal for `browser_dialog`: upstream dialogs are
/// captured by Python's CDP supervisor (`browser/supervisor.py`,
/// `SUPERVISOR_REGISTRY`); `hermes-browser` has no dialog-capture
/// seam (its supervisor is process lifecycle only), so there is
/// nothing real to respond to. Named, never fake success.
fn browser_dialog_refusal() -> Value {
    err_payload(
        "browser_dialog_not_implemented",
        "browser_dialog: no Rust CDP dialog supervisor exists yet \
         (hermes-browser captures no native dialogs), so there is no \
         queued dialog this tool could accept or dismiss. This is a \
         named not-implemented refusal, not a silent no-op.",
    )
}

/// Honest refusal for `browser_vault`: upstream
/// (`tools/browser_vault_tool.py`) fills credentials from a vault
/// supervisor into login pages. `hermes-browser`'s `vault` module
/// only confines profile paths; no credential-vault seam exists.
fn browser_vault_refusal() -> Value {
    err_payload(
        "browser_vault_not_implemented",
        "browser_vault: the credential-vault fill surface is not ported \
         (hermes-browser's vault module confines profile paths only; \
         no credential store or page-fill seam exists). Named \
         not-implemented refusal — never type credentials from here.",
    )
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
             Each call attaches to the configured CDP endpoint's first \
             page. Unsupported actions and the upstream Python `code` \
             parameter return named errors listing the supported set.",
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

/// `browser_dialog` tool spec (mirrors upstream schema shape;
/// dispatch currently refuses by name — see module docs).
pub fn browser_dialog_spec() -> ToolSpec {
    ToolSpec {
        name: BROWSER_DIALOG_NAME.to_owned(),
        description: "Accept or dismiss a native JS dialog (alert/confirm/prompt). \
            Not yet backed by a Rust dialog supervisor: dispatch returns a \
            named not-implemented error."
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

/// `browser_vault` tool spec (dispatch currently refuses by name).
pub fn browser_vault_spec() -> ToolSpec {
    ToolSpec {
        name: BROWSER_VAULT_NAME.to_owned(),
        description: "Credential-vault page fill. Not ported: dispatch \
            returns a named not-implemented error and never handles \
            credentials."
            .to_owned(),
        parameters: json!({
            "type": "object",
            "properties": {
                "action": {"type": "string", "description": "Upstream vault action name; currently always refused by name."}
            },
            "required": ["action"]
        }),
    }
}

/// `browser_exec` handler over resolved config.
pub fn browser_exec_handler(config: BrowserExecConfig) -> ToolHandler {
    let config = Arc::new(config);
    handler_fn(move |args: Value| {
        let config = config.clone();
        async move { Ok(run_browser_action(&config, &args).await) }
    })
}

/// `browser_cdp` handler over resolved config.
pub fn browser_cdp_handler(config: BrowserExecConfig) -> ToolHandler {
    let config = Arc::new(config);
    handler_fn(move |args: Value| {
        let config = config.clone();
        async move { Ok(run_browser_cdp(&config, &args).await) }
    })
}

/// `browser_dialog` handler: always the named refusal payload.
pub fn browser_dialog_handler() -> ToolHandler {
    handler_fn(|_args: Value| async move { Ok(browser_dialog_refusal()) })
}

/// `browser_vault` handler: always the named refusal payload.
pub fn browser_vault_handler() -> ToolHandler {
    handler_fn(|_args: Value| async move { Ok(browser_vault_refusal()) })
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

    /// Register `browser_dialog`. No config: there is no dialog
    /// seam to configure yet; dispatch answers the named refusal.
    pub fn register_browser_dialog(&self) -> ContractsResult<()> {
        self.register_with_handler(browser_dialog_spec(), browser_dialog_handler())
    }

    /// Register `browser_vault`. No config: no credential-vault
    /// seam exists yet; dispatch answers the named refusal.
    pub fn register_browser_vault(&self) -> ContractsResult<()> {
        self.register_with_handler(browser_vault_spec(), browser_vault_handler())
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
            "Target.attachToTarget" => Ok(json!({ "sessionId": "S1" })),
            "Page.enable" => Ok(json!({})),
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
    async fn dialog_and_vault_refuse_by_name() {
        let registry = HermesToolRegistry::new();
        registry.register_browser_dialog().unwrap();
        registry.register_browser_vault().unwrap();

        let out = dispatch(
            &registry,
            BROWSER_DIALOG_NAME,
            json!({ "action": "accept" }),
        )
        .await;
        assert_eq!(out["is_error"], true, "{out}");
        assert_eq!(out["code"], "browser_dialog_not_implemented", "{out}");

        let out = dispatch(&registry, BROWSER_VAULT_NAME, json!({ "action": "fill" })).await;
        assert_eq!(out["is_error"], true, "{out}");
        assert_eq!(out["code"], "browser_vault_not_implemented", "{out}");
    }
}
