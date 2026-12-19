//! Gateway daemon serving entry, invoked by the `hermes-agent`
//! binary's `gateway` subcommand (one binary for the whole product).
//!
//! Startup order (mirrors the Python daemon's ownership-first boot):
//! 1. Resolve the profile home (`HERMES_HOME` via `hermes-home`, or
//!    the caller's override via [`run_gateway_with`]).
//! 2. Resolve binds from `PORT_GATEWAY` / `PORT_DASHBOARD` env vars
//!    (or the caller's override; an absent troll executable falls
//!    back to `127.0.0.1:0` ephemeral loopback, while a broken
//!    troll registry refuses startup) and
//!    refuse any non-loopback resolved address — before the PID
//!    lock, so a refused config starts nothing at all.
//! 3. Take the per-home PID lock — a second instance fails fast here,
//!    before touching any port.
//! 4. Bind both listeners, serve gateway + dashboard routers, and
//!    run the tick supervisor over the adapter registry.
//! 5. On SIGINT/SIGTERM: flip the shutdown flag — listeners stop
//!    accepting, the supervisor stops polling, in-flight handlers
//!    drain to their deadline, adapters close, PID lock releases.
//!    A restart or an update that an operator confirmed in a chat takes
//!    the same way out, and only then is its command run, from this
//!    executable ([`run_operator_action`]).
//!
//! Seam (honest): [`LoggingHandler`] logs/drops inbound messages;
//! no database is opened here (constraint 1 — sessions flow through
//! the gateway core's `SessionPort` trait, not this supervisor loop).
//! Wave 11.3 registers the configured WhatsApp / WhatsApp Cloud /
//! Google Chat adapters with the supervisor (see
//! [`register_wave113_platforms`]) and mounts the OpenAI-compatible
//! api_server surface on the gateway listener behind the upstream
//! config gate (see [`api_server_router`]); both are absent-by-name
//! in the boot log when unconfigured.

use std::future::IntoFuture;
use std::path::Path;
use std::process::{ExitCode, Stdio};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use hermes_gateway::InboundMessage;
use hermes_home::HomeResolver;
use tokio::sync::{mpsc, watch};

use crate::commands::OperatorAction;
use crate::commands::operator::host_refusal;
use crate::{
    BindConfig, DaemonError, InboundHandler, PidLock, RuntimeState, Supervisor, SupervisorConfig,
    dashboard_router,
};

/// Logging inbound handler: counts/ids only, never message bodies
/// (logs could otherwise leak user content).
struct LoggingHandler;

#[async_trait]
impl InboundHandler for LoggingHandler {
    async fn handle(&self, msg: InboundMessage) {
        eprintln!(
            "hermes-agent gateway: inbound platform={} chat={} user={} text_len={}",
            msg.platform,
            msg.chat_id,
            msg.user_id,
            msg.text.len()
        );
    }
}

/// Map a daemon error to the CLI process exit code.
pub fn exit_code_for(err: &DaemonError) -> ExitCode {
    match err {
        // Bad operator configuration: distinct, scriptable code
        // (mirrors the Python daemon's corrupt-config SystemExit(2)).
        DaemonError::InvalidBind { .. } | DaemonError::PortRegistry { .. } => ExitCode::from(2),
        _ => ExitCode::from(1),
    }
}

/// Startup warning for a missing tui upstream: `Some(line)` when the
/// `PORT_TUI_WS` value is unset/empty/unparseable (the exact predicate
/// the `/api/ws` proxy applies via
/// [`crate::dashboard_api_chat::upstream_url_from_value`]), `None`
/// when the value resolves. Pure over the raw env value so tests need
/// no process-env mutation and no stderr capture.
fn tui_ws_startup_warning(raw: Option<&str>) -> Option<String> {
    if crate::dashboard_api_chat::upstream_url_from_value(raw).is_some() {
        return None;
    }
    Some(format!(
        "hermes-agent gateway: warning: {} is unset or invalid; dashboard chat socket (/api/ws) will return 503 until the tui-gateway upstream is configured",
        crate::dashboard_api_chat::PORT_TUI_WS_ENV
    ))
}

// ---- Wave 11.3: api_server gate + real turn starter ------------------

/// Read `<home>/config.yaml` as a JSON value (missing/empty/unparseable
/// reads as null: config-gate helpers then report "not configured" by
/// name instead of failing boot). This lenient fallback serves the
/// Wave 11.3 gates only; platform factories use
/// [`read_profile_doc_checked`], which refuses a config it cannot read.
pub(crate) fn read_profile_doc(home: &std::path::Path) -> serde_json::Value {
    read_profile_doc_checked(home).unwrap_or(serde_json::Value::Null)
}

/// Fixed diagnostic for a `config.yaml` that exists but cannot be read
/// or parsed. Never carries file content.
pub(crate) const ERR_PROFILE_DOC: &str = "profile config.yaml is unreadable or invalid";

/// Strict form of [`read_profile_doc`], same parser: a missing or blank
/// file reads as null (nothing authored); a file that exists but cannot
/// be read, or does not parse, is an error — never silently "nothing
/// authored", which could enable a platform the operator disabled.
pub(crate) fn read_profile_doc_checked(
    home: &std::path::Path,
) -> Result<serde_json::Value, &'static str> {
    match std::fs::read_to_string(home.join("config.yaml")) {
        Ok(text) if !text.trim().is_empty() => {
            hermes_yaml::parse_yaml_to_value(&text).map_err(|_| ERR_PROFILE_DOC)
        }
        Ok(_) => Ok(serde_json::Value::Null),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(serde_json::Value::Null),
        Err(_) => Err(ERR_PROFILE_DOC),
    }
}

fn cfg_str(doc: &serde_json::Value, path: &[&str]) -> Option<String> {
    let mut cur = doc;
    for seg in path {
        cur = cur.get(*seg)?;
    }
    cur.as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
}

fn cfg_bool(doc: &serde_json::Value, path: &[&str]) -> Option<bool> {
    let mut cur = doc;
    for seg in path {
        cur = cur.get(*seg)?;
    }
    cur.as_bool()
}

/// Upstream `has_usable_secret(key, min_length=16)` startup guard
/// (`gateway/platforms/api_server.py` `_api_key_passes_startup_guard`,
/// placeholder set in `hermes_cli/auth.py`): length at least 16, not a
/// known placeholder value or shape. Mirrored so a guessable key never
/// mounts a terminal-capable endpoint.
fn api_key_is_usable(key: &str) -> bool {
    let cleaned = key.trim();
    if cleaned.len() < 16 {
        return false;
    }
    let lower = cleaned.to_lowercase();
    const PLACEHOLDERS: &[&str] = &[
        "*",
        "**",
        "***",
        "changeme",
        "your_api_key",
        "your_api_key_here",
        "your-api-key",
        "placeholder",
        "example",
        "dummy",
        "null",
        "none",
    ];
    if PLACEHOLDERS.contains(&lower.as_str()) {
        return false;
    }
    if lower.starts_with("your_") && lower.ends_with("_here") {
        return false;
    }
    !lower.starts_with("sk-") && !lower.starts_with("ghp_") && !lower.starts_with("hf_")
}

/// Resolved api_server mount inputs (key never logged).
struct ApiServerGate {
    api_key: String,
    model_name: String,
}

/// The upstream config gate for the api_server platform: mounted only
/// when `platforms.api_server` is not explicitly disabled and a usable
/// key resolves from `platforms.api_server.extra.key` /
/// `platforms.api_server.key` in config.yaml, else `API_SERVER_KEY`
/// in the profile secrets snapshot (upstream
/// `gateway/config.py` env-configured + `api_server.py:1055`).
/// `Err(reason)` names why the platform stays absent; the reason
/// never contains key material.
fn api_server_gate(
    doc: &serde_json::Value,
    secrets: &hermes_agent::turn_factory::ProfileSecrets,
) -> Result<ApiServerGate, String> {
    if cfg_bool(doc, &["platforms", "api_server", "enabled"]) == Some(false) {
        return Err("platforms.api_server.enabled is false in config.yaml".to_owned());
    }
    let key = cfg_str(doc, &["platforms", "api_server", "extra", "key"])
        .or_else(|| cfg_str(doc, &["platforms", "api_server", "key"]))
        .or_else(|| {
            secrets
                .get("API_SERVER_KEY")
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned)
        });
    let Some(key) = key else {
        return Err(
            "no API key configured (set platforms.api_server.extra.key in config.yaml or \
             API_SERVER_KEY in the profile .env)"
                .to_owned(),
        );
    };
    if !api_key_is_usable(&key) {
        return Err(
            "configured API key is a placeholder or too short (<16 chars); refusing to mount \
             a terminal-capable endpoint with a guessable key"
                .to_owned(),
        );
    }
    let model_name = cfg_str(doc, &["platforms", "api_server", "extra", "model_name"])
        .or_else(|| {
            secrets
                .get("API_SERVER_MODEL_NAME")
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned)
        })
        .or_else(|| cfg_str(doc, &["model", "default"]))
        .unwrap_or_else(|| "hermes-agent".to_owned());
    Ok(ApiServerGate {
        api_key: key,
        model_name,
    })
}

/// Public error for a failed unattended turn (Hexe #5 H2/M7):
/// turn-factory `Err` strings can carry profile paths, store paths,
/// and provider detail, so they never cross the HTTP boundary
/// verbatim. The daemon log records only the detail length; the
/// client gets this typed generic refusal instead.
fn public_starter_error(detail: &str) -> String {
    if detail == hermes_gateway::api_server::UNWIRED_TURN_DETAIL {
        return detail.to_owned();
    }
    eprintln!(
        "hermes-agent gateway: api_server turn starter error scrubbed before \
         returning to API client (detail_len={})",
        detail.len()
    );
    "agent turn failed to start or complete; internal detail is not exposed to \
     API clients (see daemon logs)"
        .to_owned()
}

/// Sanitize a machine exit reason for the wire: reason codes are
/// short `[a-z0-9_]` tokens (some carry a `(n)` suffix); anything
/// path- or URL-shaped is replaced by a generic incomplete marker.
fn public_exit_reason(reason: &str) -> String {
    let trimmed = reason.trim();
    let safe = !trimmed.is_empty()
        && trimmed.len() <= 64
        && trimmed
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '(' | ')'));
    if safe {
        trimmed.to_owned()
    } else {
        "incomplete".to_owned()
    }
}

/// Real [`hermes_gateway::api_server::RunStarter`] over the turn
/// factory's unattended runner: one real deny-prompt-gated agent turn
/// per HTTP turn, in the default profile, under source `api_server`.
/// Named limitations (boot-logged by [`api_server_router`]): the
/// unattended runner takes a single flattened prompt and exposes no
/// streaming callbacks or token counts, so chat turns complete
/// whole-on-finish with zero usage — never synthesized deltas. When
/// the client addressed a session explicitly
/// (`history_from_session`), body history is dropped and the
/// persisted session row for `session_id` carries continuity
/// (upstream `api_server_openai_routes.py:919-932`); image URLs ride
/// as explicit `[image: …]` prompt markers, never silently dropped.
struct TurnFactoryApiStarter {
    home: std::path::PathBuf,
    python_root: Option<std::path::PathBuf>,
    env: Arc<hermes_agent::turn_factory::ProcessEnvSnapshot>,
}

#[async_trait]
impl hermes_gateway::api_server::RunStarter for TurnFactoryApiStarter {
    async fn execute_turn(
        &self,
        request: hermes_gateway::api_server::TurnRequest,
        _events: tokio::sync::mpsc::Sender<hermes_gateway::api_server::TurnEvent>,
        cancel: hermes_gateway::api_server::CancelFlag,
    ) -> Result<hermes_gateway::api_server::TurnOutcome, String> {
        use hermes_gateway::api_server::{TurnOutcome, TurnUsage};
        // Per-turn secrets reload (profile `.env` rotation applies on
        // the next turn, same rule as the cron ticker).
        let secrets = hermes_agent::turn_factory::ProfileSecrets::load(
            &self.env,
            &self.home,
            self.python_root.as_deref(),
        );
        let prompt = if request.history_from_session {
            let mut flat = request.clone();
            flat.history.clear();
            flat.prompt_text()
        } else {
            request.prompt_text()
        };
        let mut roots = vec![self.home.join("skills"), self.home.join("skills")];
        if let Some(root) = &self.python_root {
            roots.push(root.join("skills"));
        }
        roots.dedup();
        // Bridge the router's cooperative flag onto the agent loop's
        // cancellation token so stop/disconnect settles promptly.
        let token = hermes_agent::CancellationToken::new();
        let watcher = {
            let token = token.clone();
            tokio::spawn(async move {
                while !cancel.is_cancelled() {
                    tokio::time::sleep(std::time::Duration::from_millis(25)).await;
                }
                token.cancel();
            })
        };
        // H2 binding: the persisted transcript lives under the
        // principal-scoped store key, never the raw client id, so
        // an explicit continuation loads history only when the
        // caller principal matches the session's owner scope.
        let store_session_id = hermes_gateway::api_server::scoped_store_session_id(
            &request.principal_scope,
            &request.session_id,
        );
        let result = hermes_agent::turn_factory::run_unattended_turn_cancellable(
            &self.home,
            "default",
            self.python_root.as_deref(),
            &secrets,
            &roots,
            &store_session_id,
            &prompt,
            "api_server",
            token,
        )
        .await;
        watcher.abort();
        match result {
            Ok(outcome) => {
                let completed = outcome.completed;
                let interrupted = outcome.interrupted;
                let partial = !completed && !interrupted && !outcome.text.is_empty();
                let failed = !completed && !interrupted && !partial;
                let reason = public_exit_reason(&outcome.turn_exit_reason);
                Ok(TurnOutcome {
                    text: outcome.text,
                    usage: TurnUsage::default(),
                    completed,
                    partial,
                    failed,
                    interrupted,
                    turn_exit_reason: (!outcome.turn_exit_reason.trim().is_empty())
                        .then_some(reason.clone()),
                    session_id: Some(request.session_id.clone()),
                    error_message: if completed {
                        None
                    } else if interrupted {
                        Some("turn interrupted".to_owned())
                    } else {
                        Some(format!(
                            "turn did not complete ({})",
                            if reason.is_empty() {
                                "incomplete"
                            } else {
                                reason.as_str()
                            }
                        ))
                    },
                })
            }
            Err(e) => Err(public_starter_error(&e)),
        }
    }
}

/// Build the api_server router when the upstream gate passes, else
/// log the named absence and return `None` (the `/v1/*` routes then
/// 404 on the gateway listener via [`crate::http::gateway_router`]).
/// Default-off when unconfigured; never logs key material.
fn api_server_router(
    home: &std::path::Path,
    python_root: Option<&std::path::Path>,
    env: Arc<hermes_agent::turn_factory::ProcessEnvSnapshot>,
    ticker_refused: bool,
) -> Option<axum::Router> {
    if ticker_refused {
        eprintln!(
            "hermes-agent gateway: api_server platform absent: unattended drivers are \
             disabled (Python-live home diversion refused), so no real turn starter can \
             be wired; /v1/* routes not mounted"
        );
        return None;
    }
    let secrets = hermes_agent::turn_factory::ProfileSecrets::load(env.as_ref(), home, python_root);
    let doc = read_profile_doc(home);
    let gate = match api_server_gate(&doc, &secrets) {
        Ok(gate) => gate,
        Err(reason) => {
            eprintln!(
                "hermes-agent gateway: api_server platform absent: {reason}; /v1/* routes \
                 not mounted (gateway + dashboard unaffected)"
            );
            return None;
        }
    };
    let starter = Arc::new(TurnFactoryApiStarter {
        home: home.to_path_buf(),
        python_root: python_root.map(ToOwned::to_owned),
        env,
    });
    let state =
        hermes_gateway::api_server::ApiServerState::new(starter, &gate.api_key, &gate.model_name)
            .with_version(env!("CARGO_PKG_VERSION"));
    eprintln!(
        "hermes-agent gateway: api_server platform registered: OpenAI-compatible routes \
         (/v1/models, /v1/chat/completions, /v1/runs) mounted on the gateway listener \
         (model {}); named limitation: the unattended turn runner streams no incremental \
         deltas and reports no token usage, so responses complete whole-on-finish with \
         zero usage",
        gate.model_name
    );
    Some(hermes_gateway::api_server::build_router(state))
}

// ---- Wave 11.3: platform boot registration ----------------------------

/// Supervisor poll shim for push-inbox adapters: the Wave 11.3
/// adapters queue inbound messages in an inbox whose `pop` returns
/// `None` whenever empty, which the supervisor reads as "closed".
/// This shim waits (bounded by the supervisor's poll timeout) until
/// a message is queued or the shim is shut down, so a registered
/// webhook adapter stays honestly `running` instead of flipping to
/// `closed` on the first tick. All rich verbs delegate unchanged.
struct InboxPollAdapter {
    inner: Box<dyn hermes_gateway::PlatformAdapter>,
    closed: std::sync::atomic::AtomicBool,
}

#[async_trait]
impl hermes_gateway::PlatformAdapter for InboxPollAdapter {
    fn platform(&self) -> &str {
        self.inner.platform()
    }
    async fn send(
        &self,
        msg: &hermes_gateway::OutboundMessage,
    ) -> Result<hermes_gateway::ReceiptId, hermes_gateway::AdapterError> {
        self.inner.send(msg).await
    }
    async fn next_inbound(&self) -> Option<hermes_gateway::InboundMessage> {
        loop {
            if let Some(msg) = self.inner.next_inbound().await {
                return Some(msg);
            }
            if self.closed.load(std::sync::atomic::Ordering::Relaxed) {
                return None;
            }
            tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        }
    }
    async fn shutdown(&self) {
        self.closed
            .store(true, std::sync::atomic::Ordering::Relaxed);
        self.inner.shutdown().await;
    }
    fn capabilities(&self) -> hermes_gateway::AdapterCapabilities {
        self.inner.capabilities()
    }
    async fn send_media(
        &self,
        msg: &hermes_gateway::MediaMessage,
    ) -> Result<hermes_gateway::ReceiptId, hermes_gateway::AdapterError> {
        self.inner.send_media(msg).await
    }
    async fn send_voice(
        &self,
        msg: &hermes_gateway::MediaMessage,
    ) -> Result<hermes_gateway::ReceiptId, hermes_gateway::AdapterError> {
        self.inner.send_voice(msg).await
    }
    async fn edit_message(
        &self,
        chat_id: &str,
        message_id: &str,
        content: &str,
    ) -> Result<hermes_gateway::ReceiptId, hermes_gateway::AdapterError> {
        self.inner.edit_message(chat_id, message_id, content).await
    }
    async fn delete_message(
        &self,
        chat_id: &str,
        message_id: &str,
    ) -> Result<(), hermes_gateway::AdapterError> {
        self.inner.delete_message(chat_id, message_id).await
    }
    async fn send_typing(&self, chat_id: &str) -> Result<(), hermes_gateway::AdapterError> {
        self.inner.send_typing(chat_id).await
    }
    async fn add_reaction(
        &self,
        chat_id: &str,
        message_id: &str,
        emoji: &str,
    ) -> Result<(), hermes_gateway::AdapterError> {
        self.inner.add_reaction(chat_id, message_id, emoji).await
    }
    async fn remove_reaction(
        &self,
        chat_id: &str,
        message_id: &str,
        emoji: &str,
    ) -> Result<(), hermes_gateway::AdapterError> {
        self.inner.remove_reaction(chat_id, message_id, emoji).await
    }
    async fn get_chat_info(
        &self,
        chat_id: &str,
    ) -> Result<hermes_gateway::ChatInfo, hermes_gateway::AdapterError> {
        self.inner.get_chat_info(chat_id).await
    }
}

/// WhatsApp bridge shim: drains the operator-run Baileys bridge via
/// `poll_once` (the adapter's real inbound path) before checking the
/// inbox, so inbound bridge messages reach the supervisor without a
/// webhook receiver. Poll failures log once per distinct error.
struct WhatsAppBridgeAdapter {
    inner: hermes_platforms::whatsapp::WhatsAppAdapter,
    closed: std::sync::atomic::AtomicBool,
    last_poll_error: std::sync::Mutex<Option<String>>,
}

#[async_trait]
impl hermes_gateway::PlatformAdapter for WhatsAppBridgeAdapter {
    fn platform(&self) -> &str {
        hermes_platforms::whatsapp::PLATFORM
    }
    async fn send(
        &self,
        msg: &hermes_gateway::OutboundMessage,
    ) -> Result<hermes_gateway::ReceiptId, hermes_gateway::AdapterError> {
        hermes_gateway::PlatformAdapter::send(&self.inner, msg).await
    }
    async fn next_inbound(&self) -> Option<hermes_gateway::InboundMessage> {
        loop {
            match self.inner.poll_once().await {
                Ok(_) => {}
                Err(e) => {
                    let text = e.to_string();
                    let mut last = self
                        .last_poll_error
                        .lock()
                        .expect("whatsapp poll error lock");
                    if last.as_deref() != Some(text.as_str()) {
                        eprintln!("hermes-agent gateway: whatsapp bridge poll error: {text}");
                        *last = Some(text);
                    }
                }
            }
            if let Some(msg) = self.inner.next_inbound().await {
                return Some(msg);
            }
            if self.closed.load(std::sync::atomic::Ordering::Relaxed) {
                return None;
            }
            tokio::time::sleep(std::time::Duration::from_millis(500)).await;
        }
    }
    async fn shutdown(&self) {
        self.closed
            .store(true, std::sync::atomic::Ordering::Relaxed);
        hermes_gateway::PlatformAdapter::shutdown(&self.inner).await;
    }
    fn capabilities(&self) -> hermes_gateway::AdapterCapabilities {
        hermes_gateway::PlatformAdapter::capabilities(&self.inner)
    }
    async fn send_media(
        &self,
        msg: &hermes_gateway::MediaMessage,
    ) -> Result<hermes_gateway::ReceiptId, hermes_gateway::AdapterError> {
        hermes_gateway::PlatformAdapter::send_media(&self.inner, msg).await
    }
    async fn send_voice(
        &self,
        msg: &hermes_gateway::MediaMessage,
    ) -> Result<hermes_gateway::ReceiptId, hermes_gateway::AdapterError> {
        hermes_gateway::PlatformAdapter::send_voice(&self.inner, msg).await
    }
    async fn edit_message(
        &self,
        chat_id: &str,
        message_id: &str,
        content: &str,
    ) -> Result<hermes_gateway::ReceiptId, hermes_gateway::AdapterError> {
        hermes_gateway::PlatformAdapter::edit_message(&self.inner, chat_id, message_id, content)
            .await
    }
    async fn delete_message(
        &self,
        chat_id: &str,
        message_id: &str,
    ) -> Result<(), hermes_gateway::AdapterError> {
        hermes_gateway::PlatformAdapter::delete_message(&self.inner, chat_id, message_id).await
    }
    async fn send_typing(&self, chat_id: &str) -> Result<(), hermes_gateway::AdapterError> {
        hermes_gateway::PlatformAdapter::send_typing(&self.inner, chat_id).await
    }
    async fn add_reaction(
        &self,
        chat_id: &str,
        message_id: &str,
        emoji: &str,
    ) -> Result<(), hermes_gateway::AdapterError> {
        hermes_gateway::PlatformAdapter::add_reaction(&self.inner, chat_id, message_id, emoji).await
    }
    async fn remove_reaction(
        &self,
        chat_id: &str,
        message_id: &str,
        emoji: &str,
    ) -> Result<(), hermes_gateway::AdapterError> {
        hermes_gateway::PlatformAdapter::remove_reaction(&self.inner, chat_id, message_id, emoji)
            .await
    }
    async fn get_chat_info(
        &self,
        chat_id: &str,
    ) -> Result<hermes_gateway::ChatInfo, hermes_gateway::AdapterError> {
        hermes_gateway::PlatformAdapter::get_chat_info(&self.inner, chat_id).await
    }
}

/// One production transport for platform boot, or `None` (named in
/// the caller's absent line) when the HTTP client cannot build.
fn platform_transport(
    platform: &str,
) -> Option<Arc<dyn hermes_platforms::transport::HttpTransport>> {
    match hermes_platforms::transport::ReqwestTransport::new() {
        Ok(t) => Some(Arc::new(t)),
        Err(e) => {
            eprintln!(
                "hermes-agent gateway: {platform} platform absent: cannot build HTTP \
                 transport: {e}"
            );
            None
        }
    }
}

fn secret_or_cfg(
    doc: &serde_json::Value,
    cfg_path: &[&str],
    secrets: &hermes_agent::turn_factory::ProfileSecrets,
    env_key: &str,
) -> Option<String> {
    cfg_str(doc, cfg_path).or_else(|| {
        secrets
            .get(env_key)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
    })
}

fn platform_enabled(doc: &serde_json::Value, platform: &str) -> bool {
    cfg_bool(doc, &["platforms", platform, "enabled"]) != Some(false)
}

fn named_refusal_for(platform: &str) -> Option<&'static str> {
    hermes_platforms::pending_platform_registrations()
        .into_iter()
        .find(|r| r.platform == platform)
        .and_then(|r| r.named_refusal)
}

/// Construct the Wave 11.3 platform adapters whose configuration is
/// present in the default profile's `config.yaml`
/// (`platforms.<id>.*`, upstream YAML shape) or profile secrets
/// (upstream env names), for `Supervisor::new`. Missing config =
/// platform absent, named on exactly one boot line per platform —
/// never an error, never silent. Named ingestion limits stay on the
/// registered lines: WhatsApp Cloud and Google Chat inbound arrive
/// by webhook/HTTP callback, which this daemon does not mount in
/// this wave (their inboxes stay empty until a receiver pushes);
/// WhatsApp inbound is real via bridge polling
/// ([`WhatsAppBridgeAdapter`]).
fn register_wave113_platforms(
    home: &std::path::Path,
    python_root: Option<&std::path::Path>,
    env: &hermes_agent::turn_factory::ProcessEnvSnapshot,
) -> Vec<Box<dyn hermes_gateway::PlatformAdapter>> {
    use hermes_platforms::{google_chat, whatsapp, whatsapp_cloud};
    let doc = read_profile_doc(home);
    let secrets = hermes_agent::turn_factory::ProfileSecrets::load(env, home, python_root);
    let mut adapters: Vec<Box<dyn hermes_gateway::PlatformAdapter>> = Vec::new();

    // whatsapp_cloud (Meta Graph API; webhook inbound not mounted here).
    if !platform_enabled(&doc, whatsapp_cloud::PLATFORM) {
        eprintln!(
            "hermes-agent gateway: whatsapp_cloud platform absent: \
             platforms.whatsapp_cloud.enabled is false in config.yaml"
        );
    } else {
        let cfg = whatsapp_cloud::WhatsAppCloudConfig {
            phone_number_id: secret_or_cfg(
                &doc,
                &["platforms", "whatsapp_cloud", "extra", "phone_number_id"],
                &secrets,
                "WHATSAPP_CLOUD_PHONE_NUMBER_ID",
            ),
            access_token: secret_or_cfg(
                &doc,
                &["platforms", "whatsapp_cloud", "extra", "access_token"],
                &secrets,
                "WHATSAPP_CLOUD_ACCESS_TOKEN",
            ),
            app_id: secret_or_cfg(
                &doc,
                &["platforms", "whatsapp_cloud", "extra", "app_id"],
                &secrets,
                "WHATSAPP_CLOUD_APP_ID",
            ),
            app_secret: secret_or_cfg(
                &doc,
                &["platforms", "whatsapp_cloud", "extra", "app_secret"],
                &secrets,
                "WHATSAPP_CLOUD_APP_SECRET",
            ),
            waba_id: secret_or_cfg(
                &doc,
                &["platforms", "whatsapp_cloud", "extra", "waba_id"],
                &secrets,
                "WHATSAPP_CLOUD_WABA_ID",
            ),
            verify_token: secret_or_cfg(
                &doc,
                &["platforms", "whatsapp_cloud", "extra", "verify_token"],
                &secrets,
                "WHATSAPP_CLOUD_VERIFY_TOKEN",
            ),
            api_base: cfg_str(&doc, &["platforms", "whatsapp_cloud", "extra", "api_base"]),
            api_version: cfg_str(
                &doc,
                &["platforms", "whatsapp_cloud", "extra", "api_version"],
            ),
        };
        if cfg.phone_number_id.is_some() && cfg.access_token.is_some() {
            if let Some(transport) = platform_transport(whatsapp_cloud::PLATFORM) {
                adapters.push(Box::new(InboxPollAdapter {
                    inner: Box::new(whatsapp_cloud::WhatsAppCloudAdapter::new(transport, cfg)),
                    closed: std::sync::atomic::AtomicBool::new(false),
                }));
                eprintln!(
                    "hermes-agent gateway: whatsapp_cloud platform registered (Meta Graph \
                     API sender); named limit: inbound Meta webhooks are not mounted on \
                     this listener in this wave, so inbound messages are not received \
                     here{}",
                    named_refusal_for(whatsapp_cloud::PLATFORM)
                        .map(|r| format!("; also: {r}"))
                        .unwrap_or_default()
                );
            }
        } else {
            eprintln!(
                "hermes-agent gateway: whatsapp_cloud platform absent: configure \
                 phone_number_id + access_token (platforms.whatsapp_cloud.extra.* in \
                 config.yaml or WHATSAPP_CLOUD_PHONE_NUMBER_ID / \
                 WHATSAPP_CLOUD_ACCESS_TOKEN in the profile .env)"
            );
        }
    }

    // google_chat (HTTP-callback inbound not mounted here; Pub/Sub
    // pull is the adapter's named refusal).
    if !platform_enabled(&doc, google_chat::PLATFORM) {
        eprintln!(
            "hermes-agent gateway: google_chat platform absent: \
             platforms.google_chat.enabled is false in config.yaml"
        );
    } else {
        let cfg = google_chat::GoogleChatConfig {
            api_base: cfg_str(&doc, &["platforms", "google_chat", "extra", "api_base"]),
            access_token: secret_or_cfg(
                &doc,
                &["platforms", "google_chat", "extra", "access_token"],
                &secrets,
                "GOOGLE_CHAT_ACCESS_TOKEN",
            ),
            project_id: secret_or_cfg(
                &doc,
                &["platforms", "google_chat", "extra", "project_id"],
                &secrets,
                "GOOGLE_CHAT_PROJECT_ID",
            ),
            subscription_name: secret_or_cfg(
                &doc,
                &["platforms", "google_chat", "extra", "subscription_name"],
                &secrets,
                "GOOGLE_CHAT_SUBSCRIPTION_NAME",
            ),
            http_events_url: secret_or_cfg(
                &doc,
                &["platforms", "google_chat", "extra", "http_events_url"],
                &secrets,
                "GOOGLE_CHAT_HTTP_EVENTS_URL",
            ),
            http_events_audience: secret_or_cfg(
                &doc,
                &["platforms", "google_chat", "extra", "http_events_audience"],
                &secrets,
                "GOOGLE_CHAT_HTTP_EVENTS_AUDIENCE",
            ),
            http_events_service_account_email: secret_or_cfg(
                &doc,
                &[
                    "platforms",
                    "google_chat",
                    "extra",
                    "http_events_service_account_email",
                ],
                &secrets,
                "GOOGLE_CHAT_HTTP_EVENTS_SERVICE_ACCOUNT_EMAIL",
            ),
        };
        match cfg.validate_config() {
            Ok(_) if cfg.access_token.is_some() => {
                if let Some(transport) = platform_transport(google_chat::PLATFORM) {
                    adapters.push(Box::new(InboxPollAdapter {
                        inner: Box::new(google_chat::GoogleChatAdapter::new(transport, cfg)),
                        closed: std::sync::atomic::AtomicBool::new(false),
                    }));
                    eprintln!(
                        "hermes-agent gateway: google_chat platform registered (Chat API \
                         sender); named limit: HTTP/Pub/Sub inbound callbacks are not \
                         mounted on this listener in this wave, so inbound messages are \
                         not received here{}",
                        named_refusal_for(google_chat::PLATFORM)
                            .map(|r| format!("; also: {r}"))
                            .unwrap_or_default()
                    );
                }
            }
            Ok(_) => {
                eprintln!(
                    "hermes-agent gateway: google_chat platform absent: no access token \
                     configured (platforms.google_chat.extra.access_token or \
                     GOOGLE_CHAT_ACCESS_TOKEN in the profile .env)"
                );
            }
            Err(e) => {
                eprintln!(
                    "hermes-agent gateway: google_chat platform absent: {e} (configure \
                     GOOGLE_CHAT_PROJECT_ID plus a subscription or HTTP events URL in the \
                     profile .env)"
                );
            }
        }
    }

    // whatsapp (Baileys bridge; inbound real via bridge polling).
    if !platform_enabled(&doc, whatsapp::PLATFORM) {
        eprintln!(
            "hermes-agent gateway: whatsapp platform absent: \
             platforms.whatsapp.enabled is false in config.yaml"
        );
    } else {
        let bridge_port = secret_or_cfg(
            &doc,
            &["platforms", "whatsapp", "extra", "bridge_port"],
            &secrets,
            "WHATSAPP_BRIDGE_PORT",
        )
        .and_then(|v| v.trim().parse::<u16>().ok());
        let bridge_token = secret_or_cfg(
            &doc,
            &["platforms", "whatsapp", "extra", "bridge_token"],
            &secrets,
            "WHATSAPP_BRIDGE_TOKEN",
        )
        .or_else(|| {
            std::fs::read_to_string(home.join(".bridge-token"))
                .ok()
                .map(|t| t.trim().to_owned())
                .filter(|t| !t.is_empty())
        });
        let cfg = whatsapp::WhatsAppConfig {
            bridge_url: secret_or_cfg(
                &doc,
                &["platforms", "whatsapp", "extra", "bridge_url"],
                &secrets,
                "WHATSAPP_BRIDGE_URL",
            ),
            bridge_port,
            bridge_token,
        };
        if (cfg.bridge_url.is_some() || cfg.bridge_port.is_some()) && cfg.bridge_token.is_some() {
            if let Some(transport) = platform_transport(whatsapp::PLATFORM) {
                adapters.push(Box::new(WhatsAppBridgeAdapter {
                    inner: whatsapp::WhatsAppAdapter::new(transport, cfg),
                    closed: std::sync::atomic::AtomicBool::new(false),
                    last_poll_error: std::sync::Mutex::new(None),
                }));
                eprintln!(
                    "hermes-agent gateway: whatsapp platform registered (Baileys bridge \
                     polling every 500ms for inbound){}",
                    named_refusal_for(whatsapp::PLATFORM)
                        .map(|r| format!("; named refusal: {r}"))
                        .unwrap_or_default()
                );
            }
        } else {
            eprintln!(
                "hermes-agent gateway: whatsapp platform absent: configure a bridge \
                 address + token (platforms.whatsapp.extra.bridge_url/bridge_port + \
                 bridge_token, WHATSAPP_BRIDGE_URL/WHATSAPP_BRIDGE_PORT/\
                 WHATSAPP_BRIDGE_TOKEN in the profile .env, or a `.bridge-token` file \
                 beside the profile)"
            );
        }
    }

    adapters
}

/// CLI entry for `hermes-agent gateway`: serve until SIGINT/SIGTERM,
/// printing the drain report like the former standalone binary did.
/// Home and binds resolve from the process environment
/// ([`serve_daemon`]).
pub async fn run_gateway() -> ExitCode {
    run_gateway_with(None, None).await
}

/// [`run_gateway`] with the home and/or binds supplied by the
/// caller instead of resolved from the process environment. The
/// CLI dispatch passes its already-resolved diverted home and
/// `--host`/`--port` dashboard bind this way, so no launch path
/// mutates process env (`set_var` inside a running Tokio runtime
/// is unsound). `None` keeps the env resolution for that input.
pub async fn run_gateway_with(
    home_override: Option<std::path::PathBuf>,
    binds_override: Option<BindConfig>,
) -> ExitCode {
    match serve_daemon_with(home_override, binds_override).await {
        Ok(report) => {
            eprintln!(
                "hermes-agent gateway: stopped received={} completed={} failures={} abandoned={} clean_drain={}",
                report.received,
                report.completed,
                report.handler_failures,
                report.abandoned,
                report.drained_clean
            );
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("hermes-agent gateway: {err}");
            exit_code_for(&err)
        }
    }
}

// ---- I06a: dashboard listener, adopted from systemd when activated --

/// Listener label carried by every dashboard bind/adoption error.
const DASHBOARD_LISTENER: &str = "dashboard";

/// `LISTEN_FDNAMES` entry the systemd socket unit gives the
/// dashboard socket (`FileDescriptorName=dashboard`). Protocol
/// constant shared with the installer's unit generator.
#[cfg(target_os = "linux")]
const DASHBOARD_FD_NAME: &str = "dashboard";

/// First descriptor systemd passes (`SD_LISTEN_FDS_START`,
/// sd_listen_fds(3)). The dashboard is the only one accepted.
#[cfg(target_os = "linux")]
const SD_LISTEN_FDS_START: std::os::fd::RawFd = 3;

/// The dashboard listener: on Linux under systemd socket activation
/// addressed to this process, the inherited descriptor (validated
/// against `expected`); otherwise an ordinary bind of `expected`.
/// Every failure is a [`DaemonError::Bind`] labelled `dashboard`, so
/// a mismatched or malformed activation refuses startup instead of
/// silently binding a second socket.
async fn dashboard_listener(
    expected: std::net::SocketAddr,
) -> crate::DaemonResult<tokio::net::TcpListener> {
    #[cfg(target_os = "linux")]
    {
        let activation = SocketActivation::from_process_env();
        if let Some(listener) = inherited_dashboard_listener(
            &activation,
            std::process::id(),
            expected,
            ListenFdStart::claim,
        )? {
            return tokio::net::TcpListener::from_std(listener)
                .map_err(|source| dashboard_bind_error(expected, source));
        }
    }
    tokio::net::TcpListener::bind(expected)
        .await
        .map_err(|source| dashboard_bind_error(expected, source))
}

fn dashboard_bind_error(addr: std::net::SocketAddr, source: std::io::Error) -> DaemonError {
    DaemonError::Bind {
        addr,
        listener: DASHBOARD_LISTENER.to_owned(),
        source,
    }
}

#[cfg(target_os = "linux")]
fn dashboard_refusal(addr: std::net::SocketAddr, detail: String) -> DaemonError {
    dashboard_bind_error(
        addr,
        std::io::Error::new(std::io::ErrorKind::InvalidInput, detail),
    )
}

/// systemd socket-activation metadata (`LISTEN_PID`, `LISTEN_FDS`,
/// `LISTEN_FDNAMES`), captured raw so validation is pure over
/// injected values in tests. The variables are read, never unset:
/// mutating process env is unsound once the runtime has threads, and
/// children ignore them anyway because `LISTEN_PID` names this
/// process while the adopted descriptor is close-on-exec.
#[cfg(target_os = "linux")]
#[derive(Debug, Default, Clone)]
struct SocketActivation {
    listen_pid: Option<std::ffi::OsString>,
    listen_fds: Option<std::ffi::OsString>,
    listen_fdnames: Option<std::ffi::OsString>,
}

#[cfg(target_os = "linux")]
impl SocketActivation {
    fn from_process_env() -> Self {
        Self {
            listen_pid: std::env::var_os("LISTEN_PID"),
            listen_fds: std::env::var_os("LISTEN_FDS"),
            listen_fdnames: std::env::var_os("LISTEN_FDNAMES"),
        }
    }
}

#[cfg(target_os = "linux")]
fn describe_env(value: Option<&std::ffi::OsStr>) -> String {
    value.map_or_else(|| "unset".to_owned(), |v| format!("{v:?}"))
}

/// Proof that `SD_LISTEN_FDS_START` is open and claimed by this
/// process exactly once. Borrowing it does not take ownership, so a
/// descriptor that fails validation (for example a runtime-owned fd
/// that happens to sit at 3 when the env lies) is never closed;
/// ownership moves into an [`OwnedFd`](std::os::fd::OwnedFd) only
/// after every check passed.
#[cfg(target_os = "linux")]
struct ListenFdStart(());

#[cfg(target_os = "linux")]
impl ListenFdStart {
    fn claim() -> std::io::Result<Self> {
        use std::sync::atomic::{AtomicBool, Ordering};
        static CLAIMED: AtomicBool = AtomicBool::new(false);
        if CLAIMED.swap(true, Ordering::SeqCst) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                format!("descriptor {SD_LISTEN_FDS_START} was already claimed by this process"),
            ));
        }
        // SAFETY: F_GETFD only queries descriptor flags; an integer
        // argument that is not open yields -1/EBADF, no memory access.
        if unsafe { libc::fcntl(SD_LISTEN_FDS_START, libc::F_GETFD) } == -1 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(Self(()))
    }
}

#[cfg(target_os = "linux")]
impl std::os::fd::AsFd for ListenFdStart {
    fn as_fd(&self) -> std::os::fd::BorrowedFd<'_> {
        // SAFETY: `claim` verified the descriptor is open, and the
        // one-shot claim guarantees no other owner closes it while
        // this value (and so the borrow) lives.
        unsafe { std::os::fd::BorrowedFd::borrow_raw(SD_LISTEN_FDS_START) }
    }
}

#[cfg(target_os = "linux")]
impl From<ListenFdStart> for std::os::fd::OwnedFd {
    fn from(_claimed: ListenFdStart) -> Self {
        use std::os::fd::FromRawFd;
        // SAFETY: systemd passed this descriptor to this process
        // (LISTEN_PID matched), `claim` verified it is open, and the
        // claim is one-shot, so it is wrapped in an owner exactly once.
        unsafe { Self::from_raw_fd(SD_LISTEN_FDS_START) }
    }
}

/// `getsockopt(SOL_SOCKET, opt)` for an integer-valued option.
#[cfg(target_os = "linux")]
fn socket_int_option(fd: std::os::fd::BorrowedFd<'_>, opt: libc::c_int) -> std::io::Result<i32> {
    use std::os::fd::AsRawFd;
    let mut value: libc::c_int = 0;
    let mut len = std::mem::size_of::<libc::c_int>() as libc::socklen_t;
    // SAFETY: `fd` is a live borrowed descriptor; `value`/`len` are
    // valid, correctly sized out-pointers for an int option.
    let rc = unsafe {
        libc::getsockopt(
            fd.as_raw_fd(),
            libc::SOL_SOCKET,
            opt,
            (&raw mut value).cast(),
            &raw mut len,
        )
    };
    if rc == -1 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(value)
}

/// Adopt the systemd-passed dashboard socket when activation is
/// addressed to `own_pid`. `Ok(None)` means "not activated for this
/// process" (no `LISTEN_PID`, or another process's) and the caller
/// binds normally; `open_fd` is then never called. Addressed to this
/// process, anything but exactly one descriptor named
/// [`DASHBOARD_FD_NAME`] that is a listening loopback TCP socket at
/// exactly `expected` refuses startup. The returned listener is
/// close-on-exec and nonblocking (ready for Tokio).
#[cfg(target_os = "linux")]
fn inherited_dashboard_listener<F>(
    activation: &SocketActivation,
    own_pid: u32,
    expected: std::net::SocketAddr,
    open_fd: impl FnOnce() -> std::io::Result<F>,
) -> crate::DaemonResult<Option<std::net::TcpListener>>
where
    F: std::os::fd::AsFd + Into<std::os::fd::OwnedFd>,
{
    let Some(pid_raw) = activation.listen_pid.as_deref() else {
        return Ok(None);
    };
    let Some(pid) = pid_raw.to_str().and_then(|v| v.parse::<u32>().ok()) else {
        return Err(dashboard_refusal(
            expected,
            format!(
                "LISTEN_PID={} is not a process id; refusing to guess whether socket activation targets this process",
                describe_env(Some(pid_raw))
            ),
        ));
    };
    if pid != own_pid {
        return Ok(None);
    }
    let fds = activation.listen_fds.as_deref();
    if fds
        .and_then(|v| v.to_str())
        .and_then(|v| v.parse::<u32>().ok())
        != Some(1)
    {
        return Err(dashboard_refusal(
            expected,
            format!(
                "LISTEN_FDS={} for this process; the dashboard adopts exactly one inherited socket",
                describe_env(fds)
            ),
        ));
    }
    let names = activation.listen_fdnames.as_deref();
    if names.and_then(|v| v.to_str()) != Some(DASHBOARD_FD_NAME) {
        return Err(dashboard_refusal(
            expected,
            format!(
                "LISTEN_FDNAMES={} for this process; expected {DASHBOARD_FD_NAME:?}",
                describe_env(names)
            ),
        ));
    }
    let candidate = open_fd().map_err(|source| {
        dashboard_bind_error(
            expected,
            std::io::Error::new(
                source.kind(),
                format!("inherited descriptor {SD_LISTEN_FDS_START} is unusable: {source}"),
            ),
        )
    })?;
    validate_inherited_socket(candidate.as_fd(), expected)?;

    // Every check passed: take ownership exactly once, then make it
    // close-on-exec (children must not inherit the dashboard) and
    // nonblocking (Tokio requires it).
    let owned: std::os::fd::OwnedFd = candidate.into();
    {
        use std::os::fd::AsRawFd;
        let raw = owned.as_raw_fd();
        // SAFETY: `raw` is owned by `owned`, alive for both calls;
        // F_GETFD/F_SETFD only read and set descriptor flags.
        let rc = unsafe {
            let flags = libc::fcntl(raw, libc::F_GETFD);
            if flags == -1 {
                -1
            } else {
                libc::fcntl(raw, libc::F_SETFD, flags | libc::FD_CLOEXEC)
            }
        };
        if rc == -1 {
            return Err(dashboard_bind_error(
                expected,
                std::io::Error::last_os_error(),
            ));
        }
    }
    let listener = std::net::TcpListener::from(owned);
    listener
        .set_nonblocking(true)
        .map_err(|source| dashboard_bind_error(expected, source))?;
    Ok(Some(listener))
}

/// Require a listening TCP/IP stream socket bound to loopback at
/// exactly `expected`, reading the descriptor without owning it.
#[cfg(target_os = "linux")]
fn validate_inherited_socket(
    fd: std::os::fd::BorrowedFd<'_>,
    expected: std::net::SocketAddr,
) -> crate::DaemonResult<()> {
    use std::os::fd::{AsRawFd, FromRawFd};
    let io_err = |source| dashboard_bind_error(expected, source);
    let sock_type = socket_int_option(fd, libc::SO_TYPE).map_err(io_err)?;
    if sock_type != libc::SOCK_STREAM {
        return Err(dashboard_refusal(
            expected,
            format!("inherited descriptor is not a SOCK_STREAM socket (SO_TYPE={sock_type})"),
        ));
    }
    let domain = socket_int_option(fd, libc::SO_DOMAIN).map_err(io_err)?;
    if domain != libc::AF_INET && domain != libc::AF_INET6 {
        return Err(dashboard_refusal(
            expected,
            format!("inherited socket is not TCP/IP (SO_DOMAIN={domain})"),
        ));
    }
    if socket_int_option(fd, libc::SO_ACCEPTCONN).map_err(io_err)? == 0 {
        return Err(dashboard_refusal(
            expected,
            "inherited socket is not listening (SO_ACCEPTCONN=0)".to_owned(),
        ));
    }
    // A non-owning std view reads the bound address through std's
    // own sockaddr parsing; ManuallyDrop keeps it from closing `fd`.
    // SAFETY: `fd` is live for this scope and is a stream socket of
    // an inet family (checked above); the view is never dropped.
    let view =
        std::mem::ManuallyDrop::new(unsafe { std::net::TcpListener::from_raw_fd(fd.as_raw_fd()) });
    let actual = view.local_addr().map_err(io_err)?;
    if !actual.ip().is_loopback() {
        return Err(dashboard_refusal(
            expected,
            format!(
                "inherited socket is bound to non-loopback {actual}; configuration expects {expected}"
            ),
        ));
    }
    if actual != expected {
        return Err(dashboard_refusal(
            expected,
            format!(
                "inherited socket is bound to {actual}, but configuration expects {expected}; refusing startup"
            ),
        ));
    }
    Ok(())
}

/// Start the kanban driver built by `build` and register its nudge
/// queue in `state` (K26e), or — when unattended drivers were refused
/// at startup (`ticker_refused`: the effective home could not be
/// diverted safely) — build nothing and install no sender, so the
/// dashboard's dispatch route answers 503. The driver closes its
/// queue at shutdown, after which `state` reports no sender.
pub(crate) fn spawn_kanban_driver(
    state: &RuntimeState,
    ticker_refused: bool,
    build: impl FnOnce() -> crate::kanban_driver::KanbanDriver,
    shutdown_rx: crate::ShutdownReceiver,
) -> Option<tokio::task::JoinHandle<()>> {
    if ticker_refused {
        return None;
    }
    let (sender, requests) = crate::kanban_driver::dispatch_nudge_channel();
    let task = tokio::spawn(build().run_with_nudges(shutdown_rx, requests));
    state.install_kanban_nudge_sender(sender);
    eprintln!(
        "hermes-agent gateway: kanban dispatcher active: ticks every {}s per profile board (per-profile cap from kanban.max_in_progress_per_profile, default {}; host-wide kanban.max_in_progress enforced across profiles when set, otherwise only the per-profile caps bound dispatch); dashboard dispatch requests run in this driver, one waiting at most",
        crate::kanban_driver::KANBAN_DISPATCH_INTERVAL_SECS,
        crate::kanban_driver::DEFAULT_KANBAN_PER_PROFILE_CAP
    );
    Some(task)
}

// ---- host actions an operator confirmed in a chat ----

/// One action at a time: the first one ends this process.
const OPERATOR_QUEUE: usize = 1;
/// Wait for open dashboard connections before an operator action. A signal
/// needs no limit, because the service manager has its own.
const OPERATOR_HTTP_GRACE: Duration = Duration::from_secs(10);
/// Longest run of the restart command. The service manager's own steps are
/// limited to 90 s each.
const OPERATOR_RESTART_TIMEOUT: Duration = Duration::from_secs(5 * 60);
/// Longest run of the update command, which builds the new version.
const OPERATOR_UPDATE_TIMEOUT: Duration = Duration::from_secs(60 * 60);
const OPERATOR_POLL: Duration = Duration::from_millis(100);

/// The commands of this executable that carry out `action`, each with its
/// longest run. They are fixed: nothing from a chat gets here but the value
/// of `action`. An update ends with a restart of the whole service, so that
/// all of it runs the new version.
fn operator_commands(action: OperatorAction) -> &'static [(&'static [&'static str], Duration)] {
    const RESTART: (&[&str], Duration) = (&["gateway", "restart"], OPERATOR_RESTART_TIMEOUT);
    const UPDATE: (&[&str], Duration) = (&["update", "--background"], OPERATOR_UPDATE_TIMEOUT);
    match action {
        OperatorAction::Restart => &[RESTART],
        OperatorAction::Update => &[UPDATE, RESTART],
    }
}

/// Wait for the first action this host can do and start the shutdown for
/// it. `None` when the daemon is stopped in another way first: that wins.
///
/// `refusal` is asked again here, however the action was checked before: a
/// gateway nothing would start again must not stop itself.
async fn receive_operator_action<F, Answer>(
    mut requested: mpsc::Receiver<OperatorAction>,
    shutdown: watch::Sender<bool>,
    refusal: F,
) -> Option<OperatorAction>
where
    F: Fn(OperatorAction) -> Answer,
    Answer: Future<Output = Option<String>>,
{
    let mut stopping = shutdown.subscribe();
    loop {
        let action = tokio::select! {
            biased;
            _ = stopping.wait_for(|stop| *stop) => return None,
            action = requested.recv() => action?,
        };
        if let Some(why) = refusal(action).await {
            eprintln!("hermes-agent gateway: operator action {action:?} not started: {why}");
            continue;
        }
        if shutdown.send_replace(true) {
            return None;
        }
        eprintln!("hermes-agent gateway: operator action {action:?}: stopping first");
        return Some(action);
    }
}

/// [`host_refusal`] on the worker pool.
async fn operator_refusal(root: std::path::PathBuf, action: OperatorAction) -> Option<String> {
    tokio::task::spawn_blocking(move || host_refusal(&root, action))
        .await
        .unwrap_or_else(|err| Some(format!("the check failed: {err}")))
}

/// The last step of a daemon that stopped for `action`: release the PID
/// lock, then run the commands. An error makes the process exit with a
/// failure, after which the service manager starts the gateway again.
async fn finish_operator_action(
    action: OperatorAction,
    drained_clean: bool,
    pid_lock: PidLock,
    executable: std::io::Result<std::path::PathBuf>,
    home: &Path,
    signalled: watch::Receiver<bool>,
) -> Result<(), DaemonError> {
    drop(pid_lock);
    let done = if !drained_clean {
        Err("running turns did not finish in time, so its command was not run".to_owned())
    } else {
        match executable {
            Ok(executable) => run_operator_action(action, &executable, home, signalled).await,
            Err(err) => Err(format!("this executable cannot be located: {err}")),
        }
    };
    done.map_err(|why| DaemonError::Serve {
        listener: format!("operator action {action:?}"),
        source: std::io::Error::other(why),
    })
}

/// Run the commands of `action` from `executable`, directly and one after
/// the other. `Ok` only when this process is being stopped by a signal,
/// which is what a restart of its service does to it.
///
/// This process waits for them: a service manager that sees it gone kills
/// what is left of the service, the command included.
async fn run_operator_action(
    action: OperatorAction,
    executable: &Path,
    home: &Path,
    mut signalled: watch::Receiver<bool>,
) -> Result<(), String> {
    for (args, limit) in operator_commands(action) {
        if *signalled.borrow() {
            return Ok(());
        }
        let name = args.join(" ");
        let mut command = std::process::Command::new(executable);
        command
            .args(*args)
            .env("HERMES_HOME", home)
            .current_dir(home)
            .stdin(Stdio::null());
        if args.contains(&"update") {
            match update_log(home) {
                Ok((out, err)) => {
                    command.stdout(out).stderr(err);
                }
                Err(err) => eprintln!(
                    "hermes-agent gateway: {name}: its log cannot be opened, so it writes here: {err}"
                ),
            }
        }
        // launchd ends the process group of a job it removes.
        #[cfg(unix)]
        std::os::unix::process::CommandExt::process_group(&mut command, 0);
        eprintln!("hermes-agent gateway: running {name}");
        let mut child = command
            .spawn()
            .map_err(|err| format!("{name} cannot be started: {err}"))?;
        let started = std::time::Instant::now();
        let status = loop {
            if let Some(status) = child
                .try_wait()
                .map_err(|err| format!("{name} cannot be waited for: {err}"))?
            {
                break status;
            }
            if started.elapsed() >= *limit {
                let killed = child.kill().and_then(|()| child.wait());
                return Err(match killed {
                    Ok(_) => format!("{name} did not end within {limit:?} and was stopped"),
                    Err(err) => {
                        format!("{name} did not end within {limit:?} and cannot be stopped: {err}")
                    }
                });
            }
            tokio::select! {
                biased;
                Ok(_) = signalled.wait_for(|stop| *stop) => return Ok(()),
                () = tokio::time::sleep(OPERATOR_POLL) => {}
            }
        };
        if !status.success() {
            return Err(format!("{name} failed ({status})"));
        }
    }
    if *signalled.borrow() {
        return Ok(());
    }
    Err("the restart command ended without restarting this process".to_owned())
}

/// The log of updates, opened to append, for both output streams.
fn update_log(home: &Path) -> std::io::Result<(std::fs::File, std::fs::File)> {
    let logs = home.join("logs");
    std::fs::create_dir_all(&logs)?;
    let log = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(logs.join("hermes-update.log"))?;
    Ok((log.try_clone()?, log))
}

/// Bind both listeners and run the supervisor until shutdown.
/// Home and binds resolve from the process environment.
pub async fn serve_daemon() -> Result<crate::DrainReport, DaemonError> {
    serve_daemon_with(None, None).await
}

/// [`serve_daemon`] with caller-supplied home/binds overrides
/// (see [`run_gateway_with`]); `None` resolves that input from
/// the process environment exactly as [`serve_daemon`] does. The
/// Python-live diversion below still applies to whichever home
/// wins, so an env-resolved `~/.hermes` diverts the same way.
pub async fn serve_daemon_with(
    home_override: Option<std::path::PathBuf>,
    binds_override: Option<BindConfig>,
) -> Result<crate::DrainReport, DaemonError> {
    let resolved_home = match home_override {
        Some(home) => home,
        None => HomeResolver::process()
            .hermes_home()
            .map_err(|source| DaemonError::Io {
                path: std::path::PathBuf::from("<hermes-home>"),
                source: std::io::Error::new(std::io::ErrorKind::NotFound, source.to_string()),
            })?,
    };
    // Python-live diversion BEFORE anything opens a database
    // (the cron ticker opens cron.db/state.db per profile): a
    // home resolving onto `~/.hermes` diverts to `~/.hermes-rs`;
    // ambiguous diversion refuses ticking (serving continues,
    // `scheduler_active` stays false) rather than risking the
    // Python DB. Via the CLI binary the env is usually already
    // diverted, making this a pass-through.
    let (home, python_root, ticker_refused) = match crate::cron_ticker::effective_home(
        &resolved_home,
    ) {
        Ok((home, python_root)) => {
            if let Some(python_root) = &python_root {
                eprintln!(
                    "note: {} is the Python live home; using {} for Rust data (set HERMES_HOME to choose a different root)",
                    python_root.display(),
                    home.display()
                );
            }
            (home, python_root, false)
        }
        Err(error) => {
            eprintln!(
                "hermes-agent gateway: warning: unattended drivers disabled: {error}; scheduled cron jobs will not fire automatically, the kanban dispatcher will not tick, idle goals/loops will not continue, and the curator idle pass will not run"
            );
            (resolved_home, None, true)
        }
    };

    // Binds before ownership: a non-loopback env/config bind is
    // refused here (loopback-only build; neither listener has
    // remote authentication), before the PID lock is taken and
    // before anything binds. `from_env` already rejects
    // non-loopback values while parsing; `validate_loopback` is
    // the startup-boundary check for every resolved address.
    let binds = match binds_override {
        Some(binds) => binds,
        None => BindConfig::from_env()?,
    };
    binds.validate_loopback()?;

    // Ownership: refuse a second instance before binding. The
    // PID record itself publishes only after both binds succeed
    // (below), so `gateway.pid` is a post-bind readiness signal
    // and never names a process that failed to start serving.
    let pid_lock = PidLock::acquire_locked(&home)?;
    // Loud at startup, not on first chat connect: without a valid
    // tui upstream the dashboard chat socket can only 503. The
    // lease default counts (same resolution as the chat socket).
    let tui_ws_raw = crate::config::env_or_troll(crate::dashboard_api_chat::PORT_TUI_WS_ENV);
    if let Some(warning) = tui_ws_startup_warning(tui_ws_raw.as_deref()) {
        eprintln!("{warning}");
    }
    // The cron ticker spawns below alongside the supervisor; when
    // diversion was refused it stays off and the dashboard keeps
    // reporting `scheduler_active: false` (already warned above).
    // Profiles without a configured provider key are skipped per
    // cycle by the ticker's preflight (warned once per profile).
    let state = Arc::new(RuntimeState::new(std::process::id(), home.clone()));
    state.set_python_root(python_root.clone());
    // Process env for transport resolution is captured exactly
    // once, here at daemon startup, and the same snapshot is
    // shared by the cron ticker, kanban driver, goals watcher,
    // and the dashboard trigger path. Per-profile `.env` layering
    // resolves against it in memory; process env is never
    // mutated, so no profile can inherit another profile's keys
    // or endpoint.
    let env_snapshot = Arc::new(hermes_agent::turn_factory::ProcessEnvSnapshot::capture());
    state.set_env_snapshot(env_snapshot.clone());
    let (shutdown_tx, shutdown_rx) = crate::shutdown_pair();
    // Set by a signal only, before the flag above: a daemon that is told
    // to stop does not start itself again.
    let (signal_tx, signalled) = watch::channel(false);
    // Located now: an update replaces the file under a running process.
    let executable = std::env::current_exe();

    let gateway_listener =
        tokio::net::TcpListener::bind(binds.gateway)
            .await
            .map_err(|source| DaemonError::Bind {
                addr: binds.gateway,
                listener: "gateway".to_owned(),
                source,
            })?;
    // Adopted from systemd when socket-activated for this process
    // (I06a), else bound here; either way before PID publication.
    let dashboard_listener = dashboard_listener(binds.dashboard).await?;
    // Both listeners are bound: only now publish the PID record
    // that `gateway start`/`status` poll for readiness.
    pid_lock.publish_record()?;
    eprintln!(
        "hermes-agent gateway: home={} gateway={} dashboard=http://{}/",
        home.display(),
        gateway_listener
            .local_addr()
            .map(|a| a.to_string())
            .unwrap_or_else(|_| binds.gateway.to_string()),
        dashboard_listener
            .local_addr()
            .map(|a| a.to_string())
            .unwrap_or_else(|_| binds.dashboard.to_string()),
    );

    #[cfg(all(target_os = "linux", feature = "systemd"))]
    {
        let _ = crate::systemd::notify_ready();
    }

    // Signal watcher: SIGINT/SIGTERM flip the shared shutdown flag.
    {
        let tx = shutdown_tx.clone();
        tokio::spawn(async move {
            #[cfg(unix)]
            {
                let mut term =
                    tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
                        .expect("SIGTERM handler registration");
                tokio::select! {
                    _ = tokio::signal::ctrl_c() => {}
                    _ = term.recv() => {}
                }
            }
            #[cfg(not(unix))]
            {
                let _ = tokio::signal::ctrl_c().await;
            }
            #[cfg(all(target_os = "linux", feature = "systemd"))]
            {
                let _ = crate::systemd::notify_stopping();
            }
            signal_tx.send_replace(true);
            let _ = tx.send(true);
        });
    }

    // Restarts and updates confirmed in a chat. The chat handler submits
    // them through `operator_actions` (`commands::operator`); no platform
    // here runs chat commands yet, so it has no other holder.
    let (operator_actions, requested) = mpsc::channel::<OperatorAction>(OPERATOR_QUEUE);
    let operator_task = {
        let root = home.clone();
        tokio::spawn(receive_operator_action(
            requested,
            shutdown_tx.clone(),
            move |action| operator_refusal(root.clone(), action),
        ))
    };

    // HTTP servers stop accepting on the same flag the supervisor
    // drains on, so one signal drives the whole shutdown ordering.
    // Wave 11.3: the api_server surface mounts on the gateway
    // listener only behind the upstream config gate (named absence
    // otherwise); db-touching turns additionally require the
    // unattended drivers to be enabled (ticker_refused gate).
    let api_router = api_server_router(
        &home,
        python_root.as_deref(),
        env_snapshot.clone(),
        ticker_refused,
    );
    let mut gw_rx = shutdown_tx.subscribe();
    let gateway_server = axum::serve(
        gateway_listener,
        crate::http::gateway_router_with_api_server(Arc::clone(&state), api_router),
    )
    .with_graceful_shutdown(async move {
        let _ = gw_rx.wait_for(|v| *v).await;
    });
    let mut dash_rx = shutdown_tx.subscribe();
    let dashboard_server = axum::serve(dashboard_listener, dashboard_router(Arc::clone(&state)))
        .with_graceful_shutdown(async move {
            let _ = dash_rx.wait_for(|v| *v).await;
        });

    // Wave 11.3: configured platform adapters register here (one
    // named boot line per platform; absent when unconfigured).
    let platform_adapters =
        register_wave113_platforms(&home, python_root.as_deref(), &env_snapshot);
    let supervisor = Supervisor::new(
        platform_adapters,
        Arc::new(LoggingHandler),
        SupervisorConfig::default(),
    );

    let supervisor_task = tokio::spawn(supervisor.run(Arc::clone(&state), shutdown_rx));
    // Cron ticker: real agent turns per profile on the 60 s
    // cadence. `scheduler_active` flips true only after the task
    // is actually spawned (never when diversion refused ticking).
    let ticker_task = if ticker_refused {
        None
    } else {
        let task = tokio::spawn(
            crate::cron_ticker::CronTicker::production_with_env_snapshot(
                home.clone(),
                python_root.clone(),
                env_snapshot.clone(),
            )
            .run(shutdown_tx.subscribe()),
        );
        state.set_scheduler_active(true);
        eprintln!(
            "hermes-agent gateway: cron ticker active: scheduled jobs run real agent turns every {}s per profile",
            hermes_cron::TICK_INTERVAL_SECS
        );
        Some(task)
    };
    // Kanban dispatcher: real agent-turn workers per profile
    // board on the 60 s cadence, per-board flock +
    // `skipped_locked` skip, per-profile cap from config
    // (default 1, noted per profile by the driver). Same
    // diversion refusal as the cron ticker: never tick the
    // Python-live board.
    // The running driver also serves the dashboard's dispatch
    // nudges (K26e): its queue registers in `state` only here.
    let kanban_task = spawn_kanban_driver(
        &state,
        ticker_refused,
        || {
            crate::kanban_driver::KanbanDriver::production_with_env_snapshot(
                home.clone(),
                python_root.clone(),
                env_snapshot.clone(),
            )
        },
        shutdown_tx.subscribe(),
    );
    // Goals/loop watcher: idle goals and due loops continue via
    // real unattended turns every 5 s. Honest surface gap: this
    // daemon has no synthetic gateway-message injection (no
    // platform routing, busy-session deferral, or status
    // notices) — turns run unattended in the persisted session
    // and verdicts log to stderr.
    let goals_task = if ticker_refused {
        None
    } else {
        let task = tokio::spawn(
            crate::goals_watcher::GoalsWatcher::production_with_env_snapshot(
                home.clone(),
                python_root.clone(),
                env_snapshot.clone(),
            )
            .run(shutdown_tx.subscribe()),
        );
        eprintln!(
            "hermes-agent gateway: goals watcher active: idle goals/loops continue every {}s per profile via real turns; note: no synthetic gateway-message surface in this daemon (continuations run unattended in-session, verdicts log here)",
            crate::goals_watcher::GOALS_WATCHER_INTERVAL_SECS
        );
        Some(task)
    };
    // Curator idle driver: one real skill-maintenance prune pass
    // per profile when the curator gates pass (enabled, not
    // paused, interval due with first-tick seeding, measured
    // idle, cross-process claim free, estop clear), on the
    // hourly upstream housekeeping cadence, followed under the
    // same claim by the optional LLM consolidation fork
    // (`curator.consolidate`) over the shared startup env
    // snapshot. Same diversion refusal as the other drivers.
    let curator_task = if ticker_refused {
        None
    } else {
        let task = tokio::spawn(
            crate::curator_driver::CuratorDriver::production_with_env_snapshot(
                home.clone(),
                python_root.clone(),
                env_snapshot.clone(),
            )
            .run(shutdown_tx.subscribe()),
        );
        eprintln!(
            "hermes-agent gateway: curator driver active: idle skill-maintenance prune pass plus optional LLM consolidation fork every {}s per profile (gates from curator config: interval_hours/min_idle_hours, .curator_state paused + last_run_at)",
            crate::curator_driver::CURATOR_DRIVER_INTERVAL_SECS
        );
        Some(task)
    };
    let mut gateway_task = tokio::spawn(gateway_server.into_future());
    let mut dashboard_task = tokio::spawn(dashboard_server.into_future());

    let report = supervisor_task.await.map_err(|join| DaemonError::Serve {
        listener: "supervisor".to_owned(),
        source: std::io::Error::other(format!("supervisor task ended: {join}")),
    })?;
    // Ends with the shutdown flag, whoever set it.
    let operator_action = operator_task.await.unwrap_or_else(|join| {
        eprintln!("hermes-agent gateway: operator action receiver ended: {join}");
        None
    });
    drop(operator_actions);
    if operator_action.is_some() {
        let servers = [
            ("gateway", &mut gateway_task),
            ("dashboard", &mut dashboard_task),
        ];
        for (name, task) in servers {
            if tokio::time::timeout(OPERATOR_HTTP_GRACE, &mut *task)
                .await
                .is_err()
            {
                eprintln!("hermes-agent gateway: {name}: closing with connections still open");
                task.abort();
            }
        }
    } else {
        let _ = gateway_task.await;
        let _ = dashboard_task.await;
    }
    if let Some(task) = kanban_task {
        // Shutdown already flipped: aborting the driver task
        // bounds the wait, but a dispatch cycle already running
        // on the blocking pool keeps its worker turn on that
        // thread until it returns (its heartbeat guard stops the
        // lease thread however the turn exits); if the process
        // exits first, the claim lease simply expires for a
        // later tick — never fake-settled.
        task.abort();
        let _ = task.await;
    }
    if let Some(task) = goals_task {
        // Abort bounds the wait like the cron ticker; a blocking
        // cycle already running settles through the stores on
        // its own thread (see goals_watcher::run docs).
        task.abort();
    }
    if let Some(task) = curator_task {
        // Abort bounds the wait like the goals watcher; a
        // blocking cycle already running settles on its thread
        // and releases its claim on drop (see
        // curator_driver::run docs).
        task.abort();
    }
    if let Some(mut task) = ticker_task {
        // Shutdown already flipped: the ticker races its cycle
        // against shutdown and drain-settles its own claimed
        // attempts as failed ("daemon shutting down") before
        // exiting. Give it a bounded grace to finish that drain;
        // abort only bounds a pathological hang — any residue is
        // settled by the next startup's expired-claim recovery,
        // never fake-delivered.
        if tokio::time::timeout(std::time::Duration::from_secs(10), &mut task)
            .await
            .is_err()
        {
            task.abort();
            let _ = task.await;
        }
        state.set_scheduler_active(false);
    }

    state.set_gateway_state(crate::state::STATE_STOPPED);
    if let Some(action) = operator_action {
        finish_operator_action(
            action,
            report.drained_clean,
            pid_lock,
            executable,
            &home,
            signalled,
        )
        .await?;
    }
    // Otherwise pid_lock drops here: pid file removed, flock released last.
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn port_registry_failure_is_config_exit_code() {
        let err = DaemonError::PortRegistry {
            key: "PORT_GATEWAY".to_owned(),
            reason: "exit status 17".to_owned(),
        };
        assert_eq!(exit_code_for(&err), ExitCode::from(2));
    }

    /// A receiver that can do every action but those in `refused`.
    fn receiver(
        refused: &'static [OperatorAction],
    ) -> (
        mpsc::Sender<OperatorAction>,
        watch::Sender<bool>,
        tokio::task::JoinHandle<Option<OperatorAction>>,
    ) {
        let (actions, requested) = mpsc::channel(OPERATOR_QUEUE);
        let (shutdown, _) = crate::shutdown_pair();
        let refusal = move |action| {
            let refusal = refused.contains(&action).then(|| "no service".to_owned());
            std::future::ready(refusal)
        };
        let task = tokio::spawn(receive_operator_action(
            requested,
            shutdown.clone(),
            refusal,
        ));
        (actions, shutdown, task)
    }

    #[tokio::test]
    async fn operator_receiver_stops_the_daemon_for_the_first_action() {
        let (actions, shutdown, task) = receiver(&[]);
        actions.send(OperatorAction::Update).await.unwrap();
        assert_eq!(task.await.unwrap(), Some(OperatorAction::Update));
        assert!(*shutdown.borrow());
        assert!(actions.try_send(OperatorAction::Restart).is_err(), "once");
    }

    #[tokio::test]
    async fn operator_receiver_goes_on_serving_after_a_refusal() {
        let (actions, shutdown, task) = receiver(&[OperatorAction::Restart]);
        actions.send(OperatorAction::Restart).await.unwrap();
        // Taken from the queue once there is room for another.
        let room = actions.reserve().await.unwrap();
        assert!(!*shutdown.borrow());
        room.send(OperatorAction::Update);
        assert_eq!(task.await.unwrap(), Some(OperatorAction::Update));
    }

    #[tokio::test]
    async fn operator_receiver_gives_way_to_a_signal() {
        let (actions, shutdown, task) = receiver(&[]);
        shutdown.send_replace(true);
        // Both are there when it looks.
        let _ = actions.try_send(OperatorAction::Restart);
        assert_eq!(task.await.unwrap(), None);
    }

    #[test]
    fn operator_commands_are_fixed() {
        let words = |action| -> Vec<Vec<&str>> {
            let commands = operator_commands(action).iter();
            commands.map(|(args, _)| args.to_vec()).collect()
        };
        let restart = vec!["gateway", "restart"];
        assert_eq!(
            words(OperatorAction::Restart),
            std::slice::from_ref(&restart)
        );
        assert_eq!(
            words(OperatorAction::Update),
            [vec!["update", "--background"], restart]
        );
    }

    /// A home whose "executable" is `sh`, which reads the first argument as
    /// the script to run: `gateway` or `update` in the home. This way no
    /// file that was just written is executed.
    #[cfg(unix)]
    fn scripted(gateway: &str, update: &str) -> (tempfile::TempDir, std::path::PathBuf) {
        let home = tempfile::tempdir().unwrap();
        let record = "echo \"$0 $* $HERMES_HOME\" >> calls\n";
        std::fs::write(home.path().join("gateway"), format!("{record}{gateway}\n")).unwrap();
        std::fs::write(home.path().join("update"), format!("{record}{update}\n")).unwrap();
        (home, std::path::PathBuf::from("/bin/sh"))
    }

    #[cfg(unix)]
    fn calls(home: &Path) -> Vec<String> {
        let text = std::fs::read_to_string(home.join("calls")).unwrap_or_default();
        let here = format!(" {}", home.display());
        text.lines()
            .map(|line| line.strip_suffix(&here).expect("HERMES_HOME").to_owned())
            .collect()
    }

    /// The restart command runs while nothing holds the lock any more, and
    /// the daemon waits for the signal it brings.
    #[cfg(unix)]
    #[tokio::test]
    async fn operator_restart_runs_after_the_lock_is_released() {
        let (home, shell) = scripted("exec sleep 30", "");
        let lock = PidLock::acquire(home.path()).unwrap();
        let (signal, signalled) = watch::channel(false);
        let root = home.path().to_path_buf();
        let finish = tokio::spawn(async move {
            let action = OperatorAction::Restart;
            finish_operator_action(action, true, lock, Ok(shell), &root, signalled).await
        });
        let deadline = std::time::Instant::now() + Duration::from_secs(20);
        while calls(home.path()).is_empty() {
            assert!(std::time::Instant::now() < deadline, "never run");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(!finish.is_finished(), "waits for its command");
        drop(PidLock::acquire(home.path()).expect("the lock is free"));
        signal.send_replace(true);
        finish.await.unwrap().expect("stopped by the restart");
        assert_eq!(calls(home.path()), ["gateway restart"]);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn operator_action_that_fails_is_a_failure_of_the_daemon() {
        let action = OperatorAction::Update;
        let run = async |home: &Path, shell, clean, stop| {
            let lock = PidLock::acquire(home).unwrap();
            let (_signal, signalled) = watch::channel(stop);
            finish_operator_action(action, clean, lock, Ok(shell), home, signalled).await
        };

        // The update fails: the restart is left to the service manager.
        let (home, shell) = scripted("", "echo no compiler; exit 3");
        let err = run(home.path(), shell, true, false).await.unwrap_err();
        assert!(
            err.to_string().contains("update --background failed"),
            "{err}"
        );
        assert_eq!(exit_code_for(&err), ExitCode::from(1));
        assert_eq!(calls(home.path()), ["update --background"]);
        let log = std::fs::read_to_string(home.path().join("logs/hermes-update.log")).unwrap();
        assert_eq!(log, "no compiler\n");

        // Both commands end and this process still runs.
        let (home, shell) = scripted("", "");
        let err = run(home.path(), shell, true, false).await.unwrap_err();
        assert!(err.to_string().contains("without restarting"), "{err}");
        assert_eq!(
            calls(home.path()),
            ["update --background", "gateway restart"]
        );

        // Turns were cut off.
        let (home, shell) = scripted("", "");
        let err = run(home.path(), shell, false, false).await.unwrap_err();
        assert!(err.to_string().contains("did not finish in time"), "{err}");
        assert!(calls(home.path()).is_empty());
        drop(PidLock::acquire(home.path()).expect("the lock is free"));

        // Told to stop in the meantime.
        let (home, shell) = scripted("", "");
        run(home.path(), shell, true, true).await.expect("stopped");
        assert!(calls(home.path()).is_empty());
    }

    #[test]
    fn tui_ws_warning_names_env_and_503_consequence() {
        // Unset, empty, and unparseable all warn (same predicate the
        // /api/ws proxy applies), on exactly one line.
        for raw in [None, Some(""), Some("  "), Some("not a port")] {
            let warning = tui_ws_startup_warning(raw).expect("warning for unset/invalid upstream");
            assert!(warning.contains("PORT_TUI_WS"), "{warning}");
            assert!(warning.contains("/api/ws"), "{warning}");
            assert!(warning.contains("503"), "{warning}");
            assert!(!warning.contains('\n'), "one line: {warning}");
        }
        // Resolvable values (bare port and host:port) stay silent.
        for raw in [Some("10002"), Some("127.0.0.1:10002"), Some("[::1]:0")] {
            assert_eq!(tui_ws_startup_warning(raw), None, "{raw:?}");
        }
    }

    fn empty_env() -> Arc<hermes_agent::turn_factory::ProcessEnvSnapshot> {
        Arc::new(hermes_agent::turn_factory::ProcessEnvSnapshot::from_vars(
            Vec::<(String, String)>::new(),
        ))
    }

    #[test]
    fn starter_errors_are_scrubbed_before_reaching_api_clients() {
        // Hexe #5 M7: turn-factory detail carrying a profile path
        // or a provider credential must never surface verbatim.
        // The fixture carries a real credential-shaped secret
        // (an `sk-` token), so the absence assertions below prove
        // the scrubber removes actual secret material — not
        // merely that a pre-redacted placeholder stays absent.
        let credential = "sk-live-9f8e7d6c5b4a39281706f5e4d3c2b1a09";
        let secret_detail = format!(
            "open failed for /home/testuser/.hermes/profiles/default/state.db: \
             provider rejected credential {credential}"
        );
        let public = public_starter_error(&secret_detail);
        assert!(!public.contains("/home/testuser"), "{public}");
        assert!(!public.contains("state.db"), "{public}");
        assert!(!public.contains(credential), "{public}");
        assert!(!public.contains(&credential[..7]), "{public}");
        assert!(public.contains("not exposed to API clients"), "{public}");
        // The honest unwired refusal passes through by name.
        assert_eq!(
            public_starter_error(hermes_gateway::api_server::UNWIRED_TURN_DETAIL),
            hermes_gateway::api_server::UNWIRED_TURN_DETAIL
        );
        // Exit reasons: codes pass, path-shaped values do not.
        assert_eq!(public_exit_reason("budget_exhausted"), "budget_exhausted");
        assert_eq!(
            public_exit_reason("/home/testuser/.hermes/state.db"),
            "incomplete"
        );
        assert_eq!(public_exit_reason(""), "incomplete");
    }

    #[test]
    fn store_session_keys_are_principal_scoped() {
        let scope_a = "a".repeat(64);
        let scope_b = "b".repeat(64);
        let a1 = hermes_gateway::api_server::scoped_store_session_id(&scope_a, "sess-1");
        let a2 = hermes_gateway::api_server::scoped_store_session_id(&scope_a, "sess-1");
        let b1 = hermes_gateway::api_server::scoped_store_session_id(&scope_b, "sess-1");
        assert_eq!(a1, a2, "owner continuation binds to the same store key");
        assert_ne!(a1, b1, "another principal lands on an isolated store key");
        assert!(a1.starts_with("api-owner:"), "{a1}");
        assert!(!a1.contains(&scope_a), "only a hash prefix is persisted");
    }

    #[test]
    fn api_key_usable_mirrors_upstream_startup_guard() {
        assert!(!api_key_is_usable("short"));
        assert!(!api_key_is_usable("your_0123456789_here"));
        assert!(!api_key_is_usable("sk-0123456789abcdef"));
        assert!(!api_key_is_usable("  "));
        assert!(api_key_is_usable("0123456789abcdef0123"));
    }

    #[test]
    fn api_server_gate_off_without_key_and_on_with_usable_key() {
        let home = tempfile::TempDir::new().expect("temp home");
        let env = empty_env();
        let secrets =
            hermes_agent::turn_factory::ProfileSecrets::load(env.as_ref(), home.path(), None);
        let doc = serde_json::json!({});
        let err = api_server_gate(&doc, &secrets).err().expect("gate off");
        assert!(err.contains("no API key configured"), "{err}");
        // Explicit disable wins even with a usable key.
        std::fs::write(
            home.path().join(".env"),
            "API_SERVER_KEY=0123456789abcdef0123\n",
        )
        .expect("write .env");
        let secrets =
            hermes_agent::turn_factory::ProfileSecrets::load(env.as_ref(), home.path(), None);
        let disabled = serde_json::json!({"platforms": {"api_server": {"enabled": false}}});
        let err = api_server_gate(&disabled, &secrets)
            .err()
            .expect("disabled");
        assert!(err.contains("enabled is false"), "{err}");
        let gate = api_server_gate(&doc, &secrets).expect("gate on");
        assert_eq!(gate.model_name, "hermes-agent");
    }

    #[test]
    fn api_server_router_absent_by_default_and_refused_when_ticker_refused() {
        let home = tempfile::TempDir::new().expect("temp home");
        assert!(
            api_server_router(home.path(), None, empty_env(), false).is_none(),
            "no key configured: router absent"
        );
        std::fs::write(
            home.path().join(".env"),
            "API_SERVER_KEY=0123456789abcdef0123\n",
        )
        .expect("write .env");
        assert!(
            api_server_router(home.path(), None, empty_env(), true).is_none(),
            "ticker refused: router absent even with a key"
        );
        assert!(
            api_server_router(home.path(), None, empty_env(), false).is_some(),
            "usable key: router mounted"
        );
    }

    #[tokio::test]
    async fn api_server_models_endpoint_mounted_and_gated() {
        let home = tempfile::TempDir::new().expect("temp home");
        std::fs::write(
            home.path().join(".env"),
            "API_SERVER_KEY=0123456789abcdef0123\n",
        )
        .expect("write .env");
        let api = api_server_router(home.path(), None, empty_env(), false)
            .expect("router mounted behind gate");
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("ephemeral bind");
        let addr = listener.local_addr().expect("local addr");
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, api).await;
        });
        let client = reqwest::Client::new();
        let base = format!("http://{addr}");
        // No bearer token: named 401, never data.
        let denied = client
            .get(format!("{base}/v1/models"))
            .send()
            .await
            .expect("models without auth");
        assert_eq!(denied.status(), 401);
        // With the configured key: real advertised model list.
        let ok = client
            .get(format!("{base}/v1/models"))
            .bearer_auth("0123456789abcdef0123")
            .send()
            .await
            .expect("models with auth");
        assert_eq!(ok.status(), 200);
        let body: serde_json::Value = ok.json().await.expect("models json");
        assert_eq!(body["data"][0]["id"], "hermes-agent");
        server.abort();
    }

    #[test]
    fn platform_registration_empty_config_boots_clean() {
        let home = tempfile::TempDir::new().expect("temp home");
        let env = empty_env();
        let adapters = register_wave113_platforms(home.path(), None, env.as_ref());
        assert!(adapters.is_empty(), "nothing configured: no adapters");
    }

    #[test]
    fn platform_registration_constructs_configured_adapters() {
        let home = tempfile::TempDir::new().expect("temp home");
        std::fs::write(
            home.path().join(".env"),
            "WHATSAPP_CLOUD_PHONE_NUMBER_ID=1234567890\n\
             WHATSAPP_CLOUD_ACCESS_TOKEN=test-token\n\
             WHATSAPP_BRIDGE_URL=http://127.0.0.1:3000\n\
             WHATSAPP_BRIDGE_TOKEN=bridge-token-test\n",
        )
        .expect("write .env");
        let env = empty_env();
        let adapters = register_wave113_platforms(home.path(), None, env.as_ref());
        let ids: Vec<&str> = adapters
            .iter()
            .map(|a| hermes_gateway::PlatformAdapter::platform(a.as_ref()))
            .collect();
        assert_eq!(ids, ["whatsapp_cloud", "whatsapp"], "{ids:?}");
    }

    // ---- I06a: systemd socket adoption for the dashboard ----------

    /// Metadata systemd would set for a dashboard-only activation of
    /// the process with `pid`.
    #[cfg(target_os = "linux")]
    fn activation(pid: &str, fds: Option<&str>, names: Option<&str>) -> SocketActivation {
        SocketActivation {
            listen_pid: Some(pid.into()),
            listen_fds: fds.map(Into::into),
            listen_fdnames: names.map(Into::into),
        }
    }

    #[cfg(target_os = "linux")]
    fn activation_for_self() -> SocketActivation {
        activation(
            &std::process::id().to_string(),
            Some("1"),
            Some(DASHBOARD_FD_NAME),
        )
    }

    /// Clear `FD_CLOEXEC` and `O_NONBLOCK` so the test proves the
    /// adoption path sets both rather than inheriting std's defaults.
    #[cfg(target_os = "linux")]
    fn strip_cloexec_and_nonblock(fd: &std::os::fd::OwnedFd) {
        use std::os::fd::AsRawFd;
        let raw = fd.as_raw_fd();
        // SAFETY: `raw` is a live descriptor owned by `fd` for the
        // duration of these calls; F_SETFD/F_SETFL only change flags.
        let (fd_rc, fl_rc) = unsafe {
            let flags = libc::fcntl(raw, libc::F_GETFL);
            (
                libc::fcntl(raw, libc::F_SETFD, 0),
                libc::fcntl(raw, libc::F_SETFL, flags & !libc::O_NONBLOCK),
            )
        };
        assert_eq!((fd_rc, fl_rc), (0, 0), "clear descriptor flags");
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn dashboard_listener_inherits_listening_loopback_fd() {
        use std::os::fd::{AsRawFd, OwnedFd};

        let std_listener = std::net::TcpListener::bind("127.0.0.1:0").expect("loopback bind");
        let expected = std_listener.local_addr().expect("local addr");
        // The pre-I06a path binds again: with the inherited socket
        // already holding the configured address that bind fails.
        let rebind = tokio::net::TcpListener::bind(expected).await;
        assert_eq!(
            rebind.expect_err("address held").kind(),
            std::io::ErrorKind::AddrInUse
        );

        let fd = OwnedFd::from(std_listener);
        strip_cloexec_and_nonblock(&fd);
        let adopted = inherited_dashboard_listener(
            &activation_for_self(),
            std::process::id(),
            expected,
            move || Ok(fd),
        )
        .expect("valid inherited socket adopted")
        .expect("activation addressed to this process");

        let raw = adopted.as_raw_fd();
        // SAFETY: `raw` is owned by `adopted`, alive for these reads.
        let (fd_flags, fl_flags) = unsafe {
            (
                libc::fcntl(raw, libc::F_GETFD),
                libc::fcntl(raw, libc::F_GETFL),
            )
        };
        assert_ne!(fd_flags & libc::FD_CLOEXEC, 0, "close-on-exec set");
        assert_ne!(fl_flags & libc::O_NONBLOCK, 0, "nonblocking set");

        let listener = tokio::net::TcpListener::from_std(adopted).expect("tokio listener");
        assert_eq!(listener.local_addr().expect("addr"), expected);
        let client = tokio::spawn(tokio::net::TcpStream::connect(expected));
        let (_conn, peer) = listener.accept().await.expect("accept on adopted socket");
        assert!(peer.ip().is_loopback(), "{peer}");
        client.await.expect("join").expect("client connect");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn dashboard_listener_refuses_wrong_address_or_socket_type() {
        use std::os::fd::OwnedFd;

        // Different local address: both addresses reported.
        let configured = std::net::TcpListener::bind("127.0.0.1:0").expect("configured");
        let expected = configured.local_addr().expect("addr");
        let other = std::net::TcpListener::bind("127.0.0.1:0").expect("other");
        let actual = other.local_addr().expect("addr");
        let err = inherited_dashboard_listener(
            &activation_for_self(),
            std::process::id(),
            expected,
            move || Ok(OwnedFd::from(other)),
        )
        .expect_err("wrong address refused");
        let text = err.to_string();
        assert!(
            matches!(&err, DaemonError::Bind { addr, listener, .. }
                if *addr == expected && listener == "dashboard"),
            "{err:?}"
        );
        assert!(text.contains(&expected.to_string()), "{text}");
        assert!(text.contains(&actual.to_string()), "{text}");

        // UDP socket at the configured address shape: wrong type.
        let udp = std::net::UdpSocket::bind("127.0.0.1:0").expect("udp bind");
        let udp_addr = udp.local_addr().expect("udp addr");
        let err = inherited_dashboard_listener(
            &activation_for_self(),
            std::process::id(),
            udp_addr,
            move || Ok(OwnedFd::from(udp)),
        )
        .expect_err("udp refused");
        assert!(err.to_string().contains("SOCK_STREAM"), "{err}");

        // Connected (non-listening) TCP stream: refused.
        let server = std::net::TcpListener::bind("127.0.0.1:0").expect("server");
        let stream =
            std::net::TcpStream::connect(server.local_addr().expect("addr")).expect("connect");
        let stream_addr = stream.local_addr().expect("stream addr");
        let err = inherited_dashboard_listener(
            &activation_for_self(),
            std::process::id(),
            stream_addr,
            move || Ok(OwnedFd::from(stream)),
        )
        .expect_err("non-listening refused");
        assert!(err.to_string().contains("not listening"), "{err}");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn dashboard_listener_activation_metadata_gates_adoption() {
        let expected: std::net::SocketAddr = "127.0.0.1:9".parse().expect("addr");
        let own = std::process::id();
        let never =
            || -> std::io::Result<std::os::fd::OwnedFd> { panic!("descriptor must not be taken") };

        // No activation env: ordinary bind path (None, fd untouched).
        let none = inherited_dashboard_listener(&SocketActivation::default(), own, expected, never)
            .expect("absent activation is not an error");
        assert!(none.is_none());
        // Activation addressed to another process: ignored.
        let foreign = activation(&(own + 1).to_string(), Some("1"), Some("dashboard"));
        let none = inherited_dashboard_listener(&foreign, own, expected, never)
            .expect("foreign activation is not an error");
        assert!(none.is_none());

        // Addressed to this process but invalid: refuse startup.
        let own_s = own.to_string();
        for (label, meta) in [
            (
                "two fds",
                activation(&own_s, Some("2"), Some("dashboard:gateway")),
            ),
            ("zero fds", activation(&own_s, Some("0"), Some("dashboard"))),
            (
                "garbage count",
                activation(&own_s, Some("one"), Some("dashboard")),
            ),
            ("missing count", activation(&own_s, None, Some("dashboard"))),
            ("wrong name", activation(&own_s, Some("1"), Some("gateway"))),
            ("missing names", activation(&own_s, Some("1"), None)),
            (
                "garbage pid",
                activation("not-a-pid", Some("1"), Some("dashboard")),
            ),
        ] {
            let err = inherited_dashboard_listener(&meta, own, expected, never).expect_err(label);
            assert!(
                matches!(&err, DaemonError::Bind { listener, .. } if listener == "dashboard"),
                "{label}: {err:?}"
            );
            assert!(err.to_string().contains("LISTEN_"), "{label}: {err}");
        }

        // Valid metadata but descriptor 3 unusable: refuse, error kept.
        let closed = || -> std::io::Result<std::os::fd::OwnedFd> {
            Err(std::io::Error::from_raw_os_error(libc::EBADF))
        };
        let err = inherited_dashboard_listener(&activation_for_self(), own, expected, closed)
            .expect_err("closed fd refused");
        assert!(matches!(err, DaemonError::Bind { .. }), "{err:?}");
    }
}
