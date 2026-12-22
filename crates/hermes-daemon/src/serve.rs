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
//! 4. Bind both listeners. Nothing above this line has started a bot or
//!    written to a store, so a refusal leaves no trace.
//! 5. Read the messaging platforms of every profile once
//!    ([`prepare_chats`]), serve the gateway and dashboard routers, and
//!    publish the PID record: the routes answer and a stop is heeded.
//! 6. Only now connect the bots ([`crate::platforms::start_all`]). One
//!    that cannot connect is shown as `degraded` and the rest go on. Each
//!    profile with a bot that came up gets one supervisor over its own
//!    chats ([`open_chats`]); scheduled jobs start once these have taken up
//!    what the previous process left.
//!
//! Shutdown has one order too, whoever asks for it: SIGINT or SIGTERM, an
//! operator in a chat, or a part of the daemon that ended on its own
//! ([`drain_chats`]). Webhooks answer 503 and the bots take nothing more
//! in; no cron message is sent any more; approvals still open are denied;
//! running turns and accepted cron sends end within one common deadline,
//! and what is left is cancelled. Then every bot is closed, once, the HTTP
//! servers are joined and the PID lock is released. Messages that wait
//! stay stored for the next start. A restart or an update that an operator
//! confirmed in a chat takes the same way out, and only after a clean
//! drain and the release of the lock is its command run, from this
//! executable ([`run_operator_action`]).
//!
//! A home whose place is refused (it would open the Python database) is
//! served for the dashboard alone: no bot, no scheduled job, no store.
//!
//! The Wave 11.3 adapters (WhatsApp, WhatsApp Cloud, Google Chat) are not
//! platform factories yet. [`register_wave113_platforms`] builds them for
//! the default profile and [`adopt_legacy`] puts them beside its other
//! bots. The OpenAI-compatible api_server surface is mounted on the gateway
//! listener behind the upstream config gate (see [`api_server_router`]).
//! Both are absent-by-name in the boot log when unconfigured.

use std::collections::{BTreeMap, BTreeSet};
use std::future::IntoFuture;
use std::path::Path;
use std::process::{ExitCode, Stdio};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use async_trait::async_trait;
use hermes_cron::{CronDelivery, CronDeliveryRegistry, WEBHOOK_PLATFORM};
use hermes_gateway::AdapterRegistry;
use hermes_gateway::admission::{PlatformAdmission, parse_allowlist};
use hermes_home::HomeResolver;
use hermes_store::messaging::Mailbox;
use tokio::sync::{mpsc, oneshot, watch};
use tokio::time::Instant;

use crate::chat_access::{DmRule, ReplyMode};
use crate::commands::OperatorAction;
use crate::commands::operator::host_refusal;
use crate::cron_ticker::{ProfileInfo, enumerate_profiles};
use crate::delivery::Outbox;
use crate::messaging::ChatHandler;
use crate::messaging::approvals::Requests;
use crate::platforms::{Binding, Catalog, Factory, PLATFORM_DEGRADED, Seat, close_all, start_all};
use crate::supervisor::{Supervised, watchdog_tick};
use crate::{
    BindConfig, DaemonError, DrainReport, PidLock, RuntimeState, ShutdownReceiver, ShutdownSender,
    Supervisor, SupervisorConfig, dashboard_router,
};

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

/// Whether `platform` is built by a factory in `factories`. A factory
/// registration suppresses the legacy branch below outright: one
/// provider never runs through both boot paths.
fn factory_registered(factories: &[(&str, Factory)], platform: &str) -> bool {
    factories.iter().any(|(key, _)| *key == platform)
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
/// (upstream env names), for [`adopt_legacy`]. Missing config =
/// platform absent, named on exactly one boot line per platform —
/// never an error, never silent. Named ingestion limits stay on the
/// registered lines: WhatsApp Cloud and Google Chat inbound arrive
/// by webhook/HTTP callback, which this daemon does not mount in
/// this wave (their inboxes stay empty until a receiver pushes);
/// WhatsApp inbound is real via bridge polling
/// ([`WhatsAppBridgeAdapter`]).
///
/// `factories` is passed explicitly so legacy tests can pass an
/// empty slice: a platform listed there is built by its factory for
/// every profile (the default included) and its legacy branch here
/// is suppressed, so one provider never runs through both paths.
/// Until a platform is listed, its branch stays available for the
/// default profile exactly as before.
fn register_wave113_platforms(
    home: &std::path::Path,
    python_root: Option<&std::path::Path>,
    env: &hermes_agent::turn_factory::ProcessEnvSnapshot,
    factories: &[(&str, Factory)],
) -> Vec<Box<dyn hermes_gateway::PlatformAdapter>> {
    use hermes_platforms::{google_chat, whatsapp, whatsapp_cloud};
    let doc = read_profile_doc(home);
    let secrets = hermes_agent::turn_factory::ProfileSecrets::load(env, home, python_root);
    let mut adapters: Vec<Box<dyn hermes_gateway::PlatformAdapter>> = Vec::new();

    // whatsapp_cloud (Meta Graph API; webhook inbound not mounted here).
    if factory_registered(factories, whatsapp_cloud::PLATFORM) {
        eprintln!(
            "hermes-agent gateway: whatsapp_cloud platform provided by factory \
             registry; legacy registration suppressed"
        );
    } else if !platform_enabled(&doc, whatsapp_cloud::PLATFORM) {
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
    if factory_registered(factories, google_chat::PLATFORM) {
        eprintln!(
            "hermes-agent gateway: google_chat platform provided by factory \
             registry; legacy registration suppressed"
        );
    } else if !platform_enabled(&doc, google_chat::PLATFORM) {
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
    if factory_registered(factories, whatsapp::PLATFORM) {
        eprintln!(
            "hermes-agent gateway: whatsapp platform provided by factory \
             registry; legacy registration suppressed"
        );
    } else if !platform_enabled(&doc, whatsapp::PLATFORM) {
        eprintln!(
            "hermes-agent gateway: whatsapp platform absent: \
             platforms.whatsapp.enabled is false in config.yaml"
        );
    } else if let Some(transport) = platform_transport(whatsapp::PLATFORM) {
        let secret = |key: &str| secrets.get(key).map(str::to_owned);
        match whatsapp::WhatsAppConfig::from_profile(home, &doc, &secret, transport) {
            Ok(adapter) => {
                adapters.push(Box::new(WhatsAppBridgeAdapter {
                    inner: adapter,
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
            Err(e) => {
                eprintln!("hermes-agent gateway: whatsapp platform absent: {e}");
            }
        }
    }

    adapters
}

/// Account id of a Wave 11.3 adapter in the mailbox. These adapters do not
/// say which account they serve, and the default profile has one of each.
const LEGACY_ACCOUNT: &str = "legacy";

/// Who the operator admitted on the Wave 11.3 platform `platform`, by name:
/// `platforms.<id>.extra.allow_from` (a list or text), otherwise
/// `<ID>_ALLOW_FROM` or `<ID>_ALLOWED_USERS`, and `<ID>_ALLOW_ALL_USERS`.
/// `None` without any of these: a grant for every platform, such as
/// `GATEWAY_ALLOW_ALL_USERS`, opens none of these adapters, which answered
/// nobody before.
fn legacy_admission(
    platform: &str,
    config: &serde_json::Value,
    secrets: &hermes_agent::turn_factory::ProfileSecrets,
) -> Option<PlatformAdmission> {
    let extra = config
        .get("platforms")
        .and_then(|platforms| platforms.get(platform))
        .and_then(|section| section.get("extra"));
    let authored = extra.and_then(|extra| extra.get("allow_from").or(extra.get("allowFrom")));
    let secret = |suffix: &str| {
        let value = secrets.get(&format!("{}_{suffix}", platform.to_uppercase()));
        value.map(str::trim).filter(|value| !value.is_empty())
    };
    let listed = match authored {
        // An empty list in the settings admits nobody, as upstream.
        Some(serde_json::Value::Array(ids)) => ids
            .iter()
            .filter_map(|id| match id {
                serde_json::Value::String(id) => Some(id.trim().to_owned()),
                serde_json::Value::Number(id) => Some(id.to_string()),
                _ => None,
            })
            .filter(|id| !id.is_empty())
            .collect(),
        Some(serde_json::Value::String(ids)) => parse_allowlist(ids),
        Some(serde_json::Value::Number(id)) => [id.to_string()].into(),
        Some(_) => Default::default(),
        None => secret("ALLOW_FROM")
            .or_else(|| secret("ALLOWED_USERS"))
            .map(parse_allowlist)
            .unwrap_or_default(),
    };
    let mut admission = PlatformAdmission::allow_users(listed);
    if platform == hermes_platforms::whatsapp::PLATFORM {
        // Settings name a phone number, the bridge its address.
        let addresses = admission.allowed_users.iter();
        let addresses: Vec<String> = addresses
            .map(|id| hermes_platforms::whatsapp::to_whatsapp_jid(id))
            .collect();
        admission.allowed_users.extend(addresses);
    }
    admission.allow_all_users = secret("ALLOW_ALL_USERS")
        .is_some_and(|on| matches!(on.to_lowercase().as_str(), "1" | "true" | "yes" | "on"));
    (admission.allow_all_users || !admission.allowed_users.is_empty()).then_some(admission)
}

/// Put the Wave 11.3 `adapters` of the default profile beside the bots of
/// its `catalog`, in one registry.
///
/// Each of them is started, polled and can send. It becomes a binding, and
/// so can talk to the agent, only with a grant of its own
/// ([`legacy_admission`]); without one its messages are dropped. Nobody else
/// is ever offered a pairing code.
fn adopt_legacy(
    catalog: &mut Catalog,
    adapters: Vec<Box<dyn hermes_gateway::PlatformAdapter>>,
    env: &hermes_agent::turn_factory::ProcessEnvSnapshot,
) -> Result<(), &'static str> {
    if adapters.is_empty() {
        return Ok(());
    }
    let config = read_profile_doc_checked(&catalog.profile.home)?;
    let secrets = crate::platforms::isolated_secrets(&catalog.profile, env);
    let mut registry = registry_of(catalog.bindings.values().map(|binding| &binding.adapter))?;
    for adapter in adapters {
        let adapter: Arc<dyn hermes_gateway::PlatformAdapter> = Arc::from(adapter);
        let platform = adapter.platform().to_owned();
        registry
            .register_shared(Arc::clone(&adapter))
            .map_err(|_| crate::platforms::ERR_REGISTRY)?;
        let Some(admission) = legacy_admission(&platform, &config, &secrets) else {
            eprintln!(
                "hermes-agent gateway: {platform}: messages are ignored until senders are \
                 admitted by name ({}_ALLOWED_USERS in the profile .env)",
                platform.to_uppercase()
            );
            continue;
        };
        let binding = Binding {
            adapter,
            account: LEGACY_ACCOUNT.to_owned(),
            webhook: None,
            admission,
            home: None,
            require_mention: false,
            group_users: Default::default(),
            dm: DmRule::Ignore,
            reply: ReplyMode::Off,
        };
        catalog.bindings.insert(platform, binding);
    }
    catalog.registry = Arc::new(registry);
    Ok(())
}

fn registry_of<'a>(
    adapters: impl Iterator<Item = &'a Arc<dyn hermes_gateway::PlatformAdapter>>,
) -> Result<AdapterRegistry, &'static str> {
    let mut registry = AdapterRegistry::new();
    for adapter in adapters {
        registry
            .register_shared(Arc::clone(adapter))
            .map_err(|_| crate::platforms::ERR_REGISTRY)?;
    }
    Ok(registry)
}

// ---- cron messages: not before the bot is ready, not after the stop ----

/// Longest wait of a finished cron job for its bot: the bots have
/// [`CONNECT_LIMIT`] to connect and then take up what was left.
const LANE_PATIENCE: Duration = Duration::from_secs(120);

/// Whether a lane sends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Gate {
    /// The bot is connecting, or the mailbox is being recovered.
    Waiting,
    Open,
    /// The bot did not come up.
    Down,
    /// The daemon stops.
    Closed,
}

/// A cron delivery lane under the daemon's control. The scheduler and the
/// dashboard send through the same one, so [`Lane::idle`] covers both.
///
/// A send before the mailbox was recovered would be mistaken by the recovery
/// for one a crash had cut short; one after the stop would race the bot's
/// shutdown.
struct Lane {
    inner: Arc<dyn CronDelivery>,
    /// The gate and how many sends are under way, changed together.
    traffic: watch::Sender<(Gate, usize)>,
}

/// One send under way.
struct Sending<'a>(&'a watch::Sender<(Gate, usize)>);

impl Drop for Sending<'_> {
    fn drop(&mut self) {
        self.0.send_modify(|(_, sending)| *sending -= 1);
    }
}

impl Lane {
    fn new(inner: Arc<dyn CronDelivery>, gate: Gate) -> Arc<Self> {
        let traffic = watch::Sender::new((gate, 0));
        Arc::new(Self { inner, traffic })
    }

    /// Open or take down a lane that waits for its bot.
    fn decide(&self, gate: Gate) {
        self.traffic.send_if_modified(|(now, _)| {
            let waiting = *now == Gate::Waiting;
            if waiting {
                *now = gate;
            }
            waiting
        });
    }

    /// Start no send any more.
    fn close(&self) {
        self.traffic.send_modify(|(now, _)| *now = Gate::Closed);
    }

    fn sending(&self) -> usize {
        self.traffic.borrow().1
    }

    /// Until no send is under way.
    async fn idle(&self) {
        let mut traffic = self.traffic.subscribe();
        // The sender lives as long as `self`.
        let _ = traffic.wait_for(|(_, sending)| *sending == 0).await;
    }
}

#[async_trait]
impl CronDelivery for Lane {
    fn platform(&self) -> &str {
        self.inner.platform()
    }

    async fn deliver(
        &self,
        job: &hermes_cron::Job,
        text: &str,
        attempt_id: &str,
    ) -> Result<String, String> {
        let mut traffic = self.traffic.subscribe();
        let decided = traffic.wait_for(|(gate, _)| *gate != Gate::Waiting);
        // Whatever it is then, the gate is looked at again below.
        let _ = tokio::time::timeout(LANE_PATIENCE, decided).await;
        let mut gate = Gate::Waiting;
        self.traffic.send_if_modified(|(now, sending)| {
            gate = *now;
            *sending += usize::from(gate == Gate::Open);
            gate == Gate::Open
        });
        let refusal = match gate {
            Gate::Open => {
                let _sending = Sending(&self.traffic);
                return self.inner.deliver(job, text, attempt_id).await;
            }
            Gate::Waiting => "is not ready yet",
            Gate::Down => "did not connect when the gateway started",
            Gate::Closed => "is closing because the gateway stops",
        };
        let platform = self.platform();
        Err(format!("the {platform} lane {refusal}; nothing was sent"))
    }
}

// ---- the bots of every profile ----

/// Longest wait for one account to connect at boot.
const CONNECT_LIMIT: Duration = Duration::from_secs(30);

/// The bots of one profile, not started yet.
struct Crew {
    catalog: Catalog,
    seats: Vec<Seat>,
    /// The lane of each chat platform, by platform id.
    lanes: BTreeMap<String, Arc<Lane>>,
}

/// What the messaging settings of all profiles come to.
#[derive(Default)]
struct Chats {
    crews: Vec<Crew>,
    /// The cron lanes of every profile, with and without bots, by home.
    deliveries: BTreeMap<std::path::PathBuf, Arc<CronDeliveryRegistry>>,
    /// Every lane in `deliveries`.
    lanes: Vec<Arc<Lane>>,
    /// The webhooks of the bots that take one.
    webhooks: axum::Router,
}

/// The webhook routers of `catalogs`' bindings, taken out of them:
/// exactly one [`crate::http::Webhook`] per binding that brought a
/// router, at that binding's own literal path. A binding without
/// one (polling, or disabled for webhook) contributes no path at
/// all. Boot merges the result once, on the gateway listener
/// ([`crate::http::gateway_router_with_api_server`]).
fn binding_webhooks(catalogs: &mut [Catalog]) -> Vec<crate::http::Webhook> {
    catalogs
        .iter_mut()
        .flat_map(|catalog| {
            let profile = catalog.profile.name.clone();
            catalog
                .bindings
                .iter_mut()
                .filter_map(move |(id, binding)| {
                    Some(crate::http::Webhook {
                        platform: id.clone(),
                        profile: profile.clone(),
                        router: binding.webhook.take()?,
                    })
                })
        })
        .collect()
}

/// Read the messaging platforms of every profile under `home`, once, and
/// build their bots without starting any. Opens and prepares the mailbox of
/// each profile that has one.
///
/// Settings that contradict each other start no bot in any profile, because
/// one of them may be another's; the rest of the daemon goes on, so that
/// they can be corrected on the dashboard. A mailbox that cannot be opened
/// concerns its own profile only. Either way the bots are shown as
/// `degraded`.
fn prepare_chats(
    home: &Path,
    python_root: Option<&Path>,
    env: &hermes_agent::turn_factory::ProcessEnvSnapshot,
    factories: &[(&str, Factory)],
    state: &RuntimeState,
    closing: ShutdownReceiver,
) -> Chats {
    let profiles = enumerate_profiles(home, python_root);
    let mut chats = Chats::default();
    for profile in &profiles {
        state.mark_served_profile(&profile.home);
        chats.serve_lanes(
            &profile.home,
            &CronDeliveryRegistry::with_default_webhook(),
            &[],
        );
    }
    let collected =
        crate::platforms::collect(profiles.clone(), env, factories).and_then(|mut catalogs| {
            let default = catalogs
                .iter_mut()
                .find(|catalog| catalog.profile.name == hermes_home::DEFAULT_PROFILE);
            if let Some(catalog) = default {
                let legacy = register_wave113_platforms(home, python_root, env, factories);
                adopt_legacy(catalog, legacy, env)?;
            }
            let webhooks = crate::http::webhook_router(binding_webhooks(&mut catalogs), closing)?;
            Ok((catalogs, webhooks))
        });
    let catalogs = match collected {
        Ok((catalogs, webhooks)) => {
            chats.webhooks = webhooks;
            catalogs
        }
        Err(why) => {
            eprintln!(
                "hermes-agent gateway: no messaging platform is started in any profile: {why}"
            );
            show_degraded(&profiles, env, factories, state);
            return chats;
        }
    };
    for catalog in catalogs {
        if catalog.registry.is_empty() {
            continue;
        }
        let seats: Vec<Seat> = catalog
            .registry
            .platforms()
            .iter()
            .filter_map(|platform| catalog.registry.shared(platform))
            .map(|adapter| Seat {
                profile: catalog.profile.name.clone(),
                home: catalog.profile.home.clone(),
                adapter,
            })
            .collect();
        let mailbox = Mailbox::open(&catalog.profile.home)
            .map_err(|error| error.to_string())
            .and_then(|mailbox| {
                crate::platforms::refresh_home_channels(&catalog, &mailbox)?;
                Ok(mailbox)
            });
        match mailbox {
            Ok(mailbox) => {
                let out = Outbox::new(Arc::clone(&catalog.registry), mailbox);
                let registry = crate::chat_cron::registry_for(&catalog, out);
                let platforms: Vec<&str> = catalog.bindings.keys().map(String::as_str).collect();
                let lanes = chats.serve_lanes(&catalog.profile.home, &registry, &platforms);
                chats.crews.push(Crew {
                    catalog,
                    seats,
                    lanes,
                });
            }
            Err(error) => {
                eprintln!(
                    "hermes-agent gateway: profile '{}': its bots are not started, because its \
                     mailbox cannot be used: {error}",
                    catalog.profile.name
                );
                degrade(&seats, state);
            }
        }
    }
    chats
}

impl Chats {
    /// Make the webhook lane and the lanes of `platforms` in `registry` the
    /// ones of the profile at `home`, under the daemon's control. Returns
    /// those of `platforms`, which wait for their bots.
    fn serve_lanes(
        &mut self,
        home: &Path,
        registry: &CronDeliveryRegistry,
        platforms: &[&str],
    ) -> BTreeMap<String, Arc<Lane>> {
        let mut served = CronDeliveryRegistry::new();
        if let Some(webhook) = registry.adapter_for(WEBHOOK_PLATFORM) {
            let lane = Lane::new(webhook, Gate::Open);
            served.register(lane.clone());
            self.lanes.push(lane);
        }
        let mut waiting = BTreeMap::new();
        for platform in platforms {
            if let Some(chat) = registry.adapter_for(platform) {
                let lane = Lane::new(chat, Gate::Waiting);
                served.register(lane.clone());
                self.lanes.push(Arc::clone(&lane));
                waiting.insert((*platform).to_owned(), lane);
            }
        }
        self.deliveries.insert(home.to_path_buf(), Arc::new(served));
        waiting
    }
}

fn degrade(seats: &[Seat], state: &RuntimeState) {
    for seat in seats {
        state.set_profile_platform(&seat.home, seat.adapter.platform(), PLATFORM_DEGRADED);
    }
}

/// Show every platform that a profile enables, or whose settings cannot be
/// read, as configured but not connected.
fn show_degraded(
    profiles: &[ProfileInfo],
    env: &hermes_agent::turn_factory::ProcessEnvSnapshot,
    factories: &[(&str, Factory)],
    state: &RuntimeState,
) {
    for profile in profiles {
        for (platform, factory) in factories {
            let alone =
                crate::platforms::collect(vec![profile.clone()], env, &[(*platform, *factory)]);
            let disabled =
                alone.is_ok_and(|catalogs| catalogs.iter().all(|one| one.bindings.is_empty()));
            if !disabled {
                state.set_profile_platform(&profile.home, platform, PLATFORM_DEGRADED);
            }
        }
    }
}

/// The running chats of one profile.
struct Running {
    profile: String,
    requests: Arc<Requests>,
    /// Opens the profile's cron lanes after the recovery; ends in any case.
    opening: tokio::task::JoinHandle<()>,
    quiesced: oneshot::Receiver<()>,
    supervisor: tokio::task::JoinHandle<DrainReport>,
}

/// What the chats of all profiles have in common.
struct Common {
    state: Arc<RuntimeState>,
    env: Arc<hermes_agent::turn_factory::ProcessEnvSnapshot>,
    shutdown: ShutdownSender,
    actions: mpsc::Sender<OperatorAction>,
    /// When draining ends; set when it begins.
    deadline: Arc<OnceLock<Instant>>,
}

/// Connect the bots of one profile and open its chats. Returns these and the
/// bots that came up, or `None` without any.
async fn start_crew(crew: Crew, common: &Common) -> Option<(Running, Vec<Seat>)> {
    let up = start_all(
        crew.seats.clone(),
        &common.state,
        CONNECT_LIMIT,
        SupervisorConfig::default().adapter_shutdown_timeout,
        &common.shutdown.subscribe(),
    )
    .await;
    let running = open_chats(crew, &up, common).await?;
    Some((running, up))
}

/// Open the chats of one profile over those of its bots that came up, `up`,
/// and supervise them. `None` when there are none, or when the chats cannot
/// be opened: the bots are closed again then, and shown as `degraded`.
///
/// A bot that did not come up is left out, so that messages waiting for it
/// stay stored and are not run only to be lost.
async fn open_chats(crew: Crew, up: &[Seat], common: &Common) -> Option<Running> {
    let Crew {
        mut catalog, lanes, ..
    } = crew;
    let ids: BTreeSet<&str> = up.iter().map(|seat| seat.adapter.platform()).collect();
    for (platform, lane) in &lanes {
        if !ids.contains(platform.as_str()) {
            lane.decide(Gate::Down);
        }
    }
    if up.is_empty() {
        return None;
    }
    let profile = catalog.profile.name.clone();
    let home = catalog.profile.home.clone();
    catalog
        .bindings
        .retain(|platform, _| ids.contains(platform.as_str()));
    let (state, env) = (Arc::clone(&common.state), Arc::clone(&common.env));
    let (shutdown, actions) = (common.shutdown.subscribe(), common.actions.clone());
    let adapters: Vec<_> = up.iter().map(|seat| Arc::clone(&seat.adapter)).collect();
    let bots = adapters.clone();
    let opened = tokio::task::spawn_blocking(move || {
        catalog.registry = Arc::new(registry_of(bots.iter())?);
        ChatHandler::new(Arc::new(catalog), env, state, shutdown, actions)
    });
    let opened = opened
        .await
        .unwrap_or_else(|join| Err(format!("opening them failed: {join}")));
    let chats = match opened {
        Ok(chats) => chats,
        Err(error) => {
            eprintln!("hermes-agent gateway: profile '{profile}': no chats: {error}");
            for lane in lanes.values() {
                lane.decide(Gate::Down);
            }
            let limit = SupervisorConfig::default().adapter_shutdown_timeout;
            close_all(up, &common.state, limit).await;
            degrade(up, &common.state);
            return None;
        }
    };
    let mut config = SupervisorConfig::default();
    if profile != hermes_home::DEFAULT_PROFILE {
        // The notifier serves the boards of the daemon's own profile.
        config.kanban_notify_interval = None;
    }
    let requests = Arc::clone(&chats.requests);
    let (recovered, is_recovered) = oneshot::channel();
    let (quiesced, is_quiesced) = oneshot::channel();
    let link = Supervised {
        home,
        deadline: Arc::clone(&common.deadline),
        recovered,
        quiesced,
    };
    let opening = tokio::spawn(async move {
        if is_recovered.await.is_ok() {
            for lane in lanes.values() {
                lane.decide(Gate::Open);
            }
        }
    });
    let supervisor = Supervisor::shared(adapters, Arc::new(chats), config);
    let run =
        supervisor.run_supervised(Arc::clone(&common.state), common.shutdown.subscribe(), link);
    let ends = StopOnEnd(common.shutdown.clone());
    let supervisor = tokio::spawn(async move {
        let _ends = ends;
        run.await
    });
    Some(Running {
        profile,
        requests,
        opening,
        quiesced: is_quiesced,
        supervisor,
    })
}

/// Stops the daemon when dropped: held by a part it cannot go on without,
/// which may end by an error or a panic.
struct StopOnEnd(ShutdownSender);

impl Drop for StopOnEnd {
    fn drop(&mut self) {
        self.0.send_replace(true);
    }
}

/// The cron ticker, with a stop of its own: it drops what it does when told
/// to stop, which must not happen to a message on its way.
struct Ticker {
    stop: ShutdownSender,
    task: tokio::task::JoinHandle<()>,
}

/// How often approvals are denied while the last turns end: a running turn
/// may ask for another one, which nobody can answer any more.
const REQUEST_SWEEP: Duration = Duration::from_millis(100);

/// Let the chats and the scheduled jobs of a stopping daemon end.
///
/// In this order: every supervisor takes nothing more in; no cron message
/// is started; open approvals are denied; running turns and cron sends end
/// by `deadline`, or are cancelled; the ticker settles its claims. The bots
/// still work when this returns, and nothing uses them any more.
///
/// `Err` names a part that failed, beside the report of all others.
async fn drain_chats(
    mut running: Vec<Running>,
    lanes: &[Arc<Lane>],
    ticker: Option<Ticker>,
    deadline: Instant,
) -> (DrainReport, Result<(), DaemonError>) {
    let bound = SupervisorConfig::default().adapter_shutdown_timeout;
    let intake_over = deadline.min(Instant::now() + bound);
    for chats in &mut running {
        // It is also over when the supervisor is gone.
        let over = tokio::time::timeout_at(intake_over, &mut chats.quiesced).await;
        if over.is_err() {
            let profile = &chats.profile;
            eprintln!("hermes-agent gateway: profile '{profile}': its bots are slow to stop");
        }
    }
    for lane in lanes {
        lane.close();
    }
    let requests: Vec<Arc<Requests>> = running
        .iter()
        .map(|chats| Arc::clone(&chats.requests))
        .collect();
    let deny = async {
        loop {
            for requests in &requests {
                requests.drain();
            }
            tokio::time::sleep(REQUEST_SWEEP).await;
        }
    };
    let turns = async {
        let mut report = DrainReport::default();
        let mut failed = Ok(());
        for chats in running {
            match chats.supervisor.await {
                Ok(part) => report.absorb(&chats.profile, part),
                Err(join) => {
                    report.drained_clean = false;
                    let name = format!("supervisor of profile '{}'", chats.profile);
                    failed = failed.and(Err(ended(name, join)));
                }
            }
            // Over with its supervisor, which holds the other end. The boot
            // may have waited for it already, and then it cannot be again.
            if !chats.opening.is_finished() {
                let _ = chats.opening.await;
            }
        }
        (report, failed)
    };
    let cron = async {
        let idle = futures::future::join_all(lanes.iter().map(|lane| lane.idle()));
        let cut = match tokio::time::timeout_at(deadline, idle).await {
            Ok(_) => 0,
            Err(_elapsed) => lanes.iter().map(|lane| lane.sending()).sum(),
        };
        let mut settled = true;
        if let Some(Ticker { stop, mut task }) = ticker {
            // It settles its own claimed attempts as failed ("daemon
            // shutting down"). Abort only bounds a pathological hang; any
            // residue is settled by the next startup's expired-claim
            // recovery, never fake-delivered.
            stop.send_replace(true);
            match tokio::time::timeout(bound, &mut task).await {
                Ok(joined) => settled = joined.is_ok(),
                Err(_elapsed) => {
                    settled = false;
                    task.abort();
                    let _ = task.await;
                }
            }
        }
        (cut, settled)
    };
    let ((mut report, failed), (cut, settled)) = tokio::select! {
        biased;
        done = async { tokio::join!(turns, cron) } => done,
        () = deny => unreachable!("it never ends"),
    };
    if cut > 0 {
        eprintln!(
            "hermes-agent gateway: {cut} cron message(s) cancelled at the drain deadline; \
             whether they arrived is uncertain"
        );
    }
    if !settled {
        eprintln!("hermes-agent gateway: the cron ticker did not settle its claims in time");
    }
    report.abandoned += cut;
    report.drained_clean &= cut == 0 && settled;
    (report, failed)
}

/// The error for a part of the daemon that panicked.
fn ended(name: String, join: tokio::task::JoinError) -> DaemonError {
    DaemonError::Serve {
        listener: name,
        source: std::io::Error::other(format!("task ended: {join}")),
    }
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
/// Wait for open dashboard connections when no signal asked for the stop. A
/// signal needs no limit, because the service manager has its own.
const HTTP_GRACE: Duration = Duration::from_secs(10);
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
    let binds = match binds_override {
        Some(binds) => binds,
        None => BindConfig::from_env()?,
    };
    // Loud at startup, not on first chat connect: without a valid
    // tui upstream the dashboard chat socket can only 503. The
    // lease default counts (same resolution as the chat socket).
    let tui_ws_raw = crate::config::env_or_troll(crate::dashboard_api_chat::PORT_TUI_WS_ENV);
    let (shutdown, _) = crate::shutdown_pair();
    // Set by a signal only, before the flag above: a daemon that is told
    // to stop does not start itself again.
    let (signal, signalled) = watch::channel(false);
    let watcher = tokio::spawn(watch_signals(shutdown.clone(), signal));
    let host = Host {
        env: Arc::new(hermes_agent::turn_factory::ProcessEnvSnapshot::capture()),
        factories: crate::platforms::FACTORIES,
        shutdown,
        signalled,
        // Located now: an update replaces the file under a running process.
        executable: std::env::current_exe(),
        tui_warning: tui_ws_startup_warning(tui_ws_raw.as_deref()),
        ready: Box::new(|ready| {
            eprintln!(
                "hermes-agent gateway: home={} gateway={} dashboard=http://{}/",
                ready.state.home().display(),
                ready.gateway,
                ready.dashboard,
            );
            #[cfg(all(target_os = "linux", feature = "systemd"))]
            if let Err(err) = crate::systemd::notify_ready() {
                eprintln!("hermes-agent gateway: systemd was not told of readiness: {err}");
            }
        }),
    };
    let served = serve_home(resolved_home, binds, host).await;
    watcher.abort();
    served
}

/// SIGINT or SIGTERM flips `signal`, then the shared shutdown flag.
async fn watch_signals(shutdown: watch::Sender<bool>, signal: watch::Sender<bool>) {
    #[cfg(unix)]
    {
        let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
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
    if let Err(err) = crate::systemd::notify_stopping() {
        eprintln!("hermes-agent gateway: systemd was not told of the stop: {err}");
    }
    signal.send_replace(true);
    shutdown.send_replace(true);
}

/// What [`serve_listening`] takes from the process it runs in.
struct Host {
    /// The process environment, captured exactly once. The cron ticker,
    /// the other drivers, the chats and the dashboard all resolve against
    /// it in memory; process env is never mutated, so no profile can
    /// inherit another profile's keys or endpoint.
    env: Arc<hermes_agent::turn_factory::ProcessEnvSnapshot>,
    /// The messaging platforms a profile may enable.
    factories: &'static [(&'static str, Factory)],
    /// The one flag every part of the daemon stops on.
    shutdown: ShutdownSender,
    /// Set when a signal, and nothing else, asked for the stop.
    signalled: watch::Receiver<bool>,
    /// This executable, for a host action an operator confirmed.
    executable: std::io::Result<std::path::PathBuf>,
    /// Printed once this process owns the home.
    tui_warning: Option<String>,
    /// Called once, when the routes are served and a stop is heeded.
    ready: Box<dyn FnOnce(Ready) + Send>,
}

/// What a daemon that became ready serves.
struct Ready {
    state: Arc<RuntimeState>,
    gateway: std::net::SocketAddr,
    dashboard: std::net::SocketAddr,
}

/// An HTTP server as a task. The daemon stops when it ends on its own.
async fn serve_http(
    name: &'static str,
    server: impl Future<Output = std::io::Result<()>>,
    shutdown: ShutdownSender,
) -> Result<(), DaemonError> {
    let stop = StopOnEnd(shutdown);
    let served = server.await;
    let served = match served {
        Ok(()) if !*stop.0.borrow() => Err(std::io::Error::other("it stopped on its own")),
        served => served,
    };
    served.map_err(|source| DaemonError::Serve {
        listener: name.to_owned(),
        source,
    })
}

/// Wait for a server that stops, closing what is still open after `grace`.
async fn join_http(
    name: &str,
    mut task: tokio::task::JoinHandle<Result<(), DaemonError>>,
    grace: Option<Duration>,
) -> Result<(), DaemonError> {
    let joined = match grace {
        None => (&mut task).await,
        Some(grace) => match tokio::time::timeout(grace, &mut task).await {
            Ok(joined) => joined,
            Err(_elapsed) => {
                eprintln!("hermes-agent gateway: {name}: closing with connections still open");
                task.abort();
                let _ = task.await;
                return Ok(());
            }
        },
    };
    joined.unwrap_or_else(|join| Err(ended(name.to_owned(), join)))
}

/// Tell the service manager that this process lives until it is told to
/// stop, whether or not a profile has a bot. Returns how often it did.
async fn keep_alive(mut stopping: ShutdownReceiver) -> u64 {
    let mut tick = tokio::time::interval(SupervisorConfig::default().tick);
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    let mut ticks = 0;
    loop {
        tokio::select! {
            biased;
            _ = stopping.wait_for(|stop| *stop) => return ticks,
            _ = tick.tick() => {
                ticks += 1;
                watchdog_tick();
            }
        }
    }
}

/// Longest wait, once the bots are connected, for the chats to take up what
/// was left before scheduled jobs start. A chat that takes longer holds back
/// only the messages of its own jobs.
const RECOVERY_GRACE: Duration = Duration::from_secs(5);

/// Where the two HTTP listeners come from.
enum Listen {
    /// Bound here, once this process owns the home.
    Bind(BindConfig),
    /// Already bound, so that a test knows the addresses beforehand.
    #[cfg(test)]
    Bound {
        gateway: tokio::net::TcpListener,
        dashboard: tokio::net::TcpListener,
    },
}

impl Listen {
    /// The addresses the listeners have, or are to be bound to.
    fn addrs(&self) -> Result<BindConfig, DaemonError> {
        match self {
            Self::Bind(binds) => Ok(*binds),
            #[cfg(test)]
            Self::Bound { gateway, dashboard } => {
                let unbound = "0.0.0.0:0".parse().expect("a literal address");
                Ok(BindConfig::with_addrs(
                    bound_addr(gateway, unbound, "gateway")?,
                    bound_addr(dashboard, unbound, DASHBOARD_LISTENER)?,
                ))
            }
        }
    }

    /// The gateway and the dashboard listener.
    async fn open(self) -> Result<(tokio::net::TcpListener, tokio::net::TcpListener), DaemonError> {
        let binds = match self {
            Self::Bind(binds) => binds,
            #[cfg(test)]
            Self::Bound { gateway, dashboard } => return Ok((gateway, dashboard)),
        };
        let gateway = tokio::net::TcpListener::bind(binds.gateway)
            .await
            .map_err(|source| DaemonError::Bind {
                addr: binds.gateway,
                listener: "gateway".to_owned(),
                source,
            })?;
        // Adopted from systemd when socket-activated for this process
        // (I06a), else bound here; either way before PID publication.
        Ok((gateway, dashboard_listener(binds.dashboard).await?))
    }
}

/// The address `listener` really has; `asked` is named in the error.
fn bound_addr(
    listener: &tokio::net::TcpListener,
    asked: std::net::SocketAddr,
    name: &str,
) -> Result<std::net::SocketAddr, DaemonError> {
    listener.local_addr().map_err(|source| DaemonError::Bind {
        addr: asked,
        listener: name.to_owned(),
        source,
    })
}

/// Serve `resolved_home` on `binds` until `host.shutdown` flips.
async fn serve_home(
    resolved_home: std::path::PathBuf,
    binds: BindConfig,
    host: Host,
) -> Result<DrainReport, DaemonError> {
    serve_listening(resolved_home, Listen::Bind(binds), host).await
}

/// Serve `resolved_home` on `listen` until `host.shutdown` flips. The module
/// docs give the order. Production and every test of the whole daemon run
/// this; what differs between them comes in through `listen` and `host`.
async fn serve_listening(
    resolved_home: std::path::PathBuf,
    listen: Listen,
    host: Host,
) -> Result<DrainReport, DaemonError> {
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

    // Before ownership: a non-loopback bind is refused here
    // (loopback-only build; neither listener has remote
    // authentication), before the PID lock is taken and before
    // anything binds. `from_env` already rejects non-loopback
    // values while parsing; this is the startup-boundary check for
    // every resolved address.
    let binds = listen.addrs()?;
    binds.validate_loopback()?;

    // Dashboard auth resolves before ownership: invalid or
    // incomplete configured auth refuses listening here. Basic,
    // provisioned-token, and OAuth auth all activate; the OAuth
    // round trip and renewal ride the D7 exchange.
    let dashboard_auth = crate::dashboard_auth::load_dashboard_auth(&home)?;

    // Ownership: refuse a second instance before binding. The
    // PID record itself publishes only once the routes are served
    // (below), so `gateway.pid` is a readiness signal and never
    // names a process that failed to start serving.
    let pid_lock = PidLock::acquire_locked(&home)?;
    let Host {
        env,
        factories,
        shutdown,
        signalled,
        executable,
        tui_warning,
        ready,
    } = host;
    if let Some(warning) = tui_warning {
        eprintln!("{warning}");
    }
    let state = Arc::new(
        RuntimeState::new(std::process::id(), home.clone()).with_dashboard_auth(dashboard_auth),
    );
    state.set_python_root(python_root.clone());
    state.set_env_snapshot(env.clone());

    let (gateway_listener, dashboard_listener) = listen.open().await?;
    let gateway_addr = bound_addr(&gateway_listener, binds.gateway, "gateway")?;
    let dashboard_addr = bound_addr(&dashboard_listener, binds.dashboard, DASHBOARD_LISTENER)?;

    // The bots of every profile, built but not started. When the
    // diversion was refused there are none and no store is opened.
    let chats = if ticker_refused {
        Chats::default()
    } else {
        let (home, python_root) = (home.clone(), python_root.clone());
        let (env, state) = (Arc::clone(&env), Arc::clone(&state));
        let closing = shutdown.subscribe();
        tokio::task::spawn_blocking(move || {
            prepare_chats(
                &home,
                python_root.as_deref(),
                &env,
                factories,
                &state,
                closing,
            )
        })
        .await
        .map_err(|join| ended("messaging platforms".to_owned(), join))?
    };
    let Chats {
        crews,
        deliveries,
        lanes,
        webhooks,
    } = chats;
    // The ticker gets these same lanes below.
    for (home, registry) in &deliveries {
        state.set_deliveries(home, Arc::clone(registry));
    }

    // HTTP servers stop accepting on the same flag the supervisors
    // drain on, so one signal drives the whole shutdown ordering.
    // The api_server surface mounts on the gateway listener only
    // behind the upstream config gate (named absence otherwise);
    // db-touching turns additionally require the unattended
    // drivers to be enabled (ticker_refused gate).
    let api_router = api_server_router(&home, python_root.as_deref(), env.clone(), ticker_refused);
    let gateway_router =
        crate::http::gateway_router_with_api_server(Arc::clone(&state), api_router).merge(webhooks);
    let until_stopped = || {
        let mut stopping = shutdown.subscribe();
        async move {
            let _ = stopping.wait_for(|stop| *stop).await;
        }
    };
    let gateway_task = tokio::spawn(serve_http(
        "gateway",
        axum::serve(gateway_listener, gateway_router)
            .with_graceful_shutdown(until_stopped())
            .into_future(),
        shutdown.clone(),
    ));
    let dashboard_task = tokio::spawn(serve_http(
        DASHBOARD_LISTENER,
        axum::serve(dashboard_listener, dashboard_router(Arc::clone(&state)))
            .with_graceful_shutdown(until_stopped())
            .into_future(),
        shutdown.clone(),
    ));
    // Restarts and updates confirmed in a chat. The chats submit
    // them through `operator_actions` (`commands::operator`), after
    // the answer to the operator is in the ledger.
    let (operator_actions, requested) = mpsc::channel::<OperatorAction>(OPERATOR_QUEUE);
    let operator_task = {
        let root = home.clone();
        tokio::spawn(receive_operator_action(
            requested,
            shutdown.clone(),
            move |action| operator_refusal(root.clone(), action),
        ))
    };

    // The routes are served and a stop is heeded: only now publish
    // the PID record that `gateway start`/`status` poll for
    // readiness. No bot has connected yet, so a refusal here has
    // none to close.
    if let Err(refused) = pid_lock.publish_record() {
        shutdown.send_replace(true);
        for (name, task) in [
            ("gateway", gateway_task),
            (DASHBOARD_LISTENER, dashboard_task),
        ] {
            if let Err(err) = join_http(name, task, Some(HTTP_GRACE)).await {
                eprintln!("hermes-agent gateway: {err}");
            }
        }
        drop(operator_actions);
        if let Err(join) = operator_task.await {
            eprintln!("hermes-agent gateway: operator action receiver ended: {join}");
        }
        return Err(refused);
    }
    ready(Ready {
        state: Arc::clone(&state),
        gateway: gateway_addr,
        dashboard: dashboard_addr,
    });
    let alive = tokio::spawn(keep_alive(shutdown.subscribe()));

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
                env.clone(),
            )
        },
        shutdown.subscribe(),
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
                env.clone(),
            )
            .run(shutdown.subscribe()),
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
                env.clone(),
            )
            .run(shutdown.subscribe()),
        );
        eprintln!(
            "hermes-agent gateway: curator driver active: idle skill-maintenance prune pass plus optional LLM consolidation fork every {}s per profile (gates from curator config: interval_hours/min_idle_hours, .curator_state paused + last_run_at)",
            crate::curator_driver::CURATOR_DRIVER_INTERVAL_SECS
        );
        Some(task)
    };

    // Connect the bots and open the chats of every profile, each on its
    // own: an account that takes long holds up no other profile. A stop
    // meanwhile is heeded.
    let limits = SupervisorConfig::default();
    let mut stopping = shutdown.subscribe();
    let deadline = Arc::new(OnceLock::new());
    let common = Common {
        state: Arc::clone(&state),
        env: env.clone(),
        shutdown: shutdown.clone(),
        actions: operator_actions,
        deadline: Arc::clone(&deadline),
    };
    let opened = crews.into_iter().map(|crew| start_crew(crew, &common));
    let opened = futures::future::join_all(opened).await;
    // Only the chats may ask for a host action.
    drop(common);
    // `bots` are those that came up and have to be closed.
    let (mut running, bots): (Vec<_>, Vec<_>) = opened.into_iter().flatten().unzip();
    let bots: Vec<Seat> = bots.into_iter().flatten().collect();
    if !*stopping.borrow() {
        state.set_gateway_state(crate::state::STATE_RUNNING);
    }

    // Cron ticker: real agent turns per profile on the 60 s
    // cadence, started when the chats have taken up what was left.
    // `scheduler_active` flips true only after the task is actually
    // spawned (never when diversion refused ticking). Profiles
    // without a configured provider key are skipped per cycle by the
    // ticker's preflight (warned once per profile).
    let taken_up = futures::future::join_all(running.iter_mut().map(|chats| &mut chats.opening));
    tokio::select! {
        biased;
        _ = stopping.wait_for(|stop| *stop) => {}
        _ = tokio::time::timeout(RECOVERY_GRACE, taken_up) => {}
    }
    let ticker = if ticker_refused || *stopping.borrow() {
        None
    } else {
        let (stop, stopped) = crate::shutdown_pair();
        let ticker = crate::cron_ticker::CronTicker::production_with_env_snapshot(
            home.clone(),
            python_root.clone(),
            env.clone(),
        )
        .with_profile_registries(deliveries);
        let task = tokio::spawn(ticker.run(stopped));
        state.set_scheduler_active(true);
        eprintln!(
            "hermes-agent gateway: cron ticker active: scheduled jobs run real agent turns every {}s per profile",
            hermes_cron::TICK_INTERVAL_SECS
        );
        Some(Ticker { stop, task })
    };

    // ---- Until a signal, an operator or a part that ended.
    let _ = stopping.wait_for(|stop| *stop).await;
    // At once: the dashboard starts no cron run from here on.
    state.set_gateway_state(crate::state::STATE_DRAINING);
    let deadline = *deadline.get_or_init(|| Instant::now() + limits.drain_deadline);
    let (mut report, drained) = drain_chats(running, &lanes, ticker, deadline).await;
    state.set_scheduler_active(false);
    // Nothing sends any more.
    close_all(&bots, &state, limits.adapter_shutdown_timeout).await;
    let alive = match alive.await {
        Ok(ticks) => {
            report.ticks += ticks;
            Ok(())
        }
        Err(join) => Err(ended("watchdog".to_owned(), join)),
    };
    // Ends with the shutdown flag, whoever set it.
    let operator_action = operator_task.await.unwrap_or_else(|join| {
        eprintln!("hermes-agent gateway: operator action receiver ended: {join}");
        None
    });
    let grace = (!*signalled.borrow()).then_some(HTTP_GRACE);
    let (gateway, dashboard) = tokio::join!(
        join_http("gateway", gateway_task, grace),
        join_http(DASHBOARD_LISTENER, dashboard_task, grace),
    );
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
    drained.and(gateway).and(dashboard).and(alive)?;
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
        let adapters = register_wave113_platforms(home.path(), None, env.as_ref(), &[]);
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
        let adapters = register_wave113_platforms(home.path(), None, env.as_ref(), &[]);
        let ids: Vec<&str> = adapters
            .iter()
            .map(|a| hermes_gateway::PlatformAdapter::platform(a.as_ref()))
            .collect();
        assert_eq!(ids, ["whatsapp_cloud", "whatsapp"], "{ids:?}");
    }

    /// A factory that builds nothing: its registration alone must
    /// suppress the legacy branch for that platform.
    fn absent_factory(_boot: &crate::platforms::Boot<'_>) -> Result<Option<Binding>, &'static str> {
        Ok(None)
    }

    #[test]
    fn factory_registration_suppresses_legacy_branch() {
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
        let ids_of = |factories: &[(&str, Factory)]| {
            register_wave113_platforms(home.path(), None, env.as_ref(), factories)
                .iter()
                .map(|a| hermes_gateway::PlatformAdapter::platform(a.as_ref()).to_owned())
                .collect::<Vec<String>>()
        };
        // Unlisted: both legacy branches still build (default profile).
        assert_eq!(ids_of(&[]), ["whatsapp_cloud", "whatsapp"]);
        // Listed in FACTORIES: the legacy branch never runs for it.
        assert_eq!(
            ids_of(&[("whatsapp_cloud", absent_factory as Factory)]),
            ["whatsapp"],
            "factory-registered platform is not built twice"
        );
        assert!(
            ids_of(&[
                ("whatsapp_cloud", absent_factory as Factory),
                ("whatsapp", absent_factory as Factory),
                ("google_chat", absent_factory as Factory),
            ])
            .is_empty(),
            "every listed platform is suppressed"
        );
    }

    #[tokio::test]
    async fn binding_without_webhook_adds_no_path() {
        struct Quiet(&'static str);

        #[async_trait]
        impl hermes_gateway::PlatformAdapter for Quiet {
            fn platform(&self) -> &str {
                self.0
            }
            async fn send(
                &self,
                _msg: &hermes_gateway::OutboundMessage,
            ) -> Result<hermes_gateway::ReceiptId, hermes_gateway::AdapterError> {
                Ok("receipt".to_owned())
            }
            async fn next_inbound(&self) -> Option<hermes_gateway::InboundMessage> {
                None
            }
        }

        fn binding(platform: &'static str, webhook: Option<axum::Router>) -> Binding {
            Binding {
                adapter: Arc::new(Quiet(platform)),
                account: "acct".to_owned(),
                webhook,
                admission: PlatformAdmission::default(),
                home: None,
                require_mention: false,
                group_users: Default::default(),
                dm: DmRule::Ignore,
                reply: ReplyMode::Off,
            }
        }

        let hooked = axum::Router::new().route(
            "/webhooks/telegram/default",
            axum::routing::post(|| async { "hooked" }),
        );
        let mut catalogs = vec![Catalog {
            profile: ProfileInfo {
                name: "default".to_owned(),
                home: std::path::PathBuf::from("."),
                root: std::path::PathBuf::from("."),
                python_root: None,
            },
            registry: Arc::new(AdapterRegistry::new()),
            bindings: BTreeMap::from([
                ("telegram".to_owned(), binding("telegram", Some(hooked))),
                ("whatsapp_cloud".to_owned(), binding("whatsapp_cloud", None)),
            ]),
        }];

        let hooks = binding_webhooks(&mut catalogs);
        assert_eq!(hooks.len(), 1, "only the hooked binding brings a path");
        assert_eq!(hooks[0].platform, "telegram");

        let (_stop, closing) = crate::shutdown_pair();
        let routes = crate::http::webhook_router(hooks, closing).expect("one literal route");
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("ephemeral bind");
        let addr = listener.local_addr().expect("local addr");
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, routes).await;
        });
        let client = reqwest::Client::new();
        let base = format!("http://{addr}");

        let absent = client
            .post(format!("{base}/webhooks/whatsapp_cloud/default"))
            .send()
            .await
            .expect("unhooked path answered");
        assert_eq!(
            absent.status(),
            404,
            "a binding without a webhook adds no path"
        );

        let present = client
            .post(format!("{base}/webhooks/telegram/default"))
            .send()
            .await
            .expect("hooked path answered");
        assert_eq!(present.status(), 200);
        assert_eq!(present.text().await.expect("hooked body"), "hooked");
        server.abort();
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

#[cfg(test)]
mod messaging_e2e;
#[cfg(test)]
mod messaging_fixture;

/// The whole daemon on a temporary home: loopback listeners, a scripted
/// model and fake bots behind the factory seam.
#[cfg(test)]
mod boot_tests {
    use std::collections::{BTreeMap, HashMap};
    use std::net::SocketAddr;
    use std::path::PathBuf;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use axum::response::IntoResponse;
    use hermes_agent::turn_factory::ProcessEnvSnapshot;
    use hermes_cron::CronStore;
    use hermes_gateway::admission::PlatformAdmission;
    use hermes_gateway::{
        AdapterError, Event, InboundMessage, Kind, OutboundMessage, PlatformAdapter, ReceiptId,
        Route,
    };
    use hermes_store::messaging::Mailbox;
    use serde_json::{Value, json};
    use tokio::sync::{Notify, oneshot};

    use super::*;
    use crate::chat_access::{DmRule, ReplyMode};
    use crate::platforms::{Binding, Boot};

    const PLATFORM: &str = "telegram";
    const USER: &str = "71";
    const API_KEY: &str = "0123456789abcdef0123";
    /// Longest a test waits for something that must happen.
    const PATIENCE: Duration = Duration::from_secs(60);

    // ------------------------------------------------------------- model

    /// Answers every request with `re: <the last user text>`, or with the
    /// report when a scheduled job asks.
    async fn answer(body: String) -> axum::response::Response {
        let request: Value = serde_json::from_str(&body).unwrap();
        let rows = request["messages"].as_array().unwrap();
        let asked = rows.iter().rfind(|row| row["role"] == "user").unwrap();
        let asked = asked["content"].as_str().unwrap_or_default();
        let text = if asked.contains("write the report") {
            "the daily report".to_owned()
        } else {
            format!("re: {asked}")
        };
        if request["stream"] != true {
            let message = json!({"role": "assistant", "content": text});
            let body = json!({"choices": [{"message": message, "finish_reason": "stop"}]});
            return axum::Json(body).into_response();
        }
        let delta = json!({"choices": [{"delta": {"content": text}}]});
        let finish = json!({"choices": [{"delta": {}, "finish_reason": "stop"}]});
        let body = format!("data: {delta}\n\ndata: {finish}\n\ndata: [DONE]\n\n");
        let header = [(axum::http::header::CONTENT_TYPE, "text/event-stream")];
        (header, body).into_response()
    }

    async fn model() -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}/v1", listener.local_addr().unwrap());
        let app = axum::Router::new().fallback(answer);
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        base
    }

    // -------------------------------------------------------------- bots

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Start {
        Connects,
        Refused,
        Hangs,
        Panics,
    }

    /// One bot account. Everything that happens to it is in `log`.
    struct Bot {
        account: &'static str,
        start: Start,
        /// Comes with an authenticated webhook route.
        hooked: bool,
        feed: mpsc::UnboundedSender<Event>,
        inbox: tokio::sync::Mutex<mpsc::UnboundedReceiver<Event>>,
        acks: Mutex<HashMap<String, oneshot::Sender<bool>>>,
        log: Mutex<Vec<String>>,
        /// Sends are announced in the log and wait for `release`.
        hold: AtomicBool,
        release: Notify,
        built: AtomicUsize,
        /// Looked at when the adapter is shut down.
        at_shutdown: Mutex<Option<Box<dyn Fn() -> String + Send>>>,
    }

    /// The bots of every running test, by profile home: a factory is a plain
    /// function and finds its bot here.
    static BOTS: Mutex<BTreeMap<PathBuf, Arc<Bot>>> = Mutex::new(BTreeMap::new());

    fn bot_of(home: &Path) -> Option<Arc<Bot>> {
        let home = home.canonicalize().ok()?;
        BOTS.lock().unwrap().get(&home).cloned()
    }

    fn fake_telegram(boot: &Boot<'_>) -> Result<Option<Binding>, &'static str> {
        let Some(bot) = bot_of(&boot.profile.home) else {
            return Ok(None);
        };
        bot.built.fetch_add(1, Ordering::SeqCst);
        let path = format!("/webhooks/{PLATFORM}/{}", boot.profile.name);
        let webhook = bot.hooked.then(|| {
            axum::Router::new()
                .route(&path, axum::routing::post(hook))
                .fallback(|| async { "a catch-all of the platform" })
                .with_state(Arc::clone(&bot))
        });
        Ok(Some(Binding {
            account: bot.account.to_owned(),
            adapter: bot,
            webhook,
            admission: PlatformAdmission::allow_users([USER]),
            home: None,
            require_mention: false,
            group_users: Default::default(),
            dm: DmRule::Ignore,
            reply: ReplyMode::Off,
        }))
    }

    const BOOT_FACTORIES: &[(&str, Factory)] = &[(PLATFORM, fake_telegram)];

    /// A webhook delivery: acknowledged once the event is settled.
    async fn hook(
        axum::extract::State(bot): axum::extract::State<Arc<Bot>>,
        id: String,
    ) -> axum::http::StatusCode {
        let (ack, acked) = oneshot::channel();
        bot.acks.lock().unwrap().insert(id.clone(), ack);
        bot.feed.send(dm(&id, "by webhook")).unwrap();
        match acked.await {
            Ok(true) => axum::http::StatusCode::OK,
            _ => axum::http::StatusCode::SERVICE_UNAVAILABLE,
        }
    }

    impl Bot {
        fn new(account: &'static str, start: Start, hooked: bool) -> Arc<Self> {
            let (feed, inbox) = mpsc::unbounded_channel();
            Arc::new(Self {
                account,
                start,
                hooked,
                feed,
                inbox: tokio::sync::Mutex::new(inbox),
                acks: Mutex::default(),
                log: Mutex::default(),
                hold: AtomicBool::new(false),
                release: Notify::new(),
                built: AtomicUsize::new(0),
                at_shutdown: Mutex::default(),
            })
        }

        fn note(&self, entry: impl Into<String>) {
            self.log.lock().unwrap().push(entry.into());
        }

        fn log(&self) -> Vec<String> {
            self.log.lock().unwrap().clone()
        }

        fn count(&self, entry: &str) -> usize {
            self.log().iter().filter(|seen| *seen == entry).count()
        }

        fn position(&self, entry: &str) -> usize {
            let log = self.log();
            let at = log.iter().position(|seen| seen == entry);
            at.unwrap_or_else(|| panic!("no {entry:?} in {log:?}"))
        }
    }

    #[async_trait]
    impl PlatformAdapter for Bot {
        fn platform(&self) -> &str {
            PLATFORM
        }
        async fn start(&self) -> Result<(), AdapterError> {
            self.note("start");
            match self.start {
                Start::Connects => Ok(()),
                Start::Refused => Err(AdapterError::Unavailable("secret provider text".into())),
                Start::Hangs => std::future::pending().await,
                Start::Panics => panic!("start boom"),
            }
        }
        async fn send(&self, msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
            self.note(format!("sending {}", msg.text));
            if self.hold.load(Ordering::SeqCst) {
                self.release.notified().await;
            }
            self.note(format!("receipt {}", msg.text));
            Ok(format!("{}-{}", self.account, self.log().len()))
        }
        async fn send_to(
            &self,
            _route: &Route,
            msg: &OutboundMessage,
        ) -> Result<ReceiptId, AdapterError> {
            self.send(msg).await
        }
        fn parse_target(&self, target: &str) -> Result<Route, AdapterError> {
            Ok(Route {
                chat: target.to_owned(),
                kind: Kind::Dm,
                thread: None,
                scope: None,
            })
        }
        async fn next_inbound(&self) -> Option<InboundMessage> {
            None
        }
        async fn next_event(&self) -> Option<Event> {
            self.inbox.lock().await.recv().await
        }
        async fn settled(&self, event_id: &str, accepted: bool) {
            self.note(format!("settled {event_id} {accepted}"));
            if let Some(ack) = self.acks.lock().unwrap().remove(event_id) {
                let _ = ack.send(accepted);
            }
        }
        async fn quiesce(&self) -> Result<(), AdapterError> {
            self.note("quiesce");
            Ok(())
        }
        async fn shutdown(&self) {
            if let Some(look) = &*self.at_shutdown.lock().unwrap() {
                self.note(look());
            }
            self.note("shutdown");
        }
    }

    /// A direct message of [`USER`] in chat A.
    fn dm(id: &str, text: &str) -> Event {
        let mut event = Event::legacy(InboundMessage {
            platform: PLATFORM.to_owned(),
            chat_id: "A".to_owned(),
            user_id: USER.to_owned(),
            text: text.to_owned(),
            message_id: Some(id.to_owned()),
            timestamp: 1_000.0,
        });
        event.route.kind = Kind::Dm;
        event
    }

    // ------------------------------------------------------------ daemon

    /// A daemon root whose profiles share one model server.
    struct Root {
        dir: tempfile::TempDir,
        model: String,
    }

    impl Drop for Root {
        fn drop(&mut self) {
            let Ok(root) = self.dir.path().canonicalize() else {
                return;
            };
            let mut bots = BOTS.lock().unwrap_or_else(|lock| lock.into_inner());
            bots.retain(|home, _| !home.starts_with(&root));
        }
    }

    impl Root {
        async fn new() -> Self {
            Self {
                dir: tempfile::tempdir().unwrap(),
                model: model().await,
            }
        }

        fn home(&self, profile: &str) -> PathBuf {
            match profile {
                "default" => self.dir.path().join("root"),
                _ => self.dir.path().join("root").join("profiles").join(profile),
            }
        }

        /// Create `profile` with working model credentials and `more` in
        /// its `.env`.
        fn profile(&self, profile: &str, more: &str) -> PathBuf {
            let home = self.home(profile);
            std::fs::create_dir_all(&home).unwrap();
            let dotenv = format!(
                "OPENAI_API_KEY=boot-test-key\nHERMES_LLM_BASE_URL={}\n{more}",
                self.model
            );
            std::fs::write(home.join(".env"), dotenv).unwrap();
            home
        }

        fn bot(&self, profile: &str, bot: &Arc<Bot>) {
            let home = self.home(profile).canonicalize().unwrap();
            BOTS.lock().unwrap().insert(home, Arc::clone(bot));
        }

        /// Store a job of `profile` that has been due for a minute and
        /// reports to chat C of its bot.
        fn due_job(&self, profile: &str) -> String {
            let home = self.home(profile);
            crate::cron_ticker::seed_overdue_chat_job(&home, PLATFORM, "C", "write the report")
        }
    }

    /// How every attempt of `job` ended.
    fn attempts(home: &Path, job: &str) -> Vec<String> {
        let store = CronStore::open(&home.join("cron.db")).unwrap();
        let attempts = store.list_attempts(job).unwrap();
        attempts.into_iter().map(|attempt| attempt.status).collect()
    }

    struct Daemon {
        stop: crate::ShutdownSender,
        state: Arc<RuntimeState>,
        gateway: SocketAddr,
        dashboard: SocketAddr,
        served: tokio::task::JoinHandle<Result<crate::DrainReport, DaemonError>>,
    }

    fn host(
        factories: &'static [(&'static str, Factory)],
    ) -> (Host, crate::ShutdownSender, oneshot::Receiver<Ready>) {
        let (stop, _) = crate::shutdown_pair();
        let (ready, is_ready) = oneshot::channel();
        let nothing = std::iter::empty::<(&str, &str)>();
        let host = Host {
            env: Arc::new(ProcessEnvSnapshot::from_vars(nothing)),
            factories,
            shutdown: stop.clone(),
            signalled: watch::channel(false).1,
            executable: Err(std::io::Error::other("no executable in a test")),
            tui_warning: None,
            ready: Box::new(move |now| {
                let _ = ready.send(now);
            }),
        };
        (host, stop, is_ready)
    }

    impl Daemon {
        async fn boot(home: PathBuf) -> Self {
            let (host, stop, is_ready) = host(BOOT_FACTORIES);
            let served = tokio::spawn(serve_home(home, BindConfig::ephemeral(), host));
            let ready = tokio::time::timeout(PATIENCE, is_ready).await;
            let ready = ready.expect("ready in time").expect("the daemon is ready");
            Self {
                stop,
                state: ready.state,
                gateway: ready.gateway,
                dashboard: ready.dashboard,
                served,
            }
        }

        async fn ended(self) -> Result<crate::DrainReport, DaemonError> {
            let ended = tokio::time::timeout(PATIENCE, self.served).await;
            ended.expect("the daemon stops").expect("it does not panic")
        }

        async fn stop(self) -> crate::DrainReport {
            self.stop.send_replace(true);
            self.ended().await.expect("a clean stop")
        }
    }

    async fn until(what: &str, check: impl Fn() -> bool) {
        let waited = tokio::time::timeout(PATIENCE, async {
            while !check() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        });
        let waited = waited.await;
        waited.unwrap_or_else(|_| panic!("waited too long for {what}"));
    }

    // ------------------------------------------------------------- tests

    #[tokio::test]
    async fn boot_shared_bot() {
        let root = Root::new().await;
        let home = root.profile("default", "");
        let work = root.profile("work", "");
        let (main_bot, work_bot) = (
            Bot::new("111", Start::Connects, false),
            Bot::new("222", Start::Connects, false),
        );
        root.bot("default", &main_bot);
        root.bot("work", &work_bot);
        let job = root.due_job("default");

        let daemon = Daemon::boot(home.clone()).await;
        main_bot.feed.send(dm("1", "hello")).unwrap();
        work_bot.feed.send(dm("1", "hi")).unwrap();
        // One instance is polled, answers and carries the scheduled report.
        until("both answers and the report", || {
            main_bot.count("receipt re: hello") == 1
                && main_bot.count("receipt the daily report") == 1
                && work_bot.count("receipt re: hi") == 1
        })
        .await;
        until("the report is booked", || {
            attempts(&home, &job) == ["delivered"]
        })
        .await;
        let state = &daemon.state;
        assert!(state.scheduler_active());
        assert_eq!(state.gateway_state(), crate::state::STATE_RUNNING);
        for profile in [&home, &work] {
            let running = BTreeMap::from([(PLATFORM.to_owned(), "running".to_owned())]);
            assert_eq!(state.profile_platforms(profile), running);
            let lanes = state.deliveries(profile).expect("the profile's lanes");
            assert!(lanes.has_adapter(PLATFORM), "{lanes:?}");
            assert!(lanes.has_adapter("webhook"), "{lanes:?}");
        }

        let report = daemon.stop().await;
        assert!(report.drained_clean);
        assert_eq!((report.received, report.completed), (2, 2));
        let drained = ["telegram", "work/telegram"];
        assert_eq!(
            report.drained_platforms, drained,
            "named keys are qualified"
        );
        for bot in [&main_bot, &work_bot] {
            assert_eq!(bot.built.load(Ordering::SeqCst), 1);
            assert_eq!(bot.count("start"), 1);
            assert_eq!(bot.count("shutdown"), 1);
        }
        assert_eq!(work_bot.count("sending the daily report"), 0);
    }

    #[tokio::test]
    async fn boot_webhook_mount() {
        let root = Root::new().await;
        let home = root.profile("default", &format!("API_SERVER_KEY={API_KEY}\n"));
        let bot = Bot::new("111", Start::Connects, true);
        root.bot("default", &bot);
        let daemon = Daemon::boot(home).await;
        let gateway = format!("http://{}", daemon.gateway);
        let dashboard = format!("http://{}", daemon.dashboard);
        let client = reqwest::Client::new();
        let post = |base: &str, path: &str| {
            let request = client.post(format!("{base}{path}")).body("u1");
            async move { request.send().await.unwrap() }
        };

        let route = "/webhooks/telegram/default";
        assert_eq!(post(&gateway, route).await.status(), 200);
        until("the answer", || bot.count("receipt re: by webhook") == 1).await;

        // Nothing but the literal route is open, and not on the dashboard.
        for path in ["/webhooks/telegram/other", "/webhooks", "/anything"] {
            let other = post(&gateway, path).await;
            assert_eq!(other.status(), 404, "{path}");
            assert!(!other.text().await.unwrap().contains("catch-all"));
        }
        // There it is one more unknown path, which gets the console page.
        let page = post(&dashboard, route).await.text().await.unwrap();
        assert!(page.contains("<html"), "{page}");
        assert_eq!(bot.count("settled u1 true"), 1);
        assert_eq!(bot.count("sending re: by webhook"), 1);

        // The API stays behind its key beside the webhook.
        let models = format!("{gateway}/v1/models");
        let denied = client.get(&models).send().await.unwrap();
        assert_eq!(denied.status(), 401);
        let allowed = client.get(&models).bearer_auth(API_KEY).send().await;
        assert_eq!(allowed.unwrap().status(), 200);

        assert!(daemon.stop().await.drained_clean);
    }

    #[tokio::test]
    async fn boot_refused_home() {
        // The sibling this home would be diverted to is the home itself.
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path().join(".hermes/state.db/.hermes-rs");
        std::fs::create_dir_all(&home).unwrap();
        assert!(crate::cron_ticker::effective_home(&home).is_err());
        std::fs::write(
            home.join(".env"),
            "WHATSAPP_CLOUD_PHONE_NUMBER_ID=1\nWHATSAPP_CLOUD_ACCESS_TOKEN=test\n",
        )
        .unwrap();
        let bot = Bot::new("111", Start::Connects, true);
        let key = home.canonicalize().unwrap();
        BOTS.lock().unwrap().insert(key.clone(), Arc::clone(&bot));
        let no_client = |when: &str| {
            assert_eq!(bot.built.load(Ordering::SeqCst), 0, "{when}");
            assert_eq!(bot.log(), [""; 0], "{when}");
            for store in ["messaging.db", "cron.db", "state.db"] {
                assert!(!home.join(store).exists(), "{when}: {store}");
            }
        };

        // Served for the dashboard only, until it is told to stop.
        let daemon = Daemon::boot(home.clone()).await;
        assert!(daemon.state.platforms().is_empty());
        assert!(!daemon.state.scheduler_active());
        let health = reqwest::get(format!("http://{}/health", daemon.dashboard)).await;
        assert_eq!(health.unwrap().status(), 200);
        let hook = format!("http://{}/webhooks/telegram/default", daemon.gateway);
        let hook = reqwest::Client::new().post(hook).send().await.unwrap();
        assert_eq!(hook.status(), 404);
        no_client("a refused home");

        // Another daemon of the home is refused by the lock.
        let (second, _stop, ready) = host(BOOT_FACTORIES);
        let refused = serve_home(home.clone(), BindConfig::ephemeral(), second).await;
        assert!(refused.is_err());
        assert!(ready.await.is_err(), "it never became ready");
        no_client("a home in use");
        assert!(daemon.stop().await.drained_clean);

        // A public bind is refused before anything else is done.
        let open = dir.path().join("open");
        let public = BindConfig::with_addrs(
            "0.0.0.0:0".parse().unwrap(),
            BindConfig::ephemeral().dashboard,
        );
        let (exposed, _stop, ready) = host(BOOT_FACTORIES);
        let refused = serve_home(open.clone(), public, exposed).await;
        assert!(matches!(refused, Err(DaemonError::InvalidBind { .. })));
        assert!(ready.await.is_err());
        assert!(!open.exists());
        BOTS.lock().unwrap().remove(&key);
    }

    #[tokio::test]
    async fn boot_drain_order() {
        let root = Root::new().await;
        let home = root.profile("default", "");
        let bot = Bot::new("111", Start::Connects, false);
        bot.hold.store(true, Ordering::SeqCst);
        root.bot("default", &bot);
        let job = root.due_job("default");
        {
            let (home, job) = (home.clone(), job.clone());
            let look = move || format!("ticker settled {:?}", attempts(&home, &job));
            *bot.at_shutdown.lock().unwrap() = Some(Box::new(look));
        }

        let daemon = Daemon::boot(home.clone()).await;
        bot.feed.send(dm("1", "last words")).unwrap();
        let (answer, report) = ("re: last words", "the daily report");
        let sending = |text: &str| bot.count(&format!("sending {text}")) == 1;
        until("both sends", || sending(answer) && sending(report)).await;
        // It waits behind the running turn and is for the next start.
        bot.feed.send(dm("2", "too late")).unwrap();
        until("the second message", || bot.count("settled 2 true") == 1).await;

        daemon.stop.send_replace(true);
        until("quiesce", || bot.count("quiesce") == 1).await;
        assert_eq!(daemon.state.gateway_state(), crate::state::STATE_DRAINING);
        assert_eq!(attempts(&home, &job), ["claimed"]);
        assert_eq!(bot.count("shutdown"), 0, "accepted sends come first");
        let state = Arc::clone(&daemon.state);
        bot.release.notify_waiters();

        let drained = daemon.ended().await.unwrap();
        assert!(drained.drained_clean);
        assert_eq!(drained.abandoned, 0);
        let settled = r#"ticker settled ["delivered"]"#;
        let order = [
            bot.position("quiesce"),
            bot.position(&format!("receipt {answer}")),
            bot.position(settled),
            bot.position("shutdown"),
        ];
        assert!(order.is_sorted(), "{:?}", bot.log());
        assert!(bot.position(&format!("receipt {report}")) < bot.position(settled));
        assert_eq!(bot.count("shutdown"), 1);
        assert_eq!(bot.log().last().unwrap(), "shutdown");
        assert_eq!(bot.count("sending re: too late"), 0);
        assert!(!state.scheduler_active());
        assert_eq!(state.gateway_state(), crate::state::STATE_STOPPED);
        assert_eq!(state.platforms()[PLATFORM], "closed");
        // What waited is still there, and so is the lock for another start.
        let waiting = Mailbox::open(&home).unwrap().recover().unwrap();
        assert_eq!(waiting.len(), 1, "{waiting:?}");
        drop(PidLock::acquire_locked(&home).unwrap());
    }

    #[tokio::test]
    async fn boot_drain_deadline_cancels_stragglers() {
        let root = Root::new().await;
        let home = root.profile("default", "");
        let bot = Bot::new("111", Start::Connects, false);
        bot.hold.store(true, Ordering::SeqCst);
        root.bot("default", &bot);
        let job = root.due_job("default");
        let daemon = Daemon::boot(home.clone()).await;
        bot.feed.send(dm("1", "hello")).unwrap();
        until("both sends", || {
            bot.count("sending re: hello") == 1 && bot.count("sending the daily report") == 1
        })
        .await;

        // Neither send ever returns.
        let stopped = Instant::now();
        let drained = daemon.stop().await;
        let took = stopped.elapsed();
        let limits = SupervisorConfig::default();
        assert!(took >= limits.drain_deadline, "{took:?}");
        // One deadline for both, not one after the other.
        assert!(took < limits.drain_deadline * 2, "{took:?}");
        assert_eq!((drained.abandoned, drained.drained_clean), (2, false));
        assert_eq!(bot.count("shutdown"), 1);
        assert_eq!(bot.log().last().unwrap(), "shutdown");
        // Nobody claims that the report arrived, or still holds it.
        assert_eq!(attempts(&home, &job), ["failed"]);
        drop(PidLock::acquire_locked(&home).unwrap());
    }

    #[tokio::test]
    async fn boot_failed_account_stays_alone() {
        let root = Root::new().await;
        let starts = [
            ("default", "111", Start::Refused),
            ("broken", "222", Start::Panics),
            ("slow", "333", Start::Hangs),
            ("work", "444", Start::Connects),
        ];
        let mut bots = BTreeMap::new();
        for (profile, account, start) in starts {
            root.profile(profile, "");
            let bot = Bot::new(account, start, false);
            root.bot(profile, &bot);
            bots.insert(profile, bot);
        }
        let daemon = Daemon::boot(root.home("default")).await;
        let shown = |profile: &str| {
            let platforms = daemon.state.profile_platforms(&root.home(profile));
            platforms.get(PLATFORM).cloned().unwrap_or_default()
        };
        // The slow account is still connecting when another one answers.
        bots["work"].feed.send(dm("1", "hi")).unwrap();
        until("the answer", || bots["work"].count("receipt re: hi") == 1).await;
        until("the failures", || {
            shown("default") == PLATFORM_DEGRADED && shown("broken") == PLATFORM_DEGRADED
        })
        .await;
        assert_eq!(shown("work"), "running");
        assert_eq!(shown("slow"), "starting");
        // A report for a bot that is off says so and is not sent.
        let job = root.due_job("default");
        let store = CronStore::open(&root.home("default").join("cron.db")).unwrap();
        let job = store.get_job(&job).unwrap().expect("the job");
        let lanes = daemon.state.deliveries(&root.home("default")).unwrap();
        let lane = lanes.adapter_for(PLATFORM).expect("the lane");
        let refused = lane.deliver(&job, "report", "attempt").await.unwrap_err();
        assert!(refused.contains("did not connect"), "{refused}");

        let state = Arc::clone(&daemon.state);
        assert!(daemon.stop().await.drained_clean);
        for (profile, bot) in &bots {
            assert_eq!(bot.count("start"), 1, "{profile}");
            assert_eq!(bot.count("shutdown"), 1, "{profile}");
            assert_eq!(bot.count("sending report"), 0, "{profile}");
        }
        assert_eq!(state.gateway_state(), crate::state::STATE_STOPPED);
    }

    #[tokio::test]
    async fn boot_contradicting_settings_start_no_bot() {
        let root = Root::new().await;
        let home = root.profile("default", "");
        let work = root.profile("work", "");
        // One account in two profiles.
        let bots = [(); 2].map(|()| Bot::new("111", Start::Connects, true));
        root.bot("default", &bots[0]);
        root.bot("work", &bots[1]);

        let daemon = Daemon::boot(home.clone()).await;
        for profile in [&home, &work] {
            let shown = daemon.state.profile_platforms(profile);
            assert_eq!(shown[PLATFORM], PLATFORM_DEGRADED);
            assert!(!profile.join("messaging.db").exists());
            let lanes = daemon.state.deliveries(profile).unwrap();
            assert!(!lanes.has_adapter(PLATFORM));
            assert!(lanes.has_adapter("webhook"));
        }
        let hook = format!("http://{}/webhooks/telegram/default", daemon.gateway);
        let hook = reqwest::Client::new().post(hook).send().await.unwrap();
        assert_eq!(hook.status(), 404);
        // Everything else runs.
        until("the scheduler", || daemon.state.scheduler_active()).await;
        assert!(daemon.stop().await.drained_clean);
        assert!(bots.iter().all(|bot| bot.log().is_empty()));
    }

    #[test]
    fn boot_legacy_adapter_needs_a_grant_of_its_own() {
        let cloud = "WHATSAPP_CLOUD_PHONE_NUMBER_ID=1\nWHATSAPP_CLOUD_ACCESS_TOKEN=test\n";
        let admitted = |dotenv: &str, config: &str| {
            let dir = tempfile::tempdir().unwrap();
            std::fs::write(dir.path().join(".env"), format!("{cloud}{dotenv}")).unwrap();
            std::fs::write(dir.path().join("config.yaml"), config).unwrap();
            let env = ProcessEnvSnapshot::from_vars(std::iter::empty::<(&str, &str)>());
            let profiles = enumerate_profiles(dir.path(), None);
            let catalogs = crate::platforms::collect(profiles, &env, &[]).unwrap();
            let mut catalog = catalogs.into_iter().next().unwrap();
            let legacy = register_wave113_platforms(dir.path(), None, &env, &[]);
            assert_eq!(legacy.len(), 1);
            adopt_legacy(&mut catalog, legacy, &env).unwrap();
            // It runs and sends in any case.
            assert!(catalog.registry.contains("whatsapp_cloud"));
            let binding = catalog.bindings.remove("whatsapp_cloud")?;
            assert_eq!(binding.dm, DmRule::Ignore);
            assert!(binding.webhook.is_none());
            Some(binding.admission)
        };
        let listed = |ids: &[&str]| Some(PlatformAdmission::allow_users(ids.iter().copied()));
        let extra = |allow: &str| {
            format!("platforms:\n  whatsapp_cloud:\n    extra:\n      allow_from: {allow}\n")
        };

        // No grant, and no grant that names this platform.
        assert_eq!(admitted("", ""), None);
        for global in ["GATEWAY_ALLOW_ALL_USERS=true", "GATEWAY_ALLOWED_USERS=5"] {
            assert_eq!(admitted(global, ""), None, "{global}");
        }
        assert_eq!(admitted("WHATSAPP_CLOUD_ALLOWED_USERS=", ""), None);
        assert_eq!(admitted("WHATSAPP_CLOUD_ALLOW_ALL_USERS=no", ""), None);

        let users = "WHATSAPP_CLOUD_ALLOWED_USERS='5, 6'";
        assert_eq!(admitted(users, ""), listed(&["5", "6"]));
        assert_eq!(admitted("", &extra("[7, '8']")), listed(&["7", "8"]));
        // The settings win, also when they admit nobody.
        assert_eq!(admitted(users, &extra("'9'")), listed(&["9"]));
        assert_eq!(admitted(users, &extra("[]")), None);
        let everyone = admitted("WHATSAPP_CLOUD_ALLOW_ALL_USERS=true", "").unwrap();
        assert!(everyone.allow_all_users && everyone.allowed_users.is_empty());
    }

    #[tokio::test]
    async fn boot_part_that_ends_early_stops_the_daemon() {
        let (stop, stopping) = crate::shutdown_pair();
        let served = serve_http("gateway", async { Ok(()) }, stop).await;
        assert!(matches!(served, Err(DaemonError::Serve { .. })));
        assert!(*stopping.borrow());

        let (stop, stopping) = crate::shutdown_pair();
        let failing = async { panic!("server boom") };
        let task = tokio::spawn(serve_http("gateway", failing, stop));
        let joined = join_http("gateway", task, None).await;
        assert!(matches!(joined, Err(DaemonError::Serve { .. })));
        assert!(*stopping.borrow());

        // Ending after the stop is what it should do.
        let (stop, _stopping) = crate::shutdown_pair();
        stop.send_replace(true);
        assert!(serve_http("gateway", async { Ok(()) }, stop).await.is_ok());
    }

    /// Announces a send and ends it when told to.
    struct SlowLane(mpsc::UnboundedSender<()>, Notify);

    #[async_trait]
    impl CronDelivery for SlowLane {
        fn platform(&self) -> &str {
            PLATFORM
        }
        async fn deliver(
            &self,
            _job: &hermes_cron::Job,
            text: &str,
            _attempt_id: &str,
        ) -> Result<String, String> {
            self.0.send(()).unwrap();
            self.1.notified().await;
            Ok(text.to_owned())
        }
    }

    #[tokio::test]
    async fn boot_cron_lane_follows_its_bot() {
        let root = Root::new().await;
        root.profile("default", "");
        let job = root.due_job("default");
        let store = CronStore::open(&root.home("default").join("cron.db")).unwrap();
        let job = store.get_job(&job).unwrap().expect("the job");
        let (announce, mut sends) = mpsc::unbounded_channel();
        let inner = Arc::new(SlowLane(announce, Notify::new()));
        let lane = Lane::new(inner.clone(), Gate::Waiting);

        // A message waits for the bot, and the stop for the message.
        let sending = {
            let (lane, job) = (Arc::clone(&lane), job.clone());
            tokio::spawn(async move { lane.deliver(&job, "first", "a1").await })
        };
        tokio::task::yield_now().await;
        assert!(sends.try_recv().is_err(), "the bot is not ready");
        lane.decide(Gate::Open);
        sends.recv().await.unwrap();
        lane.close();
        assert_eq!(lane.sending(), 1);
        let refused = lane.deliver(&job, "second", "a2").await.unwrap_err();
        assert!(refused.contains("gateway stops"), "{refused}");
        assert!(sends.try_recv().is_err());
        inner.1.notify_one();
        tokio::time::timeout(PATIENCE, lane.idle()).await.unwrap();
        assert_eq!(sending.await.unwrap().unwrap(), "first");

        // A closed lane stays closed.
        lane.decide(Gate::Open);
        assert!(lane.deliver(&job, "third", "a3").await.is_err());
    }
}
