//! T3 Discord chat-tool gating: origin checks, operator config,
//! capability admission and the mutation approval path.
//!
//! Chat turns may use the `discord` and `discord_admin` REST tools
//! only for one admitted Discord origin: the authenticated guild
//! scope and native channel of the post-admission event, used with
//! this turn's profile token and config. Everything else —
//! unadmitted origins, conflicting metadata, probe failures,
//! narrowed policy, missing gates and unattended dispatch — hides
//! or denies the tools without breaking ordinary messaging.
//!
//! The capability probe deliberately fails closed (undetected
//! intents hide their actions), unlike the Python permissive
//! default that exposes everything until detection succeeds.

use std::collections::{HashMap, HashSet};
use std::future::poll_fn;
use std::pin::pin;
use std::sync::{Arc, Mutex, OnceLock};
use std::task::Poll;
use std::time::Duration;

use hermes_contracts::ToolCall;
use hermes_tools::{
    DiscordCapabilities, DiscordScope, DiscordTool, DiscordTools, HermesToolRegistry,
    is_known_action,
};
use serde_json::Value;

use super::{ChatGate, DiscordOrigin, ProfileSecrets};
use crate::CancellationToken;

/// Profile token for the Discord REST transport (Python
/// `_get_bot_token` parity: isolated profile secrets only, never
/// the ambient process environment directly).
pub const DISCORD_BOT_TOKEN_ENV: &str = "DISCORD_BOT_TOKEN";

/// Probed capabilities, cached per token for the process lifetime.
/// The key is the token itself, kept only in memory and never
/// logged; entries are never shared across tokens.
fn capability_cache() -> &'static Mutex<HashMap<String, DiscordCapabilities>> {
    static CACHE: OnceLock<Mutex<HashMap<String, DiscordCapabilities>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn cached_lookup(token: &str) -> Option<DiscordCapabilities> {
    capability_cache()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
        .get(token)
        .copied()
}

fn cached_store(token: &str, caps: DiscordCapabilities) {
    capability_cache()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner())
        .insert(token.to_owned(), caps);
}

/// Probed capabilities for `token` over `tools`' own bot transport,
/// cached per token (never across tokens). The first call probes
/// (bounded by the transport-side five-second cap); later calls
/// for the same token reuse the stored result. A probe failure is
/// already fail-closed inside [`DiscordTools::probe_capabilities`],
/// so this never errors either.
pub async fn discord_capabilities(token: &str, tools: &DiscordTools) -> DiscordCapabilities {
    if let Some(cached) = cached_lookup(token) {
        return cached;
    }
    let probed = tools.probe_capabilities().await;
    cached_store(token, probed);
    probed
}

/// Operator Discord config for one profile (`discord:` section of
/// the merged `config.yaml`, Python `discord.server_actions`
/// parity for the allowlist shape).
#[derive(Clone, Debug)]
pub struct DiscordToolConfig {
    enabled: bool,
    allowed_actions: Option<HashSet<String>>,
    admin_users: HashSet<String>,
    guild_pin: Option<String>,
    channel_pin: Option<String>,
}

impl DiscordToolConfig {
    /// Config when the profile carries no `discord:` section:
    /// enabled and unrestricted, with no admins and no pins (the
    /// admission still requires a token and an origin).
    pub fn default_open() -> Self {
        Self {
            enabled: true,
            allowed_actions: None,
            admin_users: HashSet::new(),
            guild_pin: None,
            channel_pin: None,
        }
    }

    /// Parse the merged profile config value (already env-expanded
    /// through the turn's secrets). Unknown action names are dropped
    /// with a warning; an unexpected `server_actions` type is
    /// ignored (unrestricted), matching the Python loader.
    pub fn from_value(config: &Value) -> Self {
        let Some(discord) = config.get("discord") else {
            return Self::default_open();
        };
        let enabled = discord
            .get("enabled")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let allowed_actions = match discord.get("server_actions") {
            None | Some(Value::Null) => None,
            Some(Value::String(raw)) if raw.is_empty() => None,
            Some(value @ (Value::String(_) | Value::Array(_))) => {
                let names = str_list(value);
                let unknown: Vec<&str> = names
                    .iter()
                    .map(String::as_str)
                    .filter(|name| !is_known_action(name))
                    .collect();
                if !unknown.is_empty() {
                    eprintln!(
                        "warning: discord.server_actions: unknown action(s) ignored: {}",
                        unknown.join(", ")
                    );
                }
                Some(
                    names
                        .into_iter()
                        .filter(|name| is_known_action(name))
                        .collect(),
                )
            }
            Some(_) => {
                eprintln!(
                    "warning: discord.server_actions has an unexpected type; allowing all actions."
                );
                None
            }
        };
        let admin_users = match discord.get("admin_users") {
            None | Some(Value::Null) => HashSet::new(),
            Some(value) => str_list(value).into_iter().collect(),
        };
        Self {
            enabled,
            allowed_actions,
            admin_users,
            guild_pin: id_pin(discord.get("guild_id")),
            channel_pin: id_pin(discord.get("channel_id")),
        }
    }

    /// Whether the Discord toolset is enabled at all (T3 hides the
    /// tools on an explicit `enabled: false`).
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Whether `action` passes the configured allowlist.
    pub fn allows(&self, action: &str) -> bool {
        self.allowed_actions
            .as_ref()
            .is_none_or(|allow| allow.contains(action))
    }

    /// Whether `actor` is a configured admin user (the only actors
    /// admitted to `discord_admin` and guild-wide search).
    pub fn is_admin(&self, actor: &str) -> bool {
        self.admin_users.contains(actor)
    }

    /// Whether the configured guild/channel pins (when set) match
    /// the authenticated origin. A pin that does not match the
    /// event hides the tools.
    pub fn admits_scope(&self, guild: &str, channel: &str) -> bool {
        self.guild_pin.as_deref().is_none_or(|pin| pin == guild)
            && self.channel_pin.as_deref().is_none_or(|pin| pin == channel)
    }

    /// Whether an admitted origin satisfies the configured pins.
    pub fn matches_origin(&self, origin: &DiscordOrigin) -> bool {
        self.admits_scope(&origin.guild, &origin.channel)
    }
}

/// Comma/whitespace-separated text or a YAML list of scalars, as
/// trimmed non-empty strings (Python `_load_allowed_actions_config`
/// shape; numbers stringify, other types are skipped).
fn str_list(value: &Value) -> Vec<String> {
    match value {
        Value::String(raw) => raw
            .split(|c: char| c == ',' || c.is_whitespace())
            .filter(|part| !part.is_empty())
            .map(str::to_owned)
            .collect(),
        Value::Array(items) => items
            .iter()
            .filter_map(|item| match item {
                Value::String(raw) => {
                    let trimmed = raw.trim();
                    (!trimmed.is_empty()).then(|| trimmed.to_owned())
                }
                Value::Number(number) => Some(number.to_string()),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    }
}

/// A configured id pin: trimmed non-blank text (numbers stringify);
/// anything else counts as unset.
fn id_pin(value: Option<&Value>) -> Option<String> {
    match value {
        Some(Value::String(raw)) => {
            let trimmed = raw.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_owned())
        }
        Some(Value::Number(number)) => Some(number.to_string()),
        _ => None,
    }
}

/// Read this profile's merged config (token layer intact) and parse
/// its Discord section. Exported for T4, which reuses the same
/// loading path. A missing or unreadable file reads as the default
/// open config; admission still requires a token and an origin.
pub fn discord_tool_config_at(
    home: &std::path::Path,
    secrets: &ProfileSecrets,
) -> DiscordToolConfig {
    match super::profile_config_value_with_secrets_at(home, secrets) {
        Some(config) => DiscordToolConfig::from_value(&config),
        None => DiscordToolConfig::default_open(),
    }
}

/// Re-read the operator policy straight from the profile file, with
/// no secrets layer (dispatch-time narrowing check). `None` when
/// the file cannot be read — callers fail closed on `None`.
pub fn discord_tool_config_reread(home: &std::path::Path) -> Option<DiscordToolConfig> {
    super::profile_config_value_at(home).map(|config| DiscordToolConfig::from_value(&config))
}

/// Admitted Discord scope carried by the deny-prompt registry for
/// one chat turn: exactly the authenticated guild and native
/// channel. The mutation gate refuses any call whose `guild_id` or
/// `channel_id` arguments disagree with these.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscordGateContext {
    /// Authenticated guild (server) id.
    pub guild: String,
    /// Authenticated native channel (thread id inside threads).
    pub channel: String,
}

/// Planned Discord registration for one admitted turn: the operator
/// scope, the admin decision and the exact gate context.
#[derive(Clone, Debug)]
pub struct DiscordPlan {
    /// Operator scope pinned to the admitted origin, with the
    /// configured allowlist and probed members intent applied.
    pub scope: DiscordScope,
    /// Probed capabilities applied to the scope/specs.
    pub caps: DiscordCapabilities,
    /// Whether the actor is a configured admin (`discord_admin`
    /// registers only then; otherwise only the core tool does).
    pub enable_admin: bool,
    /// Whether to hide guild-wide search from the core tool
    /// (ordinary actors; admins keep it).
    pub restrict_core_search: bool,
    /// Exact admitted scope for the dispatch-time mutation gate.
    pub context: DiscordGateContext,
}

/// Decide whether `origin` admits Discord chat tools under `config`
/// with `token` and probed `caps`, without touching the network.
/// Returns `None` (hide the tools) when the toolset is disabled,
/// the token is blank, the configured pins mismatch the
/// authenticated event, or the origin is otherwise unusable.
pub fn plan_discord_chat_tools(
    origin: &DiscordOrigin,
    config: &DiscordToolConfig,
    token: &str,
    caps: &DiscordCapabilities,
) -> Option<DiscordPlan> {
    if token.trim().is_empty() || !config.is_enabled() || !config.matches_origin(origin) {
        return None;
    }
    let mut scope = DiscordScope::admitted(&origin.guild, &origin.channel);
    scope.actions = config.allowed_actions.clone();
    scope.members_intent = caps.members_intent;
    let enable_admin = config.is_admin(&origin.actor);
    Some(DiscordPlan {
        scope,
        caps: *caps,
        enable_admin,
        restrict_core_search: !enable_admin,
        context: DiscordGateContext {
            guild: origin.guild.clone(),
            channel: origin.channel.clone(),
        },
    })
}

/// Build dispatch for an admitted plan over this turn's profile
/// token (no I/O: only the HTTP client is constructed here).
pub fn build_planned_tools(plan: &DiscordPlan, token: &str) -> DiscordTools {
    let mut tools = DiscordTools::from_token(token.trim().to_owned(), plan.scope.clone());
    tools.apply_capabilities(&plan.caps);
    if plan.restrict_core_search {
        tools = tools.with_core_search_admin_only(true);
    }
    tools
}

/// Whether the plan exposes any tool spec at all (an explicitly
/// emptied allowlist registers nothing, hiding both tools).
pub fn plan_has_visible_tools(plan: &DiscordPlan, token: &str) -> bool {
    let tools = build_planned_tools(plan, token);
    tools.spec(DiscordTool::Core).is_some()
        || (plan.enable_admin && tools.spec(DiscordTool::Admin).is_some())
}

/// Admit this turn's Discord chat tools and register them on
/// `registry`: probe the capabilities for the profile token
/// (cached per token), build the admitted scope, register the
/// visible specs, and return the exact gate context for the
/// dispatch-time mutation gate. `None` hides the tools without
/// failing the turn — ordinary messaging stays usable.
pub async fn admit_and_register_chat_tools(
    origin: Option<&DiscordOrigin>,
    config: &Value,
    token: Option<&str>,
    registry: &HermesToolRegistry,
) -> Option<DiscordGateContext> {
    let origin = origin.as_ref()?;
    let token = token.map(str::trim).filter(|token| !token.is_empty())?;
    let parsed = DiscordToolConfig::from_value(config);
    if !parsed.is_enabled() || !parsed.matches_origin(origin) {
        return None;
    }
    let draft = DiscordScope::admitted(&origin.guild, &origin.channel);
    let probe = DiscordTools::from_token(token.to_owned(), draft);
    let caps = discord_capabilities(token, &probe).await;
    let plan = plan_discord_chat_tools(origin, &parsed, token, &caps)?;
    if !plan_has_visible_tools(&plan, token) {
        return None;
    }
    let enable_admin = plan.enable_admin;
    let context = plan.context.clone();
    if registry
        .register_discord(Arc::new(build_planned_tools(&plan, token)), enable_admin)
        .is_err()
    {
        return None;
    }
    Some(context)
}

/// Admit Discord tools for the interactive operator CLI (T4):
/// the same loading/registration path as chat, but the scope
/// comes from the operator's own configured guild/channel pins
/// — there is no chat event to authenticate against. Returns
/// the exact gate context for the dispatch-time mutation gate.
/// `None` hides both tools without failing the turn: disabled
/// toolset, blank/missing profile token, a missing pin (no
/// authorized scope), no visible tools, or a failed
/// registration. The CLI turn carries no Discord actor
/// identity, so actor-matching cannot authorize `discord_admin`
/// here: the local operator is the authorizing principal, and
/// pins plus token admit BOTH toolsets (still scope-pinned,
/// with every mutation once-gated at dispatch). Without this
/// the `discord_admin` toolset entry could never register and
/// explicit enablement would silently select nothing.
pub async fn admit_and_register_cli_discord_tools(
    home: &std::path::Path,
    secrets: &ProfileSecrets,
    registry: &HermesToolRegistry,
) -> Option<DiscordGateContext> {
    let token = secrets.get(DISCORD_BOT_TOKEN_ENV)?;
    let config_value =
        super::profile_config_value_with_secrets_at(home, secrets).unwrap_or_default();
    let parsed = DiscordToolConfig::from_value(&config_value);
    if !parsed.is_enabled() {
        return None;
    }
    // Exact scope only: both pins must be configured. A
    // half-pinned scope cannot pin REST calls exactly, so it
    // admits nothing and both tools stay omitted.
    let (guild, channel) = match (&parsed.guild_pin, &parsed.channel_pin) {
        (Some(guild), Some(channel)) => (guild.clone(), channel.clone()),
        _ => return None,
    };
    let origin = DiscordOrigin {
        actor: String::new(),
        guild,
        channel,
    };
    // Same admission as chat, except the operator path authorizes
    // the admin toolset too (see above): duplicate the short
    // tail rather than threading an override through the shared
    // chat entry point.
    let draft = DiscordScope::admitted(&origin.guild, &origin.channel);
    let probe = DiscordTools::from_token(token.to_owned(), draft);
    let caps = discord_capabilities(token, &probe).await;
    let mut plan = plan_discord_chat_tools(&origin, &parsed, token, &caps)?;
    plan.enable_admin = true;
    plan.restrict_core_search = false;
    if !plan_has_visible_tools(&plan, token) {
        return None;
    }
    let context = plan.context.clone();
    if registry
        .register_discord(Arc::new(build_planned_tools(&plan, token)), true)
        .is_err()
    {
        return None;
    }
    Some(context)
}

/// Whether a Discord call's guild/channel arguments agree with the
/// admitted origin. Arguments left absent are fine (actions without
/// a target are filtered by the operator scope inside dispatch);
/// any present id that differs from the authenticated event fails.
pub fn discord_gate_target_ok(context: &DiscordGateContext, call: &ToolCall) -> bool {
    for (field, expected) in [
        ("guild_id", context.guild.as_str()),
        ("channel_id", context.channel.as_str()),
    ] {
        match call.arguments.get(field) {
            None | Some(Value::Null) => {}
            Some(Value::String(actual)) => {
                if !actual.is_empty() && actual != expected {
                    return false;
                }
            }
            Some(_) => return false,
        }
    }
    true
}

/// Canonical fingerprint of one tool call: the length-prefixed name
/// plus the arguments with object keys sorted at every depth, so
/// the approved call and the dispatched call compare byte-for-byte
/// regardless of argument order. In-memory only, never persisted.
pub fn discord_call_fingerprint(call: &ToolCall) -> String {
    let mut material = format!("{}:{}\n", call.name.len(), call.name);
    canonical_json(&call.arguments, &mut material);
    material
}

/// Deterministic rendering of a JSON value for fingerprinting.
fn canonical_json(value: &Value, out: &mut String) {
    match value {
        Value::Null | Value::Bool(_) | Value::Number(_) => {
            out.push_str(&value.to_string());
        }
        Value::String(text) => {
            out.push_str(&serde_json::to_string(text).unwrap_or_else(|_| "\"\"".to_owned()));
        }
        Value::Array(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                canonical_json(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            let mut keys: Vec<&str> = map.keys().map(String::as_str).collect();
            keys.sort();
            out.push('{');
            for (index, key) in keys.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                out.push_str(&serde_json::to_string(key).unwrap_or_else(|_| "\"\"".to_owned()));
                out.push(':');
                canonical_json(&map[*key], out);
            }
            out.push('}');
        }
    }
}

/// How one bounded `ask_once` wait ended. Cancellation wins over the
/// deadline, and both win over an answer that lands in the same
/// poll, so a late answer never grants (mirrors the chat gate's
/// `await_grant` semantics for the single-approval path).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OnceOutcome {
    /// The gate granted this exact call once.
    Granted,
    /// The gate refused (or its channel closed and it answered no).
    Refused,
    /// `approvals.timeout` elapsed first; any later answer is void.
    TimedOut,
    /// The turn was cancelled while the prompt was open.
    Cancelled,
    /// The deadline timer could not be started, so the wait could
    /// not be bounded; the call is denied without asking.
    Unbounded,
}

/// Ask the chat gate about one Discord mutation exactly once and
/// wait for the answer, bounded by `timeout` and raced with turn
/// cancellation. Stored grants never resolve this ask (that is the
/// gate's contract); the future is dropped when the wait ends, so
/// an answer after the deadline goes nowhere.
pub async fn await_once_grant(
    gate: &dyn ChatGate,
    call: &ToolCall,
    reason: &str,
    timeout: Duration,
    cancel: Option<&CancellationToken>,
) -> OnceOutcome {
    if cancel.is_some_and(CancellationToken::is_cancelled) {
        return OnceOutcome::Cancelled;
    }
    let deadline = match OnceDeadline::start(timeout) {
        Ok(deadline) => deadline,
        Err(error) => {
            eprintln!(
                "warning: discord approval deadline timer failed to start ({error}); denying"
            );
            return OnceOutcome::Unbounded;
        }
    };
    // A turn with no token can never be cancelled here.
    let turn = cancel.cloned().unwrap_or_default();
    let mut cancelled = pin!(turn.cancelled());
    let mut expired = pin!(deadline.expired.cancelled());
    let mut ask = pin!(gate.ask_once(call, reason));
    poll_fn(|cx| {
        if cancelled.as_mut().poll(cx).is_ready() {
            return Poll::Ready(OnceOutcome::Cancelled);
        }
        if expired.as_mut().poll(cx).is_ready() {
            return Poll::Ready(OnceOutcome::TimedOut);
        }
        match ask.as_mut().poll(cx) {
            Poll::Ready(true) => Poll::Ready(OnceOutcome::Granted),
            Poll::Ready(false) => Poll::Ready(OnceOutcome::Refused),
            Poll::Pending => Poll::Pending,
        }
    })
    .await
}

/// Runtime-independent deadline for one `ask_once` wait: a timer
/// thread cancels `expired` once `limit` elapses. Dropping the
/// deadline drops `_done`, which wakes the thread at once and lets
/// it exit without firing, so an answered prompt never leaves a
/// sleeping thread behind. (Mirrors the chat gate deadline; kept
/// local because that module is not in scope for this change.)
struct OnceDeadline {
    expired: CancellationToken,
    _done: std::sync::mpsc::Sender<()>,
}

impl OnceDeadline {
    fn start(limit: Duration) -> std::io::Result<Self> {
        let (done, wait) = std::sync::mpsc::channel::<()>();
        let expired = CancellationToken::new();
        let fire = expired.clone();
        std::thread::Builder::new()
            .name("discord-approval-deadline".to_owned())
            .spawn(move || {
                if let Err(std::sync::mpsc::RecvTimeoutError::Timeout) = wait.recv_timeout(limit) {
                    fire.cancel();
                }
            })?;
        Ok(Self {
            expired,
            _done: done,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};

    use crate::turn_factory::ProcessEnvSnapshot;
    use hermes_contracts::ToolRegistry;

    /// Seed this token's capability cache from a loopback probe so
    /// admission tests never touch the real network.
    fn seed_caps(token: &str, flags: u64) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let base = format!("http://{}", listener.local_addr().expect("addr"));
        std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept");
            let mut raw = Vec::new();
            let mut buffer = [0u8; 4096];
            loop {
                let text = String::from_utf8_lossy(&raw).into_owned();
                if text.contains("\r\n\r\n") {
                    break;
                }
                let count = stream.read(&mut buffer).expect("read request");
                assert!(count > 0, "client closed before completing its request");
                raw.extend_from_slice(&buffer[..count]);
            }
            let body = format!(r#"{{"id":"1","flags":{flags}}}"#);
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            stream.write_all(response.as_bytes()).expect("write");
        });
        let probe = DiscordTools::from_token_with_base(
            token.to_owned(),
            DiscordScope::admitted("111", "222"),
            &base,
        );
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        runtime.block_on(discord_capabilities(token, &probe));
    }

    fn cli_secrets(token: &str, home: &std::path::Path) -> ProfileSecrets {
        ProfileSecrets::load(
            &ProcessEnvSnapshot::from_vars([(DISCORD_BOT_TOKEN_ENV, token)]),
            home,
            None,
        )
    }

    /// T4: pins plus token admit BOTH toolsets on the operator
    /// path (no chat actor exists to match, so the operator is
    /// the authorizing principal); without pins nothing
    /// registers.
    #[test]
    fn discord_cli_admission_registers_both_toolsets() {
        let token = "t4-cli-token";
        seed_caps(token, 835_584);
        let home = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            home.path().join("config.yaml"),
            "discord:\n  guild_id: '111'\n  channel_id: '222'\n",
        )
        .expect("seed config");
        let secrets = cli_secrets(token, home.path());
        let registry = HermesToolRegistry::new();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        let context = runtime
            .block_on(admit_and_register_cli_discord_tools(
                home.path(),
                &secrets,
                &registry,
            ))
            .expect("pinned operator path admits");
        assert_eq!(context.guild, "111");
        assert_eq!(context.channel, "222");
        let names: Vec<String> = registry
            .list()
            .iter()
            .map(|spec| spec.name.clone())
            .collect();
        assert!(names.contains(&"discord".to_owned()), "{names:?}");
        assert!(names.contains(&"discord_admin".to_owned()), "{names:?}");
        let core = registry.describe("discord").expect("core spec");
        assert!(
            core.parameters["properties"]["action"]["enum"]
                .as_array()
                .expect("action enum")
                .iter()
                .any(|action| action == "search_members"),
            "operator keeps guild-wide search"
        );

        // No pins: no authorized scope, both tools omitted.
        let bare_home = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            bare_home.path().join("config.yaml"),
            "discord:\n  enabled: true\n",
        )
        .expect("seed config");
        let bare_secrets = cli_secrets("t4-cli-token-unpinned", bare_home.path());
        let bare_registry = HermesToolRegistry::new();
        assert!(
            runtime
                .block_on(admit_and_register_cli_discord_tools(
                    bare_home.path(),
                    &bare_secrets,
                    &bare_registry,
                ))
                .is_none(),
            "unpinned operator path admits nothing"
        );
        assert!(bare_registry.list().is_empty());
    }
}
