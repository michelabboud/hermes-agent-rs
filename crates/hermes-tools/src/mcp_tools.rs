//! MCP servers as turn tools: a real stdio JSON-RPC client subset,
//! ported from Python `tools/mcp/*` in `~/projects/hermes-agent`.
//!
//! Wire behaviour mirrors the upstream Python SDK transport exactly:
//! newline-delimited JSON-RPC 2.0 over the child's stdin/stdout (the
//! MCP stdio transport — no `Content-Length` framing; that is LSP,
//! not MCP), an `initialize` handshake at protocol `2025-03-26`
//! (`tools/mcp/transport.py:55-57`, `tools/mcp/connection.py:1412-1413`),
//! a `notifications/initialized` notification, cursor-paginated
//! `tools/list` (page cap from `tools/mcp/models.py:86`), and
//! `tools/call` with the caller's arguments object passed through.
//! Result rendering follows `tools/mcp/handlers.py:664-732`: text
//! blocks joined with newlines under the 2,000,000-char hard cap
//! (`tools/mcp/schema.py:487`), `structuredContent` forwarded unless
//! a text block already dual-emits it, `isError` results surfaced as
//! tool errors, and non-text blocks named inline instead of dropped
//! (upstream caches image/audio to `MEDIA:` files; this subset names
//! the block without dumping its data — see [`render_call_result`]).
//!
//! Tool names follow upstream `tools/mcp/schema.py:163-193`:
//! `mcp__<server>__<tool>` with every non-`[A-Za-z0-9_]` character
//! replaced by `_`, clamped to 64 chars with a `_` + sha256-prefix
//! suffix. The sibling host implementation in `hermes-extensions`
//! clamps with a different (FNV) hash; the registry-facing names
//! here match the Python wire names.
//!
//! Child environment is scrubbed the way upstream
//! `_build_safe_env` (`tools/mcp/transport.py:888-895,943-968`)
//! scrubs it: an allowlisted baseline (`PATH`, `HOME`, `USER`,
//! `LANG`, `LC_ALL`, `TERM`, `SHELL`, `TMPDIR`, plus `XDG_*`)
//! overlaid with the resolved config `env` only. Profile secrets
//! reach the child exclusively through the integration stage's
//! resolved [`McpServerConfig::env`]; the parent's full environment
//! is never inherited wholesale. Handlers take that resolved config
//! and read no secret-bearing environment themselves.
//!
//! Lifecycle: registration is lazy — it stores each enabled
//! server's resolved config and registers one placeholder proxy
//! tool per server (`mcp__<server>__call`), spawning nothing, so
//! an unreachable or slow server cannot block turn startup. The
//! first call to a server's proxy connects, handshakes, and
//! lists its tools under the client lock; the server's real
//! tools then register atomically (a sanitized-name collision
//! registers none of them and names the collision), and the
//! proxy call itself lists the discovered tools or invokes one
//! by raw name. A call that finds the server dead respawns it
//! once (spawn + handshake) and proceeds — the pre-call case
//! upstream proves replay-safe
//! (`_call_tool_racing_stdio_death`, `tools/mcp/handlers.py:511-560`).
//! Death mid-call, a timeout, or a failed respawn returns a
//! named error payload for that call; never a silent retry of a
//! possibly partially executed tool, and never fake success.
//! Dropping the last handler (e.g. dropping the registry) kills
//! the spawned server. Reader lines, the pending-message queue,
//! pipe writes, structured results, and tool discovery (pages,
//! tool count, and cumulative description/schema bytes across
//! pages — see the `MAX_*` constants) are all bounded during
//! I/O; oversize server output is a named error and the
//! connection respawns on the next call.
//!
//! Named unsupported surface: OAuth (a config selecting it is
//! handled by the integration stage, never by this crate).
//! Server `elicitation`
//! is implemented in [`server_requests`]: the `elicitation`
//! capability is advertised only when the server's injection
//! settings enable it and a host is bound, form answers are
//! collected through the snapshotted host and validated
//! before the reply goes back on the same connection, URL
//! mode and headless turns decline, and a late answer after
//! the deadline cancels. Server `sampling` is implemented
//! there too: the `sampling` capability is advertised only
//! when the server's sampling settings enable it and a host
//! is bound at handshake, and only a handshake that
//! negotiated sampling on both sides is answered (through
//! the snapshotted host, bounded and validated there, with
//! named JSON-RPC errors otherwise); unsolicited sampling
//! keeps the -32601 refusal — server `ping` is answered
//! success instead,
//! resources/prompts utility tools, OSV preflight
//! and managed-launcher PATH rewriting from upstream
//! `transport.py`. HTTP/SSE configs register the same lazy
//! placeholder as stdio (nothing connects at registration); the
//! HTTP wire connection itself is a separate stage, so a first
//! call to an HTTP server answers a named error and never fake
//! success.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex, RwLock, Weak};
use std::time::{Duration, Instant};

use hermes_contracts::{ContractsError, ContractsResult, ToolRegistry as _, ToolSpec};
use serde_json::{Value, json};

use crate::registry::{
    HermesToolRegistry, RegisteredTool, RegistrationOptions, ToolHandler, handler_fn,
    register_many_atomic, replace_owned_atomic,
};
use crate::spill::{sha256_hex, truncate_head_tail};

#[path = "mcp_tools/http.rs"]
mod http;
mod server_requests;

/// Server-initiated request host and per-server elicitation
/// and sampling injection for [`HermesToolRegistry::
/// register_mcp_tools_with_requests`] (D7a/D7b; see
/// [`server_requests`] for the host return contracts).
// `McpElicitationSettings`/`McpSamplingSettings` are named
// by callers building an injection (and by tests here); the
// lib build itself only reaches them through the
// `settings_for`/`sampling_settings_for` return types.
#[allow(unused_imports)]
pub use server_requests::{
    McpElicitationSettings, McpSamplingSettings, McpServerRequestInjection, McpServerRequests,
};

/// MCP protocol version offered in `initialize` (upstream
/// `LATEST_PROTOCOL_VERSION`, `tools/mcp/connection.py:1412`).
pub const MCP_PROTOCOL_VERSION: &str = "2025-03-26";
/// Default per-server timeout in seconds (upstream
/// `_DEFAULT_TOOL_TIMEOUT`, `tools/mcp/models.py:145`).
pub const DEFAULT_MCP_TOOL_TIMEOUT_SECS: u64 = 300;
/// Max `tools/list` pages followed (upstream `_MCP_LIST_MAX_PAGES`).
const MAX_LIST_PAGES: usize = 50;
/// Max tools accumulated across all discovery pages. The page
/// cap alone bounds nothing when a server returns many small
/// tools per page, so discovery also stops at this count.
const MAX_DISCOVERED_TOOLS: usize = 1024;
/// Cumulative accounted bytes of discovered tool names,
/// descriptions, and input schemas across all pages. A server
/// returning 50 pages of large schemas/descriptions is stopped
/// here long before the retained listing (and the proxy's
/// tool-list payload built from it) can grow without bound;
/// exceeding either budget is a named truncation error and no
/// tools from that listing are registered.
const MAX_DISCOVERY_BYTES: usize = 4 * 1024 * 1024;
/// Hard cap on one rendered MCP text result (upstream
/// `_MCP_HARD_RESULT_CAP_CHARS`, `tools/mcp/schema.py:487`).
const HARD_RESULT_CAP_CHARS: usize = 2_000_000;
/// Provider limit on generated tool names (upstream schema.py:177).
const NAME_MAX_CHARS: usize = 64;
/// Hex chars of the clamp hash suffix (upstream schema.py:178).
const NAME_HASH_CHARS: usize = 8;
/// Truncation bound for server-supplied error text in payloads.
const ERROR_TEXT_MAX_CHARS: usize = 500;
/// Bound on one NDJSON line from a server, enforced during the
/// read. Sized above the worst-case escaped rendering of a
/// max-size (2,000,000-char) text result (~12 MiB of `\uXXXX`);
/// a longer line is a named protocol failure and the connection
/// respawns on the next call.
const MAX_LINE_BYTES: usize = 16 * 1024 * 1024;
/// Bound on parsed messages queued by the reader thread while a
/// call is outstanding; the reader blocks (backpressure) past it
/// instead of buffering without limit.
const MAX_PENDING_MESSAGES: usize = 128;
/// Bound on one `structuredContent` value, by serialized JSON
/// bytes. Oversize structured content is a named error (never
/// truncated — a truncated JSON value would be a lie); text
/// results keep the upstream 2,000,000-char head/tail cap.
const MAX_STRUCTURED_CONTENT_BYTES: usize = 1_000_000;
/// Raw tool name of the lazy per-server proxy placeholder
/// registered at registration time (`mcp__<server>__call`). A
/// server listing a tool that sanitizes to the same prefixed
/// name collides with the placeholder and registers nothing.
const LAZY_PROXY_RAW_NAME: &str = "call";
/// Bounded `tools/list` refresh rounds spent at one RPC-safe
/// boundary after a `notifications/tools/list_changed`: enough
/// for the pending refresh plus one more when the refresh's own
/// listing is again followed by a change notification, without
/// letting a chatty server keep the client listing forever. A
/// bit still dirty when rounds run out stays pending for the
/// next boundary.
const MAX_REFRESH_ROUNDS: usize = 2;

/// Default HTTP connect timeout in seconds (upstream
/// `_DEFAULT_CONNECT_TIMEOUT`, `tools/mcp/models.py:74`).
pub const DEFAULT_MCP_CONNECT_TIMEOUT_SECS: u64 = 60;
/// Minimum idle HTTP/SSE read timeout in seconds (upstream
/// `_MIN_HTTP_READ_TIMEOUT`, `tools/mcp/transport.py`); the
/// effective read timeout is this floor raised to the server's
/// tool timeout when that is larger (`_resolve_http_read_timeout`).
pub const MIN_MCP_HTTP_READ_TIMEOUT_SECS: u64 = 300;

/// Idle HTTP/SSE read timeout for one server: at least
/// [`MIN_MCP_HTTP_READ_TIMEOUT_SECS`] seconds for idle streams,
/// raised to the tool timeout when larger (upstream
/// `_resolve_http_read_timeout`, `tools/mcp/transport.py`).
pub fn mcp_http_read_timeout(tool_timeout: Duration) -> Duration {
    tool_timeout.max(Duration::from_secs(MIN_MCP_HTTP_READ_TIMEOUT_SECS))
}

/// Resolved configuration for one MCP server, built by the
/// integration stage from profile config (`mcp_servers` entries:
/// stdio `command`/`args`/`env`, or HTTP `url` plus optional
/// `transport`/`headers`/`connect_timeout`, with `timeout`,
/// `enabled`/`disabled` — see upstream
/// `cli-config.yaml.example`). A non-empty `url` selects the HTTP
/// transport exactly as the upstream `"url" in config` predicate
/// (`tools/mcp/connection.py:_is_http`), even when `command` is
/// also set. This crate never reads profile files or secret
/// stores itself: the integration stage resolves every
/// `${VAR}` / `${env:VAR}` reference from the profile secret
/// view before this config exists.
#[derive(Clone, PartialEq)]
pub struct McpServerConfig {
    /// Logical server name; used in `mcp__{server}__{tool}` names.
    pub name: String,
    /// Program to spawn (stdio transport). Ignored when `url`
    /// selects the HTTP transport.
    pub command: String,
    /// Fixed arguments for `command`.
    pub args: Vec<String>,
    /// Environment overlaid on the scrubbed baseline for the child.
    pub env: BTreeMap<String, String>,
    /// Connect/handshake/list/call timeout for this server.
    pub timeout: Duration,
    /// Disabled servers register nothing (upstream
    /// `mcp_server_enabled`, `tools/mcp/models.py:245-249`).
    pub enabled: bool,
    /// HTTP/SSE endpoint, when the upstream config selected one.
    /// A non-empty value selects the HTTP transport at
    /// registration (lazy placeholder, no connection attempted).
    pub url: Option<String>,
    /// Explicit transport selector (`http`/`sse`/
    /// `streamable-http`/`streamable_http`/`stdio`), when set.
    /// With `url` set and no selector, the transport defaults
    /// to HTTP (streamable).
    pub transport: Option<String>,
    /// Request headers for the HTTP transport (string map only),
    /// already resolved from the profile secret view by the
    /// integration stage. Never printed by `Debug`.
    pub headers: BTreeMap<String, String>,
    /// HTTP connect timeout (upstream `connect_timeout`,
    /// default [`DEFAULT_MCP_CONNECT_TIMEOUT_SECS`] seconds).
    pub connect_timeout: Duration,
    /// Idle HTTP/SSE read timeout: [`mcp_http_read_timeout`] of
    /// `timeout` (300s floor, raised to the tool timeout).
    pub read_timeout: Duration,
    /// Upstream `strict_redirect_headers` (default `false`):
    /// configured auth headers are never forwarded across a
    /// redirect to a different origin in strict mode.
    pub strict_redirect_headers: bool,
    /// TLS certificate verification must stay on: `false`
    /// (`ssl_verify: false` in profile config) is refused by
    /// name at registration.
    pub ssl_verify: bool,
    /// Custom client certificate path (`client_cert` in profile
    /// config). Unsupported in this build: a `Some` value is
    /// refused by name at registration.
    pub client_cert: Option<String>,
    /// Custom client key path (`client_key` in profile config).
    /// Unsupported in this build: a `Some` value is refused by
    /// name at registration.
    pub client_key: Option<String>,
}

/// `scheme://userinfo@host` with the userinfo (often a
/// credential) stripped, for `Debug` output only.
fn debug_url_without_userinfo(url: &str) -> String {
    match url.split_once("://") {
        Some((scheme, rest)) => {
            let authority_end = rest.find('/').unwrap_or(rest.len());
            match rest[..authority_end].rsplit_once('@') {
                Some((_, host)) => format!("{scheme}://{host}{}", &rest[authority_end..]),
                None => url.to_owned(),
            }
        }
        None => url.to_owned(),
    }
}

/// Flatten config text echoed into a registration failure
/// (server, transport and header names): control characters
/// become spaces, whitespace collapses, capped at 80
/// characters, so a hostile config value cannot forge or
/// flood error lines.
fn mcp_notice_text(text: &str) -> String {
    text.chars()
        .map(|ch| if ch.is_control() { ' ' } else { ch })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(80)
        .collect()
}

impl std::fmt::Debug for McpServerConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // Header and env values are credentials (resolved
        // secrets): `Debug` shows their names only, never
        // values, and never URL userinfo.
        let header_names: Vec<&str> = self.headers.keys().map(String::as_str).collect();
        let env_names: Vec<&str> = self.env.keys().map(String::as_str).collect();
        let url = self.url.as_deref().map(debug_url_without_userinfo);
        f.debug_struct("McpServerConfig")
            .field("name", &self.name)
            .field("command", &self.command)
            .field("args", &self.args)
            .field("env_names", &env_names)
            .field("timeout", &self.timeout)
            .field("enabled", &self.enabled)
            .field("url", &url)
            .field("transport", &self.transport)
            .field("header_names", &header_names)
            .field("connect_timeout", &self.connect_timeout)
            .field("read_timeout", &self.read_timeout)
            .field("strict_redirect_headers", &self.strict_redirect_headers)
            .field("ssl_verify", &self.ssl_verify)
            .field("client_cert", &self.client_cert)
            .field("client_key", &self.client_key)
            .finish()
    }
}

impl McpServerConfig {
    /// A minimal enabled stdio config with the upstream default
    /// 300s timeout and no extra environment.
    pub fn new(name: impl Into<String>, command: impl Into<String>) -> Self {
        let timeout = Duration::from_secs(DEFAULT_MCP_TOOL_TIMEOUT_SECS);
        Self {
            name: name.into(),
            command: command.into(),
            args: Vec::new(),
            env: BTreeMap::new(),
            timeout,
            enabled: true,
            url: None,
            transport: None,
            headers: BTreeMap::new(),
            connect_timeout: Duration::from_secs(DEFAULT_MCP_CONNECT_TIMEOUT_SECS),
            read_timeout: mcp_http_read_timeout(timeout),
            strict_redirect_headers: false,
            ssl_verify: true,
            client_cert: None,
            client_key: None,
        }
    }

    /// Whether this config selects the HTTP transport: a
    /// non-empty `url`, or an explicit HTTP/SSE `transport`
    /// name. Mirrors the upstream `"url" in config` predicate
    /// plus its transport names (`connection.py:_run_http`).
    pub fn selects_http(&self) -> bool {
        http_transport_name(self.transport.as_deref()).is_some()
            || self
                .url
                .as_deref()
                .is_some_and(|url| !url.trim().is_empty())
    }
}

/// Normalized HTTP transport name (`http`, `sse`,
/// `streamable-http`, `streamable_http`) for a configured
/// `transport` value, matched case-insensitively with
/// surrounding whitespace ignored (`None` for `stdio`, empty,
/// absent, and unknown names).
fn http_transport_name(transport: Option<&str>) -> Option<String> {
    let normalized = transport?.trim().to_ascii_lowercase();
    match normalized.as_str() {
        "http" | "sse" | "streamable-http" | "streamable_http" => Some(normalized),
        _ => None,
    }
}

/// Effective HTTP transport for a config that selects HTTP: the
/// configured name when it names one, else `http` (the upstream
/// streamable-HTTP default in `_run_http`).
fn effective_http_transport(config: &McpServerConfig) -> String {
    http_transport_name(config.transport.as_deref()).unwrap_or_else(|| "http".to_string())
}

/// Whether one header name/value pair is wire-safe to carry:
/// the name is a non-empty token without separators, whitespace,
/// or controls, and the value carries no CR/LF/NUL or other
/// control characters (tab allowed, per HTTP field values).
fn http_header_is_valid(name: &str, value: &str) -> bool {
    let name_ok = !name.is_empty()
        && name.bytes().all(|b| {
            b.is_ascii_alphanumeric()
                || matches!(
                    b,
                    b'!' | b'#'
                        | b'$'
                        | b'%'
                        | b'&'
                        | b'\''
                        | b'*'
                        | b'+'
                        | b'-'
                        | b'.'
                        | b'^'
                        | b'_'
                        | b'`'
                        | b'|'
                        | b'~'
                )
        });
    let value_ok = value
        .bytes()
        .all(|b| b == b'\t' || (b >= 0x20 && b != 0x7f));
    name_ok && value_ok
}

/// Whether a configured header name collides with a
/// protocol-managed header: the session, protocol-version, and
/// host headers are set by the HTTP wire itself, so owner config
/// must not override them (matched case-insensitively,
/// ignoring surrounding whitespace).
fn http_header_is_reserved(name: &str) -> bool {
    matches!(
        name.trim().to_ascii_lowercase().as_str(),
        "mcp-session-id" | "mcp-protocol-version" | "host"
    )
}

/// Registration-time shape check for an HTTP endpoint: an
/// absolute `http`/`https` URL with a non-empty authority, no
/// userinfo, no fragment, and no whitespace or controls. The
/// full URL parse belongs to the HTTP wire stage; this refuses
/// values that can never name an MCP endpoint.
fn http_url_is_valid(url: &str) -> bool {
    if url.bytes().any(|b| b <= b' ' || b == 0x7f) || url.contains('#') {
        return false;
    }
    let Some((scheme, authority)) = url.split_once("://") else {
        return false;
    };
    if !scheme.eq_ignore_ascii_case("http") && !scheme.eq_ignore_ascii_case("https") {
        return false;
    }
    let host = authority.split(['/', '?']).next().unwrap_or_default();
    !host.is_empty() && !host.contains('@')
}

impl Default for McpServerConfig {
    fn default() -> Self {
        Self::new("", "")
    }
}

/// Replace every char outside `[A-Za-z0-9_]` with `_` (hyphens
/// included), ported from upstream `sanitize_mcp_name_component`
/// (`tools/mcp/schema.py:163-166`).
pub fn sanitize_mcp_name_component(value: &str) -> String {
    value
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '_' {
                ch
            } else {
                '_'
            }
        })
        .collect()
}

/// Registry name for one MCP tool: `mcp__<sanitizedServer>__<sanitizedTool>`,
/// clamped to 64 chars with a `_` + 8-hex sha256 suffix when longer,
/// ported from upstream `mcp_prefixed_tool_name`
/// (`tools/mcp/schema.py:182-193`). Handlers close over the raw wire
/// tool name, so clamping never affects dispatch.
pub fn mcp_prefixed_tool_name(server_name: &str, tool_name: &str) -> String {
    let full = format!(
        "mcp__{}__{}",
        sanitize_mcp_name_component(server_name),
        sanitize_mcp_name_component(tool_name)
    );
    if full.chars().count() <= NAME_MAX_CHARS {
        return full;
    }
    let suffix = format!("_{}", &sha256_hex(full.as_bytes())[..NAME_HASH_CHARS]);
    let keep = NAME_MAX_CHARS - suffix.len();
    let mut clamped: String = full.chars().take(keep).collect();
    clamped.push_str(&suffix);
    clamped
}

/// Root-level subset of upstream `_normalize_mcp_input_schema`
/// (`tools/mcp/schema.py:135-160`): guarantee `"type": "object"` and
/// a `properties` object at the root, prune dangling `required`
/// names. The full upstream pipeline (nullable-union collapsing,
/// `definitions`→`$defs` rewrite, annotation stripping) is deferred;
/// a non-object schema degrades to the empty object schema instead
/// of failing registration.
fn normalize_mcp_schema(schema: &Value) -> Value {
    let Value::Object(map) = schema else {
        return json!({"type": "object", "properties": {}});
    };
    let mut map = map.clone();
    let has_type = map
        .get("type")
        .and_then(Value::as_str)
        .is_some_and(|t| !t.is_empty());
    if !has_type && (map.contains_key("properties") || map.contains_key("required")) {
        map.insert("type".to_string(), json!("object"));
    }
    if map.get("type").and_then(Value::as_str) == Some("object") {
        if !map.get("properties").is_some_and(Value::is_object) {
            map.insert("properties".to_string(), json!({}));
        }
        if let (Some(required), Some(properties)) = (
            map.get("required").and_then(Value::as_array).cloned(),
            map.get("properties").and_then(Value::as_object).cloned(),
        ) {
            let pruned: Vec<Value> = required
                .into_iter()
                .filter(|r| r.as_str().is_some_and(|name| properties.contains_key(name)))
                .collect();
            map.insert("required".to_string(), Value::Array(pruned));
        }
    }
    Value::Object(map)
}

/// Accounted size of one JSON value for the discovery budget:
/// string bytes plus structural overhead, summed with
/// saturation so a hostile schema cannot wrap the counter.
/// Depth is bounded by the parser's own nesting limit.
fn json_accounted_bytes(value: &Value) -> usize {
    match value {
        Value::Null => 4,
        Value::Bool(b) => {
            if *b {
                4
            } else {
                5
            }
        }
        Value::Number(n) => n.to_string().len(),
        Value::String(s) => s.len() + 2,
        Value::Array(items) => items.iter().fold(2usize, |acc, item| {
            acc.saturating_add(json_accounted_bytes(item) + 1)
        }),
        Value::Object(map) => map.iter().fold(2usize, |acc, (key, val)| {
            acc.saturating_add(key.len() + 3 + json_accounted_bytes(val))
        }),
    }
}

/// One tool as listed by a server (`tools/list` entry shape kept
/// raw; specs are normalized at registration).
#[derive(Debug, Clone)]
struct ListedTool {
    raw_name: String,
    description: Option<String>,
    schema: Value,
    read_only_hint: bool,
}

/// Baseline keys a stdio child may inherit (upstream
/// `_SAFE_ENV_KEYS`, `tools/mcp/transport.py:888`), plus `XDG_*`:
/// everything else from the parent environment — API keys included —
/// is withheld unless the resolved config lists it.
const SAFE_ENV_KEYS: [&str; 8] = [
    "PATH", "HOME", "USER", "LANG", "LC_ALL", "TERM", "SHELL", "TMPDIR",
];

/// Scrubbed child environment: the allowlisted baseline overlaid
/// with the resolved config `env` (config wins), mirroring upstream
/// `_build_safe_env` (`tools/mcp/transport.py:943-968`) minus its
/// secret-source injection, which belongs to the integration
/// stage's resolved config in this port.
fn build_child_env(config_env: &BTreeMap<String, String>) -> BTreeMap<String, String> {
    let mut env: BTreeMap<String, String> = BTreeMap::new();
    for key in SAFE_ENV_KEYS {
        if let Some(value) = std::env::var_os(key) {
            env.insert(key.to_string(), value.to_string_lossy().into_owned());
        }
    }
    for (key, value) in std::env::vars_os() {
        let key = key.to_string_lossy().into_owned();
        if key.starts_with("XDG_") {
            env.insert(key, value.to_string_lossy().into_owned());
        }
    }
    for (key, value) in config_env {
        env.insert(key.clone(), value.clone());
    }
    env
}

/// Expand a leading `~/` (or bare `~`) against the child's `HOME`,
/// mirroring upstream `os.path.expanduser` in
/// `_resolve_stdio_command`. Other `~user` forms stay literal.
fn expand_home(command: &str, home: Option<&str>) -> String {
    let Some(home) = home else {
        return command.to_string();
    };
    if command == "~" {
        return home.to_string();
    }
    if let Some(rest) = command.strip_prefix("~/") {
        return format!("{home}/{rest}");
    }
    command.to_string()
}

fn is_executable_file(path: &std::path::Path) -> bool {
    let Ok(metadata) = std::fs::metadata(path) else {
        return false;
    };
    if !metadata.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        metadata.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// Resolve a bare command name against the child env's `PATH` only
/// (upstream `_resolve_stdio_command`, `tools/mcp/transport.py:1111+`):
/// a name that resolves nowhere the child could itself resolve it
/// stays as-written so the spawn failure names it honestly. Managed
/// launchers (`npx`/`uvx` toolchain dirs) and PATH prepending are
/// deferred; an absolute or slashed command is the config's choice.
fn resolve_program(command: &str, env: &BTreeMap<String, String>) -> String {
    let expanded = expand_home(command, env.get("HOME").map(String::as_str));
    if expanded.contains('/') || expanded.contains('\\') {
        return expanded;
    }
    if let Some(path) = env.get("PATH") {
        for dir in std::env::split_paths(path) {
            let candidate = dir.join(&expanded);
            if is_executable_file(&candidate) {
                return candidate.to_string_lossy().into_owned();
            }
        }
    }
    expanded
}

fn bearer_regex() -> &'static regex::Regex {
    static RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    RE.get_or_init(|| regex::Regex::new(r"(?i)(bearer)\s+\S+").expect("bearer pattern compiles"))
}

fn secret_regex() -> &'static regex::Regex {
    static RE: std::sync::OnceLock<regex::Regex> = std::sync::OnceLock::new();
    RE.get_or_init(|| {
        regex::Regex::new(
            concat!(
                r"(?P<prefix>(?:api[_-]?key|access[_-]?token|auth[_-]?token|token|secret|password|passwd|authorization)\s*[:=]\s*)\S+",
                r"|(?P<jwt>[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,})",
                r"|(?P<known>\b(?:sk-[A-Za-z0-9_-]{8,}|ghp_[A-Za-z0-9]{8,}|github_pat_[A-Za-z0-9_]+|AKIA[A-Z0-9]{12,}|xox[baprs]-[A-Za-z0-9-]{8,}|AIza[A-Za-z0-9_-]{10,}))",
                r"|(?P<run>[A-Za-z0-9+/=_-]{32,})",
            ),
        )
        .expect("secret pattern compiles")
    })
}

/// Whether a long `[A-Za-z0-9+/=_-]` run is token-shaped (both
/// letters and digits present) rather than an ordinary long word.
fn is_token_shaped(run: &str) -> bool {
    run.len() >= 32
        && run.bytes().any(|b| b.is_ascii_digit())
        && run.bytes().any(|b| b.is_ascii_alphabetic())
}

/// Scrub credential-shaped substrings from server-supplied text
/// before it reaches a payload (upstream `_sanitize_error`,
/// `tools/mcp/models.py:191-194`): `Bearer <token>`, `key=value`
/// credential assignments, known token prefixes (`sk-`, `ghp_`,
/// `AKIA`, …), JWT-shaped triples, and long token-shaped runs
/// all become `[REDACTED]`. Ordinary prose without those shapes
/// is preserved.
fn redact_secrets(text: &str) -> String {
    let after_bearer = bearer_regex().replace_all(text, "${1} [REDACTED]");
    secret_regex()
        .replace_all(&after_bearer, |caps: &regex::Captures| {
            if let Some(prefix) = caps.name("prefix") {
                format!("{}[REDACTED]", prefix.as_str())
            } else if caps.name("jwt").is_some() || caps.name("known").is_some() {
                "[REDACTED]".to_string()
            } else {
                let run = caps.name("run").expect("run branch").as_str();
                if is_token_shaped(run) {
                    "[REDACTED]".to_string()
                } else {
                    run.to_string()
                }
            }
        })
        .into_owned()
}

/// Bound server-supplied error text for payloads: credential
/// patterns scrubbed first (see [`redact_secrets`]), then the
/// result bounded to [`ERROR_TEXT_MAX_CHARS`] chars.
fn short_error(text: &str) -> String {
    let redacted = redact_secrets(text.trim());
    if redacted.chars().count() <= ERROR_TEXT_MAX_CHARS {
        return redacted;
    }
    let head: String = redacted.chars().take(ERROR_TEXT_MAX_CHARS).collect();
    format!("{head}…")
}

/// Why one request/response exchange failed. `Message` carries a
/// fully named failure (JSON-RPC error, protocol violation);
/// `Died`/`Timeout` are classified at the call site, which knows
/// the phase (connect vs list vs call) worth naming.
enum RpcFailure {
    Message(String),
    Died(String),
    Timeout,
}

/// One live connection's transport: a spawned stdio child with
/// its line writer, or an HTTP worker on the serving runtime (see
/// [`http`]). Both share the bounded inbound queue and the
/// ID-matching [`Conn::exchange`] below. No `Debug`: the HTTP half
/// holds the endpoint URL and configured credentials.
enum Wire {
    Stdio {
        child: Option<Child>,
        writer: Option<Arc<Mutex<BufWriter<ChildStdin>>>>,
    },
    Http(http::HttpWire),
}

/// Per-call sampling inputs for [`Conn::exchange_inner`]:
/// the host snapshot (when policy enables sampling for the
/// server) and whether this connection's handshake
/// negotiated sampling on both sides.
struct SamplingCall<'a> {
    access: Option<&'a server_requests::SamplingAccess>,
    negotiated: bool,
}

/// One live connection: transport plus the receiver half of the
/// bounded inbound queue (a reader thread owning the child's
/// stdout for stdio, the HTTP worker for HTTP). Calls are
/// serialized by [`McpClient`]'s state lock, so at most one
/// exchange is outstanding per connection (upstream holds an RPC
/// lock per server for stdio too).
struct Conn {
    server_name: String,
    wire: Wire,
    rx: Receiver<Result<Value, String>>,
    next_id: u64,
}

impl Conn {
    fn alloc_id(&mut self) -> Value {
        self.next_id = self.next_id.wrapping_add(1).max(1);
        json!(self.next_id)
    }

    /// Write one message bounded by `deadline`: the blocking
    /// pipe write runs on its own thread and the caller waits at
    /// most the remaining budget, so a server that never reads
    /// its stdin cannot hold a call past its deadline on the
    /// write side either. On timeout the caller kills the
    /// connection, which breaks the pipe and frees the writer
    /// thread with an error. The HTTP wire instead admits the
    /// message into its bounded outbound queue (waiting at most
    /// the same remaining budget); the reply arrives on the
    /// shared inbound queue `exchange` drains.
    fn write_message(&mut self, value: &Value, deadline: Instant) -> Result<(), RpcFailure> {
        if let Wire::Http(http) = &self.wire {
            return http.send(value, deadline, &self.server_name);
        }
        let Wire::Stdio { writer, .. } = &self.wire else {
            unreachable!("http wire returned above");
        };
        let writer = writer
            .clone()
            .ok_or_else(|| RpcFailure::Died("stdin writer missing".to_string()))?;
        let line = value.to_string();
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(RpcFailure::Timeout);
        }
        let (tx, rx) = std::sync::mpsc::channel::<Result<(), String>>();
        std::thread::Builder::new()
            .name(format!("mcp-writer-{}", self.server_name))
            .spawn(move || {
                let result = match writer.lock() {
                    Ok(mut w) => w
                        .write_all(line.as_bytes())
                        .and_then(|()| w.write_all(b"\n"))
                        .and_then(|()| w.flush())
                        .map_err(|e| e.to_string()),
                    Err(_) => Err("mcp stdin writer lock poisoned".to_string()),
                };
                let _ = tx.send(result);
            })
            .map_err(|e| {
                RpcFailure::Died(format!(
                    "mcp server '{}' failed to start writer thread: {e}",
                    self.server_name
                ))
            })?;
        match rx.recv_timeout(remaining) {
            Ok(Ok(())) => Ok(()),
            Ok(Err(detail)) => Err(RpcFailure::Died(format!(
                "writing to mcp server '{}' stdin failed: {detail}",
                self.server_name
            ))),
            Err(RecvTimeoutError::Timeout) => Err(RpcFailure::Timeout),
            Err(_) => Err(RpcFailure::Died(format!(
                "writing to mcp server '{}' stdin failed: writer thread vanished",
                self.server_name
            ))),
        }
    }

    /// Send one request and await its matching response before
    /// `deadline`, with no server-request host bound (the
    /// handshake path): server `elicitation/create` and
    /// `sampling/createMessage` keep the -32601 refusal there
    /// (nothing is negotiated until the handshake completes).
    fn exchange(
        &mut self,
        method: &str,
        params: Value,
        deadline: Instant,
        saw_list_changed: &mut bool,
    ) -> Result<Value, RpcFailure> {
        self.exchange_inner(
            method,
            params,
            deadline,
            saw_list_changed,
            None,
            SamplingCall {
                access: None,
                negotiated: false,
            },
        )
    }

    /// Send one request and await its matching response before
    /// `deadline`. Inbound messages are routed by shape before
    /// the response match: a message carrying both `method` and
    /// `id` is a server-initiated request — `ping` is answered
    /// `{"jsonrpc":"2.0","id":id,"result":{}}` with the numeric
    /// or string id preserved exactly; `elicitation/create` is
    /// answered through the per-call host snapshot in
    /// `elicitation` when one is bound (see
    /// [`server_requests::handle_elicitation`]) and keeps the
    /// -32601 refusal when none is; `sampling/createMessage`
    /// is answered through the per-call snapshot in
    /// `sampling` (see [`server_requests::handle_sampling`],
    /// whose named failures become the JSON-RPC `error`)
    /// only when the handshake negotiated sampling
    /// (`sampling.negotiated`) and keeps the -32601 refusal
    /// otherwise, including during the handshake itself; any
    /// other method keeps a
    /// -32601 method-not-found whose text names only the
    /// flattened method (never an echoed parameter blob); a
    /// message carrying only `method` is a notification —
    /// `notifications/tools/list_changed` sets
    /// `saw_list_changed` (duplicates coalesce into the one bit),
    /// while prompts/resources list-change, progress, and
    /// logging notifications are dropped here: this client
    /// exposes no prompt/resource caches to refresh, and raw
    /// server logs never reach model-visible results. Stale
    /// responses (ids not matching the outstanding request) are
    /// skipped. The host callback runs on this call's blocking
    /// thread under the per-client state lock only — never
    /// under the global registry lock, which is taken solely
    /// for the atomic catalogue writes after I/O completes.
    fn exchange_inner(
        &mut self,
        method: &str,
        params: Value,
        deadline: Instant,
        saw_list_changed: &mut bool,
        elicitation: Option<&server_requests::ElicitationAccess>,
        sampling: SamplingCall<'_>,
    ) -> Result<Value, RpcFailure> {
        let id = self.alloc_id();
        self.write_message(
            &json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": method,
                "params": params,
            }),
            deadline,
        )?;
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(RpcFailure::Timeout);
            }
            match self.rx.recv_timeout(remaining) {
                Ok(Ok(message)) => {
                    if let Some(server_method) = message.get("method").and_then(Value::as_str) {
                        if let Some(request_id) = message.get("id").cloned() {
                            // Server-initiated request: `ping`
                            // succeeds with an empty result;
                            // anything else keeps -32601. The
                            // method name is flattened and capped
                            // and parameters are never echoed, so
                            // a hostile request cannot smuggle
                            // uncontrolled text into the reply.
                            let refusal = |request_id: &Value| {
                                json!({
                                    "jsonrpc": "2.0",
                                    "id": request_id,
                                    "error": {
                                        "code": -32601,
                                        "message": format!(
                                            "client does not support server-initiated request '{}'",
                                            mcp_notice_text(server_method)
                                        ),
                                    },
                                })
                            };
                            let reply = if server_method == "ping" {
                                json!({
                                    "jsonrpc": "2.0",
                                    "id": request_id,
                                    "result": {},
                                })
                            } else if server_method == "elicitation/create" {
                                match elicitation {
                                    Some(access) => json!({
                                        "jsonrpc": "2.0",
                                        "id": request_id,
                                        "result": server_requests::handle_elicitation(
                                            &self.server_name,
                                            message.get("params").unwrap_or(&Value::Null),
                                            access,
                                            deadline,
                                        ),
                                    }),
                                    None => refusal(&request_id),
                                }
                            } else if server_method == "sampling/createMessage" {
                                match (sampling.negotiated, sampling.access) {
                                    (true, Some(access)) => match server_requests::handle_sampling(
                                        &self.server_name,
                                        message.get("params").unwrap_or(&Value::Null),
                                        access,
                                        deadline,
                                    ) {
                                        Ok(result) => json!({
                                            "jsonrpc": "2.0",
                                            "id": request_id,
                                            "result": result,
                                        }),
                                        Err(error) => json!({
                                            "jsonrpc": "2.0",
                                            "id": request_id,
                                            "error": {
                                                "code": error.code,
                                                "message": error.message,
                                            },
                                        }),
                                    },
                                    _ => refusal(&request_id),
                                }
                            } else {
                                refusal(&request_id)
                            };
                            let _ = self.write_message(&reply, deadline);
                        } else if server_method == "notifications/tools/list_changed" {
                            // Coalesced by construction: the bit
                            // stays set no matter how many arrive.
                            *saw_list_changed = true;
                        }
                        // Remaining notifications (prompts and
                        // resources list-change, progress,
                        // logging) need no reply and no catalogue
                        // action here; raw logs are dropped, never
                        // forwarded into a model-visible result.
                        continue;
                    }
                    match message.get("id") {
                        Some(response_id) if *response_id == id => {
                            if let Some(error) = message.get("error") {
                                let code = error.get("code").map(|c| c.to_string());
                                let detail = error
                                    .get("message")
                                    .and_then(Value::as_str)
                                    .unwrap_or("unknown JSON-RPC error");
                                return Err(RpcFailure::Message(format!(
                                    "mcp server '{}' {method} failed{}: {}",
                                    self.server_name,
                                    code.map(|c| format!(" (error {c})")).unwrap_or_default(),
                                    short_error(detail),
                                )));
                            }
                            return Ok(message.get("result").cloned().unwrap_or(Value::Null));
                        }
                        _ => continue,
                    }
                }
                Ok(Err(detail)) => return Err(RpcFailure::Died(detail)),
                Err(RecvTimeoutError::Timeout) => return Err(RpcFailure::Timeout),
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(RpcFailure::Died(format!(
                        "mcp server '{}' closed stdout (process exited)",
                        self.server_name
                    )));
                }
            }
        }
    }
}

/// Read one NDJSON line, stopping accumulation the moment more
/// than `cap` bytes arrive without a newline: the bound is
/// enforced during the read. `Ok(None)` is clean EOF; `Err`
/// carries the named failure (oversize line or I/O error).
/// A final unterminated line at EOF is returned whole.
fn read_line_capped<R: BufRead>(
    reader: &mut R,
    cap: usize,
    server_name: &str,
) -> Result<Option<String>, String> {
    let mut buf: Vec<u8> = Vec::new();
    loop {
        let (take_n, has_newline, is_eof) = match reader.fill_buf() {
            Ok(chunk) => {
                if chunk.is_empty() {
                    (0, false, true)
                } else {
                    let upto = chunk
                        .iter()
                        .position(|b| *b == b'\n')
                        .map(|p| p + 1)
                        .unwrap_or(chunk.len());
                    let has_newline = chunk[upto - 1] == b'\n';
                    buf.extend_from_slice(&chunk[..upto]);
                    (upto, has_newline, false)
                }
            }
            Err(e) => {
                return Err(format!(
                    "reading mcp server '{server_name}' stdout failed: {e}"
                ));
            }
        };
        reader.consume(take_n);
        if is_eof {
            return Ok(if buf.is_empty() {
                None
            } else {
                Some(String::from_utf8_lossy(&buf).into_owned())
            });
        }
        if buf.len() > cap {
            return Err(format!(
                "mcp server '{server_name}' emitted a line exceeding the \
                 {cap}-byte cap; connection reset"
            ));
        }
        if has_newline {
            return Ok(Some(String::from_utf8_lossy(&buf).into_owned()));
        }
    }
}

/// Close stdin (the server sees EOF), kill, and reap the child.
/// After SIGKILL the direct child cannot linger; a grandchild
/// holding the pipes keeps only the detached reader thread, which
/// exits at EOF. For HTTP, stop the worker (dropping the wire
/// then fires the once-only farewell session DELETE).
fn shutdown_conn(conn: Conn) {
    match conn.wire {
        Wire::Http(mut http) => http.shutdown(),
        Wire::Stdio { child, writer } => {
            drop(writer);
            if let Some(mut child) = child {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }
}

/// Run the `initialize` handshake shared by both transports: an
/// `initialize` request at protocol [`MCP_PROTOCOL_VERSION`]
/// with empty capabilities, then a `notifications/initialized`
/// notification, all under the caller's `deadline` (writes
/// included). Returns the initialize result; any failure carries
/// the fully named error and the caller drops the half-open
/// connection.
fn initialize_handshake(
    conn: &mut Conn,
    server_name: &str,
    timeout: Duration,
    deadline: Instant,
) -> Result<Value, String> {
    initialize_handshake_caps(conn, server_name, timeout, deadline, json!({}))
}

/// [`initialize_handshake`] with explicit client capabilities:
/// the stdio connect passes `{"elicitation": {}}` only when
/// elicitation is enabled for the server and a host is bound
/// (D7a) and `{"sampling": …}` only when sampling is enabled
/// and a host is bound (D7b); the HTTP connect keeps the
/// shared empty-capabilities handshake in this stage.
fn initialize_handshake_caps(
    conn: &mut Conn,
    server_name: &str,
    timeout: Duration,
    deadline: Instant,
    capabilities: Value,
) -> Result<Value, String> {
    // A list_changed during the handshake needs no bit: the
    // tools/list discovery that follows it reads current state.
    let mut saw_list_changed = false;
    let outcome = conn
        .exchange(
            "initialize",
            json!({
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": capabilities,
                "clientInfo": {
                    "name": "hermes-agent",
                    "version": env!("CARGO_PKG_VERSION"),
                },
            }),
            deadline,
            &mut saw_list_changed,
        )
        .and_then(|result| {
            if result.is_object() {
                conn.write_message(
                    &json!({
                        "jsonrpc": "2.0",
                        "method": "notifications/initialized",
                    }),
                    deadline,
                )
                .map(|()| result)
            } else {
                Err(RpcFailure::Message(format!(
                    "mcp server '{server_name}' initialize returned a non-object result: {}",
                    short_error(&result.to_string())
                )))
            }
        });
    match outcome {
        Ok(result) => Ok(result),
        Err(RpcFailure::Message(detail)) => Err(detail),
        Err(RpcFailure::Died(detail)) => Err(format!(
            "mcp server '{server_name}' died during initialize handshake: {detail}"
        )),
        Err(RpcFailure::Timeout) => Err(format!(
            "mcp server '{server_name}' initialize timed out after {timeout:?}"
        )),
    }
}

/// Injected OAuth bearer source for HTTP MCP servers (plan 08
/// D4b): the agent-side profile store implements this seam so
/// this crate never reads profile token files itself. The
/// HTTP wire calls [`McpHttpAuth::bearer`] with the configured
/// server URL before each request (and once more with
/// `after_401: true` when the server answers 401 before any
/// tool execution) and sends the returned token as
/// `Authorization: Bearer …` to that validated MCP origin
/// only. `Ok(None)` sends no bearer header. Implementations
/// must keep tokens and failure details out of their error
/// strings: errors surface (flattened and capped) in tool
/// error payloads, so a failure reads as an authorization
/// failure by name, never with credential material. When an
/// auth source is bound it owns the `Authorization` header: a
/// statically configured `Authorization` header is dropped at
/// connect time in favor of the injected bearer.
#[async_trait::async_trait]
pub trait McpHttpAuth: Send + Sync {
    /// Resolve the current bearer token for `server_url` (the
    /// configured MCP endpoint URL as written in profile
    /// config). With `after_401`, the previously returned
    /// token was rejected by the server: invalidate and/or
    /// refresh once and return the successor.
    async fn bearer(&self, server_url: &str, after_401: bool) -> Result<Option<String>, String>;
}

/// HTTP transport settings carried from the resolved config to
/// the client. Registration connects nothing; the HTTP wire
/// stage consumes these settings when it opens the connection.
#[derive(Clone)]
struct HttpSettings {
    url: String,
    /// Effective transport name (`http` default, `sse`, or a
    /// streamable-HTTP spelling).
    transport: String,
    headers: BTreeMap<String, String>,
    connect_timeout: Duration,
    read_timeout: Duration,
    /// Trivially satisfied in D1: the wire never follows
    /// redirects at all, so configured headers can never leak
    /// across origins. D4's OAuth flows consume the flag.
    #[allow(dead_code)]
    strict_redirect_headers: bool,
    /// Injected OAuth bearer source (D4b), when the caller
    /// bound one at registration. Clone shares the source.
    auth: Option<Arc<dyn McpHttpAuth>>,
}

/// Spawn details for one server, copied out of its resolved config
/// so respawns reuse the exact same launch. `http` set means the
/// config selected the HTTP transport and `command` is unused.
/// No `Debug`: `http.headers` are resolved credentials.
#[derive(Clone)]
struct SpawnSpec {
    name: String,
    command: String,
    args: Vec<String>,
    env: BTreeMap<String, String>,
    timeout: Duration,
    /// D7a elicitation gate for this server (upstream
    /// `mcp_servers.<name>.elicitation.enabled`): caps are
    /// advertised and elicitation answered only when set.
    elicitation_enabled: bool,
    /// D7a elicitation timeout (upstream `elicitation.timeout`,
    /// default 300s), capped by the eliciting call's RPC
    /// deadline at handle time.
    elicitation_timeout: Duration,
    /// D7b sampling settings for this server (upstream
    /// `mcp_servers.<name>.sampling`, normalized at
    /// registration): caps are advertised and sampling is
    /// answered only when enabled.
    sampling: server_requests::McpSamplingSettings,
    /// Shared monotonic-clock sampling rate state (admitted
    /// request instants, rolling 60s window) and consecutive
    /// tool-round counter, cloned into each per-call
    /// [`server_requests::SamplingAccess`] snapshot so limits
    /// hold across calls.
    sampling_rate: Arc<Mutex<VecDeque<Instant>>>,
    sampling_tool_rounds: Arc<Mutex<usize>>,
    /// Shared host slot snapshotted per call: a later turn
    /// swaps the current host in without re-registering, and
    /// an in-flight call keeps the snapshot it started with.
    server_requests: Arc<Mutex<Option<Arc<dyn McpServerRequests>>>>,
    http: Option<HttpSettings>,
    /// Tokio handle of the runtime serving the current call,
    /// captured by the async handlers before they hop to
    /// `spawn_blocking` (which runs without a runtime context).
    /// The HTTP wire spawns its worker on it; stdio ignores it.
    call_handle: Arc<Mutex<Option<tokio::runtime::Handle>>>,
}

struct ClientState {
    conn: Option<Conn>,
    dead_reason: Option<String>,
    /// Whether the live connection's handshake negotiated
    /// sampling (this client advertised it because policy
    /// enabled it and a host was bound, and the server
    /// declared it back). Unsolicited sampling on a
    /// connection without this bit keeps -32601.
    sampling_negotiated: bool,
    /// Tools discovered by the first successful `tools/list`;
    /// `None` until lazy discovery runs. A failed discovery
    /// (connect or list) leaves this unset so the next call
    /// retries discovery from scratch.
    discovered: Option<Vec<ListedTool>>,
    /// Per-connection dirty bit: a
    /// `notifications/tools/list_changed` arrived (duplicates
    /// coalesce into this one bit) and the registered catalogue
    /// is stale. Cleared when a refresh round starts; restored
    /// when that round fails or is again followed by a change
    /// notification, so a later RPC-safe boundary retries.
    list_changed: bool,
}

/// One MCP server's client. The blocking core runs on
/// `spawn_blocking` threads from the async handlers (registration
/// itself spawns nothing — discovery is lazy, on first call).
/// `Drop` kills the spawned server, so dropping the registry
/// (its handlers hold the last `Arc`) leaves no orphan processes.
struct McpClient {
    spec: SpawnSpec,
    state: Mutex<ClientState>,
}

impl Drop for McpClient {
    fn drop(&mut self) {
        if let Ok(mut state) = self.state.lock()
            && let Some(conn) = state.conn.take()
        {
            shutdown_conn(conn);
        }
    }
}

impl McpClient {
    fn new(spec: SpawnSpec) -> Self {
        Self {
            spec,
            state: Mutex::new(ClientState {
                conn: None,
                dead_reason: None,
                sampling_negotiated: false,
                discovered: None,
                list_changed: false,
            }),
        }
    }

    /// Snapshot the elicitation surface for one call: `None`
    /// when elicitation is disabled for this server (handshake
    /// advertises nothing and elicitation keeps -32601);
    /// otherwise the currently bound host (possibly `None`
    /// for a headless turn, which declines) plus the
    /// configured timeout.
    fn elicitation_access(&self) -> Option<server_requests::ElicitationAccess> {
        if !self.spec.elicitation_enabled {
            return None;
        }
        let host = self
            .spec
            .server_requests
            .lock()
            .ok()
            .and_then(|slot| slot.clone());
        Some(server_requests::ElicitationAccess {
            host,
            timeout: self.spec.elicitation_timeout,
        })
    }

    /// Snapshot the sampling surface for one call: `None`
    /// when sampling is disabled for this server (handshake
    /// advertises nothing and sampling keeps -32601);
    /// otherwise the currently bound host (possibly `None`
    /// for a headless turn, which answers a named host error
    /// when sampling was negotiated) plus the normalized
    /// settings and the shared rate/round state.
    fn sampling_access(&self) -> Option<server_requests::SamplingAccess> {
        if !self.spec.sampling.enabled {
            return None;
        }
        let host = self
            .spec
            .server_requests
            .lock()
            .ok()
            .and_then(|slot| slot.clone());
        Some(server_requests::SamplingAccess {
            host,
            settings: self.spec.sampling.clone(),
            rate: Arc::clone(&self.spec.sampling_rate),
            tool_rounds: Arc::clone(&self.spec.sampling_tool_rounds),
        })
    }

    /// Spawn the server and run the `initialize` handshake:
    /// `initialize` request at protocol [`MCP_PROTOCOL_VERSION`]
    /// with the elicitation capability only when enabled and a
    /// host is bound, and the sampling capability only when
    /// sampling is enabled and a host is bound (with its
    /// `tools` sub-capability only when client tools are
    /// exposed), then `notifications/initialized`. Returns
    /// the connection plus whether the handshake negotiated
    /// sampling on both sides (advertised here and declared
    /// in the server's result capabilities).
    /// The handshake shares the caller's `deadline` (set at call
    /// start), writes included. Any failure kills the
    /// half-started child and returns a named error. HTTP
    /// configs delegate to [`http::connect_http`], which runs the
    /// shared empty-capabilities handshake over the HTTP worker
    /// in this stage (unsolicited HTTP elicitation is still
    /// answered through the call snapshot, while HTTP sampling
    /// stays unnegotiated and keeps -32601 until that wire
    /// advertises capabilities).
    fn connect(&self, deadline: Instant) -> Result<(Conn, bool), String> {
        let name = &self.spec.name;
        if self.spec.http.is_some() {
            return http::connect_http(&self.spec, deadline).map(|conn| (conn, false));
        }
        let env = build_child_env(&self.spec.env);
        let program = resolve_program(&self.spec.command, &env);
        let mut command = Command::new(&program);
        command
            .args(&self.spec.args)
            .env_clear()
            .envs(env.iter().map(|(k, v)| (k.as_str(), v.as_str())))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        let mut child = command
            .spawn()
            .map_err(|e| format!("mcp server '{name}' failed to spawn '{program}': {e}"))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| format!("mcp server '{name}' stdin missing after spawn"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| format!("mcp server '{name}' stdout missing after spawn"))?;
        let (tx, rx) = std::sync::mpsc::sync_channel::<Result<Value, String>>(MAX_PENDING_MESSAGES);
        let reader_name = name.clone();
        std::thread::Builder::new()
            .name(format!("mcp-reader-{reader_name}"))
            .spawn(move || {
                let mut reader = BufReader::new(stdout);
                loop {
                    match read_line_capped(&mut reader, MAX_LINE_BYTES, &reader_name) {
                        Ok(None) => break,
                        Ok(Some(line)) => {
                            let trimmed = line.trim();
                            if trimmed.is_empty() {
                                continue;
                            }
                            let parsed = serde_json::from_str::<Value>(trimmed).map_err(|e| {
                                format!("invalid JSON line from mcp server '{reader_name}': {e}")
                            });
                            if tx.send(parsed).is_err() {
                                break;
                            }
                        }
                        Err(detail) => {
                            // Oversize line / read failure: deliver
                            // the named error once, then stop — the
                            // stream position is unrecoverable and
                            // the caller resets the connection.
                            let _ = tx.send(Err(detail));
                            break;
                        }
                    }
                }
            })
            .map_err(|e| format!("mcp server '{name}' failed to start reader thread: {e}"))?;
        let mut conn = Conn {
            server_name: name.clone(),
            wire: Wire::Stdio {
                child: Some(child),
                writer: Some(Arc::new(Mutex::new(BufWriter::new(stdin)))),
            },
            rx,
            next_id: 0,
        };
        let mut capabilities = serde_json::Map::new();
        if let Some(access) = self.elicitation_access()
            && access.host.is_some()
        {
            capabilities.insert("elicitation".to_string(), json!({}));
        }
        let mut sampling_advertised = false;
        if let Some(access) = self.sampling_access()
            && access.host.is_some()
        {
            sampling_advertised = true;
            let sampling_caps = if access.settings.expose_client_tools {
                json!({"tools": {}})
            } else {
                json!({})
            };
            capabilities.insert("sampling".to_string(), sampling_caps);
        }
        let capabilities = Value::Object(capabilities);
        match initialize_handshake_caps(&mut conn, name, self.spec.timeout, deadline, capabilities)
        {
            Ok(result) => {
                let sampling_negotiated = sampling_advertised
                    && result
                        .pointer("/capabilities/sampling")
                        .is_some_and(|declared| !declared.is_null());
                Ok((conn, sampling_negotiated))
            }
            Err(detail) => {
                shutdown_conn(conn);
                Err(detail)
            }
        }
    }

    /// Return the live connection and its negotiated-sampling
    /// bit, respawning once when none exists
    /// (first use, or lazy respawn after a death on an earlier
    /// call) under the caller's `deadline`. A failed respawn is a
    /// named error carrying the previous death reason when one is
    /// known; it never loops, and the next call simply retries.
    fn ensure_conn<'a>(
        &self,
        state: &'a mut ClientState,
        deadline: Instant,
    ) -> Result<(&'a mut Conn, bool), String> {
        if state.conn.is_none() {
            match self.connect(deadline) {
                Ok((conn, sampling_negotiated)) => {
                    state.conn = Some(conn);
                    state.sampling_negotiated = sampling_negotiated;
                    state.dead_reason = None;
                }
                Err(detail) => {
                    let previous = state
                        .dead_reason
                        .as_deref()
                        .map(|reason| format!(" (previous failure: {reason})"))
                        .unwrap_or_default();
                    return Err(format!(
                        "mcp server '{}' is unavailable: respawn failed: {detail}{previous}",
                        self.spec.name
                    ));
                }
            }
        }
        let negotiated = state.sampling_negotiated;
        Ok((
            state.conn.as_mut().expect("conn present after ensure"),
            negotiated,
        ))
    }

    /// Kill and forget the connection, remembering why for the
    /// next call's error context.
    fn forget_conn(state: &mut ClientState, reason: String) {
        if let Some(conn) = state.conn.take() {
            shutdown_conn(conn);
        }
        state.sampling_negotiated = false;
        state.dead_reason = Some(reason);
    }

    /// `tools/list` across all pages (cursor pagination, capped at
    /// [`MAX_LIST_PAGES`] pages, [`MAX_DISCOVERED_TOOLS`] tools, and
    /// [`MAX_DISCOVERY_BYTES`] accounted bytes of names, descriptions,
    /// and schemas, cumulative across pages) under the caller's
    /// `deadline` — connect, handshake, every page, and every write
    /// share the one call-start budget. Exceeding a discovery budget
    /// truncates discovery with a named error before the next entry
    /// is retained. `saw_list_changed` reports a
    /// `notifications/tools/list_changed` drained during the
    /// listing (the listing just read may already be stale).
    /// Caller holds the state lock.
    fn list_blocking_locked(
        &self,
        state: &mut ClientState,
        deadline: Instant,
        saw_list_changed: &mut bool,
    ) -> Result<Vec<ListedTool>, String> {
        let (conn, sampling_negotiated) = self.ensure_conn(state, deadline)?;
        let elicitation = self.elicitation_access();
        let sampling = self.sampling_access();
        let mut tools = Vec::new();
        let mut accounted_bytes: usize = 0;
        let mut cursor: Option<String> = None;
        for _page in 0..MAX_LIST_PAGES {
            let params = match &cursor {
                Some(next) => json!({"cursor": next}),
                None => json!({}),
            };
            let result = match conn.exchange_inner(
                "tools/list",
                params,
                deadline,
                saw_list_changed,
                elicitation.as_ref(),
                SamplingCall {
                    access: sampling.as_ref(),
                    negotiated: sampling_negotiated,
                },
            ) {
                Ok(result) => result,
                Err(RpcFailure::Message(detail)) => return Err(detail),
                Err(RpcFailure::Died(detail)) => {
                    let message = format!(
                        "mcp server '{}' died during tools/list: {detail}",
                        self.spec.name
                    );
                    Self::forget_conn(state, message.clone());
                    return Err(message);
                }
                Err(RpcFailure::Timeout) => {
                    let message = format!(
                        "mcp server '{}' tools/list timed out after {:?}",
                        self.spec.name, self.spec.timeout
                    );
                    Self::forget_conn(state, message.clone());
                    return Err(message);
                }
            };
            let Some(entries) = result.get("tools").and_then(Value::as_array) else {
                return Err(format!(
                    "mcp server '{}' tools/list returned no tools array",
                    self.spec.name
                ));
            };
            for entry in entries {
                let Some(raw_name) = entry.get("name").and_then(Value::as_str) else {
                    continue;
                };
                if tools.len() >= MAX_DISCOVERED_TOOLS {
                    return Err(format!(
                        "mcp server '{}' tools/list discovery budget exceeded and was \
                         truncated: more than {MAX_DISCOVERED_TOOLS} tools listed; \
                         refusing to accumulate further tools",
                        self.spec.name
                    ));
                }
                let cost = raw_name
                    .len()
                    .saturating_add(
                        entry
                            .get("description")
                            .and_then(Value::as_str)
                            .map_or(0, |d| d.len()),
                    )
                    .saturating_add(entry.get("inputSchema").map_or(4, json_accounted_bytes));
                if accounted_bytes.saturating_add(cost) > MAX_DISCOVERY_BYTES {
                    return Err(format!(
                        "mcp server '{}' tools/list discovery budget exceeded and was \
                         truncated: accounted {accounted_bytes} bytes of tool \
                         names/descriptions/schemas so far, next tool adds {cost} bytes, \
                         exceeding the {MAX_DISCOVERY_BYTES}-byte discovery cap; \
                         refusing to accumulate further tools",
                        self.spec.name
                    ));
                }
                accounted_bytes = accounted_bytes.saturating_add(cost);
                tools.push(ListedTool {
                    raw_name: raw_name.to_string(),
                    description: entry
                        .get("description")
                        .and_then(Value::as_str)
                        .map(str::to_string),
                    schema: entry.get("inputSchema").cloned().unwrap_or(Value::Null),
                    read_only_hint: entry
                        .get("annotations")
                        .and_then(|a| a.get("readOnlyHint"))
                        .and_then(Value::as_bool)
                        .unwrap_or(false),
                });
            }
            cursor = result
                .get("nextCursor")
                .and_then(Value::as_str)
                .filter(|next| !next.is_empty())
                .map(str::to_string);
            if cursor.is_none() {
                return Ok(tools);
            }
        }
        Err(format!(
            "mcp server '{}' tools/list exceeded {MAX_LIST_PAGES} pages; refusing to follow further cursors",
            self.spec.name
        ))
    }

    /// One `tools/call` with a deadline taken at call start, so
    /// a lazy (re)connect + handshake shares the same budget as
    /// the write and the wait for the reply.
    fn call_blocking(
        self: &Arc<Self>,
        raw_tool: &str,
        arguments: &Value,
        tools_map: &Weak<RwLock<HashMap<String, RegisteredTool>>>,
    ) -> Result<Value, String> {
        let deadline = Instant::now() + self.spec.timeout;
        self.call_blocking_deadline(raw_tool, arguments, deadline, tools_map)
    }

    /// One `tools/call`. Death mid-call and timeouts kill the
    /// connection and return named errors (the call is never
    /// silently replayed); the next call respawns lazily via
    /// [`Self::ensure_conn`]. Success renders through
    /// [`render_call_result`]; an `isError` result is a named error
    /// carrying the server's text.
    ///
    /// Live catalogue refresh runs at the two RPC-safe
    /// boundaries of the call, all within `deadline`: before the
    /// exchange when an earlier exchange left the dirty bit set
    /// (for example a list_changed drained during `tools/list`,
    /// or a refresh deferred by a death), and after an exchange
    /// that completed on a live connection drains a fresh
    /// list_changed. Refresh is best-effort — a failed listing
    /// or a colliding replacement keeps the prior catalogue and
    /// never changes this call's outcome. After a death or
    /// timeout the bit stays pending for the next call's entry
    /// boundary instead of respawning mid-failure here.
    fn call_blocking_deadline(
        self: &Arc<Self>,
        raw_tool: &str,
        arguments: &Value,
        deadline: Instant,
        tools_map: &Weak<RwLock<HashMap<String, RegisteredTool>>>,
    ) -> Result<Value, String> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| format!("mcp server '{}' lock poisoned", self.spec.name))?;
        if state.list_changed
            && state.discovered.is_some()
            && let Some(map) = tools_map.upgrade()
        {
            self.refresh_if_list_changed_locked(&mut state, deadline, &map);
        }
        let (conn, sampling_negotiated) = self.ensure_conn(&mut state, deadline)?;
        let elicitation = self.elicitation_access();
        let sampling = self.sampling_access();
        let mut saw_list_changed = false;
        let outcome = conn.exchange_inner(
            "tools/call",
            json!({"name": raw_tool, "arguments": arguments}),
            deadline,
            &mut saw_list_changed,
            elicitation.as_ref(),
            SamplingCall {
                access: sampling.as_ref(),
                negotiated: sampling_negotiated,
            },
        );
        if saw_list_changed {
            state.list_changed = true;
        }
        let may_refresh = matches!(outcome, Ok(_) | Err(RpcFailure::Message(_)));
        let result = match outcome {
            Ok(result) => render_call_result(&result).map_err(|text| {
                format!(
                    "mcp server '{}' tool '{raw_tool}' returned an error: {}",
                    self.spec.name,
                    short_error(&text)
                )
            }),
            Err(RpcFailure::Message(detail)) => Err(detail),
            Err(RpcFailure::Died(detail)) => {
                let message = format!(
                    "mcp server '{}' died during tool '{raw_tool}' call: {detail}; \
                     the server will be restarted on the next call",
                    self.spec.name
                );
                Self::forget_conn(&mut state, message.clone());
                Err(message)
            }
            Err(RpcFailure::Timeout) => {
                let message = format!(
                    "mcp server '{}' tool '{raw_tool}' timed out after {:?}; \
                     the server was stopped and will be restarted on the next call",
                    self.spec.name, self.spec.timeout
                );
                Self::forget_conn(&mut state, message.clone());
                Err(message)
            }
        };
        if may_refresh
            && state.list_changed
            && state.discovered.is_some()
            && let Some(map) = tools_map.upgrade()
        {
            self.refresh_if_list_changed_locked(&mut state, deadline, &map);
        }
        result
    }

    /// Build registration items for one listing. Pure spec and
    /// handler construction — callers run any listing I/O first
    /// and only then take the registry lock to insert or replace,
    /// so no network I/O ever happens under that lock.
    fn discovered_items(
        self: &Arc<Self>,
        listed: &[ListedTool],
        tools_map: &Arc<RwLock<HashMap<String, RegisteredTool>>>,
    ) -> Vec<(ToolSpec, ToolHandler, RegistrationOptions)> {
        let mut items: Vec<(ToolSpec, ToolHandler, RegistrationOptions)> =
            Vec::with_capacity(listed.len());
        for tool in listed {
            let spec = ToolSpec {
                name: mcp_prefixed_tool_name(&self.spec.name, &tool.raw_name),
                description: tool
                    .description
                    .clone()
                    .filter(|d| !d.trim().is_empty())
                    .unwrap_or_else(|| {
                        format!("MCP tool {} from {}", tool.raw_name, self.spec.name)
                    }),
                parameters: normalize_mcp_schema(&tool.schema),
            };
            items.push((
                spec,
                mcp_tool_handler(
                    Arc::clone(self),
                    tool.raw_name.clone(),
                    Arc::downgrade(tools_map),
                ),
                RegistrationOptions {
                    parallel_safe: tool.read_only_hint,
                },
            ));
        }
        items
    }

    /// Spend the pending `list_changed` dirty bit at this
    /// RPC-safe boundary: re-list (same cursor, byte, and count
    /// budgets as discovery, within `deadline`) and, on success,
    /// atomically replace only the entries this connection owns —
    /// unaffected entries and the lazy proxy placeholder stay.
    /// A listing failure or a colliding replacement keeps the
    /// prior catalogue whole and restores the bit so the next
    /// boundary retries; a change notification drained during
    /// the refresh listing itself stays pending for one more
    /// bounded round here, or the next boundary when rounds run
    /// out. Best-effort by design: this never fails the caller's
    /// own RPC. Caller holds the state lock.
    fn refresh_if_list_changed_locked(
        self: &Arc<Self>,
        state: &mut ClientState,
        deadline: Instant,
        tools_map: &Arc<RwLock<HashMap<String, RegisteredTool>>>,
    ) {
        let mut rounds = 0usize;
        while state.list_changed && rounds < MAX_REFRESH_ROUNDS {
            rounds += 1;
            state.list_changed = false;
            let Some(previous) = state.discovered.clone() else {
                // Nothing registered yet: the imminent first
                // listing reads current state and supersedes
                // any pending notification.
                break;
            };
            let mut saw_list_changed = false;
            let listed = match self.list_blocking_locked(state, deadline, &mut saw_list_changed) {
                Ok(listed) => listed,
                Err(_) => {
                    state.list_changed = true;
                    break;
                }
            };
            if saw_list_changed {
                state.list_changed = true;
            }
            let owned: HashSet<String> = previous
                .iter()
                .map(|tool| mcp_prefixed_tool_name(&self.spec.name, &tool.raw_name))
                .collect();
            let items = self.discovered_items(&listed, tools_map);
            match replace_owned_atomic(tools_map, &owned, items) {
                Ok(()) => state.discovered = Some(listed),
                Err(_) => {
                    // Collision: keep the prior catalogue whole
                    // and stay dirty for the next boundary.
                    state.list_changed = true;
                    break;
                }
            }
        }
    }

    /// Lazy discovery, under the caller's state lock: connect +
    /// handshake + `tools/list` on first use, then register the
    /// server's real tools atomically. Any collision (duplicate
    /// sanitized names within the listing, a name colliding with
    /// the lazy proxy placeholder, or a name another registration
    /// already owns) registers none of this server's tools and
    /// returns a named error listing the collision; the next call
    /// retries discovery. Success caches the listing.
    fn ensure_discovered_locked(
        self: &Arc<Self>,
        state: &mut ClientState,
        deadline: Instant,
        tools_map: &Arc<RwLock<HashMap<String, RegisteredTool>>>,
    ) -> Result<Vec<ListedTool>, String> {
        if let Some(found) = state.discovered.clone() {
            if state.list_changed {
                // RPC-safe boundary: spend the dirty bit before
                // serving the cached listing (best-effort; a
                // failed refresh keeps the prior catalogue).
                self.refresh_if_list_changed_locked(state, deadline, tools_map);
                return Ok(state.discovered.clone().expect("refresh keeps a catalogue"));
            }
            return Ok(found);
        }
        let mut saw_list_changed = false;
        let listed = self.list_blocking_locked(state, deadline, &mut saw_list_changed)?;
        let items = self.discovered_items(&listed, tools_map);
        if let Err(error) = register_many_atomic(tools_map, items) {
            let message = format!(
                "mcp server '{}' tool name collision: {error}; \
                 no tools from this server were registered",
                self.spec.name
            );
            Self::forget_conn(state, message.clone());
            return Err(message);
        }
        state.discovered = Some(listed);
        if saw_list_changed {
            // A list_changed drained during this very tools/list
            // may mean the listing just registered is already
            // stale: keep it pending and spend one more bounded
            // refresh right away, at this RPC-safe boundary.
            state.list_changed = true;
            self.refresh_if_list_changed_locked(state, deadline, tools_map);
        }
        Ok(state.discovered.clone().expect("just registered"))
    }

    /// One call to the lazy proxy placeholder. The deadline
    /// starts here, at call entry, and covers discovery
    /// (connect + handshake + list + writes) and any proxied
    /// invocation. With no `tool` argument the call discovers
    /// and returns the server's tool list; with `tool` +
    /// `arguments` it invokes that raw tool through the same
    /// connection discovery just established.
    fn proxy_blocking(
        self: &Arc<Self>,
        args: &Value,
        tools_map: &Weak<RwLock<HashMap<String, RegisteredTool>>>,
    ) -> Result<Value, String> {
        let deadline = Instant::now() + self.spec.timeout;
        let discovered = {
            let mut state = self
                .state
                .lock()
                .map_err(|_| format!("mcp server '{}' lock poisoned", self.spec.name))?;
            if state.discovered.is_some() && !state.list_changed {
                state.discovered.clone().expect("checked above")
            } else {
                // Undiscovered, or a list_changed left the cached
                // catalogue stale: discovery/refresh inside
                // `ensure_discovered_locked` spends the dirty bit
                // at this boundary first.
                let Some(map) = tools_map.upgrade() else {
                    return Err(format!(
                        "mcp server '{}' registry is gone; cannot register discovered tools",
                        self.spec.name
                    ));
                };
                self.ensure_discovered_locked(&mut state, deadline, &map)?
            }
        };
        let Some(tool_arg) = args.get("tool").filter(|v| !v.is_null()) else {
            return Ok(json!({
                "server": self.spec.name,
                "tools": discovered
                    .iter()
                    .map(|tool| json!({
                        "name": tool.raw_name,
                        "prefixed_name": mcp_prefixed_tool_name(&self.spec.name, &tool.raw_name),
                        "description": tool.description,
                        "inputSchema": tool.schema,
                        "readOnlyHint": tool.read_only_hint,
                    }))
                    .collect::<Vec<_>>(),
            }));
        };
        let Some(raw_tool) = tool_arg.as_str() else {
            return Err(format!(
                "mcp server '{}' proxy: 'tool' must be a string naming a discovered tool",
                self.spec.name
            ));
        };
        if !discovered.iter().any(|tool| tool.raw_name == raw_tool) {
            let names: Vec<&str> = discovered
                .iter()
                .map(|tool| tool.raw_name.as_str())
                .collect();
            return Err(format!(
                "mcp server '{}' has no tool '{raw_tool}'; discovered tools: {}",
                self.spec.name,
                if names.is_empty() {
                    "<none>".to_string()
                } else {
                    names.join(", ")
                }
            ));
        }
        let arguments = args.get("arguments").cloned().unwrap_or_else(|| json!({}));
        if !arguments.is_object() {
            return Err(format!(
                "mcp server '{}' proxy: 'arguments' must be an object",
                self.spec.name
            ));
        }
        self.call_blocking_deadline(raw_tool, &arguments, deadline, tools_map)
    }
}

/// Render one `tools/call` result into the tool payload, ported
/// from `_render_call_tool_result` / `_render_content_blocks`
/// (`tools/mcp/handlers.py:664-732`):
///
/// - `isError` → `Err(joined text)` (an empty text becomes
///   `"MCP tool returned an error"`);
/// - text blocks joined with `\n` under the hard cap; resource
///   blocks contribute their text when present;
/// - image/audio blocks and other non-text blocks are *named*
///   inline (`[mcp image content omitted: mimeType=…]`,
///   `[unsupported mcp content block type: …]`) — never silently
///   dropped, and binary data is never dumped into the payload.
///   Upstream caches media to files (`MEDIA:` tags); that file
///   materialization is deferred in this subset;
/// - `structuredContent` is forwarded unless a text block already
///   dual-emits it (verbatim string or JSON-equal), mirroring the
///   spec's backwards-compat dual-emit rule; with no usable text it
///   fills `result`.
fn render_call_result(result: &Value) -> Result<Value, String> {
    let blocks: Vec<Value> = result
        .get("content")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let block_text = |block: &Value| -> Option<String> {
        match block.get("type").and_then(Value::as_str) {
            Some("text") => block
                .get("text")
                .and_then(Value::as_str)
                .map(str::to_string),
            Some("resource") => block
                .pointer("/resource/text")
                .and_then(Value::as_str)
                .map(str::to_string),
            _ => None,
        }
    };
    if result.get("isError").and_then(Value::as_bool) == Some(true) {
        let text: Vec<String> = blocks.iter().filter_map(block_text).collect();
        let joined = text.join("\n");
        return Err(if joined.trim().is_empty() {
            "MCP tool returned an error".to_string()
        } else {
            joined
        });
    }
    let mut parts: Vec<String> = Vec::new();
    let mut any_usable = false;
    for block in &blocks {
        match block.get("type").and_then(Value::as_str) {
            Some("text") => {
                if let Some(text) = block.get("text").and_then(Value::as_str) {
                    if !text.trim().is_empty() {
                        any_usable = true;
                    }
                    parts.push(text.to_string());
                }
            }
            Some("resource") => match block.pointer("/resource/text").and_then(Value::as_str) {
                Some(text) => {
                    if !text.trim().is_empty() {
                        any_usable = true;
                    }
                    parts.push(text.to_string());
                }
                None => {
                    let uri = block
                        .pointer("/resource/uri")
                        .and_then(Value::as_str)
                        .unwrap_or("<unknown>");
                    parts.push(format!("[mcp resource content omitted: uri={uri}]"));
                    any_usable = true;
                }
            },
            Some(kind @ ("image" | "audio")) => {
                let mime = block
                    .get("mimeType")
                    .and_then(Value::as_str)
                    .unwrap_or("unknown");
                parts.push(format!("[mcp {kind} content omitted: mimeType={mime}]"));
                any_usable = true;
            }
            Some(other) => {
                parts.push(format!("[unsupported mcp content block type: {other}]"));
            }
            None => {
                parts.push("[unsupported mcp content block type: unknown]".to_string());
            }
        }
    }
    let text = truncate_head_tail(&parts.join("\n"), HARD_RESULT_CAP_CHARS, "MCP RESULT");
    let mut structured = result
        .get("structuredContent")
        .cloned()
        .filter(|value| !value.is_null());
    if let Some(candidate) = &structured {
        let dual_emitted = blocks.iter().filter_map(block_text).any(|text| {
            candidate.as_str() == Some(text.as_str())
                || serde_json::from_str::<Value>(&text).is_ok_and(|parsed| parsed == *candidate)
        });
        if dual_emitted {
            structured = None;
        }
    }
    if let Some(candidate) = &structured {
        let serialized_len = candidate.to_string().len();
        if serialized_len > MAX_STRUCTURED_CONTENT_BYTES {
            return Err(format!(
                "mcp structuredContent exceeds the {MAX_STRUCTURED_CONTENT_BYTES}-byte \
                 cap ({serialized_len} bytes); refusing oversized structured content"
            ));
        }
    }
    Ok(match (any_usable, structured) {
        (true, Some(value)) => json!({"result": text, "structuredContent": value}),
        (false, Some(value)) if text.is_empty() => json!({"result": value}),
        (false, Some(value)) => json!({"result": text, "structuredContent": value}),
        _ => json!({"result": text}),
    })
}

/// Build the registry handler for the lazy per-server proxy
/// placeholder. The map is held weakly (see
/// [`HermesToolRegistry::shared_tools_weak`]) so the handler
/// stored in the map cannot keep the registry alive in a cycle.
fn mcp_proxy_handler(
    client: Arc<McpClient>,
    tools_map: Weak<RwLock<HashMap<String, RegisteredTool>>>,
    placeholder_name: String,
) -> ToolHandler {
    handler_fn(move |args: Value| {
        let client = client.clone();
        let tools_map = tools_map.clone();
        let label = placeholder_name.clone();
        async move {
            // The HTTP wire's worker runs on this runtime: capture
            // its handle before hopping off-context (stdio ignores
            // the slot). A poisoned slot keeps its previous value.
            if let Ok(mut slot) = client.spec.call_handle.lock() {
                *slot = tokio::runtime::Handle::try_current().ok();
            }
            let outcome =
                tokio::task::spawn_blocking(move || client.proxy_blocking(&args, &tools_map)).await;
            Ok(match outcome {
                Ok(Ok(payload)) => payload,
                Ok(Err(message)) => json!({"error": message}),
                Err(join_error) => {
                    json!({"error": format!("mcp tool '{label}' worker failed: {join_error}")})
                }
            })
        }
    })
}

/// Build the registry handler for one raw MCP tool. The blocking
/// core runs on `spawn_blocking`; every failure (death, timeout,
/// RPC error, respawn failure) is a named `{"error": …}` payload —
/// the registry envelope marks it `is_error`, never fake success.
fn mcp_tool_handler(
    client: Arc<McpClient>,
    raw_tool: String,
    tools_map: Weak<RwLock<HashMap<String, RegisteredTool>>>,
) -> ToolHandler {
    handler_fn(move |args: Value| {
        let client = client.clone();
        let raw_tool = raw_tool.clone();
        let tools_map = tools_map.clone();
        async move {
            let label = raw_tool.clone();
            // See `mcp_proxy_handler`: the HTTP wire needs this
            // runtime's handle before the blocking hop.
            if let Ok(mut slot) = client.spec.call_handle.lock() {
                *slot = tokio::runtime::Handle::try_current().ok();
            }
            let outcome = tokio::task::spawn_blocking(move || {
                client.call_blocking(&raw_tool, &args, &tools_map)
            })
            .await;
            Ok(match outcome {
                Ok(Ok(payload)) => payload,
                Ok(Err(message)) => json!({"error": message}),
                Err(join_error) => {
                    json!({"error": format!("mcp tool '{label}' worker failed: {join_error}")})
                }
            })
        }
    })
}

impl HermesToolRegistry {
    /// Lazily register every enabled server in `servers`:
    /// store its resolved config and register one placeholder
    /// proxy tool per server (`mcp__<server>__call`) without
    /// spawning or connecting anything, so discovery can never
    /// block turn startup. HTTP/SSE configs (a non-empty `url`,
    /// or a `transport` naming one of them — `url` wins over
    /// `command` exactly as upstream's `_is_http` predicate)
    /// register the same placeholder; no connection happens at
    /// registration. The first proxy call connects, handshakes,
    /// and lists the server's tools; the real tools then
    /// register under `mcp__<server>__<tool>` names (atomically —
    /// a sanitized-name collision registers none of that
    /// server's tools and the proxy call returns the named
    /// collision). An empty or config-less list registers
    /// nothing and succeeds.
    ///
    /// Failure contract (never silent): empty or duplicate server
    /// names fail fast with [`ContractsError::InvalidInput`]
    /// before anything is registered. A server that refuses its
    /// TLS posture (`ssl_verify: false`), carries unsupported
    /// custom certificates (`client_cert`/`client_key`), selects
    /// HTTP without a valid `url`, names an unknown transport,
    /// carries an invalid or reserved header or a non-positive
    /// timeout, has no command (stdio), or whose placeholder name
    /// collides
    /// with an existing tool contributes a named failure:
    /// healthy servers still register, and the returned
    /// [`ContractsError::Backend`] names every failed server and
    /// cause. Spawn/handshake/list failures are deferred to the
    /// first call (a named error payload, retried on the next
    /// call); dropping this registry kills every spawned server.
    pub fn register_mcp_tools(&self, servers: Vec<McpServerConfig>) -> ContractsResult<()> {
        self.register_mcp_tools_inner(servers, &McpServerRequestInjection::default(), None)
    }

    /// Like [`Self::register_mcp_tools`], with an injected
    /// OAuth bearer source (D4b) shared by the registered
    /// HTTP servers: every HTTP request asks the source for a
    /// bearer token for its configured server URL and carries
    /// it as `Authorization: Bearer …` (see [`McpHttpAuth`]).
    /// Stdio servers ignore the source. Registration stays
    /// lazy exactly as documented on
    /// [`Self::register_mcp_tools`]; no token is fetched (and
    /// no connection opened) at registration time.
    pub fn register_mcp_tools_with_http_auth(
        &self,
        servers: Vec<McpServerConfig>,
        auth: Arc<dyn McpHttpAuth>,
    ) -> ContractsResult<()> {
        self.register_mcp_tools_inner(servers, &McpServerRequestInjection::default(), Some(auth))
    }

    /// Like [`Self::register_mcp_tools_with_requests`], with
    /// an injected OAuth bearer source (D4b) in addition to
    /// the server-request host injection.
    pub fn register_mcp_tools_with_requests_and_http_auth(
        &self,
        servers: Vec<McpServerConfig>,
        requests: McpServerRequestInjection,
        auth: Arc<dyn McpHttpAuth>,
    ) -> ContractsResult<()> {
        self.register_mcp_tools_inner(servers, &requests, Some(auth))
    }

    /// Like [`Self::register_mcp_tools`], with the D7a/D7b
    /// server-request host injected outside the model argument
    /// surface: `requests.host` is the active turn's
    /// elicitation/sampling surface (snapshotted per call from
    /// a shared slot), `requests.elicitation` carries
    /// per-server elicitation settings
    /// (`mcp_servers.<name>.elicitation.enabled/timeout`), and
    /// `requests.sampling` carries per-server sampling
    /// settings (`mcp_servers.<name>.sampling.*`).
    /// A server advertises the `elicitation` capability only
    /// when its settings enable it and a host is bound;
    /// enabled-without-host declines elicitation (headless).
    /// A server advertises `sampling` only when its sampling
    /// settings enable it and a host is bound at handshake,
    /// and sampling is answered only on a connection whose
    /// handshake negotiated it on both sides.
    /// Registration stays lazy exactly as documented on
    /// [`Self::register_mcp_tools`].
    pub fn register_mcp_tools_with_requests(
        &self,
        servers: Vec<McpServerConfig>,
        requests: McpServerRequestInjection,
    ) -> ContractsResult<()> {
        self.register_mcp_tools_inner(servers, &requests, None)
    }

    fn register_mcp_tools_inner(
        &self,
        servers: Vec<McpServerConfig>,
        requests: &McpServerRequestInjection,
        http_auth: Option<Arc<dyn McpHttpAuth>>,
    ) -> ContractsResult<()> {
        let host_slot = requests.host_slot();
        let mut seen: HashSet<&str> = HashSet::new();
        for server in &servers {
            if server.name.trim().is_empty() {
                return Err(ContractsError::InvalidInput(
                    "mcp server name must not be empty".to_string(),
                ));
            }
            if !seen.insert(server.name.as_str()) {
                return Err(ContractsError::InvalidInput(format!(
                    "duplicate mcp server config: {}",
                    server.name
                )));
            }
        }
        let mut failures: Vec<String> = Vec::new();
        for config in servers {
            if !config.enabled {
                continue;
            }
            // Failure messages below echo the server name;
            // flatten it once so a hostile config name cannot
            // forge or flood error lines.
            let notice_name = mcp_notice_text(&config.name);
            let transport_name = config
                .transport
                .as_deref()
                .map(|t| t.trim().to_ascii_lowercase())
                .filter(|t| !t.is_empty());
            let known_transport = transport_name
                .as_deref()
                .is_none_or(|t| t == "stdio" || http_transport_name(Some(t)).is_some());
            if !known_transport {
                failures.push(format!(
                    "mcp server '{}' names unknown transport '{}'; nothing was registered for it",
                    notice_name,
                    mcp_notice_text(transport_name.as_deref().unwrap_or_default())
                ));
                continue;
            }
            let http = if config.selects_http() {
                // TLS verification stays on, and custom client
                // certificates are unsupported: both refuse by
                // name before anything registers.
                if !config.ssl_verify {
                    failures.push(format!(
                        "mcp server '{}': ssl_verify: false is refused \
                         (TLS verification must stay on); nothing was \
                         registered for it",
                        notice_name
                    ));
                    continue;
                }
                if config.client_cert.is_some() || config.client_key.is_some() {
                    failures.push(format!(
                        "mcp server '{}': custom client certificates \
                         (client_cert/client_key) are not supported in \
                         this build; nothing was registered for it",
                        notice_name
                    ));
                    continue;
                }
                let url = config.url.as_deref().map(str::trim).unwrap_or_default();
                if url.is_empty() {
                    failures.push(format!(
                        "mcp server '{}' selects an HTTP transport but has \
                         no 'url' in config; nothing was registered for it",
                        notice_name
                    ));
                    continue;
                }
                if !http_url_is_valid(url) {
                    failures.push(format!(
                        "mcp server '{}' has an invalid 'url' (must be an \
                         absolute http(s) URL without userinfo or \
                         fragment); nothing was registered for it",
                        notice_name
                    ));
                    continue;
                }
                if let Some(name) = config
                    .headers
                    .keys()
                    .find(|name| http_header_is_reserved(name))
                {
                    failures.push(format!(
                        "mcp server '{}' carries reserved header '{}' \
                         (mcp-session-id, mcp-protocol-version and host \
                         are managed by the client); nothing was \
                         registered for it",
                        notice_name,
                        mcp_notice_text(name)
                    ));
                    continue;
                }
                if let Some((name, _)) = config
                    .headers
                    .iter()
                    .find(|(name, value)| !http_header_is_valid(name, value))
                {
                    failures.push(format!(
                        "mcp server '{}' carries invalid header '{}' \
                         (names must be tokens and values must not \
                         contain control characters); nothing was \
                         registered for it",
                        notice_name,
                        mcp_notice_text(name)
                    ));
                    continue;
                }
                if config.connect_timeout.is_zero() {
                    failures.push(format!(
                        "mcp server '{}' connect_timeout must be positive; \
                         nothing was registered for it",
                        notice_name
                    ));
                    continue;
                }
                if config.read_timeout.is_zero() {
                    failures.push(format!(
                        "mcp server '{}' read_timeout must be positive; \
                         nothing was registered for it",
                        notice_name
                    ));
                    continue;
                }
                Some(HttpSettings {
                    url: url.to_string(),
                    transport: effective_http_transport(&config),
                    headers: config.headers.clone(),
                    connect_timeout: config.connect_timeout,
                    read_timeout: config.read_timeout,
                    strict_redirect_headers: config.strict_redirect_headers,
                    auth: http_auth.clone(),
                })
            } else {
                None
            };
            if http.is_none() && config.command.trim().is_empty() {
                failures.push(format!(
                    "mcp server '{}' has no 'command' in config; nothing was registered for it",
                    notice_name
                ));
                continue;
            }
            if config.timeout.is_zero() {
                failures.push(format!(
                    "mcp server '{}' timeout must be positive; nothing was registered for it",
                    notice_name
                ));
                continue;
            }
            let elicitation = requests.settings_for(&config.name);
            let sampling = requests.sampling_settings_for(&config.name);
            let client = Arc::new(McpClient::new(SpawnSpec {
                name: config.name.clone(),
                command: config.command.clone(),
                args: config.args.clone(),
                env: config.env.clone(),
                timeout: config.timeout,
                elicitation_enabled: elicitation.enabled,
                elicitation_timeout: elicitation.timeout,
                sampling,
                sampling_rate: Arc::new(Mutex::new(VecDeque::new())),
                sampling_tool_rounds: Arc::new(Mutex::new(0)),
                server_requests: Arc::clone(&host_slot),
                http,
                call_handle: Arc::new(Mutex::new(None)),
            }));
            let placeholder_name = mcp_prefixed_tool_name(&config.name, LAZY_PROXY_RAW_NAME);
            if self.describe(&placeholder_name).is_some() {
                failures.push(format!(
                    "mcp server '{}' tool name collision: lazy proxy tool \
                     '{placeholder_name}' is already registered; no tools \
                     from this server were registered",
                    notice_name
                ));
                continue;
            }
            let spec = ToolSpec {
                name: placeholder_name.clone(),
                description: format!(
                    "MCP server '{}' (lazy, connects on first use): call with \
                     no arguments to connect and list this server's tools — \
                     its real tools then register as mcp__* tools; or call \
                     with a tool name and arguments to invoke that tool \
                     through this proxy.",
                    notice_name
                ),
                parameters: json!({
                    "type": "object",
                    "properties": {
                        "tool": {
                            "type": "string",
                            "description": "Raw MCP tool name to invoke; omit to list discovered tools."
                        },
                        "arguments": {
                            "type": "object",
                            "description": "Arguments object forwarded to the invoked tool."
                        }
                    },
                    "required": []
                }),
            };
            match self.register_with_handler_opts(
                spec,
                mcp_proxy_handler(client, self.shared_tools_weak(), placeholder_name),
                RegistrationOptions::default(),
            ) {
                Ok(()) => {}
                Err(error) => failures.push(format!(
                    "mcp server '{}' lazy registration failed: {error}",
                    notice_name
                )),
            }
        }
        if failures.is_empty() {
            Ok(())
        } else {
            Err(ContractsError::Backend(format!(
                "mcp server(s) failed to register: {}",
                failures.join("; ")
            )))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hermes_contracts::{ToolCall, ToolRegistry};

    /// Fake MCP stdio server speaking NDJSON framing: initialize,
    /// tools/list and tools/call for `echo`, `crash`, `dieflag`,
    /// `slow`, `envprobe`, `weird-name.tool`, `image`, `structured`.
    /// argv[1] = pidfile (written at startup, overwritten on every
    /// spawn), argv[2] = flagfile: when present at startup the
    /// process exits 1 before the handshake; `dieflag` creates it
    /// and exits without replying.
    const FAKE_SERVER_SRC: &str = r#"
import json, os, sys, time
pidfile = sys.argv[1] if len(sys.argv) > 1 else None
flagfile = sys.argv[2] if len(sys.argv) > 2 else None
if pidfile:
    with open(pidfile, "w") as f:
        f.write(str(os.getpid()))
if flagfile and os.path.exists(flagfile):
    sys.exit(1)
def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()
def text_result(text, structured=None, is_error=False):
    result = {"content": [{"type": "text", "text": text}], "isError": is_error}
    if structured is not None:
        result["structuredContent"] = structured
    return result
TOOLS = [
    {"name": "echo", "description": "Echo the text argument",
     "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}},
    {"name": "crash", "description": "Exit without replying",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "dieflag", "description": "Create flag file and exit",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "slow", "description": "Sleep then reply",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "envprobe", "description": "Report selected env vars",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "weird-name.tool", "description": "Tool with a name needing sanitization",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "image", "description": "Return an image block",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "structured", "description": "Return structured content",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "bigline", "description": "Return one oversized line",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "bigstructured", "description": "Return oversized structured content",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "secretfail", "description": "Fail with credential-shaped text",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "elicitprobe", "description": "Elicitprobe: server-initiated elicitation probe",
     "inputSchema": {"type": "object", "properties": {"kind": {"type": "string"}}}},
    {"name": "sampleprobe", "description": "Sampleprobe: server-initiated sampling probe",
     "inputSchema": {"type": "object", "properties": {"kind": {"type": "string"}}}},
]
if len(sys.argv) > 3 and sys.argv[3] == "collide":
    TOOLS = [
        {"name": "a-b", "description": "Collide one",
         "inputSchema": {"type": "object", "properties": {}}},
        {"name": "a.b", "description": "Collide two",
         "inputSchema": {"type": "object", "properties": {}}},
        {"name": "call", "description": "Collides with the lazy proxy placeholder",
         "inputSchema": {"type": "object", "properties": {}}},
    ]
LIVE_GEN = [1]
LIST_CALLS = [0]
def live_tools(gen):
    probe_tools = [
        {"name": "pingprobe", "description": "Ping probe",
         "inputSchema": {"type": "object", "properties": {"ping_id": {}}, "required": ["ping_id"]}},
        {"name": "unknownprobe", "description": "Unknown-method probe",
         "inputSchema": {"type": "object", "properties": {"probe_id": {}, "blob": {}}, "required": ["probe_id", "blob"]}},
        {"name": "bump", "description": "Switch to catalogue generation 2 and notify",
         "inputSchema": {"type": "object", "properties": {}}},
        {"name": "bump-collide", "description": "Switch to colliding generation 3 and notify",
         "inputSchema": {"type": "object", "properties": {}}},
        {"name": "listcalls", "description": "Count tools/list calls",
         "inputSchema": {"type": "object", "properties": {}}},
    ]
    if gen == 1:
        return [
            {"name": "alpha", "description": "Alpha v1",
             "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}},
            {"name": "beta", "description": "Beta v1",
             "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}}},
            {"name": "gone", "description": "Removed in generation 2",
             "inputSchema": {"type": "object", "properties": {}}},
        ] + probe_tools
    if gen == 2:
        return [
            {"name": "alpha", "description": "Alpha v2",
             "inputSchema": {"type": "object", "properties": {"number": {"type": "integer"}}, "required": ["number"]}},
            {"name": "beta", "description": "Beta v2",
             "inputSchema": {"type": "object", "properties": {"flag": {"type": "boolean"}}}},
        ] + probe_tools
    return [
        {"name": "alpha", "description": "Alpha v3",
         "inputSchema": {"type": "object", "properties": {}}},
        {"name": "b-eta", "description": "Collide one",
         "inputSchema": {"type": "object", "properties": {}}},
        {"name": "b.eta", "description": "Collide two",
         "inputSchema": {"type": "object", "properties": {}}},
        {"name": "bump-collide", "description": "Switch to colliding generation 3 and notify",
         "inputSchema": {"type": "object", "properties": {}}},
        {"name": "listcalls", "description": "Count tools/list calls",
         "inputSchema": {"type": "object", "properties": {}}},
    ]
def read_reply():
    for _ in range(5):
        line = sys.stdin.readline()
        if not line:
            return None
        try:
            cand = json.loads(line)
        except Exception:
            continue
        if isinstance(cand, dict) and "method" not in cand:
            return cand
    return None
while True:
    raw_line = sys.stdin.readline()
    if not raw_line:
        break
    line = raw_line.strip()
    if not line:
        continue
    try:
        msg = json.loads(line)
    except Exception:
        continue
    method = msg.get("method")
    mid = msg.get("id")
    if method == "initialize":
        caps = {"tools": {}}
        client_caps = (msg.get("params") or {}).get("capabilities") or {}
        mode = sys.argv[3] if len(sys.argv) > 3 else None
        if "sampling" in client_caps and mode != "nosamplingcap":
            caps["sampling"] = client_caps.get("sampling") or {}
        send({"jsonrpc": "2.0", "id": mid, "result": {
            "protocolVersion": "2025-03-26",
            "capabilities": caps,
            "serverInfo": {"name": "fake", "version": "0.1"}}})
    elif method == "tools/list":
        mode = sys.argv[3] if len(sys.argv) > 3 else None
        if mode in ("paginate-bytes", "paginate-count"):
            params = msg.get("params") or {}
            cursor = params.get("cursor")
            start = int(cursor) if cursor else 0
            if mode == "paginate-bytes":
                page = [{"name": "tool%d" % (start + i), "description": "d" * 8000,
                         "inputSchema": {"type": "object", "properties": {}}}
                        for i in range(20)]
                nxt = start + 20
            else:
                page = [{"name": "tool%d" % (start + i), "description": "small",
                         "inputSchema": {"type": "object", "properties": {}}}
                        for i in range(100)]
                nxt = start + 100
            send({"jsonrpc": "2.0", "id": mid, "result": {
                "tools": page, "nextCursor": str(nxt)}})
        elif mode == "live":
            LIST_CALLS[0] += 1
            send({"jsonrpc": "2.0", "id": mid, "result": {"tools": live_tools(LIVE_GEN[0])}})
        else:
            send({"jsonrpc": "2.0", "id": mid, "result": {"tools": TOOLS}})
    elif method == "tools/call":
        params = msg.get("params") or {}
        name = params.get("name")
        args = params.get("arguments") or {}
        if name == "pingprobe":
            pid = args.get("ping_id")
            send({"jsonrpc": "2.0", "id": pid, "method": "ping"})
            reply = read_reply()
            ok = (reply is not None and reply.get("id") == pid
                  and type(reply.get("id")) is type(pid)
                  and reply.get("result") == {})
            send({"jsonrpc": "2.0", "id": mid, "result": text_result(
                "ping:%s:%s" % ("ok" if ok else "bad", json.dumps(pid)))})
        elif name == "unknownprobe":
            pid = args.get("probe_id")
            blob = args.get("blob")
            send({"jsonrpc": "2.0", "id": pid, "method": "evil/unknown", "params": {"blob": blob}})
            reply = read_reply()
            code = (reply or {}).get("error", {}).get("code")
            echoed = blob in json.dumps(reply) if reply else False
            rid_ok = reply is not None and reply.get("id") == pid
            send({"jsonrpc": "2.0", "id": mid, "result": text_result(
                "unknown:%s:%s:%s" % (code, echoed, rid_ok))})
        elif name == "bump":
            LIVE_GEN[0] = 2
            send({"jsonrpc": "2.0", "method": "notifications/tools/list_changed"})
            send({"jsonrpc": "2.0", "method": "notifications/prompts/list_changed"})
            send({"jsonrpc": "2.0", "method": "notifications/message",
                  "params": {"level": "info", "data": "raw-log-should-not-surface"}})
            send({"jsonrpc": "2.0", "method": "notifications/tools/list_changed"})
            send({"jsonrpc": "2.0", "id": mid, "result": text_result("bumped")})
        elif name == "bump-collide":
            LIVE_GEN[0] = 3
            send({"jsonrpc": "2.0", "method": "notifications/tools/list_changed"})
            send({"jsonrpc": "2.0", "id": mid, "result": text_result("bumped-collide")})
        elif name == "listcalls":
            send({"jsonrpc": "2.0", "id": mid, "result": text_result(
                "listcalls:%d" % LIST_CALLS[0])})
        elif name == "elicitprobe":
            kind = args.get("kind", "form")
            if kind == "url":
                eparams = {"message": "Authorize access", "mode": "url",
                           "url": "https://example.invalid/auth",
                           "elicitationId": "elicit-url"}
            elif kind == "consent":
                eparams = {"message": "Allow access?", "mode": "form",
                           "requestedSchema": {"type": "object",
                               "properties": {"allow": {"type": "boolean", "title": "Allow"}},
                               "required": ["allow"]}}
            else:
                eparams = {"message": "Who are you?", "mode": "form",
                           "requestedSchema": {"type": "object",
                               "properties": {
                                   "name": {"type": "string", "title": "Name"},
                                   "age": {"type": "integer", "title": "Age", "minimum": 0, "maximum": 150},
                                   "agree": {"type": "boolean", "title": "Agree"},
                                   "color": {"type": "string", "title": "Color",
                                             "enum": ["red", "blue"], "enumNames": ["Red", "Blue"]},
                                   "note": {"type": "string", "title": "Note", "default": "none"}},
                               "required": ["name", "age", "agree", "color"]}}
            send({"jsonrpc": "2.0", "id": "elicit-1", "method": "elicitation/create",
                  "params": eparams})
            reply = read_reply()
            shown = (reply or {}).get("result")
            if shown is None:
                shown = {"error": (reply or {}).get("error")}
            send({"jsonrpc": "2.0", "id": mid, "result": text_result(
                "elicit:" + json.dumps(shown, sort_keys=True))})
        elif name == "sampleprobe":
            sparams = {"messages": [{"role": "user",
                                     "content": [{"type": "text", "text": "ping"}]}],
                       "maxTokens": 99999,
                       "modelPreferences": {"hints": [{"name": "probe-model"}]},
                       "systemPrompt": "be terse"}
            send({"jsonrpc": "2.0", "id": "sample-1", "method": "sampling/createMessage",
                  "params": sparams})
            reply = read_reply()
            shown = (reply or {}).get("result")
            if shown is None:
                shown = {"error": (reply or {}).get("error")}
            send({"jsonrpc": "2.0", "id": mid, "result": text_result(
                "sample:" + json.dumps(shown, sort_keys=True))})
        elif name == "echo":
            text = args.get("text")
            shown = text if isinstance(text, str) else json.dumps(args, sort_keys=True)
            send({"jsonrpc": "2.0", "id": mid, "result": text_result("echo:" + shown)})
        elif name == "crash":
            sys.stdout.flush()
            os._exit(3)
        elif name == "dieflag":
            if flagfile:
                with open(flagfile, "w") as f:
                    f.write("dead")
            sys.stdout.flush()
            os._exit(2)
        elif name == "slow":
            time.sleep(5)
            send({"jsonrpc": "2.0", "id": mid, "result": text_result("slow-done")})
        elif name == "envprobe":
            info = {
                "MCP_PROBE": os.environ.get("MCP_PROBE", "<absent>"),
                "PARENT_ONLY_SECRET": os.environ.get("PARENT_ONLY_SECRET", "<absent>"),
                "PATH": os.environ.get("PATH", "<absent>"),
            }
            send({"jsonrpc": "2.0", "id": mid, "result": text_result(json.dumps(info, sort_keys=True))})
        elif name == "image":
            send({"jsonrpc": "2.0", "id": mid, "result": {
                "content": [
                    {"type": "image", "data": "AAEC", "mimeType": "image/png"},
                    {"type": "text", "text": "after-image"}],
                "isError": False}})
        elif name == "structured":
            send({"jsonrpc": "2.0", "id": mid, "result": {
                "content": [{"type": "text", "text": "done"}],
                "structuredContent": {"answer": 42},
                "isError": False}})
        elif name == "bigline":
            send({"jsonrpc": "2.0", "id": mid, "result": text_result("x" * 17_000_000)})
        elif name == "bigstructured":
            send({"jsonrpc": "2.0", "id": mid, "result": {
                "content": [{"type": "text", "text": "done"}],
                "structuredContent": {"blob": "y" * 1_100_000},
                "isError": False}})
        elif name == "secretfail":
            send({"jsonrpc": "2.0", "id": mid, "result": text_result(
                "auth failed token=sk-secretTokenValue1234567890 "
                "Bearer abcdefghijklmnopqrstuvwxyz0123456789 end",
                is_error=True)})
        else:
            send({"jsonrpc": "2.0", "id": mid, "result": text_result("ok:" + str(name))})
    elif mid is not None:
        send({"jsonrpc": "2.0", "id": mid, "error": {
            "code": -32601, "message": "method not found: " + str(method)}})
"#;

    struct FakeEnv {
        _dir: tempfile::TempDir,
        script: std::path::PathBuf,
        pidfile: std::path::PathBuf,
        flagfile: std::path::PathBuf,
    }

    fn fake_env() -> FakeEnv {
        let dir = tempfile::tempdir().expect("tempdir");
        let script = dir.path().join("fake_mcp_server.py");
        std::fs::write(&script, FAKE_SERVER_SRC).expect("write fake server");
        FakeEnv {
            pidfile: dir.path().join("server.pid"),
            flagfile: dir.path().join("dead.flag"),
            script,
            _dir: dir,
        }
    }

    fn fake_config(env: &FakeEnv, name: &str, timeout_secs: u64) -> McpServerConfig {
        McpServerConfig {
            name: name.to_string(),
            command: "python3".to_string(),
            args: vec![
                env.script.to_string_lossy().into_owned(),
                env.pidfile.to_string_lossy().into_owned(),
                env.flagfile.to_string_lossy().into_owned(),
            ],
            env: BTreeMap::new(),
            timeout: Duration::from_secs(timeout_secs),
            enabled: true,
            url: None,
            transport: None,
            headers: BTreeMap::new(),
            connect_timeout: Duration::from_secs(DEFAULT_MCP_CONNECT_TIMEOUT_SECS),
            read_timeout: mcp_http_read_timeout(Duration::from_secs(timeout_secs)),
            strict_redirect_headers: false,
            ssl_verify: true,
            client_cert: None,
            client_key: None,
        }
    }

    fn read_pid(env: &FakeEnv) -> u32 {
        std::fs::read_to_string(&env.pidfile)
            .expect("pidfile written by fake server")
            .trim()
            .parse()
            .expect("pidfile holds a pid")
    }

    async fn call(registry: &HermesToolRegistry, name: &str, args: Value) -> Value {
        registry
            .dispatch(ToolCall {
                name: name.to_string(),
                arguments: args,
            })
            .await
            .expect("dispatch returns an envelope")
    }

    /// Drive lazy discovery: call the server's proxy placeholder
    /// with no arguments, which connects + lists and registers
    /// the server's real tools.
    async fn discover(registry: &HermesToolRegistry, server: &str) {
        let out = call(registry, &format!("mcp__{server}__call"), json!({})).await;
        assert_eq!(
            out.get("is_error"),
            Some(&Value::Bool(false)),
            "lazy discovery via proxy must succeed: {out}"
        );
    }

    fn assert_error_contains(envelope: &Value, needle: &str) {
        assert_eq!(
            envelope.get("is_error"),
            Some(&Value::Bool(true)),
            "expected error envelope, got: {envelope}"
        );
        assert!(
            envelope.to_string().contains(needle),
            "error envelope must contain {needle:?}, got: {envelope}"
        );
    }

    #[test]
    fn sanitize_and_clamp_match_upstream_rules() {
        assert_eq!(sanitize_mcp_name_component("a-b.c d/e"), "a_b_c_d_e");
        assert_eq!(sanitize_mcp_name_component("ok_Name9"), "ok_Name9");
        assert_eq!(mcp_prefixed_tool_name("srv", "echo"), "mcp__srv__echo");
        assert_eq!(
            mcp_prefixed_tool_name("my-server", "weird-name.tool"),
            "mcp__my_server__weird_name_tool"
        );
        // Clamp: 64 chars total, "_" + 8-char sha256-prefix suffix.
        let server = "s".repeat(40);
        let tool = "t".repeat(40);
        let full = format!("mcp__{server}__{tool}");
        let clamped = mcp_prefixed_tool_name(&server, &tool);
        assert_eq!(clamped.chars().count(), 64);
        let expected_suffix = format!("_{}", &sha256_hex(full.as_bytes())[..8]);
        assert!(clamped.ends_with(&expected_suffix), "{clamped}");
        assert_eq!(clamped, mcp_prefixed_tool_name(&server, &tool));
    }

    #[tokio::test]
    async fn register_and_call_echo_roundtrip() {
        let env = fake_env();
        let registry = HermesToolRegistry::new();
        registry
            .register_mcp_tools(vec![fake_config(&env, "fake", 10)])
            .expect("fake server registers lazily");
        // Lazy: only the proxy placeholder exists until first use;
        // no server process has been spawned by registration.
        assert!(
            registry.describe("mcp__fake__call").is_some(),
            "proxy placeholder registered at registration time"
        );
        assert!(
            registry.describe("mcp__fake__echo").is_none(),
            "real tools register on first use, not at registration: {:?}",
            registry
                .list()
                .iter()
                .map(|s| s.name.clone())
                .collect::<Vec<_>>()
        );
        discover(&registry, "fake").await;
        let spec = registry
            .describe("mcp__fake__echo")
            .expect("echo tool registered under prefixed name after discovery");
        assert_eq!(spec.description, "Echo the text argument");
        assert_eq!(spec.parameters["required"], json!(["text"]));

        let envelope = call(&registry, "mcp__fake__echo", json!({"text": "hello"})).await;
        assert_eq!(envelope.get("is_error"), Some(&Value::Bool(false)));
        assert!(
            envelope.to_string().contains("echo:hello"),
            "echo roundtrip failed: {envelope}"
        );
        // The proxy itself can invoke by raw name in the same turn.
        let envelope = call(
            &registry,
            "mcp__fake__call",
            json!({"tool": "echo", "arguments": {"text": "via-proxy"}}),
        )
        .await;
        assert!(
            envelope.to_string().contains("echo:via-proxy"),
            "proxy invocation failed: {envelope}"
        );
        let envelope = call(
            &registry,
            "mcp__fake__call",
            json!({"tool": "nope", "arguments": {}}),
        )
        .await;
        assert_error_contains(&envelope, "has no tool 'nope'");
    }

    #[tokio::test]
    async fn crash_mid_call_named_error_then_respawn_on_next_call() {
        let env = fake_env();
        let registry = HermesToolRegistry::new();
        registry
            .register_mcp_tools(vec![fake_config(&env, "fake", 10)])
            .expect("register");
        discover(&registry, "fake").await;
        let first_pid = read_pid(&env);

        let crashed = call(&registry, "mcp__fake__crash", json!({})).await;
        assert_error_contains(&crashed, "fake");
        assert_error_contains(&crashed, "died during tool 'crash' call");

        // Next call lazily respawns (new process) and succeeds.
        let envelope = call(&registry, "mcp__fake__echo", json!({"text": "back"})).await;
        assert!(
            envelope.to_string().contains("echo:back"),
            "respawned server must answer: {envelope}"
        );
        assert_ne!(read_pid(&env), first_pid, "respawn must be a new process");
    }

    #[tokio::test]
    async fn permanent_death_respawn_failure_is_named_error() {
        let env = fake_env();
        let registry = HermesToolRegistry::new();
        registry
            .register_mcp_tools(vec![fake_config(&env, "fake", 10)])
            .expect("register");
        discover(&registry, "fake").await;

        let died = call(&registry, "mcp__fake__dieflag", json!({})).await;
        assert_error_contains(&died, "died during tool 'dieflag' call");

        // The flag makes every respawn exit before the handshake:
        // restart once, then a named error — never fake success.
        let failed = call(&registry, "mcp__fake__echo", json!({"text": "x"})).await;
        assert_error_contains(&failed, "respawn failed");
        assert_error_contains(&failed, "fake");
    }

    #[tokio::test]
    async fn call_timeout_is_named_error() {
        let env = fake_env();
        let registry = HermesToolRegistry::new();
        registry
            .register_mcp_tools(vec![fake_config(&env, "fake", 1)])
            .expect("register");
        discover(&registry, "fake").await;
        let envelope = call(&registry, "mcp__fake__slow", json!({})).await;
        assert_error_contains(&envelope, "timed out");
        assert_error_contains(&envelope, "slow");
    }

    #[tokio::test]
    async fn child_env_is_config_only_not_parent_secrets() {
        let env = fake_env();
        let mut config = fake_config(&env, "fake", 10);
        config
            .env
            .insert("MCP_PROBE".to_string(), "from-config".to_string());
        // SAFETY: unique var names; only this test's server reads them,
        // and the scrubbed baseline never forwards them wholesale.
        unsafe {
            std::env::set_var("MCP_PROBE", "from-parent");
            std::env::set_var("PARENT_ONLY_SECRET", "parent-secret");
        }
        let registry = HermesToolRegistry::new();
        registry.register_mcp_tools(vec![config]).expect("register");
        discover(&registry, "fake").await;
        let envelope = call(&registry, "mcp__fake__envprobe", json!({})).await;
        unsafe {
            std::env::remove_var("MCP_PROBE");
            std::env::remove_var("PARENT_ONLY_SECRET");
        }
        let body = envelope.to_string();
        assert!(body.contains("from-config"), "config env wins: {body}");
        assert!(
            !body.contains("from-parent"),
            "parent value overridden: {body}"
        );
        assert!(
            !body.contains("parent-secret"),
            "parent-only secret must not leak: {body}"
        );
        assert!(body.contains("<absent>"), "parent-only key absent: {body}");
    }

    #[tokio::test]
    async fn weird_tool_names_are_sanitized_at_registration() {
        let env = fake_env();
        let registry = HermesToolRegistry::new();
        registry
            .register_mcp_tools(vec![fake_config(&env, "fake", 10)])
            .expect("register");
        discover(&registry, "fake").await;
        assert!(
            registry.describe("mcp__fake__weird_name_tool").is_some(),
            "sanitized name must be registered: {:?}",
            registry
                .list()
                .iter()
                .map(|s| s.name.clone())
                .collect::<Vec<_>>()
        );
        let envelope = call(&registry, "mcp__fake__weird_name_tool", json!({})).await;
        assert!(
            envelope.to_string().contains("ok:weird-name.tool"),
            "handler must call the raw wire name: {envelope}"
        );
    }

    #[tokio::test]
    async fn nontext_blocks_named_and_structured_forwarded() {
        let env = fake_env();
        let registry = HermesToolRegistry::new();
        registry
            .register_mcp_tools(vec![fake_config(&env, "fake", 10)])
            .expect("register");
        discover(&registry, "fake").await;

        let image = call(&registry, "mcp__fake__image", json!({})).await;
        let body = image.to_string();
        assert!(
            body.contains("mcp image content omitted"),
            "image named: {body}"
        );
        assert!(body.contains("image/png"), "mime named: {body}");
        assert!(body.contains("after-image"), "text kept: {body}");
        assert!(
            !body.contains("AAEC"),
            "base64 data must not be dumped: {body}"
        );

        let structured = call(&registry, "mcp__fake__structured", json!({})).await;
        assert_eq!(structured.get("is_error"), Some(&Value::Bool(false)));
        let payload = structured.get("content").expect("payload hoisted");
        assert_eq!(payload["result"], json!("done"));
        assert_eq!(payload["structuredContent"], json!({"answer": 42}));
    }

    #[test]
    fn empty_server_list_registers_nothing() {
        let registry = HermesToolRegistry::new();
        registry
            .register_mcp_tools(vec![])
            .expect("empty list is an honest no-op");
        assert!(registry.list().is_empty());
    }

    #[tokio::test]
    async fn http_config_registers_lazy_placeholder_without_network() {
        // An HTTP config registers the same lazy proxy placeholder
        // as stdio: registration spawns/connects nothing, so an
        // unresolvable host cannot block or fail turn startup.
        let registry = HermesToolRegistry::new();
        let mut config = McpServerConfig::new("notion", "");
        config.url = Some("https://example.invalid/mcp".to_string());
        config.headers.insert(
            "Authorization".to_string(),
            "Bearer resolved-from-profile".to_string(),
        );
        let started = Instant::now();
        registry
            .register_mcp_tools(vec![config])
            .expect("http server registers lazily");
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "registration must not connect, took {:?}",
            started.elapsed()
        );
        assert!(
            registry.describe("mcp__notion__call").is_some(),
            "lazy proxy placeholder registered at registration time"
        );
        assert_eq!(
            registry.list().len(),
            1,
            "only the placeholder exists before first use"
        );
        // A first call answers a named error (never fake success,
        // never a spawned stdio command): the HTTP wire stage is
        // separate from this stdio client.
        let envelope = call(&registry, "mcp__notion__call", json!({})).await;
        assert_error_contains(&envelope, "notion");
        assert_error_contains(&envelope, "HTTP");
        assert!(
            !envelope.to_string().contains("resolved-from-profile"),
            "header credential must never surface: {envelope}"
        );
    }

    #[test]
    fn http_config_with_tls_refusals_is_named() {
        // ssl_verify:false refuses by name (TLS verification
        // stays on); nothing registers for that server.
        let registry = HermesToolRegistry::new();
        let mut config = McpServerConfig::new("webby", "");
        config.url = Some("https://example.invalid/mcp".to_string());
        config.ssl_verify = false;
        let error = registry
            .register_mcp_tools(vec![config])
            .expect_err("ssl_verify:false must be refused");
        let message = error.to_string();
        assert!(message.contains("webby"), "names the server: {message}");
        assert!(
            message.contains("ssl_verify"),
            "names the refused setting: {message}"
        );
        assert!(registry.list().is_empty(), "nothing registered");
    }

    #[test]
    fn http_config_with_custom_cert_is_named() {
        // Custom client certificates are unsupported and refuse
        // by name rather than being silently ignored.
        let registry = HermesToolRegistry::new();
        let mut config = McpServerConfig::new("webby", "");
        config.url = Some("https://example.invalid/mcp".to_string());
        config.client_cert = Some("/tmp/client.pem".to_string());
        let error = registry
            .register_mcp_tools(vec![config])
            .expect_err("custom client_cert must be refused");
        let message = error.to_string();
        assert!(message.contains("webby"), "names the server: {message}");
        assert!(
            message.contains("client_cert"),
            "names the refused field: {message}"
        );
        assert!(registry.list().is_empty(), "nothing registered");
    }

    #[test]
    fn http_config_with_reserved_or_controlled_header_is_named() {
        // Protocol-managed headers (session, protocol version,
        // host) cannot be overridden by owner config: the wire
        // sets them itself.
        let registry = HermesToolRegistry::new();
        let mut config = McpServerConfig::new("webby", "");
        config.url = Some("https://example.invalid/mcp".to_string());
        config
            .headers
            .insert("MCP-Session-Id".to_string(), "hijack".to_string());
        let error = registry
            .register_mcp_tools(vec![config])
            .expect_err("reserved header override must be refused");
        let message = error.to_string();
        assert!(message.contains("webby"), "names the server: {message}");
        assert!(
            message.contains("reserved header"),
            "names the refusal: {message}"
        );
        assert!(!message.contains("hijack"), "value never echoed: {message}");
        assert!(registry.list().is_empty(), "nothing registered");

        // Control characters in a header value are refused, and
        // the echoed name is flattened.
        let registry = HermesToolRegistry::new();
        let mut config = McpServerConfig::new("webby", "");
        config.url = Some("https://example.invalid/mcp".to_string());
        config
            .headers
            .insert("X-Ok".to_string(), "bad\r\nvalue".to_string());
        let error = registry
            .register_mcp_tools(vec![config])
            .expect_err("control characters must be refused");
        let message = error.to_string();
        assert!(message.contains("webby"), "names the server: {message}");
        assert!(
            message.contains("invalid header"),
            "names the refusal: {message}"
        );
        assert!(!message.contains("bad"), "value never echoed: {message}");
        assert!(registry.list().is_empty(), "nothing registered");
    }

    #[test]
    fn http_transport_without_url_and_unknown_transport_are_named() {
        let registry = HermesToolRegistry::new();
        let mut config = McpServerConfig::new("nourl", "");
        config.transport = Some("streamable-http".to_string());
        let error = registry
            .register_mcp_tools(vec![config])
            .expect_err("HTTP transport without url must be refused");
        let message = error.to_string();
        assert!(message.contains("nourl"), "names the server: {message}");
        assert!(message.contains("url"), "names the gap: {message}");
        assert!(registry.list().is_empty(), "nothing registered");

        let registry = HermesToolRegistry::new();
        let mut config = McpServerConfig::new("sockety", "python3");
        config.transport = Some("websocket".to_string());
        let error = registry
            .register_mcp_tools(vec![config])
            .expect_err("unknown transport must be refused");
        let message = error.to_string();
        assert!(message.contains("sockety"), "names the server: {message}");
        assert!(
            message.contains("websocket"),
            "names the transport: {message}"
        );
        assert!(registry.list().is_empty(), "nothing registered");
    }

    #[test]
    fn http_read_timeout_is_300s_floor_raised_to_tool_timeout() {
        // Upstream `_resolve_http_read_timeout`: idle HTTP/SSE
        // reads wait at least 300s, and longer when the server's
        // tool timeout is larger.
        assert_eq!(
            mcp_http_read_timeout(Duration::from_secs(10)),
            Duration::from_secs(300)
        );
        assert_eq!(
            mcp_http_read_timeout(Duration::from_secs(300)),
            Duration::from_secs(300)
        );
        assert_eq!(
            mcp_http_read_timeout(Duration::from_secs(900)),
            Duration::from_secs(900)
        );
    }

    #[tokio::test]
    async fn missing_binary_registers_lazily_and_first_call_names_error() {
        let registry = HermesToolRegistry::new();
        let config = McpServerConfig::new("ghost", "/nonexistent/mcp-binary-xyz-123");
        // Lazy registration: stores the config and returns
        // promptly without spawning — an unreachable server must
        // not block turn startup.
        let started = Instant::now();
        registry
            .register_mcp_tools(vec![config])
            .expect("lazy registration must not spawn or fail");
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "registration must return promptly, took {:?}",
            started.elapsed()
        );
        assert!(
            registry.describe("mcp__ghost__call").is_some(),
            "only the proxy placeholder is registered before first use"
        );
        // First call: discovery attempts the spawn and returns a
        // named error payload (never fake success).
        let envelope = call(&registry, "mcp__ghost__call", json!({})).await;
        assert_error_contains(&envelope, "ghost");
        assert_error_contains(&envelope, "spawn");
        assert!(
            registry.describe("mcp__ghost__echo").is_none(),
            "no real tools registered for an unreachable server"
        );
    }

    #[test]
    fn placeholder_name_collision_is_named_registration_error() {
        let registry = HermesToolRegistry::new();
        // "a-b" and "a.b" sanitize to the same placeholder name.
        let error = registry
            .register_mcp_tools(vec![
                McpServerConfig::new("a-b", "/nonexistent/mcp-binary-xyz-123"),
                McpServerConfig::new("a.b", "/nonexistent/mcp-binary-xyz-123"),
            ])
            .expect_err("colliding placeholder names must be refused");
        let message = error.to_string();
        assert!(
            message.contains("collision"),
            "names the collision: {message}"
        );
        assert!(
            message.contains("mcp__a_b__call"),
            "lists the colliding name: {message}"
        );
        // The healthy first registration stands; the colliding
        // server contributed nothing.
        let names: Vec<String> = registry.list().into_iter().map(|s| s.name).collect();
        assert_eq!(names, vec!["mcp__a_b__call".to_string()]);
    }

    #[test]
    fn duplicate_server_names_rejected_before_spawn() {
        let registry = HermesToolRegistry::new();
        let error = registry
            .register_mcp_tools(vec![
                McpServerConfig::new("dup", "python3"),
                McpServerConfig::new("dup", "python3"),
            ])
            .expect_err("duplicate names must be rejected");
        assert!(
            matches!(error, ContractsError::InvalidInput(_)),
            "expected InvalidInput, got {error:?}"
        );
    }

    #[tokio::test]
    async fn oversized_line_is_refused_and_next_call_respawns() {
        let env = fake_env();
        let registry = HermesToolRegistry::new();
        registry
            .register_mcp_tools(vec![fake_config(&env, "fake", 10)])
            .expect("register");
        discover(&registry, "fake").await;
        let first_pid = read_pid(&env);

        let envelope = call(&registry, "mcp__fake__bigline", json!({})).await;
        assert_error_contains(&envelope, "exceeding the");
        assert_error_contains(&envelope, "byte cap");

        // The connection was reset; the next call respawns a
        // fresh server process and succeeds.
        let envelope = call(&registry, "mcp__fake__echo", json!({"text": "back"})).await;
        assert!(
            envelope.to_string().contains("echo:back"),
            "respawned server must answer: {envelope}"
        );
        assert_ne!(read_pid(&env), first_pid, "respawn must be a new process");
    }

    #[tokio::test]
    async fn oversized_structured_content_is_named_error_not_dumped() {
        let env = fake_env();
        let registry = HermesToolRegistry::new();
        registry
            .register_mcp_tools(vec![fake_config(&env, "fake", 10)])
            .expect("register");
        discover(&registry, "fake").await;
        let envelope = call(&registry, "mcp__fake__bigstructured", json!({})).await;
        assert_error_contains(&envelope, "structuredContent exceeds");
        let body = envelope.to_string();
        assert!(
            !body.contains(&"y".repeat(1000)),
            "oversized structured content must not be dumped"
        );
        assert!(
            body.len() < 5000,
            "error payload stays bounded: {} bytes",
            body.len()
        );
    }

    #[tokio::test]
    async fn server_error_text_is_redacted_of_credentials() {
        let env = fake_env();
        let registry = HermesToolRegistry::new();
        registry
            .register_mcp_tools(vec![fake_config(&env, "fake", 10)])
            .expect("register");
        discover(&registry, "fake").await;
        let envelope = call(&registry, "mcp__fake__secretfail", json!({})).await;
        assert_eq!(
            envelope.get("is_error"),
            Some(&Value::Bool(true)),
            "secretfail must surface as an error: {envelope}"
        );
        let body = envelope.to_string();
        assert!(
            !body.contains("secretTokenValue"),
            "credential value must be scrubbed: {body}"
        );
        assert!(
            !body.contains("abcdefghijklmnopqrstuvwxyz0123"),
            "bearer token must be scrubbed: {body}"
        );
        assert!(body.contains("[REDACTED]"), "redaction marked: {body}");
        assert!(body.contains("auth failed"), "context kept: {body}");
    }

    #[test]
    fn redact_secrets_scrubs_credential_shapes_and_keeps_prose() {
        let out = redact_secrets(
            "auth failed token=sk-secretTokenValue1234567890 \
             Bearer abcdefghijklmnopqrstuvwxyz0123456789 end",
        );
        assert!(!out.contains("secretTokenValue"), "{out}");
        assert!(!out.contains("abcdefghijklmnopqrstuvwxyz0123"), "{out}");
        assert!(out.contains("[REDACTED]"), "{out}");
        assert!(out.contains("auth failed"), "{out}");

        let auth = redact_secrets("Authorization: Bearer abcdefghijklmnopqrstuvwxyz0123456789");
        assert!(!auth.contains("abcdefghijklmnopqrstuvwxyz0123"), "{auth}");

        let jwt = redact_secrets(
            "bad jwt eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.\
             eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3AA3v3zPermm5M",
        );
        assert!(!jwt.contains("eyJhbGci"), "{jwt}");

        let run = redact_secrets("blob a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0c1d2e3f4 done");
        assert!(!run.contains("a1b2c3d4e5f6"), "{run}");

        assert_eq!(
            redact_secrets("tool 'echo' timed out after 300s"),
            "tool 'echo' timed out after 300s"
        );
        let word = "a".repeat(40);
        assert_eq!(
            redact_secrets(&format!("word {word} end")),
            format!("word {word} end")
        );
    }

    #[tokio::test]
    async fn sanitized_name_collision_registers_none_of_server_tools() {
        let env = fake_env();
        let mut config = fake_config(&env, "collider", 10);
        config.args.push("collide".to_string());
        let registry = HermesToolRegistry::new();
        registry
            .register_mcp_tools(vec![config])
            .expect("lazy registration succeeds; collision is named at discovery");
        let envelope = call(&registry, "mcp__collider__call", json!({})).await;
        assert_error_contains(&envelope, "collision");
        assert_error_contains(&envelope, "mcp__collider__a_b");
        assert_error_contains(&envelope, "mcp__collider__call");
        assert!(
            registry.describe("mcp__collider__a_b").is_none(),
            "colliding tools must not be registered"
        );
        let names: Vec<String> = registry.list().into_iter().map(|s| s.name).collect();
        assert_eq!(
            names,
            vec!["mcp__collider__call".to_string()],
            "only the proxy placeholder from this server may exist"
        );
    }

    #[tokio::test]
    async fn discovery_byte_budget_truncates_paginated_listing() {
        let env = fake_env();
        let mut config = fake_config(&env, "pager", 10);
        config.args.push("paginate-bytes".to_string());
        let registry = HermesToolRegistry::new();
        registry.register_mcp_tools(vec![config]).expect("register");
        // 20 tools/page x 8000-byte descriptions with a cursor that
        // never ends: the 50-page cap alone would retain ~26 MB of
        // descriptions/schemas, so the cumulative byte budget must
        // truncate discovery first, with a named error, and register
        // none of the server's tools.
        let envelope = call(&registry, "mcp__pager__call", json!({})).await;
        assert_error_contains(&envelope, "discovery budget exceeded");
        assert_error_contains(&envelope, "truncated");
        assert_error_contains(&envelope, "byte discovery cap");
        let body = envelope.to_string();
        assert!(
            !body.contains("50 pages"),
            "byte budget must trip before the page cap: {body}"
        );
        assert!(
            body.len() < 5000,
            "error payload stays bounded despite megabytes streamed: {} bytes",
            body.len()
        );
        assert!(
            registry.describe("mcp__pager__tool0").is_none(),
            "no tools registered from a truncated listing"
        );
        let names: Vec<String> = registry.list().into_iter().map(|s| s.name).collect();
        assert_eq!(names, vec!["mcp__pager__call".to_string()]);
    }

    #[tokio::test]
    async fn discovery_tool_count_budget_truncates_paginated_listing() {
        let env = fake_env();
        let mut config = fake_config(&env, "pager", 10);
        config.args.push("paginate-count".to_string());
        let registry = HermesToolRegistry::new();
        registry.register_mcp_tools(vec![config]).expect("register");
        // 100 tiny tools/page with a cursor that never ends: byte
        // use stays far below the cap, so the tool-count budget is
        // what must truncate discovery (at page 11, not 50).
        let envelope = call(&registry, "mcp__pager__call", json!({})).await;
        assert_error_contains(&envelope, "discovery budget exceeded");
        assert_error_contains(
            &envelope,
            &format!("more than {MAX_DISCOVERED_TOOLS} tools"),
        );
        let body = envelope.to_string();
        assert!(
            !body.contains("byte discovery cap"),
            "count budget, not byte budget, must trip: {body}"
        );
        assert!(
            registry.describe("mcp__pager__tool0").is_none(),
            "no tools registered from a truncated listing"
        );
        let names: Vec<String> = registry.list().into_iter().map(|s| s.name).collect();
        assert_eq!(names, vec!["mcp__pager__call".to_string()]);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn dropping_registry_kills_spawned_server() {
        let env = fake_env();
        let registry = HermesToolRegistry::new();
        registry
            .register_mcp_tools(vec![fake_config(&env, "fake", 10)])
            .expect("register");
        discover(&registry, "fake").await;
        let _ = call(&registry, "mcp__fake__echo", json!({"text": "hi"})).await;
        let pid = read_pid(&env);
        assert!(
            std::path::Path::new(&format!("/proc/{pid}")).exists(),
            "server alive while registered (pid {pid})"
        );
        drop(registry);
        let mut gone = false;
        for _ in 0..40 {
            if !std::path::Path::new(&format!("/proc/{pid}")).exists() {
                gone = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(gone, "server pid {pid} must not outlive the registry");
    }

    #[tokio::test]
    async fn mcp_server_ping_answers_matching_id() {
        let env = fake_env();
        let mut config = fake_config(&env, "live", 10);
        config.args.push("live".to_string());
        let registry = HermesToolRegistry::new();
        registry.register_mcp_tools(vec![config]).expect("register");
        discover(&registry, "live").await;

        // A numeric server ping interleaved with the client
        // request: the fake withholds its tools/call reply until
        // the ping result carrying the exact numeric id arrives.
        let envelope = call(&registry, "mcp__live__pingprobe", json!({"ping_id": 42})).await;
        assert_eq!(
            envelope.get("is_error"),
            Some(&Value::Bool(false)),
            "{envelope}"
        );
        assert_eq!(
            envelope["content"]["result"],
            json!("ping:ok:42"),
            "{envelope}"
        );

        // String ids round-trip exactly too.
        let envelope = call(
            &registry,
            "mcp__live__pingprobe",
            json!({"ping_id": "srv-007"}),
        )
        .await;
        assert_eq!(
            envelope["content"]["result"],
            json!("ping:ok:\"srv-007\""),
            "{envelope}"
        );

        // Unknown server requests keep -32601 with the matching
        // id and never echo the uncontrolled parameter blob.
        let envelope = call(
            &registry,
            "mcp__live__unknownprobe",
            json!({"probe_id": "u-1", "blob": "blob-secret-value"}),
        )
        .await;
        assert_eq!(
            envelope["content"]["result"],
            json!("unknown:-32601:False:True"),
            "{envelope}"
        );
        assert!(
            !envelope.to_string().contains("blob-secret-value"),
            "parameter blob must not echo: {envelope}"
        );
    }

    #[tokio::test]
    async fn mcp_list_changed_replaces_only_owned_tools() {
        let env = fake_env();
        let other_env = fake_env();
        let mut live = fake_config(&env, "live", 10);
        live.args.push("live".to_string());
        let registry = HermesToolRegistry::new();
        registry
            .register_mcp_tools(vec![live, fake_config(&other_env, "other", 10)])
            .expect("register");
        discover(&registry, "live").await;
        discover(&registry, "other").await;
        let other_before = registry
            .describe("mcp__other__echo")
            .expect("other server echo registered");
        assert_eq!(
            registry
                .describe("mcp__live__alpha")
                .expect("alpha registered")
                .description,
            "Alpha v1"
        );
        assert!(registry.describe("mcp__live__gone").is_some());

        // The fake switches alpha/beta to generation 2 schemas,
        // drops `gone`, and sends duplicate list_changed
        // notifications (plus prompts/logging noise) ahead of its
        // tools/call reply.
        let bumped = call(&registry, "mcp__live__bump", json!({})).await;
        assert_eq!(
            bumped.get("is_error"),
            Some(&Value::Bool(false)),
            "{bumped}"
        );
        assert!(
            !bumped.to_string().contains("raw-log-should-not-surface"),
            "raw logs never reach model-visible results: {bumped}"
        );

        let alpha = registry
            .describe("mcp__live__alpha")
            .expect("alpha replaced");
        assert_eq!(alpha.description, "Alpha v2");
        assert_eq!(alpha.parameters["required"], json!(["number"]));
        let beta = registry.describe("mcp__live__beta").expect("beta replaced");
        assert_eq!(beta.description, "Beta v2");
        assert_eq!(
            beta.parameters["properties"]["flag"]["type"],
            json!("boolean")
        );
        assert!(
            registry.describe("mcp__live__gone").is_none(),
            "permanently removed tool is dropped"
        );
        assert!(
            registry.describe("mcp__live__pingprobe").is_some(),
            "unaffected owned tool kept"
        );
        assert!(
            registry.describe("mcp__live__call").is_some(),
            "lazy proxy kept"
        );

        // The other server's entry is untouched by the refresh.
        let other_after = registry
            .describe("mcp__other__echo")
            .expect("other echo kept");
        assert_eq!(other_after.description, other_before.description);
        assert_eq!(other_after.parameters, other_before.parameters);

        // Duplicate notifications coalesced into one refresh:
        // discovery plus exactly one refresh listing.
        let counted = call(&registry, "mcp__live__listcalls", json!({})).await;
        assert_eq!(
            counted["content"]["result"],
            json!("listcalls:2"),
            "{counted}"
        );
    }

    #[tokio::test]
    async fn mcp_collision_refresh_keeps_old_catalogue() {
        let env = fake_env();
        let mut config = fake_config(&env, "live", 10);
        config.args.push("live".to_string());
        let registry = HermesToolRegistry::new();
        registry.register_mcp_tools(vec![config]).expect("register");
        discover(&registry, "live").await;

        // Generation 2 applies cleanly first.
        let bumped = call(&registry, "mcp__live__bump", json!({})).await;
        assert_eq!(
            bumped.get("is_error"),
            Some(&Value::Bool(false)),
            "{bumped}"
        );
        assert_eq!(
            registry
                .describe("mcp__live__alpha")
                .expect("alpha at v2")
                .description,
            "Alpha v2"
        );

        // Generation 3 collides within its own listing (`b-eta`
        // and `b.eta` sanitize to one name): the refresh must
        // keep the entire prior catalogue atomically — alpha
        // stays at v2 — and must not fail the triggering call.
        let bumped = call(&registry, "mcp__live__bump_collide", json!({})).await;
        assert_eq!(
            bumped.get("is_error"),
            Some(&Value::Bool(false)),
            "refresh failure must not fail the call: {bumped}"
        );
        let alpha = registry.describe("mcp__live__alpha").expect("alpha kept");
        assert_eq!(alpha.description, "Alpha v2", "prior catalogue kept whole");
        assert_eq!(alpha.parameters["required"], json!(["number"]));
        assert_eq!(
            registry
                .describe("mcp__live__beta")
                .expect("beta kept")
                .description,
            "Beta v2"
        );
        assert!(
            registry.describe("mcp__live__b_eta").is_none(),
            "colliding generation never registers"
        );
        assert!(registry.describe("mcp__live__call").is_some(), "proxy kept");
        assert!(
            registry.describe("mcp__live__pingprobe").is_some(),
            "owned tools kept"
        );

        // The next call retries the refresh, fails the same way,
        // and still serves the prior catalogue successfully.
        let counted = call(&registry, "mcp__live__listcalls", json!({})).await;
        assert_eq!(
            counted.get("is_error"),
            Some(&Value::Bool(false)),
            "{counted}"
        );
        assert_eq!(
            registry
                .describe("mcp__live__alpha")
                .expect("alpha still kept")
                .description,
            "Alpha v2"
        );
    }

    /// Recording fake elicitation host for the D7a tests: keeps
    /// every request it was shown, optionally delays (to outlive
    /// a deadline), then returns its canned result.
    struct RecordingHost {
        calls: Arc<Mutex<Vec<Value>>>,
        reply: Value,
        delay: Duration,
    }

    impl RecordingHost {
        fn new(reply: Value) -> Arc<Self> {
            Arc::new(Self {
                calls: Arc::new(Mutex::new(Vec::new())),
                reply,
                delay: Duration::ZERO,
            })
        }

        fn delayed(reply: Value, delay: Duration) -> Arc<Self> {
            Arc::new(Self {
                calls: Arc::new(Mutex::new(Vec::new())),
                reply,
                delay,
            })
        }

        fn call_count(&self) -> usize {
            self.calls.lock().expect("calls lock").len()
        }
    }

    impl McpServerRequests for RecordingHost {
        fn elicit(&self, request: Value, _deadline: Instant) -> Result<Value, String> {
            self.calls.lock().expect("calls lock").push(request);
            if !self.delay.is_zero() {
                std::thread::sleep(self.delay);
            }
            Ok(self.reply.clone())
        }

        fn sample(&self, _request: Value, _deadline: Instant) -> Result<Value, String> {
            Err("sampling not configured on RecordingHost".to_string())
        }
    }

    /// The fake server's echoed elicitation reply text out of a
    /// dispatch envelope (`content.result`), unescaped for
    /// needle assertions.
    fn elicited_text(envelope: &Value) -> String {
        envelope
            .pointer("/content/result")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| envelope.to_string())
    }

    fn elicit_injection(
        host: Option<Arc<dyn McpServerRequests>>,
        server: &str,
        timeout: Duration,
    ) -> McpServerRequestInjection {
        McpServerRequestInjection {
            host,
            elicitation: [(
                server.to_string(),
                McpElicitationSettings {
                    enabled: true,
                    timeout,
                },
            )]
            .into_iter()
            .collect(),
            sampling: HashMap::new(),
        }
    }

    /// D7a: a form-mode elicitation mid-call is collected through
    /// the host snapshot bound to the current call/turn only:
    /// first-turn host values win on the first call, then the
    /// swapped-in current host answers the next call and the
    /// stale host is never consulted again. Values arrive typed
    /// (string age coerced to an integer, yes/no to a boolean,
    /// enum label to its value), the schema default fills the
    /// blank optional field, and unknown content keys are dropped.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn mcp_elicitation_form_uses_only_current_turn() {
        let env = fake_env();
        let first_host = RecordingHost::new(json!({
            "action": "accept",
            "content": {
                "name": " Ada ", "age": "37", "agree": "yes",
                "color": "Blue", "evil": "drop-me",
            },
        }));
        let second_host = RecordingHost::new(json!({
            "action": "accept",
            "content": {
                "name": "Grace", "age": "41", "agree": "no",
                "color": "red", "note": "hi",
            },
        }));
        let slot: Arc<Mutex<Option<Arc<dyn McpServerRequests>>>> =
            Arc::new(Mutex::new(Some(first_host.clone())));
        let client = Arc::new(McpClient::new(SpawnSpec {
            name: "fake".to_string(),
            command: "python3".to_string(),
            args: vec![
                env.script.to_string_lossy().into_owned(),
                env.pidfile.to_string_lossy().into_owned(),
                env.flagfile.to_string_lossy().into_owned(),
            ],
            env: BTreeMap::new(),
            timeout: Duration::from_secs(15),
            http: None,
            call_handle: Arc::new(Mutex::new(None)),
            elicitation_enabled: true,
            elicitation_timeout: Duration::from_secs(300),
            sampling: McpSamplingSettings::default(),
            sampling_rate: Arc::new(Mutex::new(VecDeque::new())),
            sampling_tool_rounds: Arc::new(Mutex::new(0)),
            server_requests: Arc::clone(&slot),
        }));
        let tools_map: Arc<RwLock<HashMap<String, RegisteredTool>>> =
            Arc::new(RwLock::new(HashMap::new()));
        let weak = Arc::downgrade(&tools_map);

        let first = client
            .call_blocking("elicitprobe", &json!({"kind": "form"}), &weak)
            .expect("first elicitation call succeeds");
        let text = first["result"]
            .as_str()
            .expect("rendered result text")
            .to_string();
        assert!(
            text.contains(r#""action": "accept""#),
            "first reply accepts: {text}"
        );
        assert!(
            text.contains(r#""name": "Ada""#),
            "string answer trimmed and typed: {text}"
        );
        assert!(text.contains(r#""age": 37"#), "integer coerced: {text}");
        assert!(text.contains(r#""agree": true"#), "boolean coerced: {text}");
        assert!(
            text.contains(r#""color": "blue""#),
            "enum label maps to value: {text}"
        );
        assert!(
            text.contains(r#""note": "none""#),
            "schema default fills blank: {text}"
        );
        assert!(
            !text.contains("drop-me"),
            "unknown content key dropped, never sent: {text}"
        );
        assert_eq!(first_host.call_count(), 1);

        // Next turn swaps the host snapshot: only the current host
        // answers now; the stale first host is never consulted.
        *slot.lock().expect("slot lock") = Some(second_host.clone());
        let second = client
            .call_blocking("elicitprobe", &json!({"kind": "form"}), &weak)
            .expect("second elicitation call succeeds");
        let text = second["result"]
            .as_str()
            .expect("rendered result text")
            .to_string();
        assert!(
            text.contains(r#""name": "Grace""#),
            "current-turn host answered: {text}"
        );
        assert!(
            text.contains(r#""agree": false"#),
            "current-turn boolean coerced: {text}"
        );
        assert_eq!(first_host.call_count(), 1, "stale host never reused");
        assert_eq!(second_host.call_count(), 1);
    }

    /// D7a: URL-mode elicitation is always declined, without
    /// consulting the host (no browser opening, no model or user
    /// consumption of the URL).
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn mcp_elicitation_url_declined() {
        let env = fake_env();
        let host = RecordingHost::new(json!({"action": "accept", "content": {}}));
        let registry = HermesToolRegistry::new();
        registry
            .register_mcp_tools_with_requests(
                vec![fake_config(&env, "fake", 15)],
                elicit_injection(Some(host.clone()), "fake", Duration::from_secs(300)),
            )
            .expect("register with elicitation host");
        discover(&registry, "fake").await;
        let envelope = call(&registry, "mcp__fake__elicitprobe", json!({"kind": "url"})).await;
        assert_eq!(envelope.get("is_error"), Some(&Value::Bool(false)));
        let text = elicited_text(&envelope);
        assert!(
            text.contains(r#""action": "decline""#),
            "url mode declines: {text}"
        );
        assert_eq!(host.call_count(), 0, "host never consulted for url mode");
    }

    /// D7a: with elicitation enabled but no host surface at all
    /// (headless turn), a form elicitation declines instead of
    /// blocking or fabricating an answer.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn mcp_elicitation_headless_declined() {
        let env = fake_env();
        let registry = HermesToolRegistry::new();
        registry
            .register_mcp_tools_with_requests(
                vec![fake_config(&env, "fake", 15)],
                elicit_injection(None, "fake", Duration::from_secs(300)),
            )
            .expect("register headless");
        discover(&registry, "fake").await;
        let envelope = call(&registry, "mcp__fake__elicitprobe", json!({"kind": "form"})).await;
        assert_eq!(envelope.get("is_error"), Some(&Value::Bool(false)));
        let text = elicited_text(&envelope);
        assert!(
            text.contains(r#""action": "decline""#),
            "headless elicitation declines: {text}"
        );
    }

    /// D7a: a host answer that lands after the elicitation
    /// deadline is discarded late input — the server gets
    /// `{"action":"cancel"}`, never the tardy accept content,
    /// and no browser/model consumption happens.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn mcp_elicitation_deadline_cancels() {
        let env = fake_env();
        let host = RecordingHost::delayed(
            json!({
                "action": "accept",
                "content": {"name": "Late", "age": "1", "agree": "yes", "color": "red"},
            }),
            Duration::from_millis(500),
        );
        let registry = HermesToolRegistry::new();
        registry
            .register_mcp_tools_with_requests(
                vec![fake_config(&env, "fake", 15)],
                elicit_injection(Some(host.clone()), "fake", Duration::from_millis(120)),
            )
            .expect("register with short elicitation timeout");
        discover(&registry, "fake").await;
        let envelope = call(&registry, "mcp__fake__elicitprobe", json!({"kind": "form"})).await;
        assert_eq!(envelope.get("is_error"), Some(&Value::Bool(false)));
        let text = elicited_text(&envelope);
        assert!(
            text.contains(r#""action": "cancel""#),
            "late answer cancels: {text}"
        );
        assert!(
            !text.contains("Late"),
            "late answer content discarded, never sent: {text}"
        );
        assert_eq!(host.call_count(), 1, "host was asked, then discarded");
    }

    /// Recording fake sampling host for the D7b tests: keeps
    /// every normalized request it was shown and returns one
    /// canned provider-shaped reply.
    struct SamplingHost {
        calls: Arc<Mutex<Vec<Value>>>,
        reply: Value,
    }

    impl SamplingHost {
        fn new(reply: Value) -> Arc<Self> {
            Arc::new(Self {
                calls: Arc::new(Mutex::new(Vec::new())),
                reply,
            })
        }

        fn call_count(&self) -> usize {
            self.calls.lock().expect("calls lock").len()
        }
    }

    impl McpServerRequests for SamplingHost {
        fn elicit(&self, _request: Value, _deadline: Instant) -> Result<Value, String> {
            Err("elicitation not configured on SamplingHost".to_string())
        }

        fn sample(&self, request: Value, _deadline: Instant) -> Result<Value, String> {
            self.calls.lock().expect("calls lock").push(request);
            Ok(self.reply.clone())
        }
    }

    fn sample_injection(
        host: Option<Arc<dyn McpServerRequests>>,
        server: &str,
        settings: McpSamplingSettings,
    ) -> McpServerRequestInjection {
        McpServerRequestInjection {
            host,
            elicitation: HashMap::new(),
            sampling: [(server.to_string(), settings)].into_iter().collect(),
        }
    }

    /// The fake server's echoed sampling reply text out of a
    /// dispatch envelope (`content.result`).
    fn sampled_text(envelope: &Value) -> String {
        envelope
            .pointer("/content/result")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| envelope.to_string())
    }

    /// D7b: on a handshake that negotiated sampling (policy
    /// enabled, host bound, server declares it back), a
    /// mid-call `sampling/createMessage` reaches the host
    /// snapshot with only bounded server fields — output
    /// tokens capped at the default 4096, the server's own
    /// message and system prompt, nothing grafted — and the
    /// validated protocol result (`endTurn` from provider
    /// `stop`) goes back on the same connection.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn mcp_sampling_negotiated_round_trip() {
        let env = fake_env();
        let host = SamplingHost::new(json!({
            "role": "assistant",
            "model": "probe-model",
            "content": [{"type": "text", "text": "sampled!"}],
            "finishReason": "stop",
        }));
        let registry = HermesToolRegistry::new();
        registry
            .register_mcp_tools_with_requests(
                vec![fake_config(&env, "fake", 15)],
                sample_injection(
                    Some(host.clone()),
                    "fake",
                    McpSamplingSettings {
                        enabled: true,
                        allowed_models: vec!["probe-model".to_string()],
                        ..McpSamplingSettings::default()
                    },
                ),
            )
            .expect("register with sampling host");
        discover(&registry, "fake").await;
        let envelope = call(&registry, "mcp__fake__sampleprobe", json!({})).await;
        assert_eq!(envelope.get("is_error"), Some(&Value::Bool(false)));
        let text = sampled_text(&envelope);
        assert!(
            text.contains(r#""stopReason": "endTurn""#),
            "provider stop maps to endTurn: {text}"
        );
        assert!(text.contains("sampled!"), "host reply returned: {text}");
        assert_eq!(host.call_count(), 1);
        let shown = host.calls.lock().expect("calls lock")[0].clone();
        assert_eq!(
            shown["maxTokens"],
            json!(server_requests::DEFAULT_MCP_SAMPLING_MAX_TOKENS_CAP),
            "requested 99999 capped at the default: {shown}"
        );
        assert_eq!(shown["model"], json!("probe-model"));
        assert_eq!(shown["systemPrompt"], json!("be terse"));
        assert_eq!(
            shown["messages"],
            json!([{"role": "user", "content": [{"type": "text", "text": "ping"}]}]),
            "only the server's own message: {shown}"
        );
        assert!(
            shown.get("tools").is_none(),
            "no implicit tools grafted: {shown}"
        );
    }

    /// D7b: unsolicited sampling keeps -32601 — when sampling
    /// policy is disabled (nothing advertised) and when the
    /// server never declares sampling back at handshake even
    /// though the client advertised it. The host is never
    /// consulted in either shape.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn mcp_sampling_unsolicited_method_not_found() {
        let reply = || {
            json!({
                "role": "assistant",
                "model": "probe-model",
                "content": [{"type": "text", "text": "sampled!"}],
                "finishReason": "stop",
            })
        };

        // Policy disabled: no capability advertised, no
        // negotiation, -32601.
        let env = fake_env();
        let host = SamplingHost::new(reply());
        let registry = HermesToolRegistry::new();
        registry
            .register_mcp_tools_with_requests(
                vec![fake_config(&env, "fake", 15)],
                sample_injection(Some(host.clone()), "fake", McpSamplingSettings::default()),
            )
            .expect("register with sampling disabled");
        discover(&registry, "fake").await;
        let envelope = call(&registry, "mcp__fake__sampleprobe", json!({})).await;
        assert_eq!(envelope.get("is_error"), Some(&Value::Bool(false)));
        let text = sampled_text(&envelope);
        assert!(
            text.contains(r#""code": -32601"#),
            "disabled sampling keeps method-not-found: {text}"
        );
        assert_eq!(host.call_count(), 0, "host never consulted when disabled");

        // Policy enabled and advertised, but this server
        // never declares sampling at handshake
        // (`nosamplingcap` mode): still not negotiated.
        let env = fake_env();
        let host = SamplingHost::new(reply());
        let mut config = fake_config(&env, "fake", 15);
        config.args.push("nosamplingcap".to_string());
        let registry = HermesToolRegistry::new();
        registry
            .register_mcp_tools_with_requests(
                vec![config],
                sample_injection(
                    Some(host.clone()),
                    "fake",
                    McpSamplingSettings {
                        enabled: true,
                        ..McpSamplingSettings::default()
                    },
                ),
            )
            .expect("register with sampling enabled");
        discover(&registry, "fake").await;
        let envelope = call(&registry, "mcp__fake__sampleprobe", json!({})).await;
        assert_eq!(envelope.get("is_error"), Some(&Value::Bool(false)));
        let text = sampled_text(&envelope);
        assert!(
            text.contains(r#""code": -32601"#),
            "unnegotiated sampling keeps method-not-found: {text}"
        );
        assert_eq!(
            host.call_count(),
            0,
            "host never consulted when unnegotiated"
        );
    }
}
