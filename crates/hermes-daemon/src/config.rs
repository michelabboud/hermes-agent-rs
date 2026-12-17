//! Bind configuration for the two daemon listeners.
//!
//! Permanent ports are reserved externally (troll app `hermes-agent-rs`)
//! and consumed as environment variables: `PORT_GATEWAY` for the
//! gateway API listener and `PORT_DASHBOARD` for the dashboard listener.
//! This module never contains a literal port number for either. When a
//! variable is unset or blank, the troll lease is consulted once
//! (`troll env hermes-agent-rs`) so bare terminal launches bind the
//! permanent ports with no shell setup. An absent troll executable
//! keeps the `127.0.0.1:0` (loopback, ephemeral port) fallback, which
//! is also what every test uses. A discovered troll that runs and
//! fails is retried once with `--json env hermes-agent-rs` on the
//! same executable: a valid JSON lease is used, an unregistered app
//! or a missing tool stays a silent fallback, and any other failure
//! warns once (inside the cached outcome) while remaining a typed
//! [`DaemonError::PortRegistry`] error for required ports — silently
//! falling back to ephemeral ports would leave installed clients
//! pointing at stale URLs.
//!
//! Accepted value shapes (after trimming whitespace):
//! - unset / empty: `127.0.0.1:0`
//! - bare port number, e.g. `"0"` or any decimal port: loopback host
//! - full socket address, e.g. `"127.0.0.1:0"` or `"[::1]:0"`
//!
//! Loopback only: a resolved address whose IP is not loopback is
//! refused with a typed [`DaemonError::InvalidBind`] naming the
//! address and the loopback-only build rule. Neither listener has
//! remote authentication that would make a public bind safe (the
//! dashboard session token is served to anyone who can connect),
//! so the env/config path enforces the same rule the CLI `--host`
//! refusal applies. Bare port `0` stays ephemeral loopback.
//!
//! Anything else unparseable is a typed [`DaemonError::InvalidBind`],
//! never a panic.

use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::OnceLock;

use crate::error::{DaemonError, DaemonResult};

/// Environment variable carrying the gateway listener bind.
pub const PORT_GATEWAY_ENV: &str = "PORT_GATEWAY";
/// Environment variable carrying the dashboard listener bind.
pub const PORT_DASHBOARD_ENV: &str = "PORT_DASHBOARD";

/// Where a resolved port value came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PortSource {
    /// Explicit process environment value (always wins, port 0 included).
    Environment,
    /// Troll lease (`troll env hermes-agent-rs`).
    Troll,
    /// No environment value and no troll executable: ephemeral loopback.
    Ephemeral,
}

/// Resolved bind addresses for both listeners.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BindConfig {
    /// Gateway API listener (gateway routes mount here).
    pub gateway: SocketAddr,
    /// Dashboard listener (dashboard owns its own listener; no extra
    /// ports are invented for multiplexing).
    pub dashboard: SocketAddr,
}

impl BindConfig {
    /// Both listeners on loopback with ephemeral ports. Used by tests
    /// and as the unset-variable fallback.
    pub fn ephemeral() -> Self {
        let loopback_zero = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0);
        Self {
            gateway: loopback_zero,
            dashboard: loopback_zero,
        }
    }

    /// Explicit addresses (library callers and tests that already
    /// resolved a bind, e.g. port `0`).
    pub fn with_addrs(gateway: SocketAddr, dashboard: SocketAddr) -> Self {
        Self { gateway, dashboard }
    }

    /// Read `PORT_GATEWAY` / `PORT_DASHBOARD` from the process
    /// environment, falling back to the troll lease for unset or blank
    /// variables (see [`resolve_port`]); an absent troll executable
    /// still means `127.0.0.1:0`, while a broken registry is a typed
    /// [`DaemonError::PortRegistry`] error, never an ephemeral bind.
    pub fn from_env() -> DaemonResult<Self> {
        let (gateway_raw, _) = resolve_port(PORT_GATEWAY_ENV)?;
        let (dashboard_raw, _) = resolve_port(PORT_DASHBOARD_ENV)?;
        Ok(Self {
            gateway: parse_bind(PORT_GATEWAY_ENV, gateway_raw)?,
            dashboard: parse_bind(PORT_DASHBOARD_ENV, dashboard_raw)?,
        })
    }

    /// Read both variables through an injected lookup so tests never
    /// mutate process environment state.
    pub fn from_lookup(lookup: impl Fn(&str) -> Option<String>) -> DaemonResult<Self> {
        Ok(Self {
            gateway: parse_bind(PORT_GATEWAY_ENV, lookup(PORT_GATEWAY_ENV))?,
            dashboard: parse_bind(PORT_DASHBOARD_ENV, lookup(PORT_DASHBOARD_ENV))?,
        })
    }

    /// Refuse any non-loopback resolved address. [`Self::from_env`]
    /// already rejects non-loopback values while parsing; this is
    /// the daemon startup boundary check for configs built any
    /// other way (e.g. [`Self::with_addrs`]), run before the PID
    /// lock and before binding. The error names the offending
    /// address, its variable, and the loopback-only build rule.
    pub fn validate_loopback(&self) -> DaemonResult<()> {
        for (var, addr) in [
            (PORT_GATEWAY_ENV, self.gateway),
            (PORT_DASHBOARD_ENV, self.dashboard),
        ] {
            if !addr.ip().is_loopback() {
                return Err(non_loopback_bind_error(var, &addr.to_string(), addr));
            }
        }
        Ok(())
    }
}

/// Typed refusal for a resolved non-loopback bind address.
fn non_loopback_bind_error(var: &str, value: &str, addr: SocketAddr) -> DaemonError {
    DaemonError::InvalidBind {
        var: var.to_owned(),
        value: value.to_owned(),
        detail: format!(
            "address {addr} is not loopback; this build binds loopback only \
             (no remote authentication on either listener; use an SSH tunnel for remote access)"
        ),
    }
}

/// Scrubbed reason used when troll output is not valid UTF-8.
const REASON_INVALID_UTF8: &str = "invalid UTF-8 output";
/// Scrubbed placeholder for a non-Unicode explicit value. The raw
/// bytes are never named; only the key is.
const NON_UNICODE_VALUE: &str = "<non-Unicode>";

/// Explicit environment state for one port key, kept separate from
/// the registry outcome so tests can inject both without mutating
/// process environment.
#[derive(Debug, Clone, PartialEq, Eq)]
enum ExplicitPort {
    /// Variable unset (or blank, which counts as unset).
    Unset,
    /// Variable present with a Unicode value (blank counts as unset).
    Value(String),
    /// Variable present but not valid Unicode.
    NonUnicode,
}

/// Resolve one port value: explicit environment wins (port `0`
/// included, registry never consulted); otherwise the troll lease
/// cached for this process decides. An absent troll executable
/// yields `(None, PortSource::Ephemeral)`. A broken registry and a
/// successful lease missing `key` are typed
/// [`DaemonError::PortRegistry`] errors. Callers requiring a bind
/// validate the returned value through [`parse_bind`]; callers for
/// optional ports (only `PORT_A2A` may opt out of the required-key
/// rule) use [`env_or_troll`] instead.
pub fn resolve_port(key: &str) -> DaemonResult<(Option<String>, PortSource)> {
    match explicit_port(key) {
        // Explicit wins without touching the registry at all.
        ExplicitPort::Value(value) => Ok((Some(value), PortSource::Environment)),
        explicit => resolve_port_from(key, explicit, troll_outcome()),
    }
}

/// Read the explicit environment state for `key` (blank counts unset).
fn explicit_port(key: &str) -> ExplicitPort {
    match std::env::var(key) {
        Ok(value) if !value.trim().is_empty() => ExplicitPort::Value(value),
        Ok(_) | Err(std::env::VarError::NotPresent) => ExplicitPort::Unset,
        Err(std::env::VarError::NotUnicode(_)) => ExplicitPort::NonUnicode,
    }
}

/// Pure core of [`resolve_port`] over an injected explicit value and
/// registry outcome, so tests never mutate process environment or
/// depend on a host troll install.
fn resolve_port_from(
    key: &str,
    explicit: ExplicitPort,
    registry: &TrollOutcome,
) -> DaemonResult<(Option<String>, PortSource)> {
    match explicit {
        ExplicitPort::Value(value) if !value.trim().is_empty() => {
            Ok((Some(value), PortSource::Environment))
        }
        ExplicitPort::NonUnicode => Err(non_unicode_bind_error(key)),
        ExplicitPort::Value(_) | ExplicitPort::Unset => match registry {
            TrollOutcome::Missing => Ok((None, PortSource::Ephemeral)),
            TrollOutcome::Lease(map) => match map.get(key) {
                Some(value) => Ok((Some(value.clone()), PortSource::Troll)),
                None => Err(DaemonError::PortRegistry {
                    key: key.to_owned(),
                    reason: format!("missing {key}"),
                }),
            },
            TrollOutcome::Failed(reason) => Err(DaemonError::PortRegistry {
                key: key.to_owned(),
                reason: reason.clone(),
            }),
        },
    }
}

/// Typed refusal for a non-Unicode explicit value, naming the key only.
fn non_unicode_bind_error(key: &str) -> DaemonError {
    DaemonError::InvalidBind {
        var: key.to_owned(),
        value: NON_UNICODE_VALUE.to_owned(),
        detail: "environment value is not valid Unicode".to_owned(),
    }
}

/// Environment value for `key`, falling back to the troll lease
/// (`troll env hermes-agent-rs`, consulted once per process) when the
/// variable is unset or blank. This is the optional-caller layer
/// (e.g. `PORT_A2A`, the TUI upstream): a failed lookup has already
/// warned once inside the cached troll outcome initializer and
/// yields `None` instead of failing the caller; explicit
/// environment always wins.
pub(crate) fn env_or_troll(key: &str) -> Option<String> {
    match std::env::var(key) {
        Ok(value) if !value.trim().is_empty() => return Some(value),
        Ok(_) => {}
        Err(std::env::VarError::NotUnicode(_)) => return None,
        Err(std::env::VarError::NotPresent) => {}
    }
    match troll_outcome() {
        TrollOutcome::Lease(map) => map.get(key).cloned(),
        TrollOutcome::Missing | TrollOutcome::Failed(_) => None,
    }
}

/// Troll app holding this daemon's permanent ports.
const TROLL_APP: &str = "hermes-agent-rs";

/// The only lease names this daemon consumes. Other lines in
/// `troll env` output are ignored, so a shared troll registry can
/// carry foreign apps' variables without effect here.
const KNOWN_PORT_KEYS: [&str; 4] = ["PORT_GATEWAY", "PORT_DASHBOARD", "PORT_TUI_WS", "PORT_A2A"];

/// Cached per-process outcome of the one troll lease lookup.
/// `Failed` reasons are scrubbed: only a category, a known key,
/// or an exit status — never raw stdout or stderr.
#[derive(Debug, Clone, PartialEq, Eq)]
enum TrollOutcome {
    /// No troll executable at either location.
    Missing,
    /// Successful lease with the known port values.
    Lease(HashMap<String, String>),
    /// Broken registry or command (scrubbed reason).
    Failed(String),
}

/// Troll `--json` error kinds naming a broken registry. Only these
/// exact strings are named in the warning; `AppNotFound` is also
/// recognized but stays silent (an unregistered app is a normal
/// optional fallback), and any other kind falls back to exit-status
/// wording so untrusted kind text never reaches stderr.
const TROLL_REGISTRY_FAILURE_KINDS: [&str; 5] = [
    "RegistryParse",
    "InvalidRegistry",
    "RegistryIo",
    "InvalidConfig",
    "NewerSchema",
];

/// Synthetic troll lookup failure fed to the pure diagnostic helper:
/// either no executable was found at either location, or a discovered
/// executable ran and failed with this exit status and JSON error
/// kind (`error.kind` in `--json` stdout, when available).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TrollLookupFailure<'a> {
    /// No troll executable at either location.
    MissingExecutable,
    /// A discovered troll ran and failed.
    Failed {
        /// Process exit code, or `None` when terminated by a signal.
        exit_code: Option<i32>,
        /// JSON `error.kind`, when the `--json` retry provided one.
        kind: Option<&'a str>,
    },
}

/// Scrubbed exit-status wording for a failed troll run.
fn exit_status_reason(exit_code: Option<i32>) -> String {
    match exit_code {
        Some(code) => format!("exit status {code}"),
        None => "terminated by signal".to_owned(),
    }
}

/// The once-per-process warning for a scrubbed failure reason. The
/// reason is a category, a known key, an allow-listed kind, or an
/// exit status — never raw stdout or stderr.
fn troll_failure_warning_for_reason(reason: &str) -> String {
    format!(
        "warning: troll port lookup for {TROLL_APP} failed ({reason}); \
         unset ports use ephemeral loopback binds"
    )
}

/// Pure diagnostic helper: map a synthetic lookup failure to the
/// warning printed once by the [`troll_outcome`] initializer.
/// Missing executables and `AppNotFound` never warn; allow-listed
/// registry kinds are named; every other failure reports its exit
/// status (or signal termination) instead of any raw output.
fn troll_failure_warning(failure: TrollLookupFailure<'_>) -> Option<String> {
    match failure {
        TrollLookupFailure::MissingExecutable => None,
        TrollLookupFailure::Failed {
            kind: Some("AppNotFound"),
            ..
        } => None,
        TrollLookupFailure::Failed {
            kind: Some(kind), ..
        } if TROLL_REGISTRY_FAILURE_KINDS.contains(&kind) => {
            Some(troll_failure_warning_for_reason(kind))
        }
        TrollLookupFailure::Failed { exit_code, .. } => Some(troll_failure_warning_for_reason(
            &exit_status_reason(exit_code),
        )),
    }
}

/// Map one completed troll run to a lease outcome. Nonzero exit,
/// invalid UTF-8, and malformed or duplicate known keys are
/// `Failed` with a scrubbed reason (exit status, category, or
/// known key only); raw stdout and stderr never reach the reason.
/// Injected in tests by exit code 17 and non-UTF-8 fixtures.
fn troll_lease_outcome(success: bool, exit_code: Option<i32>, stdout: &[u8]) -> TrollOutcome {
    if !success {
        let reason = match exit_code {
            Some(code) => format!("exit status {code}"),
            None => "terminated by signal".to_owned(),
        };
        return TrollOutcome::Failed(reason);
    }
    let text = match std::str::from_utf8(stdout) {
        Ok(text) => text,
        Err(_) => return TrollOutcome::Failed(REASON_INVALID_UTF8.to_owned()),
    };
    match parse_troll_env_text(text) {
        Ok(map) => TrollOutcome::Lease(map),
        Err(reason) => TrollOutcome::Failed(reason),
    }
}

/// How spawning troll failed: absent at that location, or denied
/// for a scrubbed category reason (the `ErrorKind` name only,
/// never a path or OS message).
enum TrollSpawnError {
    NotFound,
    Failed(String),
}

/// Run `troll env hermes-agent-rs` at one program path. Output is
/// captured, never inherited, so troll's raw stderr stays local.
fn spawn_troll(program: &std::path::Path) -> Result<std::process::Output, TrollSpawnError> {
    spawn_troll_args(program, &["env", TROLL_APP])
}

/// Run `--json env hermes-agent-rs` at one program path (the single
/// diagnostic retry after a discovered troll ran and failed).
fn spawn_troll_json(program: &std::path::Path) -> Result<std::process::Output, TrollSpawnError> {
    spawn_troll_args(program, &["--json", "env", TROLL_APP])
}

fn spawn_troll_args(
    program: &std::path::Path,
    args: &[&str],
) -> Result<std::process::Output, TrollSpawnError> {
    match std::process::Command::new(program).args(args).output() {
        Ok(output) => Ok(output),
        Err(source) if source.kind() == std::io::ErrorKind::NotFound => {
            Err(TrollSpawnError::NotFound)
        }
        Err(source) => Err(TrollSpawnError::Failed(format!(
            "spawn failed ({:?})",
            source.kind()
        ))),
    }
}

/// Outcome of a completed troll run.
fn troll_outcome_from_output(output: std::process::Output) -> TrollOutcome {
    troll_lease_outcome(
        output.status.success(),
        output.status.code(),
        &output.stdout,
    )
}

/// Read `error.kind` from `--json` stdout, when present. Only the
/// kind string is returned; any message text stays unread.
fn troll_json_error_kind(text: &str) -> Option<String> {
    let value: serde_json::Value = serde_json::from_str(text).ok()?;
    let kind = value
        .get("error")
        .and_then(|error| error.get("kind"))
        .and_then(serde_json::Value::as_str)
        .or_else(|| value.get("kind").and_then(serde_json::Value::as_str));
    kind.map(ToOwned::to_owned)
}

/// Validate one JSON port value as a `u16` port. Numbers must be
/// integers in range; strings must parse as one. Anything else is
/// rejected without naming the raw value.
fn json_port_value(value: &serde_json::Value) -> Option<u16> {
    match value {
        serde_json::Value::Number(number) => {
            number.as_u64().and_then(|port| u16::try_from(port).ok())
        }
        serde_json::Value::String(text) => text.trim().parse::<u16>().ok(),
        _ => None,
    }
}

/// Insert one validated JSON variable. Unknown keys are ignored
/// (mirroring [`parse_troll_env_text`]); a malformed or duplicate
/// known key is a scrubbed `Err` naming only that key.
fn insert_json_variable(
    map: &mut HashMap<String, String>,
    key: &str,
    raw_value: &serde_json::Value,
) -> Result<(), String> {
    if !KNOWN_PORT_KEYS.contains(&key) {
        return Ok(());
    }
    let port = json_port_value(raw_value).ok_or_else(|| format!("malformed {key} entry"))?;
    if map.contains_key(key) {
        return Err(format!("duplicate {key} entry"));
    }
    map.insert(key.to_owned(), port.to_string());
    Ok(())
}

/// Parse the `variables` of a successful `--json env` reply into the
/// same lease map the plain text path builds. The validated shape is
/// a list of `(String, u16)` pairs (also accepting a name-to-port
/// object); errors are scrubbed categories or known keys only.
fn parse_troll_json_variables(text: &str) -> Result<HashMap<String, String>, String> {
    let value: serde_json::Value =
        serde_json::from_str(text).map_err(|_| "invalid JSON output".to_owned())?;
    let mut map = HashMap::new();
    match &value {
        serde_json::Value::Array(items) => {
            insert_json_variables_array(&mut map, items)?;
        }
        serde_json::Value::Object(object) => {
            let variables = object
                .get("variables")
                .ok_or_else(|| "missing variables in JSON output".to_owned())?;
            match variables {
                serde_json::Value::Array(items) => {
                    insert_json_variables_array(&mut map, items)?;
                }
                serde_json::Value::Object(entries) => {
                    for (key, raw_value) in entries {
                        insert_json_variable(&mut map, key, raw_value)?;
                    }
                }
                _ => return Err("invalid JSON output".to_owned()),
            }
        }
        _ => return Err("invalid JSON output".to_owned()),
    }
    Ok(map)
}

fn insert_json_variables_array(
    map: &mut HashMap<String, String>,
    items: &[serde_json::Value],
) -> Result<(), String> {
    for item in items {
        let (key, raw_value) = match item {
            serde_json::Value::Array(pair) if pair.len() == 2 => (
                pair.first().and_then(serde_json::Value::as_str),
                pair.get(1),
            ),
            serde_json::Value::Object(fields) => {
                let key = fields
                    .get("name")
                    .or_else(|| fields.get("key"))
                    .and_then(serde_json::Value::as_str);
                let raw_value = fields.get("value").or_else(|| fields.get("port"));
                (key, raw_value)
            }
            _ => (None, None),
        };
        let Some(key) = key else {
            return Err("invalid JSON output".to_owned());
        };
        if !KNOWN_PORT_KEYS.contains(&key) {
            continue;
        }
        let Some(raw_value) = raw_value else {
            return Err(format!("malformed {key} entry"));
        };
        insert_json_variable(map, key, raw_value)?;
    }
    Ok(())
}

/// Map the `--json` retry run to an outcome plus its warning. A
/// successful retry uses its validated variables with no warning;
/// `AppNotFound` is the silent `Missing` fallback; allow-listed
/// registry kinds fail with the kind named; any other failure (or
/// an older binary with no JSON kind) fails with exit-status
/// wording. Stdout beyond `error.kind`/`variables` is never echoed.
fn troll_json_retry_outcome(
    success: bool,
    exit_code: Option<i32>,
    stdout: &[u8],
) -> (TrollOutcome, Option<String>) {
    if success {
        let text = match std::str::from_utf8(stdout) {
            Ok(text) => text,
            Err(_) => {
                return (
                    TrollOutcome::Failed(REASON_INVALID_UTF8.to_owned()),
                    Some(troll_failure_warning_for_reason(REASON_INVALID_UTF8)),
                );
            }
        };
        return match parse_troll_json_variables(text) {
            Ok(map) => (TrollOutcome::Lease(map), None),
            Err(reason) => {
                let warning = troll_failure_warning_for_reason(&reason);
                (TrollOutcome::Failed(reason), Some(warning))
            }
        };
    }
    let kind = std::str::from_utf8(stdout)
        .ok()
        .and_then(troll_json_error_kind);
    if kind.as_deref() == Some("AppNotFound") {
        return (TrollOutcome::Missing, None);
    }
    let warning = troll_failure_warning(TrollLookupFailure::Failed {
        exit_code,
        kind: kind.as_deref(),
    });
    let reason = match kind.as_deref() {
        Some(kind) if TROLL_REGISTRY_FAILURE_KINDS.contains(&kind) => kind.to_owned(),
        _ => exit_status_reason(exit_code),
    };
    (TrollOutcome::Failed(reason), warning)
}

/// Failed outcome plus its once-only warning for a scrubbed reason.
fn failed_with_warning(reason: String) -> (TrollOutcome, Option<String>) {
    let warning = troll_failure_warning_for_reason(&reason);
    (TrollOutcome::Failed(reason), Some(warning))
}

/// Run the plain lease lookup at one discovered program path. A
/// successful exit keeps the plain text path; a run that executed
/// and failed retries exactly once with `--json` on that same
/// executable. Spawn errors are returned for the caller's discovery
/// rule (missing tries the next location; any other spawn failure
/// does not fall through).
fn lease_from_program(
    program: &std::path::Path,
) -> Result<(TrollOutcome, Option<String>), TrollSpawnError> {
    let output = spawn_troll(program)?;
    if output.status.success() {
        let outcome = troll_outcome_from_output(output);
        let warning = match &outcome {
            TrollOutcome::Failed(reason) => Some(troll_failure_warning_for_reason(reason)),
            TrollOutcome::Missing | TrollOutcome::Lease(_) => None,
        };
        return Ok((outcome, warning));
    }
    match spawn_troll_json(program) {
        Ok(retry) => Ok(troll_json_retry_outcome(
            retry.status.success(),
            retry.status.code(),
            &retry.stdout,
        )),
        Err(TrollSpawnError::NotFound) => Ok(failed_with_warning(exit_status_reason(
            output.status.code(),
        ))),
        Err(TrollSpawnError::Failed(reason)) => Ok(failed_with_warning(reason)),
    }
}

/// Consult the troll lease once: `troll` via `PATH` first, then
/// the standard Cargo install location `$HOME/.cargo/bin/troll`
/// only when the `PATH` spawn reports NotFound, so a bare launch
/// with a minimal `PATH` still finds the lease. Absent at both
/// locations is `Missing` with no warning; any other spawn failure
/// is `Failed` and does not fall through to the second location.
fn run_troll_lease() -> (TrollOutcome, Option<String>) {
    match lease_from_program(std::path::Path::new("troll")) {
        Ok(result) => result,
        Err(TrollSpawnError::Failed(reason)) => failed_with_warning(reason),
        Err(TrollSpawnError::NotFound) => {
            let Some(home) = std::env::var_os("HOME") else {
                let warning = troll_failure_warning(TrollLookupFailure::MissingExecutable);
                return (TrollOutcome::Missing, warning);
            };
            let exe = std::path::Path::new(&home)
                .join(".cargo")
                .join("bin")
                .join("troll");
            match lease_from_program(&exe) {
                Ok(result) => result,
                Err(TrollSpawnError::NotFound) => (
                    TrollOutcome::Missing,
                    troll_failure_warning(TrollLookupFailure::MissingExecutable),
                ),
                Err(TrollSpawnError::Failed(reason)) => failed_with_warning(reason),
            }
        }
    }
}

/// The per-process cached troll lease outcome: the command runs
/// at most once, every caller shares the same result, and any
/// failure warning is printed exactly once, here in the initializer.
fn troll_outcome() -> &'static TrollOutcome {
    static OUTCOME: OnceLock<TrollOutcome> = OnceLock::new();
    OUTCOME.get_or_init(|| {
        let (outcome, warning) = run_troll_lease();
        if let Some(warning) = warning {
            eprintln!("{warning}");
        }
        outcome
    })
}

/// Parse `KEY=value` lines from `troll env` output. Blank lines
/// and comments are skipped, an optional literal `export ` prefix
/// is accepted, and matching outer single or double quotes are
/// stripped. Only [`KNOWN_PORT_KEYS`] are kept; shell syntax is
/// never executed (values are data, validated later by
/// [`parse_bind`]). A malformed or duplicate known key is an
/// `Err` carrying a scrubbed reason naming only that key.
fn parse_troll_env_text(text: &str) -> Result<HashMap<String, String>, String> {
    let mut map = HashMap::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let body = trimmed
            .strip_prefix("export ")
            .map(str::trim_start)
            .unwrap_or(trimmed);
        let Some((raw_key, raw_value)) = body.split_once('=') else {
            // A line naming a known key without `=` is malformed;
            // any other line is not ours to interpret.
            let first = body.split_whitespace().next().unwrap_or("");
            if KNOWN_PORT_KEYS.contains(&first) {
                return Err(format!("malformed {first} entry"));
            }
            continue;
        };
        let key = raw_key.trim();
        if !KNOWN_PORT_KEYS.contains(&key) {
            continue;
        }
        let value = strip_matching_quotes(raw_value.trim())
            .ok_or_else(|| format!("malformed {key} entry"))?;
        if value.is_empty() {
            return Err(format!("malformed {key} entry"));
        }
        if map.contains_key(key) {
            return Err(format!("duplicate {key} entry"));
        }
        map.insert(key.to_owned(), value);
    }
    Ok(map)
}

/// Strip one pair of matching outer single or double quotes.
/// `None` means a quote opened without its match (or closed
/// without having opened), which the caller reports as malformed.
fn strip_matching_quotes(value: &str) -> Option<String> {
    let first = value.chars().next()?;
    let last = value.chars().next_back()?;
    let quoted = first == '\'' || first == '"';
    if quoted && last == first && value.len() >= 2 {
        // Quote characters are single-byte ASCII, so byte slicing
        // at 1 and len-1 lands on char boundaries.
        Some(value[1..value.len() - 1].trim().to_owned())
    } else if quoted || last == '\'' || last == '"' {
        None
    } else {
        Some(value.to_owned())
    }
}

/// Parse one bind variable value. `None` and blank mean loopback:0.
pub fn parse_bind(var: &str, raw: Option<String>) -> DaemonResult<SocketAddr> {
    let Some(raw) = raw else {
        return Ok(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0));
    };
    let value = raw.trim();
    if value.is_empty() {
        return Ok(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0));
    }
    // Bare port number -> loopback host with that port.
    if let Ok(port) = value.parse::<u16>() {
        return Ok(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port));
    }
    // Bare IP with no port: loopback means ephemeral loopback;
    // anything else refuses naming the loopback rule (same error
    // as the host:port form, never a bare syntax error).
    if let Ok(ip) = value.parse::<IpAddr>() {
        if ip.is_loopback() {
            return Ok(SocketAddr::new(ip, 0));
        }
        return Err(non_loopback_bind_error(var, value, SocketAddr::new(ip, 0)));
    }
    // Full socket address. Non-loopback refuses here, at the
    // resolution boundary, so no env/config path can carry a
    // public bind into the daemon.
    match value.parse::<SocketAddr>() {
        Ok(addr) if !addr.ip().is_loopback() => Err(non_loopback_bind_error(var, value, addr)),
        Ok(addr) => Ok(addr),
        Err(source) => Err(DaemonError::InvalidBind {
            var: var.to_owned(),
            value: value.to_owned(),
            detail: source.to_string(),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lookup<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |key| {
            pairs
                .iter()
                .find(|(k, _)| *k == key)
                .map(|(_, v)| (*v).to_owned())
        }
    }

    #[test]
    fn ports_explicit_skip_registry() {
        // Explicit port 0 wins and the failed registry is never
        // consulted for that key (preserved, not ephemeral fallback).
        let failed = TrollOutcome::Failed("exit status 17".to_owned());
        let (value, source) =
            resolve_port_from("PORT_GATEWAY", ExplicitPort::Value("0".to_owned()), &failed)
                .expect("explicit value skips registry");
        assert_eq!(value.as_deref(), Some("0"));
        assert_eq!(source, PortSource::Environment);
        let addr = parse_bind("PORT_GATEWAY", value).expect("explicit 0 parses");
        assert_eq!(addr.port(), 0);
        assert!(addr.ip().is_loopback());
    }

    #[test]
    fn ports_missing_registry_is_ephemeral() {
        let (value, source) =
            resolve_port_from("PORT_GATEWAY", ExplicitPort::Unset, &TrollOutcome::Missing)
                .expect("absent troll is ephemeral");
        assert_eq!(value, None);
        assert_eq!(source, PortSource::Ephemeral);
        let addr = parse_bind("PORT_GATEWAY", value).expect("ephemeral parses");
        assert_eq!(addr.port(), 0);
    }

    #[test]
    fn ports_failed_registry_is_error() {
        // Injected exit-17 outcome: raw output must never leak.
        let outcome = troll_lease_outcome(
            false,
            Some(17),
            b"boom at /home/example/secret-registry.toml",
        );
        assert_eq!(outcome, TrollOutcome::Failed("exit status 17".to_owned()));
        let err = resolve_port_from("PORT_GATEWAY", ExplicitPort::Unset, &outcome)
            .expect_err("failed registry must error, never ephemeral");
        match &err {
            DaemonError::PortRegistry { key, reason } => {
                assert_eq!(key, "PORT_GATEWAY");
                assert_eq!(reason, "exit status 17");
            }
            other => panic!("expected PortRegistry, got {other:?}"),
        }
        let text = err.to_string();
        assert_eq!(
            text,
            "PORT_GATEWAY: troll port lookup failed (exit status 17); \
             run troll env hermes-agent-rs or set PORT_GATEWAY"
        );
        assert!(!text.contains("secret-registry"), "{text}");
        assert!(!text.contains("/home/example"), "{text}");
    }

    #[test]
    fn ports_partial_registry_names_missing_key() {
        let mut map = HashMap::new();
        map.insert("PORT_GATEWAY".to_owned(), "10001".to_owned());
        let err = resolve_port_from(
            "PORT_DASHBOARD",
            ExplicitPort::Unset,
            &TrollOutcome::Lease(map),
        )
        .expect_err("partial lease must name the missing key");
        match &err {
            DaemonError::PortRegistry { key, reason } => {
                assert_eq!(key, "PORT_DASHBOARD");
                assert!(reason.contains("PORT_DASHBOARD"), "{reason}");
            }
            other => panic!("expected PortRegistry, got {other:?}"),
        }
        assert!(err.to_string().contains("set PORT_DASHBOARD"), "{err}");
    }

    #[test]
    fn ports_quoted_registry_values() {
        let map = parse_troll_env_text(
            "export PORT_GATEWAY='10001'\n\
             PORT_DASHBOARD=\"10002\"\n\
             # comment\n\n\
             PORT_TUI_WS=10003\n\
             UNKNOWN_X=9999\n\
             export PORT_A2A='10004'\n",
        )
        .expect("quoted lease parses");
        assert_eq!(map.get("PORT_GATEWAY").map(String::as_str), Some("10001"));
        assert_eq!(map.get("PORT_DASHBOARD").map(String::as_str), Some("10002"));
        assert_eq!(map.get("PORT_TUI_WS").map(String::as_str), Some("10003"));
        assert_eq!(map.get("PORT_A2A").map(String::as_str), Some("10004"));
        assert!(!map.contains_key("UNKNOWN_X"));

        let (value, source) = resolve_port_from(
            "PORT_GATEWAY",
            ExplicitPort::Unset,
            &TrollOutcome::Lease(map),
        )
        .expect("lease value resolves");
        assert_eq!(value.as_deref(), Some("10001"));
        assert_eq!(source, PortSource::Troll);

        // Duplicate known keys and unmatched quotes are failed
        // leases, not last-one-wins guesses.
        let dup = parse_troll_env_text("PORT_GATEWAY=10001\nPORT_GATEWAY=10002\n")
            .expect_err("duplicate known key fails");
        assert!(dup.contains("PORT_GATEWAY"), "{dup}");
        let bad = parse_troll_env_text("export PORT_GATEWAY='10001\"\n")
            .expect_err("unmatched quote fails");
        assert!(bad.contains("PORT_GATEWAY"), "{bad}");
    }

    #[test]
    fn ports_non_unicode_explicit_rejected_by_key_only() {
        let err = resolve_port_from(
            "PORT_GATEWAY",
            ExplicitPort::NonUnicode,
            &TrollOutcome::Missing,
        )
        .expect_err("non-Unicode explicit value refuses");
        let text = err.to_string();
        assert!(text.contains("PORT_GATEWAY"), "{text}");
        assert!(matches!(err, DaemonError::InvalidBind { .. }), "{err:?}");
    }

    #[test]
    fn ports_invalid_utf8_registry_is_failed() {
        let outcome = troll_lease_outcome(true, Some(0), &[0xff, 0xfe]);
        assert_eq!(
            outcome,
            TrollOutcome::Failed("invalid UTF-8 output".to_owned())
        );
    }

    #[test]
    fn troll_env_text_parses_key_value_lines() {
        let map = parse_troll_env_text(
            "PORT_GATEWAY=10001\nPORT_DASHBOARD=10002\n\n# comment\nBADLINE\n PORT_TUI_WS = 10003 \n",
        )
        .expect("lease text parses");
        assert_eq!(map.get("PORT_GATEWAY").map(String::as_str), Some("10001"));
        assert_eq!(map.get("PORT_DASHBOARD").map(String::as_str), Some("10002"));
        assert_eq!(map.get("PORT_TUI_WS").map(String::as_str), Some("10003"));
        assert!(!map.contains_key("BADLINE"));
    }

    #[test]
    fn unset_vars_fall_back_to_ephemeral_loopback() {
        let cfg = BindConfig::from_lookup(lookup(&[])).expect("unset is valid");
        assert_eq!(cfg.gateway.port(), 0);
        assert_eq!(cfg.dashboard.port(), 0);
        assert!(cfg.gateway.ip().is_loopback());
        assert!(cfg.dashboard.ip().is_loopback());
    }

    #[test]
    fn blank_vars_fall_back_to_ephemeral_loopback() {
        let cfg =
            BindConfig::from_lookup(lookup(&[("PORT_GATEWAY", "  "), ("PORT_DASHBOARD", "")]))
                .expect("blank is valid");
        assert_eq!(cfg.gateway.port(), 0);
        assert_eq!(cfg.dashboard.port(), 0);
    }

    #[test]
    fn bare_port_binds_loopback_with_that_port() {
        let cfg = BindConfig::from_lookup(lookup(&[("PORT_GATEWAY", "0")]))
            .expect("bare zero port is valid");
        assert_eq!(cfg.gateway, SocketAddr::from(([127, 0, 0, 1], 0)));
    }

    #[test]
    fn full_socket_address_is_honoured() {
        let cfg = BindConfig::from_lookup(lookup(&[
            ("PORT_GATEWAY", "127.0.0.1:0"),
            ("PORT_DASHBOARD", "[::1]:0"),
        ]))
        .expect("full addresses are valid");
        assert_eq!(cfg.gateway.port(), 0);
        assert!(cfg.gateway.ip().is_loopback());
        assert!(cfg.dashboard.ip().is_loopback());
        assert!(matches!(cfg.dashboard.ip(), IpAddr::V6(_)));
    }

    #[test]
    fn garbage_value_is_typed_error_not_panic() {
        let err = BindConfig::from_lookup(lookup(&[("PORT_GATEWAY", "not-a-bind!!")]))
            .expect_err("garbage must fail");
        match err {
            DaemonError::InvalidBind { var, value, .. } => {
                assert_eq!(var, "PORT_GATEWAY");
                assert_eq!(value, "not-a-bind!!");
            }
            other => panic!("expected InvalidBind, got {other:?}"),
        }
    }

    #[test]
    fn out_of_range_port_is_typed_error_not_panic() {
        let err = BindConfig::from_lookup(lookup(&[("PORT_DASHBOARD", "99999")]))
            .expect_err("out-of-range port must fail");
        assert!(matches!(err, DaemonError::InvalidBind { .. }));
    }

    #[test]
    fn non_loopback_env_values_are_refused_naming_address_and_rule() {
        for (var, value) in [
            ("PORT_DASHBOARD", "0.0.0.0:0"),
            ("PORT_DASHBOARD", "0.0.0.0:10002"),
            ("PORT_GATEWAY", "[::]:0"),
            ("PORT_GATEWAY", "192.0.2.1:8642"),
            // IPv4-mapped IPv6 is not loopback to `IpAddr` and
            // refuses rather than guessing at the bind family.
            ("PORT_DASHBOARD", "[::ffff:127.0.0.1]:0"),
        ] {
            let err = BindConfig::from_lookup(lookup(&[(var, value)]))
                .expect_err("non-loopback env bind must refuse at startup resolution");
            let message = err.to_string();
            assert!(
                matches!(
                    err,
                    DaemonError::InvalidBind {
                        var: ref v,
                        ..
                    } if v == var
                ),
                "expected InvalidBind for {var}, got {err:?}"
            );
            assert!(message.contains("loopback only"), "{message}");
            // The refusal names the resolved address, not just the var.
            let addr: SocketAddr = value.parse().expect("test value parses");
            assert!(message.contains(&addr.to_string()), "{message}");
        }
    }

    #[test]
    fn validate_loopback_refuses_explicit_non_loopback_and_accepts_loopback() {
        let bad = BindConfig::with_addrs(
            SocketAddr::from(([127, 0, 0, 1], 0)),
            SocketAddr::from(([0, 0, 0, 0], 0)),
        );
        let err = bad
            .validate_loopback()
            .expect_err("explicit non-loopback dashboard must refuse");
        assert!(err.to_string().contains("0.0.0.0:0"), "{err}");
        assert!(err.to_string().contains("loopback only"), "{err}");

        let good = BindConfig::with_addrs(
            SocketAddr::from(([127, 0, 0, 1], 0)),
            SocketAddr::from(([127, 0, 0, 1], 0)),
        );
        good.validate_loopback().expect("loopback config passes");
    }

    #[test]
    fn loopback_ephemeral_binds_fine() {
        // `PORT_DASHBOARD=0` (bare zero) stays ephemeral loopback,
        // and a resolved loopback config actually binds port 0.
        let cfg = BindConfig::from_lookup(lookup(&[
            ("PORT_GATEWAY", "0"),
            ("PORT_DASHBOARD", "127.0.0.1:0"),
        ]))
        .expect("loopback ephemeral values are valid");
        cfg.validate_loopback().expect("loopback passes");
        assert_eq!(cfg.dashboard.port(), 0);
        let listener = std::net::TcpListener::bind(cfg.dashboard).expect("loopback:0 binds");
        let bound = listener.local_addr().expect("local addr");
        assert!(bound.ip().is_loopback());
    }

    #[test]
    fn parse_bind_none_and_blank_mean_ephemeral() {
        let none = parse_bind("PORT_GATEWAY", None).expect("none is valid");
        let blank = parse_bind("PORT_GATEWAY", Some("   ".to_owned())).expect("blank valid");
        assert_eq!(none.port(), 0);
        assert_eq!(blank, none);
    }

    #[test]
    fn troll_lease_outcome_scrubs_raw_output_and_names_status() {
        // A failed run names only its exit status (or signal
        // termination); raw stdout carrying paths never leaks.
        let raw = b"registry file is not valid at /home/example/registry.toml";
        assert_eq!(
            troll_lease_outcome(false, Some(1), raw),
            TrollOutcome::Failed("exit status 1".to_owned())
        );
        assert_eq!(
            troll_lease_outcome(false, None, raw),
            TrollOutcome::Failed("terminated by signal".to_owned())
        );
        // A successful run with no known keys is an empty lease;
        // required-key callers then name the missing key.
        assert_eq!(
            troll_lease_outcome(true, Some(0), b"UNKNOWN_X=1\n"),
            TrollOutcome::Lease(HashMap::new())
        );
    }

    #[test]
    fn failed_troll_registry_lookup_explains_ephemeral_fallback() {
        // Synthetic failure status + JSON error kind RegistryParse:
        // the pure diagnostic helper must explain the ephemeral
        // fallback exactly.
        let warning = troll_failure_warning(TrollLookupFailure::Failed {
            exit_code: Some(1),
            kind: Some("RegistryParse"),
        })
        .expect("RegistryParse failure warns");
        assert_eq!(
            warning,
            "warning: troll port lookup for hermes-agent-rs failed (RegistryParse); \
             unset ports use ephemeral loopback binds"
        );
        // A missing executable is a normal optional fallback: no warning.
        assert_eq!(
            troll_failure_warning(TrollLookupFailure::MissingExecutable),
            None
        );
        // An unregistered app (AppNotFound) is also normal: no warning.
        assert_eq!(
            troll_failure_warning(TrollLookupFailure::Failed {
                exit_code: Some(1),
                kind: Some("AppNotFound"),
            }),
            None
        );
    }

    #[test]
    fn troll_failure_warning_other_kinds_use_exit_status() {
        let unknown = troll_failure_warning(TrollLookupFailure::Failed {
            exit_code: Some(9),
            kind: Some("SomethingElse"),
        })
        .expect("unknown kind still warns with exit status");
        assert_eq!(
            unknown,
            "warning: troll port lookup for hermes-agent-rs failed (exit status 9); \
             unset ports use ephemeral loopback binds"
        );
        let signal = troll_failure_warning(TrollLookupFailure::Failed {
            exit_code: None,
            kind: None,
        })
        .expect("signal termination warns");
        assert_eq!(
            signal,
            "warning: troll port lookup for hermes-agent-rs failed (terminated by signal); \
             unset ports use ephemeral loopback binds"
        );
        for kind in [
            "InvalidRegistry",
            "RegistryIo",
            "InvalidConfig",
            "NewerSchema",
        ] {
            let warning = troll_failure_warning(TrollLookupFailure::Failed {
                exit_code: Some(1),
                kind: Some(kind),
            })
            .expect("allow-listed registry kind warns");
            assert!(
                warning.contains(&format!("({kind})")),
                "names kind {kind}: {warning}"
            );
            assert!(
                warning.contains("unset ports use ephemeral loopback binds"),
                "{warning}"
            );
        }
    }

    #[test]
    fn parse_troll_json_variables_validates_u16_pairs() {
        let map = parse_troll_json_variables(
            r#"{"variables":[["PORT_GATEWAY",10001],["PORT_DASHBOARD","10002"],["UNKNOWN_X",9999]]}"#,
        )
        .expect("json variables parse");
        assert_eq!(map.get("PORT_GATEWAY").map(String::as_str), Some("10001"));
        assert_eq!(map.get("PORT_DASHBOARD").map(String::as_str), Some("10002"));
        assert!(!map.contains_key("UNKNOWN_X"));

        let object_map = parse_troll_json_variables(r#"{"variables":{"PORT_GATEWAY":10001}}"#)
            .expect("json variables object parses");
        assert_eq!(
            object_map.get("PORT_GATEWAY").map(String::as_str),
            Some("10001")
        );

        // Out-of-range and duplicate known keys fail scrubbed (key only).
        let out_of_range = parse_troll_json_variables(r#"{"variables":[["PORT_GATEWAY",70000]]}"#)
            .expect_err("out-of-range port fails");
        assert!(out_of_range.contains("PORT_GATEWAY"), "{out_of_range}");
        assert!(!out_of_range.contains("70000"), "{out_of_range}");
        let duplicate = parse_troll_json_variables(
            r#"{"variables":[["PORT_GATEWAY",10001],["PORT_GATEWAY",10002]]}"#,
        )
        .expect_err("duplicate known key fails");
        assert!(duplicate.contains("PORT_GATEWAY"), "{duplicate}");
    }

    #[test]
    fn troll_json_retry_success_uses_variables_without_warning() {
        let stdout = br#"{"variables":[["PORT_GATEWAY",10001],["PORT_DASHBOARD",10002]]}"#;
        let (outcome, warning) = troll_json_retry_outcome(true, Some(0), stdout);
        assert_eq!(warning, None);
        let (value, source) = resolve_port_from("PORT_GATEWAY", ExplicitPort::Unset, &outcome)
            .expect("json lease resolves");
        assert_eq!(value.as_deref(), Some("10001"));
        assert_eq!(source, PortSource::Troll);
    }

    #[test]
    fn troll_json_retry_registry_parse_warns_without_leaking() {
        let stdout =
            br#"{"error":{"kind":"RegistryParse","message":"bad at /home/example/secret.toml"}}"#;
        let (outcome, warning) = troll_json_retry_outcome(false, Some(1), stdout);
        assert_eq!(outcome, TrollOutcome::Failed("RegistryParse".to_owned()));
        let warning = warning.expect("RegistryParse warns");
        assert_eq!(
            warning,
            "warning: troll port lookup for hermes-agent-rs failed (RegistryParse); \
             unset ports use ephemeral loopback binds"
        );
        assert!(!warning.contains("secret"), "{warning}");
        assert!(!warning.contains("/home/example"), "{warning}");
        // Explicit environment still wins over the failed registry.
        let (value, source) = resolve_port_from(
            "PORT_GATEWAY",
            ExplicitPort::Value("1234".to_owned()),
            &outcome,
        )
        .expect("explicit wins");
        assert_eq!(value.as_deref(), Some("1234"));
        assert_eq!(source, PortSource::Environment);
    }

    #[test]
    fn troll_json_retry_app_not_found_and_missing_kind_are_silent_or_status() {
        let stdout = br#"{"error":{"kind":"AppNotFound","message":"no app"}}"#;
        let (outcome, warning) = troll_json_retry_outcome(false, Some(1), stdout);
        assert_eq!(outcome, TrollOutcome::Missing);
        assert_eq!(warning, None);
        let (value, source) = resolve_port_from("PORT_GATEWAY", ExplicitPort::Unset, &outcome)
            .expect("unregistered app falls back ephemerally");
        assert_eq!(value, None);
        assert_eq!(source, PortSource::Ephemeral);

        // Older binary without JSON kind: fall back to exit status.
        let (outcome, warning) = troll_json_retry_outcome(false, Some(2), b"usage: troll env\n");
        assert_eq!(outcome, TrollOutcome::Failed("exit status 2".to_owned()));
        let warning = warning.expect("status fallback warns");
        assert!(warning.contains("(exit status 2)"), "{warning}");
        assert!(warning.contains("unset ports use ephemeral"), "{warning}");

        let (outcome, warning) = troll_json_retry_outcome(false, None, b"");
        assert_eq!(
            outcome,
            TrollOutcome::Failed("terminated by signal".to_owned())
        );
        let warning = warning.expect("signal warns");
        assert!(warning.contains("(terminated by signal)"), "{warning}");
    }

    #[test]
    fn parse_bind_bare_ip_refuses_non_loopback_naming_rule() {
        let err = parse_bind("PORT_DASHBOARD", Some("230.0.0.1".to_owned()))
            .expect_err("bare non-loopback IP must refuse");
        let text = err.to_string();
        assert!(text.contains("230.0.0.1"), "names address: {text}");
        assert!(text.contains("loopback"), "names rule: {text}");
        let loopback = parse_bind("PORT_DASHBOARD", Some("127.0.0.1".to_owned()))
            .expect("bare loopback IP is ephemeral loopback");
        assert_eq!(loopback.ip(), IpAddr::V4(Ipv4Addr::LOCALHOST));
        assert_eq!(loopback.port(), 0);
    }
}
