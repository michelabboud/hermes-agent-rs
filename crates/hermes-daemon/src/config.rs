//! Bind configuration for the two daemon listeners.
//!
//! Permanent ports are reserved externally (troll app `hermes-agent-rs`)
//! and consumed as environment variables: `PORT_GATEWAY` for the
//! gateway API listener and `PORT_DASHBOARD` for the dashboard listener.
//! This module never contains a literal port number for either. When a
//! variable is unset or blank, the troll lease is consulted once
//! (`troll env hermes-agent-rs`) so bare terminal launches bind the
//! permanent ports with no shell setup; without troll the listener
//! falls back to `127.0.0.1:0` (loopback, ephemeral port), which is
//! also what every test uses.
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
    /// variables (see [`env_or_troll`]); still unset means `127.0.0.1:0`.
    pub fn from_env() -> DaemonResult<Self> {
        Self::from_lookup(env_or_troll)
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

/// Environment value for `key`, falling back to the troll lease
/// (`troll env hermes-agent-rs`, consulted once per process) when the
/// variable is unset or blank. This is the default-value layer that
/// lets bare terminal launches bind the permanent troll ports with
/// no shell setup; explicit environment always wins.
pub(crate) fn env_or_troll(key: &str) -> Option<String> {
    if let Ok(value) = std::env::var(key)
        && !value.trim().is_empty()
    {
        return Some(value);
    }
    troll_env_map().and_then(|map| map.get(key)).cloned()
}

/// Troll app holding this daemon's permanent ports.
const TROLL_APP: &str = "hermes-agent-rs";

/// Registry and configuration failure kinds worth naming in the
/// warning: each means the troll registry or its configuration is
/// broken, so unset ports fall back to ephemeral binds until it is
/// fixed. `AppNotFound` completes the allow-list: the app simply is
/// not registered, which is the normal optional fallback and stays
/// silent, as does a missing troll executable.
const TROLL_REGISTRY_WARNING_KINDS: [&str; 5] = [
    "RegistryParse",
    "InvalidRegistry",
    "RegistryIo",
    "InvalidConfig",
    "NewerSchema",
];

/// Troll error kind for an app with no registration.
const TROLL_APP_NOT_FOUND_KIND: &str = "AppNotFound";

/// A failed run of a discovered troll executable: its exit code
/// (`None` when terminated by a signal) and, when the `--json`
/// retry produced one, the `error.kind` from its stdout. The raw
/// stderr and error message are never carried here.
#[derive(Debug, Clone, PartialEq, Eq)]
struct TrollFailure {
    exit_code: Option<i32>,
    error_kind: Option<String>,
}

/// Pure diagnostic for a failed troll lookup. `None` (no executable
/// was found) and `AppNotFound` warn never: both are the normal
/// optional fallback. Registry kinds are named; anything else
/// names the exit status, or signal termination when there is no
/// code. The warning always states the ephemeral loopback fallback
/// so the bind that follows is never a surprise.
fn troll_failure_warning(failure: Option<&TrollFailure>) -> Option<String> {
    let failure = failure?;
    let fallback = "unset ports use ephemeral loopback binds";
    match failure.error_kind.as_deref() {
        Some(kind) if kind == TROLL_APP_NOT_FOUND_KIND => None,
        Some(kind) if TROLL_REGISTRY_WARNING_KINDS.contains(&kind) => Some(format!(
            "warning: troll port lookup for {TROLL_APP} failed ({kind}); {fallback}"
        )),
        _ => {
            let detail = match failure.exit_code {
                Some(code) => format!("exit status {code}"),
                None => "terminated by signal".to_owned(),
            };
            Some(format!(
                "warning: troll port lookup for {TROLL_APP} failed ({detail}); {fallback}"
            ))
        }
    }
}

/// Extract `error.kind` from troll `--json` error output on stdout.
/// The `message` field is deliberately not read: it can carry raw
/// paths and diagnostics that must not reach this process's stderr.
fn parse_troll_error_kind(stdout: &[u8]) -> Option<String> {
    let value: serde_json::Value = serde_json::from_slice(stdout).ok()?;
    value.get("error")?.get("kind")?.as_str().map(str::to_owned)
}

/// Validate the `variables` of a successful troll `--json env`
/// lookup: each entry must be a `[name, port]` pair with a
/// non-blank name and a port in `u16` range. Any other shape
/// refuses the whole lookup rather than guessing at a bind.
fn parse_troll_json_variables(stdout: &[u8]) -> Option<HashMap<String, String>> {
    let value: serde_json::Value = serde_json::from_slice(stdout).ok()?;
    let variables = value.get("variables")?.as_array()?;
    let mut map = HashMap::with_capacity(variables.len());
    for entry in variables {
        let pair = entry.as_array()?;
        if pair.len() != 2 {
            return None;
        }
        let name = pair[0].as_str()?.trim();
        if name.is_empty() {
            return None;
        }
        let port = u16::try_from(pair[1].as_u64()?).ok()?;
        map.insert(name.to_owned(), port.to_string());
    }
    Some(map)
}

/// Run troll with `args`: via `PATH` first, then the standard
/// Cargo install location, so a bare launch with a minimal `PATH`
/// (no `~/.cargo/bin`) still finds the lease. Returns the
/// executable that ran alongside its output; `None` means no
/// executable could be spawned at either location. Output is
/// captured, never inherited, so troll's raw stderr stays local.
fn run_troll(args: &[&str]) -> Option<(std::path::PathBuf, std::process::Output)> {
    if let Ok(output) = std::process::Command::new("troll").args(args).output() {
        return Some((std::path::PathBuf::from("troll"), output));
    }
    let home = std::env::var_os("HOME")?;
    let exe = std::path::Path::new(&home)
        .join(".cargo")
        .join("bin")
        .join("troll");
    let output = std::process::Command::new(&exe).args(args).output().ok()?;
    Some((exe, output))
}

/// Re-run the exact executable that produced a failed lookup, so
/// the `--json` diagnosis describes the same binary that failed.
fn run_troll_at(exe: &std::path::Path, args: &[&str]) -> Option<std::process::Output> {
    std::process::Command::new(exe).args(args).output().ok()
}

/// Consult the troll lease once. A successful plain
/// `troll env hermes-agent-rs` keeps the original text path. On
/// failure the same executable is retried once with
/// `--json env hermes-agent-rs`: a successful retry contributes
/// its validated variables, and a failed one contributes only the
/// diagnostic from [`troll_failure_warning`] (printed once, here
/// in the `OnceLock` initializer, never with raw stderr). A
/// missing executable or an unregistered app stays silent.
fn troll_env_map_once() -> Option<HashMap<String, String>> {
    let (exe, first) = run_troll(&["env", TROLL_APP])?;
    if first.status.success() {
        let text = String::from_utf8_lossy(&first.stdout);
        return Some(parse_troll_env_text(&text));
    }
    let failure = match run_troll_at(&exe, &["--json", "env", TROLL_APP]) {
        Some(second) if second.status.success() => {
            return parse_troll_json_variables(&second.stdout);
        }
        Some(second) => TrollFailure {
            // The first run's status names the original failure;
            // an older binary may reject `--json` itself, and that
            // usage status must not mask the real lookup failure.
            exit_code: first.status.code(),
            error_kind: parse_troll_error_kind(&second.stdout),
        },
        None => TrollFailure {
            exit_code: first.status.code(),
            error_kind: None,
        },
    };
    if let Some(warning) = troll_failure_warning(Some(&failure)) {
        eprintln!("{warning}");
    }
    None
}

fn troll_env_map() -> Option<&'static HashMap<String, String>> {
    static MAP: OnceLock<Option<HashMap<String, String>>> = OnceLock::new();
    MAP.get_or_init(troll_env_map_once).as_ref()
}

/// Parse `KEY=value` lines from `troll env` output.
fn parse_troll_env_text(text: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for line in text.lines() {
        if let Some((key, value)) = line.trim().split_once('=') {
            let key = key.trim();
            if !key.is_empty() {
                map.insert(key.to_owned(), value.trim().to_owned());
            }
        }
    }
    map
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
    fn troll_env_text_parses_key_value_lines() {
        let map = parse_troll_env_text(
            "PORT_GATEWAY=10001\nPORT_DASHBOARD=10002\n\n# comment\nBADLINE\n PORT_TUI_WS = 10003 \n",
        );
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
    fn failed_troll_registry_lookup_explains_ephemeral_fallback() {
        // Synthetic `--json` failure for a broken registry file. The
        // raw message stays out of the warning; only its kind is named.
        let stdout = br#"{"schema":1,"error":{"kind":"RegistryParse","message":"registry file is not valid at /home/example/registry.toml","exit_code":1}}"#;
        let kind = parse_troll_error_kind(stdout).expect("error kind parses");
        assert_eq!(kind, "RegistryParse");
        let failure = TrollFailure {
            exit_code: Some(1),
            error_kind: Some(kind),
        };
        let warning =
            troll_failure_warning(Some(&failure)).expect("registry failure must warn once");
        assert_eq!(
            warning,
            "warning: troll port lookup for hermes-agent-rs failed (RegistryParse); unset ports use ephemeral loopback binds"
        );
        assert!(!warning.contains("registry.toml"), "{warning}");

        // A missing executable and an unregistered app are the normal
        // optional fallback: silent, no warning.
        assert_eq!(troll_failure_warning(None), None);
        let unregistered = TrollFailure {
            exit_code: Some(3),
            error_kind: Some("AppNotFound".to_owned()),
        };
        assert_eq!(troll_failure_warning(Some(&unregistered)), None);
    }

    #[test]
    fn troll_failure_warning_names_registry_kinds_and_falls_back_to_status() {
        for kind in [
            "RegistryParse",
            "InvalidRegistry",
            "RegistryIo",
            "InvalidConfig",
            "NewerSchema",
        ] {
            let failure = TrollFailure {
                exit_code: Some(1),
                error_kind: Some(kind.to_owned()),
            };
            assert_eq!(
                troll_failure_warning(Some(&failure)).as_deref(),
                Some(
                    format!(
                        "warning: troll port lookup for hermes-agent-rs failed ({kind}); unset ports use ephemeral loopback binds"
                    )
                    .as_str()
                ),
                "{kind}"
            );
        }
        // No usable kind (older binary): name the exit status instead.
        let failure = TrollFailure {
            exit_code: Some(2),
            error_kind: None,
        };
        assert_eq!(
            troll_failure_warning(Some(&failure)).as_deref(),
            Some(
                "warning: troll port lookup for hermes-agent-rs failed (exit status 2); unset ports use ephemeral loopback binds"
            )
        );
        // An unlisted kind also falls back to the exit status; its
        // name is not echoed as a registry diagnosis.
        let failure = TrollFailure {
            exit_code: Some(4),
            error_kind: Some("Locked".to_owned()),
        };
        assert_eq!(
            troll_failure_warning(Some(&failure)).as_deref(),
            Some(
                "warning: troll port lookup for hermes-agent-rs failed (exit status 4); unset ports use ephemeral loopback binds"
            )
        );
        // Terminated by a signal: there is no exit code to name.
        let failure = TrollFailure {
            exit_code: None,
            error_kind: None,
        };
        assert_eq!(
            troll_failure_warning(Some(&failure)).as_deref(),
            Some(
                "warning: troll port lookup for hermes-agent-rs failed (terminated by signal); unset ports use ephemeral loopback binds"
            )
        );
    }

    #[test]
    fn troll_json_helpers_read_error_kind_and_validated_variables() {
        assert_eq!(
            parse_troll_error_kind(
                br#"{"schema":1,"error":{"kind":"NewerSchema","message":"x","exit_code":1}}"#
            )
            .as_deref(),
            Some("NewerSchema")
        );
        assert_eq!(parse_troll_error_kind(b"not json"), None);
        assert_eq!(
            parse_troll_error_kind(br#"{"schema":1,"variables":[["PORT_GATEWAY",10001]]}"#),
            None
        );

        let map = parse_troll_json_variables(
            br#"{"schema":1,"variables":[["PORT_GATEWAY",10001],["PORT_DASHBOARD",10002]]}"#,
        )
        .expect("valid variables parse");
        assert_eq!(map.get("PORT_GATEWAY").map(String::as_str), Some("10001"));
        assert_eq!(map.get("PORT_DASHBOARD").map(String::as_str), Some("10002"));
        assert_eq!(
            parse_troll_json_variables(br#"{"schema":1,"variables":[]}"#),
            Some(HashMap::new())
        );
        // Out-of-range or wrongly typed ports refuse rather than guess.
        assert_eq!(
            parse_troll_json_variables(br#"{"schema":1,"variables":[["PORT_GATEWAY",70000]]}"#),
            None
        );
        assert_eq!(
            parse_troll_json_variables(br#"{"schema":1,"variables":[["PORT_GATEWAY","10001"]]}"#),
            None
        );
        assert_eq!(
            parse_troll_json_variables(
                br#"{"schema":1,"error":{"kind":"RegistryParse","message":"x","exit_code":1}}"#
            ),
            None
        );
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
