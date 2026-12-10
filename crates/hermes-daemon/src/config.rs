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
//! Anything else is a typed [`DaemonError::InvalidBind`], never a panic.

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

/// Run `troll env hermes-agent-rs`: via `PATH` first, then the
/// standard Cargo install location, so a bare launch with a minimal
/// `PATH` (no `~/.cargo/bin`) still finds the lease.
fn troll_env_output() -> Option<std::process::Output> {
    let args = ["env", "hermes-agent-rs"];
    match std::process::Command::new("troll").args(args).output() {
        Ok(output) => Some(output),
        Err(_) => {
            let home = std::env::var_os("HOME")?;
            std::process::Command::new(
                std::path::Path::new(&home)
                    .join(".cargo")
                    .join("bin")
                    .join("troll"),
            )
            .args(args)
            .output()
            .ok()
        }
    }
}

fn troll_env_map() -> Option<&'static HashMap<String, String>> {
    static MAP: OnceLock<Option<HashMap<String, String>>> = OnceLock::new();
    MAP.get_or_init(|| {
        let output = troll_env_output()?;
        if !output.status.success() {
            return None;
        }
        let text = String::from_utf8_lossy(&output.stdout);
        Some(parse_troll_env_text(&text))
    })
    .as_ref()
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
    // Full socket address.
    match value.parse::<SocketAddr>() {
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
    fn parse_bind_none_and_blank_mean_ephemeral() {
        let none = parse_bind("PORT_GATEWAY", None).expect("none is valid");
        let blank = parse_bind("PORT_GATEWAY", Some("   ".to_owned())).expect("blank valid");
        assert_eq!(none.port(), 0);
        assert_eq!(blank, none);
    }
}
