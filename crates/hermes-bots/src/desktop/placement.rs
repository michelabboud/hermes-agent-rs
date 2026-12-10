//! Where a profile's bot desktop lives: gateway host or terminal sandbox.
//!
//! Pure port of Python `bots/desktop/placement.py::resolve`. The Python
//! function reads config and asks the plugin registry two questions; here
//! those answers are inputs, so the decision itself is a pure function
//! over plain values and can be asserted exhaustively.
//!
//! Policy (unchanged from Python):
//!
//! - A `local` terminal backend *is* the gateway host, whatever the
//!   setting says — and that common case must stay free of config reads.
//! - `bot_desktop.placement: gateway` is an explicit opt-in to run the
//!   screen on the gateway host beside a sandbox.
//! - `docker`/`ssh` backends, and plugin backends declaring
//!   `supports_streams` (while not host-isolated), host the screen in the
//!   terminal.
//! - Anything else resolves to *refused*: silently falling back to the
//!   gateway host would put the agent's screen outside the sandbox the
//!   user chose for its actions.

/// Where the desktop screen belongs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlacementWhere {
    /// On the gateway host.
    Gateway,
    /// Inside the configured terminal backend.
    Terminal,
    /// Nowhere: the user must opt in explicitly.
    Refused,
}

impl PlacementWhere {
    /// Python spelling (`"gateway"` / `"terminal"` / `"refused"`).
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Gateway => "gateway",
            Self::Terminal => "terminal",
            Self::Refused => "refused",
        }
    }
}

/// Parsed `bot_desktop.placement` setting. Anything unrecognised means
/// `auto`, exactly as Python's `_setting`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlacementSetting {
    Auto,
    Terminal,
    Gateway,
}

/// Parse a raw setting value: trimmed, lower-cased, `auto`/`terminal`/
/// `gateway` recognised, everything else (including empty) is `auto`.
pub fn parse_setting(raw: &str) -> PlacementSetting {
    match raw.trim().to_lowercase().as_str() {
        "terminal" => PlacementSetting::Terminal,
        "gateway" => PlacementSetting::Gateway,
        _ => PlacementSetting::Auto,
    }
}

/// The inputs Python's `resolve()` gathers from config and the plugin
/// registry, supplied explicitly so the decision stays pure.
#[derive(Debug, Clone, Copy)]
pub struct PlacementInputs<'a> {
    /// `terminal.backend` as configured (`"local"`, `"docker"`, ...).
    /// Empty means `"local"`, as in Python's `_terminal_backend`.
    pub backend: &'a str,
    /// Raw `bot_desktop.placement` value.
    pub setting: &'a str,
    /// Whether the backend is a plugin declaring `supports_streams`.
    pub plugin_supports_streams: bool,
    /// Whether plugin isolation is `host` (the plugin's exec channel is
    /// unreachable from Hermes, so its screen cannot follow it).
    pub plugin_host_isolated: bool,
}

/// The resolution: where, under which backend, and why (when refused, or
/// for the local-backend shortcut).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Placement {
    /// Where the screen belongs.
    pub where_: PlacementWhere,
    /// Terminal backend as configured (normalised: empty becomes `local`).
    pub backend: String,
    /// Human sentence when refused (or why the gateway was chosen for a
    /// local backend). Empty for plain gateway/terminal verdicts.
    pub reason: String,
}

/// Resolve placement for one profile. Pure: never starts a sandbox,
/// reads no config, touches no registry.
pub fn resolve_placement(inputs: PlacementInputs<'_>) -> Placement {
    let backend = if inputs.backend.is_empty() {
        "local"
    } else {
        inputs.backend
    };
    let owned = backend.to_owned();

    if backend == "local" {
        return Placement {
            where_: PlacementWhere::Gateway,
            backend: owned,
            reason: "terminal.backend is local, so the terminal IS the gateway host".to_owned(),
        };
    }

    if parse_setting(inputs.setting) == PlacementSetting::Gateway {
        return Placement {
            where_: PlacementWhere::Gateway,
            backend: owned,
            reason: String::new(),
        };
    }

    if matches!(backend, "docker" | "ssh") {
        return Placement {
            where_: PlacementWhere::Terminal,
            backend: owned,
            reason: String::new(),
        };
    }

    if inputs.plugin_supports_streams {
        if !inputs.plugin_host_isolated {
            return Placement {
                where_: PlacementWhere::Terminal,
                backend: owned,
                reason: String::new(),
            };
        }
        return Placement {
            where_: PlacementWhere::Refused,
            backend: owned,
            reason: format!(
                "terminal.backend is {backend}, a plugin that runs in the plugin host \
                 (plugins.isolation: host), and the host cannot hand its sandbox's exec \
                 channel to Hermes, so the screen cannot follow it. Set \
                 plugins.isolation: in_process, or bot_desktop.placement: gateway to run \
                 the desktop on the gateway host."
            ),
        };
    }

    Placement {
        where_: PlacementWhere::Refused,
        backend: owned,
        reason: format!(
            "terminal.backend is {backend}, which cannot host a screen yet, and running \
             the desktop on the gateway host would put the agent's screen, browser and \
             computer_use outside the sandbox you chose for it. Set \
             bot_desktop.placement: gateway to allow that explicitly."
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inputs(backend: &str) -> PlacementInputs<'_> {
        PlacementInputs {
            backend,
            setting: "auto",
            plugin_supports_streams: false,
            plugin_host_isolated: false,
        }
    }

    #[test]
    fn local_backend_is_always_gateway() {
        let p = resolve_placement(inputs("local"));
        assert_eq!(p.where_, PlacementWhere::Gateway);
        assert_eq!(p.backend, "local");
        // Even an explicit terminal setting cannot override local.
        let p = resolve_placement(PlacementInputs {
            setting: "terminal",
            ..inputs("local")
        });
        assert_eq!(p.where_, PlacementWhere::Gateway);
        // Empty backend normalises to local.
        let p = resolve_placement(inputs(""));
        assert_eq!(p.backend, "local");
        assert_eq!(p.where_, PlacementWhere::Gateway);
    }

    #[test]
    fn gateway_setting_opts_in_for_sandbox_backends() {
        let p = resolve_placement(PlacementInputs {
            setting: " Gateway ",
            ..inputs("modal")
        });
        assert_eq!(p.where_, PlacementWhere::Gateway);
        assert!(p.reason.is_empty());
    }

    #[test]
    fn docker_and_ssh_host_in_terminal() {
        for backend in ["docker", "ssh"] {
            let p = resolve_placement(inputs(backend));
            assert_eq!(p.where_, PlacementWhere::Terminal, "{backend}");
            assert_eq!(p.backend, backend);
        }
    }

    #[test]
    fn plugin_streams_host_in_terminal_unless_host_isolated() {
        let p = resolve_placement(PlacementInputs {
            plugin_supports_streams: true,
            ..inputs("myplugin")
        });
        assert_eq!(p.where_, PlacementWhere::Terminal);

        let p = resolve_placement(PlacementInputs {
            plugin_supports_streams: true,
            plugin_host_isolated: true,
            ..inputs("myplugin")
        });
        assert_eq!(p.where_, PlacementWhere::Refused);
        assert!(p.reason.contains("myplugin"), "{}", p.reason);
        assert!(
            p.reason.contains("plugins.isolation: in_process"),
            "{}",
            p.reason
        );
    }

    #[test]
    fn unhostable_backend_is_refused_with_gateway_opt_in() {
        let p = resolve_placement(inputs("daytona"));
        assert_eq!(p.where_, PlacementWhere::Refused);
        assert!(
            p.reason.contains("bot_desktop.placement: gateway"),
            "{}",
            p.reason
        );
    }

    #[test]
    fn unknown_setting_means_auto() {
        assert_eq!(parse_setting(""), PlacementSetting::Auto);
        assert_eq!(parse_setting("sideways"), PlacementSetting::Auto);
        assert_eq!(parse_setting(" TERMINAL"), PlacementSetting::Terminal);
        let p = resolve_placement(PlacementInputs {
            setting: "sideways",
            ..inputs("docker")
        });
        assert_eq!(p.where_, PlacementWhere::Terminal);
    }
}
