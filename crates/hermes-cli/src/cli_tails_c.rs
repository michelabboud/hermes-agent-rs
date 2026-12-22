//! CLI argv tails (wave 11.3): `pause`/`resume`, `monitoring`,
//! `moa`, `portal`, `proxy`, and the refused-by-name families
//! (`vault`, `secrets`, `egress`, `browser`, `connectors`,
//! `computer-use`, `pets`, `plugins`).
//!
//! Every handler here is REAL over an existing Rust surface or a
//! named refusal (the 11.1 prescan/`longtail_unavailable` floor):
//! nothing prints success for work no backing store performed.
//! `pets` local verbs run over `crate::pets`; its gallery and
//! renderer verbs refuse by name. `computer-use` probe verbs
//! (`status`/`doctor`/`permissions status`) share the dashboard
//! snapshot (`hermes_daemon::dashboard_api_ext::computer_use_status_at`);
//! install, permission grants, and the screen runtime refuse by name.
//! `plugins` list/show/validate/capabilities run read-only over
//! `crate::plugin_inventory`; its remaining verbs refuse by name.
//! Integration wires the clap arms; the `run_*` signatures below
//! are the contract (`run_<cmd>(profile, args)` resolving paths,
//! `run_<cmd>_at_home(home, args)` doing the work in tests).
//!
//! Upstream bodies: `hermes_cli/subcommands/{pause,monitoring,
//! moa,vault,secrets,egress,browser,connectors,computer_use}.py`,
//! `hermes_cli/{vault,connectors_cmd,moa_cmd,moa_config,portal_cli,
//! pets,proxy_cli}.py`, `hermes_cli/proxy/cli.py`, `agent/estop.py`.

use std::io::{BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use crate::portal_accounts::{
    ConnectorAccountRow, ConnectorError, ConnectorGatewayClient, LinkWaitState, PortalClient,
};
use clap::{Args, Subcommand};
use hermes_agent::turn_factory::ProfileSecrets;
use hermes_daemon::dashboard_api_oauth::{DeviceLoginError, DeviceLoginStart, DeviceLoginStatus};
use serde_json::Value;

use crate::{cli_command_paths, longtail_unavailable};

// ---------------------------------------------------------------------------
// pause / resume — the global emergency stop (upstream
// `agent/estop.py` + `hermes_cli/subcommands/pause.py`). The Rust
// backing surface is `hermes_agent::policy::estop_*`, already
// honored by the cron scheduler and unattended turns.
// ---------------------------------------------------------------------------

/// `hermes pause` arguments (upstream `--reason`).
#[derive(Args, Debug)]
pub(crate) struct PauseArgs {
    /// Optional reason stored in the sentinel and shown to users
    #[arg(long)]
    pub reason: Option<String>,
}

/// `hermes pause` at the selected profile.
pub(crate) fn run_pause(profile: &str, args: PauseArgs) -> ExitCode {
    let paths = match cli_command_paths(profile) {
        Ok(paths) => paths,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    run_pause_at_home(&paths.profile_home, args.reason.as_deref())
}

/// `hermes resume` at the selected profile.
pub(crate) fn run_resume(profile: &str) -> ExitCode {
    let paths = match cli_command_paths(profile) {
        Ok(paths) => paths,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    run_resume_at_home(&paths.profile_home)
}

/// Engage the emergency stop (idempotent; re-engaging updates the
/// reason). Returns the printed lines without printing them.
/// The engage writes the primary (profile) sentinel only
/// (upstream parity); the report reflects the EFFECTIVE state
/// after the attempt — both candidate sentinels are re-checked,
/// so a failed primary write that still leaves a present
/// sentinel reports paused (naming the failure), and only a
/// post-op state with no sentinel present surfaces as an error.
pub(crate) fn pause_lines_at_home(
    home: &Path,
    reason: Option<&str>,
) -> Result<Vec<String>, String> {
    use hermes_agent::policy::{estop_engage, estop_is_engaged, estop_present_paths, estop_reason};
    let already = estop_is_engaged(home);
    let engage_result = estop_engage(home, reason.unwrap_or(""));
    let present = estop_present_paths(home);
    if present.is_empty() {
        return Err(match engage_result {
            Err(e) => e,
            Ok(()) => "ESTOP sentinel not present after engage".to_owned(),
        });
    }
    let shown_reason = estop_reason(home);
    let verb = if already {
        "Still paused"
    } else {
        "Hermes paused"
    };
    let detail = shown_reason
        .as_deref()
        .map(|r| format!(" — reason: {r}"))
        .unwrap_or_default();
    let present_display = present
        .iter()
        .map(|p| p.display().to_string())
        .collect::<Vec<_>>()
        .join(", ");
    let sentinel_line = match &engage_result {
        Err(e) => format!(
            "    sentinel: {present_display} (primary write failed: {e}; pause is engaged via a present sentinel)"
        ),
        Ok(()) => format!("    sentinel: {present_display}"),
    };
    Ok(vec![
        format!("{verb}{detail}"),
        sentinel_line,
        "    Cron dispatch, kanban dispatch, and new gateway turns (messaging and interactive"
            .into(),
        "    CLI, TUI and Desktop turns alike) are on hold. In-flight work keeps running.".into(),
        "    Run `hermes resume` to lift the pause.".into(),
    ])
}

/// Engage the stop at one profile home and print the notice.
pub(crate) fn run_pause_at_home(home: &Path, reason: Option<&str>) -> ExitCode {
    match pause_lines_at_home(home, reason) {
        Ok(lines) => {
            for line in &lines {
                println!("{line}");
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("hermes pause: cannot write the ESTOP sentinel: {e}. Nothing was changed.");
            ExitCode::FAILURE
        }
    }
}

/// Lift the emergency stop everywhere it is visible; returns the
/// printed lines without printing them. The report reflects the
/// EFFECTIVE state after the attempt: "resumed" is claimed only
/// when no candidate sentinel (primary or fleet root) remains —
/// a partial removal that leaves the fleet-root sentinel in
/// place reports still-paused, naming what remains (upstream
/// reads engage on ANY candidate, so a remainder keeps dispatch
/// paused).
pub(crate) fn resume_lines_at_home(home: &Path) -> Vec<String> {
    use hermes_agent::policy::{
        ESTOP_SENTINEL_NAME, estop_disengage, estop_is_engaged, estop_present_paths,
    };
    let was_engaged = estop_is_engaged(home);
    let removed = estop_disengage(home);
    let remaining = estop_present_paths(home);
    if !remaining.is_empty() {
        let remaining_display = remaining
            .iter()
            .map(|p| p.display().to_string())
            .collect::<Vec<_>>()
            .join(", ");
        return vec![
            format!("Hermes is still paused — sentinel remains at {remaining_display}."),
            "    Dispatch has NOT resumed. Remove the remaining sentinel (or fix its".into(),
            "    permissions) and run `hermes resume` again.".into(),
        ];
    }
    if removed || was_engaged {
        vec!["Hermes resumed — dispatch picks up on the next tick.".into()]
    } else {
        vec![format!(
            "Hermes is not paused (no sentinel at {}).",
            home.join(ESTOP_SENTINEL_NAME).display()
        )]
    }
}

/// Lift the stop at one profile home and print the notice.
/// Exits FAILURE when a sentinel remains engaged after the
/// attempt, so a partial removal never reports success.
pub(crate) fn run_resume_at_home(home: &Path) -> ExitCode {
    use hermes_agent::policy::estop_is_engaged;
    for line in resume_lines_at_home(home) {
        println!("{line}");
    }
    if estop_is_engaged(home) {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

// ---------------------------------------------------------------------------
// monitoring — gateway health/diagnostics export posture (upstream
// `cmd_monitoring` in `hermes_cli/main_agent_cmds.py`). Read-only
// over `monitoring.*` config keys; the Rust build wires no OTLP
// exporter, so that row says so instead of implying export.
// ---------------------------------------------------------------------------

/// `hermes monitoring` arguments (upstream has only `status`).
#[derive(Args, Debug)]
pub(crate) struct MonitoringArgs {
    #[command(subcommand)]
    pub command: Option<MonitoringCommand>,
}

#[derive(Subcommand, Debug)]
pub(crate) enum MonitoringCommand {
    /// Show monitoring settings, export state, and redaction posture
    Status,
}

/// `hermes monitoring` at the selected profile.
pub(crate) fn run_monitoring(profile: &str, args: MonitoringArgs) -> ExitCode {
    let paths = match cli_command_paths(profile) {
        Ok(paths) => paths,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    run_monitoring_at_home(&paths.profile_home, args)
}

/// Bare `hermes monitoring` and `monitoring status` both show the
/// status report (upstream `cmd_monitoring` defaults to status).
pub(crate) fn run_monitoring_at_home(home: &Path, _args: MonitoringArgs) -> ExitCode {
    match monitoring_status_lines(home) {
        Ok(lines) => {
            for line in &lines {
                println!("{line}");
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}

fn cfg_get<'a>(doc: &'a Value, path: &[&str]) -> Option<&'a Value> {
    let mut cur = doc;
    for key in path {
        cur = cur.get(key)?;
    }
    Some(cur)
}

fn cfg_bool(doc: &Value, path: &[&str], default: bool) -> bool {
    cfg_get(doc, path)
        .and_then(Value::as_bool)
        .unwrap_or(default)
}

fn cfg_num_display(doc: &Value, path: &[&str], default: &str) -> String {
    match cfg_get(doc, path) {
        Some(Value::Number(n)) => n.to_string(),
        Some(Value::String(s)) if !s.trim().is_empty() => s.clone(),
        _ => default.to_owned(),
    }
}

/// Redact any userinfo in an OTLP endpoint before printing it (the
/// endpoint is an operator-configured URL, upstream prints it raw).
fn otlp_endpoint_display(endpoint: &str) -> String {
    let Some((scheme, rest)) = endpoint.split_once("://") else {
        return endpoint.to_owned();
    };
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let (authority, tail) = rest.split_at(authority_end);
    match authority.rsplit_once('@') {
        Some((_, host)) => format!("{scheme}://***@{host}{tail}"),
        None => endpoint.to_owned(),
    }
}

/// The `monitoring status` report lines for one profile home.
pub(crate) fn monitoring_status_lines(home: &Path) -> Result<Vec<String>, String> {
    let doc = crate::tui::read_profile_config(home)?;
    let health = ["monitoring", "gateway_health_export"];
    let otlp = ["monitoring", "export", "otlp"];
    let enabled = cfg_bool(&doc, &[health[0], health[1], "enabled"], false);
    let mut lines = vec!["Gateway monitoring".to_owned()];
    lines.push(format!(
        "  Health export:  {} (monitoring.gateway_health_export.enabled)",
        yn(enabled)
    ));
    if enabled {
        let metrics_path = [health[0], health[1], "metrics_enabled"];
        let diag_path = [health[0], health[1], "diagnostic_events_enabled"];
        let logs_path = [health[0], health[1], "warning_error_events_enabled"];
        let interval_path = [health[0], health[1], "export_interval_seconds"];
        let logs_interval_path = [health[0], health[1], "logs_export_interval_seconds"];
        lines.push(format!(
            "    Metrics:            {} (interval {}s)",
            onoff(cfg_bool(&doc, &metrics_path, true)),
            cfg_num_display(&doc, &interval_path, "60")
        ));
        lines.push(format!(
            "    Diagnostic events:  {}",
            onoff(cfg_bool(&doc, &diag_path, true))
        ));
        lines.push(format!(
            "    Warning/error logs: {} (interval {}s)",
            onoff(cfg_bool(&doc, &logs_path, true)),
            cfg_num_display(&doc, &logs_interval_path, "5")
        ));
        lines.push(
            "    Content safety:     always on (rendered messages are never exported; not configurable)"
                .into(),
        );
    }
    let endpoint = cfg_get(&doc, &[otlp[0], otlp[1], otlp[2], "endpoint"])
        .and_then(Value::as_str)
        .unwrap_or("");
    if cfg_bool(&doc, &[otlp[0], otlp[1], otlp[2], "enabled"], false) && !endpoint.is_empty() {
        lines.push(format!(
            "  OTLP endpoint:  {}",
            otlp_endpoint_display(endpoint)
        ));
    } else {
        lines.push("  OTLP endpoint:  not configured (monitoring.export.otlp)".into());
    }
    lines.push(
        "  OTel SDK:       not available in this build (no OTLP exporter is wired in the Rust build)"
            .into(),
    );
    lines.push("".into());
    lines.push("  Scope: gateway service health + redacted diagnostics only.".into());
    lines.push("  No prompts, messages, tool args/results, usage analytics, or traces.".into());
    Ok(lines)
}

fn yn(v: bool) -> &'static str {
    if v { "enabled" } else { "disabled" }
}

fn onoff(v: bool) -> &'static str {
    if v { "on" } else { "off" }
}

// ---------------------------------------------------------------------------
// moa — Mixture of Agents presets (upstream `hermes_cli/moa_cmd.py`
// + `moa_config.normalize_moa_config`). `list`/`delete`/`configure`
// are real over the `moa.*` config section; `configure` runs the
// numbered slot picker over the shared model listing.
// ---------------------------------------------------------------------------

/// `hermes moa` arguments.
#[derive(Args, Debug)]
pub(crate) struct MoaArgs {
    #[command(subcommand)]
    pub command: Option<MoaCommand>,
}

#[derive(Subcommand, Debug)]
pub(crate) enum MoaCommand {
    /// Show current MoA model slots
    #[command(visible_alias = "ls")]
    List,
    /// Interactively pick MoA models
    #[command(visible_alias = "config")]
    Configure {
        /// Preset name to create or update
        name: Option<String>,
    },
    /// Delete a MoA preset
    #[command(visible_alias = "rm")]
    Delete {
        /// Preset name to delete
        name: String,
    },
}

/// `hermes moa` at the selected profile.
pub(crate) fn run_moa(profile: &str, args: MoaArgs) -> ExitCode {
    let paths = match cli_command_paths(profile) {
        Ok(paths) => paths,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    run_moa_at_home(&paths.profile_home, args)
}

/// `hermes moa` over one profile home.
pub(crate) fn run_moa_at_home(home: &Path, args: MoaArgs) -> ExitCode {
    match args.command {
        None | Some(MoaCommand::List) => match moa_list_lines(home) {
            Ok(lines) => {
                for line in &lines {
                    println!("{line}");
                }
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("{e}");
                ExitCode::FAILURE
            }
        },
        Some(MoaCommand::Configure { name }) => moa_configure_at_home(home, name.as_deref()),
        Some(MoaCommand::Delete { name }) => match moa_delete_preset(home, &name) {
            Ok(()) => {
                println!("Deleted MoA preset: {}", name.trim());
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("hermes moa delete: {e}. Nothing was changed.");
                ExitCode::FAILURE
            }
        },
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct MoaSlot {
    provider: String,
    model: String,
    reasoning_effort: Option<String>,
    enabled: bool,
}

impl MoaSlot {
    fn label(&self) -> String {
        match &self.reasoning_effort {
            Some(effort) => format!("{}:{} [reasoning={effort}]", self.provider, self.model),
            None => format!("{}:{}", self.provider, self.model),
        }
    }
}

#[derive(Clone, Debug)]
struct MoaPreset {
    reference_models: Vec<MoaSlot>,
    aggregator: MoaSlot,
}

#[derive(Clone, Debug)]
struct MoaConfig {
    default_preset: String,
    active_preset: String,
    presets: Vec<(String, MoaPreset)>,
}

fn moa_default_refs() -> Vec<MoaSlot> {
    vec![
        MoaSlot {
            provider: "openai-codex".into(),
            model: "gpt-6.1-sol".into(),
            reasoning_effort: None,
            enabled: true,
        },
        MoaSlot {
            provider: "openrouter".into(),
            model: "deepseek/deepseek-v4-pro".into(),
            reasoning_effort: None,
            enabled: true,
        },
    ]
}

fn moa_default_aggregator() -> MoaSlot {
    MoaSlot {
        provider: "openrouter".into(),
        model: "anthropic/claude-opus-4.8".into(),
        reasoning_effort: None,
        enabled: true,
    }
}

/// Canonical per-slot reasoning effort (upstream
/// `_clean_reasoning_effort`): a `false` effort reads as the
/// canonical `none`; a word survives only when it is in the
/// shared effort vocabulary, lowercased.
fn moa_clean_effort(raw: Option<&Value>) -> Option<String> {
    // Mirrors upstream `_clean_reasoning_effort` over
    // `parse_reasoning_effort`: None/true mean unset; the dict
    // form passes its level through verbatim (bespoke provider
    // tiers) unless explicitly disabled; bare words stay strict
    // except none/false/disabled, which canonicalize to "none".
    match raw {
        None | Some(Value::Null) | Some(Value::Bool(true)) => None,
        Some(Value::Bool(false)) => Some("none".to_owned()),
        Some(Value::Object(obj)) => {
            if matches!(obj.get("enabled"), Some(Value::Bool(false))) {
                return Some("none".to_owned());
            }
            let level = match obj.get("effort") {
                Some(Value::String(s)) => s.trim().to_owned(),
                Some(Value::Number(n)) => n.to_string(),
                _ => String::new(),
            };
            (!level.is_empty()).then_some(level)
        }
        Some(Value::String(s)) => {
            let word = s.trim().to_ascii_lowercase();
            if matches!(word.as_str(), "none" | "false" | "disabled") {
                Some("none".to_owned())
            } else {
                hermes_agent::turn_factory::VALID_REASONING_EFFORTS
                    .contains(&word.as_str())
                    .then_some(word)
            }
        }
        _ => None,
    }
}

/// Reference-slot `enabled` coercion (upstream `_coerce_bool`
/// with default true): booleans pass through, the usual string
/// spellings parse, anything else reads as enabled.
fn moa_coerce_enabled(raw: Option<&Value>) -> bool {
    match raw {
        Some(Value::Bool(b)) => *b,
        Some(Value::String(s)) => !matches!(
            s.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "off"
        ),
        // Upstream `_coerce_bool` falls back to Python bool(value)
        // for non-bool/non-string shapes: 0, 0.0, [] and {} are
        // disabled; anything else (incl. absent) is enabled.
        Some(Value::Number(n)) => n.as_f64().is_some_and(|f| f != 0.0),
        Some(Value::Array(items)) => !items.is_empty(),
        Some(Value::Object(map)) => !map.is_empty(),
        _ => true,
    }
}

/// One cleaned slot (upstream `_clean_slot`): provider and model
/// are both required, and the `moa` virtual provider is refused
/// inside a preset (recursive MoA).
fn moa_clean_slot(raw: Option<&Value>) -> Option<MoaSlot> {
    let obj = raw?.as_object()?;
    let provider = obj
        .get("provider")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_owned();
    let model = obj
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_owned();
    if provider.is_empty() || model.is_empty() || provider.eq_ignore_ascii_case("moa") {
        return None;
    }
    Some(MoaSlot {
        provider,
        model,
        reasoning_effort: moa_clean_effort(obj.get("reasoning_effort")),
        enabled: moa_coerce_enabled(obj.get("enabled")),
    })
}

fn moa_normalize_preset(raw: Option<&Value>) -> MoaPreset {
    let refs: Vec<MoaSlot> = raw
        .and_then(|v| v.get("reference_models"))
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(|item| moa_clean_slot(Some(item)))
                .collect()
        })
        .unwrap_or_default();
    MoaPreset {
        reference_models: if refs.is_empty() {
            moa_default_refs()
        } else {
            refs
        },
        aggregator: moa_clean_slot(raw.and_then(|v| v.get("aggregator")))
            .unwrap_or_else(moa_default_aggregator),
    }
}

/// Read-time tolerant normalization of the `moa` section (upstream
/// `normalize_moa_config`): a hand-edited or absent section yields
/// the seeded default preset instead of crashing.
fn moa_normalize(doc: &Value) -> MoaConfig {
    let section = doc.get("moa");
    let mut presets: Vec<(String, MoaPreset)> = Vec::new();
    if let Some(map) = section
        .and_then(|s| s.get("presets"))
        .and_then(Value::as_object)
    {
        let mut names: Vec<String> = map
            .keys()
            .map(|k| k.trim().to_owned())
            .filter(|k| !k.is_empty())
            .collect();
        names.sort();
        names.dedup();
        for name in names {
            let raw = map
                .get(&name)
                .or_else(|| map.iter().find(|(k, _)| k.trim() == name).map(|(_, v)| v));
            presets.push((name, moa_normalize_preset(raw)));
        }
    }
    if presets.is_empty() {
        presets.push(("default".to_owned(), moa_normalize_preset(section)));
    }
    let wanted_default = section
        .and_then(|s| s.get("default_preset"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_owned();
    let default_preset = if presets.iter().any(|(n, _)| *n == wanted_default) {
        wanted_default
    } else {
        presets[0].0.clone()
    };
    let wanted_active = section
        .and_then(|s| s.get("active_preset"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_owned();
    let active_preset = if presets.iter().any(|(n, _)| *n == wanted_active) {
        wanted_active
    } else {
        String::new()
    };
    MoaConfig {
        default_preset,
        active_preset,
        presets,
    }
}

/// The `moa list` report lines for one profile home.
pub(crate) fn moa_list_lines(home: &Path) -> Result<Vec<String>, String> {
    let doc = crate::tui::read_profile_config(home)?;
    let cfg = moa_normalize(&doc);
    let main_provider = doc
        .get("model")
        .and_then(|m| m.get("provider"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_lowercase();
    let mut lines = vec![
        "Mixture of Agents presets".to_owned(),
        format!("Default: {}", cfg.default_preset),
        format!(
            "Active in config: {}",
            if cfg.active_preset.is_empty() {
                "(off)"
            } else {
                cfg.active_preset.as_str()
            }
        ),
    ];
    for (name, preset) in &cfg.presets {
        let star = if *name == cfg.default_preset {
            "*"
        } else {
            " "
        };
        lines.push(format!("{star} {name}"));
        lines.push("  Reference models (advise once per user turn by default):".into());
        for (idx, slot) in preset.reference_models.iter().enumerate() {
            lines.push(format!("    {}. {}", idx + 1, slot.label()));
        }
        lines.push(format!(
            "  Aggregator: {} (acting model — runs every step and carries almost all of the cost)",
            preset.aggregator.label()
        ));
        let agg_provider = preset.aggregator.provider.to_lowercase();
        if !main_provider.is_empty()
            && main_provider != "moa"
            && main_provider != "auto"
            && main_provider != agg_provider
        {
            lines.push(format!(
                "    note: Aggregator is on {agg_provider}; the whole tool loop will be billed there, not to {main_provider}."
            ));
        }
    }
    Ok(lines)
}

/// Delete one preset from the raw `moa.presets` map (upstream
/// `_cmd_delete`): unknown names and deleting the only preset
/// refuse before any write; deleting the default/active preset
/// repoints those keys at a remaining preset.
pub(crate) fn moa_delete_preset(home: &Path, name: &str) -> Result<(), String> {
    let name = name.trim();
    let doc = crate::tui::read_profile_config(home)?;
    let cfg = moa_normalize(&doc);
    if !cfg.presets.iter().any(|(n, _)| n == name) {
        return Err(format!("Unknown MoA preset: {name}"));
    }
    if cfg.presets.len() <= 1 {
        return Err("Cannot delete the only MoA preset".to_owned());
    }
    let mut late_err: Option<String> = None;
    let result = crate::tui::update_profile_config(home, |root| {
        let Some(moa) = root.get_mut("moa").and_then(Value::as_object_mut) else {
            late_err = Some(format!("Unknown MoA preset: {name}"));
            return;
        };
        let Some(presets) = moa.get_mut("presets").and_then(Value::as_object_mut) else {
            late_err = Some(format!("Unknown MoA preset: {name}"));
            return;
        };
        let key = presets
            .keys()
            .find(|k| k.trim() == name)
            .cloned()
            .unwrap_or_default();
        if presets.remove(&key).is_none() {
            late_err = Some(format!("Unknown MoA preset: {name}"));
            return;
        }
        let first_remaining = presets.keys().next().cloned().unwrap_or_default();
        let is_default = moa
            .get("default_preset")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            == name;
        if is_default {
            moa.insert(
                "default_preset".to_owned(),
                Value::String(first_remaining.clone()),
            );
        }
        let is_active = moa
            .get("active_preset")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            == name;
        if is_active {
            moa.insert("active_preset".to_owned(), Value::String(String::new()));
        }
    });
    match late_err {
        Some(e) => Err(e),
        None => result,
    }
}

/// Validate one picked slot the way upstream `_slot_problem` +
/// `_clean_slot` do: provider and model are both required, the
/// virtual `moa` provider is refused inside a preset, and a
/// reasoning effort survives only as a canonical vocabulary
/// word. `enabled` is the flag the caller assigns (references
/// keep the seeded slot's flag; the aggregator stores none).
fn moa_validated_slot(slot: &MoaSlot, enabled: bool) -> Result<MoaSlot, String> {
    let provider = slot.provider.trim().to_owned();
    let model = slot.model.trim().to_owned();
    if provider.is_empty() && model.is_empty() {
        return Err("provider and model are required".to_owned());
    }
    if provider.is_empty() {
        return Err("provider is required".to_owned());
    }
    if model.is_empty() {
        return Err(format!(
            "model is required (provider '{provider}' has no model selected)"
        ));
    }
    if provider.eq_ignore_ascii_case("moa") {
        return Err(
            "the Mixture of Agents provider cannot be used inside a preset (recursive MoA)"
                .to_owned(),
        );
    }
    let reasoning_effort = slot.reasoning_effort.as_deref().and_then(|effort| {
        let word = effort.trim().to_ascii_lowercase();
        hermes_agent::turn_factory::VALID_REASONING_EFFORTS
            .contains(&word.as_str())
            .then_some(word)
    });
    Ok(MoaSlot {
        provider,
        model,
        reasoning_effort,
        enabled,
    })
}

/// The stored JSON shape of one slot: `provider`, `model`, the
/// optional canonical `reasoning_effort`, and (references only)
/// `enabled`.
fn moa_slot_json(slot: &MoaSlot, include_enabled: bool) -> Value {
    let mut map = serde_json::Map::new();
    map.insert("provider".to_owned(), Value::String(slot.provider.clone()));
    map.insert("model".to_owned(), Value::String(slot.model.clone()));
    if let Some(effort) = &slot.reasoning_effort {
        map.insert("reasoning_effort".to_owned(), Value::String(effort.clone()));
    }
    if include_enabled {
        map.insert("enabled".to_owned(), Value::Bool(slot.enabled));
    }
    Value::Object(map)
}

/// Upstream `_provider_mismatch_notice`: when the configured
/// main provider differs from the aggregator's, the whole tool
/// loop is billed to the aggregator's provider.
fn moa_provider_mismatch_notice(doc: &Value, aggregator: &MoaSlot) -> Option<String> {
    let main_provider = cfg_get(doc, &["model", "provider"])
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let agg_provider = aggregator.provider.trim().to_ascii_lowercase();
    if main_provider.is_empty()
        || agg_provider.is_empty()
        || main_provider == "moa"
        || main_provider == "auto"
        || main_provider == agg_provider
    {
        return None;
    }
    Some(format!(
        "Aggregator is on {agg_provider}; the whole tool loop will be billed there, not to {main_provider}."
    ))
}

/// One injected slot-picker step: `Ok(Some(slot))` picked,
/// `Ok(None)` cancelled/EOF, `Err` an operational failure.
type MoaSlotPicker<'a, R, W> = dyn FnMut(&mut R, &mut W) -> Result<Option<MoaSlot>, String> + 'a;

fn moa_configure_cancelled<W: Write>(out: &mut W) -> ExitCode {
    let _ = writeln!(out, "Cancelled — no change.");
    ExitCode::SUCCESS
}

/// `hermes moa configure [NAME]` over injected streams and an
/// injected slot picker (upstream `_cmd_configure`): resolve the
/// preset name (explicit, then the saved default, then the
/// seeded default), seed from the named preset or the current
/// default, and collect at least one reference plus the
/// aggregator BEFORE any config lock is taken. A cancel or EOF
/// at any prompt aborts with no file change; the finished
/// preset is published in one locked write that preserves the
/// current default, untouched preset keys, and unrelated
/// config.
fn moa_configure_with_picker<R: BufRead, W: Write>(
    home: &Path,
    explicit_name: Option<&str>,
    input: &mut R,
    out: &mut W,
    pick_slot: &mut MoaSlotPicker<'_, R, W>,
) -> ExitCode {
    let doc = match crate::tui::read_profile_config(home) {
        Ok(doc) => doc,
        Err(e) => {
            eprintln!("hermes moa configure: {e}. Nothing was changed.");
            return ExitCode::FAILURE;
        }
    };
    let cfg = moa_normalize(&doc);
    let name = explicit_name
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| cfg.default_preset.clone());
    let fallback_seed = cfg
        .presets
        .iter()
        .find(|(n, _)| *n == cfg.default_preset)
        .map(|(_, preset)| preset.clone())
        .unwrap_or_else(|| cfg.presets[0].1.clone());
    let seed = cfg
        .presets
        .iter()
        .find(|(n, _)| *n == name)
        .map(|(_, preset)| preset.clone())
        .unwrap_or(fallback_seed);

    let _ = writeln!(out, "Configure MoA preset: {name}");
    let _ = writeln!(
        out,
        "Pick at least one reference model; choose Done when finished."
    );
    let mut refs: Vec<MoaSlot> = Vec::new();
    loop {
        let picked = match pick_slot(input, out) {
            Ok(Some(slot)) => slot,
            Ok(None) => return moa_configure_cancelled(out),
            Err(e) => {
                eprintln!("hermes moa configure: {e}. Nothing was changed.");
                return ExitCode::FAILURE;
            }
        };
        let enabled = seed
            .reference_models
            .get(refs.len())
            .map(|base| base.enabled)
            .unwrap_or(true);
        match moa_validated_slot(&picked, enabled) {
            Ok(slot) => refs.push(slot),
            Err(e) => {
                eprintln!("hermes moa configure: {e}. Nothing was changed.");
                return ExitCode::FAILURE;
            }
        }
        let choice = match crate::cli_tails_a::choose_numbered(
            input,
            out,
            "Add another reference model?",
            &["Add another".to_owned(), "Done".to_owned()],
        ) {
            Ok(choice) => choice,
            Err(e) => {
                eprintln!("hermes moa configure: {e}. Nothing was changed.");
                return ExitCode::FAILURE;
            }
        };
        match choice {
            Some(0) => continue,
            Some(_) => break,
            None => return moa_configure_cancelled(out),
        }
    }

    let _ = writeln!(out, "Configure aggregator model.");
    let _ = writeln!(
        out,
        "The aggregator is the acting model: it runs every tool-loop step, and almost all of the run's cost lands on its provider."
    );
    let picked_agg = match pick_slot(input, out) {
        Ok(Some(slot)) => slot,
        Ok(None) => return moa_configure_cancelled(out),
        Err(e) => {
            eprintln!("hermes moa configure: {e}. Nothing was changed.");
            return ExitCode::FAILURE;
        }
    };
    let aggregator = match moa_validated_slot(&picked_agg, true) {
        Ok(slot) => slot,
        Err(e) => {
            eprintln!("hermes moa configure: {e}. Nothing was changed.");
            return ExitCode::FAILURE;
        }
    };
    if let Some(notice) = moa_provider_mismatch_notice(&doc, &aggregator) {
        let _ = writeln!(out, "{notice}");
    }

    let refs_json: Vec<Value> = refs.iter().map(|s| moa_slot_json(s, true)).collect();
    let agg_json = moa_slot_json(&aggregator, false);
    let publish_name = name.clone();
    let publish = crate::tui::try_update_profile_config(home, |root| {
        let not_mapping = || "profile config is not a mapping".to_owned();
        let Some(root_obj) = root.as_object_mut() else {
            return Err(not_mapping());
        };
        let moa_value = root_obj
            .entry("moa".to_owned())
            .or_insert_with(|| Value::Object(serde_json::Map::new()));
        if !moa_value.is_object() {
            *moa_value = Value::Object(serde_json::Map::new());
        }
        let Some(moa_obj) = moa_value.as_object_mut() else {
            return Err(not_mapping());
        };
        // Materialize `default_preset` from the pre-publish
        // effective default (upstream normalize/_save): without
        // this, publishing a preset that sorts first silently
        // changes the effective default on the next read. An
        // existing valid value is never overwritten.
        let saved_default = moa_obj
            .get("default_preset")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_owned();
        let preset_names: Vec<String> = moa_obj
            .get("presets")
            .and_then(Value::as_object)
            .map(|map| {
                map.keys()
                    .map(|k| k.trim().to_owned())
                    .filter(|k| !k.is_empty())
                    .collect()
            })
            .unwrap_or_default();
        let effective_default = if preset_names.contains(&saved_default) {
            saved_default.clone()
        } else {
            preset_names
                .iter()
                .min()
                .cloned()
                .unwrap_or_else(|| "default".to_owned())
        };
        if saved_default != effective_default {
            moa_obj.insert(
                "default_preset".to_owned(),
                Value::String(effective_default.clone()),
            );
        }
        let presets_value = moa_obj
            .entry("presets".to_owned())
            .or_insert_with(|| Value::Object(serde_json::Map::new()));
        if !presets_value.is_object() {
            *presets_value = Value::Object(serde_json::Map::new());
        }
        let Some(presets) = presets_value.as_object_mut() else {
            return Err(not_mapping());
        };
        let existing_key = presets
            .keys()
            .find(|k| k.trim() == publish_name.as_str())
            .cloned();
        let mut preset_obj = match existing_key.as_deref().and_then(|key| presets.get(key)) {
            Some(Value::Object(map)) => map.clone(),
            _ => serde_json::Map::new(),
        };
        preset_obj.insert("reference_models".to_owned(), Value::Array(refs_json));
        preset_obj.insert("aggregator".to_owned(), agg_json);
        let key = existing_key.unwrap_or_else(|| publish_name.clone());
        presets.insert(key, Value::Object(preset_obj));
        // Seed the default preset object when the section had no
        // presets at all, so the materialized default_preset
        // never dangles (upstream seeds the legacy default).
        if !presets
            .keys()
            .any(|k| k.trim() == effective_default.as_str())
        {
            presets.insert(effective_default, Value::Object(serde_json::Map::new()));
        }
        Ok(crate::tui::ConfigEdit::Write(()))
    });
    match publish {
        Ok(()) => {
            let _ = writeln!(out, "Saved MoA preset: {name}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("hermes moa configure: {e}. Nothing was changed.");
            ExitCode::FAILURE
        }
    }
}

/// Slugify a `custom_providers` entry name the way provider
/// slugs are derived from it (mirrors the fallback picker's
/// slug derivation in `cli_tails_a`).
fn moa_slugify_provider_name(name: &str) -> String {
    let mut out = String::new();
    for ch in name.trim().to_ascii_lowercase().chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch);
        } else if !out.is_empty() && !out.ends_with('-') {
            out.push('-');
        }
    }
    while out.ends_with('-') {
        out.pop();
    }
    out
}

/// The configured primary model id (`model.default`, then
/// `model.model`, then a bare string `model`), for resolving
/// the effective listing provider.
fn moa_effective_model(doc: &Value) -> String {
    match doc.get("model") {
        Some(Value::String(s)) => s.trim().to_owned(),
        Some(_) => cfg_get(doc, &["model", "default"])
            .or_else(|| cfg_get(doc, &["model", "model"]))
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or("")
            .to_owned(),
        None => String::new(),
    }
}

/// Providers offered by the interactive MoA slot picker, in
/// order: the configured primary, `custom_providers` entries,
/// the fallback chain, then providers already used by MoA
/// presets (deduplicated). The virtual `moa` provider (and the
/// `auto` pseudo-provider) is never offered: a preset slot
/// naming `moa` would recurse. Falls back to the effective
/// listing provider so the picker is never empty when a
/// listing exists.
fn moa_provider_candidates(
    home: &Path,
    doc: &Value,
    cfg: &MoaConfig,
    secrets: &ProfileSecrets,
) -> Vec<String> {
    fn push(out: &mut Vec<String>, candidate: String) {
        let candidate = candidate.trim().to_owned();
        if !candidate.is_empty()
            && !candidate.eq_ignore_ascii_case("auto")
            && !candidate.eq_ignore_ascii_case("moa")
            && !out.iter().any(|seen| seen.eq_ignore_ascii_case(&candidate))
        {
            out.push(candidate);
        }
    }
    let mut out: Vec<String> = Vec::new();
    if let Some(primary) = cfg_get(doc, &["model", "provider"]).and_then(Value::as_str) {
        push(&mut out, primary.to_owned());
    }
    if let Some(entries) = doc.get("custom_providers").and_then(Value::as_array) {
        for entry in entries {
            if let Some(name) = entry.get("name").and_then(Value::as_str) {
                push(&mut out, moa_slugify_provider_name(name));
            }
        }
    }
    for key in ["fallback_providers", "fallback_model"] {
        if let Some(entries) = doc.get(key).and_then(Value::as_array) {
            for entry in entries {
                if let Some(provider) = entry.get("provider").and_then(Value::as_str) {
                    push(&mut out, provider.to_owned());
                }
            }
        }
    }
    for (_, preset) in &cfg.presets {
        for slot in preset
            .reference_models
            .iter()
            .chain(std::iter::once(&preset.aggregator))
        {
            push(&mut out, slot.provider.clone());
        }
    }
    if out.is_empty() {
        let effective = moa_effective_model(doc);
        let listing = crate::tui::setup_model_listing_for_provider(home, secrets, "", &effective);
        push(&mut out, listing.provider.clone());
    }
    out
}

/// Read one explicit model identifier line (the no-discoverable
/// -list path): EOF or a blank line cancels (`Ok(None)`); the
/// trimmed identifier is returned for the caller's normal
/// slot validation.
fn moa_read_explicit_model<R: BufRead, W: Write>(
    input: &mut R,
    out: &mut W,
) -> Result<Option<String>, String> {
    write!(out, "Model: ").map_err(|e| e.to_string())?;
    out.flush().map_err(|e| e.to_string())?;
    let mut line = String::new();
    if input.read_line(&mut line).map_err(|e| e.to_string())? == 0 {
        return Ok(None);
    }
    let model = line.trim().to_owned();
    if model.is_empty() {
        return Ok(None);
    }
    Ok(Some(model))
}

/// The live slot picker (upstream `_pick_slot` over the Rust
/// catalog): numbered provider choice, then numbered model
/// choice from that provider's shared listing. A provider
/// whose listing has no discoverable models falls back to an
/// explicit model identifier through the same validation the
/// caller applies to every picked slot. Cancel/EOF at any
/// prompt returns `Ok(None)`.
fn moa_pick_slot_live<R: BufRead, W: Write>(
    home: &Path,
    secrets: &ProfileSecrets,
    candidates: &[String],
    effective_model: &str,
    input: &mut R,
    out: &mut W,
) -> Result<Option<MoaSlot>, String> {
    if candidates.is_empty() {
        return Err("No configured model providers found. Run `hermes model` first.".to_owned());
    }
    let provider_idx =
        match crate::cli_tails_a::choose_numbered(input, out, "Select provider", candidates) {
            Ok(Some(idx)) => idx,
            Ok(None) => return Ok(None),
            Err(e) => return Err(e.to_string()),
        };
    let Some(slug) = candidates.get(provider_idx) else {
        return Ok(None);
    };
    let listing =
        crate::tui::setup_model_listing_for_provider(home, secrets, slug, effective_model);
    if let Some(notice) = &listing.notice {
        let _ = writeln!(out, "{notice}");
    }
    let picked_model: Option<String> = if listing.labels.is_empty() {
        let _ = writeln!(
            out,
            "No discoverable models for {}; enter a model identifier:",
            listing.provider
        );
        moa_read_explicit_model(input, out)?
    } else {
        let title = format!("Select model for {slug}");
        match crate::cli_tails_a::choose_numbered(input, out, &title, &listing.labels) {
            Ok(Some(model_idx)) => listing.values.get(model_idx).cloned(),
            Ok(None) => None,
            Err(e) => return Err(e.to_string()),
        }
    };
    let Some(value) = picked_model else {
        return Ok(None);
    };
    let model = if listing.provider == "openai" {
        value.clone()
    } else {
        value
            .strip_prefix(&format!("{}/", listing.provider))
            .unwrap_or(&value)
            .to_owned()
    };
    let model = hermes_llm::normalize_model_for_provider(&model, &listing.provider).into_owned();
    if model.trim().is_empty() {
        return Err("provider and model must be non-empty".to_owned());
    }
    Ok(Some(MoaSlot {
        provider: listing.provider.clone(),
        model: model.trim().to_owned(),
        reasoning_effort: None,
        enabled: true,
    }))
}

/// `hermes moa configure [NAME]` at the selected profile home:
/// the numbered picker over stdin/stdout. All selection happens
/// before the single locked publish inside
/// [`moa_configure_with_picker`]; EOF on a closed stdin cancels
/// with no file change.
fn moa_configure_at_home(home: &Path, explicit_name: Option<&str>) -> ExitCode {
    let secrets = ProfileSecrets::load_from_process_env(home, None);
    let doc = match crate::tui::read_profile_config(home) {
        Ok(doc) => doc,
        Err(e) => {
            eprintln!("hermes moa configure: {e}. Nothing was changed.");
            return ExitCode::FAILURE;
        }
    };
    let cfg = moa_normalize(&doc);
    let candidates = moa_provider_candidates(home, &doc, &cfg, &secrets);
    let effective_model = moa_effective_model(&doc);
    let stdin = std::io::stdin();
    let mut input = stdin.lock();
    let stdout = std::io::stdout();
    let mut output = stdout.lock();
    let mut picker = |inp: &mut _, outp: &mut _| {
        moa_pick_slot_live(home, &secrets, &candidates, &effective_model, inp, outp)
    };
    moa_configure_with_picker(home, explicit_name, &mut input, &mut output, &mut picker)
}

// ---------------------------------------------------------------------------
// portal — Nous Portal entry point (upstream
// `hermes_cli/portal_cli.py`). `info`/`status` report sign-in
// presence over the daemon OAuth catalog plus the configured
// model provider; `open` launches the fixed subscription URL;
// Tool Gateway routing resolution and interactive onboarding
// refuse by name.
// ---------------------------------------------------------------------------

/// `hermes portal` arguments.
#[derive(Args, Debug)]
pub(crate) struct PortalArgs {
    #[command(subcommand)]
    pub command: Option<PortalCommand>,
}

#[derive(Subcommand, Debug)]
pub(crate) enum PortalCommand {
    /// Log in to Nous Portal + pick a default model (upstream default)
    Login,
    /// Show Portal auth + Tool Gateway routing summary
    Info,
    /// Back-compat alias of `info` (hidden, upstream parity)
    #[command(hide = true)]
    Status,
    /// Open the Portal subscription page in your default browser
    Open,
    /// List Tool Gateway tools and which are routed via Nous
    Tools,
}

/// `hermes portal` at the selected profile.
pub(crate) fn run_portal(profile: &str, args: PortalArgs) -> ExitCode {
    let paths = match cli_command_paths(profile) {
        Ok(paths) => paths,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    run_portal_at_home(&paths.profile_home, args)
}

/// `hermes portal` over one profile home. Bare `portal` is the
/// upstream login default, so it runs the same interactive
/// preflight as `portal login`.
pub(crate) fn run_portal_at_home(home: &Path, args: PortalArgs) -> ExitCode {
    match args.command {
        None | Some(PortalCommand::Login) => {
            // A live multi-thread runtime: the daemon's Nous
            // worker (timers + network) runs on it for the
            // whole interactive wait.
            let runtime = match tokio::runtime::Runtime::new() {
                Ok(runtime) => runtime,
                Err(e) => {
                    eprintln!("hermes portal login: cannot start runtime: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
            // Stdin reader: blocking lines in, channel out (a
            // blocking stdin read cannot live in the wait's
            // select). The thread parks on stdin past the
            // flow's return; the process exits right after.
            std::thread::spawn(move || {
                let stdin = std::io::stdin();
                for line in stdin.lock().lines() {
                    match line {
                        Ok(text) => {
                            if tx.send(text).is_err() {
                                break;
                            }
                        }
                        Err(_) => break,
                    }
                }
            });
            let mut lines = ChannelPortalLines { rx };
            let device = DaemonPortalDevice {
                home: home.to_owned(),
            };
            let secrets = ProfileSecrets::load_from_process_env(home, None);
            let stdout = std::io::stdout();
            let mut out = stdout.lock();
            runtime.block_on(portal_login_flow(
                home,
                &mut lines,
                &mut out,
                &device,
                &|| portal_route_options(home, &secrets),
            ))
        }
        Some(PortalCommand::Info | PortalCommand::Status) => match portal_info_lines(home) {
            Ok(lines) => {
                for line in &lines {
                    println!("{line}");
                }
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("{e}");
                ExitCode::FAILURE
            }
        },
        Some(PortalCommand::Open) => portal_open(launch_system_browser),
        Some(PortalCommand::Tools) => {
            let stdout = std::io::stdout();
            let mut out = stdout.lock();
            let stderr = std::io::stderr();
            let mut err = stderr.lock();
            run_portal_tools_at_home(home, &mut out, &mut err)
        }
    }
}

/// One selectable route from the profile's own Nous model
/// listing: display label plus the `model.default` /
/// `model.provider` values a pick commits.
struct PortalRouteOption {
    label: String,
    model: String,
    provider: String,
}

/// Route options plus the listing notice (the fail-soft
/// curated warning when there is one).
type PortalRouteOptions = Result<(Vec<PortalRouteOption>, Option<String>), String>;

/// Injected device-code driver (production: the daemon OAuth
/// API over the supplied home; tests: a script).
trait PortalDeviceDriver {
    async fn start(&self) -> Result<DeviceLoginStart, DeviceLoginError>;
    fn poll(&self, session_id: &str) -> Option<DeviceLoginStatus>;
    fn cancel(&self, session_id: &str);
}

/// Production driver: the Nous device flow at one profile
/// home. `profile_name` stays `None` (the caller's own
/// profile): the daemon saves tokens into the supplied home,
/// and profile-name session comparison only matters to the
/// HTTP routes.
struct DaemonPortalDevice {
    home: PathBuf,
}

impl PortalDeviceDriver for DaemonPortalDevice {
    async fn start(&self) -> Result<DeviceLoginStart, DeviceLoginError> {
        hermes_daemon::dashboard_api_oauth::start_device_login("nous", None, self.home.clone())
            .await
    }

    fn poll(&self, session_id: &str) -> Option<DeviceLoginStatus> {
        hermes_daemon::dashboard_api_oauth::poll_device_login(session_id)
    }

    fn cancel(&self, session_id: &str) {
        hermes_daemon::dashboard_api_oauth::cancel_device_login(session_id);
    }
}

/// Injected line source for the login wait and the route pick
/// (production: the stdin reader thread; tests: a script).
/// `None` is EOF / a closed stdin.
trait PortalLineSource {
    async fn next_line(&mut self) -> Option<String>;
}

/// Production line source: lines forwarded by the stdin
/// reader thread. The sender drops on EOF or read error, so
/// `None` always means the user went away.
struct ChannelPortalLines {
    rx: tokio::sync::mpsc::UnboundedReceiver<String>,
}

impl PortalLineSource for ChannelPortalLines {
    async fn next_line(&mut self) -> Option<String> {
        self.rx.recv().await
    }
}

/// `hermes portal` / `hermes portal login`: interactive Nous
/// Portal preflight (upstream `_cmd_login` plus the login and
/// model legs of `_run_portal_one_shot`; the Tool Gateway
/// opt-in stays with F12): run the Nous device flow against
/// the supplied home, show its verification URL and code,
/// then offer provider/model setup through the profile's own
/// route picker with a locked config write.
///
/// EOF, a cancel line, Ctrl-C, expiry, or a provider refusal
/// cancels the owning device session; a user cancel reports
/// `Portal setup cancelled.` A saved token alone never
/// short-circuits the flow. No access token is printed, no
/// other profile is touched, and no tool activation is
/// claimed (F12 reports entitlement and route).
async fn portal_login_flow<W: Write, D: PortalDeviceDriver, L: PortalLineSource>(
    home: &Path,
    lines: &mut L,
    out: &mut W,
    device: &D,
    route_options: &dyn Fn() -> PortalRouteOptions,
) -> ExitCode {
    let start = match device.start().await {
        Ok(start) => start,
        Err(e) => {
            let _ = writeln!(out, "Connect failed ({}): {}", e.code, e.message);
            return ExitCode::FAILURE;
        }
    };
    let _ = writeln!(
        out,
        "Device login for Nous Portal: open {} and enter code {} (expires in {}m). Waiting…",
        start.verification_url,
        start.user_code,
        start.expires_in / 60
    );
    let _ = writeln!(out, "Type `cancel` + Enter or press Ctrl-C to abort.");
    // Polling shape shared with the TUI's device login: the
    // deadline floors at 60s, the status interval at 2s.
    let deadline = Instant::now() + Duration::from_secs(start.expires_in.max(60));
    let interval = Duration::from_secs(start.poll_interval.max(2));
    loop {
        tokio::select! {
            () = tokio::time::sleep(interval) => {
                match device.poll(&start.session_id) {
                    None => {
                        device.cancel(&start.session_id);
                        let _ = writeln!(out, "Login session ended.");
                        return ExitCode::FAILURE;
                    }
                    Some(status) if status.status == "approved" => break,
                    Some(status) if status.status == "pending" => {
                        if Instant::now() >= deadline {
                            device.cancel(&start.session_id);
                            let _ = writeln!(out, "Device code expired — run `hermes portal` again.");
                            return ExitCode::FAILURE;
                        }
                    }
                    Some(status) => {
                        device.cancel(&start.session_id);
                        let detail = status.message.unwrap_or_default();
                        let _ = writeln!(out, "Login {}: {detail}", status.status);
                        return ExitCode::FAILURE;
                    }
                }
            }
            line = lines.next_line() => {
                let cancel = match line.as_deref().map(str::trim) {
                    None | Some("") => true,
                    Some(word) => {
                        word.eq_ignore_ascii_case("cancel")
                            || word.eq_ignore_ascii_case("q")
                            || word.eq_ignore_ascii_case("quit")
                    }
                };
                if cancel {
                    device.cancel(&start.session_id);
                    let _ = writeln!(out, "Portal setup cancelled.");
                    return ExitCode::FAILURE;
                }
                let _ = writeln!(out, "Waiting… (type `cancel` + Enter or press Ctrl-C to abort)");
            }
            _ = tokio::signal::ctrl_c() => {
                device.cancel(&start.session_id);
                let _ = writeln!(out, "Portal setup cancelled.");
                return ExitCode::FAILURE;
            }
        }
    }
    let _ = writeln!(out, "Connected to Nous Portal.");
    // The route picker runs only after approval, over the
    // profile's own listing; the commit goes through the
    // wizard's locked model writer (the If-clause split: the
    // wizard owns model selection, the OAuth module owns
    // durable token writes).
    let (options, notice) = match route_options() {
        Ok((options, notice)) if !options.is_empty() => (options, notice),
        Ok(_) => {
            let _ = writeln!(out, "No Nous models available to select.");
            let _ = writeln!(out, "No change.");
            return ExitCode::SUCCESS;
        }
        Err(e) => {
            let _ = writeln!(out, "Model list unavailable: {e}.");
            let _ = writeln!(out, "No change.");
            return ExitCode::SUCCESS;
        }
    };
    if let Some(notice) = notice {
        let _ = writeln!(out, "{notice}");
    }
    // Numbered pick with the house `choose_numbered` UX, over
    // the line source (single shot; blank/cancel/0/EOF keeps
    // the current model).
    let _ = writeln!(out, "Select a default model (provider nous):");
    for (i, option) in options.iter().enumerate() {
        let _ = writeln!(out, "  {}. {}", i + 1, option.label);
    }
    let _ = writeln!(out, "  0. Cancel");
    let _ = write!(out, "Enter number: ");
    let _ = out.flush();
    let choice = lines.next_line().await.unwrap_or_default();
    let choice = choice.trim();
    let picked = if choice.is_empty() || choice.eq_ignore_ascii_case("cancel") || choice == "0" {
        None
    } else {
        choice
            .parse::<usize>()
            .ok()
            .filter(|n| (1..=options.len()).contains(n))
            .map(|n| n - 1)
    };
    let Some(picked) = picked else {
        let _ = writeln!(out, "No change.");
        return ExitCode::SUCCESS;
    };
    let selected = &options[picked];
    match crate::tui::write_model_config(home, Some(&selected.model), Some(&selected.provider)) {
        Ok(()) => {
            let _ = writeln!(
                out,
                "Default model set to: {} (via Nous Portal)",
                selected.model
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            let _ = writeln!(out, "Cannot save model default: {e}. Nothing was changed.");
            ExitCode::FAILURE
        }
    }
}

/// The profile's own Nous route options: the shared model
/// listing at `home` (live when a key is configured, fail-soft
/// curated otherwise) plus its notice. Blocking (sync HTTP
/// with a timeout): called only after the device worker has
/// settled, on a runtime with threads to spare. Reads config
/// and credentials; writes neither.
fn portal_route_options(home: &Path, secrets: &ProfileSecrets) -> PortalRouteOptions {
    let doc = crate::tui::read_profile_config(home)?;
    let effective = moa_effective_model(&doc);
    let listing = crate::tui::setup_model_listing_for_provider(home, secrets, "nous", &effective);
    let mut options = Vec::with_capacity(listing.values.len());
    for (value, label) in listing.values.iter().zip(listing.labels.iter()) {
        let model = value.strip_prefix("nous/").unwrap_or(value).trim();
        if model.is_empty() {
            continue;
        }
        options.push(PortalRouteOption {
            label: label.clone(),
            model: model.to_owned(),
            provider: "nous".to_owned(),
        });
    }
    Ok((options, listing.notice))
}

/// Fixed Portal subscription page (upstream
/// `hermes_cli/portal_cli.py::SUBSCRIPTION_URL`). No account
/// data is read or appended to it.
const PORTAL_SUBSCRIPTION_URL: &str = "https://portal.nousresearch.com/manage-subscription";

/// Tool Gateway docs (upstream `portal_cli.DOCS_URL`).
const PORTAL_DOCS_URL: &str =
    "https://hermes-agent.nousresearch.com/docs/user-guide/features/tool-gateway";

/// Partner the image request is dispatched to (upstream
/// `managed_image_partner`): `None` when a direct/BYO provider
/// owns it (the renderer falls back to the catalog partner).
/// Without the FAL/Portal model catalogs (not ported), a
/// managed selection always reads the default FAL backend;
/// model-level Krea/Portal routing lands with the catalogs.
fn managed_image_partner(doc: &Value) -> Option<&'static str> {
    let section = doc.get("image_gen")?;
    let section = section.as_object()?;
    if section
        .get("use_gateway")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        return Some("FAL");
    }
    match section
        .get("provider")
        .and_then(Value::as_str)
        .map(str::trim)
    {
        None | Some("") => Some("FAL"),
        Some(provider) if provider.eq_ignore_ascii_case("nous") => Some("FAL"),
        Some(_) => None,
    }
}

/// The `portal tools` report lines for one profile home: the
/// Tool Gateway catalog over an injected
/// [`crate::portal_accounts::PortalToolState`] (upstream
/// `_cmd_tools`). Each row carries availability, routing,
/// partner, and entitlement proof; a catalog key missing from
/// the state renders `unknown`. Reads the profile config only
/// for the image partner (an unreadable config falls back to
/// the catalog partner, never fails).
pub(crate) fn portal_tool_lines(
    home: &Path,
    status: &crate::portal_accounts::PortalToolState,
) -> Result<Vec<String>, String> {
    use crate::portal_accounts::{PORTAL_TOOL_CATALOG, PortalToolAvailability, PortalToolRouting};
    let mut lines = vec!["Tool Gateway catalog".to_owned()];
    if !status.nous_auth_present {
        lines.push("  Not logged into Nous Portal — sign in with `hermes portal`.".into());
        lines.push(String::new());
    }
    let doc = crate::tui::read_profile_config(home).unwrap_or(Value::Null);
    let image_partner = managed_image_partner(&doc);
    let label_width = PORTAL_TOOL_CATALOG
        .iter()
        .map(|e| e.label.len())
        .max()
        .unwrap_or(0);
    for entry in PORTAL_TOOL_CATALOG {
        let partner = if entry.key == "image_gen" {
            image_partner.unwrap_or(entry.partner)
        } else {
            entry.partner
        };
        let (state, availability, proof) = match status.tools.get(entry.key) {
            None => (
                "unknown".to_owned(),
                "unknown".to_owned(),
                "unknown".to_owned(),
            ),
            Some(row) => {
                let state = match &row.routing {
                    PortalToolRouting::ViaNous => "✓ via Nous Portal".to_owned(),
                    PortalToolRouting::Direct(provider) if provider.is_empty() => {
                        "active".to_owned()
                    }
                    PortalToolRouting::Direct(provider) => provider.clone(),
                    PortalToolRouting::Disabled => "disabled".to_owned(),
                    PortalToolRouting::NotConfigured => "not configured".to_owned(),
                };
                let availability = match row.availability {
                    PortalToolAvailability::Available => "available",
                    PortalToolAvailability::Unavailable => "unavailable",
                }
                .to_owned();
                (state, availability, row.entitlement.clone())
            }
        };
        lines.push(format!(
            "  {:<label_width$}  partner: {partner:<14} {state} ({availability}; {proof})",
            entry.label,
        ));
    }
    lines.push(String::new());
    lines.push(format!(
        "  Manage your subscription: {PORTAL_SUBSCRIPTION_URL}"
    ));
    lines.push(format!("  Docs: {PORTAL_DOCS_URL}"));
    Ok(lines)
}

/// `hermes portal tools` over injected streams: resolve the
/// Tool Gateway state for `home` and print the catalog. A
/// resolution failure reports the fixed line and exits 1.
fn run_portal_tools_at_home<W1: Write, W2: Write>(
    home: &Path,
    out: &mut W1,
    err: &mut W2,
) -> ExitCode {
    let doc = crate::tui::read_profile_config(home).unwrap_or(Value::Null);
    let status = match crate::portal_accounts::portal_tool_state_for_home(home, &doc) {
        Ok(status) => status,
        Err(_) => {
            let _ = writeln!(err, "Could not resolve Tool Gateway state.");
            return ExitCode::FAILURE;
        }
    };
    match portal_tool_lines(home, &status) {
        Ok(lines) => {
            for line in &lines {
                let _ = writeln!(out, "{line}");
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            let _ = writeln!(err, "{e}");
            ExitCode::FAILURE
        }
    }
}

/// `hermes portal open`: announce the fixed subscription URL and
/// hand it to the system URL handler. Exit 0 only on a confirmed
/// launch; otherwise name the manual fallback and exit 1.
fn portal_open(launch: impl FnOnce(&str) -> bool) -> ExitCode {
    println!("Opening {PORTAL_SUBSCRIPTION_URL}");
    if launch(PORTAL_SUBSCRIPTION_URL) {
        return ExitCode::SUCCESS;
    }
    println!();
    println!("Could not launch a browser. Visit the URL above manually.");
    ExitCode::FAILURE
}

/// Launch `url` with the platform URL handler as a single argv
/// entry (never through a shell, so the URL cannot expand).
/// True only when the handler runs and exits successfully; a
/// missing handler is a launch failure. Handler output is
/// discarded so CLI output stays exactly the lines above.
fn launch_system_browser(url: &str) -> bool {
    use std::process::{Command, Stdio};
    #[cfg(target_os = "macos")]
    let mut command = Command::new("open");
    #[cfg(windows)]
    let mut command = Command::new("rundll32");
    #[cfg(not(any(target_os = "macos", windows)))]
    let mut command = Command::new("xdg-open");
    #[cfg(windows)]
    command.arg("url.dll,FileProtocolHandler");
    command.arg(url);
    command
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    matches!(command.status(), Ok(status) if status.success())
}

/// Non-secret Nous fields from the profile `auth.json` (presence
/// and URLs only — token values are never read into output).
fn nous_auth_fields(home: &Path) -> (bool, Option<String>) {
    let text = std::fs::read_to_string(home.join("auth.json")).unwrap_or_default();
    let doc: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
    let state = doc
        .get("providers")
        .and_then(|p| p.get("nous"))
        .cloned()
        .unwrap_or(Value::Null);
    let free_tier = state
        .get("free_tier")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let portal_url = state
        .get("portal_base_url")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .map(str::to_owned);
    (free_tier, portal_url)
}

/// The `portal info` report lines for one profile home (auth
/// presence + model provider; Tool Gateway routing lives in
/// `portal tools`).
pub(crate) fn portal_info_lines(home: &Path) -> Result<Vec<String>, String> {
    let logged_in = hermes_daemon::dashboard_api_oauth::list_providers(home)
        .iter()
        .any(|p| p.id == "nous" && p.logged_in);
    let (free_tier, portal_url) = nous_auth_fields(home);
    let doc = crate::tui::read_profile_config(home)?;
    let provider = doc
        .get("model")
        .and_then(|m| m.get("provider"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_lowercase();
    let mut lines = vec!["Nous Portal".to_owned()];
    if logged_in && free_tier {
        lines.push("  Auth:    logged in (free tier)".into());
    } else if logged_in {
        lines.push("  Auth:    ✓ logged in".into());
    } else {
        lines.push("  Auth:    not logged in".into());
        lines.push("  Sign up: https://portal.nousresearch.com/manage-subscription".into());
    }
    if logged_in {
        let url = portal_url.unwrap_or_else(|| "https://portal.nousresearch.com".to_owned());
        lines.push(format!("  Portal:  {url}"));
    }
    if provider == "nous" {
        lines.push("  Model:   ✓ using Nous as inference provider".into());
    } else if !provider.is_empty() {
        lines.push(format!(
            "  Model:   currently {provider} (switch with `hermes model`)"
        ));
    }
    lines.push("  Tool Gateway: run `hermes portal tools` for routing state".into());
    Ok(lines)
}

// ---------------------------------------------------------------------------
// proxy — local OpenAI-compatible OAuth-aggregator proxy (upstream
// `hermes_cli/proxy/cli.py`). `providers`/`status` report the
// adapter set and sign-in presence over the daemon OAuth catalog;
// `start` serves the F13 router once a provider's inference
// credential verifies (both providers stay pre-bind gated until
// a provider-runtime task lands: presence alone never starts it).
// ---------------------------------------------------------------------------

/// `hermes proxy` arguments.
#[derive(Args, Debug)]
pub(crate) struct ProxyArgs {
    #[command(subcommand)]
    pub command: Option<ProxyCommand>,
}

#[derive(Subcommand, Debug)]
pub(crate) enum ProxyCommand {
    /// Run the proxy in the foreground (per-provider inference gate)
    Start {
        /// Upstream provider (nous|xai)
        #[arg(long)]
        provider: Option<String>,
        /// Bind host (loopback by default upstream)
        #[arg(long)]
        host: Option<String>,
        /// Bind port
        #[arg(long)]
        port: Option<u16>,
    },
    /// Show which upstream adapters are ready
    Status,
    /// List available upstream providers
    #[command(visible_alias = "list")]
    Providers,
}

/// Upstream adapter keys and display names
/// (`hermes_cli/proxy/adapters/__init__.py`), with the Rust OAuth
/// catalog id each maps to.
const PROXY_ADAPTERS: &[(&str, &str, &str)] = &[
    ("nous", "Nous Portal", "nous"),
    ("xai", "xAI Grok OAuth", "xai-oauth"),
];

/// `hermes proxy` at the selected profile.
pub(crate) fn run_proxy(profile: &str, args: ProxyArgs) -> ExitCode {
    let paths = match cli_command_paths(profile) {
        Ok(paths) => paths,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    run_proxy_at_home(&paths.profile_home, args)
}

/// `hermes proxy` over one profile home. Bare `proxy` prints the
/// upstream short help to stderr and exits 0.
pub(crate) fn run_proxy_at_home(home: &Path, args: ProxyArgs) -> ExitCode {
    match args.command {
        None => {
            for line in proxy_help_lines() {
                eprintln!("{line}");
            }
            ExitCode::SUCCESS
        }
        Some(ProxyCommand::Providers) => {
            for line in proxy_provider_lines() {
                println!("{line}");
            }
            ExitCode::SUCCESS
        }
        Some(ProxyCommand::Status) => {
            for line in proxy_status_lines(home) {
                println!("{line}");
            }
            ExitCode::SUCCESS
        }
        Some(ProxyCommand::Start {
            provider,
            host,
            port,
        }) => {
            let stderr = std::io::stderr();
            let mut err = stderr.lock();
            run_proxy_start(
                home,
                provider.as_deref(),
                host.as_deref(),
                port,
                &mut err,
                &proxy_provider_adapter,
                &proxy_serve_production,
            )
        }
    }
}

/// Allowlisted `/v1` paths per upstream (Python
/// `proxy/adapters/{nous_portal,xai}.py::_ALLOWED_PATHS`).
const NOUS_PROXY_PATHS: &[&str] = &[
    "/chat/completions",
    "/completions",
    "/embeddings",
    "/models",
];
const XAI_PROXY_PATHS: &[&str] = &[
    "/responses",
    "/chat/completions",
    "/completions",
    "/embeddings",
    "/models",
];

/// Production proxy adapter shell. Presence (`authenticated`)
/// reads the active profile only; credential resolution stays
/// gated until a provider-runtime task supplies the inference
/// refresh contract (plan-09 F14 `If`). It always refuses rather
/// than attach a login-only access token to inference traffic.
struct GatedProxyAdapter {
    display: &'static str,
    catalog_id: &'static str,
    allowed: &'static [&'static str],
    home: PathBuf,
    gate: &'static str,
}

#[async_trait::async_trait]
impl hermes_daemon::subscription_proxy::SubscriptionProxyPort for GatedProxyAdapter {
    fn allowed_paths(&self) -> &[&str] {
        self.allowed
    }

    async fn credential(
        &self,
        _retry_status: Option<u16>,
    ) -> Result<hermes_daemon::subscription_proxy::ProxyCredential, String> {
        Err(self.gate.to_owned())
    }

    fn display_name(&self) -> &str {
        self.display
    }

    fn authenticated(&self) -> bool {
        hermes_daemon::dashboard_api_oauth::list_providers(&self.home)
            .iter()
            .any(|p| p.id == self.catalog_id && p.logged_in)
    }
}

/// Adapter shell per validated provider key. `None` is
/// unreachable past validation; it maps to the same exit-2
/// provider error rather than panicking.
fn proxy_provider_adapter(
    home: &Path,
    key: &str,
) -> Option<std::sync::Arc<dyn hermes_daemon::subscription_proxy::SubscriptionProxyPort>> {
    let adapter = match key {
        "nous" => GatedProxyAdapter {
            display: "Nous Portal",
            catalog_id: "nous",
            allowed: NOUS_PROXY_PATHS,
            home: home.to_owned(),
            gate: "Nous Portal inference is not wired in this build yet: a provider-runtime task still owns the inference refresh contract, and sign-in presence alone never authorizes inference. Not starting the proxy. Manage the sign-in itself with `hermes auth add nous`.",
        },
        "xai" => GatedProxyAdapter {
            display: "xAI Grok OAuth",
            catalog_id: "xai-oauth",
            allowed: XAI_PROXY_PATHS,
            home: home.to_owned(),
            gate: "xAI pool inference is not wired in this build yet: a provider-runtime task still owns the refresh/rotation contract, and sign-in presence alone never authorizes inference. Not starting the proxy. Manage the sign-in itself with `hermes auth add xai-oauth --type oauth`.",
        },
        _ => return None,
    };
    Some(std::sync::Arc::new(adapter))
}

/// Upstream sign-in hint per provider key (Python
/// `proxy/cli.py::cmd_proxy_start` parity).
fn proxy_auth_hint(key: &str) -> &'static str {
    match key {
        "xai" => "hermes auth add xai-oauth --type oauth",
        _ => "hermes auth add nous",
    }
}

/// Listening report: provider, listening URL, and lifecycle
/// status only — never upstream detail or credential material.
fn proxy_listening_lines(display: &str, addr: std::net::SocketAddr) -> Vec<String> {
    let mut host = addr.ip().to_string();
    if host.contains(':') {
        host = format!("[{host}]");
    }
    vec![
        format!("Starting Hermes proxy for {display}"),
        format!("  Listening on:  http://{host}:{}/v1", addr.port()),
        "Press Ctrl+C to stop.".to_owned(),
    ]
}

/// Shared proxy port handle.
type ProxyPort = std::sync::Arc<dyn hermes_daemon::subscription_proxy::SubscriptionProxyPort>;
/// Adapter factory seam for `run_proxy_start` (production shells
/// or an injected fake).
type ProxyAdapterFactory = dyn Fn(&Path, &str) -> Option<ProxyPort> + 'static;
/// Serve-step seam: bind, report, serve until shutdown.
type ProxyServeFn<W> =
    dyn Fn(&tokio::runtime::Runtime, &str, u16, ProxyPort, &mut W) -> ExitCode + 'static;

/// `proxy start` core: validate, prove presence, probe one
/// inference credential, then hand the resolved bind to `serve`.
/// Exit 2 covers unsupported providers, non-loopback binds, and
/// absent (or ungated) credentials; the serve step owns exit 1.
/// The adapter factory and serve step inject so tests prove the
/// refusal paths never bind and the serve path answers health.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_proxy_start<W: Write>(
    home: &Path,
    provider: Option<&str>,
    host: Option<&str>,
    port: Option<u16>,
    err: &mut W,
    make_adapter: &ProxyAdapterFactory,
    serve: &ProxyServeFn<W>,
) -> ExitCode {
    use hermes_daemon::subscription_proxy as proxy;
    let raw_provider = provider.unwrap_or("nous");
    let key = raw_provider.trim().to_ascii_lowercase();
    let key = if key.is_empty() { "nous" } else { key.as_str() };
    let (display, catalog_id) = match key {
        "nous" => ("Nous Portal", "nous"),
        "xai" => ("xAI Grok OAuth", "xai-oauth"),
        _ => {
            let _ = writeln!(
                err,
                "Error: Unknown proxy upstream provider: '{raw_provider}'. Available: nous, xai"
            );
            return ExitCode::from(2);
        }
    };
    let host = host.unwrap_or(proxy::DEFAULT_PROXY_HOST);
    let host = host.trim();
    let host = if host.is_empty() {
        proxy::DEFAULT_PROXY_HOST
    } else {
        host
    };
    if !proxy::proxy_bind_is_loopback(host) {
        let _ = writeln!(
            err,
            "proxy: --host must be a loopback address (got {host}); this build binds loopback only"
        );
        return ExitCode::from(2);
    }
    // Explicit port 0 stays ephemeral (read back after bind);
    // Python's `or`-default maps it to 8645 by falsy accident.
    let port = port.unwrap_or(proxy::DEFAULT_PROXY_PORT);
    let logged_in = hermes_daemon::dashboard_api_oauth::list_providers(home)
        .iter()
        .any(|p| p.id == catalog_id && p.logged_in);
    if !logged_in {
        let _ = writeln!(
            err,
            "Not logged into {display}. Run `{}` first.",
            proxy_auth_hint(key)
        );
        return ExitCode::from(2);
    }
    let adapter = match make_adapter(home, key) {
        Some(adapter) => adapter,
        None => {
            let _ = writeln!(
                err,
                "Error: Unknown proxy upstream provider: '{raw_provider}'. Available: nous, xai"
            );
            return ExitCode::from(2);
        }
    };
    let runtime = match tokio::runtime::Runtime::new() {
        Ok(runtime) => runtime,
        Err(e) => {
            let _ = writeln!(err, "hermes proxy: cannot start runtime: {e}");
            return ExitCode::FAILURE;
        }
    };
    // Fail fast on the verified contract (adapter plus upstream
    // hint), never on the mere existence of a stored token: the
    // gated providers refuse here, before any socket opens.
    if let Err(message) = runtime.block_on(adapter.credential(None)) {
        let _ = writeln!(err, "{message}");
        return ExitCode::from(2);
    }
    serve(&runtime, host, port, adapter, err)
}

/// Production serve step: bind, report the bound URL, serve
/// until Ctrl+C, report the stop. Bind failures exit 1.
fn proxy_serve_production<W: Write>(
    runtime: &tokio::runtime::Runtime,
    host: &str,
    port: u16,
    adapter: std::sync::Arc<dyn hermes_daemon::subscription_proxy::SubscriptionProxyPort>,
    err: &mut W,
) -> ExitCode {
    use hermes_daemon::subscription_proxy as proxy;
    let listener = match runtime.block_on(proxy::bind_proxy_listener(host, port)) {
        Ok(listener) => listener,
        Err(proxy::ProxyBindError::RefusedNonLoopback) => {
            let _ = writeln!(err, "proxy: refusing non-loopback bind {host}");
            return ExitCode::from(2);
        }
        Err(proxy::ProxyBindError::BindFailed(e)) => {
            let _ = writeln!(err, "proxy: failed to bind {host}:{port}: {e}");
            return ExitCode::FAILURE;
        }
    };
    let addr = match listener.local_addr() {
        Ok(addr) => addr,
        Err(e) => {
            let _ = writeln!(err, "proxy: bound listener has no address: {e}");
            return ExitCode::FAILURE;
        }
    };
    for line in proxy_listening_lines(adapter.display_name(), addr) {
        let _ = writeln!(err, "{line}");
    }
    match runtime.block_on(proxy::serve_proxy_on_listener(listener, adapter, async {
        let _ = tokio::signal::ctrl_c().await;
    })) {
        Ok(()) => {
            let _ = writeln!(err, "\nproxy: stopped");
            ExitCode::SUCCESS
        }
        Err(e) => {
            let _ = writeln!(err, "proxy: serve failed: {e}");
            ExitCode::FAILURE
        }
    }
}

fn proxy_help_lines() -> Vec<String> {
    vec![
        "hermes proxy — local OpenAI-compatible proxy that attaches your".into(),
        "OAuth-authenticated provider credentials to outbound requests.".into(),
        "".into(),
        "Subcommands:".into(),
        "  hermes proxy start [--provider nous|xai] [--host 127.0.0.1] [--port 8645]".into(),
        "      Run the proxy in the foreground.".into(),
        "  hermes proxy status".into(),
        "      Show which upstream adapters are ready.".into(),
        "  hermes proxy providers".into(),
        "      List available upstream providers.".into(),
    ]
}

/// The `proxy providers` report lines.
pub(crate) fn proxy_provider_lines() -> Vec<String> {
    let mut lines = vec!["Available proxy upstream providers:".to_owned()];
    for (key, display, _) in PROXY_ADAPTERS {
        lines.push(format!("  {key}  — {display}"));
    }
    lines
}

/// The `proxy status` report lines (sign-in presence only; token
/// values and previews are never printed).
pub(crate) fn proxy_status_lines(home: &Path) -> Vec<String> {
    let providers = hermes_daemon::dashboard_api_oauth::list_providers(home);
    let mut lines = vec![
        "Hermes proxy upstream adapters (sign-in presence only)".to_owned(),
        "".into(),
    ];
    for (key, display, catalog_id) in PROXY_ADAPTERS {
        match providers.iter().find(|p| p.id == *catalog_id) {
            Some(p) if p.logged_in => {
                lines.push(format!("  [{key:<8}] {display} — signed in"));
            }
            Some(_) => {
                lines.push(format!("  [{key:<8}] {display} — not logged in"));
            }
            None => {
                lines.push(format!(
                    "  [{key:<8}] {display} — not in this build's provider catalog"
                ));
            }
        }
    }
    lines.push("".into());
    lines.push(
        "`hermes proxy start` stays gated per provider until a provider-runtime task verifies inference refresh.".into(),
    );
    lines
}

// ---------------------------------------------------------------------------
// Refused-by-name families. Each runner below names the exact
// upstream verb, prints the one honest line
// (`longtail_unavailable`), exits 1, and changes nothing. The
// reasons record *why* there is no backing Rust surface, so the
// refusal stays true until the surface lands.
// ---------------------------------------------------------------------------

fn refuse(cmd: &str, verb: &str, reason: &str) -> ExitCode {
    eprintln!("{}", longtail_unavailable(cmd, verb, reason));
    ExitCode::FAILURE
}

/// Print the clap help for one head (or nested sub-head) and
/// exit with `code` (upstream bare-head behaviour: help is
/// printed and no work is performed).
fn print_head_help(path: &[&str], code: ExitCode) -> ExitCode {
    use clap::CommandFactory;
    fn find_sub<'a>(cmd: &'a mut clap::Command, path: &[&str]) -> &'a mut clap::Command {
        match path.split_first() {
            None => cmd,
            Some((seg, rest)) => {
                if cmd.find_subcommand(seg).is_none() {
                    return cmd;
                }
                let next = cmd.find_subcommand_mut(seg).expect("checked above");
                find_sub(next, rest)
            }
        }
    }
    let mut cmd = crate::Cli::command();
    let _ = find_sub(&mut cmd, path).print_help();
    println!();
    code
}

const VAULT_KEY_REASON: &str = "moving the vault key to or from the OS keychain needs an OS credential-store provider, which is not wired into this build; `hermes vault key` reports file locations and preferences over the native encrypted store";
const SECRETS_REASON: &str = "external secret-source management (Bitwarden/1Password CLI install, token validation, and sync) is not wired in this build (no Rust consumer reads `secrets.bitwarden`/`secrets.onepassword` config)";
const EGRESS_REASON: &str = "the iron-proxy egress firewall (managed binary install, CA/token minting, daemon start/stop/reload) is not ported in this build, and the URL guard reads no egress allowlist config";
const BROWSER_CLOSE_REASON: &str = "closing the browser that locks your real profile has no Rust backing surface in this build (the browser supervisor only reaps browsers Hermes itself launched; there is no real-profile detect/close surface)";
const BROWSER_EXPORT_REASON: &str = "real-profile sign-in export needs the Desktop real-profile CDP snapshot surface, which is not ported in this build (cookie values are never printed by this CLI)";
const COMPUTER_USE_REASON: &str = "cua-driver install, TCC permission grants, and the Bot Desktop screen runtime are not ported in this build (status/doctor probe the configured driver via the shared dashboard snapshot; hermes-browser speaks the CUA wire protocol to an already-running driver only)";
const PETS_REASON: &str = "the petdex gallery manifest, gallery install, and pet renderer are not ported in this build (local `pets list --installed`/`select`/`off`/`scale` only read already-installed pets under the profile `pets/` directory)";
const PLUGINS_REASON: &str = "plugin catalog/registry management is not wired in this build (provider plugins are not loaded by this build)";
const PLUGINS_TOGGLE_REASON: &str = "the interactive plugin toggle (bare `hermes plugins`) is not available in this build (interactive toggle unavailable; use a named verb such as `hermes plugins list`)";
const PLUGINS_PACK_BARE_REASON: &str =
    "usage: `hermes plugins pack {install|export|show}` — a pack sub-verb is required";
const PLUGINS_VALIDATE_DEPS_REASON: &str = "installing Python dependencies for validation is not wired in this build (manifest validation here is read-only and never executes plugin code)";
const PLUGINS_VALIDATE_CATALOG_REASON: &str =
    "catalog admission checks are not wired in this build (local manifest validation only)";

fn refusal_reason(cmd: &str, verb: &str) -> &'static str {
    match (cmd, verb) {
        ("browser", "close-profile") => BROWSER_CLOSE_REASON,
        ("browser", "export-signins") => BROWSER_EXPORT_REASON,
        ("plugins", "toggle") => PLUGINS_TOGGLE_REASON,
        ("plugins", "pack") => PLUGINS_PACK_BARE_REASON,
        ("vault", "key" | "key migrate") => VAULT_KEY_REASON,
        ("secrets", _) => SECRETS_REASON,
        ("egress", _) => EGRESS_REASON,
        (
            "computer-use",
            "install" | "permissions grant" | "screen status" | "screen start" | "screen stop"
            | "screen install",
        ) => COMPUTER_USE_REASON,
        ("pets", "list" | "install" | "show" | "remove" | "doctor") => PETS_REASON,
        ("plugins", _) => PLUGINS_REASON,
        _ => "this subcommand is not implemented in the Rust build yet",
    }
}

/// The one honest refusal line for a refused tail verb.
pub(crate) fn tails_refusal(cmd: &str, verb: &str) -> String {
    longtail_unavailable(cmd, verb, refusal_reason(cmd, verb))
}

// --- vault -----------------------------------------------------------------

/// `hermes vault` arguments.
#[derive(Args, Debug)]
pub(crate) struct VaultArgs {
    #[command(subcommand)]
    pub command: Option<VaultCommand>,
}

#[derive(Subcommand, Debug)]
pub(crate) enum VaultCommand {
    /// Save a login, card or address ahead of time
    Add {
        /// Item kind (login|payment|address)
        #[arg(long, value_parser = ["login", "payment", "address"])]
        kind: Option<String>,
    },
    /// List vault items (metadata only, never values)
    List,
    /// Remove a vault item by handle
    Rm {
        /// Item handle (see `hermes vault list`)
        handle: String,
    },
    /// Show detected password managers
    Sources {
        /// Stop using a detected manager
        #[arg(long, conflicts_with = "enable")]
        disable: Option<String>,
        /// Undo --disable
        #[arg(long)]
        enable: Option<String>,
    },
    /// Show where the local vault key is stored
    Key(VaultKeyArgs),
}

/// `hermes vault key` arguments.
#[derive(Args, Debug)]
pub(crate) struct VaultKeyArgs {
    #[command(subcommand)]
    pub command: Option<VaultKeyCommand>,
}

#[derive(Subcommand, Debug)]
pub(crate) enum VaultKeyCommand {
    /// Move the vault key to the OS keychain or back to vault.key
    Migrate {
        /// Destination for the key (keychain|file)
        #[arg(long, value_parser = ["keychain", "file"])]
        to: String,
    },
}

/// `hermes vault` at the selected profile.
pub(crate) fn run_vault(profile: &str, args: VaultArgs) -> ExitCode {
    let paths = match cli_command_paths(profile) {
        Ok(paths) => paths,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let stdin = std::io::stdin();
    let interactive = stdin.is_terminal();
    let mut input = stdin.lock();
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    run_vault_at_home(&paths.profile_home, args, &mut input, &mut out, interactive)
}

/// `hermes vault` over one profile home. Bare `hermes vault` lists
/// (upstream `vault_command` default). `key` reports the verified
/// live key location (F25); keychain moves stay named-unavailable
/// until an OS credential-store provider is wired into this build.
pub(crate) fn run_vault_at_home(
    home: &Path,
    args: VaultArgs,
    input: &mut dyn BufRead,
    out: &mut dyn Write,
    interactive: bool,
) -> ExitCode {
    match args.command {
        None | Some(VaultCommand::List) => match vault_list_lines_at_home(home) {
            Ok(lines) => {
                for line in &lines {
                    let _ = writeln!(out, "{line}");
                }
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("hermes vault list: {e}");
                ExitCode::FAILURE
            }
        },
        Some(VaultCommand::Add { kind }) => {
            vault_add_with_input(home, kind.as_deref(), input, out, interactive)
        }
        Some(VaultCommand::Rm { handle }) => match vault_remove_lines_at_home(home, &handle) {
            Ok(lines) => {
                let removed = lines.iter().any(|line| line.starts_with("Removed "));
                for line in &lines {
                    let _ = writeln!(out, "{line}");
                }
                if removed {
                    ExitCode::SUCCESS
                } else {
                    ExitCode::FAILURE
                }
            }
            Err(e) => {
                eprintln!("hermes vault rm: {e}. Nothing was changed.");
                ExitCode::FAILURE
            }
        },
        Some(VaultCommand::Sources { disable, enable }) => {
            match vault_sources_lines_at_home(home, disable.as_deref(), enable.as_deref()) {
                Ok(lines) => {
                    for line in &lines {
                        let _ = writeln!(out, "{line}");
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("hermes vault sources: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        Some(VaultCommand::Key(key)) => match key.command {
            Some(VaultKeyCommand::Migrate { to }) => {
                match vault_key_migrate_lines_at_home(home, &to) {
                    Ok(lines) => {
                        for line in &lines {
                            let _ = writeln!(out, "{line}");
                        }
                        ExitCode::SUCCESS
                    }
                    Err(e) => {
                        eprintln!("hermes vault key migrate: {e}");
                        ExitCode::FAILURE
                    }
                }
            }
            None => match vault_key_status_lines_at_home(home) {
                Ok(lines) => {
                    for line in &lines {
                        let _ = writeln!(out, "{line}");
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("hermes vault key: {e}");
                    ExitCode::FAILURE
                }
            },
        },
    }
}

/// Open the native encrypted vault for `home` after confinement,
/// honoring `vault.key_storage` (default `file`). Keychain mode is
/// named-unavailable in this CLI build: no OS credential store is
/// wired in yet, and there is never a silent key-file fallback.
fn vault_open_at_home(
    home: &Path,
) -> Result<hermes_browser::credential_vault::LocalCredentialVault, String> {
    use hermes_browser::ProfileVault;
    let confined = ProfileVault::new(home).map_err(|e| e.to_string())?;
    confined
        .assert_confined(&home.join("vault"))
        .map_err(|e| format!("vault directory is not confined to the profile: {e}"))?;
    let doc = crate::tui::read_profile_config(home).unwrap_or(Value::Null);
    let key_storage = cfg_get(&doc, &["vault", "key_storage"])
        .and_then(Value::as_str)
        .unwrap_or("file")
        .trim()
        .to_ascii_lowercase();
    match key_storage.as_str() {
        "" | "file" => {
            hermes_browser::credential_vault::LocalCredentialVault::open(home, None, "file")
                .map_err(|e| e.to_string())
        }
        "keychain" => Err(
            "vault backend unavailable: vault.key_storage is keychain but no OS keychain \
             provider is wired into this CLI build; refusing to fall back to a key file"
                .to_string(),
        ),
        other => Err(format!(
            "vault.key_storage must be \"file\" or \"keychain\" (got {other:?})"
        )),
    }
}

/// One metadata-only list line. Never carries secret values.
fn vault_meta_line(source: &str, meta: &hermes_browser::VaultItemMeta) -> String {
    let mut line = format!(
        "{}  {}  {}  {}",
        meta.handle,
        meta.kind.as_str(),
        meta.label,
        source
    );
    if let Some(identifier) = &meta.identifier {
        line.push_str(&format!("  {identifier}"));
    }
    if let Some(origin) = &meta.origin {
        line.push_str(&format!("  {origin}"));
    }
    line
}

/// External manager source state for `sources` (and its items for
/// `list`): `(name, display, status, items)`. Locked backends list
/// no items and never prompt to unlock.
struct VaultSourceState {
    name: &'static str,
    display: &'static str,
    status: String,
    items: Vec<hermes_browser::VaultItemMeta>,
}

fn vault_source_states(home: &Path) -> Vec<VaultSourceState> {
    use hermes_browser::credential_vault::{
        BitwardenConfig, BitwardenLoginBackend, CredentialVaultBackend, OnePasswordConfig,
        OnePasswordLoginBackend, OnePasswordSecrets,
    };
    let doc = crate::tui::read_profile_config(home).unwrap_or(Value::Null);
    let scope = home.display().to_string();
    let mut states = Vec::new();

    let op_config: OnePasswordConfig = cfg_get(&doc, &["vault", "onepassword"])
        .cloned()
        .and_then(|value| serde_json::from_value(value).ok())
        .unwrap_or_default();
    if op_config.enabled == Some(false) {
        states.push(VaultSourceState {
            name: "onepassword",
            display: "1Password",
            status: "disabled".to_owned(),
            items: Vec::new(),
        });
    } else if !op_config.is_enabled() {
        states.push(VaultSourceState {
            name: "onepassword",
            display: "1Password",
            status: "not detected (op CLI not found)".to_owned(),
            items: Vec::new(),
        });
    } else {
        let secrets = ProfileSecrets::load_from_process_env(home, None);
        let token_env = op_config.effective_service_account_token_env().to_owned();
        let resolved = OnePasswordSecrets {
            service_account_token: secrets
                .get(&token_env)
                .map(|value| secrecy::SecretString::new(value.to_owned().into_boxed_str())),
            connect_host: secrets.get("OP_CONNECT_HOST").map(str::to_owned),
            connect_token: secrets
                .get("OP_CONNECT_TOKEN")
                .map(|value| secrecy::SecretString::new(value.to_owned().into_boxed_str())),
        };
        let backend = OnePasswordLoginBackend::new(op_config, resolved, scope.clone());
        if !backend.is_unlocked() {
            states.push(VaultSourceState {
                name: "onepassword",
                display: "1Password",
                status: "locked".to_owned(),
                items: Vec::new(),
            });
        } else {
            match backend.list() {
                Ok(items) => {
                    let status = format!("unlocked ({} items)", items.len());
                    states.push(VaultSourceState {
                        name: "onepassword",
                        display: "1Password",
                        status,
                        items,
                    });
                }
                Err(e) => states.push(VaultSourceState {
                    name: "onepassword",
                    display: "1Password",
                    status: format!("unavailable: {e}"),
                    items: Vec::new(),
                }),
            }
        }
    }

    let bw_config: BitwardenConfig = cfg_get(&doc, &["vault", "bitwarden"])
        .cloned()
        .and_then(|value| serde_json::from_value(value).ok())
        .unwrap_or_default();
    if bw_config.enabled == Some(false) {
        states.push(VaultSourceState {
            name: "bitwarden",
            display: "Bitwarden",
            status: "disabled".to_owned(),
            items: Vec::new(),
        });
    } else if !bw_config.is_enabled() {
        states.push(VaultSourceState {
            name: "bitwarden",
            display: "Bitwarden",
            status: "not detected (bw CLI not found)".to_owned(),
            items: Vec::new(),
        });
    } else {
        let backend = BitwardenLoginBackend::new(bw_config, scope);
        if !backend.is_unlocked() {
            states.push(VaultSourceState {
                name: "bitwarden",
                display: "Bitwarden",
                status: "locked".to_owned(),
                items: Vec::new(),
            });
        } else {
            match backend.list() {
                Ok(items) => {
                    let status = format!("unlocked ({} items)", items.len());
                    states.push(VaultSourceState {
                        name: "bitwarden",
                        display: "Bitwarden",
                        status,
                        items,
                    });
                }
                Err(e) => states.push(VaultSourceState {
                    name: "bitwarden",
                    display: "Bitwarden",
                    status: format!("unavailable: {e}"),
                    items: Vec::new(),
                }),
            }
        }
    }
    states
}

/// `vault list` (and bare `vault`) lines for one profile home:
/// handle/source/kind/label/identifier/origin metadata only. A
/// store with no items anywhere prints the one empty-store line
/// (external locked state is reported by `vault sources`).
pub(crate) fn vault_list_lines_at_home(home: &Path) -> Result<Vec<String>, String> {
    use hermes_browser::CredentialVaultBackend;
    let vault = vault_open_at_home(home)?;
    let mut lines: Vec<String> = vault
        .list()
        .map_err(|e| e.to_string())?
        .iter()
        .map(|meta| vault_meta_line("local", meta))
        .collect();
    for state in vault_source_states(home) {
        for meta in &state.items {
            lines.push(vault_meta_line(state.name, meta));
        }
    }
    if lines.is_empty() {
        return Ok(vec![
            "Vault is empty. Add an item with hermes vault add.".to_owned(),
        ]);
    }
    Ok(lines)
}

/// `vault rm <handle>` lines: remove only an exact local handle.
/// Unknown (including external-manager) handles write nothing.
pub(crate) fn vault_remove_lines_at_home(home: &Path, handle: &str) -> Result<Vec<String>, String> {
    let vault = vault_open_at_home(home)?;
    match vault.remove_item(handle) {
        Ok(true) => Ok(vec![format!("Removed {handle}")]),
        Ok(false) => Ok(vec![format!("No vault item with handle {handle:?}")]),
        Err(e) => Err(e.to_string()),
    }
}

/// Effective `vault.key_storage` preference plus the raw stored
/// value (`None` when absent, for rollback). Default is `file`.
fn vault_key_storage_preference(home: &Path) -> Result<(String, Option<String>), String> {
    let doc = crate::tui::read_profile_config(home)?;
    let raw = cfg_get(&doc, &["vault", "key_storage"])
        .and_then(Value::as_str)
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty());
    match raw.as_deref() {
        None | Some("file") => Ok(("file".to_owned(), raw)),
        Some("keychain") => Ok(("keychain".to_owned(), raw)),
        Some(other) => Err(format!(
            "vault.key_storage must be \"file\" or \"keychain\" (got {other:?})"
        )),
    }
}

/// Set (or, with `None`, remove) `vault.key_storage` through the E3
/// config update path.
fn vault_patch_key_storage(home: &Path, value: Option<&str>) -> Result<(), String> {
    crate::tui::update_profile_config(home, |root| {
        fn object_mut(value: &mut Value) -> &mut serde_json::Map<String, Value> {
            if !value.is_object() {
                *value = Value::Object(serde_json::Map::new());
            }
            value.as_object_mut().expect("object ensured above")
        }
        let vault = object_mut(root)
            .entry("vault".to_string())
            .or_insert_with(|| Value::Object(serde_json::Map::new()));
        match value {
            Some(v) => {
                object_mut(vault).insert("key_storage".to_string(), Value::String(v.to_owned()));
            }
            None => {
                object_mut(vault).remove("key_storage");
            }
        }
    })
}

/// Whether `path` is present, refusing symlinks. Creates nothing.
fn vault_path_present(path: &Path) -> Result<bool, String> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => Err(format!(
            "{} is a symlink; refusing to follow it",
            path.display()
        )),
        Ok(_) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(format!("{}: {e}", path.display())),
    }
}

/// `(key file, keyref, ciphertext)` presence inside `<home>/vault`,
/// inspected without creating anything.
fn vault_key_presence(home: &Path) -> Result<(bool, bool, bool), String> {
    let dir = home.join("vault");
    if !vault_path_present(&dir)? {
        return Ok((false, false, false));
    }
    Ok((
        vault_path_present(&dir.join("vault-rs.key"))?,
        vault_path_present(&dir.join("vault-rs.keyref"))?,
        vault_path_present(&dir.join("vault-rs.json.enc"))?,
    ))
}

fn vault_confine(home: &Path) -> Result<(), String> {
    use hermes_browser::ProfileVault;
    let confined = ProfileVault::new(home).map_err(|e| e.to_string())?;
    confined
        .assert_confined(&home.join("vault"))
        .map_err(|e| format!("vault directory is not confined to the profile: {e}"))?;
    Ok(())
}

fn vault_missing_key_error(home: &Path) -> String {
    let vault_path = home.join("vault/vault-rs.json.enc");
    format!(
        "the vault key could not be found (no key file and no usable keychain entry); \
         {} was left untouched. Restore the key (copy vault-rs.key back next to it, \
         or restore the keychain entry from a keychain backup) before retrying; \
         to start over instead, delete {} (its saved items are lost).",
        vault_path.display(),
        vault_path.display()
    )
}

/// `(service, account)` from the profile-owned keyref, with the same
/// ownership check the vault applies. Creates nothing.
fn vault_keyref_label(home: &Path) -> Result<(String, String), String> {
    let dir = home.join("vault");
    let canonical = std::fs::canonicalize(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let ref_path = dir.join("vault-rs.keyref");
    let malformed = || "vault-rs.keyref does not describe a keychain entry".to_string();
    let meta = std::fs::metadata(&ref_path).map_err(|e| format!("{}: {e}", ref_path.display()))?;
    if meta.len() > 64 * 1024 {
        return Err(malformed());
    }
    let bytes = std::fs::read(&ref_path).map_err(|e| format!("{}: {e}", ref_path.display()))?;
    let value: Value = serde_json::from_slice(&bytes).map_err(|_| malformed())?;
    if value.get("storage").and_then(Value::as_str) != Some("keychain") {
        return Err(malformed());
    }
    let account = value
        .get("account")
        .and_then(Value::as_str)
        .filter(|a| !a.is_empty())
        .ok_or_else(malformed)?
        .to_string();
    let owner = value
        .get("vault_dir")
        .and_then(Value::as_str)
        .ok_or_else(malformed)?;
    if owner != canonical.display().to_string() {
        return Err(
            "the keychain entry named by vault-rs.keyref belongs to another profile \
             directory; refusing to overwrite or repoint it"
                .to_string(),
        );
    }
    let service = value
        .get("service")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or("Hermes Agent vault key")
        .to_string();
    Ok((service, account))
}

/// Status lines from a verified vault key location plus the
/// configured new-vault preference.
fn vault_key_location_lines(
    location: &hermes_browser::credential_vault::local::VaultKeyLocation,
    preference: &str,
) -> Vec<String> {
    use hermes_browser::credential_vault::local::KeyStorage;
    let mut lines = Vec::new();
    match location.storage {
        Some(KeyStorage::File) => {
            lines.push("Vault key location: file".to_owned());
            let path = location
                .path
                .as_ref()
                .map(|p| p.display().to_string())
                .unwrap_or_default();
            lines.push(format!("  Key file: {path}"));
        }
        Some(KeyStorage::Keychain) => {
            lines.push("Vault key location: keychain".to_owned());
            lines.push(format!(
                "  Keychain account: {} (service: {})",
                location.account.as_deref().unwrap_or_default(),
                location.service.as_deref().unwrap_or_default()
            ));
        }
        None => lines.push("Vault key location: none".to_owned()),
    }
    lines.push(format!(
        "Vault key storage preference: {preference} (vault.key_storage)"
    ));
    if location.pending_old_copy_removal {
        let storage_name = location.storage.map(|s| s.as_str()).unwrap_or(preference);
        lines.push(
            "  An old usable key copy also remains; its removal is pending. \
             Re-run `hermes vault key migrate --to "
                .to_owned()
                + storage_name
                + "` to retry.",
        );
    }
    lines
}

/// `vault key` status lines for one profile home (F25): the live
/// verified location plus the configured preference. Never creates
/// a key (or the vault directory). A keychain-only vault reports its
/// owned account label and that this build cannot verify it, since
/// no OS keychain provider is wired in.
pub(crate) fn vault_key_status_lines_at_home(home: &Path) -> Result<Vec<String>, String> {
    let (preference, _) = vault_key_storage_preference(home)?;
    let (has_key_file, has_ref, has_ciphertext) = vault_key_presence(home)?;
    if !has_key_file && !has_ref {
        if has_ciphertext {
            return Err(vault_missing_key_error(home));
        }
        return Ok(vec![
            "Vault key location: none".to_owned(),
            format!("Vault key storage preference: {preference} (vault.key_storage)"),
            "No vault key exists yet; checking created no key.".to_owned(),
        ]);
    }
    vault_confine(home)?;
    if has_key_file {
        let vault =
            hermes_browser::credential_vault::LocalCredentialVault::open(home, None, "file")
                .map_err(|e| e.to_string())?;
        let location = vault.key_location().map_err(|e| e.to_string())?;
        return Ok(vault_key_location_lines(&location, &preference));
    }
    let (service, account) = vault_keyref_label(home)?;
    Ok(vec![
        "Vault key location: keychain".to_owned(),
        format!("  Keychain account: {account} (service: {service})"),
        format!("Vault key storage preference: {preference} (vault.key_storage)"),
        "The keychain entry could not be verified in this build: no OS keychain \
         provider is wired in."
            .to_owned(),
    ])
}

/// `vault key migrate --to <target>` lines for one profile home
/// (F25). With no key anywhere this updates only the configured
/// preference. Real keychain moves refuse by name in this build (no
/// OS credential-store provider is wired in; never a silent key-file
/// fallback). A file migration publishes the config preference
/// first, then the vault stages/verifies/publishes/retires under its
/// lock; a failed migration restores the previous preference.
pub(crate) fn vault_key_migrate_lines_at_home(
    home: &Path,
    target: &str,
) -> Result<Vec<String>, String> {
    use hermes_browser::credential_vault::local::KeyStorage;
    let target = target.trim().to_ascii_lowercase();
    if target != "file" && target != "keychain" {
        return Err(format!(
            "vault key migration target must be \"file\" or \"keychain\" (got {target:?})"
        ));
    }
    let (_, raw_previous) = vault_key_storage_preference(home)?;
    let (has_key_file, has_ref, has_ciphertext) = vault_key_presence(home)?;
    if !has_key_file && !has_ref {
        if has_ciphertext {
            return Err(vault_missing_key_error(home));
        }
        vault_patch_key_storage(home, Some(&target))?;
        return Ok(vec![
            format!("Vault key storage preference set to {target} (vault.key_storage)."),
            "No vault key exists yet, so no key was created or moved.".to_owned(),
            "Vault key location: none".to_owned(),
        ]);
    }
    vault_confine(home)?;
    const NO_STORE: &str = "no OS keychain provider is wired into this build";
    if !has_key_file {
        return Err(format!(
            "cannot migrate the vault key: the live key is in the OS keychain and \
             {NO_STORE}; nothing was changed"
        ));
    }
    if target == "keychain" {
        let pending_note = if has_ref {
            " The existing key copies were left untouched."
        } else {
            ""
        };
        return Err(format!(
            "cannot migrate the vault key to keychain: {NO_STORE}; \
             refusing to fall back to a key file.{pending_note}"
        ));
    }
    // File destination with a live key file: publish the preference
    // before the vault retires any old copy, and restore it if the
    // migration itself fails.
    vault_patch_key_storage(home, Some("file"))?;
    let vault =
        match hermes_browser::credential_vault::LocalCredentialVault::open(home, None, "file") {
            Ok(vault) => vault,
            Err(e) => {
                let _ = vault_patch_key_storage(home, raw_previous.as_deref());
                return Err(e.to_string());
            }
        };
    match vault.migrate_key(KeyStorage::File) {
        Ok(location) => Ok(vault_key_location_lines(&location, "file")),
        Err(e) => {
            let _ = vault_patch_key_storage(home, raw_previous.as_deref());
            Err(e.to_string())
        }
    }
}

/// Patch `vault.<name>.enabled` through the E3 config update path.
fn vault_patch_source_enabled(home: &Path, name: &str, enabled: bool) -> Result<(), String> {
    crate::tui::update_profile_config(home, |root| {
        fn object_mut(value: &mut Value) -> &mut serde_json::Map<String, Value> {
            if !value.is_object() {
                *value = Value::Object(serde_json::Map::new());
            }
            value.as_object_mut().expect("object ensured above")
        }
        let vault = object_mut(root)
            .entry("vault".to_string())
            .or_insert_with(|| Value::Object(serde_json::Map::new()));
        let section = object_mut(vault)
            .entry(name.to_string())
            .or_insert_with(|| Value::Object(serde_json::Map::new()));
        object_mut(section).insert("enabled".to_string(), Value::Bool(enabled));
    })
}

/// `vault sources` lines: show each detected manager, or patch
/// `vault.<name>.enabled` for `--disable NAME` / `--enable NAME`.
pub(crate) fn vault_sources_lines_at_home(
    home: &Path,
    disable: Option<&str>,
    enable: Option<&str>,
) -> Result<Vec<String>, String> {
    let mut lines = Vec::new();
    let patch = match (disable, enable) {
        (Some(name), _) => Some((name, false)),
        (None, Some(name)) => Some((name, true)),
        (None, None) => None,
    };
    if let Some((name, enabled)) = patch {
        if !matches!(name, "onepassword" | "bitwarden") {
            return Err(format!(
                "unknown vault source {name:?} (expected onepassword or bitwarden)"
            ));
        }
        vault_patch_source_enabled(home, name, enabled)?;
        lines.push(format!(
            "{} {name}.",
            if enabled { "Enabled" } else { "Disabled" }
        ));
    }
    for state in vault_source_states(home) {
        lines.push(format!(
            "{} ({}): {}",
            state.display, state.name, state.status
        ));
        for meta in &state.items {
            lines.push(vault_meta_line(state.name, meta));
        }
    }
    Ok(lines)
}

/// Prompt for one plain (non-secret) answer. `None` is EOF/cancel.
fn vault_prompt_line(input: &mut dyn BufRead, out: &mut dyn Write, prompt: &str) -> Option<String> {
    if out.write_all(prompt.as_bytes()).is_err() {
        return None;
    }
    let _ = out.flush();
    let mut line = String::new();
    match input.read_line(&mut line) {
        Ok(0) | Err(_) => None,
        Ok(_) => Some(line.trim_end_matches(['\r', '\n']).to_owned()),
    }
}

/// Prompt for one secret answer. On a real terminal the echo is
/// off (raw-mode key reading); redirected input reads one line and
/// is never written back. `None` is EOF/cancel.
fn vault_prompt_secret(
    input: &mut dyn BufRead,
    out: &mut dyn Write,
    prompt: &str,
    interactive: bool,
) -> Option<String> {
    if interactive {
        // Real terminal only (the runner passes interactive solely
        // for a terminal stdin): read keys with echo off.
        use crossterm::event::{Event, KeyCode, KeyEventKind, KeyModifiers};
        let mut err = std::io::stderr();
        if err.write_all(prompt.as_bytes()).is_err() || err.flush().is_err() {
            return None;
        }
        if crossterm::terminal::enable_raw_mode().is_err() {
            return None;
        }
        let mut typed = String::new();
        let mut result = None;
        loop {
            match crossterm::event::read() {
                Ok(Event::Key(key)) => {
                    if key.kind == KeyEventKind::Release {
                        continue;
                    }
                    let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
                    match key.code {
                        KeyCode::Enter => {
                            result = Some(std::mem::take(&mut typed));
                            break;
                        }
                        KeyCode::Esc => break,
                        KeyCode::Char('c' | 'd') if ctrl => break,
                        KeyCode::Char('j' | 'm') if ctrl => {
                            result = Some(std::mem::take(&mut typed));
                            break;
                        }
                        KeyCode::Char('u') if ctrl => typed.clear(),
                        KeyCode::Backspace => {
                            typed.pop();
                        }
                        KeyCode::Char(c) if !ctrl && !key.modifiers.contains(KeyModifiers::ALT) => {
                            typed.push(c);
                        }
                        _ => {}
                    }
                }
                Ok(Event::Paste(text)) => typed.push_str(&text),
                Ok(_) => {}
                Err(_) => break,
            }
        }
        let _ = crossterm::terminal::disable_raw_mode();
        let _ = writeln!(err);
        return result;
    }
    let _ = out.flush();
    if out.write_all(prompt.as_bytes()).is_err() {
        return None;
    }
    let _ = out.flush();
    let mut line = String::new();
    match input.read_line(&mut line) {
        Ok(0) | Err(_) => None,
        Ok(_) => Some(line.trim_end_matches(['\r', '\n']).to_owned()),
    }
}

/// `vault add` over injected streams. All answers are collected
/// before the vault is opened, so cancel/EOF writes nothing.
/// Secret answers are never printed back.
fn vault_add_with_input(
    home: &Path,
    kind: Option<&str>,
    input: &mut dyn BufRead,
    out: &mut dyn Write,
    interactive: bool,
) -> ExitCode {
    use hermes_browser::VaultKind;
    use std::collections::BTreeMap;
    let cancelled = |out: &mut dyn Write| {
        let _ = writeln!(out, "Cancelled. Nothing was saved.");
        ExitCode::FAILURE
    };
    let kind = match kind {
        Some(raw) => raw.trim().to_ascii_lowercase(),
        None => {
            let answer =
                match vault_prompt_line(input, out, "Kind (login/payment/address) [login]: ") {
                    Some(answer) => answer,
                    None => return cancelled(out),
                };
            let answer = answer.trim().to_ascii_lowercase();
            if answer.is_empty() {
                "login".to_owned()
            } else {
                answer
            }
        }
    };
    let parsed = match kind.as_str() {
        "login" => VaultKind::Login,
        "payment" => VaultKind::Payment,
        "address" => VaultKind::Address,
        _ => {
            let _ = writeln!(
                out,
                "hermes vault add: kind must be login, payment, or address. Nothing was changed."
            );
            return ExitCode::FAILURE;
        }
    };
    let label = match vault_prompt_line(input, out, "Label: ") {
        Some(value) => value,
        None => return cancelled(out),
    };
    let origin_answer = match vault_prompt_line(
        input,
        out,
        if parsed == VaultKind::Login {
            "Origin (site URL): "
        } else {
            "Origin (blank for none): "
        },
    ) {
        Some(value) => value,
        None => return cancelled(out),
    };
    let origin = (!origin_answer.trim().is_empty()).then_some(origin_answer.as_str());
    let mut fields: BTreeMap<String, String> = BTreeMap::new();
    let mut identifier: Option<String> = None;
    match parsed {
        VaultKind::Login => {
            let value = match vault_prompt_line(input, out, "Identifier: ") {
                Some(value) => value,
                None => return cancelled(out),
            };
            identifier = Some(value);
            let password = match vault_prompt_secret(input, out, "Password: ", interactive) {
                Some(value) => value,
                None => return cancelled(out),
            };
            fields.insert("password".to_string(), password);
            let otp = match vault_prompt_secret(
                input,
                out,
                "Authenticator secret (blank to skip): ",
                interactive,
            ) {
                Some(value) => value,
                None => return cancelled(out),
            };
            if !otp.trim().is_empty() {
                fields.insert("otp_secret".to_string(), otp);
            }
        }
        VaultKind::Payment => {
            for field in hermes_browser::credential_vault::PAYMENT_FIELDS {
                let value =
                    match vault_prompt_secret(input, out, &format!("{field}: "), interactive) {
                        Some(value) => value,
                        None => return cancelled(out),
                    };
                if !value.trim().is_empty() {
                    fields.insert(field.to_string(), value);
                }
            }
        }
        VaultKind::Address => {
            for field in hermes_browser::credential_vault::ADDRESS_FIELDS {
                let value =
                    match vault_prompt_secret(input, out, &format!("{field}: "), interactive) {
                        Some(value) => value,
                        None => return cancelled(out),
                    };
                if !value.trim().is_empty() {
                    fields.insert(field.to_string(), value);
                }
            }
        }
    }
    let vault = match vault_open_at_home(home) {
        Ok(vault) => vault,
        Err(e) => {
            let _ = writeln!(out, "hermes vault add: {e}. Nothing was changed.");
            return ExitCode::FAILURE;
        }
    };
    match vault.add_item(parsed, &label, origin, identifier.as_deref(), fields) {
        Ok(meta) => {
            let _ = writeln!(
                out,
                "Added {} item {}: {}",
                meta.kind.as_str(),
                meta.handle,
                meta.label
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            let _ = writeln!(out, "hermes vault add: {e}. Nothing was changed.");
            ExitCode::FAILURE
        }
    }
}

// --- secrets (bitwarden / onepassword) -------------------------------------

/// `hermes secrets` arguments (all refused; see module docs).
#[derive(Args, Debug)]
pub(crate) struct SecretsArgs {
    #[command(subcommand)]
    pub command: Option<SecretsCommand>,
}

#[derive(Subcommand, Debug)]
pub(crate) enum SecretsCommand {
    /// Bitwarden Secrets Manager integration
    #[command(visible_alias = "bw")]
    Bitwarden(BitwardenArgs),
    /// 1Password (op:// references) integration
    // Explicit canonical name (Hexe #7 tails-C): clap would
    // otherwise derive `oneword` from the variant name, while
    // the subverb prescan (and upstream) spell it `onepassword`.
    #[command(name = "onepassword", visible_aliases = ["op", "1password"])]
    Oneword(OnewordArgs),
}

/// `hermes secrets bitwarden` arguments.
#[derive(Args, Debug)]
pub(crate) struct BitwardenArgs {
    #[command(subcommand)]
    pub command: Option<BitwardenCommand>,
}

#[derive(Subcommand, Debug)]
pub(crate) enum BitwardenCommand {
    /// Interactive wizard: install bws, store access token, pick project
    Setup {
        /// Pre-select a project UUID instead of prompting
        #[arg(long)]
        project_id: Option<String>,
        /// Provide the access token non-interactively
        #[arg(long)]
        access_token: Option<String>,
        /// Bitwarden region / self-hosted endpoint
        #[arg(long)]
        server_url: Option<String>,
    },
    /// Show config + binary + token validation status
    Status,
    /// Rotate the access token
    Token {
        /// Provide the new token non-interactively
        #[arg(long)]
        access_token: Option<String>,
        /// Store without probing Bitwarden first
        #[arg(long)]
        no_verify: bool,
    },
    /// Fetch secrets now and report what changed
    Sync {
        /// Actually export the secrets into the current shell's env
        #[arg(long)]
        apply: bool,
    },
    /// Turn off the Bitwarden integration
    Disable,
    /// Install the PM-pinned bws binary
    Install {
        /// Verify and repair the managed copy
        #[arg(long)]
        force: bool,
    },
}

/// `hermes secrets onepassword` arguments.
#[derive(Args, Debug)]
pub(crate) struct OnewordArgs {
    #[command(subcommand)]
    pub command: Option<OnewordCommand>,
}

#[derive(Subcommand, Debug)]
pub(crate) enum OnewordCommand {
    /// Verify the op CLI, set account / token env var, and enable
    Setup {
        /// 1Password account shorthand or sign-in address
        #[arg(long)]
        account: Option<String>,
        /// Env var holding a service-account token
        #[arg(long)]
        token_env: Option<String>,
        /// Service-account token to store non-interactively
        #[arg(long)]
        token: Option<String>,
        /// Absolute path to the op binary
        #[arg(long)]
        binary_path: Option<String>,
    },
    /// Show config + op binary + references
    Status,
    /// Rotate the service-account token
    Token {
        /// Provide the new token non-interactively
        #[arg(long)]
        token: Option<String>,
        /// Store without probing 1Password first
        #[arg(long)]
        no_verify: bool,
    },
    /// Map an env var to an op:// reference
    Set {
        /// Environment variable name, e.g. OPENAI_API_KEY
        env_var: String,
        /// 1Password reference, e.g. op://Private/OpenAI/api key
        reference: String,
    },
    /// Remove an env-var → reference mapping
    Remove {
        /// Environment variable name to unmap
        env_var: String,
    },
    /// Resolve references now and report what changed
    Sync {
        /// Actually export resolved values into the current shell
        #[arg(long)]
        apply: bool,
    },
    /// Turn off the 1Password integration
    Disable,
}

/// Default env var holding the 1Password service-account token
/// (upstream `_DEFAULT_TOKEN_ENV`).
const OP_TOKEN_ENV_DEFAULT: &str = "OP_SERVICE_ACCOUNT_TOKEN";
/// Launch-only keys, matched case-insensitively (upstream
/// `LAUNCH_ONLY_ENV_KEYS`): mapping one would never apply, so
/// `set` refuses instead of storing a dead binding.
const OP_LAUNCH_ONLY_KEYS: [&str; 4] = [
    "HERMES_MANAGED_DIR",
    "HERMES_HOME",
    "GATEWAY_STATUS_REPORT_URL",
    "HERMES_INSTALL_STATE_DIR",
];

/// Strict shell-style env name (upstream `is_valid_env_name`).
fn is_valid_env_name(name: &str) -> bool {
    let mut chars = name.chars();
    match chars.next() {
        Some(c) if c.is_ascii_alphabetic() || c == '_' => {}
        _ => return false,
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Launch-only in any letter case (upstream
/// `is_launch_only_env_key`).
fn is_launch_only_env_key(name: &str) -> bool {
    let upper = name.to_ascii_uppercase();
    OP_LAUNCH_ONLY_KEYS.contains(&upper.as_str())
}

/// Validate an `op://` reference the way the backend does
/// (upstream `_validate_references`): a string starting with the
/// prefix, stored stripped. A bare prefix with no remainder is not
/// a grammatical reference and refuses.
fn validate_op_reference(reference: &str) -> Result<String, String> {
    let stripped = reference.trim();
    if stripped.len() > "op://".len() && stripped.starts_with("op://") {
        Ok(stripped.to_owned())
    } else {
        Err("is not an op:// secret reference".to_owned())
    }
}

/// Flatten control characters out of a reference for terminal
/// display. Stored values stay byte-exact; only the echo is
/// scrubbed, so a hostile mapping cannot inject escape sequences.
fn display_op_reference(reference: &str) -> String {
    reference
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// `secrets.onepassword` for writing, creating the chain. A
/// non-object section or mapping refuses instead of clobbering:
/// Python overwrites a non-dict `env`, but silent data loss is not
/// an option for a secrets-adjacent edit.
fn oneword_section_mut<'a>(
    root: &'a mut Value,
    create: bool,
) -> Result<&'a mut serde_json::Map<String, Value>, String> {
    if root.get("secrets").is_some() && !root["secrets"].is_object() {
        return Err("secrets is not a mapping; refusing to edit it".to_owned());
    }
    if root.get("secrets").is_none() {
        if !create {
            return Err("no 1Password section; nothing to edit".to_owned());
        }
        root["secrets"] = Value::Object(Default::default());
    }
    let secrets = root["secrets"].as_object_mut().expect("checked object");
    if secrets.get("onepassword").is_some() && !secrets["onepassword"].is_object() {
        return Err("secrets.onepassword is not a mapping; refusing to edit it".to_owned());
    }
    if secrets.get("onepassword").is_none() {
        if !create {
            return Err("no 1Password section; nothing to edit".to_owned());
        }
        secrets.insert("onepassword".to_owned(), Value::Object(Default::default()));
    }
    Ok(secrets["onepassword"]
        .as_object_mut()
        .expect("checked object"))
}

/// Map an env var to an `op://` reference. Edits only the mapping
/// (under the E3 managed lock), prints the variable with the
/// integration status, and never resolves or prints a value.
fn oneword_set_lines(home: &Path, env_var: &str, reference: &str) -> Result<Vec<String>, String> {
    if !is_valid_env_name(env_var) {
        return Err(format!("Skipping {env_var:?}: not a valid env-var name"));
    }
    let stripped = validate_op_reference(reference)
        .map_err(|detail| format!("Skipping {env_var:?}: {reference:?} {detail}"))?;
    let token_env = crate::tui::read_profile_config(home)
        .ok()
        .and_then(|cfg| {
            cfg["secrets"]["onepassword"]["service_account_token_env"]
                .as_str()
                .map(str::to_owned)
        })
        .unwrap_or_else(|| OP_TOKEN_ENV_DEFAULT.to_owned());
    if env_var == token_env {
        return Err(format!(
            "{env_var} holds the 1Password service-account token and cannot map to a reference"
        ));
    }
    if is_launch_only_env_key(env_var) {
        return Err(format!(
            "{env_var} is reserved for launch and cannot map to a reference"
        ));
    }
    let publish = crate::tui::try_update_profile_config(home, |root| {
        let section = oneword_section_mut(root, true)?;
        if section.get("env").is_some() && !section["env"].is_object() {
            return Err("secrets.onepassword.env is not a mapping; refusing to edit it".to_owned());
        }
        if section.get("env").is_none() {
            section.insert("env".to_owned(), Value::Object(Default::default()));
        }
        section["env"]
            .as_object_mut()
            .expect("checked object")
            .insert(env_var.to_owned(), Value::String(stripped.clone()));
        Ok(crate::tui::ConfigEdit::Write(()))
    });
    publish.map_err(|e| format!("cannot save the mapping: {e}"))?;
    let enabled = crate::tui::read_profile_config(home)
        .ok()
        .and_then(|cfg| cfg["secrets"]["onepassword"]["enabled"].as_bool())
        .unwrap_or(false);
    let mut lines = vec![format!(
        "✓ mapped {env_var} → {}",
        display_op_reference(&stripped)
    )];
    if enabled {
        lines.push("  Integration: enabled".to_owned());
    } else {
        lines.push(
            "  Integration: disabled — run hermes secrets onepassword setup to turn it on."
                .to_owned(),
        );
    }
    Ok(lines)
}

/// Remove an env-var mapping. Missing mappings (or a missing
/// section) report without writing anything.
fn oneword_remove_lines(home: &Path, env_var: &str) -> Result<Vec<String>, String> {
    let publish = crate::tui::try_update_profile_config(home, |root| {
        let section = oneword_section_mut(root, false)?;
        let env = section.get("env").and_then(Value::as_object);
        if env.is_none_or(|map| !map.contains_key(env_var)) {
            return Err(format!("{env_var} is not mapped."));
        }
        section["env"]
            .as_object_mut()
            .expect("checked object")
            .remove(env_var);
        Ok(crate::tui::ConfigEdit::Write(()))
    });
    match publish {
        Err(e) if e.ends_with("is not mapped.") || e.ends_with("nothing to edit") => {
            if e.ends_with("nothing to edit") {
                return Err(format!("{env_var} is not mapped."));
            }
            return Err(e);
        }
        Err(e) => return Err(format!("cannot save the mapping: {e}")),
        Ok(()) => {}
    }
    Ok(vec![format!("✓ removed mapping for {env_var}")])
}

/// Disable the integration, retaining every reference definition
/// (upstream `disable_secret_source`).
fn oneword_disable_lines(home: &Path) -> Result<Vec<String>, String> {
    let publish = crate::tui::try_update_profile_config(home, |root| {
        let section = oneword_section_mut(root, true)?;
        section.insert("enabled".to_owned(), Value::Bool(false));
        Ok(crate::tui::ConfigEdit::Write(()))
    });
    publish.map_err(|e| format!("cannot save the mapping: {e}"))?;
    Ok(vec![
        "Disabled.  1Password references will NOT be resolved on the next Hermes invocation."
            .to_owned(),
        "  Your reference mappings are left in config.yaml — remove them with hermes secrets \
         onepassword remove ENV_VAR if you no longer need them."
            .to_owned(),
    ])
}

/// `hermes secrets` — the 1Password reference verbs edit local
/// config; every other verb refuses by name until its secret source
/// retrieves values. Bare `hermes secrets` prints help and exits 0
/// upstream.
pub(crate) fn run_secrets(profile: &str, args: SecretsArgs) -> ExitCode {
    let local = matches!(
        &args.command,
        Some(SecretsCommand::Oneword(inner))
            if matches!(
                &inner.command,
                Some(OnewordCommand::Set { .. })
                    | Some(OnewordCommand::Remove { .. })
                    | Some(OnewordCommand::Disable)
            )
    );
    if !local {
        return match secrets_verb(&args) {
            Some(verb) => refuse("secrets", &verb, SECRETS_REASON),
            None => print_head_help(&["secrets"], ExitCode::SUCCESS),
        };
    }
    let paths = match cli_command_paths(profile) {
        Ok(paths) => paths,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    run_secrets_at_home(&paths.profile_home, args)
}

/// `hermes secrets` over one profile home.
fn run_secrets_at_home(home: &Path, args: SecretsArgs) -> ExitCode {
    let print = |result: Result<Vec<String>, String>| match result {
        Ok(lines) => {
            for line in &lines {
                println!("{line}");
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("✗ {e}");
            ExitCode::FAILURE
        }
    };
    match &args.command {
        Some(SecretsCommand::Oneword(inner)) => match &inner.command {
            Some(OnewordCommand::Set { env_var, reference }) => {
                print(oneword_set_lines(home, env_var, reference))
            }
            Some(OnewordCommand::Remove { env_var }) => print(oneword_remove_lines(home, env_var)),
            Some(OnewordCommand::Disable) => print(oneword_disable_lines(home)),
            _ => match secrets_verb(&args) {
                Some(verb) => refuse("secrets", &verb, SECRETS_REASON),
                None => print_head_help(&["secrets"], ExitCode::SUCCESS),
            },
        },
        _ => match secrets_verb(&args) {
            Some(verb) => refuse("secrets", &verb, SECRETS_REASON),
            None => print_head_help(&["secrets"], ExitCode::SUCCESS),
        },
    }
}

fn secrets_verb(args: &SecretsArgs) -> Option<String> {
    let (family, verb) = match &args.command {
        Some(SecretsCommand::Bitwarden(inner)) => (
            "bitwarden",
            match &inner.command {
                Some(BitwardenCommand::Setup { .. }) => "setup",
                Some(BitwardenCommand::Status) => "status",
                Some(BitwardenCommand::Token { .. }) => "token",
                Some(BitwardenCommand::Sync { .. }) => "sync",
                Some(BitwardenCommand::Disable) => "disable",
                Some(BitwardenCommand::Install { .. }) => "install",
                None => return Some("bitwarden".to_owned()),
            },
        ),
        Some(SecretsCommand::Oneword(inner)) => (
            "onepassword",
            match &inner.command {
                Some(OnewordCommand::Setup { .. }) => "setup",
                Some(OnewordCommand::Status) => "status",
                Some(OnewordCommand::Token { .. }) => "token",
                Some(OnewordCommand::Set { .. }) => "set",
                Some(OnewordCommand::Remove { .. }) => "remove",
                Some(OnewordCommand::Sync { .. }) => "sync",
                Some(OnewordCommand::Disable) => "disable",
                None => return Some("onepassword".to_owned()),
            },
        ),
        None => return None,
    };
    Some(format!("{family} {verb}"))
}

// --- egress ----------------------------------------------------------------

/// `hermes egress` arguments (all refused; see module docs).
#[derive(Args, Debug)]
pub(crate) struct EgressArgs {
    #[command(subcommand)]
    pub command: Option<EgressCommand>,
}

#[derive(Subcommand, Debug)]
pub(crate) enum EgressCommand {
    /// Install the PM-pinned iron-proxy binary
    Install {
        /// Verify and repair the managed copy
        #[arg(long)]
        force: bool,
    },
    /// Interactive wizard: install + CA + mint tokens + write config
    Setup {
        /// Override the tunnel port
        #[arg(long, value_parser = clap::value_parser!(u16).range(1..=65534))]
        tunnel_port: Option<u16>,
        /// Treat secrets as managed by Bitwarden
        #[arg(long)]
        from_bitwarden: bool,
        /// Switch credential_source back to env on re-setup
        #[arg(long)]
        no_bitwarden: bool,
        /// Mint fresh proxy tokens for every provider
        #[arg(long)]
        rotate_tokens: bool,
        /// If a daemon is already running, restart it afterwards
        #[arg(long, conflicts_with = "no_restart")]
        restart: bool,
        /// Do not restart a running daemon after setup
        #[arg(long)]
        no_restart: bool,
    },
    /// Start the managed iron-proxy
    Start,
    /// Stop the managed iron-proxy
    Stop,
    /// Restart the managed iron-proxy
    Restart,
    /// Hot-reload the running daemon's ruleset from proxy.yaml
    Reload,
    /// Show proxy state and mappings
    Status {
        /// Print the proxy tokens in full
        #[arg(long)]
        show_tokens: bool,
    },
    /// Turn off the proxy integration
    Disable,
    /// Print the generated proxy.yaml path
    Config,
}

/// `hermes egress` — refused by name (no iron-proxy in this build).
/// Bare `hermes egress` prints help and exits 0 upstream.
pub(crate) fn run_egress(_profile: &str, args: EgressArgs) -> ExitCode {
    match egress_verb(&args) {
        Some(verb) => refuse("egress", verb, EGRESS_REASON),
        None => print_head_help(&["egress"], ExitCode::SUCCESS),
    }
}

fn egress_verb(args: &EgressArgs) -> Option<&'static str> {
    match &args.command {
        Some(EgressCommand::Install { .. }) => Some("install"),
        Some(EgressCommand::Setup { .. }) => Some("setup"),
        Some(EgressCommand::Start) => Some("start"),
        Some(EgressCommand::Stop) => Some("stop"),
        Some(EgressCommand::Restart) => Some("restart"),
        Some(EgressCommand::Reload) => Some("reload"),
        Some(EgressCommand::Status { .. }) => Some("status"),
        Some(EgressCommand::Disable) => Some("disable"),
        Some(EgressCommand::Config) => Some("config"),
        None => None,
    }
}

// --- browser ---------------------------------------------------------------

/// `hermes browser` arguments (all refused; see module docs).
#[derive(Args, Debug)]
pub(crate) struct BrowserArgs {
    #[command(subcommand)]
    pub command: Option<BrowserCommand>,
}

#[derive(Subcommand, Debug)]
pub(crate) enum BrowserCommand {
    /// Close the browser locking your real profile (destructive)
    CloseProfile {
        /// Override detected default browser (chrome/edge/brave/...)
        #[arg(long)]
        browser: Option<String>,
    },
    /// Export real-profile sign-ins for the Desktop app (hidden upstream)
    ExportSignins {
        /// Emit the export payload as JSON
        #[arg(long)]
        json: bool,
    },
}

/// `hermes browser` — refused by name (no real-profile surface).
pub(crate) fn run_browser(_profile: &str, args: BrowserArgs) -> ExitCode {
    match &args.command {
        Some(BrowserCommand::CloseProfile { .. }) => {
            refuse("browser", "close-profile", BROWSER_CLOSE_REASON)
        }
        Some(BrowserCommand::ExportSignins { .. }) => {
            refuse("browser", "export-signins", BROWSER_EXPORT_REASON)
        }
        // Bare `hermes browser` prints help and exits 2 upstream.
        None => print_head_help(&["browser"], ExitCode::from(2)),
    }
}

// --- connectors --------------------------------------------------------------

/// `hermes connectors` arguments (upstream `connectors_cmd.py`).
#[derive(Args, Debug)]
pub(crate) struct ConnectorsArgs {
    #[command(subcommand)]
    pub command: Option<ConnectorsCommand>,
}

#[derive(Subcommand, Debug)]
pub(crate) enum ConnectorsCommand {
    /// Show every connector and whether it is connected
    #[command(visible_alias = "ls")]
    List,
    /// Show connected accounts
    Accounts {
        /// Only show accounts of this app
        app: Option<String>,
        /// Also show retired accounts
        #[arg(long)]
        all: bool,
    },
    /// Connect an app account in your browser
    Connect {
        /// App to connect, for example gmail
        app: String,
        /// Name for a new account
        #[arg(long)]
        alias: Option<String>,
        /// Repair an account that stopped working
        #[arg(long)]
        reconnect: bool,
        /// With --reconnect, sign in again even if connected
        #[arg(long)]
        force: bool,
    },
    /// Rename an account
    Rename {
        /// App the account belongs to
        app: String,
        /// Current name or label of the account
        name: String,
        /// New name for the account
        #[arg(long)]
        to: String,
    },
    /// Remove an account
    Disconnect {
        /// App the account belongs to
        app: String,
        /// Name or label of the account to remove
        #[arg(long)]
        alias: Option<String>,
        /// Skip the confirmation prompt
        #[arg(short = 'y', long)]
        yes: bool,
    },
}

/// `hermes connectors` — list and manage hosted connector
/// accounts (upstream `connectors_cmd.py`). Bare `hermes
/// connectors` defaults to list.
pub(crate) fn run_connectors(profile: &str, args: ConnectorsArgs) -> ExitCode {
    let paths = match cli_command_paths(profile) {
        Ok(paths) => paths,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let stdin = std::io::stdin();
    let mut input = stdin.lock();
    let tty = std::io::stdin().is_terminal();
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    let stderr = std::io::stderr();
    let mut err = stderr.lock();
    run_connectors_at_home(
        &paths.profile_home,
        &args,
        &mut input,
        tty,
        &mut out,
        &mut err,
    )
}

/// Sign-in pointer for connector auth failures. Upstream says
/// `hermes auth upgrade`; that verb is refused in this build,
/// and `hermes portal` is the working sign-in.
const CONNECTORS_SIGN_IN: &str = "Run `hermes portal` to sign in.";

/// Link wait cadence and budget (upstream `_POLL_SECONDS`
/// and `OPERATION_DEADLINE_SECONDS`).
const CONNECTORS_POLL_SECS: u64 = 2;
const CONNECTORS_DEADLINE_SECS: u64 = 600;

/// `hermes connectors` over injected streams: build the Portal
/// and gateway clients for `home` and dispatch. Discovery
/// (`list`) stays guest-tolerant via the public catalog; every
/// account verb needs a sign-in.
fn run_connectors_at_home<R: BufRead, W1: Write, W2: Write>(
    home: &Path,
    args: &ConnectorsArgs,
    input: &mut R,
    tty: bool,
    out: &mut W1,
    err: &mut W2,
) -> ExitCode {
    let cred = crate::portal_accounts::nous_credential_at(home);
    let base = cred.as_ref().map_or_else(
        || crate::portal_accounts::DEFAULT_PORTAL_BASE_URL.to_owned(),
        |cred| cred.portal_base_url.clone(),
    );
    let runtime = match tokio::runtime::Runtime::new() {
        Ok(runtime) => runtime,
        Err(e) => {
            let _ = writeln!(err, "hermes connectors: cannot start runtime: {e}");
            return ExitCode::FAILURE;
        }
    };
    match &args.command {
        None | Some(ConnectorsCommand::List) => match cred {
            Some(cred) => {
                let portal = match PortalClient::new(&cred.portal_base_url, &cred.access_token) {
                    Ok(portal) => portal,
                    Err(e) => {
                        let _ = writeln!(err, "{e}");
                        return ExitCode::FAILURE;
                    }
                };
                runtime.block_on(connectors_list_async(&portal, out, err))
            }
            None => {
                let portal = match PortalClient::new_unauthenticated(&base) {
                    Ok(portal) => portal,
                    Err(e) => {
                        let _ = writeln!(err, "{e}");
                        return ExitCode::FAILURE;
                    }
                };
                runtime.block_on(connectors_list_public_async(&portal, out, err))
            }
        },
        Some(ConnectorsCommand::Accounts { app, all }) => {
            let Some(cred) = cred else {
                let _ = writeln!(err, "{CONNECTORS_SIGN_IN}");
                return ExitCode::FAILURE;
            };
            let portal = match PortalClient::new(&cred.portal_base_url, &cred.access_token) {
                Ok(portal) => portal,
                Err(e) => {
                    let _ = writeln!(err, "{e}");
                    return ExitCode::FAILURE;
                }
            };
            runtime.block_on(connectors_accounts_async(
                &portal,
                app.as_deref(),
                *all,
                out,
                err,
            ))
        }
        Some(ConnectorsCommand::Rename { app, name, to }) => {
            let Some(cred) = cred else {
                let _ = writeln!(err, "{CONNECTORS_SIGN_IN}");
                return ExitCode::FAILURE;
            };
            let portal = match PortalClient::new(&cred.portal_base_url, &cred.access_token) {
                Ok(portal) => portal,
                Err(e) => {
                    let _ = writeln!(err, "{e}");
                    return ExitCode::FAILURE;
                }
            };
            runtime.block_on(connectors_rename_async(&portal, app, name, to, out, err))
        }
        Some(ConnectorsCommand::Disconnect { app, alias, yes }) => {
            let Some(cred) = cred else {
                let _ = writeln!(err, "{CONNECTORS_SIGN_IN}");
                return ExitCode::FAILURE;
            };
            let portal = match PortalClient::new(&cred.portal_base_url, &cred.access_token) {
                Ok(portal) => portal,
                Err(e) => {
                    let _ = writeln!(err, "{e}");
                    return ExitCode::FAILURE;
                }
            };
            runtime.block_on(connectors_disconnect_async(
                &portal,
                app,
                alias.as_deref(),
                *yes,
                input,
                tty,
                out,
                err,
            ))
        }
        Some(ConnectorsCommand::Connect {
            app,
            alias,
            reconnect,
            force,
        }) => {
            // Signed-out users cannot mint the guest identity
            // upstream creates (the anon-auth mint is not
            // ported), so connect needs a sign-in; discovery
            // stays guest-tolerant via the public catalog.
            let Some(cred) = cred else {
                let _ = writeln!(err, "{CONNECTORS_SIGN_IN}");
                return ExitCode::FAILURE;
            };
            let portal = match PortalClient::new(&cred.portal_base_url, &cred.access_token) {
                Ok(portal) => portal,
                Err(e) => {
                    let _ = writeln!(err, "{e}");
                    return ExitCode::FAILURE;
                }
            };
            let origin = match crate::portal_accounts::connector_gateway_origin() {
                Ok(origin) => origin,
                Err(e) => {
                    let _ = writeln!(err, "{e}");
                    return ExitCode::FAILURE;
                }
            };
            let gateway = match ConnectorGatewayClient::new(&origin, &cred.access_token) {
                Ok(gateway) => gateway,
                Err(e) => {
                    let _ = writeln!(err, "{e}");
                    return ExitCode::FAILURE;
                }
            };
            let cancel = std::sync::Arc::new(tokio::sync::Notify::new());
            let watcher = cancel.clone();
            runtime.spawn(async move {
                let _ = tokio::signal::ctrl_c().await;
                watcher.notify_one();
            });
            let deadline = Instant::now() + Duration::from_secs(CONNECTORS_DEADLINE_SECS);
            runtime.block_on(connectors_connect_async(
                &gateway,
                &portal,
                app,
                alias.as_deref(),
                *reconnect,
                *force,
                &cancel,
                deadline,
                Duration::from_secs(CONNECTORS_POLL_SECS),
                out,
                err,
            ))
        }
    }
}

/// Validate an account alias (upstream `ALIAS_PATTERN`):
/// 1–32 lowercase letters, digits, or hyphens, starting with
/// a letter or digit.
fn valid_connector_alias(alias: &str) -> Result<&str, String> {
    let bytes = alias.as_bytes();
    let valid = (1..=32).contains(&bytes.len())
        && (bytes[0].is_ascii_lowercase() || bytes[0].is_ascii_digit())
        && bytes[1..]
            .iter()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'-');
    if valid {
        Ok(alias)
    } else {
        Err(format!(
            "Invalid name {alias:?}. Use 1 to 32 lowercase letters, digits or hyphens, starting with a letter or digit."
        ))
    }
}

/// Display title for a connector slug (upstream `app_title`).
fn connector_app_title(slug: &str) -> String {
    let key = slug.trim().to_ascii_lowercase();
    let known = match key.as_str() {
        "discord" => Some("Discord"),
        "figma" => Some("Figma"),
        "github" => Some("GitHub"),
        "gmail" => Some("Gmail"),
        "googlecalendar" => Some("Google Calendar"),
        "googledocs" => Some("Google Docs"),
        "googledrive" => Some("Google Drive"),
        "jira" => Some("Jira"),
        "linear" => Some("Linear"),
        "notion" => Some("Notion"),
        "outlook" => Some("Outlook"),
        "slack" => Some("Slack"),
        "stripe_mcp" => Some("Stripe"),
        "todoist" => Some("Todoist"),
        _ => None,
    };
    if let Some(known) = known {
        return known.to_owned();
    }
    let words: Vec<String> = key
        .replace(['-', '_'], " ")
        .split_whitespace()
        .map(|word| {
            let mut chars = word.chars();
            match chars.next() {
                Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
                None => String::new(),
            }
        })
        .collect();
    if words.is_empty() {
        key
    } else {
        words.join(" ")
    }
}

/// Naming precedence for display (upstream `_account_name`):
/// alias, else label, else the opaque ID.
fn connector_account_name(row: &ConnectorAccountRow) -> &str {
    row.alias
        .as_deref()
        .filter(|s| !s.is_empty())
        .or(if row.label.is_empty() {
            None
        } else {
            Some(row.label.as_str())
        })
        .unwrap_or(row.connection_id.as_str())
}

/// `alias`, or `"{label or id} (unnamed)"` (upstream
/// `_display_name`).
fn connector_display_name(row: &ConnectorAccountRow) -> String {
    if let Some(alias) = row.alias.as_deref().filter(|s| !s.is_empty()) {
        alias.to_owned()
    } else {
        let fallback = if row.label.is_empty() {
            row.connection_id.as_str()
        } else {
            row.label.as_str()
        };
        format!("{fallback} (unnamed)")
    }
}

/// One-per-line name hint over inventory order (upstream
/// `_names_hint`).
fn connector_names_hint(app: &str, rows: &[&ConnectorAccountRow]) -> String {
    rows.iter()
        .filter(|row| row.connector == app)
        .map(|row| format!("  {}", connector_account_name(row)))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Match one account by exact alias, else an unnamed exact
/// label (upstream `_match_named`). A named account's label
/// never matches. `what` is `rename` or `remove` (the absence
/// noun follows it).
fn match_connector_account<'a>(
    app: &str,
    rows: &[&'a ConnectorAccountRow],
    name: &str,
    what: &str,
) -> Result<&'a ConnectorAccountRow, String> {
    let mut by_alias: Option<&'a ConnectorAccountRow> = None;
    let mut alias_hits = 0;
    let mut by_label: Option<&'a ConnectorAccountRow> = None;
    let mut label_hits = 0;
    for row in rows.iter().filter(|row| row.connector == app).copied() {
        if row.alias.as_deref() == Some(name) {
            alias_hits += 1;
            by_alias = Some(row);
        } else if row.alias.is_none() && row.label == name {
            label_hits += 1;
            by_label = Some(row);
        }
    }
    if alias_hits > 1 || label_hits > 1 {
        return Err(format!(
            "More than one {app} connection is called {name:?}."
        ));
    }
    if let Some(only) = by_alias {
        return Ok(only);
    }
    if let Some(only) = by_label {
        return Ok(only);
    }
    let noun = if what == "rename" {
        "connection"
    } else {
        "account"
    };
    Err(format!(
        "No {app} {noun} is called {name:?}.\n{}",
        connector_names_hint(app, rows)
    ))
}

/// Pick one account for repair/remove (upstream
/// `_pick_account`): explicit alias, else the only live row.
/// Retired rows join only on request; ambiguity and absence
/// name the remedy. Never mutates.
fn pick_connector_account<'a>(
    app: &str,
    rows: &[&'a ConnectorAccountRow],
    alias: Option<&str>,
    retired_ok: bool,
) -> Result<&'a ConnectorAccountRow, String> {
    let candidates: Vec<&'a ConnectorAccountRow> = rows
        .iter()
        .filter(|row| row.connector == app && (retired_ok || !row.disabled))
        .copied()
        .collect();
    if let Some(alias) = alias {
        return match_connector_account(app, &candidates, alias, "remove");
    }
    if candidates.is_empty() {
        return Err(format!("You have no {app} account yet."));
    }
    if candidates.len() > 1 {
        return Err(format!(
            "You have more than one {app} account. Pass --alias to choose:\n{}",
            connector_names_hint(app, &candidates)
        ));
    }
    Ok(candidates[0])
}

/// Print a connector failure: auth always becomes the sign-in
/// line; anything else prints its own message. Both exit 1 on
/// stderr.
fn emit_connector_error<W2: Write>(err: &mut W2, error: &ConnectorError) -> ExitCode {
    match error {
        ConnectorError::Auth(_) => {
            let _ = writeln!(err, "{CONNECTORS_SIGN_IN}");
        }
        other => {
            let _ = writeln!(err, "{}", other.message());
        }
    }
    ExitCode::FAILURE
}

/// `connectors list` for a signed-in caller: the catalog
/// joined against live accounts for the connected state.
async fn connectors_list_async<W1: Write, W2: Write>(
    portal: &PortalClient,
    out: &mut W1,
    err: &mut W2,
) -> ExitCode {
    let catalog = match portal.connector_catalog().await {
        Ok(catalog) => catalog,
        Err(error) => return emit_connector_error(err, &error),
    };
    let accounts = match portal.connector_accounts().await {
        Ok(accounts) => accounts,
        Err(error) => return emit_connector_error(err, &error),
    };
    let mut rows: Vec<(String, bool)> = catalog
        .iter()
        .map(|entry| {
            let connected = accounts
                .iter()
                .any(|row| row.connector == entry.slug && !row.disabled && row.status == "active");
            (entry.slug.clone(), connected)
        })
        .collect();
    rows.sort_by(|a, b| a.0.cmp(&b.0));
    render_connector_list(&rows, out)
}

/// `connectors list` before sign-in: the public catalog, every
/// row honestly not connected.
async fn connectors_list_public_async<W1: Write, W2: Write>(
    portal: &PortalClient,
    out: &mut W1,
    err: &mut W2,
) -> ExitCode {
    let catalog = match portal.connector_catalog_public().await {
        Ok(catalog) => catalog,
        Err(error) => return emit_connector_error(err, &error),
    };
    let mut rows: Vec<(String, bool)> = catalog
        .iter()
        .map(|entry| (entry.slug.clone(), false))
        .collect();
    rows.sort_by(|a, b| a.0.cmp(&b.0));
    render_connector_list(&rows, out)
}

fn render_connector_list<W: Write>(rows: &[(String, bool)], out: &mut W) -> ExitCode {
    if rows.is_empty() {
        let _ = writeln!(out, "No connectors are available.");
        return ExitCode::SUCCESS;
    }
    let width = rows.iter().map(|(slug, _)| slug.len()).max().unwrap_or(0);
    for (slug, connected) in rows {
        let state = if *connected {
            "connected"
        } else {
            "not connected"
        };
        let _ = writeln!(out, "{slug:<width$}  {state}");
    }
    ExitCode::SUCCESS
}

/// `connectors accounts` (upstream `_accounts`): the caller's
/// accounts, optionally one app, retired hidden unless asked.
async fn connectors_accounts_async<W1: Write, W2: Write>(
    portal: &PortalClient,
    app: Option<&str>,
    show_all: bool,
    out: &mut W1,
    err: &mut W2,
) -> ExitCode {
    let app = app.map(|a| a.trim().to_ascii_lowercase());
    let rows = match portal.connector_accounts().await {
        Ok(rows) => rows,
        Err(error) => return emit_connector_error(err, &error),
    };
    let mut scoped: Vec<&ConnectorAccountRow> = rows
        .iter()
        .filter(|row| app.as_deref().is_none_or(|a| row.connector == a))
        .collect();
    let retired = scoped.iter().filter(|row| row.disabled).count();
    if !show_all {
        scoped.retain(|row| !row.disabled);
    }
    if scoped.is_empty() {
        match app.as_deref() {
            Some(app) => {
                let _ = writeln!(out, "No {app} accounts are connected.");
            }
            None => {
                let _ = writeln!(out, "No connector accounts are connected.");
            }
        }
        return ExitCode::SUCCESS;
    }
    scoped.sort_by(|a, b| {
        (a.connector.as_str(), connector_account_name(a))
            .cmp(&(b.connector.as_str(), connector_account_name(b)))
    });
    let connector_width = scoped
        .iter()
        .map(|row| row.connector.len())
        .max()
        .unwrap_or(0);
    let name_width = scoped
        .iter()
        .map(|row| connector_display_name(row).len())
        .max()
        .unwrap_or(0);
    for row in &scoped {
        let mut status = row.status.clone();
        if row.disabled {
            status.push_str(" (retired)");
        }
        let _ = writeln!(
            out,
            "{:<connector_width$}  {:<name_width$}  {status}",
            row.connector,
            connector_display_name(row),
        );
    }
    if !show_all && retired > 0 {
        let _ = writeln!(out, "  {retired} retired (use --all to list)");
    }
    ExitCode::SUCCESS
}

/// `connectors rename` (upstream `_rename`): alias validation,
/// exact-name match, then PATCH the opaque ID only.
async fn connectors_rename_async<W1: Write, W2: Write>(
    portal: &PortalClient,
    app: &str,
    name: &str,
    new_alias: &str,
    out: &mut W1,
    err: &mut W2,
) -> ExitCode {
    let app = app.trim().to_ascii_lowercase();
    if let Err(message) = valid_connector_alias(new_alias) {
        let _ = writeln!(err, "{message}");
        return ExitCode::FAILURE;
    }
    let rows = match portal.connector_accounts().await {
        Ok(rows) => rows,
        Err(error) => return emit_connector_error(err, &error),
    };
    let refs: Vec<&ConnectorAccountRow> = rows.iter().filter(|row| row.connector == app).collect();
    let row = match match_connector_account(&app, &refs, name, "rename") {
        Ok(row) => row,
        Err(message) => {
            let _ = writeln!(out, "{message}");
            return ExitCode::FAILURE;
        }
    };
    match portal
        .rename_connector_account(&row.connection_id, new_alias)
        .await
    {
        Ok(()) => {
            let _ = writeln!(out, "Renamed {app} account {name} to {new_alias}.");
            ExitCode::SUCCESS
        }
        Err(ConnectorError::Conflict(_)) => {
            let _ = writeln!(
                err,
                "The name {new_alias} is already used by another {app} account."
            );
            ExitCode::FAILURE
        }
        Err(ConnectorError::NotFound(_)) => {
            let _ = writeln!(err, "That account no longer exists.");
            ExitCode::FAILURE
        }
        Err(ConnectorError::Unsupported(_)) => {
            let _ = writeln!(
                err,
                "This Nous Portal cannot rename connector accounts yet."
            );
            ExitCode::FAILURE
        }
        Err(error) => emit_connector_error(err, &error),
    }
}

/// `connectors disconnect` (upstream `_disconnect`): pick (a
/// retired login counts), confirm on a TTY or `--yes`, then
/// DELETE the opaque ID only.
#[allow(clippy::too_many_arguments)]
async fn connectors_disconnect_async<R: BufRead, W1: Write, W2: Write>(
    portal: &PortalClient,
    app: &str,
    alias: Option<&str>,
    yes: bool,
    input: &mut R,
    tty: bool,
    out: &mut W1,
    err: &mut W2,
) -> ExitCode {
    let app = app.trim().to_ascii_lowercase();
    let rows = match portal.connector_accounts().await {
        Ok(rows) => rows,
        Err(error) => return emit_connector_error(err, &error),
    };
    let refs: Vec<&ConnectorAccountRow> = rows.iter().filter(|row| row.connector == app).collect();
    let row = match pick_connector_account(&app, &refs, alias, true) {
        Ok(row) => row,
        Err(message) => {
            let _ = writeln!(out, "{message}");
            return ExitCode::FAILURE;
        }
    };
    let name = connector_account_name(row).to_owned();
    if !yes {
        if !tty {
            let _ = writeln!(
                out,
                "Refusing to remove an account without confirmation. Pass --yes to confirm."
            );
            return ExitCode::FAILURE;
        }
        let _ = write!(
            out,
            "Remove {app} account {name}? This signs Hermes out of it. [y/N] "
        );
        let _ = out.flush();
        let mut line = String::new();
        match input.read_line(&mut line) {
            Ok(0) | Err(_) => {
                let _ = writeln!(out, "\nDisconnect cancelled.");
                return ExitCode::from(130);
            }
            Ok(_) => {}
        }
        if !matches!(line.trim().to_ascii_lowercase().as_str(), "y" | "yes") {
            let _ = writeln!(out, "Nothing removed.");
            return ExitCode::SUCCESS;
        }
    }
    match portal.delete_connector_account(&row.connection_id).await {
        Ok(()) => {
            let _ = writeln!(out, "Removed {app} account {name}.");
            ExitCode::SUCCESS
        }
        Err(error) => emit_connector_error(err, &error),
    }
}

/// Render a settled link (upstream `_report_connect`):
/// connected and skipped exit 0; anything else prints the
/// detail, or the default line, on stderr and exits 1.
fn report_connector_link<W1: Write, W2: Write>(
    app: &str,
    alias: Option<&str>,
    state: &LinkWaitState,
    out: &mut W1,
    err: &mut W2,
) -> ExitCode {
    let title = connector_app_title(app);
    match state {
        LinkWaitState::Connected => {
            match alias {
                Some(alias) => {
                    let _ = writeln!(
                        out,
                        "{title} account {alias} is connected. Rename it anytime: hermes connectors rename {app} {alias} --to <new-name>"
                    );
                }
                None => {
                    let _ = writeln!(out, "{title} is connected.");
                }
            }
            ExitCode::SUCCESS
        }
        LinkWaitState::Skipped => {
            let _ = writeln!(out, "Skipped connecting {title}.");
            ExitCode::SUCCESS
        }
        LinkWaitState::Failed(detail) if !detail.trim().is_empty() => {
            let _ = writeln!(err, "{detail}");
            ExitCode::FAILURE
        }
        _ => {
            let _ = writeln!(err, "{title} did not finish connecting.");
            ExitCode::FAILURE
        }
    }
}

/// `connectors connect` (upstream `_connect` + `_wait_for_link`
/// without the card UI): resolve a repair against fresh
/// inventory, start one browser link, print its URL once, then
/// poll the watched account every `poll_interval` until
/// connected, skipped, failed, expired, not-connected,
/// canceled, or the deadline.
///
/// Ownership: repairs address the opaque ID from fresh
/// inventory (never the typed name); only result rows for our
/// own app are honored; the wait watches exactly the minted
/// ID and refuses to adopt a mismatched row. Cancellation
/// ends the wait with no final mutation.
#[allow(clippy::too_many_arguments)]
async fn connectors_connect_async<W1: Write, W2: Write>(
    gateway: &ConnectorGatewayClient,
    portal: &PortalClient,
    app: &str,
    alias: Option<&str>,
    reconnect: bool,
    force: bool,
    cancel: &tokio::sync::Notify,
    deadline: Instant,
    poll_interval: Duration,
    out: &mut W1,
    err: &mut W2,
) -> ExitCode {
    let app = app.trim().to_ascii_lowercase();
    let mut alias = alias.map(str::trim).filter(|s| !s.is_empty());
    if alias.is_some() && reconnect {
        let _ = writeln!(
            err,
            "--alias names a new account; drop it or drop --reconnect."
        );
        return ExitCode::FAILURE;
    }
    if let Some(name) = alias
        && let Err(message) = valid_connector_alias(name)
    {
        let _ = writeln!(err, "{message}");
        return ExitCode::FAILURE;
    }
    let mut repair_id: Option<String> = None;
    let mut name = alias.map(str::to_owned);
    if reconnect {
        let rows = match portal.connector_accounts().await {
            Ok(rows) => rows,
            Err(error) => return emit_connector_error(err, &error),
        };
        let refs: Vec<&ConnectorAccountRow> =
            rows.iter().filter(|row| row.connector == app).collect();
        let row = match pick_connector_account(&app, &refs, None, false) {
            Ok(row) => row,
            Err(message) => {
                let _ = writeln!(out, "{message}");
                return ExitCode::FAILURE;
            }
        };
        repair_id = Some(row.connection_id.clone());
        if row.status == "active" && !force {
            let current = connector_account_name(row);
            let _ = writeln!(
                out,
                "{app} account {current} is connected. Nothing to repair; pass --force to sign in again."
            );
            return ExitCode::SUCCESS;
        }
        name = Some(connector_account_name(row).to_owned());
        alias = None;
    }
    let results = match gateway
        .start_link(&app, alias, repair_id.as_deref(), reconnect)
        .await
    {
        Ok(results) => results,
        Err(error) => return emit_connector_error(err, &error),
    };
    let Some(mine) = results.iter().find(|row| row.connector == app) else {
        let _ = writeln!(
            out,
            "Could not start connecting {app}. Try again in a moment."
        );
        return ExitCode::FAILURE;
    };
    if mine.status == "active" {
        return report_connector_link(&app, name.as_deref(), &LinkWaitState::Connected, out, err);
    }
    if mine.status != "initiated" {
        let _ = writeln!(
            out,
            "Could not start connecting {app}. Try again in a moment."
        );
        return ExitCode::FAILURE;
    }
    // The vendor URL prints once for the user to open. It is
    // shown, never logged: this CLI writes no logs, and no
    // query-carrying URL reaches any file.
    match mine.connect_url.as_deref() {
        Some(url) => {
            let _ = writeln!(out, "Open this link in your browser to finish:\n{url}");
        }
        None => {
            let _ = writeln!(out, "Finishing in your browser.");
        }
    }
    let _ = out.flush();
    let watched_id = mine.connection_id.clone();
    let mut last = LinkWaitState::Waiting;
    loop {
        tokio::select! {
            () = tokio::time::sleep(poll_interval) => {
                if Instant::now() >= deadline {
                    return report_connector_link(&app, name.as_deref(), &last, out, err);
                }
                let state = match watched_id.as_deref() {
                    // No minted ID: nothing observable; only the
                    // deadline or a cancel can end the wait.
                    None => LinkWaitState::Waiting,
                    Some(watched) => match gateway.link_account(watched).await {
                        Err(error) => return emit_connector_error(err, &error),
                        Ok(None) => LinkWaitState::Waiting,
                        Ok(Some(row)) => {
                            if row.connection_id != watched || row.connector != app {
                                LinkWaitState::Failed(
                                    "The link returned a different account; refusing to adopt it."
                                        .to_owned(),
                                )
                            } else {
                                crate::portal_accounts::link_wait_state(Some(&row))
                            }
                        }
                    },
                };
                match state {
                    LinkWaitState::Waiting => {
                        last = state;
                    }
                    terminal => {
                        return report_connector_link(&app, name.as_deref(), &terminal, out, err);
                    }
                }
            }
            () = cancel.notified() => {
                let _ = writeln!(out, "\nStopped waiting.");
                return ExitCode::from(130);
            }
        }
    }
}

// --- computer-use (+ screen) -------------------------------------------------

/// `hermes computer-use` arguments (the probe verbs run over the
/// shared dashboard snapshot; install/grant/screen refuse — see
/// module docs).
#[derive(Args, Debug)]
pub(crate) struct ComputerUseArgs {
    #[command(subcommand)]
    pub command: Option<ComputerUseCommand>,
}

#[derive(Subcommand, Debug)]
pub(crate) enum ComputerUseCommand {
    /// Install the pinned cua-driver
    Install {
        /// Upgrade an existing install
        #[arg(long)]
        upgrade: bool,
    },
    /// Check the selected cua-driver and its runtime contract
    Status,
    /// Run cua-driver's own doctor checks
    Doctor {
        /// Only run these checks
        #[arg(long)]
        include: Vec<String>,
        /// Skip these checks
        #[arg(long)]
        skip: Vec<String>,
        /// Emit the doctor report as JSON
        #[arg(long)]
        json: bool,
    },
    /// macOS TCC permission status and grants
    Permissions(ComputerUsePermissionsArgs),
    /// Bot Desktop: the headless screen this profile's computer_use drives
    Screen(ComputerUseScreenArgs),
}

/// `hermes computer-use permissions` arguments.
#[derive(Args, Debug)]
pub(crate) struct ComputerUsePermissionsArgs {
    #[command(subcommand)]
    pub command: Option<ComputerUsePermissionsCommand>,
}

#[derive(Subcommand, Debug)]
pub(crate) enum ComputerUsePermissionsCommand {
    /// Show permission status
    Status {
        /// Emit the normalized permission payload as JSON
        #[arg(long)]
        json: bool,
    },
    /// Request the permission grant flow
    Grant,
}

/// `hermes computer-use screen` arguments.
#[derive(Args, Debug)]
pub(crate) struct ComputerUseScreenArgs {
    #[command(subcommand)]
    pub command: Option<ComputerUseScreenCommand>,
}

#[derive(Subcommand, Debug)]
pub(crate) enum ComputerUseScreenCommand {
    /// Show whether this profile's screen is installed/running
    Status {
        /// Emit the status payload as JSON
        #[arg(long)]
        json: bool,
    },
    /// Start this profile's screen
    Start,
    /// Stop this profile's screen
    Stop {
        /// Stop even while a human holds control
        #[arg(long)]
        force: bool,
    },
    /// Install TigerVNC + Xfce core via the host package manager
    Install {
        /// Do not ask before running the package manager
        #[arg(short = 'y', long)]
        yes: bool,
    },
}

/// Which `computer-use` probe verb is reporting. All three read
/// the one shared dashboard snapshot; they differ only in which
/// lines they print.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum ComputerUseProbe {
    Status,
    Doctor,
    PermissionsStatus,
}

/// The readiness gate every probe verb shares: success only for a
/// valid `ready: true`; false or unknown (null) readiness exits 1.
fn computer_use_ready(snapshot: &Value) -> bool {
    snapshot.get("ready").and_then(Value::as_bool) == Some(true)
}

fn computer_use_health_word(snapshot: &Value) -> &'static str {
    match snapshot.get("ready").and_then(Value::as_bool) {
        Some(true) => "ready",
        Some(false) => "not ready",
        None => "unknown",
    }
}

fn computer_use_tcc_word(granted: Option<bool>) -> &'static str {
    match granted {
        Some(true) => "granted",
        Some(false) => "not granted",
        None => "unknown",
    }
}

/// Flatten probe-supplied text for terminal display: control
/// characters (ANSI escapes, newlines) become spaces and
/// whitespace collapses, so a driver report cannot forge
/// terminal lines (house pattern, cf. `crate::pets`).
fn clean_probe_text(text: &str) -> String {
    text.chars()
        .map(|ch| if ch.is_control() { ' ' } else { ch })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Doctor checks kept after the `--include`/`--skip` label filters
/// (empty include keeps every check). Filtering is local to the
/// already-probed snapshot: one CLI call never spawns two probes.
fn computer_use_filtered_checks(
    checks: &[Value],
    include: &[String],
    skip: &[String],
) -> Vec<Value> {
    checks
        .iter()
        .filter(|check| {
            let label = check.get("label").and_then(Value::as_str).unwrap_or("");
            (include.is_empty() || include.iter().any(|name| name == label))
                && !skip.iter().any(|name| name == label)
        })
        .cloned()
        .collect()
}

fn computer_use_header_lines(snapshot: &Value) -> Vec<String> {
    let version = snapshot
        .get("version")
        .and_then(Value::as_str)
        .filter(|version| !version.is_empty());
    let platform = snapshot
        .get("platform")
        .and_then(Value::as_str)
        .unwrap_or("unknown");
    vec![
        format!(
            "cua-driver: {}",
            clean_probe_text(version.unwrap_or("installed"))
        ),
        format!("platform: {platform}"),
        format!("health: {}", computer_use_health_word(snapshot)),
    ]
}

/// macOS TCC results, shown only on darwin (the only platform the
/// snapshot probes permissions on).
fn computer_use_tcc_lines(snapshot: &Value) -> Vec<String> {
    if snapshot.get("platform").and_then(Value::as_str) != Some("darwin") {
        return Vec::new();
    }
    vec![
        format!(
            "Accessibility: {}",
            computer_use_tcc_word(snapshot.get("accessibility").and_then(Value::as_bool))
        ),
        format!(
            "Screen Recording: {}",
            computer_use_tcc_word(snapshot.get("screen_recording").and_then(Value::as_bool))
        ),
    ]
}

fn computer_use_error_line(snapshot: &Value) -> Option<String> {
    snapshot
        .get("error")
        .and_then(Value::as_str)
        .map(clean_probe_text)
        .filter(|error| !error.is_empty())
}

/// Non-JSON `status`/`permissions status` lines over one snapshot.
/// No binary and no config error prints the install hint; a
/// plugin backend or a failed permissions probe surfaces its
/// honest `error` text instead of pretending cua-driver applies.
fn computer_use_snapshot_lines(snapshot: &Value) -> Vec<String> {
    let installed = snapshot.get("installed").and_then(Value::as_bool) == Some(true);
    if !installed {
        return match computer_use_error_line(snapshot) {
            Some(error) => vec![error],
            None => vec![
                "cua-driver: not installed".into(),
                "  Run: hermes computer-use install".into(),
            ],
        };
    }
    let mut lines = computer_use_header_lines(snapshot);
    lines.extend(computer_use_tcc_lines(snapshot));
    if let Some(error) = computer_use_error_line(snapshot) {
        lines.push(error);
    }
    lines
}

/// Non-JSON `doctor` lines: the header plus the actual
/// `cua-doctor` checks from the snapshot (label-filtered), so a
/// malformed doctor report reads as no checks, never as healthy.
fn computer_use_doctor_lines(snapshot: &Value, include: &[String], skip: &[String]) -> Vec<String> {
    let installed = snapshot.get("installed").and_then(Value::as_bool) == Some(true);
    if !installed {
        return computer_use_snapshot_lines(snapshot);
    }
    let mut lines = computer_use_header_lines(snapshot);
    let checks = snapshot
        .get("checks")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let shown = computer_use_filtered_checks(&checks, include, skip);
    if shown.is_empty() {
        lines.push("doctor: no checks reported".into());
    } else {
        for check in &shown {
            let text =
                |key: &str| clean_probe_text(check.get(key).and_then(Value::as_str).unwrap_or(""));
            let mut line = format!("  {}: {}", text("label"), text("status"));
            let message = text("message");
            if !message.is_empty() {
                line.push_str(&format!(" — {message}"));
            }
            lines.push(line);
        }
    }
    lines.extend(computer_use_tcc_lines(snapshot));
    if let Some(error) = computer_use_error_line(snapshot) {
        lines.push(error);
    }
    lines
}

/// One probe report for `home`: the printed lines plus the exit
/// code (success only when readiness is validly true). The
/// snapshot is probed exactly once; `--json` prints it unchanged
/// (doctor filters narrow its `checks` locally), so the fields
/// match the dashboard response field for field.
pub(crate) fn computer_use_report_at_home(
    home: &Path,
    probe: ComputerUseProbe,
    json: bool,
    include: &[String],
    skip: &[String],
) -> Result<(Vec<String>, ExitCode), String> {
    let snapshot = hermes_daemon::dashboard_api_ext::computer_use_status_at(home)?;
    let code = if computer_use_ready(&snapshot) {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    };
    if json {
        let shown = if probe == ComputerUseProbe::Doctor
            && (!include.is_empty() || !skip.is_empty())
        {
            let checks = snapshot
                .get("checks")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let mut shown = snapshot.clone();
            shown["checks"] = Value::Array(computer_use_filtered_checks(&checks, include, skip));
            shown
        } else {
            snapshot
        };
        let text = serde_json::to_string_pretty(&shown).map_err(|e| e.to_string())?;
        return Ok((vec![text], code));
    }
    let lines = if probe == ComputerUseProbe::Doctor {
        computer_use_doctor_lines(&snapshot, include, skip)
    } else {
        computer_use_snapshot_lines(&snapshot)
    };
    Ok((lines, code))
}

/// `hermes computer-use` at the selected profile. The probe verbs
/// (`status`, `doctor`, `permissions status`) run over the shared
/// dashboard snapshot; install, permission grants, and the screen
/// lifecycle refuse by name without touching the profile. Bare
/// `computer-use`, bare `permissions`, and bare `screen` print
/// help and exit 0 upstream.
pub(crate) fn run_computer_use(profile: &str, args: ComputerUseArgs) -> ExitCode {
    match &args.command {
        None => return print_head_help(&["computer-use"], ExitCode::SUCCESS),
        Some(ComputerUseCommand::Permissions(inner)) if inner.command.is_none() => {
            return print_head_help(&["computer-use", "permissions"], ExitCode::SUCCESS);
        }
        Some(ComputerUseCommand::Screen(inner)) if inner.command.is_none() => {
            return print_head_help(&["computer-use", "screen"], ExitCode::SUCCESS);
        }
        _ => {}
    }
    let probe = match &args.command {
        Some(ComputerUseCommand::Status) | Some(ComputerUseCommand::Doctor { .. }) => true,
        Some(ComputerUseCommand::Permissions(inner)) => {
            matches!(
                inner.command,
                Some(ComputerUsePermissionsCommand::Status { .. })
            )
        }
        _ => false,
    };
    if !probe {
        return match computer_use_verb(&args) {
            Some(verb) => refuse("computer-use", &verb, COMPUTER_USE_REASON),
            None => print_head_help(&["computer-use"], ExitCode::SUCCESS),
        };
    }
    let paths = match cli_command_paths(profile) {
        Ok(paths) => paths,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    run_computer_use_at_home(&paths.profile_home, args)
}

/// `hermes computer-use` over one profile home.
pub(crate) fn run_computer_use_at_home(home: &Path, args: ComputerUseArgs) -> ExitCode {
    match &args.command {
        None => return print_head_help(&["computer-use"], ExitCode::SUCCESS),
        Some(ComputerUseCommand::Permissions(inner)) if inner.command.is_none() => {
            return print_head_help(&["computer-use", "permissions"], ExitCode::SUCCESS);
        }
        Some(ComputerUseCommand::Screen(inner)) if inner.command.is_none() => {
            return print_head_help(&["computer-use", "screen"], ExitCode::SUCCESS);
        }
        _ => {}
    }
    let probe = match &args.command {
        Some(ComputerUseCommand::Status) => {
            Some((ComputerUseProbe::Status, false, Vec::new(), Vec::new()))
        }
        Some(ComputerUseCommand::Doctor {
            include,
            skip,
            json,
        }) => Some((
            ComputerUseProbe::Doctor,
            *json,
            include.clone(),
            skip.clone(),
        )),
        Some(ComputerUseCommand::Permissions(inner)) => match &inner.command {
            Some(ComputerUsePermissionsCommand::Status { json }) => Some((
                ComputerUseProbe::PermissionsStatus,
                *json,
                Vec::new(),
                Vec::new(),
            )),
            _ => None,
        },
        _ => None,
    };
    if let Some((probe, json, include, skip)) = probe {
        return match computer_use_report_at_home(home, probe, json, &include, &skip) {
            Ok((lines, code)) => {
                for line in &lines {
                    println!("{line}");
                }
                code
            }
            Err(e) => {
                eprintln!("✗ {e}");
                ExitCode::FAILURE
            }
        };
    }
    match computer_use_verb(&args) {
        Some(verb) => refuse("computer-use", &verb, COMPUTER_USE_REASON),
        None => print_head_help(&["computer-use"], ExitCode::SUCCESS),
    }
}

fn computer_use_verb(args: &ComputerUseArgs) -> Option<String> {
    match &args.command {
        Some(ComputerUseCommand::Install { .. }) => Some("install".into()),
        Some(ComputerUseCommand::Status) => Some("status".into()),
        Some(ComputerUseCommand::Doctor { .. }) => Some("doctor".into()),
        Some(ComputerUseCommand::Permissions(inner)) => {
            let verb = match &inner.command {
                Some(ComputerUsePermissionsCommand::Status { .. }) => "permissions status",
                Some(ComputerUsePermissionsCommand::Grant) => "permissions grant",
                None => return Some("permissions".into()),
            };
            Some(verb.into())
        }
        Some(ComputerUseCommand::Screen(inner)) => {
            let verb = match &inner.command {
                Some(ComputerUseScreenCommand::Status { .. }) => "screen status",
                Some(ComputerUseScreenCommand::Start) => "screen start",
                Some(ComputerUseScreenCommand::Stop { .. }) => "screen stop",
                Some(ComputerUseScreenCommand::Install { .. }) => "screen install",
                None => return Some("screen".into()),
            };
            Some(verb.into())
        }
        None => None,
    }
}

// --- pets --------------------------------------------------------------------

/// `hermes pets` arguments (`list --installed`/`select`/`off`/
/// `scale` run over local installed pets; the gallery and
/// renderer verbs refuse by name — see `crate::pets`).
#[derive(Args, Debug)]
pub(crate) struct PetsArgs {
    #[command(subcommand)]
    pub command: Option<PetsCommand>,
}

#[derive(Subcommand, Debug)]
pub(crate) enum PetsCommand {
    /// Browse the petdex gallery
    List {
        /// Filter by slug/name substring
        query: Option<String>,
        /// Only show installed pets
        #[arg(long)]
        installed: bool,
        /// Max rows (0 = all)
        #[arg(long)]
        limit: Option<i64>,
    },
    /// Install a pet from the gallery
    Install {
        /// Pet slug (e.g. boba)
        slug: String,
        /// Re-download even if present
        #[arg(long)]
        force: bool,
        /// Make it the active pet
        #[arg(long)]
        select: bool,
    },
    /// Set the active pet (writes display.pet.*)
    Select {
        /// Pet slug (omit for picker)
        slug: Option<String>,
    },
    /// Animate the active pet in the terminal
    Show {
        /// Pet slug (default: active)
        slug: Option<String>,
        /// Single state: idle/run/review/failed/wave/jump
        #[arg(long)]
        state: Option<String>,
        /// Cycle through all states
        #[arg(long)]
        cycle: bool,
        /// Play once instead of looping
        #[arg(long)]
        once: bool,
        /// Override render mode (kitty/iterm/sixel/unicode/auto)
        #[arg(long)]
        mode: Option<String>,
        /// Override scale (0 = config)
        #[arg(long)]
        scale: Option<f64>,
    },
    /// Disable the pet display
    Off,
    /// Resize the pet everywhere (display.pet.scale)
    Scale {
        /// Scale factor, e.g. 0.5 (clamped 0.1–3.0 upstream)
        factor: String,
    },
    /// Delete an installed pet
    Remove {
        /// Pet slug
        slug: String,
    },
    /// Check pet setup + terminal graphics support
    Doctor,
}

/// `hermes pets` at the selected profile. Local verbs
/// (`list --installed`, `select`, `off`, `scale`) run over
/// already-installed pets (`crate::pets`); gallery/render verbs
/// refuse by name without touching the profile. Bare
/// `hermes pets` prints help and exits 0 upstream.
pub(crate) fn run_pets(profile: &str, args: PetsArgs) -> ExitCode {
    let local = matches!(
        &args.command,
        Some(PetsCommand::List { .. })
            | Some(PetsCommand::Install { .. })
            | Some(PetsCommand::Select { .. })
            | Some(PetsCommand::Off)
            | Some(PetsCommand::Scale { .. })
            | Some(PetsCommand::Show { .. })
            | Some(PetsCommand::Remove { .. })
            | Some(PetsCommand::Doctor)
    );
    if !local {
        return match pets_verb(&args) {
            Some(verb) => refuse("pets", verb, PETS_REASON),
            None => print_head_help(&["pets"], ExitCode::SUCCESS),
        };
    }
    let paths = match cli_command_paths(profile) {
        Ok(paths) => paths,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    run_pets_at_home(&paths.profile_home, args)
}

/// `hermes pets` over one profile home.
pub(crate) fn run_pets_at_home(home: &Path, args: PetsArgs) -> ExitCode {
    run_pets_at_home_with_fetcher(home, args, &crate::pets::live_pet_fetch)
}

/// `run_pets_at_home` with an injected transport, so the gallery
/// verbs route-test without the network.
pub(crate) fn run_pets_at_home_with_fetcher(
    home: &Path,
    args: PetsArgs,
    fetcher: &dyn Fn(&str, std::time::Duration) -> Result<crate::pets::FetchResult, String>,
) -> ExitCode {
    match args.command {
        None => print_head_help(&["pets"], ExitCode::SUCCESS),
        Some(PetsCommand::List {
            installed: true, ..
        }) => {
            for line in crate::pets::installed_pets_lines(home) {
                println!("{line}");
            }
            ExitCode::SUCCESS
        }
        Some(PetsCommand::Select { slug }) => {
            let slug = slug.unwrap_or_default();
            let outcome = if slug.trim().is_empty() {
                match crate::pets::prompt_pet_selection(home) {
                    Ok(pet) => crate::pets::select_pet_line(home, &pet.slug),
                    Err(e) => Err(e),
                }
            } else {
                crate::pets::select_pet_line(home, &slug)
            };
            match outcome {
                Ok(line) => {
                    println!("{line}");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("✗ {e}");
                    ExitCode::FAILURE
                }
            }
        }
        Some(PetsCommand::Off) => match crate::pets::off_pet_line(home) {
            Ok(line) => {
                println!("{line}");
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("✗ {e}");
                ExitCode::FAILURE
            }
        },
        Some(PetsCommand::Scale { factor }) => {
            match crate::pets::set_pet_scale_line(home, &factor) {
                Ok(line) => {
                    println!("{line}");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("✗ {e}");
                    ExitCode::FAILURE
                }
            }
        }
        Some(PetsCommand::List {
            query,
            installed: false,
            limit,
        }) => {
            let mut gallery = crate::pets::GalleryCache::new();
            match crate::pets::gallery_list_lines(
                home,
                &mut gallery,
                query.as_deref(),
                limit.unwrap_or(0),
                fetcher,
            ) {
                Ok(lines) => {
                    for line in &lines {
                        println!("{line}");
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("✗ {e}");
                    ExitCode::FAILURE
                }
            }
        }
        Some(PetsCommand::Install {
            slug,
            force,
            select,
        }) => {
            let mut gallery = crate::pets::GalleryCache::new();
            match crate::pets::install_gallery_pet(
                home,
                &mut gallery,
                &slug,
                force,
                select,
                fetcher,
            ) {
                Ok(lines) => {
                    for line in &lines {
                        println!("{line}");
                    }
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("✗ {e}");
                    ExitCode::FAILURE
                }
            }
        }
        Some(PetsCommand::Show {
            slug,
            state,
            cycle,
            once,
            mode,
            scale,
        }) => {
            let req = crate::pets::ShowRequest {
                slug,
                state,
                cycle,
                once,
                mode,
                scale,
            };
            match crate::pets::run_pet_show(home, &req) {
                Ok(()) => ExitCode::SUCCESS,
                Err(e) => {
                    eprintln!("✗ {e}");
                    ExitCode::FAILURE
                }
            }
        }
        Some(PetsCommand::Remove { slug }) => {
            match crate::pets::remove_installed_pet(home, &slug) {
                Ok(line) => {
                    println!("{line}");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("✗ {e}");
                    ExitCode::FAILURE
                }
            }
        }
        Some(PetsCommand::Doctor) => {
            for line in crate::pets::pet_doctor_lines(
                home,
                &crate::pets::decode_sheet_for_show,
                std::io::stdout().is_terminal(),
            ) {
                println!("{line}");
            }
            ExitCode::SUCCESS
        }
    }
}

fn pets_verb(args: &PetsArgs) -> Option<&'static str> {
    match &args.command {
        Some(PetsCommand::List { .. }) => Some("list"),
        Some(PetsCommand::Install { .. }) => Some("install"),
        Some(PetsCommand::Select { .. }) => Some("select"),
        Some(PetsCommand::Show { .. }) => Some("show"),
        Some(PetsCommand::Off) => Some("off"),
        Some(PetsCommand::Scale { .. }) => Some("scale"),
        Some(PetsCommand::Remove { .. }) => Some("remove"),
        Some(PetsCommand::Doctor) => Some("doctor"),
        None => None,
    }
}

// --- plugins -----------------------------------------------------------------

/// `hermes plugins pack` arguments (upstream nested sub-verbs).
#[derive(Args, Debug)]
pub(crate) struct PluginPackArgs {
    #[command(subcommand)]
    pub command: Option<PluginPackCommand>,
}

#[derive(Subcommand, Debug)]
pub(crate) enum PluginPackCommand {
    /// Review and install a pack from a file path or https URL
    Install {
        /// Path to a hermes-pack.yaml file, or an https:// URL
        source: String,
        /// Reinstall plugins that already exist
        #[arg(short = 'f', long)]
        force: bool,
    },
    /// Emit a pack YAML for the current install on stdout
    Export {
        /// Only include plugins currently in plugins.enabled
        #[arg(long = "enabled-only")]
        enabled_only: bool,
        /// Pack name to embed in the exported YAML
        #[arg(long, default_value = "my-hermes-pack")]
        name: String,
    },
    /// Dry-run: parse and display a pack without installing
    Show {
        /// Path to a hermes-pack.yaml file, or an https:// URL
        source: String,
    },
}

/// `hermes plugins` arguments (inventory verbs run locally;
/// the rest refuse by name; see module docs).
#[derive(Args, Debug)]
pub(crate) struct PluginsArgs {
    #[command(subcommand)]
    pub command: Option<PluginsCommand>,
}

#[derive(Subcommand, Debug)]
pub(crate) enum PluginsCommand {
    /// Install a plugin from the curated catalog, a Git URL, or owner/repo
    Install {
        /// Plugin catalog entry name, Git URL, or owner/repo shorthand
        identifier: String,
        /// Reinstall over an existing plugin
        #[arg(short = 'f', long)]
        force: bool,
        /// Install exactly one immutable 40-character Git commit SHA
        #[arg(long = "ref", value_name = "COMMIT_SHA")]
        ref_: Option<String>,
        /// Bypass the catalog removed-plugin blocklist check
        #[arg(long = "allow-removed")]
        allow_removed: bool,
        /// Download without dependency consent and leave disabled
        #[arg(long = "no-deps", conflicts_with = "yes_deps")]
        no_deps: bool,
        /// Answer the dependency consent question yourself
        #[arg(long = "yes-deps")]
        yes_deps: bool,
        /// Auto-enable the plugin after install
        #[arg(long, conflicts_with = "no_enable")]
        enable: bool,
        /// Install disabled (skip confirmation prompt)
        #[arg(long = "no-enable")]
        no_enable: bool,
    },
    /// Search the curated Hermes plugin catalog
    Search {
        /// Query matched against entry names, descriptions and tools
        term: Option<String>,
        /// Print machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// List every curated plugin catalog entry
    Browse,
    /// Validate a plugin directory for catalog admission
    Validate {
        /// Path to the plugin directory
        path: String,
        /// Install declared Python dependencies before the probe
        #[arg(long = "install-deps")]
        install_deps: bool,
        /// Plugin-catalog entry being admitted
        #[arg(long = "catalog-entry", value_name = "ENTRY_YAML")]
        catalog_entry: Option<String>,
        /// Print machine-readable JSON (for CI)
        #[arg(long)]
        json: bool,
    },
    /// Update an installed plugin
    Update {
        /// Plugin name to update (default: list every plugin with an update)
        name: Option<String>,
        /// With no name: update everything without asking
        #[arg(short = 'y', long)]
        yes: bool,
        /// Apply even when the security scan returns a caution verdict
        #[arg(short = 'f', long)]
        force: bool,
    },
    /// Show or set unattended plugin updates
    #[command(name = "auto-update", visible_alias = "autoupdate")]
    AutoUpdate {
        /// Omit to show the current setting
        #[arg(value_parser = ["on", "off"])]
        state: Option<String>,
    },
    /// Adopt a self-cloned plugin dir into provenance tracking
    Adopt {
        /// Self-cloned plugin directory name
        name: String,
    },
    /// Confirm a changed plugin update_url into the saved tag
    TrustUpdateUrl {
        /// Plugin name
        name: String,
    },
    /// Check whether installed plugins have updates (read-only)
    #[command(name = "check-updates", visible_alias = "check")]
    Check {
        /// Print machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// Remove an installed plugin
    #[command(visible_aliases = ["rm", "uninstall"])]
    Remove {
        /// Plugin directory name to remove
        name: String,
    },
    /// List installed plugins
    #[command(visible_alias = "ls")]
    List {
        /// Show only enabled plugins
        #[arg(long)]
        enabled: bool,
        /// Show only user-installed plugins
        #[arg(long)]
        user: bool,
        /// Hide bundled plugins
        #[arg(long = "no-bundled")]
        no_bundled: bool,
        /// Print compact plain-text output instead of a table
        #[arg(long)]
        plain: bool,
        /// Print machine-readable JSON
        #[arg(long)]
        json: bool,
    },
    /// Enable a disabled plugin
    Enable {
        /// Plugin name to enable
        name: String,
        /// Grant permission to replace built-in tools
        #[arg(
            long = "allow-tool-override",
            conflicts_with = "no_allow_tool_override"
        )]
        allow_tool_override: bool,
        /// Enable without granting built-in tool override
        #[arg(long = "no-allow-tool-override")]
        no_allow_tool_override: bool,
    },
    /// Disable a plugin without removing it
    Disable {
        /// Plugin name to disable
        name: String,
    },
    /// Show declared vs granted capabilities per plugin
    Capabilities {
        /// Plugin id to inspect (omit to list all)
        name: Option<String>,
    },
    /// List plugin idle tasks or pause/resume one
    #[command(name = "idle-tasks", visible_alias = "idle")]
    Idle {
        /// Plugin id (required with --pause/--resume)
        name: Option<String>,
        /// Stop running TASK until resumed
        #[arg(long, value_name = "TASK", conflicts_with = "resume")]
        pause: Option<String>,
        /// Resume a paused TASK
        #[arg(long, value_name = "TASK")]
        resume: Option<String>,
    },
    /// Validate a plugin with the real runtime contracts
    Doctor {
        /// Plugin path or installed plugin id (default: current directory)
        target: Option<String>,
        /// Exit non-zero when validation reports an error
        #[arg(long)]
        ci: bool,
    },
    /// Declarative, shareable plugin sets (hermes-pack.yaml)
    Pack(PluginPackArgs),
    /// Show details for a single plugin
    #[command(visible_alias = "info")]
    Show {
        /// Plugin name or key to show
        name: String,
    },
    /// View and edit a plugin's settings
    #[command(visible_aliases = ["configure", "settings"])]
    Config {
        /// Plugin name or key to configure
        name: String,
    },
}

/// `hermes plugins` — the local inventory verbs (`list`,
/// `show`, `validate`, `capabilities`) run read-only over
/// `crate::plugin_inventory`; every other verb refuses by name
/// (no plugin registry/execution owner here). Bare
/// `hermes plugins` is the interactive toggle upstream, so
/// it refuses by name (interactive toggle unavailable). Bare
/// `pack` is a usage refusal upstream, named here at exit 1.
pub(crate) fn run_plugins(profile: &str, args: PluginsArgs) -> ExitCode {
    match &args.command {
        None => return refuse("plugins", "toggle", PLUGINS_TOGGLE_REASON),
        Some(PluginsCommand::Pack(pack)) if pack.command.is_none() => {
            return refuse("plugins", "pack", PLUGINS_PACK_BARE_REASON);
        }
        // Read-only preview: resolved from the source alone, no
        // profile touch. Install/export keep refusing below.
        Some(PluginsCommand::Pack(PluginPackArgs {
            command: Some(PluginPackCommand::Show { source }),
        })) => {
            return print_inventory_lines(
                crate::plugin_pack::plugins_pack_show_lines(source),
                "pack show",
            );
        }
        Some(
            PluginsCommand::List { .. }
            | PluginsCommand::Show { .. }
            | PluginsCommand::Validate { .. }
            | PluginsCommand::Capabilities { .. },
        ) => {
            let paths = match cli_command_paths(profile) {
                Ok(paths) => paths,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            return run_plugins_at_home(&paths.profile_home, args);
        }
        _ => {}
    }
    match plugins_verb(&args) {
        Some(verb) => refuse("plugins", verb, refusal_reason("plugins", verb)),
        None => refuse("plugins", "toggle", PLUGINS_TOGGLE_REASON),
    }
}

/// Print inventory lines (or the one error line) for one verb.
fn print_inventory_lines(result: Result<Vec<String>, String>, verb: &str) -> ExitCode {
    match result {
        Ok(lines) => {
            for line in &lines {
                println!("{line}");
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("hermes plugins {verb}: {e}");
            ExitCode::FAILURE
        }
    }
}

/// `plugins` inventory verbs at one profile home; every other
/// verb refuses by name exactly as [`run_plugins`] does.
pub(crate) fn run_plugins_at_home(home: &Path, args: PluginsArgs) -> ExitCode {
    use crate::plugin_inventory::{
        PluginListFilters, plugin_capabilities_lines, plugin_list_json, plugin_list_lines,
        plugin_show_lines, validate_plugin_dir, validation_json, validation_lines,
    };
    match &args.command {
        Some(PluginsCommand::List {
            enabled,
            user,
            no_bundled,
            plain,
            json,
        }) => {
            let filters = PluginListFilters {
                enabled_only: *enabled,
                user_only: *user,
                no_bundled: *no_bundled,
            };
            if *json {
                return match plugin_list_json(home, &filters) {
                    Ok(payload) => {
                        println!("{payload}");
                        ExitCode::SUCCESS
                    }
                    Err(e) => {
                        eprintln!("hermes plugins list: {e}");
                        ExitCode::FAILURE
                    }
                };
            }
            let result = plugin_list_lines(home, &filters).map(|mut lines| {
                // `--plain` drops the `Plugins (N):` header and
                // prints the compact rows only.
                if *plain && lines.first().is_some_and(|l| l.starts_with("Plugins (")) {
                    lines.remove(0);
                }
                lines
            });
            print_inventory_lines(result, "list")
        }
        Some(PluginsCommand::Show { name }) => {
            print_inventory_lines(plugin_show_lines(home, name), "show")
        }
        Some(PluginsCommand::Validate {
            path,
            install_deps,
            catalog_entry,
            json,
        }) => {
            if *install_deps {
                return refuse("plugins", "validate", PLUGINS_VALIDATE_DEPS_REASON);
            }
            if catalog_entry.is_some() {
                return refuse("plugins", "validate", PLUGINS_VALIDATE_CATALOG_REASON);
            }
            let target = Path::new(path);
            let validation = validate_plugin_dir(target);
            if *json {
                println!("{}", validation_json(target, &validation));
            } else {
                for line in validation_lines(target, &validation) {
                    println!("{line}");
                }
            }
            if validation.errors.is_empty() {
                ExitCode::SUCCESS
            } else {
                ExitCode::FAILURE
            }
        }
        Some(PluginsCommand::Capabilities { name }) => print_inventory_lines(
            plugin_capabilities_lines(home, name.as_deref()),
            "capabilities",
        ),
        _ => match plugins_verb(&args) {
            Some(verb) => refuse("plugins", verb, refusal_reason("plugins", verb)),
            None => refuse("plugins", "toggle", PLUGINS_TOGGLE_REASON),
        },
    }
}

fn plugins_verb(args: &PluginsArgs) -> Option<&'static str> {
    match &args.command {
        Some(PluginsCommand::Install { .. }) => Some("install"),
        Some(PluginsCommand::Search { .. }) => Some("search"),
        Some(PluginsCommand::Browse) => Some("browse"),
        Some(PluginsCommand::Validate { .. }) => Some("validate"),
        Some(PluginsCommand::Update { .. }) => Some("update"),
        Some(PluginsCommand::AutoUpdate { .. }) => Some("auto-update"),
        Some(PluginsCommand::Adopt { .. }) => Some("adopt"),
        Some(PluginsCommand::TrustUpdateUrl { .. }) => Some("trust-update-url"),
        Some(PluginsCommand::Check { .. }) => Some("check-updates"),
        Some(PluginsCommand::Remove { .. }) => Some("remove"),
        Some(PluginsCommand::List { .. }) => Some("list"),
        Some(PluginsCommand::Enable { .. }) => Some("enable"),
        Some(PluginsCommand::Disable { .. }) => Some("disable"),
        Some(PluginsCommand::Capabilities { .. }) => Some("capabilities"),
        Some(PluginsCommand::Idle { .. }) => Some("idle-tasks"),
        Some(PluginsCommand::Doctor { .. }) => Some("doctor"),
        Some(PluginsCommand::Pack(pack)) => match &pack.command {
            Some(PluginPackCommand::Install { .. }) => Some("pack install"),
            Some(PluginPackCommand::Export { .. }) => Some("pack export"),
            Some(PluginPackCommand::Show { .. }) => Some("pack show"),
            None => Some("pack"),
        },
        Some(PluginsCommand::Show { .. }) => Some("show"),
        Some(PluginsCommand::Config { .. }) => Some("config"),
        None => None,
    }
}

// ---------------------------------------------------------------------------
// Tests (TempDir homes only; no network, no real profile).
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use hermes_agent::policy::{estop_is_engaged, estop_reason};

    fn write_config(home: &Path, yaml: &str) {
        std::fs::write(home.join("config.yaml"), yaml).expect("seed config");
    }

    fn write_nous_auth(home: &Path) {
        std::fs::write(
            home.join("auth.json"),
            r#"{"providers":{"nous":{"access_token":"tok-secret-abcdef123456","portal_base_url":"https://portal.example.com"}},"active_provider":"nous"}"#,
        )
        .expect("seed auth.json");
    }

    const PACK_SHOW_YAML: &str = "name: demo-pack
description: Demo pack for preview tests
version: \"1.2\"
plugins:
- repo: owner/repo
  ref: abcdef0123456789abcdef0123456789abcdef01
  subdir: plugins/cool
config:
  owner/repo:
    retries: 3
skills:
- skill-alpha
";

    #[test]
    fn plugins_pack_show_read_only() {
        let dir = tempfile::TempDir::new().unwrap();
        let pack = dir.path().join("pack.yaml");
        std::fs::write(&pack, PACK_SHOW_YAML).expect("seed pack");
        let lines =
            crate::plugin_pack::plugins_pack_show_lines(pack.to_str().unwrap()).expect("preview");
        let text = lines.join("\n");
        assert!(text.contains("demo-pack"), "{text}");
        assert!(text.contains("owner/repo/plugins/cool"), "{text}");
        assert!(
            text.contains("abcdef0123456789abcdef0123456789abcdef01"),
            "{text}"
        );
        assert!(text.contains("owner/repo.retries"), "{text}");
        assert!(text.contains("NOT auto-installed yet"), "{text}");
        assert!(text.contains("skill-alpha"), "{text}");
        assert!(text.contains("Dry run only"), "{text}");
        // Read-only: the pack file is byte-identical and no
        // sibling file appeared.
        assert_eq!(
            std::fs::read_to_string(&pack).expect("reread"),
            PACK_SHOW_YAML
        );
        let entries: Vec<_> = std::fs::read_dir(dir.path())
            .expect("readdir")
            .collect::<Result<_, _>>()
            .expect("entries");
        assert_eq!(entries.len(), 1);
    }

    #[test]
    fn plugins_pack_show_rejects_secret_seed() {
        let dir = tempfile::TempDir::new().unwrap();
        let pack = dir.path().join("sneaky.yaml");
        std::fs::write(
            &pack,
            "name: sneaky-pack
plugins:
- name: some-plugin
  ref: abcdef0123456789abcdef0123456789abcdef01
config:
  some-plugin:
    nested:
      api_token: SENTINEL-41XQ-VALUE
",
        )
        .expect("seed pack");
        let error = crate::plugin_pack::plugins_pack_show_lines(pack.to_str().unwrap())
            .expect_err("secret seed refuses");
        assert!(error.contains("nested.api_token"), "{error}");
        assert!(!error.contains("SENTINEL-41XQ-VALUE"), "{error}");
    }

    #[test]
    fn pause_resume_roundtrip_at_home() {
        let dir = tempfile::TempDir::new().unwrap();
        let home = dir.path();
        assert!(!estop_is_engaged(home));
        let lines = pause_lines_at_home(home, Some("test halt")).expect("engage");
        assert!(
            lines[0].starts_with("Hermes paused — reason: test halt"),
            "{lines:?}"
        );
        assert!(lines[1].contains("ESTOP"), "{lines:?}");
        assert!(estop_is_engaged(home));
        assert_eq!(estop_reason(home).as_deref(), Some("test halt"));
        // Re-engaging reports still-paused and updates the reason.
        let lines = pause_lines_at_home(home, Some("second reason")).expect("re-engage");
        assert!(
            lines[0].starts_with("Still paused — reason: second reason"),
            "{lines:?}"
        );
        assert_eq!(
            run_resume_at_home(home),
            ExitCode::SUCCESS,
            "resume exits 0"
        );
        assert!(!estop_is_engaged(home));
        let lines = resume_lines_at_home(home);
        assert!(lines[0].starts_with("Hermes is not paused"), "{lines:?}");
    }

    #[test]
    fn pause_writes_primary_only_not_fleet_root() {
        // Upstream engage parity: pausing a named profile writes
        // only that profile's sentinel — the fleet root (and thus
        // sibling profiles) is untouched.
        let dir = tempfile::TempDir::new().unwrap();
        let root = dir.path();
        let home = root.join("profiles").join("alice");
        std::fs::create_dir_all(&home).expect("profile dir");
        let lines = pause_lines_at_home(&home, Some("alice halt")).expect("engage");
        assert!(lines[0].starts_with("Hermes paused"), "{lines:?}");
        assert!(home.join("ESTOP").exists(), "primary sentinel written");
        assert!(
            !root.join("ESTOP").exists(),
            "fleet-root sentinel must NOT be written"
        );
        assert!(estop_is_engaged(&home));
        let lines = resume_lines_at_home(&home);
        assert!(lines[0].starts_with("Hermes resumed"), "{lines:?}");
        assert!(!estop_is_engaged(&home));
    }

    #[test]
    fn resume_reports_still_paused_when_a_sentinel_remains() {
        // Partial failure: the fleet-root sentinel cannot be
        // removed (here it is a directory, so remove_file fails)
        // while the primary removal succeeds. Resume must report
        // the effective still-paused state and exit FAILURE —
        // never claim dispatch resumed.
        let dir = tempfile::TempDir::new().unwrap();
        let root = dir.path();
        let home = root.join("profiles").join("alice");
        std::fs::create_dir_all(&home).expect("profile dir");
        pause_lines_at_home(&home, Some("halt")).expect("engage");
        std::fs::create_dir(root.join("ESTOP")).expect("root ESTOP dir blocks removal");
        assert!(estop_is_engaged(&home));
        let lines = resume_lines_at_home(&home);
        assert!(
            lines[0].starts_with("Hermes is still paused"),
            "partial removal must not claim resumed: {lines:?}"
        );
        assert!(
            !home.join("ESTOP").exists(),
            "primary was removed by the partial disengage"
        );
        assert_eq!(
            run_resume_at_home(&home),
            ExitCode::FAILURE,
            "still-engaged resume exits FAILURE"
        );
        // Clearing the blocker lets a later resume succeed honestly.
        std::fs::remove_dir(root.join("ESTOP")).expect("clear blocker");
        let lines = resume_lines_at_home(&home);
        assert!(lines[0].starts_with("Hermes is not paused"), "{lines:?}");
        assert_eq!(run_resume_at_home(&home), ExitCode::SUCCESS);
    }

    #[test]
    fn monitoring_status_defaults_and_enabled() {
        let dir = tempfile::TempDir::new().unwrap();
        let home = dir.path();
        let lines = monitoring_status_lines(home).expect("defaults");
        let joined = lines.join("\n");
        assert!(joined.contains("Health export:  disabled"), "{joined}");
        assert!(
            joined.contains("OTLP endpoint:  not configured"),
            "{joined}"
        );
        assert!(joined.contains("no OTLP exporter is wired"), "{joined}");

        write_config(
            home,
            "monitoring:\n  gateway_health_export:\n    enabled: true\n    export_interval_seconds: 30\n    metrics_enabled: false\n  export:\n    otlp:\n      enabled: true\n      endpoint: https://user:pass@otlp.example.com:4317\n",
        );
        let lines = monitoring_status_lines(home).expect("enabled");
        let joined = lines.join("\n");
        assert!(joined.contains("Health export:  enabled"), "{joined}");
        assert!(
            joined.contains("Metrics:            off (interval 30s)"),
            "{joined}"
        );
        assert!(joined.contains("Diagnostic events:  on"), "{joined}");
        assert!(
            joined.contains("https://***@otlp.example.com:4317"),
            "{joined}"
        );
        assert!(
            !joined.contains("pass"),
            "endpoint userinfo leaked: {joined}"
        );
    }

    #[test]
    fn moa_list_defaults_and_custom() {
        let dir = tempfile::TempDir::new().unwrap();
        let home = dir.path();
        let lines = moa_list_lines(home).expect("defaults");
        let joined = lines.join("\n");
        assert!(joined.contains("Default: default"), "{joined}");
        assert!(joined.contains("* default"), "{joined}");
        assert!(joined.contains("openai-codex:gpt-6.1-sol"), "{joined}");
        assert!(
            joined.contains("openrouter:anthropic/claude-opus-4.8"),
            "{joined}"
        );

        write_config(
            home,
            "model:\n  provider: openai\nmoa:\n  default_preset: review\n  active_preset: review\n  presets:\n    review:\n      reference_models:\n        - provider: openai\n          model: gpt-a\n          reasoning_effort: high\n      aggregator:\n        provider: anthropic\n        model: claude-x\n",
        );
        let lines = moa_list_lines(home).expect("custom");
        let joined = lines.join("\n");
        assert!(joined.contains("Default: review"), "{joined}");
        assert!(joined.contains("openai:gpt-a [reasoning=high]"), "{joined}");
        assert!(joined.contains("anthropic:claude-x"), "{joined}");
        assert!(
            joined.contains("billed there, not to openai"),
            "provider mismatch note missing: {joined}"
        );
    }

    #[test]
    fn moa_delete_preset_rules() {
        let dir = tempfile::TempDir::new().unwrap();
        let home = dir.path();
        write_config(
            home,
            "moa:\n  default_preset: review\n  active_preset: review\n  presets:\n    review:\n      reference_models:\n        - provider: openai\n          model: gpt-a\n      aggregator:\n        provider: anthropic\n        model: claude-x\n    default:\n      reference_models:\n        - provider: openrouter\n          model: deepseek/deepseek-v4-pro\n      aggregator:\n        provider: openrouter\n        model: anthropic/claude-opus-4.8\n",
        );
        let before = std::fs::read_to_string(home.join("config.yaml")).unwrap();
        // Unknown preset refuses and changes nothing.
        let err = moa_delete_preset(home, "nope").expect_err("unknown preset");
        assert!(err.contains("Unknown MoA preset: nope"), "{err}");
        assert_eq!(
            std::fs::read_to_string(home.join("config.yaml")).unwrap(),
            before,
            "refused delete rewrote config"
        );
        // Deleting the default+active preset repoints both keys.
        moa_delete_preset(home, "review").expect("delete review");
        let doc = crate::tui::read_profile_config(home).expect("read back");
        assert_eq!(
            doc["moa"]["default_preset"].as_str(),
            Some("default"),
            "{doc}"
        );
        assert_eq!(doc["moa"]["active_preset"].as_str(), Some(""), "{doc}");
        assert!(doc["moa"]["presets"].get("review").is_none(), "{doc}");
        // The last preset cannot be deleted.
        let before = std::fs::read_to_string(home.join("config.yaml")).unwrap();
        let err = moa_delete_preset(home, "default").expect_err("only preset");
        assert!(err.contains("only MoA preset"), "{err}");
        assert_eq!(
            std::fs::read_to_string(home.join("config.yaml")).unwrap(),
            before,
            "refused last-delete rewrote config"
        );
    }

    fn picked_slot(provider: &str, model: &str, effort: Option<&str>) -> MoaSlot {
        MoaSlot {
            provider: provider.to_owned(),
            model: model.to_owned(),
            reasoning_effort: effort.map(str::to_owned),
            enabled: true,
        }
    }

    #[test]
    fn moa_configure_preserves_default_and_enabled() {
        let dir = tempfile::TempDir::new().unwrap();
        let home = dir.path();
        write_config(
            home,
            "model:\n  provider: openai\n  default: gpt-main\nmoa:\n  default_preset: default\n  active_preset: \"\"\n  presets:\n    default:\n      reference_models:\n        - provider: openrouter\n          model: deepseek/deepseek-v4-pro\n      aggregator:\n        provider: openrouter\n        model: anthropic/claude-opus-4.8\n    review:\n      fanout: per_iteration\n      reference_models:\n        - provider: openai\n          model: gpt-old\n          reasoning_effort: high\n          enabled: false\n        - provider: anthropic\n          model: claude-old\n          enabled: true\n      aggregator:\n        provider: anthropic\n        model: claude-agg-old\n",
        );
        // Injected selection: two references, then the aggregator.
        // The second line answers Add another (1), the third Done (2).
        let mut queue: std::collections::VecDeque<Option<MoaSlot>> = [
            Some(picked_slot("openai", "gpt-new", Some("high"))),
            Some(picked_slot("google", "gemini-new", None)),
            Some(picked_slot("anthropic", "claude-new", Some("bogus"))),
        ]
        .into();
        let mut picker = |_input: &mut std::io::Cursor<Vec<u8>>,
                          _out: &mut Vec<u8>|
         -> Result<Option<MoaSlot>, String> {
            Ok(queue.pop_front().unwrap_or(None))
        };
        let mut input = std::io::Cursor::new(b"1\n2\n".to_vec());
        let mut out: Vec<u8> = Vec::new();
        let code =
            moa_configure_with_picker(home, Some("review"), &mut input, &mut out, &mut picker);
        assert_eq!(code, ExitCode::SUCCESS);
        let text = String::from_utf8(out).expect("utf8 configure output");
        assert!(text.contains("Configure MoA preset: review"), "{text}");
        assert!(text.contains("runs every tool-loop step"), "{text}");
        assert!(text.contains("Saved MoA preset: review"), "{text}");

        let doc = crate::tui::read_profile_config(home).expect("read back");
        // The current default and the untouched preset stay untouched.
        assert_eq!(
            doc["moa"]["default_preset"].as_str(),
            Some("default"),
            "{doc}"
        );
        assert_eq!(doc["moa"]["active_preset"].as_str(), Some(""), "{doc}");
        let default_refs = doc["moa"]["presets"]["default"]["reference_models"]
            .as_array()
            .expect("default refs");
        assert_eq!(default_refs.len(), 1, "{doc}");
        assert_eq!(
            default_refs[0]["model"].as_str(),
            Some("deepseek/deepseek-v4-pro")
        );
        // Untouched preset keys survive the publish.
        assert_eq!(
            doc["moa"]["presets"]["review"]["fanout"].as_str(),
            Some("per_iteration"),
            "{doc}"
        );
        let refs = doc["moa"]["presets"]["review"]["reference_models"]
            .as_array()
            .expect("review refs");
        assert_eq!(refs.len(), 2, "{doc}");
        assert_eq!(refs[0]["provider"].as_str(), Some("openai"), "{doc}");
        assert_eq!(refs[0]["model"].as_str(), Some("gpt-new"), "{doc}");
        assert_eq!(refs[0]["reasoning_effort"].as_str(), Some("high"), "{doc}");
        // The previous slot's enabled flag carries over by position.
        assert_eq!(refs[0]["enabled"].as_bool(), Some(false), "{doc}");
        assert_eq!(refs[1]["provider"].as_str(), Some("google"), "{doc}");
        assert_eq!(refs[1]["model"].as_str(), Some("gemini-new"), "{doc}");
        assert_eq!(refs[1]["enabled"].as_bool(), Some(true), "{doc}");
        assert!(refs[1].get("reasoning_effort").is_none(), "{doc}");
        let agg = &doc["moa"]["presets"]["review"]["aggregator"];
        assert_eq!(agg["provider"].as_str(), Some("anthropic"), "{doc}");
        assert_eq!(agg["model"].as_str(), Some("claude-new"), "{doc}");
        // An effort outside the vocabulary is dropped, never stored.
        assert!(agg.get("reasoning_effort").is_none(), "{doc}");
        assert!(agg.get("enabled").is_none(), "{doc}");
    }

    #[test]
    fn moa_configure_cancel_keeps_document() {
        let dir = tempfile::TempDir::new().unwrap();
        let home = dir.path();
        write_config(
            home,
            "model:\n  provider: openai\nmoa:\n  default_preset: review\n  presets:\n    review:\n      reference_models:\n        - provider: openai\n          model: gpt-old\n      aggregator:\n        provider: anthropic\n        model: claude-old\n",
        );
        let before = std::fs::read_to_string(home.join("config.yaml")).unwrap();
        // One reference is picked and Done chosen; the aggregator
        // pick then cancels.
        let mut queue: std::collections::VecDeque<Option<MoaSlot>> =
            [Some(picked_slot("openai", "gpt-new", None)), None].into();
        let mut picker = |_input: &mut std::io::Cursor<Vec<u8>>,
                          _out: &mut Vec<u8>|
         -> Result<Option<MoaSlot>, String> {
            Ok(queue.pop_front().unwrap_or(None))
        };
        let mut input = std::io::Cursor::new(b"2\n".to_vec());
        let mut out: Vec<u8> = Vec::new();
        let code =
            moa_configure_with_picker(home, Some("review"), &mut input, &mut out, &mut picker);
        assert_eq!(code, ExitCode::SUCCESS);
        let text = String::from_utf8(out).expect("utf8 configure output");
        assert!(text.contains("Configure MoA preset: review"), "{text}");
        assert!(text.contains("Cancelled — no change."), "{text}");
        assert_eq!(
            std::fs::read_to_string(home.join("config.yaml")).unwrap(),
            before,
            "cancelled configure rewrote the document"
        );
    }

    #[test]
    fn portal_info_presence_without_token_leak() {
        let dir = tempfile::TempDir::new().unwrap();
        let home = dir.path();
        let joined = portal_info_lines(home).expect("logged out").join("\n");
        assert!(joined.contains("Auth:    not logged in"), "{joined}");
        assert!(
            joined.contains("https://portal.nousresearch.com/manage-subscription"),
            "{joined}"
        );
        assert!(
            joined.contains("run `hermes portal tools` for routing state"),
            "{joined}"
        );

        write_nous_auth(home);
        write_config(home, "model:\n  provider: nous\n");
        let joined = portal_info_lines(home).expect("logged in").join("\n");
        assert!(joined.contains("✓ logged in"), "{joined}");
        assert!(joined.contains("https://portal.example.com"), "{joined}");
        assert!(
            joined.contains("using Nous as inference provider"),
            "{joined}"
        );
        assert!(
            !joined.contains("tok-secret"),
            "token value leaked into portal info: {joined}"
        );
    }

    #[test]
    fn portal_open_uses_fixed_subscription_url() {
        let seen = std::cell::RefCell::new(Vec::<String>::new());
        let opened = portal_open(|url| {
            seen.borrow_mut().push(url.to_owned());
            true
        });
        assert_eq!(opened, ExitCode::SUCCESS, "confirmed launch exits 0");
        let refused = portal_open(|url| {
            seen.borrow_mut().push(url.to_owned());
            false
        });
        assert_eq!(refused, ExitCode::FAILURE, "failed launch exits 1");
        let seen = seen.into_inner();
        assert_eq!(
            seen,
            vec![
                "https://portal.nousresearch.com/manage-subscription".to_owned(),
                "https://portal.nousresearch.com/manage-subscription".to_owned(),
            ],
            "only the fixed subscription URL is launched, with no account data"
        );
    }

    #[test]
    fn portal_tools_signed_out_and_routing() {
        use crate::portal_accounts::{
            PortalToolAvailability, PortalToolRouting, PortalToolRow, PortalToolState,
        };
        let dir = tempfile::TempDir::new().unwrap();
        let home = dir.path();
        // A stored token must never leak into the report; the
        // image provider exercises the configured-partner path.
        write_nous_auth(home);
        write_config(home, "image_gen:\n  provider: nous\n");
        let mut tools = std::collections::BTreeMap::new();
        tools.insert(
            "web".to_owned(),
            PortalToolRow {
                availability: PortalToolAvailability::Available,
                routing: PortalToolRouting::Direct("tavily".to_owned()),
                entitlement: "direct credentials".to_owned(),
            },
        );
        // image_gen deliberately absent: renders `unknown`.
        tools.insert(
            "tts".to_owned(),
            PortalToolRow {
                availability: PortalToolAvailability::Available,
                routing: PortalToolRouting::ViaNous,
                entitlement: "paid access".to_owned(),
            },
        );
        tools.insert(
            "browser".to_owned(),
            PortalToolRow {
                availability: PortalToolAvailability::Unavailable,
                routing: PortalToolRouting::Disabled,
                entitlement: "signed out".to_owned(),
            },
        );
        tools.insert(
            "modal".to_owned(),
            PortalToolRow {
                availability: PortalToolAvailability::Unavailable,
                routing: PortalToolRouting::NotConfigured,
                entitlement: "signed out".to_owned(),
            },
        );
        let status = PortalToolState {
            nous_auth_present: false,
            tools,
        };
        let lines = portal_tool_lines(home, &status).expect("render");
        let joined = lines.join("\n");
        assert!(joined.contains("Tool Gateway catalog"), "{joined}");
        assert!(
            joined.contains("Not logged into Nous Portal — sign in with `hermes portal`."),
            "{joined}"
        );
        assert!(joined.contains("Web search & extract"), "{joined}");
        assert!(joined.contains("partner: Nous-managed"), "{joined}");
        assert!(
            joined.contains("tavily (available; direct credentials)"),
            "{joined}"
        );
        assert!(joined.contains("Image generation"), "{joined}");
        assert!(joined.contains("partner: FAL"), "{joined}");
        assert!(joined.contains("unknown (unknown; unknown)"), "{joined}");
        assert!(
            joined.contains("✓ via Nous Portal (available; paid access)"),
            "{joined}"
        );
        assert!(
            joined.contains("disabled (unavailable; signed out)"),
            "{joined}"
        );
        assert!(
            joined.contains("not configured (unavailable; signed out)"),
            "{joined}"
        );
        assert!(
            joined.contains("https://portal.nousresearch.com/manage-subscription"),
            "{joined}"
        );
        assert!(
            joined.contains(
                "https://hermes-agent.nousresearch.com/docs/user-guide/features/tool-gateway"
            ),
            "{joined}"
        );
        assert!(
            !joined.contains("tok-secret"),
            "credential leaked: {joined}"
        );
        // Catalog order is preserved.
        let pos = |needle: &str| joined.find(needle).unwrap_or_else(|| panic!("{needle}"));
        assert!(pos("Web search") < pos("Image generation"));
        assert!(pos("Image generation") < pos("Text-to-speech"));
        assert!(pos("Text-to-speech") < pos("Browser automation"));
        assert!(pos("Browser automation") < pos("Cloud terminal"));
    }

    #[test]
    fn portal_tools_signed_out_wiring_succeeds() {
        // No auth.json: the full tools path resolves
        // signed-out with no network and prints the catalog.
        let dir = tempfile::TempDir::new().unwrap();
        let home = dir.path();
        let mut out = Vec::new();
        let mut err = Vec::new();
        assert_eq!(
            run_portal_tools_at_home(home, &mut out, &mut err),
            ExitCode::SUCCESS
        );
        let text = String::from_utf8(out).expect("utf8");
        assert!(text.contains("Tool Gateway catalog"), "{text}");
        assert!(
            text.contains("Not logged into Nous Portal — sign in with `hermes portal`."),
            "{text}"
        );
        assert!(err.is_empty(), "unexpected stderr: {err:?}");
    }

    #[test]
    fn portal_tools_resolution_failure_message() {
        // Unroutable base (loopback discard port): the fetch
        // fails fast without leaving the machine, and the
        // fixed line reports it.
        let dir = tempfile::TempDir::new().unwrap();
        let home = dir.path();
        std::fs::write(
            home.join("auth.json"),
            r#"{"providers":{"nous":{"access_token":"tok-dead","portal_base_url":"https://127.0.0.1:9"}}}"#,
        )
        .expect("seed auth");
        let mut out = Vec::new();
        let mut err = Vec::new();
        assert_eq!(
            run_portal_tools_at_home(home, &mut out, &mut err),
            ExitCode::FAILURE
        );
        assert_eq!(
            String::from_utf8(err).expect("utf8"),
            "Could not resolve Tool Gateway state.\n"
        );
        assert!(out.is_empty(), "unexpected stdout: {out:?}");
    }

    // ---- connectors ----------------------------------------------------

    /// Minimal std-only HTTP server for the connector verb
    /// tests: records (method, path, authorization, body) per
    /// hit and answers from a scripted responder.
    #[derive(Clone, Debug)]
    struct ConnectorLoopbackHit {
        method: String,
        path: String,
        auth: Option<String>,
        body: Vec<u8>,
    }

    struct ConnectorLoopback {
        addr: std::net::SocketAddr,
        seen: std::sync::Arc<std::sync::Mutex<Vec<ConnectorLoopbackHit>>>,
        shutdown: std::sync::Arc<std::sync::atomic::AtomicBool>,
        handle: Option<std::thread::JoinHandle<()>>,
    }

    impl ConnectorLoopback {
        fn start(
            respond: impl Fn(&str, &str, &[u8]) -> String + Send + 'static,
            max_hits: usize,
            idle: std::time::Duration,
        ) -> Self {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
            let addr = listener.local_addr().expect("addr");
            listener.set_nonblocking(true).expect("nonblocking");
            let seen = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
            let seen_thread = seen.clone();
            let shutdown = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let shutdown_thread = shutdown.clone();
            let handle = std::thread::spawn(move || {
                let deadline = std::time::Instant::now() + idle;
                let mut hits = 0;
                while hits < max_hits
                    && std::time::Instant::now() < deadline
                    && !shutdown_thread.load(std::sync::atomic::Ordering::Relaxed)
                {
                    let (mut stream, _) = match listener.accept() {
                        Ok(accepted) => accepted,
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            std::thread::sleep(std::time::Duration::from_millis(10));
                            continue;
                        }
                        Err(_) => break,
                    };
                    hits += 1;
                    stream
                        .set_read_timeout(Some(std::time::Duration::from_secs(5)))
                        .expect("timeout");
                    let mut head = Vec::new();
                    let mut buf = vec![0u8; 4096];
                    loop {
                        match std::io::Read::read(&mut stream, &mut buf) {
                            Ok(0) => break,
                            Ok(n) => {
                                head.extend_from_slice(&buf[..n]);
                                if head.windows(4).any(|w| w == b"\r\n\r\n") || head.len() > 65536 {
                                    break;
                                }
                            }
                            Err(_) => break,
                        }
                    }
                    let head_end = head
                        .windows(4)
                        .position(|w| w == b"\r\n\r\n")
                        .map(|i| i + 4)
                        .unwrap_or(head.len());
                    let mut body = head.split_off(head_end.min(head.len()));
                    let head_text = String::from_utf8_lossy(&head).into_owned();
                    let mut lines = head_text.lines();
                    let mut request = lines.next().unwrap_or("").split_whitespace();
                    let method = request.next().unwrap_or("").to_owned();
                    let path = request.next().unwrap_or("").to_owned();
                    let auth = lines
                        .filter_map(|line| {
                            line.strip_prefix("Authorization:")
                                .or_else(|| line.strip_prefix("authorization:"))
                        })
                        .map(|value| value.trim().to_owned())
                        .next();
                    let content_length = head_text
                        .lines()
                        .filter_map(|line| {
                            line.strip_prefix("Content-Length:")
                                .or_else(|| line.strip_prefix("content-length:"))
                        })
                        .filter_map(|value| value.trim().parse::<usize>().ok())
                        .next()
                        .unwrap_or(0)
                        .min(65536);
                    while body.len() < content_length {
                        let mut chunk = vec![0u8; 4096];
                        match std::io::Read::read(&mut stream, &mut chunk) {
                            Ok(0) => break,
                            Ok(n) => body.extend_from_slice(&chunk[..n]),
                            Err(_) => break,
                        }
                    }
                    body.truncate(content_length);
                    let response = respond(&method, &path, &body);
                    seen_thread
                        .lock()
                        .expect("seen")
                        .push(ConnectorLoopbackHit {
                            method,
                            path,
                            auth,
                            body,
                        });
                    let _ = std::io::Write::write_all(&mut stream, response.as_bytes());
                    let _ = std::io::Write::flush(&mut stream);
                }
            });
            Self {
                addr,
                seen,
                shutdown,
                handle: Some(handle),
            }
        }
    }

    impl Drop for ConnectorLoopback {
        fn drop(&mut self) {
            self.shutdown
                .store(true, std::sync::atomic::Ordering::Relaxed);
            if let Some(handle) = self.handle.take() {
                let _ = handle.join();
            }
        }
    }

    fn connector_account_fixture(
        id: &str,
        connector: &str,
        alias: Option<&str>,
        label: &str,
        status: &str,
        disabled: bool,
    ) -> crate::portal_accounts::ConnectorAccountRow {
        crate::portal_accounts::ConnectorAccountRow {
            connector: connector.to_owned(),
            connection_id: id.to_owned(),
            alias: alias.map(str::to_owned),
            label: label.to_owned(),
            status: status.to_owned(),
            status_reason: None,
            disabled,
        }
    }

    #[test]
    fn connectors_alias_validation_accepts_pattern() {
        assert_eq!(valid_connector_alias("a").expect("one char"), "a");
        assert_eq!(valid_connector_alias("9lives-2").expect("mix"), "9lives-2");
        assert_eq!(
            valid_connector_alias(&"x".repeat(32)).expect("max").len(),
            32
        );
        for bad in ["", "A", "-x", "x_", "has space", &"x".repeat(33)] {
            let err = valid_connector_alias(bad).expect_err("invalid");
            assert!(
                err.contains("Use 1 to 32 lowercase letters, digits or hyphens"),
                "{bad}: {err}"
            );
        }
    }

    #[test]
    fn connectors_app_title_falls_back() {
        assert_eq!(connector_app_title("github"), "GitHub");
        assert_eq!(connector_app_title("googlecalendar"), "Google Calendar");
        assert_eq!(connector_app_title("foo-bar_baz"), "Foo Bar Baz");
        assert_eq!(connector_app_title(""), "");
    }

    #[test]
    fn connectors_match_named_prefers_exact_alias() {
        let aliased =
            connector_account_fixture("c1", "gmail", Some("work"), "Other", "active", false);
        let unnamed = connector_account_fixture("c2", "gmail", None, "work", "active", false);
        let rows = [&aliased, &unnamed];
        // An exact alias beats the same-named label.
        let picked = match_connector_account("gmail", &rows, "work", "rename").expect("alias");
        assert_eq!(picked.connection_id, "c1");
        // A named account's label never matches.
        assert!(match_connector_account("gmail", &[&aliased], "Other", "rename").is_err());
        // An unnamed label matches when no alias does.
        let picked =
            match_connector_account("gmail", &[&unnamed], "work", "rename").expect("label");
        assert_eq!(picked.connection_id, "c2");
        // Absence names the app, the name, and the hint.
        let err = match_connector_account("gmail", &rows, "zzz", "rename").expect_err("absent");
        assert!(
            err.contains("No gmail connection is called \"zzz\"."),
            "{err}"
        );
        assert!(err.contains("work"), "{err}");
    }

    #[test]
    fn connectors_match_named_reports_ambiguity() {
        let first = connector_account_fixture("c1", "gmail", Some("dup"), "One", "active", false);
        let second = connector_account_fixture("c2", "gmail", Some("dup"), "Two", "active", false);
        let err = match_connector_account("gmail", &[&first, &second], "dup", "rename")
            .expect_err("ambiguous");
        assert!(
            err.contains("More than one gmail connection is called \"dup\"."),
            "{err}"
        );
    }

    #[test]
    fn connectors_pick_account_paths() {
        let live = connector_account_fixture("c1", "gmail", Some("a"), "A", "active", false);
        let live_b = connector_account_fixture("c2", "gmail", Some("b"), "B", "active", false);
        let retired = connector_account_fixture("c3", "gmail", Some("old"), "Old", "active", true);
        // Explicit alias, retired included on request.
        let picked = pick_connector_account("gmail", &[&live, &retired], Some("old"), true)
            .expect("retired pick");
        assert_eq!(picked.connection_id, "c3");
        // Retired excluded by default.
        assert!(pick_connector_account("gmail", &[&retired], Some("old"), false).is_err());
        // One live account needs no alias.
        let picked = pick_connector_account("gmail", &[&live], None, false).expect("single");
        assert_eq!(picked.connection_id, "c1");
        // Several live accounts demand --alias (and no delete).
        let err =
            pick_connector_account("gmail", &[&live, &live_b], None, false).expect_err("ambiguous");
        assert!(err.contains("Pass --alias"), "{err}");
        // None at all.
        let err = pick_connector_account("gmail", &[], None, false).expect_err("none");
        assert!(err.contains("You have no gmail account yet."), "{err}");
    }

    #[test]
    fn connectors_link_report_renders_states() {
        use crate::portal_accounts::LinkWaitState;
        let render = |alias: Option<&str>, state: LinkWaitState| {
            let mut out = Vec::new();
            let mut err = Vec::new();
            let code = report_connector_link("gmail", alias, &state, &mut out, &mut err);
            (
                code,
                String::from_utf8(out).expect("utf8"),
                String::from_utf8(err).expect("utf8"),
            )
        };
        let (code, out, err) = render(Some("work"), LinkWaitState::Connected);
        assert_eq!(code, ExitCode::SUCCESS);
        assert!(out.contains("Gmail account work is connected."), "{out}");
        assert!(
            out.contains("hermes connectors rename gmail work --to <new-name>"),
            "{out}"
        );
        assert!(err.is_empty());
        let (code, out, _) = render(None, LinkWaitState::Connected);
        assert_eq!(code, ExitCode::SUCCESS);
        assert!(out.contains("Gmail is connected."), "{out}");
        let (code, out, _) = render(None, LinkWaitState::Skipped);
        assert_eq!(code, ExitCode::SUCCESS);
        assert!(out.contains("Skipped connecting Gmail."), "{out}");
        let (code, _, err) = render(None, LinkWaitState::Failed("denied".to_owned()));
        assert_eq!(code, ExitCode::FAILURE);
        assert!(err.contains("denied"), "{err}");
        let (code, _, err) = render(None, LinkWaitState::Failed(String::new()));
        assert_eq!(code, ExitCode::FAILURE);
        assert!(err.contains("Gmail did not finish connecting."), "{err}");
        let (code, _, err) = render(None, LinkWaitState::Expired);
        assert_eq!(code, ExitCode::FAILURE);
        assert!(err.contains("Gmail did not finish connecting."), "{err}");
        let (code, _, err) = render(None, LinkWaitState::NotConnected);
        assert_eq!(code, ExitCode::FAILURE);
        assert!(err.contains("Gmail did not finish connecting."), "{err}");
    }

    #[tokio::test]
    async fn connectors_alias_conflict_and_cancel() {
        use crate::portal_accounts::{ConnectorGatewayClient, PortalClient};
        // Portal loopback: inventory, alias-taken renames, and a
        // mutation recorder for everything else.
        let portal = ConnectorLoopback::start(
            |method, path, _| {
                if method == "GET" && path == "/api/v1/connectors/accounts" {
                    let body = r#"{"accounts":[
                        {"connectionId":"conn 1","connector":"gmail","alias":"a","label":"A","status":"active","disabled":false},
                        {"connectionId":"conn-2","connector":"gmail","alias":"b","label":"B","status":"active","disabled":false}
                    ]}"#;
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    )
                } else if method == "PATCH" {
                    let body = r#"{"error":{"code":"ALIAS_TAKEN","message":"taken"}}"#;
                    format!(
                        "HTTP/1.1 409 Conflict\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    )
                } else {
                    "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}".to_owned()
                }
            },
            8,
            std::time::Duration::from_secs(10),
        );
        let portal_client =
            PortalClient::new_allow_http(&format!("http://{}", portal.addr), "tok-loopback")
                .expect("loopback client");

        // Rename conflict: exact-ID scope, conflict message.
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code =
            connectors_rename_async(&portal_client, "gmail", "a", "taken", &mut out, &mut err)
                .await;
        assert_eq!(code, ExitCode::FAILURE);
        assert_eq!(
            String::from_utf8(err).expect("utf8"),
            "The name taken is already used by another gmail account.\n"
        );
        assert!(out.is_empty());
        let seen = portal.seen.lock().expect("seen").clone();
        let patch = seen
            .iter()
            .find(|hit| hit.method == "PATCH")
            .expect("rename PATCH");
        // Exact opaque-ID scope, one encoded segment, bearer
        // attached, alias-only body.
        assert_eq!(
            patch.path, "/api/v1/connectors/accounts/conn%201",
            "{seen:?}"
        );
        assert_eq!(
            patch.auth.as_deref(),
            Some(concat!("Bearer ", "tok-loopback")),
            "{seen:?}"
        );
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&patch.body).expect("json"),
            serde_json::json!({"alias": "taken"}),
        );

        // Disconnect ambiguity: two live accounts, no --alias —
        // exit 1 with no DELETE anywhere.
        let mut out = Vec::new();
        let mut err = Vec::new();
        let mut input: &[u8] = b"";
        let code = connectors_disconnect_async(
            &portal_client,
            "gmail",
            None,
            true,
            &mut input,
            false,
            &mut out,
            &mut err,
        )
        .await;
        assert_eq!(code, ExitCode::FAILURE);
        // Selection errors print to stdout upstream (exit 1).
        let text = String::from_utf8(out).expect("utf8");
        assert!(
            text.contains("You have more than one gmail account."),
            "{text}"
        );
        assert!(err.is_empty(), "unexpected stderr: {err:?}");
        assert!(
            !portal
                .seen
                .lock()
                .expect("seen")
                .iter()
                .any(|hit| hit.method == "DELETE"),
            "ambiguous disconnect mutated"
        );

        // Connect cancel: gateway loopback stays pending; the
        // cancel fires mid-wait. A fresh portal proves no final
        // mutation follows the canceled link.
        let gateway = ConnectorLoopback::start(
            |method, path, _| {
                if method == "POST" && path == "/v1/connectors/connections" {
                    let body = r#"{"results":[{"connector":"gmail","status":"initiated","connectUrl":"https://vendor.example.com/oauth?state=x","connectionId":"conn-9"}]}"#;
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    )
                } else {
                    let body =
                        r#"{"connectionId":"conn-9","connector":"gmail","status":"pending"}"#;
                    format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    )
                }
            },
            8,
            std::time::Duration::from_secs(10),
        );
        let gateway_client =
            ConnectorGatewayClient::new(&format!("http://{}", gateway.addr), "tok-loopback")
                .expect("gateway client");
        let quiet_portal = ConnectorLoopback::start(
            |_, _, _| {
                "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}".to_owned()
            },
            1,
            std::time::Duration::from_secs(3),
        );
        let quiet_client =
            PortalClient::new_allow_http(&format!("http://{}", quiet_portal.addr), "tok-loopback")
                .expect("quiet client");
        let cancel = std::sync::Arc::new(tokio::sync::Notify::new());
        let canceller = cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
            canceller.notify_one();
        });
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = connectors_connect_async(
            &gateway_client,
            &quiet_client,
            "gmail",
            Some("work"),
            false,
            false,
            &cancel,
            std::time::Instant::now() + std::time::Duration::from_secs(60),
            std::time::Duration::from_secs(2),
            &mut out,
            &mut err,
        )
        .await;
        assert_eq!(code, ExitCode::from(130));
        let text = String::from_utf8(out).expect("utf8");
        assert!(
            text.contains("https://vendor.example.com/oauth?state=x"),
            "{text}"
        );
        assert!(
            text.contains("Open this link in your browser to finish:"),
            "{text}"
        );
        assert!(text.contains("Stopped waiting."), "{text}");
        // The link start carried the app + alias scope; the
        // canceled link touched no portal mutation surface.
        let seen = gateway.seen.lock().expect("seen").clone();
        let post = seen.iter().find(|hit| hit.method == "POST").expect("start");
        let body = serde_json::from_slice::<serde_json::Value>(&post.body).expect("json");
        assert_eq!(body["connectors"], serde_json::json!(["gmail"]), "{body}");
        assert_eq!(body["alias"], serde_json::json!("work"), "{body}");
        assert_eq!(body["reinitiate"], serde_json::json!(false), "{body}");
        assert!(
            quiet_portal.seen.lock().expect("seen").is_empty(),
            "canceled link mutated portal state"
        );
    }

    #[tokio::test]
    async fn connectors_retired_rows_respect_all() {
        use crate::portal_accounts::PortalClient;
        let portal = ConnectorLoopback::start(
            |_, _, _| {
                let body = r#"{"accounts":[
                    {"connectionId":"s1","connector":"slack","alias":"team","label":"Team","status":"active","disabled":false},
                    {"connectionId":"g1","connector":"gmail","label":"Personal","status":"active","disabled":false},
                    {"connectionId":"g2","connector":"gmail","alias":"old","label":"Old","status":"active","disabled":true},
                    {"connectionId":"g3","connector":"gmail","alias":"zz","label":"Zed","status":"failed","disabled":false}
                ]}"#;
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                )
            },
            4,
            std::time::Duration::from_secs(10),
        );
        let client =
            PortalClient::new_allow_http(&format!("http://{}", portal.addr), "tok-loopback")
                .expect("loopback client");
        // Retired hidden by default, sorted by connector+name.
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = connectors_accounts_async(&client, None, false, &mut out, &mut err).await;
        assert_eq!(code, ExitCode::SUCCESS);
        assert!(err.is_empty(), "unexpected stderr: {err:?}");
        let text = String::from_utf8(out).expect("utf8");
        assert!(text.contains("Personal (unnamed)"), "{text}");
        assert!(text.contains("zz"), "{text}");
        assert!(!text.contains("  old "), "{text}");
        assert!(text.contains("1 retired (use --all to list)"), "{text}");
        let personal = text.find("Personal").expect("personal");
        let zz = text.find("  zz ").expect("zz");
        let slack = text.find("team").expect("team");
        assert!(personal < zz && zz < slack, "{text}");
        // --all shows the retired row marked.
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = connectors_accounts_async(&client, None, true, &mut out, &mut err).await;
        assert_eq!(code, ExitCode::SUCCESS);
        assert!(err.is_empty(), "unexpected stderr: {err:?}");
        let text = String::from_utf8(out).expect("utf8");
        assert!(text.contains("  old "), "{text}");
        assert!(text.contains("(retired)"), "{text}");
        assert!(!text.contains("use --all to list"), "{text}");
        // App filter narrows to one connector.
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code =
            connectors_accounts_async(&client, Some("gmail"), false, &mut out, &mut err).await;
        assert_eq!(code, ExitCode::SUCCESS);
        assert!(err.is_empty(), "unexpected stderr: {err:?}");
        let text = String::from_utf8(out).expect("utf8");
        assert!(!text.contains("slack"), "{text}");
        assert!(text.contains("1 retired (use --all to list)"), "{text}");
    }

    #[tokio::test]
    async fn connectors_auth_failure_points_at_portal() {
        use crate::portal_accounts::PortalClient;
        let portal = ConnectorLoopback::start(
            |_, _, _| {
                let body = r#"{"error":{"code":"unauthorized","message":"bad token"}}"#;
                format!(
                    "HTTP/1.1 401 Unauthorized\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                )
            },
            2,
            std::time::Duration::from_secs(10),
        );
        let client = PortalClient::new_allow_http(&format!("http://{}", portal.addr), "tok-dead")
            .expect("loopback client");
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = connectors_rename_async(&client, "gmail", "a", "b", &mut out, &mut err).await;
        assert_eq!(code, ExitCode::FAILURE);
        assert_eq!(
            String::from_utf8(err).expect("utf8"),
            "Run `hermes portal` to sign in.\n"
        );
        assert!(out.is_empty());
    }

    #[tokio::test]
    async fn connectors_list_joins_connected_state() {
        use crate::portal_accounts::PortalClient;
        let portal = ConnectorLoopback::start(
            |_, path, _| {
                let body = if path == "/api/v1/connectors/catalog/public" {
                    r#"{"connectors":[{"slug":"gmail","name":"Gmail"},{"slug":"slack","name":"Slack"}]}"#
                } else if path == "/api/v1/connectors/catalog" {
                    r#"{"connectors":[{"slug":"slack","name":"Slack"},{"slug":"gmail","name":"Gmail"}]}"#
                } else {
                    r#"{"accounts":[
                        {"connectionId":"g1","connector":"gmail","alias":"work","label":"Work","status":"active","disabled":false},
                        {"connectionId":"s1","connector":"slack","label":"Team","status":"failed","disabled":false}
                    ]}"#
                };
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                )
            },
            4,
            std::time::Duration::from_secs(10),
        );
        let client =
            PortalClient::new_allow_http(&format!("http://{}", portal.addr), "tok-loopback")
                .expect("loopback client");
        // Signed-in: catalog joined against live active
        // accounts (a failed login is not connected).
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = connectors_list_async(&client, &mut out, &mut err).await;
        assert_eq!(code, ExitCode::SUCCESS);
        assert!(err.is_empty(), "unexpected stderr: {err:?}");
        let text = String::from_utf8(out).expect("utf8");
        assert!(text.contains("gmail  connected"), "{text}");
        assert!(text.contains("slack  not connected"), "{text}");
        assert!(
            text.find("gmail").expect("gmail") < text.find("slack").expect("slack"),
            "{text}"
        );
        // Signed-out: the public catalog, honestly unconnected.
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = connectors_list_public_async(&client, &mut out, &mut err).await;
        assert_eq!(code, ExitCode::SUCCESS);
        let text = String::from_utf8(out).expect("utf8");
        assert!(text.contains("gmail  not connected"), "{text}");
        assert!(text.contains("slack  not connected"), "{text}");
    }

    #[tokio::test]
    async fn connectors_disconnect_prompt_paths() {
        use crate::portal_accounts::PortalClient;
        let portal = ConnectorLoopback::start(
            |method, path, _| {
                let body = if method == "GET" {
                    r#"{"accounts":[{"connectionId":"g1","connector":"gmail","alias":"work","label":"Work","status":"active","disabled":false}]}"#
                } else {
                    r#"{"connectionId":"g1","connector":"gmail","status":"removed"}"#
                };
                let _ = path;
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    body.len(),
                    body
                )
            },
            8,
            std::time::Duration::from_secs(10),
        );
        let client =
            PortalClient::new_allow_http(&format!("http://{}", portal.addr), "tok-loopback")
                .expect("loopback client");
        // "y" on a TTY deletes the opaque ID.
        let mut input: &[u8] = b"y\n";
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = connectors_disconnect_async(
            &client, "gmail", None, false, &mut input, true, &mut out, &mut err,
        )
        .await;
        assert_eq!(code, ExitCode::SUCCESS);
        let text = String::from_utf8(out).expect("utf8");
        assert!(text.contains("Removed gmail account work."), "{text}");
        let seen = portal.seen.lock().expect("seen").clone();
        assert!(
            seen.iter()
                .any(|hit| hit.method == "DELETE" && hit.path == "/api/v1/connectors/accounts/g1"),
            "{seen:?}"
        );
        // "n" removes nothing.
        let mut input: &[u8] = b"n\n";
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = connectors_disconnect_async(
            &client, "gmail", None, false, &mut input, true, &mut out, &mut err,
        )
        .await;
        assert_eq!(code, ExitCode::SUCCESS);
        assert!(
            String::from_utf8(out)
                .expect("utf8")
                .contains("Nothing removed.")
        );
        // EOF cancels the disconnect.
        let mut input: &[u8] = b"";
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = connectors_disconnect_async(
            &client, "gmail", None, false, &mut input, true, &mut out, &mut err,
        )
        .await;
        assert_eq!(code, ExitCode::from(130));
        assert!(
            String::from_utf8(out)
                .expect("utf8")
                .contains("Disconnect cancelled.")
        );
        // No TTY and no --yes refuses without prompting.
        let mut input: &[u8] = b"";
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = connectors_disconnect_async(
            &client, "gmail", None, false, &mut input, false, &mut out, &mut err,
        )
        .await;
        assert_eq!(code, ExitCode::FAILURE);
        assert!(
            String::from_utf8(out)
                .expect("utf8")
                .contains("Refusing to remove an account without confirmation.")
        );
    }

    use hermes_daemon::dashboard_api_oauth::{
        DeviceLoginError, DeviceLoginStart, DeviceLoginStatus,
    };

    /// Scripted device driver: canned start, a poll script, and a
    /// record of cancelled sessions.
    struct FakePortalDevice {
        start: Result<DeviceLoginStart, DeviceLoginError>,
        polls: std::cell::RefCell<std::collections::VecDeque<DeviceLoginStatus>>,
        cancelled: std::cell::RefCell<Vec<String>>,
        approved: std::rc::Rc<std::cell::Cell<bool>>,
    }

    impl PortalDeviceDriver for FakePortalDevice {
        async fn start(&self) -> Result<DeviceLoginStart, DeviceLoginError> {
            self.start.clone()
        }

        fn poll(&self, _session_id: &str) -> Option<DeviceLoginStatus> {
            let status = self
                .polls
                .borrow_mut()
                .pop_front()
                .unwrap_or(DeviceLoginStatus {
                    status: "pending".to_owned(),
                    message: None,
                });
            if status.status == "approved" {
                self.approved.set(true);
            }
            Some(status)
        }

        fn cancel(&self, session_id: &str) {
            self.cancelled.borrow_mut().push(session_id.to_owned());
        }
    }

    /// Scripted line source: wait-phase lines, then pick-phase
    /// lines once the device reports approval. An empty wait
    /// script pends (the real stdin blocks); an empty pick
    /// script is EOF.
    struct ScriptPortalLines {
        wait: std::cell::RefCell<std::collections::VecDeque<String>>,
        pick: std::cell::RefCell<std::collections::VecDeque<String>>,
        approved: std::rc::Rc<std::cell::Cell<bool>>,
    }

    impl PortalLineSource for ScriptPortalLines {
        async fn next_line(&mut self) -> Option<String> {
            if self.approved.get() {
                self.pick.borrow_mut().pop_front()
            } else {
                // Bind before the match: the borrow must drop
                // before the pending await below.
                let next = self.wait.borrow_mut().pop_front();
                match next {
                    Some(line) => Some(line),
                    None => std::future::pending().await,
                }
            }
        }
    }

    fn fake_portal_start() -> DeviceLoginStart {
        DeviceLoginStart {
            session_id: "sess-1".to_owned(),
            user_code: "ABCD-1234".to_owned(),
            verification_url: "https://portal.example.com/device".to_owned(),
            expires_in: 900,
            poll_interval: 0,
        }
    }

    #[tokio::test]
    async fn portal_login_cancel_cancels_device_session() {
        let dir = tempfile::TempDir::new().unwrap();
        let home = dir.path();
        write_config(home, "model:\n  provider: openai\n  default: gpt-old\n");
        let before = std::fs::read(home.join("config.yaml")).unwrap();
        let approved = std::rc::Rc::new(std::cell::Cell::new(false));
        let device = FakePortalDevice {
            start: Ok(fake_portal_start()),
            polls: std::cell::RefCell::new(Default::default()),
            cancelled: std::cell::RefCell::new(Vec::new()),
            approved: approved.clone(),
        };
        let mut lines = ScriptPortalLines {
            wait: std::cell::RefCell::new(["hello".to_owned(), "cancel".to_owned()].into()),
            pick: std::cell::RefCell::new(Default::default()),
            approved,
        };
        let routes_called = std::cell::Cell::new(false);
        let mut out = Vec::new();
        let code = portal_login_flow(home, &mut lines, &mut out, &device, &|| {
            routes_called.set(true);
            Ok((Vec::new(), None))
        })
        .await;
        assert_eq!(code, ExitCode::FAILURE);
        let text = String::from_utf8(out).expect("utf8");
        assert!(text.contains("https://portal.example.com/device"), "{text}");
        assert!(text.contains("ABCD-1234"), "{text}");
        assert!(text.contains("Portal setup cancelled."), "{text}");
        assert_eq!(*device.cancelled.borrow(), vec!["sess-1".to_owned()]);
        assert!(!routes_called.get(), "route picker ran after cancel");
        assert_eq!(
            std::fs::read(home.join("config.yaml")).unwrap(),
            before,
            "cancelled login mutated config"
        );
    }

    #[tokio::test]
    async fn portal_login_refusal_cancels_device_session() {
        let dir = tempfile::TempDir::new().unwrap();
        let home = dir.path();
        write_config(home, "model:\n  provider: openai\n  default: gpt-old\n");
        let before = std::fs::read(home.join("config.yaml")).unwrap();
        let approved = std::rc::Rc::new(std::cell::Cell::new(false));
        let device = FakePortalDevice {
            start: Ok(fake_portal_start()),
            polls: std::cell::RefCell::new(
                [DeviceLoginStatus {
                    status: "error".to_owned(),
                    message: Some("access_denied".to_owned()),
                }]
                .into(),
            ),
            cancelled: std::cell::RefCell::new(Vec::new()),
            approved: approved.clone(),
        };
        let mut lines = ScriptPortalLines {
            wait: std::cell::RefCell::new(Default::default()),
            pick: std::cell::RefCell::new(Default::default()),
            approved,
        };
        let mut out = Vec::new();
        let code = portal_login_flow(home, &mut lines, &mut out, &device, &|| {
            Ok((Vec::new(), None))
        })
        .await;
        assert_eq!(code, ExitCode::FAILURE);
        let text = String::from_utf8(out).expect("utf8");
        assert!(text.contains("Login error: access_denied"), "{text}");
        assert_eq!(*device.cancelled.borrow(), vec!["sess-1".to_owned()]);
        assert_eq!(
            std::fs::read(home.join("config.yaml")).unwrap(),
            before,
            "refused login mutated config"
        );
    }

    #[tokio::test]
    async fn portal_login_commits_selected_route() {
        let dir = tempfile::TempDir::new().unwrap();
        let home = dir.path();
        write_config(home, "model:\n  provider: openai\n  default: gpt-old\n");
        let approved = std::rc::Rc::new(std::cell::Cell::new(false));
        let device = FakePortalDevice {
            start: Ok(fake_portal_start()),
            polls: std::cell::RefCell::new(
                [DeviceLoginStatus {
                    status: "approved".to_owned(),
                    message: None,
                }]
                .into(),
            ),
            cancelled: std::cell::RefCell::new(Vec::new()),
            approved: approved.clone(),
        };
        let mut lines = ScriptPortalLines {
            wait: std::cell::RefCell::new(Default::default()),
            pick: std::cell::RefCell::new(["2".to_owned()].into()),
            approved,
        };
        let mut out = Vec::new();
        let code = portal_login_flow(home, &mut lines, &mut out, &device, &|| {
            Ok((
                vec![
                    PortalRouteOption {
                        label: "Model One".to_owned(),
                        model: "model-one".to_owned(),
                        provider: "nous".to_owned(),
                    },
                    PortalRouteOption {
                        label: "Model Two".to_owned(),
                        model: "model-two".to_owned(),
                        provider: "nous".to_owned(),
                    },
                ],
                None,
            ))
        })
        .await;
        assert_eq!(code, ExitCode::SUCCESS);
        let text = String::from_utf8(out).expect("utf8");
        assert!(text.contains("Connected to Nous Portal."), "{text}");
        assert!(
            text.contains("Default model set to: model-two (via Nous Portal)"),
            "{text}"
        );
        assert!(device.cancelled.borrow().is_empty());
        let doc = crate::tui::read_profile_config(home).expect("read back");
        assert_eq!(doc["model"]["default"].as_str(), Some("model-two"), "{doc}");
        assert_eq!(doc["model"]["provider"].as_str(), Some("nous"), "{doc}");
    }

    #[test]
    fn proxy_providers_and_status_without_token_leak() {
        let lines = proxy_provider_lines();
        let joined = lines.join("\n");
        assert!(joined.contains("nous  — Nous Portal"), "{joined}");
        assert!(joined.contains("xai  — xAI Grok OAuth"), "{joined}");

        let dir = tempfile::TempDir::new().unwrap();
        let home = dir.path();
        let joined = proxy_status_lines(home).join("\n");
        assert!(joined.contains("Nous Portal — not logged in"), "{joined}");

        write_nous_auth(home);
        let joined = proxy_status_lines(home).join("\n");
        assert!(joined.contains("Nous Portal — signed in"), "{joined}");
        assert!(
            joined.contains(
                "`hermes proxy start` stays gated per provider until a provider-runtime task verifies inference refresh."
            ),
            "{joined}"
        );
        assert!(
            !joined.contains("tok-secret"),
            "token value leaked into proxy status: {joined}"
        );
    }

    #[test]
    fn proxy_start_bad_bind_and_missing_auth() {
        use std::sync::atomic::Ordering;
        // Held ephemeral port: any bind attempt would fail with
        // addr-in-use (exit 1), so exit 2 proves no listener opens.
        let held = std::net::TcpListener::bind("127.0.0.1:0").expect("hold port");
        let port = held.local_addr().expect("held port").port();
        let factory_calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let serve_calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let factory_calls_moved = std::sync::Arc::clone(&factory_calls);
        let serve_calls_moved = std::sync::Arc::clone(&serve_calls);
        let make_adapter = move |_: &Path, _: &str| {
            factory_calls_moved.fetch_add(1, Ordering::SeqCst);
            None
        };
        let serve = move |_: &tokio::runtime::Runtime,
                          _: &str,
                          _: u16,
                          _: std::sync::Arc<
            dyn hermes_daemon::subscription_proxy::SubscriptionProxyPort,
        >,
                          _: &mut Vec<u8>| {
            serve_calls_moved.fetch_add(1, Ordering::SeqCst);
            ExitCode::FAILURE
        };

        // Unsupported provider: exit 2 with the available set.
        let dir = tempfile::TempDir::new().unwrap();
        let mut err = Vec::new();
        let code = run_proxy_start(
            dir.path(),
            Some("bogus"),
            None,
            Some(port),
            &mut err,
            &make_adapter,
            &serve,
        );
        assert_eq!(code, ExitCode::from(2));
        let err = String::from_utf8(err).expect("utf8");
        assert!(
            err.contains("Unknown proxy upstream provider: 'bogus'")
                && err.contains("Available: nous, xai"),
            "{err}"
        );

        // Non-loopback bind with a signed-in profile: exit 2.
        let dir = tempfile::TempDir::new().unwrap();
        write_nous_auth(dir.path());
        let mut err = Vec::new();
        let code = run_proxy_start(
            dir.path(),
            Some("nous"),
            Some("0.0.0.0"),
            Some(port),
            &mut err,
            &make_adapter,
            &serve,
        );
        assert_eq!(code, ExitCode::from(2));
        let err = String::from_utf8(err).expect("utf8");
        assert!(err.contains("loopback"), "{err}");

        // Missing auth on a loopback bind: exit 2 with the hint.
        let dir = tempfile::TempDir::new().unwrap();
        let mut err = Vec::new();
        let code = run_proxy_start(
            dir.path(),
            Some("nous"),
            None,
            Some(port),
            &mut err,
            &make_adapter,
            &serve,
        );
        assert_eq!(code, ExitCode::from(2));
        let err = String::from_utf8(err).expect("utf8");
        assert!(
            err.contains("Not logged into Nous Portal") && err.contains("hermes auth add nous"),
            "{err}"
        );

        // xAI carries its own upstream hint.
        let mut err = Vec::new();
        let code = run_proxy_start(
            dir.path(),
            Some("xai"),
            None,
            Some(port),
            &mut err,
            &make_adapter,
            &serve,
        );
        assert_eq!(code, ExitCode::from(2));
        let err = String::from_utf8(err).expect("utf8");
        assert!(
            err.contains("Not logged into xAI Grok OAuth")
                && err.contains("hermes auth add xai-oauth --type oauth"),
            "{err}"
        );

        // Nothing above reached adapter construction or serving.
        assert_eq!(factory_calls.load(Ordering::SeqCst), 0);
        assert_eq!(serve_calls.load(Ordering::SeqCst), 0);

        // Signed in but inference-ungated: the production probe
        // refuses pre-bind (exit 2), so the held port is never
        // touched and the serve step never runs.
        let dir = tempfile::TempDir::new().unwrap();
        write_nous_auth(dir.path());
        let mut err = Vec::new();
        let code = run_proxy_start(
            dir.path(),
            Some("nous"),
            None,
            Some(port),
            &mut err,
            &proxy_provider_adapter,
            &serve,
        );
        assert_eq!(code, ExitCode::from(2));
        let err = String::from_utf8(err).expect("utf8");
        assert!(
            err.contains("provider-runtime task") && err.contains("hermes auth add nous"),
            "{err}"
        );
        assert_eq!(serve_calls.load(Ordering::SeqCst), 0);
    }

    /// Injected fake adapter for the serve path: serving health,
    /// never real credentials.
    struct FakeProxyPort;

    #[async_trait::async_trait]
    impl hermes_daemon::subscription_proxy::SubscriptionProxyPort for FakeProxyPort {
        fn allowed_paths(&self) -> &[&str] {
            &["/chat/completions"]
        }

        async fn credential(
            &self,
            _retry_status: Option<u16>,
        ) -> Result<hermes_daemon::subscription_proxy::ProxyCredential, String> {
            Ok(hermes_daemon::subscription_proxy::ProxyCredential::new(
                "http://127.0.0.1:1/".to_owned(),
                "tok-fake-proxy".to_owned(),
            ))
        }

        fn display_name(&self) -> &str {
            "Fake proxy upstream"
        }

        fn authenticated(&self) -> bool {
            true
        }
    }

    #[test]
    fn proxy_start_port_override() {
        use hermes_daemon::subscription_proxy as proxy;
        let dir = tempfile::TempDir::new().unwrap();
        write_nous_auth(dir.path());
        // Explicit port 0 stays ephemeral (never mapped to the
        // default): the serve closure binds it, answers health,
        // then cancels.
        let make_adapter = |_: &Path, _: &str| {
            Some(std::sync::Arc::new(FakeProxyPort)
                as std::sync::Arc<dyn proxy::SubscriptionProxyPort>)
        };
        let serve = |runtime: &tokio::runtime::Runtime,
                     host: &str,
                     port: u16,
                     adapter: std::sync::Arc<dyn proxy::SubscriptionProxyPort>,
                     err: &mut Vec<u8>| {
            assert_eq!(port, 0, "explicit port override honored verbatim");
            let listener = runtime
                .block_on(proxy::bind_proxy_listener(host, port))
                .expect("ephemeral bind");
            let addr = listener.local_addr().expect("bound addr");
            assert_ne!(addr.port(), 0, "ephemeral port assigned");
            for line in proxy_listening_lines(adapter.display_name(), addr) {
                use std::io::Write;
                let _ = writeln!(err, "{line}");
            }
            let (cancel, cancelled) = tokio::sync::oneshot::channel::<()>();
            let server = runtime.spawn(proxy::serve_proxy_on_listener(
                listener,
                adapter,
                async move {
                    let _ = cancelled.await;
                },
            ));
            let response = runtime
                .block_on(
                    reqwest::Client::new()
                        .get(format!("http://{addr}/health"))
                        .send(),
                )
                .expect("health get")
                .error_for_status()
                .expect("health 200");
            let body = runtime.block_on(response.bytes()).expect("health body");
            let health: serde_json::Value = serde_json::from_slice(&body).expect("health json");
            assert_eq!(health["status"], "ok");
            assert_eq!(health["upstream"], "Fake proxy upstream");
            drop(cancel);
            runtime
                .block_on(server)
                .expect("serve join")
                .expect("serve ok");
            ExitCode::SUCCESS
        };
        let mut err = Vec::new();
        let code = run_proxy_start(
            dir.path(),
            Some("nous"),
            None,
            Some(0),
            &mut err,
            &make_adapter,
            &serve,
        );
        assert_eq!(code, ExitCode::SUCCESS);
        let err = String::from_utf8(err).expect("utf8");
        assert!(
            err.contains("Fake proxy upstream") && err.contains("/v1"),
            "listening lines show provider and URL only: {err}"
        );
    }

    #[test]
    fn vault_cli_add_list_remove_metadata_only() {
        use std::io::Cursor;
        let dir = tempfile::TempDir::new().unwrap();
        let home = dir.path().join("profile-a");
        std::fs::create_dir_all(&home).unwrap();
        let other = dir.path().join("profile-b");
        std::fs::create_dir_all(&other).unwrap();
        // Sentinels built by join so no contiguous credential literal
        // ever sits in source or test output.
        let password = ["SENTINEL", "pw", "9f3a"].join("-");
        let card = ["4111", "SENTINEL", "2222"].join("-");

        // New store: exact empty line, metadata only afterwards.
        let lines = vault_list_lines_at_home(&home).expect("empty list");
        assert_eq!(
            lines,
            vec!["Vault is empty. Add an item with hermes vault add.".to_owned()]
        );

        // Add a login through fake input.
        let login_input =
            format!("Example Login\nhttps://example.com\nuser@example.com\n{password}\n\n");
        let mut input = Cursor::new(login_input.as_bytes());
        let mut out: Vec<u8> = Vec::new();
        let code = vault_add_with_input(&home, Some("login"), &mut input, &mut out, false);
        assert_eq!(code, ExitCode::SUCCESS);
        let out_text = String::from_utf8(out).unwrap();
        assert!(!out_text.contains(&password), "add output leaked secret");
        let handle = out_text
            .split_whitespace()
            .find_map(|w| {
                w.strip_suffix(':')
                    .filter(|v| v.starts_with("vault_"))
                    .or(Some(w).filter(|v| v.starts_with("vault_")))
            })
            .expect("add output names the handle")
            .to_owned();

        // Add a payment item through fake input.
        let pay_input = format!("My Card\n\n{card}\nAda Holder\n12\n2030\n123\n90210\n");
        let mut input = Cursor::new(pay_input.as_bytes());
        let mut out: Vec<u8> = Vec::new();
        let code = vault_add_with_input(&home, Some("payment"), &mut input, &mut out, false);
        assert_eq!(code, ExitCode::SUCCESS);
        let pay_out = String::from_utf8(out).unwrap();
        assert!(!pay_out.contains(&card), "payment output leaked card");

        // Ciphertext holds neither sentinel.
        let cipher = std::fs::read_to_string(home.join("vault/vault-rs.json.enc")).unwrap();
        assert!(!cipher.contains(&password));
        assert!(!cipher.contains(&card));

        // List shows metadata only, for both items.
        let lines = vault_list_lines_at_home(&home).expect("list after adds");
        let joined = lines.join("\n");
        assert!(
            joined.contains(&handle),
            "list names login handle: {joined}"
        );
        assert!(joined.contains("user@example.com"));
        assert!(joined.contains("https://example.com"));
        assert!(joined.contains("payment"));
        assert!(!joined.contains(&password), "list leaked password");
        assert!(!joined.contains(&card), "list leaked card");

        // Failed remove (unknown external handle) writes nothing.
        let before = std::fs::read(home.join("vault/vault-rs.json.enc")).unwrap();
        let rm_lines =
            vault_remove_lines_at_home(&home, "op:unknown-external-1").expect("rm unknown");
        assert_eq!(
            rm_lines,
            vec!["No vault item with handle \"op:unknown-external-1\"".to_owned()]
        );
        let after = std::fs::read(home.join("vault/vault-rs.json.enc")).unwrap();
        assert_eq!(before, after, "failed remove must not write");

        // Exact local remove works and reports the handle.
        let rm_lines = vault_remove_lines_at_home(&home, &handle).expect("rm login");
        assert_eq!(rm_lines, vec![format!("Removed {handle}")]);
        let lines = vault_list_lines_at_home(&home).expect("list after rm");
        assert!(!lines.join("\n").contains(&handle));

        // EOF/cancel during add writes nothing.
        let mut input = Cursor::new(&b"Only A Label\n"[..]);
        let mut out: Vec<u8> = Vec::new();
        let code = vault_add_with_input(&home, Some("login"), &mut input, &mut out, false);
        assert_eq!(code, ExitCode::FAILURE);
        let lines = vault_list_lines_at_home(&home).expect("list after cancel");
        assert_eq!(lines.len(), 1, "cancelled add must not store: {lines:?}");

        // Confined: the sibling profile was never touched.
        assert!(
            !other.join("vault/vault-rs.json.enc").exists(),
            "vault write escaped to the sibling profile"
        );
    }

    #[test]
    fn tails_refusals_name_every_refused_verb() {
        let refused: &[(&str, &str)] = &[
            ("vault", "key"),
            ("vault", "key migrate"),
            ("secrets", "bitwarden setup"),
            ("secrets", "bitwarden status"),
            ("secrets", "bitwarden token"),
            ("secrets", "bitwarden sync"),
            ("secrets", "bitwarden disable"),
            ("secrets", "bitwarden install"),
            ("secrets", "onepassword setup"),
            ("secrets", "onepassword status"),
            ("secrets", "onepassword token"),
            ("secrets", "onepassword sync"),
            ("egress", "install"),
            ("egress", "setup"),
            ("egress", "start"),
            ("egress", "stop"),
            ("egress", "restart"),
            ("egress", "reload"),
            ("egress", "status"),
            ("egress", "disable"),
            ("egress", "config"),
            ("browser", "close-profile"),
            ("browser", "export-signins"),
            ("computer-use", "install"),
            ("computer-use", "permissions grant"),
            ("computer-use", "screen status"),
            ("computer-use", "screen start"),
            ("computer-use", "screen stop"),
            ("computer-use", "screen install"),
            ("plugins", "install"),
            ("plugins", "search"),
            ("plugins", "browse"),
            ("plugins", "update"),
            ("plugins", "auto-update"),
            ("plugins", "adopt"),
            ("plugins", "trust-update-url"),
            ("plugins", "check-updates"),
            ("plugins", "remove"),
            ("plugins", "enable"),
            ("plugins", "disable"),
            ("plugins", "idle-tasks"),
            ("plugins", "doctor"),
            ("plugins", "pack"),
            ("plugins", "pack install"),
            ("plugins", "pack export"),
            ("plugins", "config"),
        ];
        for (cmd, verb) in refused {
            let line = tails_refusal(cmd, verb);
            assert!(
                line.starts_with(&format!(
                    "hermes {cmd} {verb} is not available in this build: "
                )),
                "{cmd} {verb}: {line}"
            );
            assert!(
                line.ends_with("Nothing was changed."),
                "{cmd} {verb}: {line}"
            );
        }
    }

    #[test]
    fn refusal_runners_exit_codes() {
        // vault add/list/rm/sources are real now (temp-home
        // coverage: vault_cli_add_list_remove_metadata_only); the
        // runners matrix here stays refusal-only.
        assert_eq!(
            run_egress(
                "default",
                EgressArgs {
                    command: Some(EgressCommand::Status { show_tokens: true })
                }
            ),
            ExitCode::FAILURE
        );
        assert_eq!(
            run_browser(
                "default",
                BrowserArgs {
                    command: Some(BrowserCommand::ExportSignins { json: true })
                }
            ),
            ExitCode::FAILURE
        );
        // connectors list and pets install are real now (see the
        // connectors_* and pet_gallery_* tests); live calls here
        // would fetch the network, so they stay out of this matrix.
        assert_eq!(
            run_plugins(
                "default",
                PluginsArgs {
                    command: Some(PluginsCommand::Search {
                        term: None,
                        json: false,
                    })
                }
            ),
            ExitCode::FAILURE
        );
        assert_eq!(
            run_secrets(
                "default",
                SecretsArgs {
                    command: Some(SecretsCommand::Bitwarden(BitwardenArgs {
                        command: Some(BitwardenCommand::Status)
                    }))
                }
            ),
            ExitCode::FAILURE
        );
        assert_eq!(
            run_computer_use(
                "default",
                ComputerUseArgs {
                    command: Some(ComputerUseCommand::Screen(ComputerUseScreenArgs {
                        command: Some(ComputerUseScreenCommand::Status { json: false })
                    }))
                }
            ),
            ExitCode::FAILURE
        );
    }

    #[test]
    fn moa_slot_coercion_matches_python() {
        use serde_json::json;
        // _coerce_bool: the non-bool/non-string fallback is Python
        // bool(value), not unconditional true.
        assert!(!moa_coerce_enabled(Some(&json!(0))));
        assert!(!moa_coerce_enabled(Some(&json!(0.0))));
        assert!(!moa_coerce_enabled(Some(&json!([]))));
        assert!(!moa_coerce_enabled(Some(&json!({}))));
        assert!(moa_coerce_enabled(Some(&json!(1))));
        assert!(moa_coerce_enabled(Some(&json!([1]))));
        assert!(moa_coerce_enabled(None));
        assert!(!moa_coerce_enabled(Some(&json!("off"))));
        // _clean_reasoning_effort over parse_reasoning_effort:
        // quoted false/disabled canonicalize to none; the dict
        // form passes its level through verbatim.
        assert_eq!(
            moa_clean_effort(Some(&json!("false"))).as_deref(),
            Some("none")
        );
        assert_eq!(
            moa_clean_effort(Some(&json!("disabled"))).as_deref(),
            Some("none")
        );
        assert_eq!(
            moa_clean_effort(Some(&json!("none"))).as_deref(),
            Some("none")
        );
        assert_eq!(
            moa_clean_effort(Some(&json!(false))).as_deref(),
            Some("none")
        );
        assert_eq!(
            moa_clean_effort(Some(&json!({"enabled": true, "effort": "fast"}))).as_deref(),
            Some("fast")
        );
        assert_eq!(
            moa_clean_effort(Some(&json!({"enabled": false, "effort": "fast"}))).as_deref(),
            Some("none")
        );
        assert_eq!(
            moa_clean_effort(Some(&json!("high"))).as_deref(),
            Some("high")
        );
        assert_eq!(moa_clean_effort(Some(&json!("bogus"))), None);
        assert_eq!(moa_clean_effort(Some(&json!(true))), None);
        // Through the slot cleaner used at seed/read time.
        let slot = moa_clean_slot(Some(&json!({
            "provider": "openai",
            "model": "gpt-old",
            "enabled": 0,
            "reasoning_effort": {"enabled": true, "effort": "fast"}
        })))
        .expect("slot");
        assert!(!slot.enabled);
        assert_eq!(slot.reasoning_effort.as_deref(), Some("fast"));
    }

    #[test]
    fn moa_configure_materializes_default_and_preserves_zero_enabled() {
        let dir = tempfile::TempDir::new().unwrap();
        let home = dir.path();
        // No default_preset key: the effective default is the only
        // preset (review). Configuring aaa must not silently make
        // aaa the default, and the seed's numeric enabled: 0 must
        // publish as enabled: false.
        write_config(
            home,
            "model:\n  provider: openai\nmoa:\n  presets:\n    review:\n      reference_models:\n        - provider: openai\n          model: gpt-old\n          enabled: 0\n      aggregator:\n        provider: anthropic\n        model: claude-old\n",
        );
        let mut queue: std::collections::VecDeque<Option<MoaSlot>> = [
            Some(picked_slot("openai", "gpt-new", None)),
            Some(picked_slot("anthropic", "claude-new", None)),
        ]
        .into();
        let mut picker = |_input: &mut std::io::Cursor<Vec<u8>>,
                          _out: &mut Vec<u8>|
         -> Result<Option<MoaSlot>, String> {
            Ok(queue.pop_front().unwrap_or(None))
        };
        let mut input = std::io::Cursor::new(b"2\n".to_vec());
        let mut out: Vec<u8> = Vec::new();
        let code = moa_configure_with_picker(home, Some("aaa"), &mut input, &mut out, &mut picker);
        assert_eq!(code, ExitCode::SUCCESS);
        let doc = crate::tui::read_profile_config(home).expect("read back");
        assert_eq!(
            doc["moa"]["default_preset"].as_str(),
            Some("review"),
            "{doc}"
        );
        assert_eq!(moa_normalize(&doc).default_preset, "review");
        let refs = doc["moa"]["presets"]["aaa"]["reference_models"]
            .as_array()
            .expect("aaa refs");
        assert_eq!(refs[0]["enabled"].as_bool(), Some(false), "{doc}");
    }

    #[test]
    fn inline_refusals_exit_failure() {
        let dir = tempfile::TempDir::new().unwrap();
        let home = dir.path();
        // proxy start is wired (F14): unsigned on a default
        // loopback bind exits 2 with the upstream hint (portal
        // login/tools and moa configure are real now; see the
        // portal_login_*, portal_tools_*, and moa_configure_*
        // tests. Live `portal` commands stay out of this matrix:
        // login would start a real device-code session, and
        // tools would fetch the live account).
        assert_eq!(
            run_proxy_at_home(
                home,
                ProxyArgs {
                    command: Some(ProxyCommand::Start {
                        provider: None,
                        host: None,
                        port: None
                    })
                }
            ),
            ExitCode::from(2)
        );
    }

    #[test]
    fn bare_head_exit_matrix() {
        // Help exits (0): secrets, egress, pets, computer-use + nested.
        assert_eq!(
            run_secrets("default", SecretsArgs { command: None }),
            ExitCode::SUCCESS,
            "bare secrets prints help and exits 0"
        );
        assert_eq!(
            run_egress("default", EgressArgs { command: None }),
            ExitCode::SUCCESS,
            "bare egress prints help and exits 0"
        );
        assert_eq!(
            run_pets("default", PetsArgs { command: None }),
            ExitCode::SUCCESS,
            "bare pets prints help and exits 0"
        );
        assert_eq!(
            run_computer_use("default", ComputerUseArgs { command: None }),
            ExitCode::SUCCESS,
            "bare computer-use prints help and exits 0"
        );
        assert_eq!(
            run_computer_use(
                "default",
                ComputerUseArgs {
                    command: Some(ComputerUseCommand::Permissions(
                        ComputerUsePermissionsArgs { command: None }
                    ))
                }
            ),
            ExitCode::SUCCESS,
            "bare permissions prints help and exits 0"
        );
        assert_eq!(
            run_computer_use(
                "default",
                ComputerUseArgs {
                    command: Some(ComputerUseCommand::Screen(ComputerUseScreenArgs {
                        command: None
                    }))
                }
            ),
            ExitCode::SUCCESS,
            "bare screen prints help and exits 0"
        );
        // Browser bare prints help and exits 2 upstream.
        assert_eq!(
            run_browser("default", BrowserArgs { command: None }),
            ExitCode::from(2),
            "bare browser prints help and exits 2"
        );
        // Default-verb bare heads refuse by name at exit 1
        // (bare connectors runs the real list now, so it stays
        // out of this matrix: it would fetch the network).
        assert_eq!(
            run_plugins("default", PluginsArgs { command: None }),
            ExitCode::FAILURE,
            "bare plugins refuses as interactive toggle"
        );
        assert_eq!(
            run_plugins(
                "default",
                PluginsArgs {
                    command: Some(PluginsCommand::Pack(PluginPackArgs { command: None }))
                }
            ),
            ExitCode::FAILURE,
            "bare pack refuses by name"
        );
        let toggle = tails_refusal("plugins", "toggle");
        assert!(toggle.contains("interactive"), "{toggle}");
        assert!(toggle.contains("toggle"), "{toggle}");
        let pack = tails_refusal("plugins", "pack");
        assert!(pack.contains("pack {install|export|show}"), "{pack}");
    }

    #[test]
    fn tails_parse_valid_pets_plugins_vault_egress() {
        use clap::Parser as _;
        for argv in [
            vec![
                "hermes", "pets", "show", "boba", "--state", "idle", "--cycle", "--once", "--mode",
                "kitty", "--scale", "1.5",
            ],
            vec!["hermes", "pets", "list", "--limit=-5"],
            vec!["hermes", "plugins", "check-updates"],
            vec!["hermes", "plugins", "check", "--json"],
            vec!["hermes", "plugins", "idle-tasks"],
            vec!["hermes", "plugins", "idle", "myplug", "--pause", "task1"],
            vec![
                "hermes",
                "plugins",
                "pack",
                "install",
                "pack.yaml",
                "--force",
            ],
            vec!["hermes", "plugins", "pack", "export", "--enabled-only"],
            vec!["hermes", "plugins", "pack", "show", "pack.yaml"],
            vec!["hermes", "plugins", "install", "myplug", "--ref", "abc123"],
            vec!["hermes", "plugins", "auto-update", "on"],
            vec!["hermes", "vault", "add", "--kind", "login"],
            vec!["hermes", "vault", "key", "migrate", "--to", "keychain"],
            vec!["hermes", "vault", "sources", "--disable", "onepassword"],
            vec!["hermes", "egress", "setup", "--tunnel-port", "8080"],
        ] {
            assert!(
                crate::Cli::try_parse_from(&argv).is_ok(),
                "valid argv must parse: {argv:?}"
            );
        }
    }

    #[test]
    fn secrets_onepassword_canonical_spelling_parses() {
        // Hexe #7 tails-C: the prescan spells the family
        // `onepassword`, so clap must accept that exact spelling
        // (explicit `name = "onepassword"` on the variant), with
        // `op`/`1password` kept as aliases. The derived
        // `oneword` spelling must NOT parse.
        use clap::Parser as _;
        for spelling in ["onepassword", "op", "1password"] {
            let argv = vec!["hermes", "secrets", spelling, "status"];
            let cli = crate::Cli::try_parse_from(&argv)
                .unwrap_or_else(|e| panic!("{spelling} must parse: {e}"));
            let Some(crate::Command::Secrets(args)) = &cli.command else {
                panic!("{spelling} must land on the secrets arm: {cli:?}");
            };
            assert_eq!(
                secrets_verb(args).as_deref(),
                Some("onepassword status"),
                "{spelling} resolves to the onepassword family"
            );
        }
        let argv = vec!["hermes", "secrets", "oneword", "status"];
        assert!(
            crate::Cli::try_parse_from(&argv).is_err(),
            "the clap-derived `oneword` spelling must not parse"
        );
    }

    #[test]
    fn tails_parse_invalid_exit2() {
        use clap::Parser as _;
        for argv in [
            vec!["hermes", "vault", "add", "--kind", "bogus"],
            vec!["hermes", "vault", "key", "migrate", "--to", "bogus"],
            vec!["hermes", "vault", "key", "migrate"],
            vec![
                "hermes",
                "vault",
                "sources",
                "--disable",
                "onepassword",
                "--enable",
                "onepassword",
            ],
            vec!["hermes", "egress", "setup", "--restart", "--no-restart"],
            vec!["hermes", "egress", "setup", "--tunnel-port", "0"],
            vec!["hermes", "egress", "setup", "--tunnel-port", "65535"],
            vec![
                "hermes",
                "plugins",
                "install",
                "myplug",
                "--no-deps",
                "--yes-deps",
            ],
            vec![
                "hermes",
                "plugins",
                "install",
                "myplug",
                "--enable",
                "--no-enable",
            ],
            vec![
                "hermes",
                "plugins",
                "enable",
                "myplug",
                "--allow-tool-override",
                "--no-allow-tool-override",
            ],
            vec![
                "hermes",
                "plugins",
                "idle-tasks",
                "--pause",
                "t1",
                "--resume",
                "t1",
            ],
            vec!["hermes", "plugins", "auto-update", "bogus"],
            vec!["hermes", "plugins", "install"],
            vec!["hermes", "plugins", "browse", "extra"],
            vec!["hermes", "plugins", "pack", "install"],
            vec!["hermes", "pets", "show", "--scale", "not-a-number"],
        ] {
            let err =
                crate::Cli::try_parse_from(&argv).expect_err("invalid argv must be a clap error");
            assert_eq!(err.exit_code(), 2, "clap exit 2 for {argv:?}: {err}");
        }
    }

    #[test]
    fn tails_valid_args_still_refuse_by_name() {
        assert_eq!(
            run_plugins(
                "default",
                PluginsArgs {
                    command: Some(PluginsCommand::Check { json: true })
                }
            ),
            ExitCode::FAILURE
        );
        assert_eq!(
            run_plugins(
                "default",
                PluginsArgs {
                    command: Some(PluginsCommand::Idle {
                        name: None,
                        pause: None,
                        resume: None,
                    })
                }
            ),
            ExitCode::FAILURE
        );
        for pack_cmd in [
            PluginPackCommand::Install {
                source: "pack.yaml".into(),
                force: false,
            },
            PluginPackCommand::Export {
                enabled_only: false,
                name: "my-hermes-pack".into(),
            },
        ] {
            assert_eq!(
                run_plugins(
                    "default",
                    PluginsArgs {
                        command: Some(PluginsCommand::Pack(PluginPackArgs {
                            command: Some(pack_cmd)
                        }))
                    }
                ),
                ExitCode::FAILURE,
                "valid pack sub-verb refuses by name"
            );
        }
        assert_eq!(
            run_pets(
                "default",
                PetsArgs {
                    command: Some(PetsCommand::Show {
                        slug: Some("boba".into()),
                        state: Some("idle".into()),
                        cycle: true,
                        once: true,
                        mode: Some("kitty".into()),
                        scale: Some(1.5),
                    })
                }
            ),
            ExitCode::FAILURE
        );
    }

    #[test]
    fn plugins_pack_show_routes_through_run_plugins() {
        let dir = tempfile::TempDir::new().unwrap();
        let pack = dir.path().join("pack.yaml");
        std::fs::write(&pack, PACK_SHOW_YAML).expect("seed pack");
        assert_eq!(
            run_plugins(
                "default",
                PluginsArgs {
                    command: Some(PluginsCommand::Pack(PluginPackArgs {
                        command: Some(PluginPackCommand::Show {
                            source: pack.to_str().unwrap().to_owned(),
                        })
                    }))
                }
            ),
            ExitCode::SUCCESS
        );
        // A missing file still fails (by load, not by refusal).
        assert_eq!(
            run_plugins(
                "default",
                PluginsArgs {
                    command: Some(PluginsCommand::Pack(PluginPackArgs {
                        command: Some(PluginPackCommand::Show {
                            source: dir.path().join("missing.yaml").to_str().unwrap().to_owned(),
                        })
                    }))
                }
            ),
            ExitCode::FAILURE
        );
    }

    #[test]
    fn tails_refusal_text_never_contains_secret_values() {
        let secret = "tok-secret-abcdef123456";
        // Runners with secret-bearing args still refuse by name, and
        // the refusal lines (the only text they emit) carry no values.
        assert_eq!(
            run_secrets(
                "default",
                SecretsArgs {
                    command: Some(SecretsCommand::Bitwarden(BitwardenArgs {
                        command: Some(BitwardenCommand::Token {
                            access_token: Some(secret.into()),
                            no_verify: false,
                        })
                    }))
                }
            ),
            ExitCode::FAILURE
        );
        assert_eq!(
            run_plugins(
                "default",
                PluginsArgs {
                    command: Some(PluginsCommand::Install {
                        identifier: secret.into(),
                        force: false,
                        ref_: None,
                        allow_removed: false,
                        no_deps: false,
                        yes_deps: false,
                        enable: false,
                        no_enable: false,
                    })
                }
            ),
            ExitCode::FAILURE
        );
        for (cmd, verb) in [
            ("secrets", "bitwarden token"),
            ("secrets", "onepassword token"),
            ("egress", "status"),
            ("egress", "setup"),
            ("vault", "key migrate"),
            ("vault", "key"),
            ("plugins", "install"),
            ("plugins", "check-updates"),
            ("plugins", "pack install"),
            ("browser", "export-signins"),
        ] {
            let line = tails_refusal(cmd, verb);
            assert!(!line.contains(secret), "secret leaked in {line}");
            assert!(!line.contains("tok-secret"), "secret leaked in {line}");
        }
    }

    /// F19: the CLI status/doctor/permissions-status verbs report
    /// the same snapshot the dashboard serves
    /// (`computer_use_status_at`), one probe per call: success only
    /// for valid readiness, exit 1 on a malformed report, the
    /// two-line hint when no binary resolves, and the honest
    /// config error for a plugin backend. Install/grant/screen
    /// stay refused. Env mutation is serialized and restored
    /// before any assertion probes again.
    #[cfg(unix)]
    #[test]
    fn computer_use_text_lines_strip_control_characters() {
        let snapshot = serde_json::json!({
            "installed": true,
            "version": "0.20.0\u{1b}[31m\nForged version",
            "platform": "linux",
            "checks": [
                {"label": "driver\u{1b}", "status": "ok", "message": "fine\nForged line"}
            ],
            "error": "backend bad\u{7}name"
        });
        let lines = computer_use_doctor_lines(&snapshot, &[], &[]);
        let joined = lines.join("\n");
        assert!(
            joined.chars().all(|c| !c.is_control() || c == '\n'),
            "no control characters survive in text lines: {lines:?}"
        );
        assert!(
            joined.contains("cua-driver: 0.20.0 [31m Forged version"),
            "{lines:?}"
        );
        assert!(
            joined.contains("driver: ok — fine Forged line"),
            "{lines:?}"
        );
        assert!(joined.contains("backend bad name"), "{lines:?}");
    }

    #[cfg(unix)]
    #[test]
    fn cua_cli_reports_existing_dashboard_probe() {
        use std::os::unix::fs::PermissionsExt as _;
        static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _guard = ENV_LOCK.lock().expect("env lock");
        let dir = tempfile::TempDir::new().unwrap();
        let home = dir.path().join("profile");
        std::fs::create_dir_all(&home).expect("profile dir");
        let bin = dir.path().join("cua-driver");
        let calls = dir.path().join("calls.log");
        let write_driver = |doctor_out: &str| {
            let script = concat!(
                "#!/bin/sh\n",
                "printf '%s\\n' \"$*\" >> '__CALLS__'\n",
                "if [ \"$1\" = \"--version\" ]; then echo \"cua-driver 0.20.0\"; exit 0; fi\n",
                "if [ \"$1\" = \"doctor\" ]; then echo '__DOCTOR__'; exit 0; fi\n",
                "exit 1\n",
            )
            .replace("__CALLS__", &calls.display().to_string())
            .replace("__DOCTOR__", doctor_out);
            std::fs::write(&bin, script).expect("fake driver");
            let mut mode = std::fs::metadata(&bin).expect("meta").permissions();
            mode.set_mode(0o755);
            std::fs::set_permissions(&bin, mode).expect("chmod");
        };
        let call_count = |needle: &str| -> usize {
            std::fs::read_to_string(&calls)
                .map(|text| text.lines().filter(|line| *line == needle).count())
                .unwrap_or(0)
        };
        let old_override = std::env::var_os("HERMES_CUA_DRIVER_CMD");
        // SAFETY: ENV_LOCK serializes this test's env mutation and
        // the original is restored below before the guard drops.
        unsafe {
            std::env::set_var("HERMES_CUA_DRIVER_CMD", &bin);
        }
        // Ready driver.
        write_driver(r#"{"ok":true,"probes":[{"label":"driver","status":"ok","message":"fine"}]}"#);
        let _ = std::fs::remove_file(&calls);
        let status_report =
            computer_use_report_at_home(&home, ComputerUseProbe::Status, false, &[], &[])
                .expect("status report");
        let status_doctor_calls = call_count("doctor --json");
        let status_version_calls = call_count("--version");
        let _ = std::fs::remove_file(&calls);
        let doctor_json_report =
            computer_use_report_at_home(&home, ComputerUseProbe::Doctor, true, &[], &[])
                .expect("doctor json report");
        let doctor_json_calls = call_count("doctor --json");
        let perm_json_report =
            computer_use_report_at_home(&home, ComputerUseProbe::PermissionsStatus, true, &[], &[])
                .expect("permissions json report");
        let doctor_lines_report =
            computer_use_report_at_home(&home, ComputerUseProbe::Doctor, false, &[], &[])
                .expect("doctor lines report");
        let filtered_in_report = computer_use_report_at_home(
            &home,
            ComputerUseProbe::Doctor,
            true,
            &["driver".to_owned()],
            &[],
        )
        .expect("doctor include report");
        let filtered_out_report = computer_use_report_at_home(
            &home,
            ComputerUseProbe::Doctor,
            true,
            &["nope".to_owned()],
            &[],
        )
        .expect("doctor include-miss report");
        // Malformed doctor report: no usable readiness.
        write_driver("not-json");
        let malformed_status_report =
            computer_use_report_at_home(&home, ComputerUseProbe::Status, false, &[], &[])
                .expect("malformed status report");
        let malformed_doctor_report =
            computer_use_report_at_home(&home, ComputerUseProbe::Doctor, true, &[], &[])
                .expect("malformed doctor report");
        // No binary resolves.
        // SAFETY: see the ENV_LOCK note at the first mutation.
        unsafe {
            std::env::set_var("HERMES_CUA_DRIVER_CMD", "/nonexistent/cua-driver");
        }
        let missing_report =
            computer_use_report_at_home(&home, ComputerUseProbe::Status, false, &[], &[])
                .expect("missing report");
        // Plugin backend selected by config: honest error, not the
        // not-installed hint.
        write_driver(r#"{"ok":true,"probes":[{"label":"driver","status":"ok","message":"fine"}]}"#);
        // SAFETY: see the ENV_LOCK note at the first mutation.
        unsafe {
            std::env::set_var("HERMES_CUA_DRIVER_CMD", &bin);
        }
        write_config(&home, "computer_use:\n  backend: other\n");
        let plugin_report =
            computer_use_report_at_home(&home, ComputerUseProbe::Status, false, &[], &[])
                .expect("plugin report");
        let install_code = run_computer_use_at_home(
            &home,
            ComputerUseArgs {
                command: Some(ComputerUseCommand::Install { upgrade: false }),
            },
        );
        let grant_code = run_computer_use_at_home(
            &home,
            ComputerUseArgs {
                command: Some(ComputerUseCommand::Permissions(
                    ComputerUsePermissionsArgs {
                        command: Some(ComputerUsePermissionsCommand::Grant),
                    },
                )),
            },
        );
        let screen_code = run_computer_use_at_home(
            &home,
            ComputerUseArgs {
                command: Some(ComputerUseCommand::Screen(ComputerUseScreenArgs {
                    command: Some(ComputerUseScreenCommand::Status { json: false }),
                })),
            },
        );
        // SAFETY: see the ENV_LOCK note at the first mutation.
        unsafe {
            match old_override {
                Some(value) => std::env::set_var("HERMES_CUA_DRIVER_CMD", value),
                None => std::env::remove_var("HERMES_CUA_DRIVER_CMD"),
            }
        }
        // Ready driver: same fields as the dashboard fixture.
        let parse = |report: &(Vec<String>, ExitCode)| -> Value {
            serde_json::from_str(&report.0.join("\n")).expect("snapshot json")
        };
        let doctor_value = parse(&doctor_json_report);
        let mut keys: Vec<&str> = doctor_value
            .as_object()
            .expect("snapshot object")
            .keys()
            .map(String::as_str)
            .collect();
        keys.sort_unstable();
        assert_eq!(
            keys,
            [
                "accessibility",
                "can_grant",
                "checks",
                "error",
                "installed",
                "platform",
                "platform_supported",
                "ready",
                "screen_recording",
                "screen_recording_capturable",
                "source",
                "version",
            ],
            "{doctor_value}"
        );
        assert_eq!(doctor_value["installed"], true, "{doctor_value}");
        assert_eq!(
            doctor_value["version"], "cua-driver 0.20.0",
            "{doctor_value}"
        );
        assert_eq!(
            doctor_value["checks"][0]["label"], "driver",
            "{doctor_value}"
        );
        assert_eq!(parse(&perm_json_report), doctor_value);
        let ready = doctor_value["ready"].as_bool();
        assert_eq!(
            doctor_json_report.1 == ExitCode::SUCCESS,
            ready == Some(true)
        );
        assert_eq!(perm_json_report.1 == ExitCode::SUCCESS, ready == Some(true));
        if std::env::consts::OS != "macos" {
            assert_eq!(ready, Some(true), "{doctor_value}");
        }
        let health_line = match ready {
            Some(true) => "health: ready",
            Some(false) => "health: not ready",
            None => "health: unknown",
        };
        assert!(
            status_report.0.iter().any(|line| line == health_line),
            "{:?}",
            status_report.0
        );
        assert!(
            status_report
                .0
                .iter()
                .any(|line| line.starts_with("platform: ")),
            "{:?}",
            status_report.0
        );
        assert_eq!(status_report.1 == ExitCode::SUCCESS, ready == Some(true));
        assert_eq!(status_doctor_calls, 1, "one doctor probe per status call");
        assert_eq!(status_version_calls, 1, "one version probe per status call");
        assert_eq!(doctor_json_calls, 1, "one doctor probe per doctor call");
        assert!(
            doctor_lines_report
                .0
                .iter()
                .any(|line| line.contains("driver")
                    && line.contains("ok")
                    && line.contains("fine")),
            "{:?}",
            doctor_lines_report.0
        );
        assert_eq!(
            parse(&filtered_in_report)["checks"]
                .as_array()
                .expect("checks")
                .len(),
            1
        );
        assert_eq!(
            parse(&filtered_out_report)["checks"]
                .as_array()
                .expect("checks")
                .len(),
            0
        );
        // Malformed report: readiness unknown, never success.
        let malformed_value = parse(&malformed_doctor_report);
        assert_eq!(malformed_value["installed"], true, "{malformed_value}");
        assert!(malformed_value["ready"].is_null(), "{malformed_value}");
        assert_eq!(
            malformed_value["checks"].as_array().expect("checks").len(),
            0,
            "{malformed_value}"
        );
        assert_eq!(malformed_doctor_report.1, ExitCode::FAILURE);
        assert_eq!(malformed_status_report.1, ExitCode::FAILURE);
        assert!(
            malformed_status_report
                .0
                .iter()
                .any(|line| line == "health: unknown"),
            "{:?}",
            malformed_status_report.0
        );
        // No binary: the exact two-line hint, exit 1.
        assert_eq!(
            missing_report.0,
            [
                "cua-driver: not installed",
                "  Run: hermes computer-use install"
            ]
        );
        assert_eq!(missing_report.1, ExitCode::FAILURE);
        // Plugin backend: the honest config error, exit 1.
        assert_eq!(plugin_report.0.len(), 1, "{:?}", plugin_report.0);
        assert!(
            plugin_report.0[0].contains("computer_use.backend is 'other'"),
            "{:?}",
            plugin_report.0
        );
        assert_eq!(plugin_report.1, ExitCode::FAILURE);
        // Lifecycle verbs stay refused by name.
        assert_eq!(install_code, ExitCode::FAILURE);
        assert_eq!(grant_code, ExitCode::FAILURE);
        assert_eq!(screen_code, ExitCode::FAILURE);
    }

    #[test]
    fn onepassword_reference_edit_does_not_resolve() {
        let dir = tempfile::TempDir::new().unwrap();
        let home = dir.path();
        // Unrelated config that must survive every edit below.
        write_config(
            home,
            "display:\n  pet:\n    slug: boba\nsecrets:\n  other: 1\n",
        );
        // A fake reference that could never resolve: success proves
        // no resolution was attempted (no HTTP, no child).
        let lines = oneword_set_lines(home, "FOO_API_KEY", "op://Private/Foo/api-key")
            .expect("set fake ref");
        let text = lines.join("\n");
        assert!(text.contains("FOO_API_KEY"), "{text}");
        assert!(text.contains("op://Private/Foo/api-key"), "{text}");
        assert!(text.contains("disabled"), "{text}");
        let cfg = crate::tui::read_profile_config(home).expect("reread");
        assert_eq!(
            cfg["secrets"]["onepassword"]["env"]["FOO_API_KEY"],
            serde_json::json!("op://Private/Foo/api-key")
        );
        assert_eq!(cfg["display"]["pet"]["slug"], serde_json::json!("boba"));
        assert_eq!(cfg["secrets"]["other"], serde_json::json!(1));

        // Bad prefix refuses without touching the mapping.
        let err = oneword_set_lines(home, "BAR_KEY", "https://example.com/x")
            .expect_err("bad prefix refuses");
        assert!(err.contains("not an op:// secret reference"), "{err}");
        // Bad names refuse.
        for bad in ["9BAD", "HAS SPACE", "", "a-b"] {
            let err = oneword_set_lines(home, bad, "op://v/i/f")
                .expect_err(format!("{bad:?} refuses").as_str());
            assert!(err.contains("not a valid env-var name"), "{bad:?}: {err}");
        }
        // Locked names refuse: the token var and launch-only keys.
        for locked in ["OP_SERVICE_ACCOUNT_TOKEN", "HERMES_HOME", "hermes_home"] {
            let err = oneword_set_lines(home, locked, "op://v/i/f")
                .expect_err(format!("{locked} refuses").as_str());
            assert!(err.contains("cannot map"), "{locked}: {err}");
        }
        let cfg = crate::tui::read_profile_config(home).expect("reread");
        assert_eq!(
            cfg["secrets"]["onepassword"]["env"]
                .as_object()
                .expect("env")
                .len(),
            1
        );

        // Second mapping, then removal round-trip.
        oneword_set_lines(home, "BAR_KEY", "  op://V/I/f  ").expect("set bar");
        let cfg = crate::tui::read_profile_config(home).expect("reread");
        assert_eq!(
            cfg["secrets"]["onepassword"]["env"]["BAR_KEY"],
            serde_json::json!("op://V/I/f"),
            "stored stripped"
        );
        let lines = oneword_remove_lines(home, "FOO_API_KEY").expect("remove");
        assert!(lines.join("\n").contains("removed mapping for FOO_API_KEY"));
        let err = oneword_remove_lines(home, "FOO_API_KEY").expect_err("missing refuses");
        assert!(err.contains("is not mapped"), "{err}");
        let cfg = crate::tui::read_profile_config(home).expect("reread");
        assert!(
            cfg["secrets"]["onepassword"]["env"]
                .get("BAR_KEY")
                .is_some()
        );
        assert!(
            cfg["secrets"]["onepassword"]["env"]
                .get("FOO_API_KEY")
                .is_none()
        );

        // Disable retains definitions (proven via re-read below).
        let lines = oneword_disable_lines(home).expect("disable");
        let text = lines.join("\n");
        assert!(text.contains("Disabled"), "{text}");
        assert!(text.contains("NOT be resolved"), "{text}");
        let cfg = crate::tui::read_profile_config(home).expect("reread");
        assert_eq!(
            cfg["secrets"]["onepassword"]["enabled"],
            serde_json::json!(false)
        );
        assert!(
            cfg["secrets"]["onepassword"]["env"]
                .get("BAR_KEY")
                .is_some()
        );
        assert_eq!(cfg["display"]["pet"]["slug"], serde_json::json!("boba"));
        assert_eq!(cfg["secrets"]["other"], serde_json::json!(1));
    }

    #[test]
    fn onepassword_reference_validators() {
        for name in ["A", "_", "_x", "A1", "a_b_c9", "OP_SERVICE_ACCOUNT_TOKEN"] {
            assert!(is_valid_env_name(name), "{name}");
        }
        for name in ["", "9", "9A", "a-b", "a b", "a.b", "café", "A$", " a", "a "] {
            assert!(!is_valid_env_name(name), "{name:?}");
        }
        assert_eq!(
            validate_op_reference("  op://Vault/Item/field  ").as_deref(),
            Ok("op://Vault/Item/field")
        );
        assert!(validate_op_reference("op://x").is_ok());
        for bad in [
            "",
            "   ",
            "op://",
            "op://   ",
            "op:/x",
            "https://x",
            "OP://x",
        ] {
            assert!(validate_op_reference(bad).is_err(), "{bad:?}");
        }
        assert!(is_launch_only_env_key("HERMES_HOME"));
        assert!(is_launch_only_env_key("hermes_home"));
        assert!(is_launch_only_env_key("GATEWAY_STATUS_REPORT_URL"));
        assert!(!is_launch_only_env_key("HOME"));
        assert!(!is_launch_only_env_key("FOO_API_KEY"));
        assert!(!is_launch_only_env_key("HERMES_HOME_EXTRA"));
    }

    #[test]
    fn onepassword_reference_display_scrubs() {
        let shown = display_op_reference("op://a\x1b[2Jb\nc\td");
        assert!(!shown.chars().any(|c| c.is_control()), "{shown:?}");
        assert!(shown.contains("op://a"), "{shown:?}");
        assert_eq!(display_op_reference("op://V/I/f"), "op://V/I/f");
    }

    #[test]
    fn onepassword_reference_non_object_sections_refuse() {
        let dir = tempfile::TempDir::new().unwrap();
        let home = dir.path();
        write_config(home, "secrets: 5\n");
        let err = oneword_set_lines(home, "A_KEY", "op://v/i/f").expect_err("scalar refuses");
        assert!(err.contains("not a mapping"), "{err}");
        write_config(home, "secrets:\n  onepassword: []\n");
        let err = oneword_set_lines(home, "A_KEY", "op://v/i/f").expect_err("list refuses");
        assert!(err.contains("not a mapping"), "{err}");
        write_config(home, "secrets:\n  onepassword:\n    env: nope\n");
        let err = oneword_set_lines(home, "A_KEY", "op://v/i/f").expect_err("env refuses");
        assert!(err.contains("not a mapping"), "{err}");
        let err = oneword_remove_lines(home, "A_KEY").expect_err("missing reports");
        assert!(err.contains("is not mapped"), "{err}");
        // Nothing wrote through any refusal.
        let cfg = crate::tui::read_profile_config(home).expect("reread");
        assert_eq!(
            cfg["secrets"]["onepassword"]["env"],
            serde_json::json!("nope")
        );
    }

    #[test]
    fn onepassword_reference_routes() {
        let dir = tempfile::TempDir::new().unwrap();
        let home = dir.path();
        let op = |command| SecretsArgs {
            command: Some(SecretsCommand::Oneword(OnewordArgs { command })),
        };
        assert_eq!(
            run_secrets_at_home(
                home,
                op(Some(OnewordCommand::Set {
                    env_var: "ROUTED_KEY".into(),
                    reference: "op://V/I/f".into(),
                }))
            ),
            ExitCode::SUCCESS
        );
        assert_eq!(
            run_secrets_at_home(
                home,
                op(Some(OnewordCommand::Set {
                    env_var: "9BAD".into(),
                    reference: "op://V/I/f".into(),
                }))
            ),
            ExitCode::FAILURE
        );
        assert_eq!(
            run_secrets_at_home(
                home,
                op(Some(OnewordCommand::Remove {
                    env_var: "ROUTED_KEY".into(),
                }))
            ),
            ExitCode::SUCCESS
        );
        assert_eq!(
            run_secrets_at_home(
                home,
                op(Some(OnewordCommand::Remove {
                    env_var: "ROUTED_KEY".into(),
                }))
            ),
            ExitCode::FAILURE
        );
        assert_eq!(
            run_secrets_at_home(home, op(Some(OnewordCommand::Disable))),
            ExitCode::SUCCESS
        );
        // Setup stays gated until the source retrieves values.
        assert_eq!(
            run_secrets_at_home(
                home,
                op(Some(OnewordCommand::Setup {
                    account: None,
                    token_env: None,
                    token: None,
                    binary_path: None,
                }))
            ),
            ExitCode::FAILURE
        );
    }

    #[test]
    fn vault_key_empty_changes_only_preference() {
        let dir = tempfile::TempDir::new().unwrap();
        let home = dir.path().join("profile-key-empty");
        std::fs::create_dir_all(&home).unwrap();

        // Status on a no-key profile reports none plus the default
        // preference and creates nothing.
        let lines = vault_key_status_lines_at_home(&home).expect("status on empty vault");
        let joined = lines.join("\n");
        assert!(joined.contains("none"), "status names no key: {joined}");
        assert!(
            joined.contains("file"),
            "status names default preference: {joined}"
        );
        assert!(
            !home.join("vault").exists(),
            "status must not create the vault directory or a key"
        );

        // Empty-vault migration updates only the preference: no key
        // file, keyref, or ciphertext appears.
        let lines = vault_key_migrate_lines_at_home(&home, "keychain")
            .expect("empty migration changes only the preference");
        let joined = lines.join("\n");
        assert!(
            joined.contains("keychain"),
            "migration names new preference: {joined}"
        );
        let doc = crate::tui::read_profile_config(&home).expect("config reads back");
        assert_eq!(
            cfg_get(&doc, &["vault", "key_storage"]).and_then(Value::as_str),
            Some("keychain")
        );
        assert!(
            !home.join("vault").exists(),
            "empty migration created vault state: {}",
            home.join("vault").display()
        );

        // Status now reports the keychain preference, still no key.
        let lines = vault_key_status_lines_at_home(&home).expect("status after preference");
        let joined = lines.join("\n");
        assert!(joined.contains("none"), "still no key: {joined}");
        assert!(joined.contains("keychain"), "preference shown: {joined}");
        assert!(!home.join("vault").exists(), "status created nothing");

        // Migrating back to file is likewise preference-only.
        let _ =
            vault_key_migrate_lines_at_home(&home, "file").expect("empty migration back to file");
        let doc = crate::tui::read_profile_config(&home).expect("config reads back");
        assert_eq!(
            cfg_get(&doc, &["vault", "key_storage"]).and_then(Value::as_str),
            Some("file")
        );
        assert!(
            !home.join("vault/vault-rs.key").exists()
                && !home.join("vault/vault-rs.keyref").exists()
                && !home.join("vault/vault-rs.json.enc").exists(),
            "no key material created on the empty path"
        );
    }
}
