//! CLI argv tails (wave 11.3): `pause`/`resume`, `monitoring`,
//! `moa`, `portal`, `proxy`, and the refused-by-name families
//! (`vault`, `secrets`, `egress`, `browser`, `connectors`,
//! `computer-use`, `pets`, `plugins`).
//!
//! Every handler here is REAL over an existing Rust surface or a
//! named refusal (the 11.1 prescan/`longtail_unavailable` floor):
//! nothing prints success for work no backing store performed.
//! Integration wires the clap arms; the `run_*` signatures below
//! are the contract (`run_<cmd>(profile, args)` resolving paths,
//! `run_<cmd>_at_home(home, args)` doing the work in tests).
//!
//! Upstream bodies: `hermes_cli/subcommands/{pause,monitoring,
//! moa,vault,secrets,egress,browser,connectors,computer_use}.py`,
//! `hermes_cli/{vault,connectors_cmd,moa_cmd,moa_config,portal_cli,
//! pets,proxy_cli}.py`, `hermes_cli/proxy/cli.py`, `agent/estop.py`.

use std::path::Path;
use std::process::ExitCode;

use clap::{Args, Subcommand};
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
// + `moa_config.normalize_moa_config`). `list`/`delete` are real
// over the `moa.*` config section; `configure` is the interactive
// curses picker and refuses by name.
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
        Some(MoaCommand::Configure { .. }) => refuse(
            "moa",
            "configure",
            "interactive MoA preset picking (the curses model picker) is not available in this build (edit `moa.presets.*` with `hermes config set` or the dashboard model settings)",
        ),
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
        },
        MoaSlot {
            provider: "openrouter".into(),
            model: "deepseek/deepseek-v4-pro".into(),
            reasoning_effort: None,
        },
    ]
}

fn moa_default_aggregator() -> MoaSlot {
    MoaSlot {
        provider: "openrouter".into(),
        model: "anthropic/claude-opus-4.8".into(),
        reasoning_effort: None,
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
    let reasoning_effort = obj
        .get("reasoning_effort")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);
    Some(MoaSlot {
        provider,
        model,
        reasoning_effort,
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

// ---------------------------------------------------------------------------
// portal — Nous Portal entry point (upstream
// `hermes_cli/portal_cli.py`). `info`/`status` report sign-in
// presence over the daemon OAuth catalog plus the configured
// model provider; Tool Gateway routing resolution, interactive
// onboarding, and browser launching refuse by name.
// ---------------------------------------------------------------------------

/// `hermes portal` arguments.
#[derive(Args, Debug)]
pub(crate) struct PortalArgs {
    #[command(subcommand)]
    pub command: Option<PortalCommand>,
}

#[derive(Subcommand, Debug)]
pub(crate) enum PortalCommand {
    /// Log in to Nous Portal + set it up (default upstream; refused here)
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
/// upstream login default, so it takes the login refusal.
pub(crate) fn run_portal_at_home(home: &Path, args: PortalArgs) -> ExitCode {
    match args.command {
        None | Some(PortalCommand::Login) => refuse(
            "portal",
            "login",
            "interactive Nous Portal onboarding (OAuth sign-in + model/tool setup) is not wired into this CLI in this build (inspect sign-in with `hermes auth list` or `hermes portal info`)",
        ),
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
        Some(PortalCommand::Open) => refuse(
            "portal",
            "open",
            "this build does not launch a desktop browser (visit https://portal.nousresearch.com/manage-subscription manually)",
        ),
        Some(PortalCommand::Tools) => refuse(
            "portal",
            "tools",
            "Tool Gateway routing resolution (subscription feature state) is not ported in this build, so routing cannot be reported honestly here",
        ),
    }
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
/// presence + model provider; Tool Gateway routing is named as
/// unavailable instead of guessed).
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
    lines.push("  Tool Gateway: routing state is not available in this build".into());
    Ok(lines)
}

// ---------------------------------------------------------------------------
// proxy — local OpenAI-compatible OAuth-aggregator proxy (upstream
// `hermes_cli/proxy/cli.py`). `providers`/`status` report the
// adapter set and sign-in presence over the daemon OAuth catalog;
// `start` (the credential-attaching forwarding server) refuses.
// ---------------------------------------------------------------------------

/// `hermes proxy` arguments.
#[derive(Args, Debug)]
pub(crate) struct ProxyArgs {
    #[command(subcommand)]
    pub command: Option<ProxyCommand>,
}

#[derive(Subcommand, Debug)]
pub(crate) enum ProxyCommand {
    /// Run the proxy in the foreground (refused here)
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
        Some(ProxyCommand::Start { .. }) => refuse(
            "proxy",
            "start",
            "the local OAuth-aggregator forwarding server (attaching your Nous/xAI credentials to client requests) is not ported in this build (`proxy status` reports sign-in presence only)",
        ),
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
                lines.push(format!("  [{key:<8}] {display} — ready"));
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
        "The forwarding server (`hermes proxy start`) is not available in this build.".into(),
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

fn refuse_bare(cmd: &str, verbs: &str) -> ExitCode {
    eprintln!("hermes {cmd}: a subcommand is required ({verbs}). Nothing was changed.");
    ExitCode::from(2)
}

const VAULT_REASON: &str = "the encrypted autofill credential vault (agent.vault_store: kinds, origins, handles, key file/keychain) has no Rust backing store in this build (hermes-browser's vault module confines profile paths only, and the browser_vault fill surface is refused by name)";
const SECRETS_REASON: &str = "external secret-source management (Bitwarden/1Password CLI install, token validation, and sync) is not wired in this build (no Rust consumer reads `secrets.bitwarden`/`secrets.onepassword` config)";
const EGRESS_REASON: &str = "the iron-proxy egress firewall (managed binary install, CA/token minting, daemon start/stop/reload) is not ported in this build, and the URL guard reads no egress allowlist config";
const BROWSER_CLOSE_REASON: &str = "closing the browser that locks your real profile has no Rust backing surface in this build (the browser supervisor only reaps browsers Hermes itself launched; there is no real-profile detect/close surface)";
const BROWSER_EXPORT_REASON: &str = "real-profile sign-in export needs the Desktop real-profile CDP snapshot surface, which is not ported in this build (cookie values are never printed by this CLI)";
const CONNECTORS_REASON: &str = "hosted Nous Portal connector accounts have no Rust portal client in this build (list/connect/rename/remove all run through the Portal gateway with a minted portal identity)";
const COMPUTER_USE_REASON: &str = "cua-driver install/status/doctor, TCC permission grants, and the Bot Desktop screen runtime are not ported in this build (hermes-browser speaks the CUA wire protocol to an already-running driver only)";
const PETS_REASON: &str = "the petdex pet store, gallery manifest, and renderer are not ported in this build (no Rust surface reads `display.pet.*`)";
const PLUGINS_REASON: &str = "plugin catalog/registry management is not wired in this build (provider plugins are not loaded by this build)";

fn refusal_reason(cmd: &str, verb: &str) -> &'static str {
    match (cmd, verb) {
        ("browser", "close-profile") => BROWSER_CLOSE_REASON,
        ("browser", "export-signins") => BROWSER_EXPORT_REASON,
        ("vault", _) => VAULT_REASON,
        ("secrets", _) => SECRETS_REASON,
        ("egress", _) => EGRESS_REASON,
        ("connectors", _) => CONNECTORS_REASON,
        ("computer-use", _) => COMPUTER_USE_REASON,
        ("pets", _) => PETS_REASON,
        ("plugins", _) => PLUGINS_REASON,
        _ => "this subcommand is not implemented in the Rust build yet",
    }
}

/// The one honest refusal line for a refused tail verb.
pub(crate) fn tails_refusal(cmd: &str, verb: &str) -> String {
    longtail_unavailable(cmd, verb, refusal_reason(cmd, verb))
}

// --- vault -----------------------------------------------------------------

/// `hermes vault` arguments (all refused; see module docs).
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
        #[arg(long)]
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
        #[arg(long)]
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
        #[arg(long)]
        to: String,
    },
}

/// `hermes vault` — refused by name (no encrypted vault store).
pub(crate) fn run_vault(_profile: &str, args: VaultArgs) -> ExitCode {
    match vault_verb(&args) {
        Some(verb) => refuse("vault", verb, VAULT_REASON),
        None => refuse_bare("vault", "add, list, rm, sources, key"),
    }
}

fn vault_verb(args: &VaultArgs) -> Option<&'static str> {
    match &args.command {
        Some(VaultCommand::Add { .. }) => Some("add"),
        Some(VaultCommand::List) => Some("list"),
        Some(VaultCommand::Rm { .. }) => Some("rm"),
        Some(VaultCommand::Sources { .. }) => Some("sources"),
        Some(VaultCommand::Key(key)) => match &key.command {
            Some(VaultKeyCommand::Migrate { .. }) => Some("key migrate"),
            None => Some("key"),
        },
        None => None,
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
    #[command(visible_aliases = ["op", "1password"])]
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

/// `hermes secrets` — refused by name (no external-manager wiring).
pub(crate) fn run_secrets(_profile: &str, args: SecretsArgs) -> ExitCode {
    match secrets_verb(&args) {
        Some(verb) => refuse("secrets", &verb, SECRETS_REASON),
        None => refuse_bare("secrets", "bitwarden ..., onepassword ..."),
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
        #[arg(long)]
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
        #[arg(long)]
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
pub(crate) fn run_egress(_profile: &str, args: EgressArgs) -> ExitCode {
    match egress_verb(&args) {
        Some(verb) => refuse("egress", verb, EGRESS_REASON),
        None => refuse_bare(
            "egress",
            "install, setup, start, stop, restart, reload, status, disable, config",
        ),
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
        None => refuse_bare("browser", "close-profile, export-signins"),
    }
}

// --- connectors --------------------------------------------------------------

/// `hermes connectors` arguments (all refused; see module docs).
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

/// `hermes connectors` — refused by name (no portal client).
pub(crate) fn run_connectors(_profile: &str, args: ConnectorsArgs) -> ExitCode {
    match connectors_verb(&args) {
        Some(verb) => refuse("connectors", verb, CONNECTORS_REASON),
        None => refuse_bare("connectors", "list, accounts, connect, rename, disconnect"),
    }
}

fn connectors_verb(args: &ConnectorsArgs) -> Option<&'static str> {
    match &args.command {
        Some(ConnectorsCommand::List) => Some("list"),
        Some(ConnectorsCommand::Accounts { .. }) => Some("accounts"),
        Some(ConnectorsCommand::Connect { .. }) => Some("connect"),
        Some(ConnectorsCommand::Rename { .. }) => Some("rename"),
        Some(ConnectorsCommand::Disconnect { .. }) => Some("disconnect"),
        None => None,
    }
}

// --- computer-use (+ screen) -------------------------------------------------

/// `hermes computer-use` arguments (all refused; see module docs).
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

/// `hermes computer-use` — refused by name (no cua-driver runtime).
pub(crate) fn run_computer_use(_profile: &str, args: ComputerUseArgs) -> ExitCode {
    match computer_use_verb(&args) {
        Some(verb) => refuse("computer-use", &verb, COMPUTER_USE_REASON),
        None => refuse_bare(
            "computer-use",
            "install, status, doctor, permissions ..., screen ...",
        ),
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

/// `hermes pets` arguments (all refused; see module docs).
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
        limit: Option<u32>,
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

/// `hermes pets` — refused by name (no petdex store/renderer).
pub(crate) fn run_pets(_profile: &str, args: PetsArgs) -> ExitCode {
    match pets_verb(&args) {
        Some(verb) => refuse("pets", verb, PETS_REASON),
        None => refuse_bare(
            "pets",
            "list, install, select, show, off, scale, remove, doctor",
        ),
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

/// Trailing verb arguments for `hermes plugins <verb> ...` (values
/// are ignored: every verb refuses by name before acting).
#[derive(Args, Debug)]
pub(crate) struct PluginVerbArgs {
    #[arg(allow_hyphen_values = true, trailing_var_arg = true)]
    pub args: Vec<String>,
}

/// `hermes plugins` arguments (all refused; see module docs).
#[derive(Args, Debug)]
pub(crate) struct PluginsArgs {
    #[command(subcommand)]
    pub command: Option<PluginsCommand>,
}

#[derive(Subcommand, Debug)]
pub(crate) enum PluginsCommand {
    /// Install a plugin from the curated catalog, a Git URL, or owner/repo
    Install(PluginVerbArgs),
    /// Search the curated Hermes plugin catalog
    Search(PluginVerbArgs),
    /// List every curated plugin catalog entry
    Browse(PluginVerbArgs),
    /// Validate a plugin directory for catalog admission
    Validate(PluginVerbArgs),
    /// Update an installed plugin
    Update(PluginVerbArgs),
    /// Show or set unattended plugin updates
    #[command(name = "auto-update", visible_alias = "autoupdate")]
    AutoUpdate(PluginVerbArgs),
    /// Adopt a self-cloned plugin dir into provenance tracking
    Adopt(PluginVerbArgs),
    /// Confirm a changed plugin update_url into the saved tag
    TrustUpdateUrl(PluginVerbArgs),
    /// Check a plugin (upstream alias-bearing verb)
    Check(PluginVerbArgs),
    /// Remove an installed plugin
    #[command(visible_aliases = ["rm", "uninstall"])]
    Remove(PluginVerbArgs),
    /// List installed plugins
    #[command(visible_alias = "ls")]
    List(PluginVerbArgs),
    /// Enable a disabled plugin
    Enable(PluginVerbArgs),
    /// Disable a plugin without removing it
    Disable(PluginVerbArgs),
    /// Show declared vs granted capabilities per plugin
    Capabilities(PluginVerbArgs),
    /// Plugin idle/update housekeeping
    Idle(PluginVerbArgs),
    /// Validate a plugin with the real runtime contracts
    Doctor(PluginVerbArgs),
    /// Declarative, shareable plugin sets (hermes-pack.yaml)
    Pack(PluginVerbArgs),
    /// Show details for a single plugin
    #[command(visible_alias = "info")]
    Show(PluginVerbArgs),
    /// View and edit a plugin's settings
    #[command(visible_aliases = ["configure", "settings"])]
    Config(PluginVerbArgs),
}

/// `hermes plugins` — refused by name (no plugin registry here).
pub(crate) fn run_plugins(_profile: &str, args: PluginsArgs) -> ExitCode {
    match plugins_verb(&args) {
        Some(verb) => refuse("plugins", verb, PLUGINS_REASON),
        None => refuse_bare(
            "plugins",
            "list, install, search, browse, validate, update, enable, disable, remove, show, doctor, ...",
        ),
    }
}

fn plugins_verb(args: &PluginsArgs) -> Option<&'static str> {
    match &args.command {
        Some(PluginsCommand::Install(_)) => Some("install"),
        Some(PluginsCommand::Search(_)) => Some("search"),
        Some(PluginsCommand::Browse(_)) => Some("browse"),
        Some(PluginsCommand::Validate(_)) => Some("validate"),
        Some(PluginsCommand::Update(_)) => Some("update"),
        Some(PluginsCommand::AutoUpdate(_)) => Some("auto-update"),
        Some(PluginsCommand::Adopt(_)) => Some("adopt"),
        Some(PluginsCommand::TrustUpdateUrl(_)) => Some("trust-update-url"),
        Some(PluginsCommand::Check(_)) => Some("check"),
        Some(PluginsCommand::Remove(_)) => Some("remove"),
        Some(PluginsCommand::List(_)) => Some("list"),
        Some(PluginsCommand::Enable(_)) => Some("enable"),
        Some(PluginsCommand::Disable(_)) => Some("disable"),
        Some(PluginsCommand::Capabilities(_)) => Some("capabilities"),
        Some(PluginsCommand::Idle(_)) => Some("idle"),
        Some(PluginsCommand::Doctor(_)) => Some("doctor"),
        Some(PluginsCommand::Pack(_)) => Some("pack"),
        Some(PluginsCommand::Show(_)) => Some("show"),
        Some(PluginsCommand::Config(_)) => Some("config"),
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
            joined.contains("routing state is not available in this build"),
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
        assert!(joined.contains("Nous Portal — ready"), "{joined}");
        assert!(
            joined.contains("forwarding server (`hermes proxy start`) is not available"),
            "{joined}"
        );
        assert!(
            !joined.contains("tok-secret"),
            "token value leaked into proxy status: {joined}"
        );
    }

    #[test]
    fn tails_refusals_name_every_refused_verb() {
        let refused: &[(&str, &str)] = &[
            ("vault", "add"),
            ("vault", "list"),
            ("vault", "rm"),
            ("vault", "sources"),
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
            ("secrets", "onepassword set"),
            ("secrets", "onepassword remove"),
            ("secrets", "onepassword sync"),
            ("secrets", "onepassword disable"),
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
            ("connectors", "list"),
            ("connectors", "accounts"),
            ("connectors", "connect"),
            ("connectors", "rename"),
            ("connectors", "disconnect"),
            ("computer-use", "install"),
            ("computer-use", "status"),
            ("computer-use", "doctor"),
            ("computer-use", "permissions status"),
            ("computer-use", "permissions grant"),
            ("computer-use", "screen status"),
            ("computer-use", "screen start"),
            ("computer-use", "screen stop"),
            ("computer-use", "screen install"),
            ("pets", "list"),
            ("pets", "install"),
            ("pets", "select"),
            ("pets", "show"),
            ("pets", "off"),
            ("pets", "scale"),
            ("pets", "remove"),
            ("pets", "doctor"),
            ("plugins", "install"),
            ("plugins", "search"),
            ("plugins", "browse"),
            ("plugins", "validate"),
            ("plugins", "update"),
            ("plugins", "auto-update"),
            ("plugins", "adopt"),
            ("plugins", "trust-update-url"),
            ("plugins", "check"),
            ("plugins", "remove"),
            ("plugins", "list"),
            ("plugins", "enable"),
            ("plugins", "disable"),
            ("plugins", "capabilities"),
            ("plugins", "idle"),
            ("plugins", "doctor"),
            ("plugins", "pack"),
            ("plugins", "show"),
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
        // Named verbs exit 1; a bare family head is a usage refusal (2).
        assert_eq!(
            run_vault(
                "default",
                VaultArgs {
                    command: Some(VaultCommand::List)
                }
            ),
            ExitCode::FAILURE
        );
        assert_eq!(
            run_vault("default", VaultArgs { command: None }),
            ExitCode::from(2)
        );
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
        assert_eq!(
            run_connectors(
                "default",
                ConnectorsArgs {
                    command: Some(ConnectorsCommand::List)
                }
            ),
            ExitCode::FAILURE
        );
        assert_eq!(
            run_pets(
                "default",
                PetsArgs {
                    command: Some(PetsCommand::Off)
                }
            ),
            ExitCode::FAILURE
        );
        assert_eq!(
            run_plugins(
                "default",
                PluginsArgs {
                    command: Some(PluginsCommand::List(PluginVerbArgs { args: vec![] }))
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
    fn inline_refusals_exit_failure() {
        let dir = tempfile::TempDir::new().unwrap();
        let home = dir.path();
        // portal login/open/tools and proxy start, moa configure refuse.
        assert_eq!(
            run_portal_at_home(home, PortalArgs { command: None }),
            ExitCode::FAILURE
        );
        assert_eq!(
            run_portal_at_home(
                home,
                PortalArgs {
                    command: Some(PortalCommand::Tools)
                }
            ),
            ExitCode::FAILURE
        );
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
            ExitCode::FAILURE
        );
        assert_eq!(
            run_moa_at_home(
                home,
                MoaArgs {
                    command: Some(MoaCommand::Configure { name: None })
                }
            ),
            ExitCode::FAILURE
        );
    }
}
