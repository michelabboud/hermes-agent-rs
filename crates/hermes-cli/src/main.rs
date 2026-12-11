//! `hermes` binary — Wave 1 CLI skeleton (package W1-E).
//!
//! Startup order mirrors the Python CLI:
//! 1. `--version`/`-V` early exit 0, before any profile/home/config work;
//! 2. `-p`/`--profile` pre-scan of raw argv (before clap parse), validated
//!    with `hermes-home`; the selected profile re-homes every later
//!    resolution;
//! 3. clap derive parse of the command tree.
//!
//! `chat` is the default subcommand. `--oneshot <prompt>` (alias
//! `--message`) runs a single turn and exits; otherwise the reedline
//! REPL runs on a `spawn_blocking` thread feeding a tokio channel
//! (matrix: reedline is blocking, so it never runs on a runtime worker).
//! Non-TTY stdin falls back to a plain line reader on the same channel
//! so piped use stays testable without a terminal. `doctor` is
//! implemented read-only; the `gateway` and `dashboard` commands are
//! real; `cron`/`model`/`setup` are not implemented and exit nonzero.
//!
//! Persistence goes through `hermes-store`'s `SessionPort` on the
//! profile's own `state.db` (created/opened by `StoreHolder`; the store
//! refuses the Python live default DB path). The transport is the real
//! OpenAI-chat wire; without a configured provider key
//! (`OPENAI_API_KEY`/`HERMES_LLM_API_KEY` in the profile `.env`, the
//! Python home's `.env` when diverted, or the shell environment) a
//! turn fails with that instruction instead of faking a reply. System-prompt
//! assembly (`hermes-context`) is not yet injected into turns; that
//! lands with the Wave 2 context assembler.

use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};

use clap::{Args, Parser, Subcommand};
use hermes_agent::{Agent, AgentConfig};
use hermes_context::{
    DEFAULT_MEMORY_CHAR_LIMIT, DEFAULT_USER_CHAR_LIMIT, MemoryTarget, PromptFacts,
    assemble_system_prompt, load_profile_memory_facts,
};
use hermes_contracts::{
    AppendMessagesRequest, EnsureSessionRequest, MessageRecord, SessionId, SessionPort,
};
use hermes_home::{HomeResolver, ProcessEnv, validate_profile_name};
use hermes_llm::{OpenAiChatConfig, OpenAiChatTransport, Transport};
use hermes_store::StoreHolder;
use hermes_tools::HermesToolRegistry;
use reedline::{DefaultPrompt, Reedline, Signal};
use tokio::sync::mpsc;

mod approval;
#[allow(dead_code)]
mod legacy_query;
#[allow(dead_code)]
mod legacy_tools;
#[allow(dead_code)]
mod legacy_trajectories;
mod tui;

use legacy_query::{LegacyClapFields, LegacyRunOptions};
use legacy_tools::ToolsetFilters;
use legacy_trajectories::{TrajectoryRecordInput, inputs_from_records};

/// Stable demo session id used by the Wave 1 chat skeleton.
const DEMO_SESSION_ID: &str = "chat-demo";

/// Char cap for SOUL.md identity text seeded into the system prompt,
/// so a huge identity file cannot flood every turn's prompt.
const SOUL_IDENTITY_CHAR_LIMIT: usize = 4000;

/// Repo checkpoint version (`VERSION` at the workspace root), shown
/// by `--version` in Python's `Hermes Agent v…` format
/// (`agent/legacy_cli.py:36`).
const REPO_VERSION: &str = include_str!("../../../VERSION");

/// True when any raw argument is `-V` or `--version` (checked before
/// profile validation, home resolution, and clap parse).
fn wants_version(args: &[String]) -> bool {
    args.iter().any(|a| a == "-V" || a == "--version")
}

/// Pre-scan raw argv for the first `-p`/`--profile` value, before clap
/// parse (Python CLI parity: the profile must re-home resolution before
/// any parsing or config load can observe the wrong home).
fn extract_profile(args: &[String]) -> Option<String> {
    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        if arg == "-p" || arg == "--profile" {
            return args.get(i + 1).cloned();
        }
        if let Some(value) = arg.strip_prefix("--profile=") {
            return Some(value.to_owned());
        }
        if !arg.starts_with("--")
            && let Some(value) = arg.strip_prefix("-p")
            && !value.is_empty()
        {
            return Some(value.to_owned());
        }
        i += 1;
    }
    None
}

#[derive(Parser, Debug)]
#[command(
    name = "hermes-agent",
    disable_version_flag = true,
    about = "Hermes Agent (Rust port)"
)]
struct Cli {
    /// Hermes profile to run under. Pre-scanned from raw argv before
    /// clap parse so profile home resolution applies everywhere.
    #[arg(
        short = 'p',
        long = "profile",
        global = true,
        value_name = "PROFILE",
        help = "Hermes profile to run under"
    )]
    profile: Option<String>,
    /// Single-turn mode without a subcommand (implies `chat`).
    #[arg(
        long = "oneshot",
        alias = "message",
        value_name = "PROMPT",
        help = "Run a single chat turn with PROMPT and exit (alias: --message)"
    )]
    oneshot: Option<String>,
    /// Query to run (same as --query). Legacy `hermes-agent` runner
    /// parity (`agent/legacy_cli.py:37`); a leading token matching a
    /// subcommand name still selects that subcommand in this merged
    /// binary.
    #[arg(value_name = "PROMPT", num_args = 0.., help = "query to run (same as --query)")]
    prompt: Vec<String>,
    /// Natural-language query to run (legacy runner, `legacy_cli.py:38`).
    #[arg(
        short = 'q',
        long = "query",
        value_name = "QUERY",
        help = "natural-language query to run"
    )]
    query: Option<String>,
    /// Model id, provider/model form (legacy runner, `legacy_cli.py:39`).
    #[arg(
        long = "model",
        value_name = "MODEL",
        help = "model id (provider/model)"
    )]
    model: Option<String>,
    /// API key for the model endpoint (legacy runner, `legacy_cli.py:40`).
    #[arg(
        long = "api-key",
        alias = "api_key",
        value_name = "API_KEY",
        help = "API key for the model endpoint"
    )]
    api_key: Option<String>,
    /// Model API base URL (legacy runner, `legacy_cli.py:41`).
    #[arg(
        long = "base-url",
        alias = "base_url",
        value_name = "BASE_URL",
        help = "model API base URL"
    )]
    base_url: Option<String>,
    /// Maximum API call iterations (legacy runner, `legacy_cli.py:42-43`).
    #[arg(
        long = "max-turns",
        alias = "max_turns",
        value_name = "MAX_TURNS",
        default_value_t = 10,
        help = "maximum API call iterations (default: 10)"
    )]
    max_turns: u64,
    /// Comma-separated toolsets to enable (legacy runner, `legacy_cli.py:44-45`).
    #[arg(
        long = "enabled-toolsets",
        alias = "enabled_toolsets",
        value_name = "ENABLED_TOOLSETS",
        help = "comma-separated toolsets to enable"
    )]
    enabled_toolsets: Option<String>,
    /// Comma-separated toolsets to disable (legacy runner, `legacy_cli.py:46-47`).
    #[arg(
        long = "disabled-toolsets",
        alias = "disabled_toolsets",
        value_name = "DISABLED_TOOLSETS",
        help = "comma-separated toolsets to disable"
    )]
    disabled_toolsets: Option<String>,
    /// List available tools and exit (legacy runner, `legacy_cli.py:48-49`).
    #[arg(
        long = "list-tools",
        alias = "list_tools",
        help = "list available tools and exit"
    )]
    list_tools: bool,
    /// Append the conversation to trajectory JSONL files (legacy runner, `legacy_cli.py:50-51`).
    #[arg(
        long = "save-trajectories",
        alias = "save_trajectories",
        help = "append the conversation to trajectory JSONL files"
    )]
    save_trajectories: bool,
    /// Save one trajectory sample to a UUID-named file (legacy runner, `legacy_cli.py:52-53`).
    #[arg(
        long = "save-sample",
        alias = "save_sample",
        help = "save one trajectory sample to a UUID-named file"
    )]
    save_sample: bool,
    /// Verbose logging (legacy runner, `legacy_cli.py:54`).
    #[arg(long = "verbose", help = "verbose logging")]
    verbose: bool,
    /// Characters shown in tool-call log previews (legacy runner, `legacy_cli.py:55-56`).
    #[arg(
        long = "log-prefix-chars",
        alias = "log_prefix_chars",
        value_name = "LOG_PREFIX_CHARS",
        default_value_t = 20,
        help = "characters shown in tool-call log previews (default: 20)"
    )]
    log_prefix_chars: usize,
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Interactive chat REPL (the default subcommand)
    Chat(ChatArgs),
    /// Gateway daemon (gateway HTTP API + dashboard on PORT_GATEWAY/PORT_DASHBOARD)
    Gateway,
    /// Dashboard web server (Python `hermes dashboard` parity: serves
    /// the dashboard on PORT_DASHBOARD and prints its URL)
    Dashboard,
    /// TUI gateway websocket server (PORT_TUI_WS)
    TuiGateway,
    /// Full-screen terminal chat TUI
    Tui,
    /// Agent Client Protocol stdio server
    Acp(AcpArgs),
    /// Cron job management
    Cron(CronArgs),
    /// Print resolved Hermes home paths for the selected profile
    Doctor,
    /// Model selection (`hermes model [<name>]`)
    Model(ModelArgs),
    /// First-run setup summary, or `setup model <name>` to save one
    Setup(SetupArgs),
    /// Self-update from remote checkpoint tags (`--check` reports
    /// without applying; default applies in the foreground)
    Update(UpdateArgs),
    /// Internal: post-update service restarter (spawned detached by
    /// `update` after a successful binary replace; not a user command)
    #[command(hide = true)]
    RestartServices(RestartServicesArgs),
}

#[derive(Args, Debug, Default)]
struct UpdateArgs {
    /// Report current vs latest without applying (Python parity:
    /// exits 0 whether or not an update is available, 1 when the
    /// update source cannot be reached)
    #[arg(long = "check", help = "report current vs latest version and exit")]
    check: bool,
    /// Reinstall even when already current (downgrades still refused)
    #[arg(long = "force", help = "reinstall even when already current")]
    force: bool,
    /// Hidden background mode: the dashboard spawns this detached
    /// with stdout/stderr redirected to `<home>/logs/hermes-update.log`
    #[arg(
        long = "background",
        hide = true,
        help = "dashboard-spawned background update"
    )]
    background: bool,
}

#[derive(Args, Debug, Default)]
struct RestartServicesArgs {
    /// Old gateway pid to wait for before starting the new gateway
    #[arg(long = "gateway-pid", value_name = "PID", hide = true)]
    gateway_pid: Option<u32>,
    /// Old tui-gateway pids (comma-separated) to wait for
    #[arg(long = "tui-pids", value_name = "PID,PID", hide = true)]
    tui_pids: Option<String>,
}

#[derive(Args, Debug, Default)]
struct ChatArgs {
    /// Run a single turn with this prompt and exit (no REPL).
    /// `--message` is accepted as an alias.
    #[arg(
        long = "oneshot",
        alias = "message",
        value_name = "PROMPT",
        help = "Run a single turn with PROMPT and exit (alias: --message)"
    )]
    oneshot: Option<String>,
}

/// `hermes cron` subcommands. Bare `hermes cron` lists jobs.
/// Verbs without a backing store surface (`run`, `edit`, and
/// the upstream status/runs/incidents/notepad/doctor/tick
/// family) are defined so `--help` is truthful; their handlers
/// print an explicit not-available notice and exit 1 — never a
/// fake success (playbook rule 1.1). Upstream create/edit flags
/// the Rust store cannot honor (`--skill`, `--script`,
/// `--workdir`, `--model`, …) are deliberately not defined:
/// clap's exit 2 on an unknown flag is the honest v1 answer.
#[derive(Args, Debug)]
struct CronArgs {
    #[command(subcommand)]
    command: Option<CronCommand>,
}

#[derive(Subcommand, Debug)]
enum CronCommand {
    /// List scheduled jobs
    List(CronListArgs),
    /// Add a job: `hermes cron create <schedule> <prompt...>`
    #[command(visible_alias = "add")]
    Create(CronCreateArgs),
    /// Pause a job by id (or unique id prefix)
    Pause(CronIdArgs),
    /// Resume a paused job
    Resume(CronIdArgs),
    /// Delete a job
    #[command(visible_alias = "remove", alias = "rm")]
    Delete(CronIdArgs),
    /// Fire a job now (not available in this build)
    Run(CronIdArgs),
    /// Edit a job (not available in this build)
    Edit(CronIdArgs),
    /// Cancel a job (not available in this build)
    Cancel(CronIdArgs),
    /// Scheduler status (not available in this build)
    Status,
    /// Recent runs (not available in this build)
    Runs,
    /// Incidents (not available in this build)
    Incidents,
    /// Notepad (not available in this build)
    Notepad,
    /// Doctor (not available in this build)
    Doctor,
    /// Tick the scheduler once (not available in this build)
    Tick,
}

#[derive(Args, Debug)]
struct CronListArgs {
    /// Include completed and error jobs
    #[arg(long = "all", help = "include completed and error jobs")]
    all: bool,
}

#[derive(Args, Debug)]
struct CronCreateArgs {
    /// Schedule (5-field cron, `every <interval>`, or a bare
    /// duration like `30m`) followed by the prompt words.
    #[arg(
        required = true,
        value_name = "SCHEDULE_AND_PROMPT",
        help = "schedule followed by the prompt"
    )]
    parts: Vec<String>,
    /// Job name
    #[arg(long = "name", value_name = "NAME", help = "job name")]
    name: Option<String>,
    /// Delivery target (`local` by default, or `platform:target`)
    #[arg(
        long = "deliver",
        value_name = "TARGET",
        help = "delivery target (local, or platform:target)"
    )]
    deliver: Option<String>,
    /// Finite fire budget (positive)
    #[arg(
        long = "repeat",
        value_name = "N",
        value_parser = clap::value_parser!(u64).range(1..),
        help = "maximum number of fires"
    )]
    repeat: Option<u64>,
    /// Create the job paused
    #[arg(long = "paused", help = "create the job paused")]
    paused: bool,
}

#[derive(Args, Debug)]
struct CronIdArgs {
    /// Job id or unique id prefix
    #[arg(value_name = "ID", help = "job id or unique id prefix")]
    id: String,
}

/// `hermes model [<name>]` (Rust extension beyond upstream's
/// interactive-picker-only grammar: a named model is saved as
/// the profile default through the same writer the TUI
/// `/model --global` arm uses).
#[derive(Args, Debug)]
struct ModelArgs {
    /// Model name to save as the profile default
    #[arg(value_name = "NAME", help = "model name to save")]
    name: Option<String>,
    /// Provider slug stored beside the model default
    #[arg(long = "provider", value_name = "SLUG", help = "provider slug")]
    provider: Option<String>,
    /// Refresh the model list (built in; nothing to fetch)
    #[arg(
        long = "refresh",
        help = "refresh the model list (built in; nothing to fetch)"
    )]
    refresh: bool,
}

/// `hermes setup [SECTION] [MODEL]`: bare prints the current
/// setup summary; `setup model <MODEL>` is the one implemented
/// section (through the TUI wizard's own transaction). Other
/// sections live only in the TUI wizard (`/setup`).
#[derive(Args, Debug)]
struct SetupArgs {
    /// Setup section
    #[arg(
        value_name = "SECTION",
        value_parser = ["status", "model", "tts", "terminal", "gateway", "tools", "telemetry", "agent"],
        help = "setup section"
    )]
    section: Option<String>,
    /// Model name for `setup model <MODEL>`
    #[arg(value_name = "MODEL", help = "model name (setup model only)")]
    model: Option<String>,
    /// Provider slug for `setup model`
    #[arg(long = "provider", value_name = "SLUG", help = "provider slug")]
    provider: Option<String>,
    /// Terminal backend for `setup model`
    #[arg(long = "terminal", value_name = "BACKEND", help = "terminal backend")]
    terminal: Option<String>,
}

#[derive(Args, Debug, Default)]
struct AcpArgs {
    /// Run the labelled echo-responder smoke server instead of the
    /// daemon-wired gateway-projection mode.
    #[arg(
        long = "echo-responder",
        help = "Run the labelled echo responder (not a model-backed agent)"
    )]
    echo_responder: bool,
}

/// `(year, month, day)` for `days` since 1970-01-01 (proleptic
/// Gregorian calendar; Howard Hinnant's civil-from-days algorithm).
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32; // [1, 12]
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// Current UTC date formatted like Python's `%A, %B %d, %Y` timestamp
/// line (e.g. `Thursday, February 29, 2024`).
fn utc_today_string() -> String {
    let days = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| (d.as_secs() / 86_400) as i64)
        .unwrap_or(0);
    format_date_string(days)
}

fn format_date_string(days: i64) -> String {
    const WEEKDAYS: [&str; 7] = [
        "Sunday",
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
    ];
    const MONTHS: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    // 1970-01-01 (day 0) was a Thursday => index 4 with Sunday first.
    let weekday = WEEKDAYS[((days.rem_euclid(7)) + 4).rem_euclid(7) as usize];
    let (year, month, day) = civil_from_days(days);
    format!(
        "{weekday}, {} {day:02}, {year}",
        MONTHS[(month - 1) as usize]
    )
}

/// Effective Rust-owned paths for one profile under the defaults
/// rule: an explicitly chosen or Rust-owned root is used as-is,
/// while the default resolution onto `~/.hermes` (the Python live
/// home, whose `state.db` this port must never open) falls back to
/// the sibling `~/.hermes-rs` root — the same degradation on every
/// command (chat, doctor, gateway, dashboard, update), so bare
/// `hermes …` with no environment set just works on a Python
/// machine. `python_root` is set exactly when the fallback applied.
struct EffectivePaths {
    root: PathBuf,
    profile_home: PathBuf,
    config: PathBuf,
    state_db: PathBuf,
    python_root: Option<PathBuf>,
}

fn effective_profile_paths<E: hermes_home::EnvSource>(
    resolver: &HomeResolver<E>,
    profile: &str,
) -> Result<EffectivePaths, String> {
    let root = resolver.hermes_root().map_err(|e| e.to_string())?;
    let profile_home = resolver.profile_home(profile).map_err(|e| e.to_string())?;
    let db_path = resolver
        .profile_state_db(profile)
        .map_err(|e| e.to_string())?;
    if is_python_live_shape(&db_path) {
        let Some(account_home) = root.parent() else {
            return Err(format!(
                "refusing to open Python live database at {} \
                 (set HERMES_HOME to a Rust-owned directory)",
                db_path.display()
            ));
        };
        let fallback_root = account_home.join(".hermes-rs");
        let fallback_home = if profile == "default" {
            fallback_root.clone()
        } else {
            fallback_root.join("profiles").join(profile)
        };
        return Ok(EffectivePaths {
            config: fallback_home.join("config.yaml"),
            state_db: fallback_home.join("state.db"),
            root: fallback_root,
            profile_home: fallback_home,
            python_root: Some(root),
        });
    }
    let config = resolver.config_path(profile).map_err(|e| e.to_string())?;
    Ok(EffectivePaths {
        root,
        profile_home,
        config,
        state_db: db_path,
        python_root: None,
    })
}

/// The one fallback notice every bare command prints when the
/// Python-live default home is diverted to `~/.hermes-rs`.
fn note_python_live_fallback(python_root: &Path, effective_root: &Path) {
    eprintln!(
        "note: {} is the Python live home; using {} for Rust data \
         (set HERMES_HOME to choose a different root)",
        python_root.display(),
        effective_root.display()
    );
}

/// Everything one chat turn needs, resolved once per invocation.
struct ChatContext {
    profile_name: String,
    profile_home: PathBuf,
    /// Resolved chat model (env > profile config > Python-home
    /// config when diverted > built-in default).
    model: String,
    /// Session this context converses in (the TUI's `/new` and
    /// `/resume` rotate a per-submit clone, never this base).
    session_id: String,
    store: Arc<StoreHolder>,
    /// Model context window in tokens when known (config pin or
    /// the built-in OpenAI table); `None` renders as unknown (`--`).
    context_length: Option<usize>,
    /// Directories scanned for the skills catalog (profile home,
    /// effective root, and the Python home when diverted).
    skills_roots: Vec<PathBuf>,
    /// Shared approval state (session grants + yolo bits); cloned
    /// contexts share the same `Arc`, so `/yolo` and grants made on
    /// one submit apply to the next.
    approvals: Arc<approval::ApprovalState>,
    /// `agent.max_turns` from the profile config when set; `None`
    /// keeps the chat path's unbounded default. Resolved once at
    /// boot (the setup wizard's value applies on the next launch).
    max_turns: Option<usize>,
    /// `agent.reasoning_effort` (canonical word or `none`); `None`
    /// when unset/unknown in config.
    reasoning_effort: Option<String>,
    /// `agent.service_tier` (`priority|ultrafast`); `None` omitted.
    service_tier: Option<String>,
    /// `display.runtime_footer.enabled` (default false).
    runtime_footer_enabled: bool,
    /// Smart approval guardian built from `auxiliary.approval`
    /// when a usable OpenAI-wire judge is configured; `None` means
    /// smart mode degrades honestly to manual prompting. Built
    /// once here (config edits apply next launch); the operator
    /// policy, breaker threshold, and judge timeout are re-read
    /// per dispatch by the gate.
    smart_judge: Option<Arc<dyn approval::SmartJudge>>,
    /// Human label for the judge (`{model} via {provider}`) shown
    /// by `/approvals`; `None` when no judge is available.
    smart_judge_label: Option<String>,
    /// Goal/loop judge transport (`auxiliary.goal_judge`) built
    /// once at boot; `None` when no usable OpenAI-wire judge is
    /// configured, in which case the TUI drivers fail closed (no
    /// continuation is ever enqueued without a verdict).
    goal_judge: Option<Arc<GoalJudgeTransport>>,
    /// `compression.enabled` resolved once at boot (upstream
    /// default `true` when the key is absent).
    compression_enabled: bool,
    /// `compression.threshold` when finite in `(0, 1]`; `None`
    /// keeps the compressor default (0.50 before the
    /// small-window floor).
    compression_threshold: Option<f64>,
    /// Shared proactive-compression failure cooldown deadline;
    /// cloned contexts share the same `Arc` so one failed attempt
    /// cools down every later turn in this process.
    proactive_cooldown: Arc<std::sync::Mutex<Option<Instant>>>,
}

fn build_chat_context(
    resolver: &HomeResolver<ProcessEnv>,
    profile: &str,
) -> Result<ChatContext, String> {
    // Default-profile home resolution lands on ~/.hermes, the Python
    // install home, whose state.db the store rightly refuses to open.
    // Degrade gracefully: keep Rust data in the sibling ~/.hermes-rs
    // root instead of failing bare `hermes` on a Python machine.
    let paths = effective_profile_paths(resolver, profile)?;
    if let Some(python_root) = &paths.python_root {
        std::fs::create_dir_all(&paths.profile_home).map_err(|e| e.to_string())?;
        note_python_live_fallback(python_root, &paths.root);
        // Layered defaults: the Rust profile's own `.env` first,
        // then the Python home's `.env` fills whatever is still
        // unset (keys only; the Python DB is never touched).
        load_profile_dotenv(&paths.profile_home);
        load_profile_dotenv(python_root);
    } else {
        resolver
            .ensure_profile_home(profile)
            .map_err(|e| e.to_string())?;
        load_profile_dotenv(&paths.profile_home);
    }
    let model = resolve_chat_model(&paths.profile_home, paths.python_root.as_deref());
    let (smart_judge, smart_judge_label) = make_smart_judge(&paths.profile_home, &model);
    let context_length =
        resolve_context_length(&paths.profile_home, paths.python_root.as_deref(), &model);
    let mut skills_roots = vec![paths.profile_home.join("skills"), paths.root.join("skills")];
    if let Some(python_root) = &paths.python_root {
        skills_roots.push(python_root.join("skills"));
    }
    skills_roots.dedup();
    let store = StoreHolder::open_own_db(&paths.state_db).map_err(|e| e.to_string())?;
    let goal_judge = make_goal_judge(&paths.profile_home, &model);
    Ok(ChatContext {
        profile_name: profile.to_owned(),
        profile_home: paths.profile_home.clone(),
        model,
        session_id: DEMO_SESSION_ID.to_owned(),
        store: Arc::new(store),
        context_length,
        skills_roots,
        approvals: Arc::new(approval::ApprovalState::from_env()),
        max_turns: config_max_turns_at(&paths.profile_home),
        reasoning_effort: config_reasoning_effort_at(&paths.profile_home),
        service_tier: config_service_tier_at(&paths.profile_home),
        runtime_footer_enabled: config_runtime_footer_at(&paths.profile_home),
        smart_judge,
        smart_judge_label,
        goal_judge,
        compression_enabled: config_compression_enabled_at(&paths.profile_home),
        compression_threshold: config_compression_threshold_at(&paths.profile_home),
        proactive_cooldown: Arc::new(std::sync::Mutex::new(None)),
    })
}

/// `agent.max_turns` from one home's `config.yaml` (positive only;
/// missing/invalid keeps the chat path unbounded).
fn config_max_turns_at(home: &Path) -> Option<usize> {
    let text = std::fs::read_to_string(home.join("config.yaml")).ok()?;
    let value = hermes_yaml::parse_yaml_to_value(&text).ok()?;
    value
        .get("agent")?
        .get("max_turns")?
        .as_u64()
        .map(|n| n as usize)
        .filter(|n| *n > 0)
}

/// `model.base_url` from one home's `config.yaml` (trimmed,
/// non-empty). This binary still speaks only the OpenAI wire; the
/// value only retargets that endpoint.
fn config_base_url_at(home: &Path) -> Option<String> {
    let text = std::fs::read_to_string(home.join("config.yaml")).ok()?;
    let value = hermes_yaml::parse_yaml_to_value(&text).ok()?;
    let base = value.get("model")?.get("base_url")?.as_str()?.trim();
    (!base.is_empty()).then(|| base.to_owned())
}

/// Canonical reasoning-effort words (upstream `VALID_REASONING_EFFORTS`
/// plus `none`); unknown config values read as unset.
const VALID_REASONING_EFFORTS: &[&str] = &[
    "none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra",
];

fn config_reasoning_effort_at(home: &Path) -> Option<String> {
    let text = std::fs::read_to_string(home.join("config.yaml")).ok()?;
    let value = hermes_yaml::parse_yaml_to_value(&text).ok()?;
    match value.get("agent")?.get("reasoning_effort")? {
        serde_json::Value::Bool(false) => Some("none".to_owned()),
        serde_json::Value::String(s) => {
            let word = s.trim().to_lowercase();
            VALID_REASONING_EFFORTS
                .contains(&word.as_str())
                .then_some(word)
        }
        _ => None,
    }
}

fn config_service_tier_at(home: &Path) -> Option<String> {
    let text = std::fs::read_to_string(home.join("config.yaml")).ok()?;
    let value = hermes_yaml::parse_yaml_to_value(&text).ok()?;
    let tier = value.get("agent")?.get("service_tier")?.as_str()?.trim();
    matches!(tier, "priority" | "ultrafast").then(|| tier.to_owned())
}

fn config_runtime_footer_at(home: &Path) -> bool {
    let Ok(text) = std::fs::read_to_string(home.join("config.yaml")) else {
        return false;
    };
    let Ok(value) = hermes_yaml::parse_yaml_to_value(&text) else {
        return false;
    };
    value
        .get("display")
        .and_then(|d| d.get("runtime_footer"))
        .and_then(|f| f.get("enabled"))
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false)
}

fn config_terminal_backend_at(home: &Path) -> String {
    let text = std::fs::read_to_string(home.join("config.yaml")).ok();
    let value = text
        .as_deref()
        .and_then(|t| hermes_yaml::parse_yaml_to_value(t).ok());
    value
        .and_then(|v| {
            v.get("terminal")?
                .get("backend")?
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
        })
        .unwrap_or_else(|| "local".to_owned())
}

/// `auxiliary.approval` block (upstream `_aux` shape): provider,
/// model, base_url, api_key, reasoning_effort — all trimmed
/// strings, empty when unset. The timeout is read per dispatch
/// by the approval gate (`approval::judge_timeout` reader).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct AuxApprovalConfig {
    provider: String,
    model: String,
    base_url: String,
    api_key: String,
    reasoning_effort: String,
}

fn config_aux_approval_at(home: &Path) -> AuxApprovalConfig {
    let text = std::fs::read_to_string(home.join("config.yaml")).ok();
    let value = text
        .as_deref()
        .and_then(|t| hermes_yaml::parse_yaml_to_value(t).ok());
    let field = |key: &str| {
        value
            .as_ref()
            .and_then(|v| v.get("auxiliary"))
            .and_then(|a| a.get("approval"))
            .and_then(|a| a.get(key))
            .and_then(serde_json::Value::as_str)
            .map(|s| s.trim().to_owned())
            .unwrap_or_default()
    };
    AuxApprovalConfig {
        provider: field("provider"),
        model: field("model"),
        base_url: field("base_url"),
        api_key: field("api_key"),
        reasoning_effort: field("reasoning_effort"),
    }
}

/// Build the smart guardian judge from `auxiliary.approval`.
/// Returns `(None, None)` — never an error — when no usable judge
/// exists: an unsupported provider (anything but empty/`auto`/
/// `openai`; this binary speaks only the OpenAI wire, and other
/// providers have no selecting factory here) warns once naming
/// the provider, and a missing API key degrades silently. `None`
/// means smart mode prompts like manual, which `/approvals`
/// reports honestly. Resolution mirrors `make_transport`:
/// model = aux model else the chat model; base_url = aux >
/// `HERMES_LLM_BASE_URL` > `model.base_url` > OpenAI endpoint;
/// key = aux api_key > `OPENAI_API_KEY` > `HERMES_LLM_API_KEY`.
/// The returned label is `{model} via {provider}` for `/approvals`.
fn make_smart_judge(
    profile_home: &Path,
    chat_model: &str,
) -> (Option<Arc<dyn approval::SmartJudge>>, Option<String>) {
    let cfg = config_aux_approval_at(profile_home);
    let provider = cfg.provider.trim().to_lowercase();
    let provider_label = if provider.is_empty() || provider == "auto" {
        "openai".to_owned()
    } else {
        provider.clone()
    };
    if !matches!(provider.as_str(), "" | "auto" | "openai") {
        eprintln!(
            "warning: approvals.mode=smart judge provider '{provider}' is not available in \
             this build (only the OpenAI wire is wired); smart prompts like manual."
        );
        return (None, None);
    }
    let key = (!cfg.api_key.trim().is_empty())
        .then(|| cfg.api_key.trim().to_owned())
        .or_else(|| {
            std::env::var("OPENAI_API_KEY")
                .ok()
                .or_else(|| std::env::var("HERMES_LLM_API_KEY").ok())
                .filter(|k| !k.trim().is_empty())
        });
    let Some(key) = key else {
        return (None, None);
    };
    let model = if cfg.model.is_empty() {
        chat_model.to_owned()
    } else {
        cfg.model.clone()
    };
    let base_url = if !cfg.base_url.is_empty() {
        cfg.base_url.clone()
    } else {
        std::env::var("HERMES_LLM_BASE_URL")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .or_else(|| config_base_url_at(profile_home))
            .unwrap_or_else(|| "https://api.openai.com/v1".to_owned())
    };
    // Reasoning off for the one-word verdict unless the operator
    // configured an effort (mirrors upstream `_verdict_reasoning`).
    let effort_word = cfg.reasoning_effort.trim().to_lowercase();
    let reasoning_effort = if VALID_REASONING_EFFORTS.contains(&effort_word.as_str()) {
        Some(effort_word)
    } else {
        Some("none".to_owned())
    };
    let transport: Arc<dyn Transport> = Arc::new(OpenAiChatTransport::new(OpenAiChatConfig::new(
        base_url,
        Some(key.into()),
        Some(model.clone()),
    )));
    let label = format!("{model} via {provider_label}");
    (
        Some(Arc::new(approval::TransportJudge::new(
            transport,
            model,
            reasoning_effort,
        ))),
        Some(label),
    )
}

/// `auxiliary.goal_judge` block (upstream `_aux` shape), read
/// with the same trimmed-string rules as `auxiliary.approval`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct AuxGoalJudgeConfig {
    provider: String,
    model: String,
    base_url: String,
    api_key: String,
    reasoning_effort: String,
}

fn config_aux_goal_judge_at(home: &Path) -> AuxGoalJudgeConfig {
    let text = std::fs::read_to_string(home.join("config.yaml")).ok();
    let value = text
        .as_deref()
        .and_then(|t| hermes_yaml::parse_yaml_to_value(t).ok());
    let field = |key: &str| {
        value
            .as_ref()
            .and_then(|v| v.get("auxiliary"))
            .and_then(|a| a.get("goal_judge"))
            .and_then(|a| a.get(key))
            .and_then(serde_json::Value::as_str)
            .map(|s| s.trim().to_owned())
            .unwrap_or_default()
    };
    AuxGoalJudgeConfig {
        provider: field("provider"),
        model: field("model"),
        base_url: field("base_url"),
        api_key: field("api_key"),
        reasoning_effort: field("reasoning_effort"),
    }
}

/// `auxiliary.<task>.timeout` when a positive finite number;
/// `None` keeps the caller's named default (upstream
/// `_goal_judge_setting` falls back on non-positive/garbage).
fn config_aux_timeout_at(home: &Path, task: &str) -> Option<f64> {
    let text = std::fs::read_to_string(home.join("config.yaml")).ok()?;
    let value = hermes_yaml::parse_yaml_to_value(&text).ok()?;
    let timeout = value
        .get("auxiliary")?
        .get(task)?
        .get("timeout")?
        .as_f64()?;
    (timeout.is_finite() && timeout > 0.0).then_some(timeout)
}

/// Default `auxiliary.goal_judge.timeout` in seconds (upstream
/// `DEFAULT_JUDGE_TIMEOUT`, goals.py).
const DEFAULT_GOAL_JUDGE_TIMEOUT_SECS: f64 = 30.0;

/// Goal/loop judge transport: the `auxiliary.goal_judge` OpenAI
/// wire with a per-call timeout. `complete_text` never panics and
/// never invents a verdict: transport errors and timeouts are
/// `Err` strings the driver records as transport failures.
struct GoalJudgeTransport {
    transport: Arc<dyn Transport>,
    model: String,
    timeout_secs: f64,
    reasoning_effort: Option<String>,
}

impl GoalJudgeTransport {
    async fn complete_text(&self, system: &str, user: &str) -> Result<String, String> {
        let mut request = hermes_llm::NormalizedRequest::new(
            self.model.clone(),
            vec![
                serde_json::json!({"role": "system", "content": system}),
                serde_json::json!({"role": "user", "content": user}),
            ],
        );
        request.reasoning_effort = self.reasoning_effort.clone();
        let timeout = Duration::from_secs_f64(self.timeout_secs.max(0.0));
        match tokio::time::timeout(timeout, self.transport.complete(&request)).await {
            Ok(Ok(response)) => Ok(response.text),
            Ok(Err(e)) => Err(e.to_string()),
            Err(_) => Err(format!(
                "goal judge timed out after {:.1}s",
                self.timeout_secs
            )),
        }
    }
}

/// Build the goal judge from `auxiliary.goal_judge`, mirroring
/// `make_smart_judge` resolution. Returns `None` — never a fake
/// transport — when the provider is not on the OpenAI wire this
/// binary speaks (with a one-time warning naming it) or when no
/// API key resolves. `None` means the goal/loop drivers fail
/// closed: turns are recorded, no continuation is enqueued.
fn make_goal_judge(profile_home: &Path, chat_model: &str) -> Option<Arc<GoalJudgeTransport>> {
    let cfg = config_aux_goal_judge_at(profile_home);
    let provider = cfg.provider.trim().to_lowercase();
    if !matches!(provider.as_str(), "" | "auto" | "openai") {
        eprintln!(
            "warning: auxiliary.goal_judge provider '{provider}' is not available in \
             this build (only the OpenAI wire is wired); goal/loop judging is unavailable."
        );
        return None;
    }
    let key = (!cfg.api_key.trim().is_empty())
        .then(|| cfg.api_key.trim().to_owned())
        .or_else(|| {
            std::env::var("OPENAI_API_KEY")
                .ok()
                .or_else(|| std::env::var("HERMES_LLM_API_KEY").ok())
                .filter(|k| !k.trim().is_empty())
        })?;
    let model = if cfg.model.is_empty() {
        chat_model.to_owned()
    } else {
        cfg.model.clone()
    };
    let base_url = if !cfg.base_url.is_empty() {
        cfg.base_url.clone()
    } else {
        std::env::var("HERMES_LLM_BASE_URL")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .or_else(|| config_base_url_at(profile_home))
            .unwrap_or_else(|| "https://api.openai.com/v1".to_owned())
    };
    let effort_word = cfg.reasoning_effort.trim().to_lowercase();
    let reasoning_effort = VALID_REASONING_EFFORTS
        .contains(&effort_word.as_str())
        .then(|| effort_word.clone());
    let transport: Arc<dyn Transport> = Arc::new(OpenAiChatTransport::new(OpenAiChatConfig::new(
        base_url,
        Some(key.into()),
        Some(model.clone()),
    )));
    Some(Arc::new(GoalJudgeTransport {
        transport,
        model,
        timeout_secs: config_aux_timeout_at(profile_home, "goal_judge")
            .unwrap_or(DEFAULT_GOAL_JUDGE_TIMEOUT_SECS),
        reasoning_effort,
    }))
}

/// `compression.enabled` from the profile config; the upstream
/// default is `true` when the key is absent (or not a bool).
fn config_compression_enabled_at(home: &Path) -> bool {
    let text = std::fs::read_to_string(home.join("config.yaml")).ok();
    let value = text
        .as_deref()
        .and_then(|t| hermes_yaml::parse_yaml_to_value(t).ok());
    value
        .as_ref()
        .and_then(|v| v.get("compression"))
        .and_then(|c| c.get("enabled"))
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(true)
}

/// `compression.threshold` when finite in `(0, 1]`; anything else
/// reads as unset (the compressor default applies).
fn config_compression_threshold_at(home: &Path) -> Option<f64> {
    let text = std::fs::read_to_string(home.join("config.yaml")).ok()?;
    let value = hermes_yaml::parse_yaml_to_value(&text).ok()?;
    let threshold = value
        .get("compression")?
        .get("threshold")?
        .as_f64()
        .filter(|t| t.is_finite() && *t > 0.0 && *t <= 1.0)?;
    Some(threshold)
}

/// Chat-path agent config: the model plus the configured
/// `agent.max_turns` cap when the profile sets one.
fn chat_agent_config(ctx: &ChatContext) -> AgentConfig {
    let mut config = AgentConfig::new(ctx.model.clone());
    if let Some(max_turns) = ctx.max_turns {
        config.max_iterations = max_turns;
    }
    config.reasoning_effort = ctx.reasoning_effort.clone();
    config.service_tier = ctx.service_tier.clone();
    config
}

/// Load the profile's own `.env` into process env for keys that are
/// not already set, mirroring Python's startup dotenv loading. This
/// is the default-value layer for terminal launches: a key or model
/// recorded in `~/.hermes-rs/.env` (or the active profile's `.env`)
/// applies without exporting anything in the shell. Explicit shell
/// environment always wins; a missing or malformed file is ignored.
fn load_profile_dotenv(profile_home: &std::path::Path) {
    let Ok(text) = std::fs::read_to_string(profile_home.join(".env")) else {
        return;
    };
    let Ok(vars) = hermes_config::parse_dotenv_layer(&text) else {
        return;
    };
    for (key, value) in vars {
        if std::env::var_os(&key).is_none() {
            unsafe {
                std::env::set_var(key, value);
            }
        }
    }
}

/// `model.default` (or string-form `model`) from one home's
/// `config.yaml`; `provider/model` kept whole unless the provider
/// is OpenAI (the only wire this binary speaks).
fn config_model_at(home: &Path) -> Option<String> {
    let text = std::fs::read_to_string(home.join("config.yaml")).ok()?;
    let value = hermes_yaml::parse_yaml_to_value(&text).ok()?;
    let model = value.get("model")?;
    match model {
        serde_json::Value::String(s) => {
            let trimmed = s.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_owned())
        }
        serde_json::Value::Object(map) => {
            let default = map.get("default")?.as_str()?.trim();
            if default.is_empty() {
                return None;
            }
            match map
                .get("provider")
                .and_then(serde_json::Value::as_str)
                .map(str::trim)
            {
                Some(provider) if !provider.is_empty() && provider != "openai" => {
                    Some(format!("{provider}/{default}"))
                }
                _ => Some(default.to_owned()),
            }
        }
        _ => None,
    }
}

/// Chat model resolution: `HERMES_LLM_MODEL` env, then the Rust
/// profile's `config.yaml`, then (only when diverted from the
/// Python-live home) that home's `config.yaml`, then the built-in
/// default.
fn resolve_chat_model(profile_home: &Path, python_root: Option<&Path>) -> String {
    if let Ok(m) = std::env::var("HERMES_LLM_MODEL") {
        let m = m.trim().to_owned();
        if !m.is_empty() {
            return m;
        }
    }
    if let Some(m) = config_model_at(profile_home) {
        return m;
    }
    if let Some(root) = python_root
        && let Some(m) = config_model_at(root)
    {
        return m;
    }
    "gpt-4o-mini".to_owned()
}

/// `model.context_length` pin from one home's `config.yaml`.
fn config_context_length_at(home: &Path) -> Option<usize> {
    let text = std::fs::read_to_string(home.join("config.yaml")).ok()?;
    let value = hermes_yaml::parse_yaml_to_value(&text).ok()?;
    value
        .get("model")?
        .get("context_length")?
        .as_u64()
        .map(|n| n as usize)
        .filter(|n| *n > 0)
}

/// Context window for the resolved model: config pin (Rust profile,
/// then Python home when diverted), else the built-in table for the
/// OpenAI models this binary speaks, else unknown.
fn resolve_context_length(
    profile_home: &Path,
    python_root: Option<&Path>,
    model: &str,
) -> Option<usize> {
    if let Some(n) = config_context_length_at(profile_home) {
        return Some(n);
    }
    if let Some(root) = python_root
        && let Some(n) = config_context_length_at(root)
    {
        return Some(n);
    }
    known_context_length(model)
}

/// Published context windows for common OpenAI chat models (the
/// only wire this binary speaks), also the TUI `/model` listing.
/// Unknown models stay unknown (`None`).
const KNOWN_MODELS: &[(&str, usize)] = &[
    ("gpt-4o-mini", 128_000),
    ("gpt-4o", 128_000),
    ("gpt-4-turbo", 128_000),
    ("gpt-4.1-mini", 128_000),
    ("gpt-4.1", 128_000),
    ("gpt-4.1-nano", 1_048_576),
    ("o1-preview", 128_000),
    ("o1-mini", 128_000),
    ("o1", 200_000),
    ("o3-mini", 200_000),
    ("o3", 200_000),
    ("o4-mini", 200_000),
];

fn known_context_length(model: &str) -> Option<usize> {
    let base = model.rsplit('/').next().unwrap_or(model);
    let base = base.strip_suffix(".gguf").unwrap_or(base);
    KNOWN_MODELS
        .iter()
        .find(|(name, _)| *name == base)
        .map(|(_, window)| *window)
}

/// Mirrors hermes-store's live-path guard shape: a `.hermes` path
/// component immediately followed by `state.db`.
fn is_python_live_shape(path: &std::path::Path) -> bool {
    let mut components = path.components().peekable();
    while let Some(component) = components.next() {
        if component.as_os_str() == ".hermes"
            && let Some(next) = components.next()
            && next.as_os_str() == "state.db"
        {
            return true;
        }
    }
    false
}

/// Real OpenAI-chat transport when a provider key is configured
/// (`OPENAI_API_KEY` or `HERMES_LLM_API_KEY`, from the shell
/// environment or the profile `.env` layering in
/// `build_chat_context`). Without a key the turn fails loudly —
/// no fake replies.
fn make_transport(model: &str, profile_home: &Path) -> Result<Arc<dyn Transport>, String> {
    let key = std::env::var("OPENAI_API_KEY")
        .or_else(|_| std::env::var("HERMES_LLM_API_KEY"))
        .ok()
        .filter(|k| !k.trim().is_empty());
    match key {
        Some(key) => {
            // Precedence: shell env, then the profile's
            // `model.base_url`, then the built-in OpenAI endpoint.
            let base_url = std::env::var("HERMES_LLM_BASE_URL")
                .ok()
                .filter(|v| !v.trim().is_empty())
                .or_else(|| config_base_url_at(profile_home))
                .unwrap_or_else(|| "https://api.openai.com/v1".to_owned());
            Ok(Arc::new(OpenAiChatTransport::new(OpenAiChatConfig::new(
                base_url,
                Some(key.into()),
                Some(model.to_owned()),
            ))))
        }
        None => Err(format!(
            "no LLM API key configured: set OPENAI_API_KEY (or HERMES_LLM_API_KEY) \
             in {} or your shell environment to chat with model {model}",
            profile_home.join(".env").display()
        )),
    }
}

/// Seed the prompt_min system row on a fresh session (Wave 2 assembler
/// replaces prompt_min). No-op once any message exists, so the system
/// row lands exactly once per session transcript.
/// Skills index text for the volatile prompt tier, discovered from
/// the context's skills roots (profile first). Empty when nothing
/// is installed or discovery fails (the turn still runs).
fn build_skills_index(ctx: &ChatContext) -> String {
    use hermes_skills::{RootTier, SkillRoot, SkillsManager};
    if ctx.skills_roots.is_empty() {
        return String::new();
    }
    let roots: Vec<SkillRoot> = ctx
        .skills_roots
        .iter()
        .enumerate()
        .map(|(index, path)| {
            SkillRoot::new(
                path.clone(),
                if index == 0 {
                    RootTier::Profile
                } else {
                    RootTier::Bundled
                },
            )
        })
        .collect();
    let bundles_dir = ctx
        .skills_roots
        .get(1)
        .and_then(|path| path.parent())
        .map(|parent| parent.join("bundles"))
        .unwrap_or_else(|| ctx.profile_home.join("bundles"));
    let Ok((manager, _report)) = SkillsManager::discover(&roots, &bundles_dir, None, None) else {
        return String::new();
    };
    let entries = manager.entries();
    if entries.is_empty() {
        return String::new();
    }
    let mut out = String::from("## Skills\n<available_skills>\n");
    for entry in entries {
        let desc: String = entry
            .description
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        let desc: String = desc.chars().take(200).collect();
        out.push_str(&format!("  - {}: {}\n", entry.name, desc.trim_end()));
    }
    out.push_str("</available_skills>");
    out
}

/// Load one profile memory target's facts for the seeded system
/// prompt, failing open per target: a missing file loads empty (no
/// error), and an unreadable or invalid-UTF-8 file yields empty facts
/// for that target only plus a stderr note, so memory trouble never
/// blocks seeding. Facts freeze into the first system row; later
/// edits to the files apply to the next new session.
fn load_seed_memory_facts(profile_home: &Path, target: MemoryTarget) -> Vec<String> {
    match load_profile_memory_facts(profile_home, target) {
        Ok(facts) => facts,
        Err(err) => {
            eprintln!(
                "note: could not read {} ({}); seeding without it",
                profile_home
                    .join("memories")
                    .join(target.file_name())
                    .display(),
                err
            );
            Vec::new()
        }
    }
}

async fn seed_system_once(
    ctx: &ChatContext,
    session_id: &SessionId,
    tool_names: &[String],
) -> Result<(), String> {
    let needs_seed = match ctx.store.load_messages(session_id).await {
        Ok(messages) => messages.is_empty(),
        Err(_) => true,
    };
    if !needs_seed {
        return Ok(());
    }
    ctx.store
        .ensure_session(EnsureSessionRequest {
            session_id: session_id.clone(),
            source: "cli".to_owned(),
            parent_session_id: None,
            model: None,
            user_id: None,
            session_key: None,
        })
        .await
        .map_err(|e| e.to_string())?;
    // SOUL.md is the profile's identity text (written by
    // `/personality`); capped so a huge file cannot flood the
    // prompt. Missing file leaves the default identity fallback.
    let identity: String = std::fs::read_to_string(ctx.profile_home.join("SOUL.md"))
        .map(|text| text.trim().chars().take(SOUL_IDENTITY_CHAR_LIMIT).collect())
        .unwrap_or_default();
    // `memory.*` gates and limits from the profile config (Python
    // `hermes_cli/config_defaults.py` spellings); absent keys keep
    // the enabled/default behavior.
    let memory_config = std::fs::read_to_string(ctx.profile_home.join("config.yaml"))
        .ok()
        .and_then(|text| hermes_yaml::parse_yaml_to_value(&text).ok())
        .and_then(|value| value.get("memory").cloned());
    let memory_enabled = memory_config
        .as_ref()
        .and_then(|m| m.get("memory_enabled"))
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(true);
    let user_profile_enabled = memory_config
        .as_ref()
        .and_then(|m| m.get("user_profile_enabled"))
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(true);
    let memory_char_limit = memory_config
        .as_ref()
        .and_then(|m| m.get("memory_char_limit"))
        .and_then(serde_json::Value::as_u64)
        .filter(|n| *n > 0)
        .map(|n| n as usize)
        .unwrap_or(DEFAULT_MEMORY_CHAR_LIMIT);
    let user_char_limit = memory_config
        .as_ref()
        .and_then(|m| m.get("user_char_limit"))
        .and_then(serde_json::Value::as_u64)
        .filter(|n| *n > 0)
        .map(|n| n as usize)
        .unwrap_or(DEFAULT_USER_CHAR_LIMIT);
    let facts = PromptFacts {
        identity,
        version: REPO_VERSION.trim().to_owned(),
        home_display: ctx.profile_home.display().to_string(),
        profile_name: ctx.profile_name.clone(),
        date: utc_today_string(),
        model: ctx.model.clone(),
        session_id: session_id.as_str().to_owned(),
        skills_index_text: build_skills_index(ctx),
        tool_names: tool_names.to_vec(),
        // Profile memory facts ride the volatile tier as data blocks;
        // a disabled target seeds empty instead of loading its file.
        memory_enabled,
        user_profile_enabled,
        memory_facts: if memory_enabled {
            load_seed_memory_facts(&ctx.profile_home, MemoryTarget::Memory)
        } else {
            Vec::new()
        },
        user_facts: if user_profile_enabled {
            load_seed_memory_facts(&ctx.profile_home, MemoryTarget::User)
        } else {
            Vec::new()
        },
        memory_char_limit,
        user_char_limit,
        ..Default::default()
    };
    ctx.store
        .append_messages(AppendMessagesRequest {
            session_id: session_id.clone(),
            messages: vec![MessageRecord {
                role: "system".to_owned(),
                content: Some(assemble_system_prompt(&facts)),
                tool_name: None,
                tool_calls: None,
                tool_call_id: None,
                timestamp: 0.0,
                message_uid: None,
            }],
        })
        .await
        .map_err(|e| e.to_string())?;
    Ok(())
}

/// Emergency-stop sentinel file name (upstream `agent/estop.py`).
pub(crate) const ESTOP_SENTINEL_NAME: &str = "ESTOP";

/// Candidate sentinel paths: the profile home plus the fleet root
/// when the profile sits under `<root>/profiles/<name>`.
pub(crate) fn estop_sentinel_paths(profile_home: &Path) -> Vec<PathBuf> {
    let mut paths = vec![profile_home.join(ESTOP_SENTINEL_NAME)];
    if let Some(profiles_dir) = profile_home.parent()
        && profiles_dir.file_name().is_some_and(|n| n == "profiles")
        && let Some(root) = profiles_dir.parent()
    {
        let root_path = root.join(ESTOP_SENTINEL_NAME);
        if !paths.contains(&root_path) {
            paths.push(root_path);
        }
    }
    paths
}

/// Whether the emergency stop is engaged; a stat error on an
/// existing candidate fails safe to engaged (upstream parity).
pub(crate) fn estop_is_engaged(profile_home: &Path) -> bool {
    estop_sentinel_paths(profile_home)
        .iter()
        .any(|path| match std::fs::metadata(path) {
            Ok(_) => true,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
            Err(_) => path.exists(),
        })
}

/// Reason recorded in the sentinel, when readable JSON.
pub(crate) fn estop_reason(profile_home: &Path) -> Option<String> {
    for path in estop_sentinel_paths(profile_home) {
        if let Ok(text) = std::fs::read_to_string(&path) {
            if let Ok(value) = serde_json::from_str::<serde_json::Value>(&text)
                && let Some(reason) = value.get("reason").and_then(serde_json::Value::as_str)
                && !reason.is_empty()
            {
                return Some(reason.to_owned());
            }
            return None;
        }
    }
    None
}

/// Exact paused notice shown when a new turn is refused.
pub(crate) fn estop_paused_notice(profile_home: &Path) -> String {
    match estop_reason(profile_home) {
        Some(reason) => format!(
            "Hermes is paused ({reason}). New work is on hold; run /pause off to pick things back up."
        ),
        None => "Hermes is paused. New work is on hold; run /pause off to pick things back up."
            .to_owned(),
    }
}

/// Engage the emergency stop: write the JSON sentinel (reason +
/// engaged_at) to every candidate, touching on write failure.
pub(crate) fn estop_engage(profile_home: &Path, reason: &str) -> Result<(), String> {
    let engaged_at = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0);
    let body = format!(
        "{{\n  \"reason\": {},\n  \"engaged_at\": {engaged_at}\n}}\n",
        serde_json::to_string(reason).unwrap_or_else(|_| "\"\"".to_owned())
    );
    let mut first_err: Option<String> = None;
    for path in estop_sentinel_paths(profile_home) {
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Err(e) = std::fs::write(&path, &body) {
            // Still mark engaged with an empty sentinel.
            let _ = std::fs::write(&path, "");
            if first_err.is_none() {
                first_err = Some(e.to_string());
            }
        }
    }
    match first_err {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// Disengage everywhere; true when any sentinel was removed.
pub(crate) fn estop_disengage(profile_home: &Path) -> bool {
    let mut removed = false;
    for path in estop_sentinel_paths(profile_home) {
        if std::fs::remove_file(&path).is_ok() {
            removed = true;
        }
    }
    removed
}

/// The CLI turn registry: the real file tools plus the terminal
/// tool (Python's default toolsets include both; set
/// `HERMES_NO_TERMINAL_TOOL=1` to omit the terminal).
fn terminal_tool_allowed(backend: &str) -> bool {
    backend.trim().eq_ignore_ascii_case("local")
}

static TERMINAL_BACKEND_NOTICE: std::sync::Once = std::sync::Once::new();

fn cli_tool_registry(
    skills_roots: &[PathBuf],
    profile_home: &Path,
) -> Result<Arc<HermesToolRegistry>, String> {
    let registry = Arc::new(HermesToolRegistry::new());
    registry.register_file_read().map_err(|e| e.to_string())?;
    registry.register_file_tools().map_err(|e| e.to_string())?;
    registry
        .register_search_files()
        .map_err(|e| e.to_string())?;
    registry
        .register_skill_view(skills_roots.to_vec())
        .map_err(|e| e.to_string())?;
    register_memory_tool(&registry, profile_home).map_err(|e| e.to_string())?;
    let backend = config_terminal_backend_at(profile_home);
    if std::env::var("HERMES_NO_TERMINAL_TOOL").as_deref() != Ok("1") {
        if terminal_tool_allowed(&backend) {
            registry.register_terminal().map_err(|e| e.to_string())?;
        } else {
            TERMINAL_BACKEND_NOTICE.call_once(|| {
                eprintln!(
                    "notice: terminal.backend is '{backend}', not 'local'; the terminal tool is not registered in this build (fail closed)."
                );
            });
        }
    }
    Ok(registry)
}

/// Register the real `memory` tool (add/remove/patch over
/// `MemoryStore`, fresh load per call so disk stays truth).
fn register_memory_tool(
    registry: &HermesToolRegistry,
    profile_home: &Path,
) -> hermes_contracts::ContractsResult<()> {
    let memories_dir = profile_home.join("memories");
    let spec = hermes_contracts::ToolSpec {
        name: "memory".to_owned(),
        description: "Add, patch, or remove a curated memory entry. target 'memory' = your personal notes; 'user' = who the user is. action add needs content; remove/patch need old_text (a substring of the entry).".to_owned(),
        parameters: serde_json::json!({
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["add", "remove", "patch"]},
                "target": {"type": "string", "enum": ["memory", "user"], "default": "memory"},
                "content": {"type": "string"},
                "old_text": {"type": "string"}
            },
            "required": ["action"]
        }),
    };
    let handler = hermes_tools::handler_fn(move |args: serde_json::Value| {
        let dir = memories_dir.clone();
        async move { Ok(memory_tool_payload(&dir, &args)) }
    });
    registry.register_with_handler(spec, handler)
}

fn memory_tool_payload(dir: &Path, args: &serde_json::Value) -> serde_json::Value {
    use hermes_context::{MemoryCaps, MemoryStore};
    let action = args
        .get("action")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");
    let target = match args.get("target").and_then(serde_json::Value::as_str) {
        Some("user") => MemoryTarget::User,
        _ => MemoryTarget::Memory,
    };
    let content = args
        .get("content")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("")
        .trim();
    let old_text = args
        .get("old_text")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("")
        .trim();
    let caps = MemoryCaps::for_target(target);
    let path = dir.join(target.file_name());
    let mut store = MemoryStore::file_backed(target, caps, &path);
    if let Err(e) = store.load() {
        return serde_json::json!({"success": false, "error": format!("memory load failed: {e}")});
    }
    let result = match action {
        "add" => {
            if content.is_empty() {
                return serde_json::json!({"success": false, "error": "Content is required for 'add' action."});
            }
            store
                .add(content)
                .map(|outcome| serde_json::json!({"success": true, "added": outcome.added}))
        }
        "remove" => {
            if old_text.is_empty() {
                return serde_json::json!({"success": false, "error": "'remove' needs old_text."});
            }
            store
                .remove(old_text)
                .map(|_| serde_json::json!({"success": true}))
        }
        "patch" => {
            if old_text.is_empty() || content.is_empty() {
                return serde_json::json!({"success": false, "error": "'patch' needs old_text and content."});
            }
            let Some(entry) = store
                .entries()
                .iter()
                .find(|e| e.contains(old_text))
                .cloned()
            else {
                return serde_json::json!({"success": false, "error": format!("No entry matched '{old_text}'.")});
            };
            let patched = entry.replacen(old_text, content, 1);
            match store.remove(old_text).and_then(|_| store.add(&patched)) {
                Ok(_) => Ok(serde_json::json!({"success": true})),
                Err(e) => Err(e),
            }
        }
        _ => {
            return serde_json::json!({"success": false, "error": format!("unknown memory action '{action}'")});
        }
    };
    match result {
        Ok(payload) => {
            let mut payload = payload;
            payload["entries"] = serde_json::json!(store.entries());
            payload
        }
        Err(e) => serde_json::json!({"success": false, "error": e.to_string()}),
    }
}

/// Group registered tool definitions by Python toolset name for the
/// TUI banner (`file`/`terminal`; anything else lands in `other`).
/// Toolsets and tools are sorted, matching Python's banner order.
fn cli_tool_groups(definitions: &[serde_json::Value]) -> Vec<(String, Vec<String>)> {
    let mut groups: std::collections::BTreeMap<String, Vec<String>> =
        std::collections::BTreeMap::new();
    for definition in definitions {
        let Some(name) = definition["function"]["name"].as_str() else {
            continue;
        };
        let toolset = match name {
            "read_file" | "write_file" | "patch" | "search_files" => "file",
            "terminal" => "terminal",
            "skill_view" => "skills",
            _ => "other",
        };
        groups
            .entry(toolset.to_owned())
            .or_default()
            .push(name.to_owned());
    }
    for tools in groups.values_mut() {
        tools.sort();
    }
    groups.into_iter().collect()
}

/// Wrap the concrete CLI registry in the approval gate. The gate
/// lives only here (hermes-cli): hermes-agent/tools/contracts are
/// untouched, and the agent loop sees an ordinary `ToolRegistry`.
fn gated_registry(
    ctx: &ChatContext,
    inner: Arc<HermesToolRegistry>,
    prompt: Arc<dyn hermes_security::ApprovalPrompt>,
    cancel: Option<hermes_agent::CancellationToken>,
) -> Arc<dyn hermes_contracts::ToolRegistry> {
    let base_dir = inner.base_dir().to_path_buf();
    let mut registry = approval::GatedRegistry::new(
        inner,
        prompt,
        ctx.approvals.clone(),
        ctx.profile_home.clone(),
        base_dir,
        SessionId::new(ctx.session_id.clone()),
        cancel,
    );
    if let Some(judge) = &ctx.smart_judge {
        registry = registry.with_judge(judge.clone());
    }
    Arc::new(registry)
}

async fn run_one_turn(ctx: &ChatContext, user_text: &str) -> Result<String, String> {
    // REPL/oneshot have no prompt surface: the gate runs with a
    // DenyPrompt (fail closed). Safe commands run; Ask/Dangerous
    // commands are BLOCKED. This deliberately diverges from the
    // Python legacy runner's trusted-local auto-approve: without a
    // human at a prompt, nothing dangerous runs. In smart mode a
    // guardian APPROVE still runs and a guardian DENY blocks at
    // once, but an ESCALATE has no card to escalate to and blocks
    // fail-closed like any other Ask here.
    run_turn_with(
        ctx,
        user_text,
        &[],
        make_transport(&ctx.model, &ctx.profile_home)?,
        gated_registry(
            ctx,
            cli_tool_registry(&ctx.skills_roots, &ctx.profile_home)?,
            Arc::new(hermes_security::DenyPrompt),
            None,
        ),
        chat_agent_config(ctx),
        None,
        None,
    )
    .await
}

/// Cooldown after a failed (or no-progress) proactive
/// compression attempt, in seconds (upstream
/// `_SUMMARY_FAILURE_COOLDOWN_SECONDS`, context_compressor.py).
const PROACTIVE_COMPRESS_FAILURE_COOLDOWN_SECS: u64 = 600;

/// Whether a proactive-compression cooldown is still armed.
fn proactive_cooldown_armed(ctx: &ChatContext) -> bool {
    let guard = ctx
        .proactive_cooldown
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    guard.is_some_and(|at| {
        at.elapsed() < Duration::from_secs(PROACTIVE_COMPRESS_FAILURE_COOLDOWN_SECS)
    })
}

fn arm_proactive_cooldown(ctx: &ChatContext) {
    let mut guard = ctx
        .proactive_cooldown
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    *guard = Some(Instant::now());
}

fn clear_proactive_cooldown(ctx: &ChatContext) {
    let mut guard = ctx
        .proactive_cooldown
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    *guard = None;
}

/// One proactive compression attempt before a TUI turn (R5
/// Spec A): estimate the stored transcript, and only when it
/// crosses the compressor threshold summarize the middle with
/// the turn's own transport and persist it via
/// `compress_middle` — the exact mechanism manual `/compress`
/// uses. Every failure arms the cooldown, warns on stderr, and
/// proceeds uncompressed: the turn must never fail because
/// compaction did. One attempt per turn by construction (this
/// is straight-line code, no loop). Tool schemas are not
/// counted in the estimate (documented under-estimate; the
/// small-window threshold floor is 75% regardless).
async fn maybe_proactive_compress(ctx: &ChatContext, user_text: &str, transport: &dyn Transport) {
    if !ctx.compression_enabled {
        return;
    }
    let Some(context_length) = ctx.context_length else {
        return;
    };
    if proactive_cooldown_armed(ctx) {
        return;
    }
    let compressor =
        match hermes_context::ContextCompressor::new(hermes_context::CompressorConfig {
            context_length,
            threshold_percent: ctx.compression_threshold.unwrap_or(0.50),
            ..hermes_context::CompressorConfig::default()
        }) {
            Ok(compressor) => compressor,
            Err(_) => return,
        };
    let session_id = SessionId::new(ctx.session_id.clone());
    let messages = match ctx.store.load_messages(&session_id).await {
        Ok(messages) => messages,
        Err(e) => {
            arm_proactive_cooldown(ctx);
            eprintln!("warning: proactive compression skipped: {e}");
            return;
        }
    };
    let estimate = hermes_context::estimate_messages_tokens_rough(&messages)
        + hermes_context::estimate_tokens_rough(user_text);
    if !compressor.should_compress(Some(estimate)) {
        return;
    }
    // Mirrors the manual guard: too few rows to have a middle.
    if messages.len() <= tui::COMPRESS_KEEP_LAST + 2 {
        return;
    }
    if !compressor.has_content_to_compress(&messages) {
        return;
    }
    let Some((carrier_idx, tail_start)) = tui::compress_window(&messages, tui::COMPRESS_KEEP_LAST)
    else {
        return;
    };
    let mut excerpt = String::new();
    for message in &messages[carrier_idx..tail_start] {
        excerpt.push_str(&format!(
            "{}: {}\n\n",
            message.role,
            tui::clip_chars(message.content.as_deref().unwrap_or(""), 2_000)
        ));
    }
    let prompt = tui::compress_prompt_for(excerpt.trim(), None);
    let request = hermes_llm::NormalizedRequest::new(
        ctx.model.clone(),
        vec![serde_json::json!({"role": "user", "content": prompt})],
    );
    let summary = match transport.complete(&request).await {
        Ok(response) => response.text,
        Err(e) => {
            arm_proactive_cooldown(ctx);
            eprintln!("warning: proactive compression skipped: {e}");
            return;
        }
    };
    let summary = summary.trim();
    if summary.is_empty() {
        arm_proactive_cooldown(ctx);
        eprintln!("warning: proactive compression skipped: model returned an empty summary");
        return;
    }
    let carrier = format!("[Context compressed]\n{summary}");
    match ctx
        .store
        .compress_middle(&session_id, tui::COMPRESS_KEEP_LAST, &carrier)
    {
        // No-progress (the window moved under us): arm the
        // cooldown so the next turns do not re-pay for the
        // same summarizer call, and proceed uncompressed.
        Ok(0) => arm_proactive_cooldown(ctx),
        Ok(_) => clear_proactive_cooldown(ctx),
        Err(e) => {
            arm_proactive_cooldown(ctx);
            eprintln!("warning: proactive compression skipped: {e}");
        }
    }
}

/// One turn plus the rough token estimate of the stored session
/// transcript afterwards (the TUI status bar's `ctx` segment).
/// `observer`, when set, receives live text/tool fragments;
/// `cancel`, when set, interrupts the turn at the next boundary.
async fn run_one_turn_with_usage(
    ctx: &ChatContext,
    user_text: &str,
    images: &[PathBuf],
    observer: Option<Arc<dyn hermes_agent::TurnObserver>>,
    cancel: Option<hermes_agent::CancellationToken>,
    approval_prompt: Option<Arc<dyn hermes_security::ApprovalPrompt>>,
) -> Result<(String, Option<usize>), String> {
    if estop_is_engaged(&ctx.profile_home) {
        return Err(estop_paused_notice(&ctx.profile_home));
    }
    let concrete = cli_tool_registry(&ctx.skills_roots, &ctx.profile_home)?;
    let registry: Arc<dyn hermes_contracts::ToolRegistry> = match approval_prompt {
        Some(prompt) => gated_registry(ctx, concrete, prompt, cancel.clone()),
        None => concrete,
    };
    // One transport serves both the proactive summarizer (when
    // the stored transcript crosses the threshold) and the turn
    // itself; the summarizer never fails the turn (see
    // `maybe_proactive_compress`).
    let transport = make_transport(&ctx.model, &ctx.profile_home)?;
    maybe_proactive_compress(ctx, user_text, transport.as_ref()).await;
    let reply = run_turn_with(
        ctx,
        user_text,
        images,
        transport,
        registry,
        chat_agent_config(ctx),
        observer,
        cancel,
    )
    .await?;
    let session_id = SessionId::new(ctx.session_id.clone());
    let used = ctx
        .store
        .load_messages(&session_id)
        .await
        .ok()
        .map(|messages| hermes_context::estimate_messages_tokens_rough(&messages));
    Ok((reply, used))
}

/// One turn with caller-built transport/registry/config (chat path
/// defaults above; the legacy runner path applies flag overrides).
#[allow(clippy::too_many_arguments)] // turn-builder bundle mirrors prior call shape
async fn run_turn_with(
    ctx: &ChatContext,
    user_text: &str,
    images: &[PathBuf],
    transport: Arc<dyn Transport>,
    registry: Arc<dyn hermes_contracts::ToolRegistry>,
    agent_cfg: AgentConfig,
    observer: Option<Arc<dyn hermes_agent::TurnObserver>>,
    cancel: Option<hermes_agent::CancellationToken>,
) -> Result<String, String> {
    let session_id = SessionId::new(ctx.session_id.clone());
    let tool_names: Vec<String> = registry.list().iter().map(|s| s.name.clone()).collect();
    seed_system_once(ctx, &session_id, &tool_names).await?;
    let mut agent = Agent::new(transport, ctx.store.clone(), registry, agent_cfg);
    if let Some(observer) = observer {
        agent = agent.with_observer(observer);
    }
    if let Some(token) = cancel {
        agent = agent.with_cancel_token(token);
    }
    let result = agent
        .run_conversation_with_images(&session_id, user_text, images)
        .await
        .map_err(|e| e.to_string())?;
    result
        .final_response
        .ok_or_else(|| "turn produced no final response".to_owned())
}

fn is_exit_command(line: &str) -> bool {
    matches!(line.trim(), "exit" | "quit" | "/exit" | "/quit")
}

/// Blocking producer: reedline on a TTY, plain stdin lines otherwise.
/// Runs inside `spawn_blocking`; closes the channel at EOF/exit so the
/// async consumer loop ends without needing a cancellation path.
fn produce_lines(tx: mpsc::Sender<String>) {
    use std::io::BufRead;
    if std::io::stdin().is_terminal() {
        let mut editor = Reedline::create();
        let prompt = DefaultPrompt::default();
        loop {
            match editor.read_line(&prompt) {
                Ok(Signal::Success(line)) => {
                    if is_exit_command(&line) {
                        break;
                    }
                    if line.trim().is_empty() {
                        continue;
                    }
                    if tx.blocking_send(line).is_err() {
                        break;
                    }
                }
                Ok(Signal::CtrlC(_)) => continue,
                Ok(Signal::CtrlD) => break,
                Ok(_) => continue,
                Err(_) => break,
            }
        }
    } else {
        let stdin = std::io::stdin();
        for line in stdin.lock().lines() {
            let Ok(line) = line else { break };
            if is_exit_command(&line) {
                break;
            }
            if tx.blocking_send(line).is_err() {
                break;
            }
        }
    }
}

async fn run_repl(ctx: &ChatContext) -> Result<(), String> {
    if std::io::stdin().is_terminal() {
        println!(
            "hermes-agent — profile {} ready; type a message, /exit or Ctrl-D to quit",
            ctx.profile_name
        );
    }
    let (tx, mut rx) = mpsc::channel::<String>(32);
    let producer = tokio::task::spawn_blocking(move || produce_lines(tx));
    while let Some(line) = rx.recv().await {
        let text = line.trim().to_owned();
        if text.is_empty() || is_exit_command(&text) {
            continue;
        }
        if text == "/help" {
            println!(
                "commands:\n  /help   show this help\n  /exit   quit (or Ctrl-D)\n  anything else is sent to the model"
            );
            continue;
        }
        if text.starts_with('/') {
            eprintln!("error: unknown command: {text} (try /help)");
            continue;
        }
        match run_one_turn(ctx, &text).await {
            Ok(reply) => println!("{reply}"),
            Err(e) => eprintln!("error: {e}"),
        }
    }
    let _ = producer.await;
    Ok(())
}

/// Read-only doctor: resolve and print the selected profile's
/// effective Rust paths (the same defaults every other command
/// uses, Python-live fallback included). Creates nothing and opens
/// no database (paths are printed, not used).
fn run_doctor(profile: &str) -> Result<(), String> {
    let resolver = HomeResolver::<ProcessEnv>::process();
    let paths = effective_profile_paths(&resolver, profile)?;
    if let Some(python_root) = &paths.python_root {
        note_python_live_fallback(python_root, &paths.root);
    }
    println!("profile: {profile}");
    println!("hermes_root: {}", paths.root.display());
    println!("profile_home: {}", paths.profile_home.display());
    println!("config: {}", paths.config.display());
    println!("state_db: {}", paths.state_db.display());
    Ok(())
}

/// Stable dashboard URL printed by `dashboard` before serving, when
/// the troll-leased `PORT_DASHBOARD` environment is set (never
/// hardcoded). Without it the daemon binds an ephemeral loopback
/// port unknown until bind time, so no hint is printed here; the
/// serve startup line reports the actual bound URL instead.
/// Point the daemon's own home resolution at the effective Rust
/// root before serving: when the bare default resolution lands on
/// the Python-live `~/.hermes`, divert to the sibling `~/.hermes-rs`
/// (same note as chat) via `HERMES_HOME` for this process. An
/// explicitly chosen Rust-owned root is left untouched.
fn apply_rust_home_defaults(profile: &str) {
    let resolver = HomeResolver::<ProcessEnv>::process();
    match effective_profile_paths(&resolver, profile) {
        Ok(paths) if paths.python_root.is_some() => {
            if let Some(python_root) = &paths.python_root {
                note_python_live_fallback(python_root, &paths.root);
            }
            // SAFETY: runs once on the dispatch thread before the
            // gateway spawns any task that reads the environment.
            unsafe { std::env::set_var("HERMES_HOME", &paths.root) };
        }
        Ok(_) => {}
        Err(e) => eprintln!("warning: home resolution failed: {e}"),
    }
}

fn dashboard_url_hint() -> Option<String> {
    let raw = std::env::var("PORT_DASHBOARD").ok()?;
    let port: u16 = raw.trim().parse().ok()?;
    Some(format!("http://127.0.0.1:{port}/"))
}

/// Legacy-runner request extracted from the top-level clap fields
/// (only built when no subcommand and no `--oneshot` were given).
struct LegacyRequest {
    fields: LegacyClapFields,
    enabled_toolsets: Option<String>,
    disabled_toolsets: Option<String>,
    list_tools: bool,
    save_trajectories: bool,
    save_sample: bool,
}

/// Probe registry with every tool group the CLI can register, used
/// for `--list-tools` and toolset selection (each `register_*` adds
/// exactly one tool: read_file, write_file, patch, search_files,
/// terminal).
fn legacy_probe_registry() -> Result<HermesToolRegistry, String> {
    let registry = HermesToolRegistry::new();
    registry.register_file_read().map_err(|e| e.to_string())?;
    registry.register_file_write().map_err(|e| e.to_string())?;
    registry.register_file_patch().map_err(|e| e.to_string())?;
    registry
        .register_search_files()
        .map_err(|e| e.to_string())?;
    registry.register_terminal().map_err(|e| e.to_string())?;
    Ok(registry)
}

/// Run registry gated by toolset selection: a group registers only
/// when its tool survived `--enabled-toolsets`/`--disabled-toolsets`.
fn legacy_run_registry(selected: &[String]) -> Result<HermesToolRegistry, String> {
    let has = |name: &str| selected.iter().any(|tool| tool == name);
    let registry = HermesToolRegistry::new();
    if has("read_file") {
        registry.register_file_read().map_err(|e| e.to_string())?;
    }
    if has("write_file") {
        registry.register_file_write().map_err(|e| e.to_string())?;
    }
    if has("patch") {
        registry.register_file_patch().map_err(|e| e.to_string())?;
    }
    if has("search_files") {
        registry
            .register_search_files()
            .map_err(|e| e.to_string())?;
    }
    if has("terminal") {
        registry.register_terminal().map_err(|e| e.to_string())?;
    }
    Ok(registry)
}

/// Legacy transport: env config first, then the flag overrides
/// (`--api-key`/`--base-url`/`--model`). A real OpenAI-chat
/// transport is used when a key exists after overrides or a base
/// URL was forced; otherwise the run fails loudly (no fake echo).
fn legacy_transport(
    opts: &LegacyRunOptions,
    providers: &hermes_providers::ProviderRegistry,
    fallback_model: &str,
    profile_home: &Path,
) -> Result<Arc<dyn Transport>, String> {
    let env_key = std::env::var("OPENAI_API_KEY")
        .or_else(|_| std::env::var("HERMES_LLM_API_KEY"))
        .ok()
        .filter(|key| !key.trim().is_empty());
    let env_base = std::env::var("HERMES_LLM_BASE_URL")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .unwrap_or_else(|| "https://api.openai.com/v1".to_owned());
    let env_model = std::env::var("HERMES_LLM_MODEL")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .unwrap_or_else(|| fallback_model.to_owned());
    let mut cfg = OpenAiChatConfig::new(
        env_base,
        env_key.map(secrecy::SecretString::from),
        Some(env_model),
    );
    opts.apply_to_transport_config(&mut cfg, providers);
    if cfg.api_key.is_some() || opts.base_url.is_some() {
        Ok(Arc::new(OpenAiChatTransport::new(cfg)))
    } else {
        Err(format!(
            "no LLM API key configured: pass --api-key or set OPENAI_API_KEY \
             (or HERMES_LLM_API_KEY) in {} or your shell environment",
            profile_home.join(".env").display()
        ))
    }
}

/// Legacy single-query runner (`agent/legacy_cli.py` parity): no
/// subcommand, optional positional prompt or `--query`, one turn,
/// exit. `--list-tools` prints the listing and exits 0; no query
/// prints help and exits 0 without touching any database.
async fn run_legacy(profile: &str, request: LegacyRequest) -> ExitCode {
    use clap::CommandFactory;

    let opts = match LegacyRunOptions::from_clap_fields(request.fields) {
        Ok(opts) => opts,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::from(2);
        }
    };
    let filters = ToolsetFilters::from_raw(
        request.enabled_toolsets.as_deref(),
        request.disabled_toolsets.as_deref(),
    );
    if request.list_tools {
        let probe = match legacy_probe_registry() {
            Ok(registry) => registry,
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::FAILURE;
            }
        };
        return match legacy_tools::list_tools_text(
            &probe,
            filters.enabled.as_deref(),
            filters.disabled.as_deref(),
        )
        .await
        {
            Ok(text) => {
                print!("{text}");
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("{e}");
                ExitCode::from(2)
            }
        };
    }
    let Some(prompt) = opts.effective_prompt() else {
        let _ = Cli::command().print_help();
        println!(
            "\nNo query given: pass one with --query (or run `hermes` for the interactive CLI)."
        );
        return ExitCode::SUCCESS;
    };

    let resolver = HomeResolver::<ProcessEnv>::process();
    let ctx = match build_chat_context(&resolver, profile) {
        Ok(ctx) => ctx,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    // Logs follow the context home (which may be the .hermes-rs
    // fallback root) rather than the resolver's Python-live root.
    if let Err(e) = opts.init_tracing_for(&ctx.profile_home.join("logs"), profile) {
        eprintln!("warning: logging setup failed: {e}");
    }
    // No bundled provider profiles are loaded by this binary yet, so
    // the registry is empty: known `provider/model` prefixes are kept
    // whole instead of stripped (safe fallback, module contract step 6).
    let providers = hermes_providers::ProviderRegistry::new();

    let probe = match legacy_probe_registry() {
        Ok(registry) => registry,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let selected = match legacy_tools::selected_tool_names(
        &probe,
        filters.enabled.as_deref(),
        filters.disabled.as_deref(),
    ) {
        Ok(names) => names,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let registry = match legacy_run_registry(&selected) {
        Ok(registry) => Arc::new(registry),
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let transport = match legacy_transport(&opts, &providers, &ctx.model, &ctx.profile_home) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let mut agent_cfg = AgentConfig::new(ctx.model.clone());
    opts.apply_to_agent_config(&mut agent_cfg, &providers);
    let model_name = agent_cfg.model.clone();

    // Legacy runner: no prompt surface, so the gate wraps with a
    // DenyPrompt (fail closed — see `run_one_turn`).
    let outcome = run_turn_with(
        &ctx,
        &prompt,
        &[],
        transport,
        gated_registry(
            &ctx,
            registry.clone(),
            Arc::new(hermes_security::DenyPrompt),
            None,
        ),
        agent_cfg,
        None,
        None,
    )
    .await;
    let (completed, exit) = match &outcome {
        Ok(text) => {
            println!("{text}");
            (true, ExitCode::SUCCESS)
        }
        Err(e) => {
            eprintln!("error: {e}");
            (false, ExitCode::FAILURE)
        }
    };

    if request.save_trajectories || request.save_sample {
        save_legacy_trajectories(
            &ctx,
            &model_name,
            &prompt,
            completed,
            &registry,
            request.save_trajectories,
            request.save_sample,
        )
        .await;
    }
    exit
}

/// Trajectory persistence after a legacy turn (Python writers write
/// bare filenames in the current directory; failures warn and never
/// fail the run). Append records carry no `query` field; sample
/// records do. NOTE: Python redacts entries via
/// `redact_trajectory_value` before writing; no equivalent redactor
/// exists in this binary's dependency graph yet, so records are
/// written unredacted (tracked gap, samples stay in the CWD).
async fn save_legacy_trajectories(
    ctx: &ChatContext,
    model: &str,
    prompt: &str,
    completed: bool,
    registry: &Arc<HermesToolRegistry>,
    append: bool,
    sample: bool,
) {
    let session_id = SessionId::new(DEMO_SESSION_ID);
    let records = match ctx.store.load_messages(&session_id).await {
        Ok(records) => records,
        Err(e) => {
            eprintln!("warning: trajectory save skipped: {e}");
            return;
        }
    };
    let messages = inputs_from_records(&records);
    let tools_blob = serde_json::to_string(&registry.definitions()).unwrap_or_default();
    let dir = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    if append {
        let input = TrajectoryRecordInput {
            model: model.to_owned(),
            completed,
            user_query: prompt.to_owned(),
            timestamp_iso: None,
            tools_blob: tools_blob.clone(),
            include_query: false,
            messages: messages.clone(),
        };
        let record = legacy_trajectories::trajectory_record_json(&input);
        if let Err(e) = legacy_trajectories::append_trajectories(&dir, &[record]) {
            eprintln!("warning: trajectory append failed: {e}");
        }
    }
    if sample && completed {
        let input = TrajectoryRecordInput {
            model: model.to_owned(),
            completed,
            user_query: prompt.to_owned(),
            timestamp_iso: None,
            tools_blob,
            include_query: true,
            messages,
        };
        let record = legacy_trajectories::trajectory_record_json(&input);
        if let Err(e) = legacy_trajectories::save_sample(&dir, &record) {
            eprintln!("warning: trajectory sample failed: {e}");
        }
    }
}

/// Shared cron create core (TUI `/cron add` and CLI
/// `hermes cron create`): open the profile store, build the
/// job, insert it. The `Err` bool distinguishes an open failure
/// (`true`, the TUI's "Cannot open cron store" line) from a
/// create failure so both callers keep their exact wording.
#[allow(clippy::too_many_arguments)]
pub(crate) fn cron_add_job(
    home: &Path,
    schedule: hermes_cron::Schedule,
    prompt: &str,
    name: Option<String>,
    platform: String,
    target: String,
    enabled: bool,
    repeat_times: Option<i64>,
) -> Result<hermes_cron::Job, (bool, String)> {
    let store =
        hermes_cron::CronStore::open(&home.join("cron.db")).map_err(|e| (true, e.to_string()))?;
    let mut job = hermes_cron::NewJob::prompt(schedule, prompt);
    job.name = name.filter(|n| !n.trim().is_empty());
    job.platform = platform;
    job.target = target;
    job.enabled = enabled;
    job.repeat_times = repeat_times;
    store
        .create_job(&job, &jiff::ZonedDateTime::now())
        .map_err(|e| (false, e.to_string()))
}

/// Shared cron mutation core (TUI `/cron` verbs and CLI
/// `hermes cron pause|resume|delete`): exists-gated, id
/// resolved, one store call. `Ok` carries the exact success
/// line both surfaces print; `Err` carries the exact failure
/// line (nothing was changed on every `Err` path).
pub(crate) fn cron_mutate_job(home: &Path, action: &str, token: &str) -> Result<String, String> {
    let canonical = if action == "remove" || action == "rm" {
        "delete"
    } else {
        action
    };
    let db_path = home.join("cron.db");
    if !db_path.is_file() {
        return Err("No scheduled jobs yet. Nothing was changed.".to_owned());
    }
    let store = hermes_cron::CronStore::open(&db_path)
        .map_err(|e| format!("Cannot open cron store: {e}. Nothing was changed."))?;
    let id = tui::cron_resolve_id(&store, token)?;
    let short: String = id.chars().take(8).collect();
    let now = jiff::ZonedDateTime::now();
    match canonical {
        "pause" => store
            .pause_job(&id, &now)
            .map(|job| {
                format!(
                    "Paused job {short} ({}): {}",
                    tui::cron_state_label(job.state),
                    tui::clip_chars(&job.payload, 60)
                )
            })
            .map_err(|e| format!("Cannot pause job: {e}. Nothing was changed.")),
        "resume" => store
            .resume_job(&id, &now)
            .map(|job| {
                format!(
                    "Resumed job {short} ({}): {}",
                    tui::cron_state_label(job.state),
                    tui::clip_chars(&job.payload, 60)
                )
            })
            .map_err(|e| format!("Cannot resume job: {e}. Nothing was changed.")),
        _ => match store.delete_job(&id) {
            Ok(true) => Ok(format!("Deleted job {short}.")),
            Ok(false) => Err(format!("No such job {token}.")),
            Err(e) => Err(format!("Cannot delete job: {e}. Nothing was changed.")),
        },
    }
}

/// Resolve effective profile paths for a read-mostly CLI
/// command (doctor pattern): prints the Python-live fallback
/// note when diverted, creates nothing, opens no state DB.
fn cli_command_paths(profile: &str) -> Result<EffectivePaths, String> {
    let resolver = HomeResolver::<ProcessEnv>::process();
    let paths = effective_profile_paths(&resolver, profile)?;
    if let Some(python_root) = &paths.python_root {
        note_python_live_fallback(python_root, &paths.root);
    }
    Ok(paths)
}

/// `hermes cron` dispatch. Exit codes: 0 ok, 1 operational
/// failure (honest not-available notices included), 2 clap
/// usage (handled by clap itself before reaching here).
fn run_cron(profile: &str, args: CronArgs) -> ExitCode {
    let paths = match cli_command_paths(profile) {
        Ok(paths) => paths,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let home = &paths.profile_home;
    match args.command {
        None => run_cron_list(home, false),
        Some(CronCommand::List(list)) => run_cron_list(home, list.all),
        Some(CronCommand::Create(create)) => run_cron_create(home, create),
        Some(CronCommand::Pause(id)) => run_cron_mutation(home, "pause", &id.id),
        Some(CronCommand::Resume(id)) => run_cron_mutation(home, "resume", &id.id),
        Some(CronCommand::Delete(id)) => run_cron_mutation(home, "delete", &id.id),
        Some(CronCommand::Run(_)) => cron_unavailable(
            "run",
            "scheduled turns cannot be fired manually from the CLI in this build",
        ),
        Some(CronCommand::Edit(_)) => cron_unavailable(
            "edit",
            "jobs cannot be edited in this build (delete and re-add to change one)",
        ),
        Some(CronCommand::Cancel(_)) => cron_unavailable(
            "cancel",
            "jobs cannot be cancelled apart from deletion in this build (use delete)",
        ),
        Some(CronCommand::Status) => {
            cron_unavailable("status", "this cron surface is not wired in this build")
        }
        Some(CronCommand::Runs) => {
            cron_unavailable("runs", "this cron surface is not wired in this build")
        }
        Some(CronCommand::Incidents) => {
            cron_unavailable("incidents", "this cron surface is not wired in this build")
        }
        Some(CronCommand::Notepad) => {
            cron_unavailable("notepad", "this cron surface is not wired in this build")
        }
        Some(CronCommand::Doctor) => {
            cron_unavailable("doctor", "this cron surface is not wired in this build")
        }
        Some(CronCommand::Tick) => cron_unavailable(
            "tick",
            "the scheduler loop is not driven from the CLI in this build",
        ),
    }
}

fn cron_unavailable(verb: &str, reason: &str) -> ExitCode {
    eprintln!("hermes cron {verb}: not available in this build: {reason}. Nothing was changed.");
    ExitCode::FAILURE
}

/// `hermes cron list`: read-only — a missing store prints
/// `No scheduled jobs.` and creates nothing.
fn run_cron_list(home: &Path, all: bool) -> ExitCode {
    let db = home.join("cron.db");
    if !db.is_file() {
        println!("No scheduled jobs.");
        return ExitCode::SUCCESS;
    }
    let store = match hermes_cron::CronStore::open(&db) {
        Ok(store) => store,
        Err(e) => {
            eprintln!("Cannot open cron store: {e}");
            return ExitCode::FAILURE;
        }
    };
    match store.list_jobs() {
        Ok(jobs) => {
            for line in tui::format_cron_lines(&jobs, all) {
                println!("{line}");
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("Cannot list cron jobs: {e}");
            ExitCode::FAILURE
        }
    }
}

/// Split a `--deliver` value into `(platform, target)`: bare
/// values target the local platform; `platform:target` splits
/// on the first colon. An empty platform or target beside a
/// colon is an honest error (nothing written).
fn split_cron_deliver(deliver: Option<&str>) -> Result<(String, String), String> {
    match deliver {
        None => Ok(("local".to_owned(), String::new())),
        Some(value) => {
            let value = value.trim();
            if value.is_empty() {
                return Err("Invalid --deliver value: empty target.".to_owned());
            }
            match value.split_once(':') {
                Some((platform, target))
                    if !platform.trim().is_empty() && !target.trim().is_empty() =>
                {
                    Ok((platform.trim().to_owned(), target.trim().to_owned()))
                }
                Some(_) => Err(format!(
                    "Invalid --deliver value '{value}': expected platform:target."
                )),
                None => Ok(("local".to_owned(), value.to_owned())),
            }
        }
    }
}

/// `hermes cron create|add <schedule> <prompt...>`: schedule
/// grammar is the TUI `/cron add` grammar (shared parser);
/// the prompt is required (clap collects the words, the
/// parser refuses a schedule with no prompt text).
fn run_cron_create(home: &Path, args: CronCreateArgs) -> ExitCode {
    let rest = args.parts.join(" ");
    let (schedule, prompt) = match tui::parse_cron_schedule_arg(&rest) {
        Ok(parsed) => parsed,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    };
    let (platform, target) = match split_cron_deliver(args.deliver.as_deref()) {
        Ok(pair) => pair,
        Err(e) => {
            eprintln!("{e} Nothing was changed.");
            return ExitCode::FAILURE;
        }
    };
    match cron_add_job(
        home,
        schedule,
        &prompt,
        args.name.clone(),
        platform,
        target,
        !args.paused,
        args.repeat.map(|n| n as i64),
    ) {
        Ok(created) => {
            println!(
                "Added job {} ({}): {}",
                created.id.chars().take(8).collect::<String>(),
                tui::cron_schedule_label(&created.schedule),
                tui::clip_chars(&prompt, 60)
            );
            if created.enabled {
                let next = created
                    .next_due_ts
                    .map(|ts| ts.to_string())
                    .unwrap_or_else(|| "-".to_owned());
                println!("Next: {next}");
            }
            ExitCode::SUCCESS
        }
        Err((_, e)) => {
            eprintln!("Cannot add job: {e}. Nothing was changed.");
            ExitCode::FAILURE
        }
    }
}

fn run_cron_mutation(home: &Path, action: &str, id: &str) -> ExitCode {
    match cron_mutate_job(home, action, id) {
        Ok(line) => {
            println!("{line}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}

/// `hermes model [<name>]`: bare prints the resolved current
/// model (read-only); a name saves the profile default through
/// the TUI's `write_model_config`.
fn run_model(profile: &str, args: ModelArgs) -> ExitCode {
    let paths = match cli_command_paths(profile) {
        Ok(paths) => paths,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    if args.refresh {
        println!("Model list is built in; nothing to refresh.");
    }
    let Some(name) = args.name.as_deref() else {
        if args.refresh {
            return ExitCode::SUCCESS;
        }
        let current = resolve_chat_model(&paths.profile_home, paths.python_root.as_deref());
        let (provider, base) = match current.split_once('/') {
            Some((provider, rest)) if !provider.is_empty() && !rest.is_empty() => {
                (provider.to_owned(), rest.to_owned())
            }
            _ => ("openai".to_owned(), current.clone()),
        };
        println!("Current model: {current}");
        println!("Provider: {provider}");
        println!(
            "Context: {}",
            known_context_length(&current)
                .map(tui::format_context_length)
                .unwrap_or_else(|| "unknown".to_owned())
        );
        println!("Known models:");
        for (known_name, window) in KNOWN_MODELS {
            let marker = if *known_name == base {
                "  <- current"
            } else {
                ""
            };
            println!(
                "  {known_name} ({} context){marker}",
                tui::format_context_length(*window)
            );
        }
        return ExitCode::SUCCESS;
    };
    if name.trim().is_empty() {
        eprintln!("error: /model needs a model name. Nothing was changed.");
        return ExitCode::from(2);
    }
    if let Err(e) = std::fs::create_dir_all(&paths.profile_home) {
        eprintln!("Cannot save model default: {e}. Nothing was changed.");
        return ExitCode::FAILURE;
    }
    let effective = match &args.provider {
        Some(provider) if !name.starts_with(&format!("{provider}/")) => {
            format!("{provider}/{name}")
        }
        _ => name.to_owned(),
    };
    match tui::write_model_config(&paths.profile_home, Some(name), args.provider.as_deref()) {
        Ok(()) => {
            println!("Model switched to {effective} (saved).");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("Cannot save model default: {e}. Nothing was changed.");
            ExitCode::FAILURE
        }
    }
}

/// `hermes setup`: bare prints the current setup summary
/// (read-only); `setup model <MODEL>` applies one draft
/// through the wizard transaction; every other section stays
/// in the TUI wizard and says so.
fn run_setup(profile: &str, args: SetupArgs) -> ExitCode {
    let paths = match cli_command_paths(profile) {
        Ok(paths) => paths,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let home = &paths.profile_home;
    match args.section.as_deref() {
        None | Some("status") => {
            let base = resolve_chat_model(home, paths.python_root.as_deref());
            match tui::current_setup_draft(home, &base) {
                Ok(draft) => {
                    println!("model: {}", tui::setup_effective_model(&draft));
                    println!("terminal: {}", draft.terminal);
                    println!("agent.max_turns: {}", draft.max_turns);
                    println!("compression.threshold: {}", draft.compression);
                    if !draft.tool_progress.trim().is_empty() {
                        println!("display.tool_progress: {}", draft.tool_progress.trim());
                    }
                    println!("Run `hermes tui` and /setup to change these interactively.");
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("Cannot read setup: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        Some("model") => {
            let Some(model_name) = args.model.as_deref() else {
                eprintln!("error: hermes setup model needs a MODEL argument");
                return ExitCode::from(2);
            };
            if model_name.trim().is_empty() {
                eprintln!("error: hermes setup model needs a MODEL argument");
                return ExitCode::from(2);
            }
            if let Err(e) = std::fs::create_dir_all(home) {
                eprintln!("Cannot save setup: {e}. Nothing was changed.");
                return ExitCode::FAILURE;
            }
            let base = resolve_chat_model(home, paths.python_root.as_deref());
            let mut draft = match tui::current_setup_draft(home, &base) {
                Ok(draft) => draft,
                Err(e) => {
                    eprintln!("Cannot save setup: {e}. Nothing was changed.");
                    return ExitCode::FAILURE;
                }
            };
            // CLI flags never carry API keys: the draft keeps
            // `api_key: None` from disk exactly as built.
            draft.model = match &args.provider {
                Some(provider) => format!("{provider}/{model_name}"),
                None => model_name.to_owned(),
            };
            if let Some(terminal) = &args.terminal {
                draft.terminal = terminal.clone();
            }
            match tui::apply_setup_draft(home, &draft) {
                Ok(applied) => {
                    println!("Setup saved.");
                    for backup in &applied.backups {
                        println!("Previous config backed up to: {}", backup.display());
                    }
                    println!(
                        "Wrote {} and {}.",
                        applied.config_path.display(),
                        applied.env_path.display()
                    );
                    println!("Model {} applies to new sessions.", applied.effective_model);
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("{e}");
                    ExitCode::FAILURE
                }
            }
        }
        Some(other) => {
            eprintln!(
                "hermes setup {other}: not available in this build: {other} setup is only in the TUI wizard (/setup). Nothing was changed."
            );
            ExitCode::FAILURE
        }
    }
}

#[tokio::main]
async fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let raw = &args[1..];

    // 1. Version first: exits 0 before profile validation, home
    //    resolution, or any config load.
    if wants_version(raw) {
        println!("Hermes Agent v{}", REPO_VERSION.trim());
        return ExitCode::SUCCESS;
    }

    // 2. Profile pre-scan (before clap parse) + validation.
    let prescanned = extract_profile(raw);
    if let Some(profile) = &prescanned
        && let Err(e) = validate_profile_name(profile)
    {
        eprintln!("error: {e}");
        return ExitCode::from(2);
    }

    // 3. Clap parse. clap exits the process itself on --help/errors.
    let cli = match Cli::try_parse_from(&args) {
        Ok(cli) => cli,
        Err(e) => e.exit(),
    };
    let profile = prescanned
        .or(cli.profile)
        .unwrap_or_else(|| hermes_home::DEFAULT_PROFILE.to_owned());
    if let Err(e) = validate_profile_name(&profile) {
        eprintln!("error: {e}");
        return ExitCode::from(2);
    }

    // Legacy single-query runner: no subcommand, no --oneshot, and at
    // least one legacy flag or positional prompt word (`agent/legacy_cli.py`).
    // Bare invocation keeps the chat default below (full-CLI parity).
    let legacy_requested = cli.command.is_none()
        && cli.oneshot.is_none()
        && (!cli.prompt.is_empty()
            || cli.query.is_some()
            || cli.list_tools
            || cli.model.is_some()
            || cli.api_key.is_some()
            || cli.base_url.is_some()
            || cli.enabled_toolsets.is_some()
            || cli.disabled_toolsets.is_some()
            || cli.save_trajectories
            || cli.save_sample
            || cli.verbose);
    if legacy_requested {
        let request = LegacyRequest {
            fields: LegacyClapFields {
                prompt: cli.prompt.clone(),
                query: cli.query.clone(),
                model: cli.model.clone(),
                api_key: cli.api_key.clone(),
                base_url: cli.base_url.clone(),
                max_turns: cli.max_turns,
                verbose: cli.verbose,
                log_prefix_chars: cli.log_prefix_chars,
            },
            enabled_toolsets: cli.enabled_toolsets.clone(),
            disabled_toolsets: cli.disabled_toolsets.clone(),
            list_tools: cli.list_tools,
            save_trajectories: cli.save_trajectories,
            save_sample: cli.save_sample,
        };
        return run_legacy(&profile, request).await;
    }

    // No subcommand means chat; a top-level --oneshot implies chat too.
    let command = cli.command.unwrap_or(Command::Chat(ChatArgs {
        oneshot: cli.oneshot.clone(),
    }));
    match command {
        Command::Chat(chat) => {
            let resolver = HomeResolver::<ProcessEnv>::process();
            let ctx = match build_chat_context(&resolver, &profile) {
                Ok(ctx) => ctx,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            if let Some(prompt) = chat.oneshot {
                match run_one_turn(&ctx, &prompt).await {
                    Ok(text) => {
                        println!("{text}");
                        ExitCode::SUCCESS
                    }
                    Err(e) => {
                        eprintln!("error: {e}");
                        ExitCode::FAILURE
                    }
                }
            } else {
                match run_repl(&ctx).await {
                    Ok(()) => ExitCode::SUCCESS,
                    Err(e) => {
                        eprintln!("error: {e}");
                        ExitCode::FAILURE
                    }
                }
            }
        }
        Command::Doctor => match run_doctor(&profile) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("error: {e}");
                ExitCode::FAILURE
            }
        },
        Command::Gateway => {
            apply_rust_home_defaults(&profile);
            hermes_daemon::run_gateway().await
        }
        Command::Dashboard => {
            if let Some(url) = dashboard_url_hint() {
                println!("Hermes dashboard: {url}");
            }
            apply_rust_home_defaults(&profile);
            hermes_daemon::run_gateway().await
        }
        Command::TuiGateway => {
            match hermes_tui_gateway::run(hermes_tui_gateway::state::AppState::with_echo()).await {
                Ok(()) => ExitCode::SUCCESS,
                Err(error) => {
                    eprintln!("hermes-agent tui-gateway failed: {error}");
                    ExitCode::FAILURE
                }
            }
        }
        Command::Tui => {
            let resolver = HomeResolver::<ProcessEnv>::process();
            let ctx = match build_chat_context(&resolver, &profile) {
                Ok(ctx) => ctx,
                Err(e) => {
                    eprintln!("error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            match tui::run(&ctx).await {
                Ok(()) => ExitCode::SUCCESS,
                Err(tui::RunError::NotTty) => ExitCode::from(2),
                Err(tui::RunError::Failed(e)) => {
                    eprintln!("error: {e}");
                    ExitCode::FAILURE
                }
            }
        }
        Command::Acp(args) => run_acp(&args).await,
        Command::Update(args) => run_update(&args, &profile),
        Command::RestartServices(args) => run_restart_services(&args),
        Command::Cron(args) => run_cron(&profile, args),
        Command::Model(args) => run_model(&profile, args),
        Command::Setup(args) => run_setup(&profile, args),
    }
}

// ---- self-update -----------------------------------------------------------
//
// Python `cmd_update` exit-code parity: success and `--check`
// verdicts (up-to-date OR update-available) exit 0; lock contention
// and admission refusals (downgrade/equal without --force) exit 2;
// fetch/build/replace errors exit 1. The apply pipeline itself
// lives in `hermes-update::selfupdate`; this section resolves the
// profile home / running binary, maps outcomes to exit codes, and
// offers the post-replace service restart.

/// Python-compatible exit code for one update failure.
fn update_exit_code(err: &hermes_update::UpdateError) -> u8 {
    match err {
        hermes_update::UpdateError::Locked { .. }
        | hermes_update::UpdateError::DowngradeRefused { .. } => 2,
        _ => 1,
    }
}

/// Inherited `PORT_*` snapshot handed to restarted services (never
/// invented here: unset variables stay unset and the child falls
/// back to its own defaults, exactly like the daemon's spawn env).
fn port_env_snapshot() -> Vec<(String, String)> {
    ["PORT_GATEWAY", "PORT_DASHBOARD", "PORT_TUI_WS"]
        .iter()
        .filter_map(|key| match std::env::var(key) {
            Ok(value) if !value.trim().is_empty() => Some(((*key).to_owned(), value)),
            _ => None,
        })
        .collect()
}

/// `/proc/<pid>/cmdline` with NULs flattened; `None` when unreadable.
fn read_cmdline_flat(pid: u32) -> Option<String> {
    let bytes = std::fs::read(format!("/proc/{pid}/cmdline")).ok()?;
    Some(String::from_utf8_lossy(&bytes).replace('\0', " "))
}

/// Identity predicate (pure): a flattened cmdline naming a gateway.
fn cmdline_is_gateway(cmdline: &str) -> bool {
    cmdline.contains("hermes-agent") && cmdline.split_whitespace().any(|token| token == "gateway")
}

/// Identity predicate (pure): a flattened cmdline naming tui-gateway.
fn cmdline_is_tui_gateway(cmdline: &str) -> bool {
    cmdline.contains("hermes-agent")
        && cmdline
            .split_whitespace()
            .any(|token| token == "tui-gateway")
}

/// Live tui-gateway pids by `/proc` scan (the tui-gateway owns no pid
/// file). Linux only; elsewhere no service identity is discoverable.
fn find_tui_gateway_pids() -> Vec<u32> {
    #[cfg(target_os = "linux")]
    {
        let own = std::process::id();
        let mut pids = Vec::new();
        if let Ok(entries) = std::fs::read_dir("/proc") {
            for entry in entries.flatten() {
                let Ok(pid) = entry.file_name().to_string_lossy().parse::<u32>() else {
                    continue;
                };
                if pid == own {
                    continue;
                }
                if let Some(cmdline) = read_cmdline_flat(pid)
                    && cmdline_is_tui_gateway(&cmdline)
                {
                    pids.push(pid);
                }
            }
        }
        pids.sort_unstable();
        pids
    }
    #[cfg(not(target_os = "linux"))]
    {
        Vec::new()
    }
}

/// Live gateway pid from the profile's own `gateway.pid` record,
/// verified live with a matching cmdline (PID-reuse guard).
fn live_gateway_pid(home: &std::path::Path) -> Option<u32> {
    let record = hermes_daemon::pid_lock::read_pid_record(
        &home.join(hermes_daemon::pid_lock::PID_FILENAME),
    )?;
    if !hermes_daemon::pid_lock::record_pid_is_live(&record) {
        return None;
    }
    let cmdline = read_cmdline_flat(record.pid)?;
    cmdline_is_gateway(&cmdline).then_some(record.pid)
}

fn parse_pid_list(raw: &str) -> Vec<u32> {
    raw.split(',')
        .filter_map(|part| part.trim().parse::<u32>().ok())
        .filter(|pid| *pid != 0)
        .collect()
}

/// Spawn `exe` detached (`setsid sh -c 'exec "$@"'` on Unix, direct
/// otherwise), stdout+stderr appended to `log_path` (dashboard
/// spawn-plan parity). Returns the child pid.
fn spawn_detached(
    exe: &std::path::Path,
    args: &[String],
    env: &[(String, String)],
    log_path: &std::path::Path,
) -> Result<u32, String> {
    if let Some(parent) = log_path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
    }
    let log_file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(log_path)
        .map_err(|e| format!("open {}: {e}", log_path.display()))?;
    let log_err = log_file
        .try_clone()
        .map_err(|e| format!("dup log handle {e}"))?;
    let mut command;
    #[cfg(unix)]
    {
        command = std::process::Command::new("setsid");
        command.args([
            "sh",
            "-c",
            "exec \"$@\"",
            "hermes-agent",
            &exe.to_string_lossy(),
        ]);
        command.args(args);
    }
    #[cfg(not(unix))]
    {
        command = std::process::Command::new(exe);
        command.args(args);
    }
    let child = command
        .envs(env.iter().map(|(k, v)| (k.as_str(), v.as_str())))
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::from(log_file))
        .stderr(std::process::Stdio::from(log_err))
        .spawn()
        .map_err(|e| format!("spawn: {e}"))?;
    Ok(child.id())
}

fn wait_pid_exit(pid: u32, timeout: std::time::Duration) -> bool {
    let started = std::time::Instant::now();
    loop {
        if !hermes_update::lock::pid_is_live(pid) {
            return true;
        }
        if started.elapsed() >= timeout {
            return false;
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
}

fn run_update(args: &UpdateArgs, profile: &str) -> ExitCode {
    if args.check {
        return run_update_check();
    }
    run_update_apply(profile, args.force, args.background)
}

fn run_update_check() -> ExitCode {
    use hermes_update::gitcustody::CommandGitRunner;
    use hermes_update::selfupdate;
    let current = selfupdate::workspace_version();
    let remote = selfupdate::remote_url();
    match selfupdate::check_for_update(&current, &remote, &CommandGitRunner) {
        Ok(check) => {
            match &check.latest {
                Some(tag) => {
                    println!("current version: {}", check.current_version);
                    println!("latest version: {} ({})", tag.version_str(), tag.tag);
                    println!("behind: {}", check.behind);
                }
                None => {
                    println!("current version: {}", check.current_version);
                    println!("latest version: none (no checkpoint tags on {remote})");
                }
            }
            if check.update_available {
                println!(
                    "update available: {} (run `hermes-agent update` to apply)",
                    check
                        .latest
                        .as_ref()
                        .map(|t| t.version_str())
                        .unwrap_or_default()
                );
            } else if check.ahead_of_release {
                println!("this build is ahead of the latest checkpoint tag");
            } else {
                println!("you're on the latest version");
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("hermes-agent update --check: could not reach update source {remote}: {e}");
            ExitCode::FAILURE
        }
    }
}

fn run_update_apply(profile: &str, force: bool, background: bool) -> ExitCode {
    use hermes_update::gitcustody::CommandGitRunner;
    use hermes_update::selfupdate::{self, ApplyPlan, LiveCommandRunner};

    let resolver = HomeResolver::<ProcessEnv>::process();
    // Keep update state out of the Python-live root (same effective
    // paths as every other command): ~/.hermes -> ~/.hermes-rs.
    let home = match effective_profile_paths(&resolver, profile) {
        Ok(paths) => paths.profile_home,
        Err(e) => {
            eprintln!("hermes-agent update: {e}");
            return ExitCode::FAILURE;
        }
    };
    let exe = match std::env::current_exe() {
        Ok(exe) => exe,
        Err(e) => {
            eprintln!("hermes-agent update: current exe: {e}");
            return ExitCode::FAILURE;
        }
    };
    let current_version = selfupdate::workspace_version();
    let remote = selfupdate::remote_url();

    // Resolve the target tag first (a fetch failure exits 1 before
    // the lock or any receipt, mirroring Python's preflight).
    let check = match selfupdate::check_for_update(&current_version, &remote, &CommandGitRunner) {
        Ok(check) => check,
        Err(e) => {
            eprintln!("hermes-agent update: could not reach update source {remote}: {e}");
            return ExitCode::FAILURE;
        }
    };
    let Some(latest) = check.latest.clone() else {
        eprintln!("hermes-agent update: no checkpoint tags found on {remote}");
        return ExitCode::FAILURE;
    };
    if background {
        println!("hermes-agent update: background run starting");
    }
    if !check.update_available {
        let reinstall = force && !check.ahead_of_release;
        if !reinstall {
            if check.ahead_of_release {
                println!("this build is ahead of the latest checkpoint tag; nothing to do");
            } else {
                println!("you're on the latest version ({current_version})");
            }
            return ExitCode::SUCCESS;
        }
    }

    // Snapshot running services BEFORE the replace; the restarter
    // (re-exec of the new binary) waits for these pids to exit.
    let gateway_pid = live_gateway_pid(&home);
    let tui_pids = find_tui_gateway_pids();
    let env_snapshot = port_env_snapshot();

    let action_id = std::env::var(selfupdate::ACTION_ID_ENV)
        .ok()
        .filter(|v| !v.trim().is_empty());
    let plan = ApplyPlan {
        current_version: current_version.clone(),
        target_tag: latest.tag.clone(),
        remote_url: remote.clone(),
        target_binary: exe.clone(),
        update_dir: home.join("update"),
        force,
        action_id,
    };
    println!(
        "updating: {current_version} -> {} ({} into {})",
        latest.version_str(),
        latest.tag,
        home.join("update").display()
    );
    let outcome = match selfupdate::apply_update(&plan, &CommandGitRunner, &LiveCommandRunner) {
        Ok(outcome) => outcome,
        Err(e) => {
            eprintln!("hermes-agent update failed: {e}");
            return ExitCode::from(update_exit_code(&e));
        }
    };
    println!(
        "updated: {} -> {}",
        outcome.from_version, outcome.to_version
    );

    if gateway_pid.is_none() && tui_pids.is_empty() {
        println!("no running hermes services detected; nothing to restart");
        return ExitCode::SUCCESS;
    }
    let mut restarter_args: Vec<String> = vec!["restart-services".to_owned()];
    if let Some(pid) = gateway_pid {
        restarter_args.push("--gateway-pid".to_owned());
        restarter_args.push(pid.to_string());
    }
    if !tui_pids.is_empty() {
        let joined = tui_pids
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(",");
        restarter_args.push("--tui-pids".to_owned());
        restarter_args.push(joined);
    }
    let mut restarter_env = vec![(
        "HERMES_HOME".to_owned(),
        home.to_string_lossy().into_owned(),
    )];
    restarter_env.extend(env_snapshot);
    let log_path = home.join("logs").join("hermes-update.log");
    match spawn_detached(
        &outcome.target_binary,
        &restarter_args,
        &restarter_env,
        &log_path,
    ) {
        Ok(helper_pid) => {
            println!(
                "restart helper started (pid {helper_pid}); it will start the new services once the old ones exit (log: {})",
                log_path.display()
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!(
                "hermes-agent update: binary replaced but restart helper failed to spawn ({e}); restart services manually"
            );
            ExitCode::FAILURE
        }
    }
}

/// Internal post-update restarter: wait for the old service pids to
/// exit, then start `gateway` (and `tui-gateway` when it was running)
/// detached from the NEW binary with the snapshotted `PORT_*` env.
/// SIGTERM one snapshot pid, but only when its current cmdline still
/// proves it is our gateway/tui-gateway (pids can be recycled).
fn terminate_service_pid(pid: u32, tui: bool) {
    let cmdline = read_cmdline_flat(pid).unwrap_or_default();
    let mine = if tui {
        cmdline_is_tui_gateway(&cmdline)
    } else {
        cmdline_is_gateway(&cmdline)
    };
    if mine {
        let _ = std::process::Command::new("kill")
            .args(["-TERM", &pid.to_string()])
            .status();
    }
}

/// Escalate to SIGKILL and wait again; true when the pid exited.
fn sigkill_and_wait(pid: u32, timeout: std::time::Duration) -> bool {
    let _ = std::process::Command::new("kill")
        .args(["-KILL", &pid.to_string()])
        .status();
    wait_pid_exit(pid, timeout)
}

fn run_restart_services(args: &RestartServicesArgs) -> ExitCode {
    let home = match std::env::var("HERMES_HOME") {
        Ok(value) if !value.trim().is_empty() => PathBuf::from(value),
        _ => {
            eprintln!("hermes-agent restart-services: HERMES_HOME is not set");
            return ExitCode::FAILURE;
        }
    };
    let exe = match std::env::current_exe() {
        Ok(exe) => exe,
        Err(e) => {
            eprintln!("hermes-agent restart-services: current exe: {e}");
            return ExitCode::FAILURE;
        }
    };
    let env_snapshot = port_env_snapshot();
    let tui_pids: Vec<u32> = args
        .tui_pids
        .as_deref()
        .map(parse_pid_list)
        .unwrap_or_default();
    let timeout = std::time::Duration::from_secs(30);
    let mut failures = 0;

    if let Some(pid) = args.gateway_pid {
        terminate_service_pid(pid, false);
        if wait_pid_exit(pid, timeout) || sigkill_and_wait(pid, timeout) {
            let mut env = vec![(
                "HERMES_HOME".to_owned(),
                home.to_string_lossy().into_owned(),
            )];
            env.extend(env_snapshot.clone());
            let log = home.join("logs").join("gateway.out");
            match spawn_detached(&exe, &["gateway".to_owned()], &env, &log) {
                Ok(new_pid) => println!("gateway restarted as pid {new_pid}"),
                Err(e) => {
                    eprintln!("hermes-agent restart-services: gateway spawn failed: {e}");
                    failures += 1;
                }
            }
        } else {
            eprintln!(
                "hermes-agent restart-services: old gateway pid {pid} still running after TERM/KILL; leaving it alone"
            );
            failures += 1;
        }
    }
    if !tui_pids.is_empty() {
        for pid in &tui_pids {
            terminate_service_pid(*pid, true);
        }
        let all_exited = tui_pids
            .iter()
            .all(|pid| wait_pid_exit(*pid, timeout) || sigkill_and_wait(*pid, timeout));
        if all_exited {
            let mut env = vec![(
                "HERMES_HOME".to_owned(),
                home.to_string_lossy().into_owned(),
            )];
            env.extend(env_snapshot);
            let log = home.join("logs").join("tui-gateway.out");
            match spawn_detached(&exe, &["tui-gateway".to_owned()], &env, &log) {
                Ok(new_pid) => println!("tui-gateway restarted as pid {new_pid}"),
                Err(e) => {
                    eprintln!("hermes-agent restart-services: tui-gateway spawn failed: {e}");
                    failures += 1;
                }
            }
        } else {
            eprintln!(
                "hermes-agent restart-services: an old tui-gateway pid is still running; leaving it alone"
            );
            failures += 1;
        }
    }
    if failures == 0 {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

/// `hermes-agent acp` entry: gateway-projection mode needs the
/// daemon-wired SessionPort/responder; until that wiring lands the
/// honest default is refusal, with `--echo-responder` as the
/// labelled smoke mode (never a fake model-backed agent).
async fn run_acp(args: &AcpArgs) -> ExitCode {
    if !args.echo_responder {
        eprintln!(
            "hermes-agent acp: gateway-projection mode requires the daemon-wired \
             SessionPort/responder (integrator follow-up); refusing to fake \
             an agent. Pass --echo-responder for a labelled smoke test."
        );
        return ExitCode::from(2);
    }
    eprintln!("hermes-agent acp: ECHO RESPONDER smoke mode (not a model-backed agent)");
    let server = hermes_acp::AcpServer::in_process(Arc::new(hermes_acp::EchoResponder::new()));
    match server.run_stdio().await {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("hermes-agent acp: stdio serve failed: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn argv(parts: &[&str]) -> Vec<String> {
        parts.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn version_scan_matches_short_and_long_only() {
        assert!(wants_version(&argv(&["--version"])));
        assert!(wants_version(&argv(&["-V"])));
        assert!(wants_version(&argv(&["chat", "--oneshot", "x", "-V"])));
        assert!(!wants_version(&argv(&["chat", "--oneshot", "--versionx"])));
        assert!(!wants_version(&argv(&[])));
    }

    #[test]
    fn profile_prescan_forms() {
        assert_eq!(
            extract_profile(&argv(&["-p", "coder", "chat"])).as_deref(),
            Some("coder")
        );
        assert_eq!(
            extract_profile(&argv(&["--profile", "coder"])).as_deref(),
            Some("coder")
        );
        assert_eq!(
            extract_profile(&argv(&["--profile=coder", "doctor"])).as_deref(),
            Some("coder")
        );
        assert_eq!(
            extract_profile(&argv(&["-pcoder", "doctor"])).as_deref(),
            Some("coder")
        );
        // First occurrence wins; long flags are never read as -p<value>.
        assert_eq!(
            extract_profile(&argv(&["-p", "first", "--profile=second"])).as_deref(),
            Some("first")
        );
        assert_eq!(extract_profile(&argv(&["--profile"])), None);
        assert_eq!(extract_profile(&argv(&["chat"])), None);
    }

    #[test]
    fn dashboard_hint_uses_troll_port_env() {
        // The hint must never invent a hardcoded port: with the troll
        // env var set it formats that port; without it there is no
        // stable URL to print (the serve line reports the bound URL).
        let saved = std::env::var("PORT_DASHBOARD").ok();
        unsafe {
            std::env::set_var("PORT_DASHBOARD", "10002");
        }
        assert_eq!(
            dashboard_url_hint(),
            Some("http://127.0.0.1:10002/".to_owned())
        );
        unsafe {
            std::env::remove_var("PORT_DASHBOARD");
        }
        assert_eq!(dashboard_url_hint(), None);
        if let Some(value) = saved {
            unsafe {
                std::env::set_var("PORT_DASHBOARD", value);
            }
        }
    }

    #[test]
    fn profile_dotenv_loads_missing_keys_and_preserves_existing() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join(".env"),
            "HERMES_CLI_TEST_DOTENV_MARKER=from-dotenv\nHERMES_CLI_TEST_DOTENV_EXISTING=from-file\n",
        )
        .expect("seed .env");
        unsafe {
            std::env::remove_var("HERMES_CLI_TEST_DOTENV_MARKER");
            std::env::set_var("HERMES_CLI_TEST_DOTENV_EXISTING", "from-shell");
        }
        load_profile_dotenv(dir.path());
        assert_eq!(
            std::env::var("HERMES_CLI_TEST_DOTENV_MARKER").as_deref(),
            Ok("from-dotenv")
        );
        assert_eq!(
            std::env::var("HERMES_CLI_TEST_DOTENV_EXISTING").as_deref(),
            Ok("from-shell")
        );
        unsafe {
            std::env::remove_var("HERMES_CLI_TEST_DOTENV_MARKER");
            std::env::remove_var("HERMES_CLI_TEST_DOTENV_EXISTING");
        }
    }

    #[test]
    fn exit_commands_match_exact_words_trimmed() {
        assert!(is_exit_command("exit"));
        assert!(is_exit_command("  quit  "));
        assert!(!is_exit_command("exit now"));
        assert!(!is_exit_command(""));
    }

    #[test]
    fn civil_from_days_known_dates() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        // 2024-02-29 00:00 UTC = epoch 1709164800 = day 19782.
        assert_eq!(civil_from_days(19_782), (2024, 2, 29));
        assert_eq!(civil_from_days(19_723), (2024, 1, 1));
    }

    #[test]
    fn update_subcommand_parses_check_background_and_restart() {
        use clap::Parser as _;
        let cli = Cli::try_parse_from(["hermes-agent", "update", "--check"]).expect("parse");
        match cli.command {
            Some(Command::Update(args)) => {
                assert!(args.check);
                assert!(!args.force);
                assert!(!args.background);
            }
            other => panic!("expected Update, got {other:?}"),
        }
        let cli = Cli::try_parse_from(["hermes-agent", "update", "--background", "--force"])
            .expect("parse");
        match cli.command {
            Some(Command::Update(args)) => {
                assert!(args.background);
                assert!(args.force);
            }
            other => panic!("expected Update, got {other:?}"),
        }
        let cli = Cli::try_parse_from([
            "hermes-agent",
            "restart-services",
            "--gateway-pid",
            "4242",
            "--tui-pids",
            "7,8",
        ])
        .expect("parse");
        match cli.command {
            Some(Command::RestartServices(args)) => {
                assert_eq!(args.gateway_pid, Some(4242));
                assert_eq!(args.tui_pids.as_deref(), Some("7,8"));
            }
            other => panic!("expected RestartServices, got {other:?}"),
        }
    }

    #[test]
    fn update_exit_codes_match_python_parity() {
        use hermes_update::UpdateError;
        assert_eq!(
            update_exit_code(&UpdateError::Locked {
                pid: Some(1),
                stale_suspected: false,
                lock_path: PathBuf::from("/tmp/lock"),
            }),
            2
        );
        assert_eq!(
            update_exit_code(&UpdateError::DowngradeRefused {
                current: "0.17.0".into(),
                target: "0.16.1".into(),
            }),
            2
        );
        assert_eq!(
            update_exit_code(&UpdateError::GitFailed {
                detail: "fetch failed".into(),
            }),
            1
        );
        assert_eq!(
            update_exit_code(&UpdateError::InvalidVersion {
                input: "x".into(),
                reason: "bad".into(),
            }),
            1
        );
    }

    #[test]
    fn service_cmdline_predicates_require_hermes_agent_token() {
        assert!(cmdline_is_gateway("/home/u/hermes-agent gateway"));
        assert!(cmdline_is_gateway("hermes-agent gateway --flag"));
        assert!(!cmdline_is_gateway("hermes-agent tui-gateway"));
        assert!(!cmdline_is_gateway("/usr/bin/gateway"));
        assert!(cmdline_is_tui_gateway("hermes-agent tui-gateway"));
        assert!(!cmdline_is_tui_gateway("hermes-agent gateway"));
        assert!(!cmdline_is_tui_gateway("vim tui-gateway-notes"));
    }

    #[test]
    fn pid_list_parses_and_drops_junk() {
        assert_eq!(parse_pid_list("7, 8,9"), vec![7, 8, 9]);
        assert_eq!(parse_pid_list(""), Vec::<u32>::new());
        assert_eq!(parse_pid_list("0,abc,3"), vec![3]);
    }

    #[test]
    fn format_date_string_matches_python_shape() {
        assert_eq!(format_date_string(0), "Thursday, January 01, 1970");
        assert_eq!(format_date_string(19_782), "Thursday, February 29, 2024");
    }

    struct FakeEnv {
        home: PathBuf,
        hermes_home: Option<String>,
    }

    impl hermes_home::EnvSource for FakeEnv {
        fn var(&self, key: &str) -> Option<String> {
            (key == "HERMES_HOME")
                .then(|| self.hermes_home.clone())
                .flatten()
        }
        fn home_dir(&self) -> Option<PathBuf> {
            Some(self.home.clone())
        }
    }

    #[test]
    fn effective_paths_fall_back_from_python_live_default_home() {
        // Bare defaults: no HERMES_HOME, account home /home/tester —
        // resolution lands on the Python-live home and diverts to
        // the sibling Rust root.
        let resolver = HomeResolver::new(FakeEnv {
            home: PathBuf::from("/home/tester"),
            hermes_home: None,
        });
        let paths = effective_profile_paths(&resolver, "default").expect("paths");
        assert_eq!(
            paths.python_root.as_deref(),
            Some(Path::new("/home/tester/.hermes"))
        );
        assert_eq!(paths.root, PathBuf::from("/home/tester/.hermes-rs"));
        assert_eq!(
            paths.state_db,
            PathBuf::from("/home/tester/.hermes-rs/state.db")
        );
        assert_eq!(
            paths.config,
            PathBuf::from("/home/tester/.hermes-rs/config.yaml")
        );
    }

    #[test]
    fn effective_paths_respect_explicit_rust_home_and_named_profiles() {
        // An explicit Rust-owned HERMES_HOME is used as-is.
        let resolver = HomeResolver::new(FakeEnv {
            home: PathBuf::from("/home/tester"),
            hermes_home: Some("/srv/rust-hermes".to_owned()),
        });
        let paths = effective_profile_paths(&resolver, "default").expect("paths");
        assert!(paths.python_root.is_none());
        assert_eq!(paths.root, PathBuf::from("/srv/rust-hermes"));
        let worker = effective_profile_paths(&resolver, "worker").expect("worker paths");
        assert!(worker.python_root.is_none());
        assert_eq!(
            worker.profile_home,
            PathBuf::from("/srv/rust-hermes/profiles/worker")
        );

        // Explicitly pointing HERMES_HOME at the Python-live home
        // still diverts (the store must never open that DB).
        let resolver = HomeResolver::new(FakeEnv {
            home: PathBuf::from("/home/tester"),
            hermes_home: Some("/home/tester/.hermes".to_owned()),
        });
        let paths = effective_profile_paths(&resolver, "default").expect("paths");
        assert!(paths.python_root.is_some());
        assert_eq!(paths.root, PathBuf::from("/home/tester/.hermes-rs"));
    }

    #[test]
    fn config_model_at_reads_string_and_map_shapes() {
        let dir = tempfile::tempdir().expect("tempdir");
        // Missing file: no model.
        assert_eq!(config_model_at(dir.path()), None);
        // String form.
        std::fs::write(dir.path().join("config.yaml"), "model: openai/gpt-5-mini\n")
            .expect("write config");
        assert_eq!(
            config_model_at(dir.path()).as_deref(),
            Some("openai/gpt-5-mini")
        );
        // Map form with OpenAI provider: bare default.
        std::fs::write(
            dir.path().join("config.yaml"),
            "model:\n  provider: openai\n  default: gpt-4o\n",
        )
        .expect("write config");
        assert_eq!(config_model_at(dir.path()).as_deref(), Some("gpt-4o"));
        // Map form with another provider: provider/default kept whole.
        std::fs::write(
            dir.path().join("config.yaml"),
            "model:\n  provider: anthropic\n  default: claude-sonnet-4\n",
        )
        .expect("write config");
        assert_eq!(
            config_model_at(dir.path()).as_deref(),
            Some("anthropic/claude-sonnet-4")
        );
    }

    #[test]
    fn config_aux_approval_at_reads_block_and_defaults() {
        let dir = tempfile::tempdir().expect("tempdir");
        assert_eq!(
            config_aux_approval_at(dir.path()),
            AuxApprovalConfig::default()
        );
        std::fs::write(
            dir.path().join("config.yaml"),
            "auxiliary:\n  approval:\n    provider: openai\n    model: gpt-4o-mini\n    base_url: https://example.invalid/v1\n    api_key: test-key\n    timeout: 12\n    reasoning_effort: low\n",
        )
        .expect("write config");
        let cfg = config_aux_approval_at(dir.path());
        assert_eq!(cfg.provider, "openai");
        assert_eq!(cfg.model, "gpt-4o-mini");
        assert_eq!(cfg.base_url, "https://example.invalid/v1");
        assert_eq!(cfg.api_key, "test-key");
        assert_eq!(cfg.reasoning_effort, "low");
    }

    #[test]
    fn make_smart_judge_gates_on_provider_and_key() {
        let dir = tempfile::tempdir().expect("tempdir");
        // Unsupported provider: honest None even with a key present.
        std::fs::write(
            dir.path().join("config.yaml"),
            "auxiliary:\n  approval:\n    provider: anthropic\n    api_key: test-key\n",
        )
        .expect("write config");
        let (judge, label) = make_smart_judge(dir.path(), "chat-model");
        assert!(judge.is_none());
        assert!(label.is_none());
        // Supported provider with a configured key: judge + label.
        std::fs::write(
            dir.path().join("config.yaml"),
            "auxiliary:\n  approval:\n    provider: auto\n    model: judge-1\n    api_key: test-key\n",
        )
        .expect("write config");
        let (judge, label) = make_smart_judge(dir.path(), "chat-model");
        assert!(judge.is_some());
        assert_eq!(label.as_deref(), Some("judge-1 via openai"));
        // No aux model: falls back to the chat model.
        std::fs::write(
            dir.path().join("config.yaml"),
            "auxiliary:\n  approval:\n    api_key: test-key\n",
        )
        .expect("write config");
        let (judge, label) = make_smart_judge(dir.path(), "chat-model");
        assert!(judge.is_some());
        assert_eq!(label.as_deref(), Some("chat-model via openai"));
    }

    #[test]
    fn slash_exit_forms_are_exit_commands() {
        assert!(is_exit_command("/exit"));
        assert!(is_exit_command("/quit"));
        assert!(!is_exit_command("/help"));
    }

    fn seed_test_context(profile_home: &Path) -> ChatContext {
        let store =
            StoreHolder::open_own_db(&profile_home.join("state.db")).expect("open own temp db");
        ChatContext {
            profile_name: "default".to_owned(),
            profile_home: profile_home.to_path_buf(),
            model: "gpt-4o-mini".to_owned(),
            session_id: DEMO_SESSION_ID.to_owned(),
            store: Arc::new(store),
            context_length: None,
            skills_roots: Vec::new(),
            approvals: Arc::new(approval::ApprovalState::default()),
            max_turns: None,
            reasoning_effort: None,
            service_tier: None,
            runtime_footer_enabled: false,
            smart_judge: None,
            smart_judge_label: None,
            goal_judge: None,
            compression_enabled: true,
            compression_threshold: None,
            proactive_cooldown: Arc::new(std::sync::Mutex::new(None)),
        }
    }

    async fn seeded_system_contents(ctx: &ChatContext, session_id: &SessionId) -> Vec<String> {
        ctx.store
            .load_messages(session_id)
            .await
            .expect("load messages")
            .into_iter()
            .filter(|m| m.role == "system")
            .filter_map(|m| m.content)
            .collect()
    }

    #[tokio::test]
    async fn seed_row_contains_soul_and_memory_marker_facts_exactly_once() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        std::fs::write(home.join("SOUL.md"), "seed soul marker").expect("write SOUL.md");
        let memories = home.join("memories");
        std::fs::create_dir_all(&memories).expect("create memories dir");
        std::fs::write(memories.join("MEMORY.md"), "seed memory marker fact")
            .expect("write MEMORY.md");
        std::fs::write(memories.join("USER.md"), "seed user marker fact").expect("write USER.md");
        let ctx = seed_test_context(home);
        let session_id = SessionId::new("seed-memory-test");
        seed_system_once(&ctx, &session_id, &[])
            .await
            .expect("seed");
        // Second call is a no-op: the system row lands exactly once.
        seed_system_once(&ctx, &session_id, &[])
            .await
            .expect("seed again");
        let systems = seeded_system_contents(&ctx, &session_id).await;
        assert_eq!(systems.len(), 1, "exactly one seeded system row");
        let prompt = &systems[0];
        assert!(prompt.contains("seed soul marker"), "SOUL text seeded");
        assert!(prompt.contains("MEMORY (your personal notes)"));
        assert!(prompt.contains("seed memory marker fact"));
        assert!(prompt.contains("USER PROFILE (who the user is)"));
        assert!(prompt.contains("seed user marker fact"));
    }

    #[tokio::test]
    async fn seed_row_without_memory_files_has_no_memory_block() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ctx = seed_test_context(dir.path());
        let session_id = SessionId::new("seed-absent-test");
        seed_system_once(&ctx, &session_id, &[])
            .await
            .expect("seed");
        let systems = seeded_system_contents(&ctx, &session_id).await;
        assert_eq!(systems.len(), 1);
        let prompt = &systems[0];
        assert!(!prompt.contains("MEMORY (your personal notes)"));
        assert!(!prompt.contains("USER PROFILE (who the user is)"));
        assert!(prompt.contains("Hermes Agent version"));
    }

    #[tokio::test]
    async fn seed_corrupt_memory_file_still_seeds_user_block() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let memories = home.join("memories");
        std::fs::create_dir_all(&memories).expect("create memories dir");
        std::fs::write(memories.join("MEMORY.md"), [0xff_u8, 0xfe]).expect("write corrupt");
        std::fs::write(memories.join("USER.md"), "seed user marker fact").expect("write USER.md");
        let ctx = seed_test_context(home);
        let session_id = SessionId::new("seed-corrupt-test");
        seed_system_once(&ctx, &session_id, &[])
            .await
            .expect("seed");
        let systems = seeded_system_contents(&ctx, &session_id).await;
        assert_eq!(systems.len(), 1);
        let prompt = &systems[0];
        assert!(!prompt.contains("MEMORY (your personal notes)"));
        assert!(prompt.contains("seed user marker fact"));
    }

    #[test]
    fn config_max_turns_and_base_url_read_profile_config() {
        let dir = tempfile::tempdir().expect("tempdir");
        // Missing config: both stay unset (unbounded / built-in URL).
        assert_eq!(config_max_turns_at(dir.path()), None);
        assert_eq!(config_base_url_at(dir.path()), None);
        std::fs::write(
            dir.path().join("config.yaml"),
            "agent:\n  max_turns: 7\nmodel:\n  base_url: \"https://example.invalid/v1\"\n",
        )
        .expect("write config");
        assert_eq!(config_max_turns_at(dir.path()), Some(7));
        assert_eq!(
            config_base_url_at(dir.path()).as_deref(),
            Some("https://example.invalid/v1")
        );
        // Zero / blank values never become a cap or an endpoint.
        std::fs::write(
            dir.path().join("config.yaml"),
            "agent:\n  max_turns: 0\nmodel:\n  base_url: \"  \"\n",
        )
        .expect("rewrite config");
        assert_eq!(config_max_turns_at(dir.path()), None);
        assert_eq!(config_base_url_at(dir.path()), None);
    }

    #[test]
    fn chat_agent_config_applies_max_turns_cap() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut ctx = seed_test_context(dir.path());
        assert_eq!(chat_agent_config(&ctx).max_iterations, usize::MAX);
        ctx.max_turns = Some(3);
        assert_eq!(chat_agent_config(&ctx).max_iterations, 3);
    }

    #[tokio::test]
    async fn seed_memory_disabled_config_keeps_facts_out() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let memories = home.join("memories");
        std::fs::create_dir_all(&memories).expect("create memories dir");
        std::fs::write(memories.join("MEMORY.md"), "seed memory marker").expect("write MEMORY.md");
        std::fs::write(memories.join("USER.md"), "seed user marker").expect("write USER.md");
        std::fs::write(
            home.join("config.yaml"),
            "memory:\n  memory_enabled: false\n  user_profile_enabled: false\n",
        )
        .expect("write config");
        let ctx = seed_test_context(home);
        let session_id = SessionId::new("seed-memory-disabled-test");
        seed_system_once(&ctx, &session_id, &[])
            .await
            .expect("seed");
        let systems = seeded_system_contents(&ctx, &session_id).await;
        assert_eq!(systems.len(), 1);
        assert!(!systems[0].contains("seed memory marker"), "{}", systems[0]);
        assert!(!systems[0].contains("seed user marker"), "{}", systems[0]);
    }

    #[test]
    fn config_readers_reasoning_tier_footer_backend() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        std::fs::write(
            home.join("config.yaml"),
            "agent:\n  reasoning_effort: HIGH\n  service_tier: priority\nterminal:\n  backend: docker\ndisplay:\n  runtime_footer:\n    enabled: true\n",
        )
        .expect("config");
        assert_eq!(config_reasoning_effort_at(home).as_deref(), Some("high"));
        assert_eq!(config_service_tier_at(home).as_deref(), Some("priority"));
        assert!(config_runtime_footer_at(home));
        assert_eq!(config_terminal_backend_at(home), "docker");
        assert!(!terminal_tool_allowed("docker"));
        assert!(terminal_tool_allowed("local"));
        std::fs::write(
            home.join("config.yaml"),
            "agent:\n  reasoning_effort: bogus\n  service_tier: bogus\n",
        )
        .expect("config2");
        assert_eq!(config_reasoning_effort_at(home), None);
        assert_eq!(config_service_tier_at(home), None);
        assert!(!config_runtime_footer_at(home));
        assert_eq!(config_terminal_backend_at(home), "local");
    }

    #[test]
    fn estop_engage_disengage_and_fleet_root() {
        let dir = tempfile::tempdir().expect("tempdir");
        let profile = dir.path().join("profiles").join("alice");
        std::fs::create_dir_all(&profile).expect("profile");
        assert!(!estop_is_engaged(&profile));
        estop_engage(&profile, "test halt").expect("engage");
        assert!(estop_is_engaged(&profile));
        assert!(dir.path().join("ESTOP").exists());
        assert_eq!(estop_reason(&profile).as_deref(), Some("test halt"));
        estop_disengage(&profile);
        assert!(!estop_is_engaged(&profile));
        // Empty sentinel still counts as engaged.
        std::fs::write(profile.join("ESTOP"), "").expect("touch");
        assert!(estop_is_engaged(&profile));
        assert!(estop_paused_notice(&profile).starts_with("Hermes is paused."));
    }

    #[tokio::test]
    async fn paused_turn_is_refused_before_transport() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        estop_engage(home, "halt").expect("engage");
        let ctx = seed_test_context(home);
        let err = run_one_turn_with_usage(&ctx, "hello", &[], None, None, None)
            .await
            .expect_err("paused must refuse");
        assert!(err.contains("Hermes is paused (halt)."), "{err}");
    }

    #[test]
    fn memory_tool_payload_add_patch_remove() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let add = memory_tool_payload(
            &home.join("memories"),
            &serde_json::json!({"action": "add", "content": "fact one"}),
        );
        assert_eq!(add["success"], true);
        let patch = memory_tool_payload(
            &home.join("memories"),
            &serde_json::json!({"action": "patch", "old_text": "fact", "content": "note"}),
        );
        assert_eq!(patch["success"], true);
        assert_eq!(patch["entries"][0], "note one");
        let removed = memory_tool_payload(
            &home.join("memories"),
            &serde_json::json!({"action": "remove", "old_text": "note"}),
        );
        assert_eq!(removed["success"], true);
        let bad = memory_tool_payload(
            &home.join("memories"),
            &serde_json::json!({"action": "add"}),
        );
        assert_eq!(bad["success"], false);
        let registry = cli_tool_registry(&[], home).expect("registry");
        assert!(
            registry
                .definitions()
                .iter()
                .any(|d| d["function"]["name"] == "memory")
        );
    }

    // -- Wave-7 drivers/misc: compression, judge, cron cores --

    #[tokio::test]
    async fn proactive_compression_fires_persists_and_cools_down_on_failure() {
        use hermes_llm::{FakeTransport, NormalizedResponse, TransportError};
        async fn seeded_ctx(home: &Path, session: &str, pairs: usize) -> ChatContext {
            let mut ctx = seed_test_context(home);
            ctx.context_length = Some(1000);
            ctx.session_id = session.to_owned();
            seed_system_once(&ctx, &SessionId::new(session.to_owned()), &[])
                .await
                .expect("seed system");
            let big = "x".repeat(4000);
            let mut messages = Vec::new();
            for i in 0..pairs {
                for role in ["user", "assistant"] {
                    messages.push(MessageRecord {
                        role: role.to_owned(),
                        content: Some(format!("{role}-{i} {big}")),
                        tool_name: None,
                        tool_calls: None,
                        tool_call_id: None,
                        timestamp: 0.0,
                        message_uid: None,
                    });
                }
            }
            ctx.store
                .append_messages(AppendMessagesRequest {
                    session_id: SessionId::new(session.to_owned()),
                    messages,
                })
                .await
                .expect("append transcript");
            ctx
        }
        // Happy path: over-threshold transcript compresses once
        // through the turn transport and persists the carrier.
        let dir = tempfile::tempdir().expect("tempdir");
        let ctx = seeded_ctx(dir.path(), "proactive-ok", 6).await;
        let transport = FakeTransport::new();
        transport.script_complete([Ok(NormalizedResponse::text("the summary"))]);
        maybe_proactive_compress(&ctx, "next question", &transport).await;
        assert_eq!(transport.request_count(), 1);
        let loaded = ctx
            .store
            .load_messages(&SessionId::new("proactive-ok"))
            .await
            .expect("load");
        assert_eq!(loaded[0].role, "system");
        assert_eq!(
            loaded[1].content.as_deref(),
            Some("[Context compressed]\nthe summary")
        );
        assert!(!proactive_cooldown_armed(&ctx));
        // Failure path: transport error proceeds uncompressed,
        // arms the cooldown, and the next call consumes nothing.
        let dir2 = tempfile::tempdir().expect("tempdir");
        let ctx2 = seeded_ctx(dir2.path(), "proactive-fail", 6).await;
        let failing = FakeTransport::new();
        failing.script_complete([
            Err(TransportError::Transport("wire down".to_owned())),
            Ok(NormalizedResponse::text("too soon")),
        ]);
        maybe_proactive_compress(&ctx2, "next question", &failing).await;
        assert!(proactive_cooldown_armed(&ctx2));
        assert_eq!(failing.request_count(), 1);
        let untouched = ctx2
            .store
            .load_messages(&SessionId::new("proactive-fail"))
            .await
            .expect("load");
        assert!(
            untouched[1]
                .content
                .as_deref()
                .is_some_and(|c| c.starts_with("user-0")),
            "transcript must be unchanged after a failed attempt"
        );
        maybe_proactive_compress(&ctx2, "again", &failing).await;
        assert_eq!(
            failing.request_count(),
            1,
            "cooldown must suppress the retry"
        );
        // Below threshold: no summarizer call at all.
        let dir3 = tempfile::tempdir().expect("tempdir");
        let ctx3 = seeded_ctx(dir3.path(), "proactive-small", 1).await;
        let idle = FakeTransport::new();
        idle.script_complete([Ok(NormalizedResponse::text("unused"))]);
        maybe_proactive_compress(&ctx3, "hi", &idle).await;
        assert_eq!(idle.request_count(), 0);
        assert!(!proactive_cooldown_armed(&ctx3));
        // Disabled in config: never attempts. (Own tempdir:
        // a second holder on the same state.db would lock.)
        let dir4 = tempfile::tempdir().expect("tempdir");
        let mut ctx4 = seeded_ctx(dir4.path(), "proactive-off", 6).await;
        ctx4.compression_enabled = false;
        maybe_proactive_compress(&ctx4, "hi", &idle).await;
        assert_eq!(idle.request_count(), 0);
    }

    #[tokio::test]
    async fn goal_judge_transport_times_out_and_config_readers_parse() {
        use hermes_llm::{NormalizedEvent, NormalizedRequest, NormalizedResponse, Transport};
        struct SleepyTransport;
        #[async_trait::async_trait]
        impl Transport for SleepyTransport {
            async fn complete(
                &self,
                _req: &NormalizedRequest,
            ) -> Result<NormalizedResponse, hermes_llm::TransportError> {
                tokio::time::sleep(Duration::from_secs(60)).await;
                Ok(NormalizedResponse::text("late"))
            }
            async fn stream(
                &self,
                _req: &NormalizedRequest,
            ) -> Result<Vec<NormalizedEvent>, hermes_llm::TransportError> {
                Ok(Vec::new())
            }
        }
        let judge = GoalJudgeTransport {
            transport: Arc::new(SleepyTransport),
            model: "m".to_owned(),
            timeout_secs: 0.05,
            reasoning_effort: None,
        };
        let err = judge
            .complete_text("sys", "usr")
            .await
            .expect_err("must time out");
        assert!(err.contains("timed out"), "{err}");

        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("config.yaml"),
            "compression:\n  enabled: false\n  threshold: 0.85\nauxiliary:\n  goal_judge:\n    provider: OLLAMA\n    timeout: 12.5\n    reasoning_effort: HIGH\n",
        )
        .expect("config");
        assert!(!config_compression_enabled_at(dir.path()));
        assert_eq!(config_compression_threshold_at(dir.path()), Some(0.85));
        let aux = config_aux_goal_judge_at(dir.path());
        assert_eq!(aux.provider, "OLLAMA");
        assert_eq!(aux.reasoning_effort, "HIGH");
        assert_eq!(config_aux_timeout_at(dir.path(), "goal_judge"), Some(12.5));
        // Non-OpenAI provider: honestly unavailable, never faked.
        assert!(make_goal_judge(dir.path(), "gpt-4o").is_none());
        // Garbage values fall back to defaults (enabled, unset
        // threshold, default judge timeout).
        std::fs::write(
            dir.path().join("config.yaml"),
            "compression:\n  enabled: maybe\n  threshold: 1.5\n",
        )
        .expect("config");
        assert!(config_compression_enabled_at(dir.path()));
        assert_eq!(config_compression_threshold_at(dir.path()), None);
        assert_eq!(config_aux_timeout_at(dir.path(), "goal_judge"), None);
    }

    #[test]
    fn cron_cores_add_pause_resume_delete_and_refusals() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        // Missing store: mutation refuses without creating one.
        let err = cron_mutate_job(home, "pause", "abc").expect_err("no store");
        assert!(err.contains("No scheduled jobs yet"), "{err}");
        assert!(!home.join("cron.db").exists());
        let (schedule, prompt) =
            tui::parse_cron_schedule_arg("every 30m nightly summary").expect("parse");
        let created = cron_add_job(
            home,
            schedule,
            &prompt,
            None,
            "local".to_owned(),
            String::new(),
            true,
            None,
        )
        .map_err(|(_, e)| e)
        .expect("created");
        assert!(home.join("cron.db").exists());
        let paused = cron_mutate_job(home, "pause", &created.id).expect("pause");
        assert!(paused.starts_with("Paused job "), "{paused}");
        let resumed = cron_mutate_job(home, "resume", &created.id).expect("resume");
        assert!(resumed.starts_with("Resumed job "), "{resumed}");
        let deleted = cron_mutate_job(home, "delete", &created.id).expect("delete");
        assert!(deleted.starts_with("Deleted job "), "{deleted}");
        let gone = cron_mutate_job(home, "delete", &created.id).expect_err("already gone");
        assert!(gone.contains("No such job"), "{gone}");
        // --deliver splitting.
        assert_eq!(
            split_cron_deliver(None).expect("default"),
            ("local".to_owned(), String::new())
        );
        assert_eq!(
            split_cron_deliver(Some("telegram:42")).expect("platform"),
            ("telegram".to_owned(), "42".to_owned())
        );
        assert_eq!(
            split_cron_deliver(Some("42")).expect("bare"),
            ("local".to_owned(), "42".to_owned())
        );
        assert!(split_cron_deliver(Some("telegram:")).is_err());
        assert!(split_cron_deliver(Some(" ")).is_err());
    }
}
