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
//! implemented read-only; `gateway`/`cron`/`model`/`setup` are stubs.
//!
//! Persistence goes through `hermes-store`'s `SessionPort` on the
//! profile's own `state.db` (created/opened by `StoreHolder`; the store
//! refuses the Python live default DB path). The transport is the real
//! OpenAI-chat wire when a provider key is configured
//! (`OPENAI_API_KEY`/`HERMES_LLM_API_KEY`, optional
//! `HERMES_LLM_BASE_URL`/`HERMES_LLM_MODEL`); without a key a local echo
//! transport answers so the vertical slice runs offline. System-prompt
//! assembly (`hermes-context`) is not yet injected into turns; that
//! lands with the Wave 2 context assembler.

use std::io::IsTerminal;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use clap::{Args, Parser, Subcommand};
use hermes_agent::{Agent, AgentConfig};
use hermes_context::{PromptFacts, assemble_system_prompt_min};
use hermes_contracts::{
    AppendMessagesRequest, EnsureSessionRequest, MessageRecord, SessionId, SessionPort,
};
use hermes_home::{HomeResolver, ProcessEnv, validate_profile_name};
use hermes_llm::{
    NormalizedEvent, NormalizedRequest, NormalizedResponse, OpenAiChatConfig, OpenAiChatTransport,
    Transport, TransportError,
};
use hermes_store::StoreHolder;
use hermes_tools::HermesToolRegistry;
use reedline::{DefaultPrompt, Reedline, Signal};
use tokio::sync::mpsc;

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
    Cron,
    /// Print resolved Hermes home paths for the selected profile
    Doctor,
    /// Model selection
    Model,
    /// First-run setup
    Setup,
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

/// Everything one chat turn needs, resolved once per invocation.
struct ChatContext {
    profile_name: String,
    profile_home: PathBuf,
    store: Arc<StoreHolder>,
}

fn build_chat_context(
    resolver: &HomeResolver<ProcessEnv>,
    profile: &str,
) -> Result<ChatContext, String> {
    let profile_home = resolver
        .ensure_profile_home(profile)
        .map_err(|e| e.to_string())?;
    let db_path = resolver
        .profile_state_db(profile)
        .map_err(|e| e.to_string())?;
    // Default-profile home resolution lands on ~/.hermes, the Python
    // install home, whose state.db the store rightly refuses to open.
    // Degrade gracefully: keep Rust data in the sibling ~/.hermes-rs
    // root instead of failing bare `hermes` on a Python machine.
    if is_python_live_shape(&db_path) {
        let root = resolver.hermes_root().map_err(|e| e.to_string())?;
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
        std::fs::create_dir_all(&fallback_home).map_err(|e| e.to_string())?;
        let fallback_db = fallback_home.join("state.db");
        eprintln!(
            "note: {} is the Python live home; using {} for Rust data \
             (set HERMES_HOME to choose a different root)",
            root.display(),
            fallback_root.display()
        );
        let store = StoreHolder::open_own_db(&fallback_db).map_err(|e| e.to_string())?;
        return Ok(ChatContext {
            profile_name: profile.to_owned(),
            profile_home: fallback_home,
            store: Arc::new(store),
        });
    }
    let store = StoreHolder::open_own_db(&db_path).map_err(|e| e.to_string())?;
    Ok(ChatContext {
        profile_name: profile.to_owned(),
        profile_home,
        store: Arc::new(store),
    })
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

/// Offline echo transport used only when no provider key is configured.
/// Real turns require `OPENAI_API_KEY` (or `HERMES_LLM_API_KEY`).
struct EchoTransport;

#[async_trait::async_trait]
impl Transport for EchoTransport {
    async fn complete(
        &self,
        req: &NormalizedRequest,
    ) -> Result<NormalizedResponse, TransportError> {
        let last = req
            .messages
            .last()
            .and_then(|m| m.get("content"))
            .and_then(|c| c.as_str())
            .unwrap_or_default();
        Ok(NormalizedResponse {
            text: format!("echo: {last}"),
            tool_calls: Vec::new(),
            finish_reason: Some("stop".to_owned()),
            usage: None,
        })
    }

    async fn stream(
        &self,
        req: &NormalizedRequest,
    ) -> Result<Vec<NormalizedEvent>, TransportError> {
        let response = self.complete(req).await?;
        Ok(vec![
            NormalizedEvent::TextDelta(response.text),
            NormalizedEvent::Finish {
                reason: response.finish_reason,
            },
        ])
    }
}

fn make_transport(model: &str) -> Arc<dyn Transport> {
    match std::env::var("OPENAI_API_KEY").or_else(|_| std::env::var("HERMES_LLM_API_KEY")) {
        Ok(key) if !key.is_empty() => {
            let base_url = std::env::var("HERMES_LLM_BASE_URL")
                .unwrap_or_else(|_| "https://api.openai.com/v1".to_owned());
            Arc::new(OpenAiChatTransport::new(OpenAiChatConfig::new(
                base_url,
                Some(key.into()),
                Some(model.to_owned()),
            )))
        }
        _ => Arc::new(EchoTransport),
    }
}

/// Seed the prompt_min system row on a fresh session (Wave 2 assembler
/// replaces prompt_min). No-op once any message exists, so the system
/// row lands exactly once per session transcript.
async fn seed_system_once(ctx: &ChatContext, session_id: &SessionId) -> Result<(), String> {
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
    let facts = PromptFacts {
        version: env!("CARGO_PKG_VERSION").to_owned(),
        home_display: ctx.profile_home.display().to_string(),
        profile_name: ctx.profile_name.clone(),
        date: utc_today_string(),
        ..Default::default()
    };
    ctx.store
        .append_messages(AppendMessagesRequest {
            session_id: session_id.clone(),
            messages: vec![MessageRecord {
                role: "system".to_owned(),
                content: Some(assemble_system_prompt_min(&facts)),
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

async fn run_one_turn(ctx: &ChatContext, user_text: &str) -> Result<String, String> {
    let model = std::env::var("HERMES_LLM_MODEL").unwrap_or_else(|_| "gpt-4o-mini".to_owned());
    let registry = Arc::new(HermesToolRegistry::new());
    registry.register_file_read().map_err(|e| e.to_string())?;
    run_turn_with(
        ctx,
        user_text,
        make_transport(&model),
        registry,
        AgentConfig::new(model),
    )
    .await
}

/// One turn with caller-built transport/registry/config (chat path
/// defaults above; the legacy runner path applies flag overrides).
async fn run_turn_with(
    ctx: &ChatContext,
    user_text: &str,
    transport: Arc<dyn Transport>,
    registry: Arc<HermesToolRegistry>,
    agent_cfg: AgentConfig,
) -> Result<String, String> {
    let session_id = SessionId::new(DEMO_SESSION_ID);
    seed_system_once(ctx, &session_id).await?;
    let agent = Agent::new(transport, ctx.store.clone(), registry, agent_cfg);
    let result = agent
        .run_conversation(&session_id, user_text)
        .await
        .map_err(|e| e.to_string())?;
    result
        .final_response
        .ok_or_else(|| "turn produced no final response".to_owned())
}

fn is_exit_command(line: &str) -> bool {
    matches!(line.trim(), "exit" | "quit")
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
    let (tx, mut rx) = mpsc::channel::<String>(32);
    let producer = tokio::task::spawn_blocking(move || produce_lines(tx));
    while let Some(line) = rx.recv().await {
        let text = line.trim().to_owned();
        if text.is_empty() || is_exit_command(&text) {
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

/// Read-only doctor: resolve and print the selected profile's paths.
/// Creates nothing and opens no database (paths are printed, not used).
fn run_doctor(profile: &str) -> Result<(), String> {
    let resolver = HomeResolver::<ProcessEnv>::process();
    let root = resolver.hermes_root().map_err(|e| e.to_string())?;
    let home = resolver.profile_home(profile).map_err(|e| e.to_string())?;
    let config = resolver.config_path(profile).map_err(|e| e.to_string())?;
    let state_db = resolver
        .profile_state_db(profile)
        .map_err(|e| e.to_string())?;
    println!("profile: {profile}");
    println!("hermes_root: {}", root.display());
    println!("profile_home: {}", home.display());
    println!("config: {}", config.display());
    println!("state_db: {}", state_db.display());
    Ok(())
}

/// Stable dashboard URL printed by `dashboard` before serving, when
/// the troll-leased `PORT_DASHBOARD` environment is set (never
/// hardcoded). Without it the daemon binds an ephemeral loopback
/// port unknown until bind time, so no hint is printed here; the
/// serve startup line reports the actual bound URL instead.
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
/// URL was forced; otherwise the offline echo transport answers,
/// matching the chat path.
fn legacy_transport(
    opts: &LegacyRunOptions,
    providers: &hermes_providers::ProviderRegistry,
) -> Arc<dyn Transport> {
    let env_key = std::env::var("OPENAI_API_KEY")
        .or_else(|_| std::env::var("HERMES_LLM_API_KEY"))
        .ok()
        .filter(|key| !key.is_empty());
    let env_base = std::env::var("HERMES_LLM_BASE_URL")
        .unwrap_or_else(|_| "https://api.openai.com/v1".to_owned());
    let env_model = std::env::var("HERMES_LLM_MODEL").unwrap_or_else(|_| "gpt-4o-mini".to_owned());
    let mut cfg = OpenAiChatConfig::new(
        env_base,
        env_key.map(secrecy::SecretString::from),
        Some(env_model),
    );
    opts.apply_to_transport_config(&mut cfg, providers);
    if cfg.api_key.is_some() || opts.base_url.is_some() {
        Arc::new(OpenAiChatTransport::new(cfg))
    } else {
        Arc::new(EchoTransport)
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
    let transport = legacy_transport(&opts, &providers);
    let mut agent_cfg = AgentConfig::new(
        std::env::var("HERMES_LLM_MODEL").unwrap_or_else(|_| "gpt-4o-mini".to_owned()),
    );
    opts.apply_to_agent_config(&mut agent_cfg, &providers);
    let model_name = agent_cfg.model.clone();

    let outcome = run_turn_with(&ctx, &prompt, transport, registry.clone(), agent_cfg).await;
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

fn run_stub(name: &str, wave: &str) -> ExitCode {
    println!("hermes {name}: not implemented yet ({wave})");
    ExitCode::SUCCESS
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
        Command::Gateway => hermes_daemon::run_gateway().await,
        Command::Dashboard => {
            if let Some(url) = dashboard_url_hint() {
                println!("Hermes dashboard: {url}");
            }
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
        Command::Cron => run_stub("cron", "Wave 2"),
        Command::Model => run_stub("model", "Wave 2"),
        Command::Setup => run_stub("setup", "Wave 2"),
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
    fn format_date_string_matches_python_shape() {
        assert_eq!(format_date_string(0), "Thursday, January 01, 1970");
        assert_eq!(format_date_string(19_782), "Thursday, February 29, 2024");
    }
}
