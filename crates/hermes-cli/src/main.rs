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

/// Stable demo session id used by the Wave 1 chat skeleton.
const DEMO_SESSION_ID: &str = "chat-demo";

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
    about = "Hermes Agent (Rust port, Wave 1 skeleton)"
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
    let store = StoreHolder::open_own_db(&db_path).map_err(|e| e.to_string())?;
    Ok(ChatContext {
        profile_name: profile.to_owned(),
        profile_home,
        store: Arc::new(store),
    })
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
    let session_id = SessionId::new(DEMO_SESSION_ID);
    seed_system_once(ctx, &session_id).await?;
    let model = std::env::var("HERMES_LLM_MODEL").unwrap_or_else(|_| "gpt-4o-mini".to_owned());
    let registry = Arc::new(HermesToolRegistry::new());
    registry.register_file_read().map_err(|e| e.to_string())?;
    let agent = Agent::new(
        make_transport(&model),
        ctx.store.clone(),
        registry,
        AgentConfig::new(model),
    );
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

/// URL printed by `dashboard` before serving. The port comes from
/// the troll-leased `PORT_DASHBOARD` environment (never hardcoded);
/// without it the daemon binds an ephemeral loopback port, so the
/// hint says so instead of inventing an address.
fn dashboard_url_hint() -> String {
    match std::env::var("PORT_DASHBOARD") {
        Ok(raw) => match raw.trim().parse::<u16>() {
            Ok(port) => format!("http://127.0.0.1:{port}/"),
            Err(_) => "listening on loopback (PORT_DASHBOARD is not a port number)".to_owned(),
        },
        Err(_) => {
            "listening on loopback (set PORT_DASHBOARD via troll for a stable URL)".to_owned()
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
        println!("hermes {}", env!("CARGO_PKG_VERSION"));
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
            println!("Hermes dashboard: {}", dashboard_url_hint());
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
        // The hint must never invent a hardcoded port: with the compat
        // env var set it formats that port; without it, it says the
        // daemon is on an ephemeral loopback port.
        let saved = std::env::var("PORT_DASHBOARD").ok();
        unsafe {
            std::env::set_var("PORT_DASHBOARD", "10002");
        }
        assert_eq!(dashboard_url_hint(), "http://127.0.0.1:10002/");
        unsafe {
            std::env::remove_var("PORT_DASHBOARD");
        }
        assert!(dashboard_url_hint().contains("loopback"));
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
