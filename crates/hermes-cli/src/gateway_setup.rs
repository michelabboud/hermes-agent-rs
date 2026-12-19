//! `hermes gateway setup [telegram]`: configure a chat bot for one profile.
//!
//! The wizard asks for the bot token, who may use the bot, the home chat
//! and how updates arrive, checks the token with Telegram, and saves
//! everything at once through [`hermes_daemon::dashboard_api_messaging`],
//! the code behind the dashboard. Until that last step nothing is written;
//! end of input, Ctrl-C or Ctrl-D at any question cancels.
//!
//! Secrets are read without echo, or from redirected input with
//! `--token-stdin`, and are never taken as arguments, printed back or
//! repeated in an error. That includes clap's usage errors, which quote the
//! offending argument (see [`usage_error`]).
//!
//! Leaving the allowed users empty chooses private pairing: a stranger gets
//! a one-time code that the operator approves. The wizard never offers a
//! bot that is open to everybody, and refuses to finish when some other
//! setting makes it one.
//!
//! Exit codes: 0 done, 1 refused, failed or cancelled, 2 usage.

use std::io::{self, BufRead, IsTerminal as _, Write as _};
use std::process::ExitCode;

use std::collections::HashMap;

use clap::Args;
use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use hermes_agent::turn_factory::{
    DISCORD_ENV_KEYS, MATRIX_ENV_KEYS, ProcessEnvSnapshot, ProfileSecrets, SLACK_ENV_KEYS,
};
use hermes_daemon::cron_ticker::ProfileInfo;
use hermes_daemon::dashboard_api_messaging::{
    ERR_TELEGRAM_USERS, SavedTelegram, TelegramSettings, TelegramUpdates, save_telegram,
    saved_telegram, telegram_api_base, validate_bot,
};
use hermes_daemon::platforms::telegram::{ERR_WEBHOOK_SECRET, ERR_WEBHOOK_URL};
use hermes_daemon::platforms::{
    Binding, Boot, Factory, discord, isolated_secrets, matrix, slack, telegram,
};
use tokio::runtime::Handle;

use crate::pairing::USAGE_EXIT;

const TELEGRAM: &str = "telegram";
const DISCORD: &str = "discord";
const SLACK: &str = "slack";
const MATRIX: &str = "matrix";
/// Shortest secret part of a bot token.
const MIN_TOKEN_SECRET: usize = 30;
/// Longest secret Telegram accepts for a webhook.
const MAX_WEBHOOK_SECRET: usize = 256;
/// Answer that leaves the home chat alone when one is offered.
const NO_HOME: &str = "none";

const ERR_TOKEN_SHAPE: &str = "That is not a bot token. Expected digits, a colon, then at least \
     30 letters, digits, dashes or underscores.";
const ERR_SAVED_TOKEN: &str = "The saved bot token is malformed. Enter a new one.";
const ERR_NO_TOKEN: &str = "A bot token is required. Create a bot with @BotFather on Telegram.";

const USAGE: &str = "\
error: these are not valid arguments for `gateway setup` (they are not repeated here, in case one is a bot token)

Usage: hermes-agent [-p NAME] gateway setup [PLATFORM] [--mode socket|events] [--check] [--token-stdin]

PLATFORM is telegram, discord, slack or matrix. A secret is never an argument: type it when asked, or
pass it on the first line of standard input with --token-stdin. --mode chooses the Slack transport and
--check validates the saved configuration without asking or writing anything. For more information, try
'hermes-agent gateway setup --help'.";

#[derive(Args, Debug)]
pub(crate) struct SetupArgs {
    /// Chat platform to set up: telegram, discord, slack or matrix
    #[arg(value_name = "PLATFORM", default_value = TELEGRAM)]
    platform: String,
    /// Read the secret from the first line of redirected standard input
    ///
    /// The lines after it answer the other questions, in the order they are
    /// asked. A blank line takes the default. Input that ends early cancels
    /// the setup.
    #[arg(long = "token-stdin")]
    token_stdin: bool,
    /// Slack transport: `socket` (the default) or `events`. Only for slack.
    #[arg(long = "mode", value_name = "MODE")]
    mode: Option<String>,
    /// Validate the saved configuration without asking or writing anything
    #[arg(long = "check")]
    check: bool,
}

impl Default for SetupArgs {
    fn default() -> Self {
        Self {
            platform: TELEGRAM.to_owned(),
            token_stdin: false,
            mode: None,
            check: false,
        }
    }
}

/// The display name of a setup `platform`.
fn platform_label(platform: &str) -> &'static str {
    match platform {
        DISCORD => "Discord",
        SLACK => "Slack",
        MATRIX => "Matrix",
        _ => "Telegram",
    }
}

/// Whether `platform` names a platform this setup configures.
fn is_setup_platform(platform: &str) -> bool {
    [TELEGRAM, DISCORD, SLACK, MATRIX].contains(&platform)
}

/// The text to print in place of clap's `error` when `raw` is a `gateway
/// setup` command line: clap quotes the argument it rejects, which here can
/// be a bot token. `None` leaves the error, or the help text, to clap.
pub(crate) fn usage_error(raw: &[String], error: &clap::Error) -> Option<String> {
    let ours = raw.windows(2).any(|words| {
        words[0].eq_ignore_ascii_case("gateway") && words[1].eq_ignore_ascii_case("setup")
    });
    (ours && error.use_stderr()).then(|| USAGE.to_owned())
}

/// `hermes gateway setup` for the selected `profile`.
pub(crate) async fn run(profile: &str, paths: crate::EffectivePaths, args: &SetupArgs) -> ExitCode {
    let platform = args.platform.to_ascii_lowercase();
    if !is_setup_platform(&platform) {
        eprintln!("{USAGE}");
        return ExitCode::from(USAGE_EXIT);
    }
    if args.check {
        return check_platform(profile, &paths, &platform);
    }
    if args.mode.is_some() && platform != SLACK {
        eprintln!("gateway setup: --mode is only for slack. Nothing was changed.");
        return ExitCode::FAILURE;
    }
    let terminal = io::stdin().is_terminal();
    if terminal && args.token_stdin {
        eprintln!(
            "gateway setup: --token-stdin reads redirected input, and standard input is a \
             terminal. Run the command without it to be asked for the token. Nothing was changed."
        );
        return ExitCode::FAILURE;
    }
    if !terminal && !args.token_stdin {
        eprintln!(
            "gateway setup: standard input is not a terminal. Use --token-stdin to read the bot \
             token from its first line. Nothing was changed."
        );
        return ExitCode::FAILURE;
    }
    let profile = ProfileInfo {
        name: profile.to_owned(),
        home: paths.profile_home,
        root: paths.root,
        python_root: paths.python_root,
    };
    if profile.name != hermes_home::DEFAULT_PROFILE && !profile.home.is_dir() {
        eprintln!(
            "gateway setup: profile '{}' does not exist. Nothing was changed.",
            profile.name
        );
        return ExitCode::FAILURE;
    }
    let token_stdin = args.token_stdin;
    let mode = args.mode.clone();
    let label = platform_label(&platform);
    let runtime = Handle::current();
    // Waiting for answers and for the settings lock both block.
    let task = tokio::task::spawn_blocking(move || {
        let profile = &profile;
        let env = &ProcessEnvSnapshot::capture();
        let api_base = &telegram_api_base();
        let runtime = &runtime;
        let run = |io: &mut dyn Console| {
            run_wizard(
                &platform,
                profile,
                env,
                mode.as_deref(),
                api_base,
                runtime,
                token_stdin,
                io,
            )
        };
        if terminal {
            run(&mut Terminal)
        } else {
            run(&mut Redirected(io::stdin().lock()))
        }
    });
    match task.await {
        Ok(Ok(report)) => {
            print!("{report}");
            ExitCode::SUCCESS
        }
        Ok(Err(Stop::Cancelled)) => {
            eprintln!("Setup cancelled. Nothing was changed.");
            ExitCode::FAILURE
        }
        Ok(Err(Stop::Refused(reason))) => {
            eprintln!("gateway setup: {reason}\n{label} was not configured.");
            ExitCode::FAILURE
        }
        Err(e) => {
            eprintln!("gateway setup: cannot finish: {e}");
            ExitCode::FAILURE
        }
    }
}

/// Run the wizard for `platform` (one of [`is_setup_platform`]).
#[allow(clippy::too_many_arguments)]
fn run_wizard(
    platform: &str,
    profile: &ProfileInfo,
    env: &ProcessEnvSnapshot,
    mode: Option<&str>,
    api_base: &str,
    runtime: &Handle,
    token_stdin: bool,
    io: &mut dyn Console,
) -> Result<String, Stop> {
    match platform {
        DISCORD => DiscordSetup {
            profile,
            env,
            token_stdin,
        }
        .run(io),
        SLACK => SlackSetup {
            profile,
            env,
            mode: mode.map(str::to_owned),
            token_stdin,
        }
        .run(io),
        MATRIX => MatrixSetup {
            profile,
            env,
            token_stdin,
        }
        .run(io),
        _ => TelegramSetup {
            profile,
            env,
            api_base,
            runtime,
            token_stdin,
        }
        .run(io),
    }
}

/// Read-only `gateway setup PLATFORM --check`: validate the saved
/// configuration with the platform's own factory and report the same fixed
/// diagnostics the gateway would log. Nothing is asked, written or verified
/// over the network; live credentials are what `gateway status` shows.
fn check_platform(profile: &str, paths: &crate::EffectivePaths, platform: &str) -> ExitCode {
    let profile = ProfileInfo {
        name: profile.to_owned(),
        home: paths.profile_home.clone(),
        root: paths.root.clone(),
        python_root: paths.python_root.clone(),
    };
    if profile.name != hermes_home::DEFAULT_PROFILE && !profile.home.is_dir() {
        eprintln!(
            "gateway setup --check: profile '{}' does not exist. Nothing was changed.",
            profile.name
        );
        return ExitCode::FAILURE;
    }
    let label = platform_label(platform);
    let config = match read_profile_config(&profile.home) {
        Ok(config) => config,
        Err(e) => {
            eprintln!("gateway setup --check: {e}");
            return ExitCode::FAILURE;
        }
    };
    let secrets = isolated_secrets(&profile, &ProcessEnvSnapshot::capture());
    let boot = Boot {
        profile: &profile,
        config: &config,
        secrets: &secrets,
    };
    let factory: Factory = platform_factory(platform);
    match factory(&boot) {
        Ok(None) => {
            println!("{label} is not configured for profile '{}'.", profile.name);
            ExitCode::FAILURE
        }
        Ok(Some(_)) => {
            println!("{label} is configured for profile '{}'.", profile.name);
            ExitCode::SUCCESS
        }
        Err(reason) => {
            eprintln!("gateway setup --check: {label}: {reason}");
            ExitCode::FAILURE
        }
    }
}

/// The profile's `config.yaml` as a value: missing or blank is null.
fn read_profile_config(home: &std::path::Path) -> Result<serde_json::Value, String> {
    let path = home.join("config.yaml");
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(serde_json::Value::Null),
        Err(e) => {
            return Err(format!(
                "cannot read {}: {e}; nothing was changed",
                path.display()
            ));
        }
    };
    if text.trim().is_empty() {
        return Ok(serde_json::Value::Null);
    }
    let config: serde_json::Value = hermes_yaml::parse_yaml_to_value(&text).map_err(|e| {
        format!(
            "{} does not parse ({}); nothing was changed",
            path.display(),
            e
        )
    })?;
    if !config.is_null() && !config.is_object() {
        return Err(format!(
            "{} is not a mapping; nothing was changed",
            path.display()
        ));
    }
    Ok(config)
}

/// Why a setup ended without saving.
#[derive(Debug, PartialEq, Eq)]
enum Stop {
    /// The operator left, or the input ended.
    Cancelled,
    /// An answer, the bot or the settings were refused. Never holds a secret.
    Refused(String),
}

/// Where the answers come from.
trait Console {
    /// Whether someone is there to be asked again after a wrong answer.
    fn interactive(&self) -> bool;
    /// One answer; `None` is the end of the input or a cancel.
    fn line(&mut self, prompt: &str) -> io::Result<Option<String>>;
    /// [`Self::line`] for a secret: never shown while it is typed.
    fn secret(&mut self, prompt: &str) -> io::Result<Option<String>>;
    /// Tell the operator something between two questions.
    fn say(&mut self, text: &str);
}

/// The operator's terminal. Prompts go to stderr, so that redirecting the
/// result does not hide the questions.
struct Terminal;

impl Console for Terminal {
    fn interactive(&self) -> bool {
        true
    }

    fn line(&mut self, prompt: &str) -> io::Result<Option<String>> {
        show(prompt)?;
        read_line(&mut io::stdin().lock())
    }

    fn secret(&mut self, prompt: &str) -> io::Result<Option<String>> {
        // Echo is off before the prompt invites typing.
        let _raw = RawMode::enter()?;
        show(prompt)?;
        let mut typed = String::new();
        loop {
            match event::read()? {
                Event::Key(key) => match press(&mut typed, key) {
                    Typed::More => {}
                    Typed::Done => return Ok(Some(typed)),
                    Typed::Cancelled => return Ok(None),
                },
                Event::Paste(text) => typed.push_str(&text),
                _ => {}
            }
        }
    }

    fn say(&mut self, text: &str) {
        eprintln!("{text}");
    }
}

/// Redirected input, one answer per line and nothing prompted.
struct Redirected<R>(R);

impl<R: BufRead> Console for Redirected<R> {
    fn interactive(&self) -> bool {
        false
    }

    fn line(&mut self, _prompt: &str) -> io::Result<Option<String>> {
        read_line(&mut self.0)
    }

    fn secret(&mut self, prompt: &str) -> io::Result<Option<String>> {
        self.line(prompt)
    }

    fn say(&mut self, text: &str) {
        eprintln!("{text}");
    }
}

fn show(prompt: &str) -> io::Result<()> {
    let mut err = io::stderr();
    err.write_all(prompt.as_bytes())?;
    err.flush()
}

fn read_line(input: &mut impl BufRead) -> io::Result<Option<String>> {
    let mut line = String::new();
    Ok((input.read_line(&mut line)? > 0).then_some(line))
}

/// Raw mode, without echo, until dropped: on an answer, a cancel, an error
/// and a panic alike.
struct RawMode;

impl RawMode {
    fn enter() -> io::Result<Self> {
        crossterm::terminal::enable_raw_mode()?;
        Ok(Self)
    }
}

impl Drop for RawMode {
    fn drop(&mut self) {
        let restored = crossterm::terminal::disable_raw_mode();
        // The Enter that ended the answer was not echoed either.
        eprintln!();
        if let Err(e) = restored {
            eprintln!("warning: cannot restore the terminal ({e}). Run `stty sane`.");
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Typed {
    More,
    Done,
    Cancelled,
}

/// Apply one key to the hidden answer.
fn press(typed: &mut String, key: KeyEvent) -> Typed {
    if key.kind == KeyEventKind::Release {
        return Typed::More;
    }
    let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
    match key.code {
        KeyCode::Enter => return Typed::Done,
        KeyCode::Esc => return Typed::Cancelled,
        KeyCode::Char('c' | 'd') if ctrl => return Typed::Cancelled,
        // A line feed, which a paste can hold, reads as Ctrl-J in raw mode.
        KeyCode::Char('j' | 'm') if ctrl => return Typed::Done,
        KeyCode::Char('u') if ctrl => typed.clear(),
        KeyCode::Backspace => {
            typed.pop();
        }
        KeyCode::Char(c) if !ctrl && !key.modifiers.contains(KeyModifiers::ALT) => typed.push(c),
        _ => {}
    }
    Typed::More
}

/// Ask until `parse` accepts the answer. Redirected input gets one try.
fn ask<T>(
    io: &mut dyn Console,
    hidden: bool,
    prompt: &str,
    parse: impl Fn(&str) -> Result<T, &'static str>,
) -> Result<T, Stop> {
    loop {
        let answer = if hidden {
            io.secret(prompt)
        } else {
            io.line(prompt)
        };
        let answer = answer
            .map_err(|e| Stop::Refused(format!("cannot read the answer: {e}")))?
            .ok_or(Stop::Cancelled)?;
        match parse(answer.trim()) {
            Ok(value) => return Ok(value),
            Err(reason) if io.interactive() => io.say(reason),
            Err(reason) => return Err(Stop::Refused(reason.to_owned())),
        }
    }
}

/// The Telegram wizard for one profile.
struct TelegramSetup<'a> {
    profile: &'a ProfileInfo,
    /// The process environment the gateway would see.
    env: &'a ProcessEnvSnapshot,
    /// Bot API server that checks the token.
    api_base: &'a str,
    runtime: &'a Handle,
    /// The token must come from the input: a blank one is not "keep".
    token_stdin: bool,
}

impl TelegramSetup<'_> {
    /// Ask, check and save. Returns what to print.
    fn run(&self, io: &mut dyn Console) -> Result<String, Stop> {
        let saved = saved_telegram(self.profile).map_err(|e| Stop::Refused(e.to_owned()))?;
        let token = self.token(io, &saved)?;
        let bot = self
            .runtime
            .block_on(validate_bot(&token, self.api_base))
            .map_err(Stop::Refused)?;
        let bot: String = bot.chars().filter(|c| is_username_char(*c)).collect();
        if !bot.is_empty() {
            io.say(&format!("Telegram knows this bot as @{bot}."));
        }

        let users = ask(
            io,
            false,
            "Telegram user ids that may use the bot, separated by commas. @userinfobot tells \
             you yours.\nThey replace the saved list. Leave empty for private pairing, where you \
             approve each person: ",
            parse_users,
        )?;
        let admin = if users.is_empty() {
            None
        } else {
            ask(
                io,
                false,
                "Admin user id for direct messages, one of those. Others then run only the \
                 commands you allow. Leave empty to change nothing: ",
                |answer| match answer {
                    "" => Ok(None),
                    id if users.iter().any(|user| user == id) => Ok(Some(id.to_owned())),
                    _ => Err("The admin must be one of the allowed Telegram user ids."),
                },
            )?
        };
        let home = home(io, &saved, users.first().map(String::as_str))?;
        let updates = self.updates(io, &saved)?;

        let private = users.is_empty();
        let settings = TelegramSettings {
            token,
            users,
            admin,
            home,
            updates,
        };
        save_telegram(self.profile, self.env, &settings).map_err(Stop::Refused)?;

        let access = if private {
            "The bot is private: a new user gets a code, and you approve it."
        } else {
            "Only the allowed users and those you approved can use the bot."
        };
        let command = if self.profile.name == hermes_home::DEFAULT_PROFILE {
            "hermes-agent".to_owned()
        } else {
            format!("hermes-agent -p {}", self.profile.name)
        };
        Ok(format!(
            "Telegram configured. Start or restart the gateway.\n{access}\n\
             List pairing requests with: {command} pairing list\n"
        ))
    }

    /// A bot token of the right shape: the one given, or the saved one.
    fn token(&self, io: &mut dyn Console, saved: &SavedTelegram) -> Result<String, Stop> {
        let saved = saved.token.as_deref().filter(|_| !self.token_stdin);
        let prompt = if saved.is_some() {
            "Telegram bot token (hidden; Enter keeps the saved one): "
        } else {
            "Telegram bot token from @BotFather (hidden): "
        };
        ask(io, true, prompt, |answer| match (answer, saved) {
            ("", Some(saved)) if is_bot_token(saved) => Ok(saved.to_owned()),
            ("", Some(_)) => Err(ERR_SAVED_TOKEN),
            ("", None) => Err(ERR_NO_TOKEN),
            (token, _) if is_bot_token(token) => Ok(token.to_owned()),
            _ => Err(ERR_TOKEN_SHAPE),
        })
    }

    /// Polling or webhook; Enter keeps the saved way, and polling is the
    /// first one.
    fn updates(
        &self,
        io: &mut dyn Console,
        saved: &SavedTelegram,
    ) -> Result<TelegramUpdates, Stop> {
        let has_webhook = saved.webhook_url.is_some();
        let webhook = ask(
            io,
            false,
            if has_webhook {
                "Receive updates by `polling` or `webhook` (Enter keeps webhook): "
            } else {
                "Receive updates by `polling` or `webhook` (Enter for polling): "
            },
            |answer| match answer.to_ascii_lowercase().as_str() {
                "" => Ok(has_webhook),
                "polling" => Ok(false),
                "webhook" => Ok(true),
                _ => Err("Answer `polling` or `webhook`."),
            },
        )?;
        if !webhook {
            return Ok(TelegramUpdates::Polling);
        }
        let route = format!("/webhooks/{TELEGRAM}/{}", self.profile.name);
        let keeps = |saved: &Option<String>| match saved {
            Some(_) => "; Enter keeps the saved one",
            None => "",
        };
        // The factory checks the whole URL when the settings are saved.
        let url = ask(
            io,
            false,
            &format!(
                "Public address of this gateway, https://<host>{route}{}: ",
                keeps(&saved.webhook_url)
            ),
            |answer| match (answer, &saved.webhook_url) {
                ("", Some(saved)) => Ok(saved.clone()),
                (url, _) if url.starts_with("https://") && url.ends_with(&route) => {
                    Ok(url.to_owned())
                }
                _ => Err(ERR_WEBHOOK_URL),
            },
        )?;
        let secret = ask(
            io,
            true,
            &format!(
                "Webhook secret, 1-{MAX_WEBHOOK_SECRET} letters, digits, dashes or underscores \
                 (hidden{}): ",
                keeps(&saved.webhook_secret)
            ),
            |answer| match (answer, &saved.webhook_secret) {
                ("", Some(saved)) => Ok(saved.clone()),
                (secret, _) if is_webhook_secret(secret) => Ok(secret.to_owned()),
                _ => Err(ERR_WEBHOOK_SECRET),
            },
        )?;
        Ok(TelegramUpdates::Webhook { url, secret })
    }
}

const ERR_SAVED_SECRET: &str = "The saved secret is malformed. Enter a new one.";
const ERR_HOME_LOCK: &str = "the profile's settings are locked by another writer";
const ERR_HOME_READ: &str = "the profile's settings could not be read";
const ERR_HOME_CONFIG: &str = "the profile's config.yaml is not a mapping";
const ERR_HOME_WRITE: &str = "the profile's settings could not be written";
const HOME_DISPLAY_NAME: &str = "Home";

/// What a profile's files already hold for a new platform: the saved
/// values of its settings, with no distinction between secret and plain.
/// It holds secrets, so it has no `Debug`.
struct SavedState {
    vars: HashMap<String, String>,
    has_home: bool,
}

impl SavedState {
    fn get(&self, key: &str) -> Option<&str> {
        self.vars.get(key).map(String::as_str)
    }
}

/// The saved settings of `platform`: its `.env` values plus whether a home
/// is configured in either file.
fn saved_state(profile: &ProfileInfo, platform: &str, home_key: &str) -> Result<SavedState, Stop> {
    let file = ProfileSecrets::load(
        &ProcessEnvSnapshot::default(),
        &profile.home,
        profile.python_root.as_deref(),
    );
    let has_env_home = file
        .get(home_key)
        .map(str::trim)
        .is_some_and(|value| !value.is_empty());
    let config =
        read_profile_config(&profile.home).map_err(|_| Stop::Refused(ERR_HOME_READ.to_owned()))?;
    let has_yaml_home = config
        .get("platforms")
        .and_then(|platforms| platforms.get(platform))
        .and_then(|section| section.get("home_channel"))
        .is_some_and(|home| !home.is_null());
    let mut collected: HashMap<String, String> = HashMap::new();
    for key in platform_keys(platform) {
        if let Some(value) = file
            .get(key)
            .map(str::trim)
            .filter(|value| !value.is_empty())
        {
            collected.insert((*key).to_owned(), value.to_owned());
        }
    }
    Ok(SavedState {
        vars: collected,
        has_home: has_env_home || has_yaml_home,
    })
}

/// The settings keys the daemon's factory reads for `platform`.
fn platform_keys(platform: &str) -> &'static [&'static str] {
    match platform {
        DISCORD => &DISCORD_ENV_KEYS,
        SLACK => &SLACK_ENV_KEYS,
        MATRIX => &MATRIX_ENV_KEYS,
        _ => &[],
    }
}

/// The factory that validates `platform`.
fn platform_factory(platform: &str) -> Factory {
    match platform {
        DISCORD => discord::build,
        SLACK => slack::build,
        MATRIX => matrix::build,
        _ => telegram::build,
    }
}

/// A kept-or-new secret: blank keeps the saved value, which must still be
/// well-formed; without a saved value a new one is required. `validate`
/// rejects a malformed answer without repeating it.
fn secret_kept(
    io: &mut dyn Console,
    prompt: &str,
    missing: &'static str,
    saved: Option<&str>,
    token_stdin: bool,
    validate: fn(&str) -> Result<(), &'static str>,
) -> Result<String, Stop> {
    let saved = saved.filter(|_| !token_stdin);
    ask(io, true, prompt, |answer| match (answer, saved) {
        ("", Some(saved)) => validate(saved)
            .map(|()| saved.to_owned())
            .map_err(|_| ERR_SAVED_SECRET),
        ("", None) => Err(missing),
        (answer, _) => validate(answer)
            .map(|()| answer.to_owned())
            .map_err(|reason| reason),
    })
}

/// A kept-or-new plain setting with the same blank-keeps semantics.
fn setting_kept(
    io: &mut dyn Console,
    prompt: &str,
    missing: &'static str,
    saved: Option<&str>,
    validate: fn(&str) -> Result<(), &'static str>,
) -> Result<String, Stop> {
    ask(io, false, prompt, |answer| match (answer, saved) {
        ("", Some(saved)) => validate(saved)
            .map(|()| saved.to_owned())
            .map_err(|_| ERR_SAVED_SECRET),
        ("", None) => Err(missing),
        (answer, _) => validate(answer)
            .map(|()| answer.to_owned())
            .map_err(|reason| reason),
    })
}

/// Plain visible text with no whitespace, control or non-ASCII bytes.
fn is_token_text(value: &str) -> bool {
    !value.is_empty() && value.bytes().all(|b| b > b' ' && b < 0x7f)
}

/// A Discord snowflake: digits only, a positive number.
fn is_snowflake(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 20
        && id.bytes().all(|b| b.is_ascii_digit())
        && id.parse::<u64>().is_ok_and(|n| n > 0)
}

fn validate_discord_token(token: &str) -> Result<(), &'static str> {
    if !is_token_text(token) {
        return Err(
            "That is not a Discord bot token: it must not contain whitespace. Copy it again \
             from the Bot page.",
        );
    }
    if token.bytes().all(|b| b.is_ascii_digit()) {
        return Err(
            "That looks like a numeric application ID, not a bot token. Paste the bot token from \
             the Bot page, not the application ID.",
        );
    }
    Ok(())
}

fn validate_discord_id(id: &str) -> Result<(), &'static str> {
    if is_snowflake(id) {
        Ok(())
    } else {
        Err(
            "That is not a Discord id. With Developer Mode on, right-click the bot or channel and \
             choose Copy User ID.",
        )
    }
}

fn validate_team(team: &str) -> Result<(), &'static str> {
    if team.len() > 1 && team.starts_with('T') && team.bytes().all(|b| b.is_ascii_alphanumeric()) {
        Ok(())
    } else {
        Err("That is not a Slack team id: it starts with T, then letters and digits.")
    }
}

fn validate_conversation(id: &str) -> Result<(), &'static str> {
    let mut chars = id.chars();
    let kind = chars.next();
    if id.len() > 1
        && matches!(kind, Some('C') | Some('G') | Some('D'))
        && id.bytes().all(|b| b.is_ascii_alphanumeric())
    {
        Ok(())
    } else {
        Err(
            "That is not a Slack channel id: it starts with C, G or D, then letters and digits. \
             Copy the link to the channel to find it.",
        )
    }
}

fn validate_slack_bot_token(token: &str) -> Result<(), &'static str> {
    if is_token_text(token) && token.starts_with("xoxb-") {
        Ok(())
    } else {
        Err("That is not a Slack bot token: it starts with xoxb-.")
    }
}

fn validate_slack_app_token(token: &str) -> Result<(), &'static str> {
    if is_token_text(token) && token.starts_with("xapp-") {
        Ok(())
    } else {
        Err("That is not a Slack app-level token: it starts with xapp-.")
    }
}

fn validate_secret(secret: &str) -> Result<(), &'static str> {
    if is_token_text(secret) {
        Ok(())
    } else {
        Err("That must not be blank or contain whitespace.")
    }
}

fn validate_homeserver(url: &str) -> Result<(), &'static str> {
    if url.starts_with("https://") && !url.chars().any(char::is_whitespace) {
        Ok(())
    } else {
        Err("That is not a homeserver URL: it starts with https:// and has no spaces.")
    }
}

fn validate_mxid(id: &str) -> Result<(), &'static str> {
    if id.starts_with('@') && id.contains(':') && !id.chars().any(char::is_whitespace) {
        Ok(())
    } else {
        Err("That is not a Matrix user id: it looks like @user:server.")
    }
}

fn validate_room(id: &str) -> Result<(), &'static str> {
    if id.starts_with('!') && id.contains(':') && !id.chars().any(char::is_whitespace) {
        Ok(())
    } else {
        Err("That is not a Matrix room id: it looks like !room:server.")
    }
}

/// Comma- or blank-separated entries, each accepted by `validate`, in order
/// and without repeats. Empty means no allowlist.
fn parse_handles(
    answer: &str,
    validate: fn(&str) -> Result<(), &'static str>,
) -> Result<Vec<String>, &'static str> {
    let mut handles = Vec::new();
    for entry in answer
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|entry| !entry.is_empty())
    {
        validate(entry)?;
        if !handles.contains(&entry.to_owned()) {
            handles.push(entry.to_owned());
        }
    }
    Ok(handles)
}

/// The id inside the mention and prefix forms clients copy (`<@123>`,
/// `<@!123>`, `user:123`): the stored form is always the bare id.
fn strip_discord_mention(entry: &str) -> &str {
    let mut id = entry;
    if let Some(stripped) = id
        .strip_prefix("<@")
        .and_then(|rest| rest.strip_suffix('>'))
    {
        id = stripped.strip_prefix('!').unwrap_or(stripped);
    }
    if let Some(rest) = id.strip_prefix("user:") {
        id = rest;
    }
    id
}

/// Discord user ids, stripped of mention forms first.
fn parse_discord_users(answer: &str) -> Result<Vec<String>, &'static str> {
    let mut users = Vec::new();
    for entry in answer
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|entry| !entry.is_empty())
    {
        let id = strip_discord_mention(entry);
        if !is_snowflake(id) {
            return Err("Allowed Discord user IDs must be numeric.");
        }
        if !users.contains(&id.to_owned()) {
            users.push(id.to_owned());
        }
    }
    Ok(users)
}

fn pairing_command(profile: &ProfileInfo) -> String {
    if profile.name == hermes_home::DEFAULT_PROFILE {
        "hermes-agent".to_owned()
    } else {
        format!("hermes-agent -p {}", profile.name)
    }
}

/// What a finished new-platform setup prints: never a value.
fn configured_report(profile: &ProfileInfo, label: &str, paired: bool) -> String {
    let access = if paired {
        "No allowlist is set: new users pair before they can use the bot."
    } else {
        "Only the allowed users and those you approve can use the bot."
    };
    let command = pairing_command(profile);
    format!(
        "{label} configured. Start or restart the gateway.\n{access}\n\
         List pairing requests with: {command} pairing list\n"
    )
}

/// The Discord wizard for one profile: token, bot user id, allowlist and an
/// optional home channel. The token is never verified over the network here;
/// the gateway's own factory validates everything before anything is saved.
struct DiscordSetup<'a> {
    profile: &'a ProfileInfo,
    env: &'a ProcessEnvSnapshot,
    token_stdin: bool,
}

impl DiscordSetup<'_> {
    fn run(&self, io: &mut dyn Console) -> Result<String, Stop> {
        io.say(
            "Discord needs a bot with the bot and application command scopes. In the Developer \
             Portal invite it with Send Messages, Embed Links, Attach Files, Read Message History, \
             Add Reactions, View Channels, thread permissions, and the voice permissions for voice \
             features. Turn on the Message Content Intent under Privileged Gateway Intents, or \
             Discord refuses the connection; the optional Server Members Intent is needed for \
             username or role tools.",
        );
        let saved = saved_state(self.profile, DISCORD, "DISCORD_HOME_CHANNEL")?;
        let token_prompt = if saved.get("DISCORD_BOT_TOKEN").is_some() {
            "Discord bot token (hidden; Enter keeps the saved one): "
        } else {
            "Discord bot token from the Bot page (hidden): "
        };
        let token = secret_kept(
            io,
            token_prompt,
            "A Discord bot token is required. Create one in the Developer Portal.",
            saved.get("DISCORD_BOT_TOKEN"),
            self.token_stdin,
            validate_discord_token,
        )?;
        let account = setting_kept(
            io,
            "Discord bot user id (Developer Mode on, right-click the bot, Copy User ID): ",
            "A Discord bot user id is required.",
            saved.get("DISCORD_ACCOUNT_ID"),
            validate_discord_id,
        )?;
        let users = ask(
            io,
            false,
            "Discord user ids that may use the bot, separated by commas. They replace the saved \
             list. Leave empty for private pairing, where you approve each person: ",
            parse_discord_users,
        )?;
        let home_hint = if saved.has_home {
            "Enter keeps the saved one"
        } else {
            "Enter for none; /sethome in a channel sets it later"
        };
        let home = ask(
            io,
            false,
            &format!("Home channel id, for scheduled results and notices ({home_hint}): "),
            |answer| match answer {
                "" => Ok(None),
                id if is_snowflake(id) => Ok(Some(id.to_owned())),
                _ => Err(
                    "A home channel id is a numeric Discord channel id; Developer Mode shows it.",
                ),
            },
        )?;
        let mut answers = vec![
            ("DISCORD_BOT_TOKEN".to_owned(), token),
            ("DISCORD_ACCOUNT_ID".to_owned(), account),
            ("DISCORD_ALLOWED_USERS".to_owned(), users.join(",")),
        ];
        if let Some(chat) = &home {
            answers.push(("DISCORD_HOME_CHANNEL".to_owned(), chat.clone()));
        }
        let paired = users.is_empty();
        save_platform(
            self.profile,
            self.env,
            DISCORD,
            "DISCORD_BOT_TOKEN",
            answers,
            home,
        )
        .map_err(Stop::Refused)?;
        Ok(configured_report(self.profile, "Discord", paired))
    }
}

/// The Slack wizard for one profile: team id, bot token, the chosen mode's
/// credential, allowlist and an optional home channel.
struct SlackSetup<'a> {
    profile: &'a ProfileInfo,
    env: &'a ProcessEnvSnapshot,
    mode: Option<String>,
    token_stdin: bool,
}

impl SlackSetup<'_> {
    fn run(&self, io: &mut dyn Console) -> Result<String, Stop> {
        io.say(
            "Slack needs an app with Socket Mode or Events. For Socket Mode, enable it under \
             Settings and create an app-level token with the connections:write scope. For Events, \
             set the Event Subscriptions Request URL to the https address below. Install the app to \
             the workspace, then invite it with /invite in each channel. The app subscribes to \
             message.channels, message.groups, message.im, message.mpim and app_mention, with \
             native slash commands and interactivity. Bot scopes include chat:write, files:read and \
             files:write, plus conversation history for the enabled sources.",
        );
        let saved = saved_state(self.profile, SLACK, "SLACK_HOME_CHANNEL")?;
        let mode = match self.mode.as_deref().map(str::to_ascii_lowercase) {
            Some(mode) if mode == "socket" || mode == "events" => mode,
            Some(_) => return Err(Stop::Refused(slack::ERR_MODE.to_owned())),
            None => ask(
                io,
                false,
                "Receive events with `socket` or `events` mode (Enter for socket): ",
                |answer| match answer {
                    "" | "socket" => Ok("socket".to_owned()),
                    "events" => Ok("events".to_owned()),
                    _ => Err(slack::ERR_MODE),
                },
            )?,
        };
        let socket = mode == "socket";
        let team = setting_kept(
            io,
            "Slack team id (starts with T): ",
            "A Slack team id is required.",
            saved.get("SLACK_ACCOUNT_ID"),
            validate_team,
        )?;
        let bot_token = secret_kept(
            io,
            "Slack bot token (hidden; Enter keeps the saved one): ",
            "A Slack bot token is required. Install the app to the workspace to get one.",
            saved.get("SLACK_BOT_TOKEN"),
            self.token_stdin,
            validate_slack_bot_token,
        )?;
        let credential = if socket {
            secret_kept(
                io,
                "Slack app-level token (hidden; Enter keeps the saved one): ",
                "A Slack app-level token is required for Socket Mode. Create one with the \
                 connections:write scope.",
                saved.get("SLACK_APP_TOKEN"),
                self.token_stdin,
                validate_slack_app_token,
            )
            .map(|token| ("SLACK_APP_TOKEN".to_owned(), token))?
        } else {
            let secret = secret_kept(
                io,
                "Slack signing secret (hidden; Enter keeps the saved one): ",
                "A Slack signing secret is required for Events Mode. Find it under Basic \
                 Information.",
                saved.get("SLACK_SIGNING_SECRET"),
                self.token_stdin,
                validate_secret,
            )?;
            io.say(&format!(
                "Set the app's Event Subscriptions Request URL to \
                 https://<your-host>/webhooks/{SLACK}/{} and reinstall it.",
                self.profile.name
            ));
            ("SLACK_SIGNING_SECRET".to_owned(), secret)
        };
        let users = ask(
            io,
            false,
            "Slack user ids that may use the bot, separated by commas. They replace the saved \
             list. Leave empty for private pairing, where you approve each person: ",
            |answer| {
                parse_handles(answer, |entry| {
                    if entry.chars().any(char::is_whitespace) {
                        Err("Allowed Slack user IDs must not contain whitespace.")
                    } else {
                        Ok(())
                    }
                })
            },
        )?;
        let home_hint = if saved.has_home {
            "Enter keeps the saved one"
        } else {
            "Enter for none; /sethome in a channel sets it later"
        };
        let home = ask(
            io,
            false,
            &format!("Home channel id, for scheduled results and notices ({home_hint}): "),
            |answer| match answer {
                "" => Ok(None),
                id => validate_conversation(id).map(|()| Some(id.to_owned())),
            },
        )?;
        let mut answers = vec![
            ("SLACK_BOT_TOKEN".to_owned(), bot_token),
            credential,
            ("SLACK_MODE".to_owned(), mode),
            ("SLACK_ACCOUNT_ID".to_owned(), team),
            ("SLACK_ALLOWED_USERS".to_owned(), users.join(",")),
        ];
        if let Some(chat) = &home {
            answers.push(("SLACK_HOME_CHANNEL".to_owned(), chat.clone()));
        }
        let paired = users.is_empty();
        save_platform(
            self.profile,
            self.env,
            SLACK,
            "SLACK_BOT_TOKEN",
            answers,
            home,
        )
        .map_err(Stop::Refused)?;
        Ok(configured_report(self.profile, "Slack", paired))
    }
}

/// The Matrix wizard for one profile: homeserver, user id, access token,
/// allowlist and an optional home room. This build sends plaintext only.
struct MatrixSetup<'a> {
    profile: &'a ProfileInfo,
    env: &'a ProcessEnvSnapshot,
    token_stdin: bool,
}

impl MatrixSetup<'_> {
    fn run(&self, io: &mut dyn Console) -> Result<String, Stop> {
        io.say(
            "Matrix works with any homeserver. Use a dedicated bot user or your own account, and \
             make an access token for it. This build sends plaintext only: keep encryption off.",
        );
        let saved = saved_state(self.profile, MATRIX, "MATRIX_HOME_ROOM")?;
        let homeserver = setting_kept(
            io,
            "Homeserver URL (https://matrix.example.org): ",
            "A homeserver URL is required.",
            saved.get("MATRIX_HOMESERVER"),
            validate_homeserver,
        )?;
        let token = secret_kept(
            io,
            "Matrix access token (hidden; Enter keeps the saved one): ",
            "A Matrix access token is required. Make one for the bot user.",
            saved.get("MATRIX_ACCESS_TOKEN"),
            self.token_stdin,
            validate_secret,
        )?;
        let user = setting_kept(
            io,
            "Matrix user id of the bot (@bot:server): ",
            "A Matrix user id is required.",
            saved.get("MATRIX_USER_ID"),
            validate_mxid,
        )?;
        let users = ask(
            io,
            false,
            "Matrix user ids that may use the bot, separated by commas (@user:server). They \
             replace the saved list. Leave empty for the default unauthorized-DM behavior: ",
            |answer| parse_handles(answer, validate_mxid),
        )?;
        let home_hint = if saved.has_home {
            "Enter keeps the saved one"
        } else {
            "Enter for none; /sethome in a room sets it later"
        };
        let home = ask(
            io,
            false,
            &format!("Home room id, for scheduled results and notices ({home_hint}): "),
            |answer| match answer {
                "" => Ok(None),
                id => validate_room(id).map(|()| Some(id.to_owned())),
            },
        )?;
        io.say(
            "Invite the bot to a plaintext room: open an unencrypted room and invite its user id. \
             Encrypted rooms are refused in this build.",
        );
        let mut answers = vec![
            ("MATRIX_HOMESERVER".to_owned(), homeserver),
            ("MATRIX_ACCESS_TOKEN".to_owned(), token),
            ("MATRIX_USER_ID".to_owned(), user),
            ("MATRIX_ALLOWED_USERS".to_owned(), users.join(",")),
        ];
        if let Some(room) = &home {
            answers.push(("MATRIX_HOME_ROOM".to_owned(), room.clone()));
        }
        let paired = users.is_empty();
        save_platform(
            self.profile,
            self.env,
            MATRIX,
            "MATRIX_ACCESS_TOKEN",
            answers,
            home,
        )
        .map_err(Stop::Refused)?;
        Ok(configured_report(self.profile, "Matrix", paired))
    }
}

/// Validate `answers` with the gateway's own factory for `platform`, then
/// save them: `platforms.<platform>` gains `enabled: true` (and the answered
/// home) in `config.yaml`, and the answered settings go to `.env`.
///
/// Validation runs before any write, and a refusal changes nothing. Only
/// changed settings are written, so unrelated entries survive and a blank
/// answer never clears a saved credential (the wizards resolve blanks to the
/// saved value first). `.env` lines stay shell-quoted only when needed.
#[allow(clippy::too_many_arguments)]
fn save_platform(
    profile: &ProfileInfo,
    shell: &ProcessEnvSnapshot,
    platform: &str,
    credential_key: &str,
    answers: Vec<(String, String)>,
    home: Option<String>,
) -> Result<(), String> {
    let label = platform_label(platform);
    let home_dir = profile.home.as_path();
    let is_default = profile.name == hermes_home::DEFAULT_PROFILE;
    let _lock = hermes_config::ConfigWriteLock::acquire(home_dir)
        .map_err(|e| format!("{ERR_HOME_LOCK} ({e})"))?;
    let config_path = home_dir.join("config.yaml");
    let config_before = match std::fs::read_to_string(&config_path) {
        Ok(text) => Some(text),
        Err(e) if e.kind() == io::ErrorKind::NotFound => None,
        Err(e) => return Err(format!("{ERR_HOME_READ} ({e})")),
    };
    let original = match config_before.as_deref() {
        None => serde_json::json!({}),
        Some(text) if text.trim().is_empty() => serde_json::json!({}),
        Some(text) => hermes_yaml::parse_yaml_to_value(text)
            .map_err(|e| format!("config.yaml does not parse ({e}); nothing was changed"))?,
    };
    if !original.is_object() {
        return Err(format!("{ERR_HOME_CONFIG}; nothing was changed"));
    }
    let file = ProfileSecrets::load(
        &ProcessEnvSnapshot::default(),
        home_dir,
        profile.python_root.as_deref(),
    );
    for (key, value) in &answers {
        if is_default
            && let Some(set) = shell.get(key)
            && set.trim() != *value
        {
            return Err(format!(
                "{key} is set in the environment of this command, where it overrides the \
                 profile's settings. Unset it, then run the setup again."
            ));
        }
    }
    // The candidate settings: answers win over the shell, which wins over
    // the files. Unlisted keys keep their file layer below.
    let mut resolved: Vec<(String, String)> = Vec::new();
    for key in platform_keys(platform)
        .iter()
        .copied()
        .chain(["GATEWAY_ALLOWED_USERS", "GATEWAY_ALLOW_ALL_USERS"])
    {
        let value = answers
            .iter()
            .find(|(answered, _)| answered == key)
            .map(|(_, value)| value.clone())
            .or_else(|| {
                is_default
                    .then(|| shell.get(key))
                    .flatten()
                    .map(str::to_owned)
            })
            .or_else(|| file.get(key).map(str::to_owned))
            .unwrap_or_default();
        resolved.push((key.to_string(), value));
    }
    // The candidate config: enable the platform, set the answered home.
    let mut config = original.clone();
    let section = config
        .as_object_mut()
        .expect("config is a mapping")
        .entry("platforms".to_owned())
        .or_insert_with(|| serde_json::json!({}));
    let section = section
        .as_object_mut()
        .ok_or_else(|| format!("{ERR_HOME_CONFIG}; nothing was changed"))?;
    let section = section
        .entry(platform.to_owned())
        .or_insert_with(|| serde_json::json!({}));
    let section = section
        .as_object_mut()
        .ok_or_else(|| format!("{ERR_HOME_CONFIG}; nothing was changed"))?;
    section.insert("enabled".to_owned(), serde_json::json!(true));
    if let Some(chat) = home.as_deref() {
        let key = if platform == MATRIX {
            "room_id"
        } else {
            "chat_id"
        };
        let mut home_entry = serde_json::Map::new();
        home_entry.insert("platform".to_owned(), serde_json::json!(platform));
        home_entry.insert(key.to_owned(), serde_json::json!(chat));
        home_entry.insert("name".to_owned(), serde_json::json!(HOME_DISPLAY_NAME));
        section.insert(
            "home_channel".to_owned(),
            serde_json::Value::Object(home_entry),
        );
    }
    let candidate_env = ProcessEnvSnapshot::from_vars(resolved);
    let secrets = ProfileSecrets::load(&candidate_env, home_dir, profile.python_root.as_deref());
    let boot = Boot {
        profile,
        config: &config,
        secrets: &secrets,
    };
    let binding = platform_factory(platform)(&boot)
        .map_err(|reason| reason.to_owned())?
        .ok_or_else(|| {
            format!(
                "these settings leave {label} disabled; remove the conflicting enabled: false \
                 choice, then run the setup again."
            )
        })?;
    let allow_key = format!("{}_ALLOWED_USERS", platform.to_ascii_uppercase());
    let paired = answers
        .iter()
        .find(|(key, _)| *key == allow_key)
        .is_none_or(|(_, value)| value.trim().is_empty());
    if let Some(key) = open_grant(platform, &binding, &secrets) {
        return Err(format!(
            "{key} lets anyone use the bot, which conflicts with {}. Remove that setting, then \
             run the setup again.",
            if paired {
                "private pairing"
            } else {
                "a list of allowed users"
            }
        ));
    }
    let credential = answers
        .iter()
        .find(|(key, _)| *key == credential_key)
        .map(|(_, value)| value.as_str())
        .unwrap_or_default();
    if let Some(other) = duplicate_profile(profile, credential_key, credential) {
        return Err(format!(
            "this bot is already configured in profile '{other}', and one bot can serve only one \
             profile. Create another bot for this one."
        ));
    }
    // Only changed settings reach the files.
    let updates: Vec<(String, String)> = answers
        .into_iter()
        .filter(|(key, value)| file.get(key).map(str::trim).unwrap_or_default() != value)
        .collect();
    let config_changed = config != original;
    if config_changed {
        let rendered = hermes_yaml::emit_yaml(&config)
            .map_err(|e| format!("cannot serialize the settings ({e}); nothing was changed"))?;
        hermes_config::atomic_write_config_file(&config_path, rendered.as_bytes())
            .map_err(|e| format!("{ERR_HOME_WRITE} ({e})"))?;
    }
    if updates.is_empty() {
        return Ok(());
    }
    let env_path = home_dir.join(".env");
    let env_before = std::fs::read_to_string(&env_path).unwrap_or_default();
    if let Err(e) = write_credentials_locked(&env_path, &edited_env(&env_before, &updates)) {
        if config_changed {
            match config_before.as_deref() {
                Some(before) => {
                    let _ = std::fs::write(&config_path, before);
                }
                None => {
                    let _ = std::fs::remove_file(&config_path);
                }
            }
        }
        return Err(format!("{ERR_HOME_WRITE} ({e})"));
    }
    Ok(())
}

/// The open-access grant in the candidate settings, if one admits people the
/// operator did not name. Names the key, never a value.
fn open_grant(platform: &str, binding: &Binding, secrets: &ProfileSecrets) -> Option<String> {
    let upper = platform.to_ascii_uppercase();
    let allow_all = format!("{upper}_ALLOW_ALL_USERS");
    let allowed = format!("{upper}_ALLOWED_USERS");
    let on = |key: &str| {
        secrets.get(key).is_some_and(|raw| {
            matches!(
                raw.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
    };
    let wild = |key: &str| {
        secrets
            .get(key)
            .is_some_and(|raw| raw.split(',').any(|part| part.trim() == "*"))
    };
    if binding.admission.allow_all_users {
        if on("GATEWAY_ALLOW_ALL_USERS") {
            return Some("GATEWAY_ALLOW_ALL_USERS".to_owned());
        }
        return Some(allow_all);
    }
    if wild("GATEWAY_ALLOWED_USERS") {
        return Some("GATEWAY_ALLOWED_USERS".to_owned());
    }
    if wild(&allowed) {
        return Some(allowed);
    }
    if binding.admission.allowed_users.is_empty() {
        if on(&allow_all) {
            return Some(allow_all);
        }
        if on("GATEWAY_ALLOW_ALL_USERS") {
            return Some("GATEWAY_ALLOW_ALL_USERS".to_owned());
        }
    }
    None
}

/// Another profile whose `.env` already holds this bot's credential, if one
/// does. One bot serves one profile: the gateway refuses the whole set while
/// two share an account.
fn duplicate_profile(
    profile: &ProfileInfo,
    credential_key: &str,
    credential: &str,
) -> Option<String> {
    if credential.trim().is_empty() {
        return None;
    }
    let mut homes: Vec<(String, std::path::PathBuf)> = Vec::new();
    if profile.name == hermes_home::DEFAULT_PROFILE {
        if let Ok(entries) = std::fs::read_dir(profile.root.join("profiles")) {
            for entry in entries.flatten() {
                if entry.file_type().is_ok_and(|kind| kind.is_dir())
                    && let Some(name) = entry.file_name().to_str()
                {
                    homes.push((name.to_owned(), entry.path()));
                }
            }
        }
    } else {
        homes.push((
            hermes_home::DEFAULT_PROFILE.to_owned(),
            profile.root.clone(),
        ));
        if let Ok(entries) = std::fs::read_dir(profile.root.join("profiles")) {
            for entry in entries.flatten() {
                if entry.file_type().is_ok_and(|kind| kind.is_dir())
                    && let Some(name) = entry.file_name().to_str()
                    && name != profile.name
                {
                    homes.push((name.to_owned(), entry.path()));
                }
            }
        }
    }
    homes.into_iter().find_map(|(name, home)| {
        let text = std::fs::read_to_string(home.join(".env")).ok()?;
        let vars = hermes_config::parse_dotenv_layer(&text).ok()?;
        let same = vars
            .get(credential_key)
            .is_some_and(|value| value.trim() == credential.trim() && !value.trim().is_empty());
        same.then_some(name)
    })
}

/// `.env` with `updates` applied: matching lines are replaced in place (a
/// later duplicate is dropped), the rest is untouched, and new keys append.
/// Values stay bare unless they need single quotes.
fn edited_env(before: &str, updates: &[(String, String)]) -> String {
    if updates.is_empty() {
        return before.to_owned();
    }
    let mut done = vec![false; updates.len()];
    let mut out = String::new();
    for line in before.split_inclusive('\n') {
        match split_env_assignment(line) {
            Some((prefix, key)) if updates.iter().any(|(name, _)| name == key) => {
                let index = updates
                    .iter()
                    .position(|(name, _)| name == key)
                    .expect("key matches");
                if done[index] {
                    continue;
                }
                done[index] = true;
                out.push_str(prefix);
                out.push_str(key);
                out.push('=');
                out.push_str(&quote_env_value(&updates[index].1));
                out.push('\n');
            }
            _ => out.push_str(line),
        }
    }
    for (index, (key, value)) in updates.iter().enumerate() {
        if !done[index] {
            out.push_str(key);
            out.push('=');
            out.push_str(&quote_env_value(value));
            out.push('\n');
        }
    }
    out
}

/// The `export ` prefix (or nothing) and the key of a `KEY=...` line.
/// Comments and malformed lines are not assignments.
fn split_env_assignment(line: &str) -> Option<(&str, &str)> {
    let body = line.strip_suffix('\n').unwrap_or(line);
    let trimmed = body.trim_start();
    if trimmed.starts_with('#') {
        return None;
    }
    let (prefix, rest) = match trimmed.strip_prefix("export") {
        Some(rest) if rest.starts_with(char::is_whitespace) => ("export ", rest.trim_start()),
        Some(_) => return None,
        None => ("", trimmed),
    };
    let (key, _) = rest.split_once('=')?;
    if !key.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
        || key.bytes().next().is_some_and(|b| b.is_ascii_digit())
        || key.is_empty()
    {
        return None;
    }
    Some((prefix, key))
}

/// A `.env` value: bare when every byte is shell-safe, single-quoted
/// otherwise. Blank stays a bare empty assignment.
fn quote_env_value(value: &str) -> String {
    let bare = |b: u8| {
        matches!(
            b,
            b'0'..=b'9'
                | b'A'..=b'Z'
                | b'a'..=b'z'
                | b'_' | b'@'
                | b'%' | b'+'
                | b',' | b'.'
                | b'/' | b':'
                | b'=' | b'-'
                | b'~'
        )
    };
    if value.bytes().all(bare) {
        return value.to_owned();
    }
    let mut quoted = String::with_capacity(value.len() + 2);
    quoted.push('\'');
    for (index, part) in value.split('\'').enumerate() {
        if index > 0 {
            quoted.push_str("'\\''");
        }
        quoted.push_str(part);
    }
    quoted.push('\'');
    quoted
}

/// A `.env` write that also takes the file away from other users: a new one
/// is the owner's alone, and an existing one keeps only what it gives its
/// group. Mirrors the Telegram setup's write path, through the same
/// `hermes-config` helper.
fn write_credentials_locked(
    path: &std::path::Path,
    text: &str,
) -> Result<(), hermes_config::ConfigError> {
    #[cfg(unix)]
    let mode = {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::metadata(path).map_or(0o600, |meta| meta.permissions().mode() & 0o770)
    };
    #[cfg(not(unix))]
    let mode = 0o600;
    hermes_config::atomic_write_with_mode(path, text.as_bytes(), mode)
}

/// The home chat and its topic, where cron results and notices go; `None`
/// leaves the settings as they are. The first allowed user is offered.
fn home(
    io: &mut dyn Console,
    saved: &SavedTelegram,
    first_user: Option<&str>,
) -> Result<Option<(String, Option<String>)>, Stop> {
    let hint = match (saved.has_home, first_user) {
        (true, Some(user)) => {
            format!("Enter keeps the saved one; {user} is your first allowed user")
        }
        (true, None) => "Enter keeps the saved one".to_owned(),
        (false, Some(user)) => {
            format!("Enter for {user}, your first allowed user; `{NO_HOME}` for no home chat")
        }
        (false, None) => "Enter for none; /sethome in a chat sets it later".to_owned(),
    };
    let offered = first_user.filter(|_| !saved.has_home);
    let chat = ask(
        io,
        false,
        &format!("Home chat id, for scheduled results and notices ({hint}): "),
        |answer| match answer {
            "" => Ok(offered.map(str::to_owned)),
            NO_HOME => Ok(None),
            id => id
                .parse::<i64>()
                .ok()
                .filter(|id| *id != 0)
                .map(|id| Some(id.to_string()))
                .ok_or("A home chat id is a number; a group's is negative."),
        },
    )?;
    let Some(chat) = chat else {
        return Ok(None);
    };
    let topic = ask(
        io,
        false,
        "Topic id in that chat (Enter for none): ",
        |answer| match answer {
            "" => Ok(None),
            id => parse_positive(id)
                .map(Some)
                .ok_or("A topic id is a positive number."),
        },
    )?;
    Ok(Some((chat, topic)))
}

/// Digits, a colon, then at least [`MIN_TOKEN_SECRET`] characters that are
/// safe in a URL path. Checked before the token goes anywhere.
fn is_bot_token(token: &str) -> bool {
    token.split_once(':').is_some_and(|(id, secret)| {
        !id.is_empty()
            && id.bytes().all(|b| b.is_ascii_digit())
            && secret.len() >= MIN_TOKEN_SECRET
            && secret.bytes().all(is_secret_byte)
    })
}

fn is_webhook_secret(secret: &str) -> bool {
    (1..=MAX_WEBHOOK_SECRET).contains(&secret.len()) && secret.bytes().all(is_secret_byte)
}

fn is_secret_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'-' || b == b'_'
}

fn is_username_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// Ids separated by commas or blanks, in order and without repeats.
fn parse_users(answer: &str) -> Result<Vec<String>, &'static str> {
    let mut users = Vec::new();
    for id in answer
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|id| !id.is_empty())
    {
        let id = parse_positive(id).ok_or(ERR_TELEGRAM_USERS)?;
        if !users.contains(&id) {
            users.push(id);
        }
    }
    Ok(users)
}

/// A positive decimal number, as Telegram writes it.
fn parse_positive(raw: &str) -> Option<String> {
    let digits = raw.bytes().all(|b| b.is_ascii_digit());
    let number = raw.parse::<i64>().ok().filter(|n| digits && *n > 0)?;
    Some(number.to_string())
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::io::Read as _;
    use std::path::Path;

    use clap::Parser as _;
    use hermes_daemon::platforms::{Catalog, DmRule, FACTORIES, collect};
    use serde_json::{Value, json};

    use super::*;
    use crate::{Cli, Command, GatewayArgs, GatewayCommand};

    const TOKEN: &str = "123456789:AAbbCCddEEffGGhhIIjjKKllMMnnOOpp_-1";
    const SECRET_PART: &str = "AAbbCCddEE";
    const CONFIG: &str = "# mine\nmodel: m\nplatforms:\n  discord:\n    enabled: false\n";
    const ENV: &str = "# keys\nOTHER_TOKEN='a b'\nDISCORD_ALLOWED_USERS=5\n";
    const GOOD: &str = r#"{"ok":true,"result":{"id":123456789,"username":"my_bot"}}"#;

    /// A Bot API server that answers one `getMe` with `body`.
    fn bot_api(body: &'static str) -> String {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let base = format!("http://{}", listener.local_addr().expect("addr"));
        std::thread::spawn(move || {
            if let Ok((mut socket, _)) = listener.accept() {
                let mut request = [0u8; 2048];
                let n = socket.read(&mut request).expect("request");
                let request = String::from_utf8_lossy(&request[..n]).into_owned();
                assert!(request.starts_with(&format!("GET /bot{TOKEN}/getMe ")));
                let head = "HTTP/1.1 200 OK\r\nconnection: close\r\n\r\n";
                socket
                    .write_all(format!("{head}{body}").as_bytes())
                    .expect("answer");
            }
        });
        base
    }

    /// A server nobody answers at: reaching it fails the setup.
    const NO_API: &str = "http://127.0.0.1:1";

    /// Someone at a terminal, with the answers they will type.
    struct Person {
        answers: VecDeque<&'static str>,
        seen: String,
    }

    impl Console for Person {
        fn interactive(&self) -> bool {
            true
        }
        fn line(&mut self, prompt: &str) -> io::Result<Option<String>> {
            self.seen.push_str(prompt);
            Ok(self.answers.pop_front().map(str::to_owned))
        }
        fn secret(&mut self, prompt: &str) -> io::Result<Option<String>> {
            self.line(prompt)
        }
        fn say(&mut self, text: &str) {
            self.seen.push_str(text);
        }
    }

    struct Fixture {
        dir: tempfile::TempDir,
        env: ProcessEnvSnapshot,
    }

    impl Fixture {
        fn new() -> Self {
            Self::with(CONFIG, ENV)
        }

        fn with(config: &str, env: &str) -> Self {
            let dir = tempfile::tempdir().expect("tempdir");
            std::fs::write(dir.path().join("config.yaml"), config).expect("config");
            std::fs::write(dir.path().join(".env"), env).expect("env");
            Self {
                dir,
                env: ProcessEnvSnapshot::default(),
            }
        }

        fn home(&self) -> &Path {
            self.dir.path()
        }

        fn profile(&self) -> ProfileInfo {
            ProfileInfo {
                name: "default".to_owned(),
                home: self.home().to_path_buf(),
                root: self.home().to_path_buf(),
                python_root: None,
            }
        }

        fn files(&self) -> (String, String) {
            let read = |name: &str| std::fs::read_to_string(self.home().join(name)).expect(name);
            (read("config.yaml"), read(".env"))
        }

        fn run_on(&self, api_base: &str, io: &mut dyn Console) -> Result<String, Stop> {
            let runtime = tokio::runtime::Runtime::new().expect("runtime");
            TelegramSetup {
                profile: &self.profile(),
                env: &self.env,
                api_base,
                runtime: runtime.handle(),
                token_stdin: !io.interactive(),
            }
            .run(io)
        }

        /// `--token-stdin` with these lines.
        fn piped(&self, api_base: &str, lines: &[&str]) -> Result<String, Stop> {
            let text: String = lines.iter().map(|line| format!("{line}\n")).collect();
            self.run_on(api_base, &mut Redirected(text.as_bytes()))
        }

        /// A terminal where these answers are typed, and what it showed.
        fn typed(
            &self,
            api_base: &str,
            answers: &[&'static str],
        ) -> (Result<String, Stop>, String) {
            let mut person = Person {
                answers: answers.iter().copied().collect(),
                seen: String::new(),
            };
            let result = self.run_on(api_base, &mut person);
            assert!(!format!("{result:?}").contains(SECRET_PART));
            assert!(!person.seen.contains(SECRET_PART), "{}", person.seen);
            (result, person.seen)
        }

        fn refused(&self, api_base: &str, lines: &[&str]) -> String {
            let before = self.files();
            let reason = match self.piped(api_base, lines) {
                Err(Stop::Refused(reason)) => reason,
                other => panic!("expected a refusal of {lines:?}, got {other:?}"),
            };
            assert_eq!(self.files(), before, "{lines:?}");
            assert!(!reason.contains(SECRET_PART), "{reason}");
            reason
        }

        /// What the gateway makes of the saved files.
        fn boot(&self) -> Catalog {
            collect(vec![self.profile()], &self.env, FACTORIES)
                .expect("the gateway accepts the settings")
                .remove(0)
        }

        fn config(&self) -> Value {
            hermes_yaml::parse_yaml_to_value(&self.files().0).expect("yaml")
        }
    }

    #[test]
    fn setup_default_pair() {
        let fixture = Fixture::new();
        let report = fixture
            .piped(&bot_api(GOOD), &[TOKEN, "", "", ""])
            .expect("configured");
        assert!(report.contains("Telegram configured. Start or restart the gateway.\n"));
        assert!(report.contains("hermes-agent pairing list"), "{report}");
        assert!(!report.contains(SECRET_PART));

        let (_, env) = fixture.files();
        assert!(env.contains(&format!("TELEGRAM_BOT_TOKEN={TOKEN}\n")));
        assert!(!env.contains("ALLOW_ALL"), "{env}");
        assert!(!env.contains("TELEGRAM_ALLOWED_USERS"), "{env}");
        let catalog = fixture.boot();
        let binding = &catalog.bindings["telegram"];
        assert_eq!(binding.dm, DmRule::Pair);
        assert_eq!(binding.admission, Default::default());
        assert!(binding.webhook.is_none() && binding.home.is_none());
        assert_eq!(
            fixture.config()["platforms"]["telegram"],
            json!({"enabled": true})
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let meta = std::fs::metadata(fixture.home().join(".env")).expect("env");
            assert_eq!(meta.permissions().mode() & 0o007, 0);
        }
    }

    #[test]
    fn setup_bad_user() {
        let fixture = Fixture::new();
        for users in [
            "-8",
            "0",
            "8,-8",
            "*",
            "@ana",
            "8;9",
            "99999999999999999999",
        ] {
            let reason = fixture.refused(&bot_api(GOOD), &[TOKEN, users, "", "", "", ""]);
            assert_eq!(reason, "Allowed Telegram user IDs must be numeric.");
        }
        // An admin has to be one of them.
        fixture.refused(&bot_api(GOOD), &[TOKEN, "8,9", "7", "", "", ""]);
    }

    #[test]
    fn setup_bad_hook() {
        const URL: &str = "https://bot.example/webhooks/telegram/default";
        let fixture = Fixture::new();
        for (url, secret) in [
            (URL, ""),
            (URL, "not a secret"),
            ("", "s3cret"),
            ("http://bot.example/webhooks/telegram/default", "s3cret"),
            ("https://bot.example/webhooks/telegram/other", "s3cret"),
            (
                "https://u:p@bot.example/webhooks/telegram/default",
                "s3cret",
            ),
        ] {
            let reason = fixture.refused(&bot_api(GOOD), &[TOKEN, "", "", "webhook", url, secret]);
            assert!(reason.contains("TELEGRAM_WEBHOOK_"), "{reason}");
            assert!(!reason.contains("s3cret"), "{reason}");
        }
    }

    #[test]
    fn setup_bad_bot() {
        let fixture = Fixture::new();
        let rejected = bot_api(r#"{"ok":false,"error_code":401,"description":"Unauthorized"}"#);
        let reason = fixture.refused(&rejected, &[TOKEN, "", "", ""]);
        assert!(reason.contains("Unauthorized"), "{reason}");
        // A transport failure does not show the URL, which holds the token.
        let reason = fixture.refused(NO_API, &[TOKEN, "", "", ""]);
        assert!(reason.contains("getMe failed"), "{reason}");
        assert!(!reason.contains("/bot"), "{reason}");
        // The wrong shape never reaches the network.
        for token in [
            "",
            "123456789",
            "123456789:short",
            "12a:AAbbCCddEEffGGhhIIjjKKllMMnnOOpp",
            ":AAbbCCddEEffGGhhIIjjKKllMMnnOOpp",
            "123456789:AAbbCCddEEffGGhhIIjjKKllMM nnOOpp",
            "123456789:AAbbCCddEEffGGhhIIjjKKll/../getMe",
        ] {
            let reason = fixture.refused(NO_API, &[token, "", "", ""]);
            assert!(!reason.contains("getMe failed"), "{token}: {reason}");
        }
    }

    #[test]
    fn setup_valid() {
        let fixture = Fixture::new();
        let url = "https://bot.example/webhooks/telegram/default";
        fixture
            .piped(
                &bot_api(GOOD),
                &[
                    TOKEN,
                    " 42, 43 42,",
                    "43",
                    "-100987",
                    "7",
                    "webhook",
                    url,
                    "s3cret_-",
                ],
            )
            .expect("configured");
        let (_, env) = fixture.files();
        assert_eq!(
            env,
            format!(
                "{ENV}TELEGRAM_BOT_TOKEN={TOKEN}\nTELEGRAM_ALLOWED_USERS=42,43\n\
                 TELEGRAM_WEBHOOK_URL={url}\nTELEGRAM_WEBHOOK_SECRET=s3cret_-\n\
                 TELEGRAM_HOME_CHANNEL=-100987\nTELEGRAM_HOME_CHANNEL_THREAD_ID=7\n"
            )
        );
        assert_eq!(
            fixture.config(),
            json!({
                "model": "m",
                "platforms": {
                    "discord": {"enabled": false},
                    "telegram": {
                        "enabled": true,
                        "home_channel": {
                            "platform": "telegram", "chat_id": "-100987",
                            "name": "Home", "thread_id": "7",
                        },
                        "extra": {"allow_admin_from": ["43"]},
                    },
                },
            })
        );
        let catalog = fixture.boot();
        let binding = &catalog.bindings["telegram"];
        let home = binding.home.as_ref().expect("home");
        assert_eq!(
            (home.chat.as_str(), home.thread.as_deref()),
            ("-100987", Some("7"))
        );
        assert!(binding.webhook.is_some());
        assert!(!binding.admission.allow_all_users);
    }

    #[test]
    fn setup_offers_the_first_user_as_home() {
        // Enter takes the offer; being first does not make an admin.
        let fixture = Fixture::new();
        let (result, seen) =
            fixture.typed(&bot_api(GOOD), &[TOKEN, "42,43", "", "", "", "", "", ""]);
        result.expect("configured");
        assert!(seen.contains("42"), "{seen}");
        assert!(!seen.to_lowercase().contains("open access"), "{seen}");
        let telegram = &fixture.config()["platforms"]["telegram"];
        assert_eq!(telegram["home_channel"]["chat_id"], "42");
        assert!(telegram.get("extra").is_none());

        let fixture = Fixture::new();
        let (result, _) = fixture.typed(&bot_api(GOOD), &[TOKEN, "42", "", "none", ""]);
        result.expect("configured");
        assert!(fixture.boot().bindings["telegram"].home.is_none());
    }

    #[test]
    fn setup_asks_again_at_a_terminal() {
        let fixture = Fixture::new();
        let (result, seen) = fixture.typed(
            &bot_api(GOOD),
            &[
                "nonsense", TOKEN, "-8", "8", "9", "", "home", "-5", "0", "", "maybe", "polling",
            ],
        );
        result.expect("configured");
        assert!(seen.contains("must be numeric"), "{seen}");
        assert_eq!(
            fixture.config()["platforms"]["telegram"]["home_channel"]["chat_id"],
            "-5"
        );
    }

    #[test]
    fn setup_end_of_input_cancels() {
        let fixture = Fixture::new();
        let before = fixture.files();
        let answers = [
            TOKEN,
            "42",
            "42",
            "42",
            "7",
            "webhook",
            "https://b.example/webhooks/telegram/default",
        ];
        for n in 0..=answers.len() {
            let result = fixture.piped(&bot_api(GOOD), &answers[..n]);
            assert_eq!(result, Err(Stop::Cancelled), "{n} answers");
            assert_eq!(fixture.files(), before);
        }
    }

    #[test]
    fn setup_keeps_the_saved_token() {
        // Quoted and exported as the operator wrote it: the line stays.
        let line = format!("export TELEGRAM_BOT_TOKEN=\"{TOKEN}\" # bot\n");
        let config = "platforms:\n  telegram: {enabled: true} # mine\n";
        let fixture = Fixture::with(config, &line);
        let (result, seen) = fixture.typed(&bot_api(GOOD), &["", "", "", ""]);
        result.expect("configured");
        assert!(seen.contains("keeps the saved"), "{seen}");
        // Nothing changed in config.yaml, so its comment is still there.
        assert_eq!(fixture.files(), (config.to_owned(), line));

        // It is checked like a new one.
        let before = fixture.files();
        let (result, _) = fixture.typed(NO_API, &["", "", "", ""]);
        assert!(matches!(result, Err(Stop::Refused(_))));
        assert_eq!(fixture.files(), before);

        // With --token-stdin a blank line is a lost token, not "keep".
        fixture.refused(NO_API, &["", "", "", ""]);
    }

    #[test]
    fn setup_refuses_a_bot_open_to_everybody() {
        for line in [
            "TELEGRAM_ALLOW_ALL_USERS=true",
            "GATEWAY_ALLOW_ALL_USERS=1",
            "GATEWAY_ALLOWED_USERS=5,*",
            "TELEGRAM_GROUP_ALLOWED_USERS=*",
            "TELEGRAM_GROUP_ALLOWED_CHATS=*",
        ] {
            let fixture = Fixture::with(CONFIG, &format!("{line}\n"));
            let reason = fixture.refused(&bot_api(GOOD), &[TOKEN, "", "", ""]);
            let key = line.split('=').next().expect("key");
            assert!(reason.contains(key), "{line}: {reason}");
        }
        // A list of users already wins over the global switch, and loses
        // against the platform's.
        let fixture = Fixture::with(CONFIG, "GATEWAY_ALLOW_ALL_USERS=1\n");
        fixture
            .piped(&bot_api(GOOD), &[TOKEN, "42", "", "none", ""])
            .expect("configured");
        let fixture = Fixture::with(CONFIG, "TELEGRAM_ALLOW_ALL_USERS=1\n");
        fixture.refused(&bot_api(GOOD), &[TOKEN, "42", "", "none", ""]);
    }

    #[test]
    fn setup_empty_users_means_pairing_whatever_was_there() {
        let config = "unauthorized_dm_behavior: ignore\nplatforms:\n  telegram:\n    extra:\n      \
                      require_mention: true\n";
        let env = "TELEGRAM_ALLOWED_USERS=42\nGATEWAY_ALLOWED_USERS=5\n";
        let fixture = Fixture::with(config, env);
        fixture
            .piped(&bot_api(GOOD), &[TOKEN, "", "", ""])
            .expect("configured");
        let catalog = fixture.boot();
        let binding = &catalog.bindings["telegram"];
        assert_eq!(binding.dm, DmRule::Pair);
        assert!(binding.admission.allowed_users.is_empty());
        assert!(binding.require_mention);
        assert_eq!(fixture.config()["unauthorized_dm_behavior"], "ignore");
        assert!(fixture.files().1.contains("GATEWAY_ALLOWED_USERS=5\n"));
    }

    #[test]
    fn setup_polling_clears_the_webhook_only_on_a_change() {
        let url = "https://bot.example/webhooks/telegram/default";
        let env = format!("TELEGRAM_WEBHOOK_URL={url}\nTELEGRAM_WEBHOOK_SECRET=s3cret\nLAST=1\n");
        // Enter keeps the mode, the URL and the secret.
        let fixture = Fixture::with(CONFIG, &env);
        let (result, seen) = fixture.typed(&bot_api(GOOD), &[TOKEN, "", "", "", "", ""]);
        result.expect("configured");
        assert!(!seen.contains("s3cret") && !seen.contains("bot.example"));
        assert!(fixture.files().1.starts_with(&env));
        assert!(fixture.boot().bindings["telegram"].webhook.is_some());

        let fixture = Fixture::with(CONFIG, &env);
        let (result, _) = fixture.typed(&bot_api(GOOD), &[TOKEN, "", "", "polling"]);
        result.expect("configured");
        let (_, saved) = fixture.files();
        assert!(!saved.contains("s3cret") && !saved.contains(url), "{saved}");
        assert!(saved.contains("LAST=1\n"));
        assert!(fixture.boot().bindings["telegram"].webhook.is_none());

        // Already polling: an unused secret is not this setup's to remove.
        let fixture = Fixture::with(CONFIG, "TELEGRAM_WEBHOOK_SECRET=s3cret\n");
        fixture
            .piped(&bot_api(GOOD), &[TOKEN, "", "", "polling"])
            .expect("configured");
        assert!(
            fixture
                .files()
                .1
                .contains("TELEGRAM_WEBHOOK_SECRET=s3cret\n")
        );
    }

    #[test]
    fn setup_refuses_what_the_gateway_would_not_run() {
        // Settings the factory refuses, though no question asked for them.
        let fixture = Fixture::with(CONFIG, "TELEGRAM_REPLY_TO_MODE=sideways\n");
        fixture.refused(&bot_api(GOOD), &[TOKEN, "", "", ""]);
        let fixture = Fixture::with("platforms: [telegram]\n", ENV);
        fixture.refused(&bot_api(GOOD), &[TOKEN, "", "", ""]);

        // An exported variable would win over the answer.
        let mut fixture = Fixture::new();
        fixture.env = ProcessEnvSnapshot::from_vars([("TELEGRAM_ALLOWED_USERS", "5")]);
        let reason = fixture.refused(&bot_api(GOOD), &[TOKEN, "42", "", "none", ""]);
        assert!(reason.contains("TELEGRAM_ALLOWED_USERS"), "{reason}");

        // One bot in two profiles stops them both.
        let fixture = Fixture::new();
        let other = fixture.home().join("profiles/coder");
        std::fs::create_dir_all(&other).expect("profile");
        std::fs::write(
            other.join(".env"),
            "TELEGRAM_BOT_TOKEN=123456789:another-secret-of-the-same-bot\n",
        )
        .expect("env");
        let reason = fixture.refused(&bot_api(GOOD), &[TOKEN, "", "", ""]);
        assert!(reason.contains("'coder'"), "{reason}");
    }

    #[test]
    fn setup_arguments_never_carry_or_show_a_token() {
        let parse = |words: &[&str]| {
            let all = ["hermes-agent", "gateway", "setup"];
            Cli::try_parse_from(all.iter().chain(words))
        };
        for words in [&[][..], &["telegram"], &["--token-stdin"]] {
            match parse(words).expect("parses").command {
                Some(Command::Gateway(GatewayArgs {
                    verb: Some(GatewayCommand::Setup(args)),
                })) => {
                    assert_eq!(args.platform, "telegram");
                    assert_eq!(args.token_stdin, words == ["--token-stdin"]);
                }
                other => panic!("{other:?}"),
            }
        }
        let flag = format!("--token={TOKEN}");
        for words in [
            &["telegram", TOKEN][..],
            &[&flag],
            &["--token", TOKEN],
            &["--token-stdin", "telegram", TOKEN],
        ] {
            let error = parse(words).expect_err("usage error");
            let raw: Vec<String> = ["gateway", "setup"]
                .iter()
                .chain(words)
                .map(|word| (*word).to_owned())
                .collect();
            let text = usage_error(&raw, &error).expect("ours");
            assert!(!text.contains(SECRET_PART));
        }
        let help = parse(&["--help"]).expect_err("help");
        let raw = ["gateway", "setup", "--help"].map(str::to_owned);
        assert_eq!(usage_error(&raw, &help), None);
        let other = Cli::try_parse_from(["hermes-agent", "gateway", "stop", "--x"]);
        let raw = ["gateway", "stop", "--x"].map(str::to_owned);
        assert_eq!(usage_error(&raw, &other.expect_err("usage")), None);
    }

    #[test]
    fn gateway_setup_platforms_parse_and_mask() {
        const FAKE: &str = "FAKESECRETFAKESECRETFAKESECRET12";
        let setup = |words: &[&str]| {
            let all = ["hermes-agent", "gateway", "setup"];
            match Cli::try_parse_from(all.iter().chain(words)) {
                Ok(Cli {
                    command:
                        Some(Command::Gateway(GatewayArgs {
                            verb: Some(GatewayCommand::Setup(args)),
                        })),
                    ..
                }) => args,
                other => panic!("expected a gateway setup for {words:?}, got {other:?}"),
            }
        };
        // The new platforms parse, with Slack modes and read-only checks.
        let args = setup(&["discord"]);
        assert_eq!(
            (args.platform.as_str(), args.mode, args.check),
            ("discord", None, false)
        );
        let args = setup(&["matrix"]);
        assert_eq!(
            (args.platform.as_str(), args.mode, args.check),
            ("matrix", None, false)
        );
        let args = setup(&["slack", "--mode", "socket"]);
        assert_eq!(
            (args.platform.as_str(), args.mode.as_deref(), args.check),
            ("slack", Some("socket"), false)
        );
        let args = setup(&["slack", "--mode", "events"]);
        assert_eq!(args.mode.as_deref(), Some("events"));
        let args = setup(&["matrix", "--check"]);
        assert!(args.check);
        for args in [setup(&["discord"]), setup(&["matrix"]), setup(&["slack"])] {
            assert!(!format!("{args:?}").contains(FAKE));
        }

        // An unknown platform is refused without touching anything.
        let runtime = tokio::runtime::Runtime::new().expect("runtime");
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().to_path_buf();
        let paths = crate::EffectivePaths {
            root: home.clone(),
            profile_home: home,
            config: dir.path().join("config.yaml"),
            state_db: dir.path().join("state.db"),
            python_root: None,
        };
        let code = runtime.block_on(run(
            "default",
            paths,
            &SetupArgs {
                platform: "pigeon".to_owned(),
                token_stdin: false,
                mode: None,
                check: false,
            },
        ));
        assert_eq!(code, ExitCode::from(USAGE_EXIT));

        // A full Matrix setup never repeats the access token: not in the
        // report, not in a refusal, and not in what a terminal saw.
        let fixture_dir = tempfile::tempdir().expect("tempdir");
        let profile = ProfileInfo {
            name: "default".to_owned(),
            home: fixture_dir.path().to_path_buf(),
            root: fixture_dir.path().to_path_buf(),
            python_root: None,
        };
        let setup = MatrixSetup {
            profile: &profile,
            env: &ProcessEnvSnapshot::default(),
            token_stdin: false,
        };
        let answers = [
            "https://matrix.example.org",
            &format!("syt_fake_{FAKE}"),
            "@bot:example.org",
            "",
            "",
        ];
        let joined: String = answers.iter().map(|line| format!("{line}\n")).collect();
        let mut seen = Vec::new();
        let mut io = MaskCheck {
            inner: Redirected(joined.as_bytes()),
            seen: &mut seen,
        };
        let report = setup.run(&mut io).expect("matrix configured");
        assert!(!report.contains(FAKE), "{report}");
        let seen = String::from_utf8(seen).expect("prompts");
        assert!(!seen.contains(FAKE), "{seen}");

        // A refused Slack setup carries the fixed diagnostic, not the secret.
        let profile = ProfileInfo {
            name: "default".to_owned(),
            home: fixture_dir.path().to_path_buf(),
            root: fixture_dir.path().to_path_buf(),
            python_root: None,
        };
        let setup = SlackSetup {
            profile: &profile,
            env: &ProcessEnvSnapshot::default(),
            mode: Some("socket".to_owned()),
            token_stdin: false,
        };
        let lines = ["not a team!", "xoxb-fake-token", "xapp-fake-token", "", ""];
        let joined: String = lines.iter().map(|line| format!("{line}\n")).collect();
        let reason = match setup.run(&mut Redirected(joined.as_bytes())) {
            Err(Stop::Refused(reason)) => reason,
            other => panic!("expected a refusal, got {other:?}"),
        };
        assert!(!reason.contains("fake"), "{reason}");
    }

    /// A [`Console`] that records every prompt and notice for the mask check.
    struct MaskCheck<'a, R> {
        inner: Redirected<R>,
        seen: &'a mut Vec<u8>,
    }

    impl<R: BufRead> Console for MaskCheck<'_, R> {
        fn interactive(&self) -> bool {
            false
        }
        fn line(&mut self, prompt: &str) -> io::Result<Option<String>> {
            self.seen.extend_from_slice(prompt.as_bytes());
            self.inner.line(prompt)
        }
        fn secret(&mut self, prompt: &str) -> io::Result<Option<String>> {
            self.seen.extend_from_slice(prompt.as_bytes());
            self.inner.secret(prompt)
        }
        fn say(&mut self, text: &str) {
            self.seen.extend_from_slice(text.as_bytes());
        }
    }

    #[test]
    fn setup_hidden_answer_keys() {
        let mut typed = String::new();
        let mut send = |code, modifiers| press(&mut typed, KeyEvent::new(code, modifiers));
        let (plain, ctrl) = (KeyModifiers::NONE, KeyModifiers::CONTROL);
        for c in "xyz".chars() {
            assert_eq!(send(KeyCode::Char(c), plain), Typed::More);
        }
        send(KeyCode::Char('u'), ctrl);
        send(KeyCode::Char('a'), plain);
        send(KeyCode::Char('B'), KeyModifiers::SHIFT);
        send(KeyCode::Char('c'), plain);
        send(KeyCode::Backspace, plain);
        assert_eq!(send(KeyCode::Char('c'), ctrl), Typed::Cancelled);
        assert_eq!(send(KeyCode::Char('d'), ctrl), Typed::Cancelled);
        assert_eq!(send(KeyCode::Esc, plain), Typed::Cancelled);
        assert_eq!(send(KeyCode::Char('j'), ctrl), Typed::Done);
        assert_eq!(send(KeyCode::Enter, plain), Typed::Done);
        assert_eq!(typed, "aB");
    }
}
