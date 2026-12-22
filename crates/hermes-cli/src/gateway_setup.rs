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

use clap::Args;
use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use hermes_agent::turn_factory::ProcessEnvSnapshot;
use hermes_daemon::cron_ticker::ProfileInfo;
use hermes_daemon::dashboard_api_messaging::{
    ERR_TELEGRAM_USERS, SavedTelegram, TelegramSettings, TelegramUpdates, save_telegram,
    saved_telegram, telegram_api_base, validate_bot,
};
use hermes_daemon::platforms::telegram::{ERR_WEBHOOK_SECRET, ERR_WEBHOOK_URL};
use tokio::runtime::Handle;

use crate::pairing::USAGE_EXIT;

const TELEGRAM: &str = "telegram";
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

Usage: hermes-agent gateway setup [telegram] [--token-stdin]

The bot token is never an argument: type it when asked, or pass it on the first line of standard input with --token-stdin. For more information, try 'hermes-agent gateway setup --help'.";

#[derive(Args, Debug)]
pub(crate) struct SetupArgs {
    /// Chat platform to set up; `telegram` is the one this build has
    #[arg(value_name = "PLATFORM", default_value = TELEGRAM)]
    platform: String,
    /// Read the bot token from the first line of redirected standard input
    ///
    /// The lines after it answer the other questions, in the order they are
    /// asked: allowed user ids, admin id (only with allowed users), home
    /// chat, topic (only with a home chat), polling or webhook, and for a
    /// webhook its URL and secret. A blank line takes the default. Input
    /// that ends early cancels the setup.
    #[arg(long = "token-stdin")]
    token_stdin: bool,
}

impl Default for SetupArgs {
    fn default() -> Self {
        Self {
            platform: TELEGRAM.to_owned(),
            token_stdin: false,
        }
    }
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
    if !args.platform.eq_ignore_ascii_case(TELEGRAM) {
        eprintln!("{USAGE}");
        return ExitCode::from(USAGE_EXIT);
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
    let runtime = Handle::current();
    // Waiting for answers and for the settings lock both block.
    let task = tokio::task::spawn_blocking(move || {
        let setup = TelegramSetup {
            profile: &profile,
            env: &ProcessEnvSnapshot::capture(),
            api_base: &telegram_api_base(),
            runtime: &runtime,
            token_stdin,
        };
        if terminal {
            setup.run(&mut Terminal)
        } else {
            setup.run(&mut Redirected(io::stdin().lock()))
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
            eprintln!("gateway setup: {reason}\nTelegram was not configured.");
            ExitCode::FAILURE
        }
        Err(e) => {
            eprintln!("gateway setup: cannot finish: {e}");
            ExitCode::FAILURE
        }
    }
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
