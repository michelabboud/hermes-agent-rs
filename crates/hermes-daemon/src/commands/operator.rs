//! The host commands of an operator: `/pause`, `/login`, `/autoprune`,
//! `/update` and `/restart`.
//!
//! **Who.** Each of these reaches beyond the chat, so each needs an account
//! listed as an admin, in a private chat with the bot. Being paired is not
//! enough, nor is a grant by name, and a group never is. The lists are read
//! again when a confirmation is answered.
//!
//! **Pause.** `/pause` writes the emergency stop of this profile and
//! `/pause off` removes it, through the functions the terminal uses. Running
//! turns go on.
//!
//! **Login.** `/login` starts a device login for the profile of this chat.
//! The chat is told the provider's page. The code that belongs to it is only
//! on the dashboard ([`DEVICE_LOGINS_PATH`]), and nothing typed behind the
//! command is used as a code, or repeated.
//!
//! **Auto-prune.** `/autoprune` keeps a choice in the profile's settings,
//! after a confirmation. It never deletes anything itself.
//!
//! **Restart and update.** Both ask first, every time. A confirmed one is an
//! [`Effect::Operator`]: a value of a closed type, with no word of the sender
//! in it. The caller tells the chat with [`notice`] and then calls
//! [`submit_acknowledged`], which passes the action on only if the ledger
//! says that the notice arrived. The serving loop receives it
//! ([`crate::serve`]), and a host that could not bring the gateway back is
//! refused before anything is asked, with the command to use instead.

use std::path::{Path, PathBuf};
use std::time::Duration;

use async_trait::async_trait;
use hermes_agent::policy::{estop_disengage, estop_engage, estop_is_engaged, estop_reason};
use hermes_gateway::Kind;
#[cfg(unix)]
use hermes_installer::service_files::inspect_service_files;
#[cfg(unix)]
use hermes_installer::service_launchd::launchd;
#[cfg(unix)]
use hermes_installer::service_manager::{Manager, ProcessManager, ServiceAction};
#[cfg(unix)]
use hermes_installer::service_systemd::systemd;
#[cfg(unix)]
use hermes_installer::units::ServicePlatform;
use hermes_store::messaging::Mailbox;
use hermes_update::gitcustody::CommandGitRunner;
use hermes_update::selfupdate::{self, UpdateCheck};
use serde_json::{Map, Value, json};
use tokio::sync::mpsc;

use super::{Command, Context, Effect, OperatorAction, preferences};
use crate::dashboard_api_oauth::{
    ChatLogin, ChatLoginOwner, ChatLoginRefusal, ChatLoginRoute, ChatLoginState, ChatLogins,
    ChatProvider, DEVICE_LOGINS_PATH, chat_logins,
};
use crate::dashboard_api_ops2::{UpdateCustody, update_custody};
use crate::messaging::approvals::{Slash, SlashConfirmation, Snapshot};

const LOG: &str = "hermes-daemon commands";

const CONFIG_FILE: &str = "config.yaml";
const STATE_DB_FILE: &str = "state.db";
/// Where the update command keeps its lock, below the Hermes folder.
const UPDATE_DIR: &str = "update";
/// The ledger's state of a message the platform has acknowledged.
const NOTICE_DELIVERED: &str = "delivered";
#[cfg(unix)]
const ID_TIMEOUT: Duration = Duration::from_secs(5);
/// When the question about auto-prune may come back, as the Python build
/// keeps it.
const SNOOZE_FILE: &str = ".auto_prune_prompt.json";
const SNOOZE_SECONDS: i64 = 7 * 86_400;
const DEFAULT_RETENTION_DAYS: i64 = 90;
/// Most of a pause reason a reply repeats, in characters.
const REASON_CHARS: usize = 200;

const NOT_OPERATOR: &str = "⛔ This is for operators of this bot only. Nothing was changed.";
const NOT_PRIVATE: &str = "⛔ This works only in a private chat with the bot. Nothing was changed.";
const EXPIRED: &str = "⌛ This confirmation has expired. Nothing was changed. Send the command \
     again to get a new one.";
const CANCELLED: &str = "Cancelled. Nothing was changed.";
const NO_LOGIN: &str = "No sign-in of yours is open in this session. Send `/login` to see the \
     providers.";
const LOGIN_USAGE: &str = "Usage: /login [provider | status | cancel]\nNever send a code, a key or \
     a password in this chat.";
const UPDATE_USAGE: &str = "Usage: /update [check]. It takes nothing else.";
const RESTART_USAGE: &str = "Usage: /restart. It takes nothing else.";
const AUTOPRUNE_USAGE: &str = "Usage: /autoprune on | off | later";
/// What the choice of `/autoprune` does in this build.
const PRUNE_BY_HAND: &str = "This build does not delete old sessions by itself yet; \
     `hermes-agent sessions prune` deletes them when you run it.";
const SAVE_FAILED: &str = "Could not save sessions.auto_prune; check disk space and config.yaml \
     permissions. Nothing was changed. `/approve` tries again.";
const SNOOZE_FAILED: &str = "Could not save the reminder; check disk space and permissions. \
     Nothing was changed. `/approve` tries again.";

const RESTART_QUESTION: &str = "♻ Restart the gateway? New messages wait, running turns are \
     drained, and every chat of this Hermes is offline for a moment.\n`/approve` restarts it, \
     `/cancel` drops this.";
const UPDATE_QUESTION: &str = "☤ Update Hermes to its latest release? The gateway drains its \
     running turns and stops, installs the update and starts again. Building it can take several \
     minutes, and every chat is offline until then.\n`/approve` updates it, `/cancel` drops this.";
const RESTART_UNMANAGED: &str = "⛔ This gateway was not started by an installed Hermes service, \
     so a restart from here could leave it stopped. Nothing was changed. On the computer that runs \
     Hermes, use `hermes-agent gateway restart`, or stop it and start `hermes-agent gateway run` \
     again.";
const UPDATE_UNMANAGED: &str = "⛔ This gateway was not started by an installed Hermes service, so \
     an update from here could leave it stopped. Nothing was changed. On the computer that runs \
     Hermes, use `hermes-agent update`.";
const UPDATE_RELEASE: &str = "⛔ This is an installed release, which is updated from a terminal. \
     Nothing was changed. On the computer that runs Hermes, use `hermes-agent update`.";
const UPDATE_DAMAGED: &str = "⛔ This installation is damaged. Nothing was changed. On the computer \
     that runs Hermes, use `hermes-agent install` to repair it.";
const UPDATE_UNKNOWN: &str = "⛔ Hermes cannot tell how it was installed, so it cannot replace \
     itself from here. Nothing was changed. On the computer that runs Hermes, use \
     `hermes-agent update`.";
const UPDATE_OTHER_SOURCE: &str = "⛔ This Hermes is set to update from a source of its own. Nothing \
     was changed. On the computer that runs Hermes, use `hermes-agent update`.";
const UPDATE_RUNNING: &str = "⏳ An update is already running. Nothing was changed.";
const CHECK_FAILED: &str = "⚠️ The update source could not be reached. On the computer that runs \
     Hermes, `hermes-agent update --check` shows why.";

/// Longest wait for the update source.
const CHECK_TIMEOUT: Duration = Duration::from_secs(60);

/// What the machine behind the gateway can do.
#[async_trait]
trait Host: Send + Sync {
    /// Why `action` cannot be done for the daemon at `root`, with the local
    /// command to use instead. `None` when it can.
    async fn refusal(&self, root: &Path, action: OperatorAction) -> Option<String>;
    /// Ask the compiled-in update source for its latest release.
    async fn check(&self) -> Result<UpdateCheck, String>;
}

struct LiveHost;

#[async_trait]
impl Host for LiveHost {
    async fn refusal(&self, root: &Path, action: OperatorAction) -> Option<String> {
        let root = root.to_path_buf();
        match blocking(move || host_refusal(&root, action)).await {
            Ok(refusal) => refusal,
            Err(err) => {
                eprintln!("{LOG}: {action:?}: {err}");
                Some(unmanaged(action).to_owned())
            }
        }
    }

    async fn check(&self) -> Result<UpdateCheck, String> {
        let check = blocking(|| {
            selfupdate::check_for_update(
                &selfupdate::workspace_version(),
                selfupdate::DEFAULT_REMOTE_URL,
                &CommandGitRunner,
            )
            .map_err(|err| err.to_string())
        });
        match tokio::time::timeout(CHECK_TIMEOUT, check).await {
            Ok(checked) => checked?,
            Err(_) => Err(format!("no answer within {CHECK_TIMEOUT:?}")),
        }
    }
}

/// Handle `cmd` when it belongs to this module; `None` for every other
/// command. An `Err` means a worker failed and the command did not take
/// effect.
pub async fn dispatch(cx: &Context<'_>, cmd: &Command) -> Result<Option<Effect>, String> {
    dispatch_with(cx, cmd, &LiveHost, chat_logins()).await
}

async fn dispatch_with(
    cx: &Context<'_>,
    cmd: &Command,
    host: &dyn Host,
    logins: &ChatLogins,
) -> Result<Option<Effect>, String> {
    let name = cmd.name.as_str();
    match name {
        "approve" | "deny" | "always" | "cancel" => return answer(cx, name, host).await,
        "pause" | "login" | "autoprune" | "update" | "restart" => {}
        _ => return Ok(None),
    }
    if let Some(refusal) = denied(cx) {
        return Ok(Some(reply(refusal)));
    }
    let effect = match name {
        "pause" => pause(cx, &cmd.args).await.map(Effect::Reply),
        "login" => login(cx, &cmd.args, logins).await.map(Effect::Reply),
        "autoprune" => autoprune(cx, &cmd.args).await,
        "update" => match cmd.args.to_lowercase().as_str() {
            "" => ask_host(cx, host, OperatorAction::Update).await,
            "check" => Ok(Effect::Reply(update_check(host).await)),
            _ => Ok(reply(UPDATE_USAGE)),
        },
        _ if cmd.args.is_empty() => ask_host(cx, host, OperatorAction::Restart).await,
        _ => Ok(reply(RESTART_USAGE)),
    };
    effect.map(Some)
}

fn reply(text: &str) -> Effect {
    Effect::Reply(text.to_owned())
}

/// Why the sender may not use this module here. The caller's word that they
/// are an operator is not enough without the lists, nor the other way round.
fn denied(cx: &Context<'_>) -> Option<&'static str> {
    if !cx.operator || !preferences::is_operator(cx.config, cx.event) {
        Some(NOT_OPERATOR)
    } else if cx.event.route.kind != Kind::Dm {
        Some(NOT_PRIVATE)
    } else {
        None
    }
}

/// Run blocking work on the worker pool.
async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> T + Send + 'static,
) -> Result<T, String> {
    tokio::task::spawn_blocking(work)
        .await
        .map_err(|err| format!("command worker failed: {err}"))
}

/// `raw` on one line without markup, cut to `max` characters.
fn inline(raw: &str, max: usize) -> String {
    let visible: String = raw
        .chars()
        .filter(|c| {
            c.is_whitespace()
                || !(c.is_control()
                    || matches!(c,
                        '*' | '`' | '[' | ']' | '\u{200b}'..='\u{200f}' | '\u{202a}'..='\u{202e}'
                        | '\u{2060}'..='\u{2069}' | '\u{feff}' | '\u{fff9}'..='\u{fffc}'))
        })
        .collect();
    let text = visible.split_whitespace().collect::<Vec<_>>().join(" ");
    match text.char_indices().nth(max) {
        Some((end, _)) => format!("{}...", &text[..end]),
        None => text,
    }
}

// ---------------------------------------------------------- confirmations

fn snapshot(cx: &Context<'_>) -> Snapshot {
    Snapshot {
        k: cx.key.to_owned(),
        sid: cx.sid.to_owned(),
        generation: cx.generation,
        actor: cx.event.msg.user_id.clone(),
    }
}

/// Ask the sender to confirm `/name args`. The words are this module's own,
/// never the sender's.
fn ask(cx: &Context<'_>, name: &str, args: &str, question: String) -> Effect {
    cx.requests.ask_slash(SlashConfirmation {
        at: snapshot(cx),
        command: Command {
            name: name.to_owned(),
            args: args.to_owned(),
        },
        asked: cx.now,
    });
    Effect::Confirm(question)
}

/// Carry out or drop what this sender was asked to confirm. `None` when it
/// was nothing of this module, so that the answer can be for something else.
async fn answer(cx: &Context<'_>, name: &str, host: &dyn Host) -> Result<Option<Effect>, String> {
    let shared = matches!(name, "approve" | "deny");
    let refused = matches!(name, "deny" | "cancel");
    let found = cx
        .requests
        .take_slash(&snapshot(cx), cx.now, shared, |command| {
            matches!(command.name.as_str(), "restart" | "update" | "autoprune")
        });
    let confirmation = match found {
        Slash::Absent => return Ok(None),
        Slash::Ambiguous => {
            return Ok(Some(Effect::Reply(format!(
                "Both an operator command and a tool approval are waiting for you, so `/{name}` \
                 could mean either. Nothing was changed. `/cancel` drops the operator command and \
                 keeps the tool approval."
            ))));
        }
        // Cancelling is safe whatever has happened since.
        Slash::Taken(_) | Slash::Stale(_) if refused => return Ok(Some(reply(CANCELLED))),
        Slash::Stale(_) => return Ok(Some(reply(EXPIRED))),
        Slash::Taken(confirmation) => confirmation,
    };
    // Asked as an operator, but that may have been taken back since.
    if let Some(refusal) = denied(cx) {
        return Ok(Some(reply(refusal)));
    }
    let action = match confirmation.command.name.as_str() {
        "restart" => OperatorAction::Restart,
        "update" => OperatorAction::Update,
        _ => return choose(cx, confirmation).await.map(Some),
    };
    Ok(Some(match host.refusal(cx.state.home(), action).await {
        Some(refusal) => Effect::Reply(refusal),
        None => Effect::Operator(action),
    }))
}

// ----------------------------------------------------------------- /pause

async fn pause(cx: &Context<'_>, args: &str) -> Result<String, String> {
    let (home, args) = (cx.profile.home.clone(), args.to_owned());
    blocking(move || match args.to_lowercase().as_str() {
        "off" | "resume" | "stop" | "disengage" => resume(&home),
        "" if estop_is_engaged(&home) => format!(
            "⏸️ Hermes is already paused{}. Use `/pause off` to resume.",
            because(&home)
        ),
        _ => match estop_engage(&home, &args) {
            Ok(()) => format!(
                "⏸️ Paused{}. New cron/kanban/gateway work is on hold; in-flight work finishes \
                 normally. Use `/pause off` to resume.",
                because(&home)
            ),
            Err(err) => {
                eprintln!("{LOG}: pause: {err}");
                "⚠️ Hermes could not be paused: the emergency stop cannot be written. New work \
                 still starts. Check disk space and permissions of the profile's folder."
                    .to_owned()
            }
        },
    })
    .await
}

fn resume(home: &Path) -> String {
    let removed = estop_disengage(home);
    if estop_is_engaged(home) {
        eprintln!("{LOG}: pause off: an emergency stop could not be removed");
        "⚠️ Hermes is still paused: the emergency stop cannot be removed. Check the permissions of \
         the ESTOP file in the profile's folder and in the Hermes folder above it."
            .to_owned()
    } else if removed {
        "▶️ Resumed — new work is accepted again.".to_owned()
    } else {
        "Hermes wasn't paused.".to_owned()
    }
}

/// ` (reason: …)` when the stop at `home` has one.
fn because(home: &Path) -> String {
    let reason = estop_reason(home).map(|reason| inline(&reason, REASON_CHARS));
    match reason.filter(|reason| !reason.is_empty()) {
        Some(reason) => format!(" (reason: {reason})"),
        None => String::new(),
    }
}

// ----------------------------------------------------------------- /login

async fn login(cx: &Context<'_>, args: &str, logins: &ChatLogins) -> Result<String, String> {
    let owner = ChatLoginOwner {
        home: cx.profile.home.clone(),
        account: cx.account.to_owned(),
        key: cx.key.to_owned(),
        sid: cx.sid.to_owned(),
        generation: cx.generation,
        actor: cx.event.msg.user_id.clone(),
    };
    let word = args.to_lowercase();
    match word.as_str() {
        "status" => {
            return Ok(match logins.status(&owner) {
                Some(login) => login_text(&login),
                None => NO_LOGIN.to_owned(),
            });
        }
        "cancel" => {
            return Ok(match logins.cancel(&owner) {
                Some(login) if is_open(&login) => {
                    format!("The sign-in to {} was cancelled.", login.provider)
                }
                Some(login) => format!(
                    "The sign-in to {} was already over. Nothing was cancelled.",
                    login.provider
                ),
                None => NO_LOGIN.to_owned(),
            });
        }
        _ => {}
    }
    let providers = logins.providers(&cx.profile.home).await?;
    if word.is_empty() {
        return Ok(provider_list(&providers));
    }
    // What was typed is not repeated: it may be a secret sent by mistake.
    let Some(provider) = providers
        .iter()
        .find(|provider| provider.id.eq_ignore_ascii_case(&word))
    else {
        return Ok(format!(
            "There is no such provider. `/login` lists them.\n{LOGIN_USAGE}"
        ));
    };
    let started = logins.start(provider, &cx.profile.name, owner).await;
    Ok(match started {
        Ok(login) => login_text(&login),
        Err(refusal) => refusal_text(&refusal),
    })
}

fn is_open(login: &ChatLogin) -> bool {
    matches!(
        login.state,
        ChatLoginState::Starting | ChatLoginState::Pending
    )
}

fn provider_list(providers: &[ChatProvider]) -> String {
    let mut text = "🔑 Providers of this profile:".to_owned();
    for provider in providers {
        let (mark, state) = if provider.ready {
            ("✓", "signed in")
        } else {
            ("○", "not signed in")
        };
        let name = &provider.name;
        text.push_str(&format!("\n{mark} {name}: {state}. {}", how(provider)));
    }
    text.push_str("\n\n");
    text.push_str(LOGIN_USAGE);
    text
}

/// How to sign in to `provider`, as a sentence.
fn how(provider: &ChatProvider) -> String {
    match &provider.route {
        ChatLoginRoute::Chat => format!("Sign in with `/login {}`.", provider.id),
        ChatLoginRoute::Dashboard => "Sign in on the Hermes dashboard.".to_owned(),
        ChatLoginRoute::Terminal(command) => {
            format!("Sign in with `{command}` on the computer that runs Hermes.")
        }
    }
}

/// A login as its chat is told about it. The code is not here: it is not in
/// [`ChatLogin`] either.
fn login_text(login: &ChatLogin) -> String {
    let provider = &login.provider;
    match login.state {
        ChatLoginState::Starting => format!("⏳ The sign-in to {provider} is being started."),
        ChatLoginState::Pending => {
            let page = match &login.page {
                Some(page) => format!("2. Open {page} and enter it there."),
                None => {
                    "2. Open the provider's page, which is shown beside it, and enter it there."
                        .to_owned()
                }
            };
            format!(
                "🔑 The sign-in to {provider} is waiting for you.\n\
                 1. On the computer that runs Hermes, open the dashboard at \
                 `{DEVICE_LOGINS_PATH}` and press \"Show codes\". The code is never sent in a \
                 chat.\n{page}\n\
                 `/login status` shows how it went, `/login cancel` drops it."
            )
        }
        ChatLoginState::Approved => format!("✅ This profile is signed in to {provider}."),
        ChatLoginState::Failed => format!(
            "⚠️ The sign-in to {provider} failed. The dashboard shows why, at \
             `{DEVICE_LOGINS_PATH}`. `/login` starts again."
        ),
        ChatLoginState::Ended => {
            format!(
                "⌛ The sign-in to {provider} ran out of time or was dropped. `/login` starts again."
            )
        }
    }
}

fn refusal_text(refusal: &ChatLoginRefusal) -> String {
    match refusal {
        ChatLoginRefusal::Elsewhere(provider) => {
            format!(
                "{} cannot be signed in to from a chat. {}",
                provider.name,
                how(provider)
            )
        }
        ChatLoginRefusal::Busy(provider) => format!(
            "You are still signing in to {provider}. `/login status` shows it, `/login cancel` \
             drops it."
        ),
        ChatLoginRefusal::BusyElsewhere => "Somebody else is signing this profile in right now. \
             Nothing was changed. Try again when they are done."
            .to_owned(),
        ChatLoginRefusal::Cancelled => "The sign-in was cancelled before it started.".to_owned(),
        ChatLoginRefusal::Failed(provider) => format!(
            "⚠️ {provider} did not start the sign-in. Nothing was changed. Try again later, or sign \
             in on the Hermes dashboard."
        ),
    }
}

// ------------------------------------------------------------- /autoprune

async fn autoprune(cx: &Context<'_>, args: &str) -> Result<Effect, String> {
    let (word, question) = match args.to_lowercase().as_str() {
        "on" | "enable" | "yes" => (
            "on",
            "Turn auto-prune on for this profile? Once Hermes prunes by itself, ended sessions \
             inactive for longer than the retention time are deleted. Nothing is deleted now.",
        ),
        "off" | "disable" | "no" => (
            "off",
            "Turn auto-prune off for this profile? Old sessions are kept until you prune them \
             yourself.",
        ),
        "later" | "snooze" => (
            "later",
            "Put off the question about auto-prune for a week? The setting stays as it is.",
        ),
        _ => return prune_status(cx).await.map(Effect::Reply),
    };
    let question = format!("{question}\n`/approve` saves this, `/cancel` drops it.");
    Ok(ask(cx, "autoprune", word, question))
}

async fn prune_status(cx: &Context<'_>) -> Result<String, String> {
    let sessions = &cx.config["sessions"];
    let chosen = &sessions["auto_prune"];
    let state = if super::truthy(chosen) { "on" } else { "off" };
    let source = if sessions.get("auto_prune").is_none() {
        "default"
    } else {
        "your setting"
    };
    let days = &sessions["retention_days"];
    let days = days
        .as_i64()
        .or_else(|| days.as_str()?.trim().parse().ok())
        .filter(|days| *days >= 0)
        .unwrap_or(DEFAULT_RETENTION_DAYS);
    let db = cx.profile.home.join(STATE_DB_FILE);
    let size = match blocking(move || std::fs::metadata(db)).await? {
        Ok(file) => format!(" state.db {:.1} MB.", file.len() as f64 / 1e6),
        Err(_) => String::new(),
    };
    Ok(format!(
        "Auto-prune is {state} ({source}), retention {days} days.{size} {PRUNE_BY_HAND}\n\
         {AUTOPRUNE_USAGE}"
    ))
}

/// Save the confirmed choice.
async fn choose(cx: &Context<'_>, confirmation: SlashConfirmation) -> Result<Effect, String> {
    let (home, now) = (cx.profile.home.clone(), cx.now);
    let (saved, failure) = match confirmation.command.args.as_str() {
        "later" => {
            let done = "OK, the question about auto-prune is put off for a week.".to_owned();
            (
                blocking(move || snooze(&home, now).map(|()| done)).await?,
                SNOOZE_FAILED,
            )
        }
        choice => {
            let on = choice == "on";
            let done = if on {
                format!("Auto-prune is on for this profile. {PRUNE_BY_HAND}")
            } else {
                "Auto-prune is off and you will not be asked again. `hermes-agent sessions prune` \
                 still works any time."
                    .to_owned()
            };
            (
                blocking(move || save_choice(&home, on).map(|()| done)).await?,
                SAVE_FAILED,
            )
        }
    };
    Ok(match saved {
        Ok(done) => Effect::Reply(done),
        Err(err) => {
            eprintln!("{LOG}: autoprune: {err}");
            cx.requests.retry_slash(confirmation);
            reply(failure)
        }
    })
}

fn snooze(home: &Path, now: i64) -> Result<(), String> {
    let until = json!({ "snoozed_until": now + SNOOZE_SECONDS }).to_string();
    hermes_config::atomic_write_with_mode(&home.join(SNOOZE_FILE), until.as_bytes(), 0o600)
        .map_err(|err| err.to_string())
}

/// Set `sessions.auto_prune` in the profile's own settings, which are read
/// again under their lock so that a change made meanwhile is kept. The reason
/// of a failure names its kind only: a parser's message can quote the file.
fn save_choice(home: &Path, on: bool) -> Result<(), String> {
    const SECTION: &str = "sessions";
    let _lock = hermes_config::ConfigWriteLock::acquire(home)
        .map_err(|err| format!("the settings are busy: {err}"))?;
    let path = home.join(CONFIG_FILE);
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(err) => return Err(format!("config.yaml cannot be read: {err}")),
    };
    let mut config = if text.trim().is_empty() {
        Value::Null
    } else {
        hermes_yaml::parse_yaml_to_value(&text)
            .map_err(|_| "config.yaml does not parse".to_owned())?
    };
    if config.is_null() {
        config = Value::Object(Map::new());
    }
    let Value::Object(settings) = &mut config else {
        return Err("config.yaml is not a mapping".to_owned());
    };
    let section = settings.entry(SECTION).or_insert(Value::Null);
    if section.is_null() {
        *section = Value::Object(Map::new());
    }
    let Value::Object(section) = section else {
        return Err("the sessions section of config.yaml is not a mapping".to_owned());
    };
    section.insert("auto_prune".to_owned(), json!(on));
    let text = hermes_yaml::emit_yaml(&config)
        .map_err(|err| format!("config.yaml cannot be written: {err}"))?;
    hermes_config::atomic_write_config_file(&path, text.as_bytes())
        .map_err(|err| format!("config.yaml cannot be written: {err}"))?;
    // The choice is made, so the question is not put off any more. A file
    // left behind does no harm: the setting decides first.
    match std::fs::remove_file(home.join(SNOOZE_FILE)) {
        Err(err) if err.kind() != std::io::ErrorKind::NotFound => {
            eprintln!("{LOG}: autoprune: {SNOOZE_FILE} cannot be removed: {err}");
        }
        _ => {}
    }
    Ok(())
}

// ---------------------------------------------------- /update and /restart

async fn ask_host(
    cx: &Context<'_>,
    host: &dyn Host,
    action: OperatorAction,
) -> Result<Effect, String> {
    if let Some(refusal) = host.refusal(cx.state.home(), action).await {
        return Ok(Effect::Reply(refusal));
    }
    let (name, question) = match action {
        OperatorAction::Restart => ("restart", RESTART_QUESTION),
        OperatorAction::Update => ("update", UPDATE_QUESTION),
    };
    Ok(ask(cx, name, "", question.to_owned()))
}

async fn update_check(host: &dyn Host) -> String {
    let check = match host.check().await {
        Ok(check) => check,
        Err(err) => {
            // Git quotes the address it was given, which is compiled in.
            eprintln!("{LOG}: update check: {err}");
            return CHECK_FAILED.to_owned();
        }
    };
    let current = &check.current_version;
    match &check.latest {
        None => format!("This is Hermes {current}. The update source has no release yet."),
        Some(latest) if check.update_available => format!(
            "☤ Hermes {} is available. This is {current}, {} release(s) behind. `/update` installs \
             it.",
            latest.version_str(),
            check.behind
        ),
        Some(latest) if check.ahead_of_release => format!(
            "This is Hermes {current}, which is ahead of the latest release {}.",
            latest.version_str()
        ),
        Some(_) => format!("This is Hermes {current}, the latest release."),
    }
}

/// What to tell the chat before a confirmed `action` is submitted, while
/// `active` turns are running. It promises nothing that could still fail.
pub fn notice(action: OperatorAction, active: usize) -> String {
    let drain = match active {
        0 => String::new(),
        count => format!("⏳ Draining {count} active agent(s) first.\n"),
    };
    let what = match action {
        OperatorAction::Restart => {
            "♻ The gateway stops now and starts again. If it does not answer within a few \
             minutes, use `hermes-agent gateway restart` on the computer that runs Hermes."
        }
        OperatorAction::Update => {
            "☤ The gateway stops now to install the update, and starts again after that. If it \
             does not answer later, look at `logs/hermes-update.log` in the Hermes folder and use \
             `hermes-agent gateway restart` on the computer that runs Hermes. `/update check` \
             shows the version then."
        }
    };
    format!("{drain}{what}")
}

/// What [`submit_acknowledged`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Submission {
    /// The host has it.
    Submitted,
    /// The notice has not arrived, so the host was not told. Nothing happens
    /// unless it is submitted again.
    Unacknowledged,
    /// The host is already busy with one, or is stopping.
    AlreadyRequested,
}

/// Hand a confirmed `action` to the serving loop, but only when the ledger
/// has the notice `notice_id` as delivered: a gateway must not vanish on
/// somebody who was not told. Reads the store.
pub fn submit_acknowledged(
    mailbox: &Mailbox,
    notice_id: &str,
    action: OperatorAction,
    host: &mpsc::Sender<OperatorAction>,
) -> Result<Submission, String> {
    let state = mailbox
        .send_state(notice_id)
        .map_err(|err| format!("the notice of {action:?} cannot be looked up: {err}"))?;
    if !matches!(state, Some((state, _)) if state == NOTICE_DELIVERED) {
        return Ok(Submission::Unacknowledged);
    }
    Ok(match host.try_send(action) {
        Ok(()) => Submission::Submitted,
        Err(_) => Submission::AlreadyRequested,
    })
}

fn unmanaged(action: OperatorAction) -> &'static str {
    match action {
        OperatorAction::Restart => RESTART_UNMANAGED,
        OperatorAction::Update => UPDATE_UNMANAGED,
    }
}

/// Why the daemon at `root`, which is this process, cannot do `action` by
/// itself, with the local command to use instead. `None` when it can: an
/// installed service runs this process and starts it again. Asks the service
/// manager, so it blocks.
pub(crate) fn host_refusal(root: &Path, action: OperatorAction) -> Option<String> {
    if action == OperatorAction::Update {
        let executable = std::env::current_exe().ok();
        let remote = selfupdate::remote_url();
        let refusal = update_refusal(&update_custody(), &remote, executable.as_deref(), root);
        if let Some(refusal) = refusal {
            return Some(refusal.to_owned());
        }
    }
    match this_service(root) {
        Ok(()) => None,
        Err(why) => {
            eprintln!("{LOG}: {action:?} refused: {why}");
            Some(unmanaged(action).to_owned())
        }
    }
}

/// What the update command would refuse, or do from another source than the
/// one `/update check` looked at.
fn update_refusal(
    custody: &UpdateCustody,
    remote: &str,
    executable: Option<&Path>,
    root: &Path,
) -> Option<&'static str> {
    match custody {
        UpdateCustody::Source => {}
        UpdateCustody::Managed { .. } => return Some(UPDATE_RELEASE),
        UpdateCustody::Invalid => return Some(UPDATE_DAMAGED),
        UpdateCustody::Unknown => return Some(UPDATE_UNKNOWN),
    }
    if remote != selfupdate::DEFAULT_REMOTE_URL {
        return Some(UPDATE_OTHER_SOURCE);
    }
    if !executable.is_some_and(|exe| selfupdate::can_apply(remote, exe)) {
        return Some(UPDATE_UNKNOWN);
    }
    hermes_update::lock::probe_lock(&root.join(UPDATE_DIR))
        .active
        .then_some(UPDATE_RUNNING)
}

#[cfg(not(unix))]
fn this_service(_root: &Path) -> Result<(), String> {
    Err("there is no service manager for the gateway on this system".to_owned())
}

#[cfg(unix)]
fn this_service(root: &Path) -> Result<(), String> {
    let absolute = |key: &str| {
        std::env::var_os(key)
            .map(PathBuf::from)
            .filter(|path| path.is_absolute())
    };
    let home = || absolute("HOME").ok_or_else(|| "HOME is not an absolute path".to_owned());
    // The folders `hermes-agent gateway install` writes to.
    let (platform, dir) = if cfg!(target_os = "linux") {
        let config = match absolute("XDG_CONFIG_HOME") {
            Some(config) => config,
            None => home()?.join(".config"),
        };
        (ServicePlatform::Systemd, config.join("systemd/user"))
    } else if cfg!(target_os = "macos") {
        (
            ServicePlatform::Launchd,
            home()?.join("Library/LaunchAgents"),
        )
    } else {
        return Err("there is no service manager for the gateway on this system".to_owned());
    };
    managed_gateway(&ProcessManager, &dir, platform, root, std::process::id())
}

/// Whether the service installed in `dir` is for `root` and its running
/// gateway is the process `pid`. Only looks.
#[cfg(unix)]
fn managed_gateway(
    manager: &dyn Manager,
    dir: &Path,
    platform: ServicePlatform,
    root: &Path,
    pid: u32,
) -> Result<(), String> {
    let root = std::fs::canonicalize(root).map_err(|err| format!("the Hermes folder: {err}"))?;
    let spec = inspect_service_files(dir, platform)
        .map_err(|err| err.to_string())?
        .ok_or("no service is installed")?;
    if std::fs::canonicalize(&spec.home).ok() != Some(root) {
        return Err("the installed service is for another Hermes folder".to_owned());
    }
    let id = manager
        .run("id", &["-u"], ID_TIMEOUT)
        .map_err(|err| format!("the user id cannot be read: {err}"))?;
    let uid = id
        .stdout
        .trim()
        .parse::<u32>()
        .ok()
        .filter(|_| id.code == 0)
        .ok_or("the user id cannot be read")?;
    let control = match platform {
        ServicePlatform::Systemd => systemd,
        ServicePlatform::Launchd => launchd,
    };
    let services =
        control(manager, dir, uid, &spec, ServiceAction::Status).map_err(|err| err.to_string())?;
    let runs_us = services
        .iter()
        .any(|service| service.installed && service.running && service.pid == Some(pid));
    if !runs_us {
        return Err("the installed service does not run this process".to_owned());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    use hermes_agent::turn_factory::{ProcessEnvSnapshot, ProfileSecrets};
    use hermes_gateway::{AdapterRegistry, Event, InboundMessage};
    use hermes_update::selfupdate::RemoteTag;
    use serde_json::json;

    use crate::commands::parse;
    use crate::cron_ticker::ProfileInfo;
    use crate::dashboard_api_oauth::{
        DeviceBackend, DeviceLoginError, DeviceLoginStart, DeviceLoginStatus, ProviderInfo,
    };
    use crate::messaging::approvals::{Requests, SLASH_CONFIRM_SECONDS};
    use crate::messaging::busy::Live;
    use crate::state::RuntimeState;

    const NOW: i64 = 1_700_000_000;
    const BOSS: &str = "42";
    /// Paired, and granted everything a grant can open, but no operator.
    const PAIRED: &str = "7";
    const CODE: &str = "WDJB-MJHT";
    const TOKEN: &str = "sk-live-9f8e7d6c5b4a3928";

    /// A host that can do everything unless `refuses` says otherwise.
    #[derive(Default)]
    struct FakeHost {
        refuses: Mutex<Option<String>>,
        checks: AtomicUsize,
        unreachable: bool,
    }

    #[async_trait]
    impl Host for FakeHost {
        async fn refusal(&self, _root: &Path, _action: OperatorAction) -> Option<String> {
            self.refuses.lock().unwrap().clone()
        }

        async fn check(&self) -> Result<UpdateCheck, String> {
            self.checks.fetch_add(1, Ordering::SeqCst);
            if self.unreachable {
                return Err(format!("git failed with {TOKEN}"));
            }
            Ok(UpdateCheck {
                current_version: "0.1.0".to_owned(),
                latest: Some(RemoteTag {
                    tag: "checkpoint/0.2.0".to_owned(),
                    version: hermes_update::version::Version::parse("0.2.0").unwrap(),
                    sha: "a".repeat(40),
                }),
                behind: 3,
                update_available: true,
                ahead_of_release: false,
            })
        }
    }

    /// What the fake provider was asked, and how its login stands.
    #[derive(Default)]
    struct Devices {
        started: Mutex<Vec<(String, Option<String>, PathBuf)>>,
        status: Mutex<String>,
        cancelled: Mutex<Vec<String>>,
        page: Mutex<String>,
        fails: Mutex<bool>,
    }

    /// Puts the code wherever a provider could: the address, the messages.
    struct FakeBackend(Arc<Devices>);

    #[async_trait]
    impl DeviceBackend for FakeBackend {
        fn providers(&self, _home: &Path) -> Vec<ProviderInfo> {
            let row = |id: &str, name: &str, flow: &str, ready| ProviderInfo {
                id: id.to_owned(),
                name: name.to_owned(),
                flow: flow.to_owned(),
                cli_command: format!("hermes-agent auth {id}"),
                logged_in: ready,
                detail: TOKEN.to_owned(),
            };
            vec![
                row("nous", "Nous Portal", "device_code", false),
                row("xai-oauth", "xAI Grok", "device_code", true),
                row("qwen", "Qwen", "external", false),
                row("anthropic", "Anthropic", "pkce", false),
            ]
        }

        async fn start(
            &self,
            provider: &str,
            profile_name: Option<String>,
            home: PathBuf,
        ) -> Result<DeviceLoginStart, DeviceLoginError> {
            let mut started = self.0.started.lock().unwrap();
            started.push((provider.to_owned(), profile_name, home));
            if *self.0.fails.lock().unwrap() {
                return Err(DeviceLoginError {
                    code: "api_error".to_owned(),
                    message: format!("provider said {CODE} {TOKEN}"),
                });
            }
            *self.0.status.lock().unwrap() = "pending".to_owned();
            Ok(DeviceLoginStart {
                session_id: format!("login-{}", started.len()),
                user_code: CODE.to_owned(),
                verification_url: self.0.page.lock().unwrap().clone(),
                expires_in: 900,
                poll_interval: 5,
            })
        }

        fn poll(&self, _session_id: &str) -> Option<DeviceLoginStatus> {
            Some(DeviceLoginStatus {
                status: self.0.status.lock().unwrap().clone(),
                message: Some(format!("{CODE} {TOKEN}")),
            })
        }

        fn cancel(&self, session_id: &str) -> bool {
            self.0.cancelled.lock().unwrap().push(session_id.to_owned());
            true
        }
    }

    struct Rig {
        home: tempfile::TempDir,
        profile: ProfileInfo,
        secrets: ProfileSecrets,
        config: Value,
        mailbox: Mailbox,
        state: Arc<RuntimeState>,
        registry: AdapterRegistry,
        live: Live,
        requests: Requests,
        host: FakeHost,
        devices: Arc<Devices>,
        logins: ChatLogins,
        user: &'static str,
        kind: Kind,
        /// What the dispatcher claims about the sender.
        operator: bool,
        confirmed: bool,
        busy: bool,
        now: i64,
        generation: u64,
    }

    fn rig() -> Rig {
        let home = tempfile::tempdir().unwrap();
        let env = ProcessEnvSnapshot::from_vars(std::iter::empty::<(&str, &str)>());
        let devices = Arc::new(Devices::default());
        *devices.page.lock().unwrap() =
            format!("https://portal.nousresearch.com/activate?user_code={CODE}#{CODE}");
        Rig {
            profile: ProfileInfo {
                name: "default".to_owned(),
                home: home.path().to_path_buf(),
                root: home.path().to_path_buf(),
                python_root: None,
            },
            secrets: ProfileSecrets::load(&env, home.path(), None),
            config: json!({"platforms": {"telegram": {"extra": {
                "allow_admin_from": [BOSS],
                "group_allow_admin_from": [BOSS],
                "user_allowed_commands":
                    ["pause", "login", "autoprune", "update", "restart", "approve"],
            }}}}),
            mailbox: Mailbox::open(home.path()).unwrap(),
            state: Arc::new(RuntimeState::new(1, home.path().to_path_buf())),
            registry: AdapterRegistry::new(),
            live: Live::new(0.0),
            requests: Requests::new(),
            host: FakeHost::default(),
            logins: ChatLogins::new(Arc::new(FakeBackend(Arc::clone(&devices)))),
            devices,
            user: BOSS,
            kind: Kind::Dm,
            operator: true,
            confirmed: false,
            busy: false,
            now: NOW,
            generation: 0,
            home,
        }
    }

    impl Rig {
        async fn run(&self, text: &str) -> Result<Option<Effect>, String> {
            let mut event = Event::legacy(InboundMessage {
                platform: "telegram".to_owned(),
                chat_id: "900".to_owned(),
                user_id: self.user.to_owned(),
                text: text.to_owned(),
                message_id: Some("m1".to_owned()),
                timestamp: self.now as f64,
            });
            event.route.kind = self.kind;
            let key = json!(["telegram", "main", "900", "dm", null, null]).to_string();
            let sid = self.mailbox.route(&key, false).unwrap();
            let cx = Context {
                profile: &self.profile,
                secrets: &self.secrets,
                config: &self.config,
                event: &event,
                key: &key,
                sid: sid.as_str(),
                generation: self.generation,
                mailbox: &self.mailbox,
                state: &self.state,
                registry: &self.registry,
                live: &self.live,
                requests: &self.requests,
                account: "main",
                now: self.now,
                busy: self.busy,
                operator: self.operator,
                confirmed: self.confirmed,
            };
            let cmd = parse(text).expect("a command");
            dispatch_with(&cx, &cmd, &self.host, &self.logins).await
        }

        async fn reply(&self, text: &str) -> String {
            match self.run(text).await {
                Ok(Some(Effect::Reply(reply))) => reply,
                other => panic!("{text}: expected a reply, got {other:?}"),
            }
        }

        async fn asks(&self, text: &str) -> String {
            match self.run(text).await {
                Ok(Some(Effect::Confirm(question))) => question,
                other => panic!("{text}: expected a question, got {other:?}"),
            }
        }

        async fn acts(&self, text: &str) -> OperatorAction {
            match self.run(text).await {
                Ok(Some(Effect::Operator(action))) => action,
                other => panic!("{text}: expected an operator action, got {other:?}"),
            }
        }

        fn path(&self, name: &str) -> PathBuf {
            self.home.path().join(name)
        }

        fn paused(&self) -> bool {
            self.path("ESTOP").exists()
        }

        fn saved(&self) -> Value {
            let text = std::fs::read_to_string(self.path("config.yaml")).unwrap();
            hermes_yaml::parse_yaml_to_value(&text).unwrap()
        }
    }

    const EVERY: [&str; 8] = [
        "/pause because",
        "/pause off",
        "/login",
        "/login nous",
        "/autoprune on",
        "/update",
        "/update check",
        "/restart",
    ];

    #[tokio::test]
    async fn operator_private() {
        // A paired account, whatever the dispatcher says about it.
        for claimed in [false, true] {
            let mut rig = rig();
            rig.user = PAIRED;
            rig.operator = claimed;
            for text in EVERY {
                assert_eq!(rig.reply(text).await, NOT_OPERATOR, "{text}");
            }
            assert!(!rig.paused());
            assert!(rig.devices.started.lock().unwrap().is_empty());
            assert_eq!(rig.host.checks.load(Ordering::SeqCst), 0);
            assert_eq!(rig.run("/approve").await, Ok(None), "nothing was asked");
        }
        // Listed, but the dispatcher did not recognise the sender.
        let mut unlisted = rig();
        unlisted.operator = false;
        assert_eq!(unlisted.reply("/restart").await, NOT_OPERATOR);

        // An operator, where others read along.
        for kind in [Kind::Group, Kind::Channel] {
            let mut rig = rig();
            rig.kind = kind;
            for text in EVERY {
                assert_eq!(rig.reply(text).await, NOT_PRIVATE, "{text} in {kind:?}");
            }
            assert!(!rig.paused());
            assert!(rig.devices.started.lock().unwrap().is_empty());
            assert_eq!(rig.run("/approve").await, Ok(None), "nothing was asked");
        }

        // A confirmation is an answer to a question, and nothing else is.
        let mut forged = rig();
        forged.confirmed = true;
        for text in ["/restart", "/update"] {
            forged.asks(text).await;
        }
        for text in [
            "/restart confirm",
            "/restart yes",
            "/update --yes",
            "/update now",
        ] {
            let reply = forged.reply(text).await;
            assert!(reply.contains("Usage"), "{text}: {reply}");
        }
        let rig = rig();
        for text in ["/approve", "/always"] {
            assert_eq!(rig.run(text).await, Ok(None), "{text}: nothing was asked");
        }
    }

    #[tokio::test]
    async fn operator_confirmation_is_bound_to_its_asker() {
        // Somebody else answers, and the question still waits for its asker.
        let mut rig = rig();
        rig.asks("/restart").await;
        rig.user = PAIRED;
        assert_eq!(rig.run("/approve").await, Ok(None));
        rig.user = BOSS;
        assert_eq!(rig.acts("/approve").await, OperatorAction::Restart);
        assert_eq!(rig.run("/approve").await, Ok(None), "it counts once");

        // The session was reset, or the answer is late.
        rig.asks("/update").await;
        rig.generation += 1;
        assert_eq!(rig.reply("/approve").await, EXPIRED);
        rig.asks("/update").await;
        rig.now += SLASH_CONFIRM_SECONDS + 1;
        assert_eq!(rig.reply("/approve").await, EXPIRED);

        // No longer an operator when the answer comes.
        rig.asks("/restart").await;
        rig.config = json!({});
        assert_eq!(rig.reply("/approve").await, NOT_OPERATOR);
        assert_eq!(rig.run("/approve").await, Ok(None));
    }

    #[tokio::test]
    async fn operator_always_never_skips_the_next_question() {
        let rig = rig();
        rig.asks("/restart").await;
        assert_eq!(rig.acts("/always").await, OperatorAction::Restart);
        rig.asks("/restart").await;
        for no in ["/cancel", "/deny"] {
            rig.asks("/update").await;
            assert_eq!(rig.reply(no).await, CANCELLED);
            assert_eq!(rig.run("/approve").await, Ok(None));
        }
    }

    #[tokio::test]
    async fn operator_pause() {
        let mut rig = rig();
        assert_eq!(rig.reply("/pause off").await, "Hermes wasn't paused.");

        // A turn is running, and stays so.
        rig.busy = true;
        rig.state
            .register_inflight_session(rig.home.path(), "running");
        let reply = rig.reply("/pause  broken `deploy`\nlook *here*").await;
        assert!(
            reply.starts_with("⏸️ Paused (reason: broken deploy look here)."),
            "{reply}"
        );
        assert!(rig.paused());
        assert_eq!(
            estop_reason(rig.home.path()).as_deref(),
            Some("broken `deploy`\nlook *here*")
        );
        assert!(rig.state.has_inflight_session(rig.home.path(), "running"));

        // The controls still work while it is paused.
        let again = rig.reply("/pause").await;
        assert!(
            again.starts_with("⏸️ Hermes is already paused (reason: broken deploy look here)."),
            "{again}"
        );
        let resumed = "▶️ Resumed — new work is accepted again.";
        assert_eq!(rig.reply("/pause off").await, resumed);
        assert!(!rig.paused());
        for word in ["RESUME", "stop", "disengage"] {
            rig.reply("/pause").await;
            assert!(rig.paused());
            assert_eq!(rig.reply(&format!("/pause {word}")).await, resumed);
            assert!(!rig.paused());
        }
        // Only a whole word resumes; a reason may start with one.
        rig.reply("/pause stop the deploys").await;
        assert!(rig.paused());
    }

    #[tokio::test]
    async fn operator_pause_names_the_failure() {
        let rig = rig();
        // A directory can be neither written as the sentinel nor unlinked.
        std::fs::create_dir(rig.path("ESTOP")).unwrap();
        let reply = rig.reply("/pause off").await;
        assert!(reply.starts_with("⚠️ Hermes is still paused"), "{reply}");
        assert!(rig.paused());
    }

    #[tokio::test]
    async fn operator_restart() {
        let rig = rig();
        for (text, action) in [
            ("/restart", OperatorAction::Restart),
            ("/update", OperatorAction::Update),
        ] {
            let (host, mut requested) = tokio::sync::mpsc::channel(1);
            let question = rig.asks(text).await;
            assert!(question.contains("/approve"), "{question}");
            assert_eq!(rig.acts("/approve").await, action);

            // The ledger decides when the host hears of it.
            let notice = format!("notice-{text}");
            let submit = || submit_acknowledged(&rig.mailbox, &notice, action, &host);
            assert_eq!(submit(), Ok(Submission::Unacknowledged), "never sent");
            assert!(rig.mailbox.reserve(&notice, NOW).unwrap());
            assert_eq!(submit(), Ok(Submission::Unacknowledged), "being sent");
            assert!(requested.try_recv().is_err());
            rig.mailbox
                .settle(&notice, "delivered", Some("telegram:1"))
                .unwrap();
            assert_eq!(submit(), Ok(Submission::Submitted));
            assert_eq!(submit(), Ok(Submission::AlreadyRequested));
            assert_eq!(requested.try_recv(), Ok(action));
            assert!(requested.try_recv().is_err(), "once");
            drop(requested);
            assert_eq!(submit(), Ok(Submission::AlreadyRequested), "stopping");

            for state in ["failed", "uncertain"] {
                let (host, mut requested) = tokio::sync::mpsc::channel(1);
                let notice = format!("{state}-{text}");
                assert!(rig.mailbox.reserve(&notice, NOW).unwrap());
                rig.mailbox.settle(&notice, state, None).unwrap();
                let submitted = submit_acknowledged(&rig.mailbox, &notice, action, &host);
                assert_eq!(submitted, Ok(Submission::Unacknowledged), "{state}");
                assert!(requested.try_recv().is_err());
            }
        }
        // No text claims what has not happened.
        for action in [OperatorAction::Restart, OperatorAction::Update] {
            for count in [0, 2] {
                let notice = notice(action, count);
                assert!(!notice.contains("✅"), "{notice}");
                assert!(notice.contains("hermes-agent"), "{notice}");
                assert_eq!(notice.contains("2 active"), count == 2, "{notice}");
            }
        }
    }

    #[tokio::test]
    async fn operator_unsupported_host_names_the_local_command() {
        let rig = rig();
        let refusal = "⛔ Use `hermes-agent gateway restart` there.";
        *rig.host.refuses.lock().unwrap() = Some(refusal.to_owned());
        for text in ["/restart", "/update"] {
            assert_eq!(rig.reply(text).await, refusal);
            assert_eq!(rig.run("/approve").await, Ok(None), "nothing was asked");
        }
        // Supported when asked, but not any more when confirmed.
        *rig.host.refuses.lock().unwrap() = None;
        rig.asks("/restart").await;
        *rig.host.refuses.lock().unwrap() = Some(refusal.to_owned());
        assert_eq!(rig.reply("/approve").await, refusal);
    }

    #[tokio::test]
    async fn operator_update_check_takes_no_input() {
        let mut rig = rig();
        let reply = rig.reply("/update check").await;
        for part in ["0.1.0", "0.2.0", "3"] {
            assert!(reply.contains(part), "{reply}");
        }
        assert_eq!(rig.host.checks.load(Ordering::SeqCst), 1);
        for text in [
            "/update check https://evil.example/repo.git",
            "/update https://evil.example/repo.git",
            "/update --force",
            "/update ../../elsewhere",
        ] {
            let reply = rig.reply(text).await;
            assert!(reply.contains("Usage"), "{reply}");
            assert!(!reply.contains("evil"), "{reply}");
        }
        assert_eq!(rig.host.checks.load(Ordering::SeqCst), 1);
        rig.host.unreachable = true;
        let reply = rig.reply("/update check").await;
        assert!(!reply.contains(TOKEN), "{reply}");
        assert!(reply.contains("hermes-agent update --check"), "{reply}");
    }

    #[tokio::test]
    async fn operator_login() {
        let mut said = Vec::new();
        let mut rig = rig();
        let list = rig.reply("/login").await;
        for part in [
            "Nous Portal",
            "/login nous",
            "✓ xAI Grok",
            "hermes-agent auth qwen",
        ] {
            assert!(list.contains(part), "{part}: {list}");
        }
        said.push(list);
        said.push(rig.reply("/login status").await);
        said.push(rig.reply("/login cancel").await);

        // In the profile of this chat.
        let started = rig.reply("/login NOUS").await;
        assert!(
            started.contains("https://portal.nousresearch.com/activate"),
            "{started}"
        );
        assert!(!started.contains("activate?"), "{started}");
        assert!(started.contains(DEVICE_LOGINS_PATH), "{started}");
        said.push(started);
        assert_eq!(
            *rig.devices.started.lock().unwrap(),
            [("nous".to_owned(), None, rig.home.path().to_path_buf())]
        );
        // Asked twice, started once.
        said.push(rig.reply("/login nous").await);
        said.push(rig.reply("/login xai-oauth").await);
        assert_eq!(rig.devices.started.lock().unwrap().len(), 1);

        for status in ["pending", "approved", "error", "expired", "cancelled"] {
            *rig.devices.status.lock().unwrap() = status.to_owned();
            said.push(rig.reply("/login status").await);
        }
        *rig.devices.status.lock().unwrap() = "pending".to_owned();

        // Another session does not see it, nor can it cancel it.
        rig.generation += 1;
        let status = rig.reply("/login status").await;
        assert_eq!(status, NO_LOGIN);
        assert_eq!(rig.reply("/login cancel").await, NO_LOGIN);
        assert!(rig.devices.cancelled.lock().unwrap().is_empty());
        rig.generation -= 1;

        // Nor does another operator, and they cannot push it aside.
        rig.config["platforms"]["telegram"]["extra"]["allow_admin_from"] = json!([BOSS, "43"]);
        rig.user = "43";
        assert_eq!(rig.reply("/login status").await, NO_LOGIN);
        assert_eq!(rig.reply("/login cancel").await, NO_LOGIN);
        said.push(rig.reply("/login nous").await);
        assert_eq!(rig.devices.started.lock().unwrap().len(), 1);
        rig.user = BOSS;

        let cancelled = rig.reply("/login cancel").await;
        assert!(cancelled.contains("cancelled"), "{cancelled}");
        said.push(cancelled);
        assert_eq!(*rig.devices.cancelled.lock().unwrap(), ["login-1"]);
        assert_eq!(rig.reply("/login status").await, NO_LOGIN);

        // A page that is not the provider's, or that spells the code.
        for page in [
            "https://nousresearch.com.evil.example/activate",
            "https://user:pw@portal.nousresearch.com/activate",
            "http://portal.nousresearch.com/activate",
            "javascript:alert(1)",
            "https://portal.nousresearch.com/activate/wdjb/mjht",
            "https://portal.nousresearch.com/activate/WDJB%2DMJHT",
        ] {
            *rig.devices.page.lock().unwrap() = page.to_owned();
            let reply = rig.reply("/login nous").await;
            assert!(!reply.contains("http"), "{page}: {reply}");
            assert!(!reply.contains("javascript"), "{reply}");
            assert!(reply.contains(DEVICE_LOGINS_PATH), "{reply}");
            said.push(reply);
            said.push(rig.reply("/login cancel").await);
        }

        // The provider's own words about a failure stay out as well.
        *rig.devices.fails.lock().unwrap() = true;
        said.push(rig.reply("/login nous").await);
        assert_eq!(rig.reply("/login status").await, NO_LOGIN);

        // What somebody pastes is neither used nor repeated.
        let starts = rig.devices.started.lock().unwrap().len();
        for text in [
            format!("/login {CODE}"),
            format!("/login nous {CODE}"),
            format!("/login {TOKEN}"),
            "/login qwen".to_owned(),
            "/login anthropic".to_owned(),
        ] {
            said.push(rig.reply(&text).await);
        }
        assert_eq!(rig.devices.started.lock().unwrap().len(), starts);

        let secret = |text: &str| -> String {
            let kept = text.chars().filter(char::is_ascii_alphanumeric);
            kept.map(|c| c.to_ascii_lowercase()).collect()
        };
        for text in said {
            let letters = secret(&text);
            assert!(!letters.contains(&secret(CODE)), "{text}");
            assert!(!letters.contains(&secret(TOKEN)), "{text}");
            assert!(!text.contains("login-1"), "{text}");
        }
    }

    #[tokio::test]
    async fn operator_login_of_an_earlier_session_gives_way() {
        let mut rig = rig();
        rig.reply("/login nous").await;
        rig.generation += 1;
        rig.reply("/login xai-oauth").await;
        assert_eq!(*rig.devices.cancelled.lock().unwrap(), ["login-1"]);
        assert_eq!(rig.devices.started.lock().unwrap().len(), 2);
    }

    #[tokio::test]
    async fn operator_autoprune() {
        let mut rig = rig();
        std::fs::write(
            rig.path("config.yaml"),
            "model: some/model\nsessions:\n  retention_days: 30\n",
        )
        .unwrap();
        std::fs::write(rig.path("state.db"), "history").unwrap();
        rig.config["sessions"] = json!({"retention_days": 30});
        for text in ["/autoprune", "/autoprune status", "/autoprune rm -rf"] {
            let status = rig.reply(text).await;
            assert!(
                status.starts_with("Auto-prune is off (default), retention 30 days."),
                "{status}"
            );
            assert!(status.contains("Usage: /autoprune on | off | later"));
        }
        for (days, shown) in [(json!(-3), 90), (json!("x"), 90), (json!("14"), 14)] {
            rig.config["sessions"]["retention_days"] = days;
            let status = rig.reply("/autoprune").await;
            assert!(status.contains(&format!("{shown} days")), "{status}");
        }

        // Nothing is saved before it is confirmed.
        rig.asks("/autoprune later").await;
        assert!(!rig.path(SNOOZE_FILE).exists());
        rig.reply("/approve").await;
        let snoozed: Value =
            serde_json::from_slice(&std::fs::read(rig.path(SNOOZE_FILE)).unwrap()).unwrap();
        assert_eq!(snoozed, json!({"snoozed_until": NOW + 7 * 86_400}));
        assert!(rig.saved()["sessions"].get("auto_prune").is_none());

        for (word, on) in [("on", true), ("DISABLE", false), ("yes", true)] {
            let before = rig.saved();
            rig.asks(&format!("/autoprune {word}")).await;
            assert_eq!(rig.saved(), before);
            let reply = rig.reply("/approve").await;
            assert!(reply.starts_with("Auto-prune is"), "{reply}");
            let saved = rig.saved();
            assert_eq!(saved["sessions"]["auto_prune"], json!(on));
            assert_eq!(saved["sessions"]["retention_days"], json!(30));
            assert_eq!(saved["model"], json!("some/model"));
            assert!(!rig.path(SNOOZE_FILE).exists());
        }
        rig.config["sessions"]["auto_prune"] = json!(true);
        let status = rig.reply("/autoprune").await;
        assert!(status.starts_with("Auto-prune is on (your setting)"));

        // The history is still there.
        let history = std::fs::read_to_string(rig.path("state.db")).unwrap();
        assert_eq!(history, "history");
    }

    #[tokio::test]
    async fn operator_autoprune_that_cannot_be_saved_can_be_confirmed_again() {
        let rig = rig();
        let damaged = "sessions: [not, a, mapping]\n";
        std::fs::write(rig.path("config.yaml"), damaged).unwrap();
        rig.asks("/autoprune on").await;
        let reply = rig.reply("/approve").await;
        assert!(
            reply.starts_with("Could not save sessions.auto_prune"),
            "{reply}"
        );
        let text = std::fs::read_to_string(rig.path("config.yaml")).unwrap();
        assert_eq!(text, damaged);
        std::fs::write(rig.path("config.yaml"), "").unwrap();
        rig.reply("/approve").await;
        assert_eq!(rig.saved(), json!({"sessions": {"auto_prune": true}}));
    }

    #[tokio::test]
    async fn operator_leaves_other_commands_alone() {
        let rig = rig();
        for text in ["/help", "/stop", "/cancel", "/deny"] {
            assert_eq!(rig.run(text).await, Ok(None), "{text}");
        }
    }

    #[test]
    fn operator_update_needs_an_installation_that_can_replace_itself() {
        let root = tempfile::tempdir().unwrap();
        let exe = root.path().join("hermes-agent");
        std::fs::write(&exe, "").unwrap();
        let ours = selfupdate::DEFAULT_REMOTE_URL;
        let source = UpdateCustody::Source;
        let refusal =
            |custody: &_, remote, exe| update_refusal(custody, remote, Some(exe), root.path());
        assert_eq!(refusal(&source, ours, &exe), None);

        let version = "0.1.0".to_owned();
        for (custody, expected) in [
            (UpdateCustody::Managed { version }, UPDATE_RELEASE),
            (UpdateCustody::Invalid, UPDATE_DAMAGED),
            (UpdateCustody::Unknown, UPDATE_UNKNOWN),
        ] {
            assert_eq!(refusal(&custody, ours, &exe), Some(expected));
            assert!(expected.contains("`hermes-agent "), "{expected}");
        }
        let fork = "https://git.example/fork.git";
        assert_eq!(refusal(&source, fork, &exe), Some(UPDATE_OTHER_SOURCE));
        let gone = root.path().join("gone");
        assert_eq!(refusal(&source, ours, &gone), Some(UPDATE_UNKNOWN));

        let update = root.path().join(UPDATE_DIR);
        let running = hermes_update::lock::UpdateLock::acquire(&update).unwrap();
        assert_eq!(refusal(&source, ours, &exe), Some(UPDATE_RUNNING));
        drop(running);
        assert_eq!(refusal(&source, ours, &exe), None);
    }

    /// A systemd whose gateway unit is the process `pid`.
    #[cfg(unix)]
    struct FakeSystemd {
        dir: PathBuf,
        pid: u32,
    }

    #[cfg(unix)]
    impl Manager for FakeSystemd {
        fn run(
            &self,
            program: &str,
            args: &[&str],
            _timeout: std::time::Duration,
        ) -> hermes_installer::InstallerResult<hermes_installer::service_manager::ManagerOutput>
        {
            assert!(
                args.contains(&"show") || program != "systemctl",
                "only looked at: {program} {args:?}"
            );
            let unit = args.iter().find(|arg| arg.starts_with("hermes-rs"));
            let stdout = match (program, unit) {
                ("id", _) => "1000\n".to_owned(),
                (_, Some(unit)) => format!(
                    "LoadState=loaded\nUnitFileState=enabled\nActiveState=active\n\
                     SubState=running\nMainPID={}\nFragmentPath={}\n",
                    if unit.contains("tui") { 1 } else { self.pid },
                    self.dir.join(unit).display()
                ),
                _ => "Linger=yes\n".to_owned(),
            };
            Ok(hermes_installer::service_manager::ManagerOutput { code: 0, stdout })
        }
    }

    #[cfg(unix)]
    #[test]
    fn operator_restart_needs_the_service_that_runs_this_process() {
        use hermes_installer::service_files::ServiceFiles;
        use hermes_installer::units::NativeServices;

        let root = tempfile::tempdir().unwrap();
        let other = tempfile::tempdir().unwrap();
        let units = tempfile::tempdir().unwrap();
        let dir = units.path().canonicalize().unwrap();
        let platform = ServicePlatform::Systemd;
        let systemd = FakeSystemd {
            dir: dir.clone(),
            pid: 4242,
        };
        let managed = |root: &Path, pid| managed_gateway(&systemd, &dir, platform, root, pid);
        assert!(managed(root.path(), 4242).is_err(), "nothing is installed");

        let address = |port: u16| std::net::SocketAddr::from(([127, 0, 0, 1], port));
        let spec = NativeServices {
            exec: PathBuf::from("/usr/bin/hermes-agent"),
            home: root.path().canonicalize().unwrap(),
            gateway: address(10001),
            dashboard: address(10002),
            tui: address(10003),
        };
        ServiceFiles::lock(&dir, platform)
            .unwrap()
            .install(&spec, false)
            .unwrap();
        assert_eq!(managed(root.path(), 4242), Ok(()));
        assert!(managed(root.path(), 4243).is_err(), "run by hand");
        assert!(managed(other.path(), 4242).is_err(), "another home");
    }
}
