//! Live controls: the commands that act on what a chat is doing right now,
//! and the way an admitted event becomes one.
//!
//! [`receive`] takes every admitted event first. [`classify`] decides what
//! it is without looking at any state; a button press, a command or the
//! answer to a waiting question is carried out here or by the module it
//! belongs to, and only what is none of these is left for the model. The
//! command word is read by [`parse`] alone, which keeps an `@name` suffix,
//! so a command for another bot answers nothing here.
//!
//! An answer (`/approve`, `/deny`, `/always`, `/cancel`, or a plain word)
//! can be for a slash command this sender was asked to confirm, or for a
//! tool call of the running turn. The confirmation comes first, but only
//! while it is the one thing that waits for them: when a tool call does too,
//! neither is resolved and the reply says why.
//!
//! What starts a turn is not started here. [`submit`] puts it into the
//! mailbox under the id of the event it came from, so that an event that is
//! delivered again can neither act nor run twice, and tells the caller what
//! to say and whether there is a worker to drive.

use std::cell::RefCell;

use hermes_gateway::Event;
use hermes_store::StoreResult;
use hermes_store::messaging::{MAILBOX_CAPACITY, Mailbox};

use super::{
    Command, Context, Effect, Owner, RESERVED, dispatch, event_key, history, knowledge, operator,
    owner, parse, preferences, resolve, session, workspace,
};
use crate::messaging::approvals::{self, Choice, Slash, Snapshot, decode_callback};
use crate::messaging::busy::{Action, Admitted, Arrival, Mode, Phase, Queued, Stop};

const LOG: &str = "hermes-daemon control";

const STOPPED: &str = "⚡ Stopped. You can continue this session.";
const STOPPED_STARTING: &str =
    "⚡ Stopped. The agent hadn't started yet — you can continue this session.";
const STOP_IDLE: &str = "No active task to stop.";
const DISCARD_NONE: &str = "Nothing to discard: this chat has no turn lost in a restart.";
const QUEUE_USAGE: &str = "Usage: /queue <prompt>";
const STEER_USAGE: &str = "Usage: /steer <prompt>";
const STEER_USAGE_IDLE: &str =
    "Usage: /steer <prompt>  (no agent is running; sending as a normal message)";
const QUEUED: &str = "Queued for the next turn.";
const STEER_STARTING: &str = "Agent still starting — /steer queued for the next turn.";
const NOTHING_TO_CONFIRM: &str = "Nothing is waiting for your confirmation. A tool approval takes \
     `/approve`, `/approve always` or `/deny`.";
/// How much of a steer is repeated back, in characters.
const STEER_PREVIEW_CHARS: usize = 60;

/// What an admitted event is, by its form alone.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Class {
    /// A button press. Whatever text comes with it is not the sender's.
    Button,
    /// A slash command, known or not.
    Command(Command),
    /// A word that answers a question, if one is waiting.
    Answer(Word),
    /// A message for the model.
    Message,
}

/// What a plain word says to a question.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Word {
    /// The command and arguments it stands for at a tool approval.
    tool: Option<(&'static str, &'static str)>,
    /// The command it stands for at a slash confirmation.
    confirmation: Option<&'static str>,
}

/// The words, as the English `approval.inputs` of the Python gateway lists
/// them.
const WORDS: [(&[&str], Word); 7] = [
    (
        &["approve", "yes", "ok", "okay", "confirm", "y", "👍"],
        Word {
            tool: Some(("approve", "")),
            confirmation: Some("approve"),
        },
    ),
    (
        &["approve once", "once"],
        Word {
            tool: None,
            confirmation: Some("approve"),
        },
    ),
    (
        &["always", "approve always", "always approve"],
        Word {
            tool: Some(("approve", "always")),
            confirmation: Some("always"),
        },
    ),
    (
        &["remember"],
        Word {
            tool: None,
            confirmation: Some("always"),
        },
    ),
    (
        &["session", "approve session", "session approve"],
        Word {
            tool: Some(("approve", "session")),
            confirmation: None,
        },
    ),
    (
        &["deny", "no", "reject", "cancel", "n", "👎"],
        Word {
            tool: Some(("deny", "")),
            confirmation: Some("cancel"),
        },
    ),
    (
        &["nevermind"],
        Word {
            tool: None,
            confirmation: Some("cancel"),
        },
    ),
];

/// What `event` is. Nothing is looked up and nothing changes.
pub fn classify(event: &Event) -> Class {
    if event.callback.is_some() {
        return Class::Button;
    }
    if let Some(cmd) = parse(&event.msg.text) {
        return Class::Command(cmd);
    }
    let typed = event.msg.text.trim().to_lowercase();
    WORDS
        .iter()
        .find(|(words, _)| event.files.is_empty() && words.contains(&typed.as_str()))
        .map_or(Class::Message, |(_, word)| Class::Answer(*word))
}

/// Carry out what the admitted event of `cx` asks for. `None` means it is
/// an ordinary message, for the model.
///
/// `Err` means a store failed and the event did not take effect. The caller
/// must not acknowledge it; delivering it again is safe.
pub async fn receive(cx: &Context<'_>) -> Result<Option<Effect>, String> {
    match classify(cx.event) {
        Class::Button => button(cx).await.map(Some),
        Class::Command(cmd) => dispatch(cx, &cmd).await.map(Some),
        Class::Answer(word) => plain(cx, word).await,
        Class::Message => Ok(None),
    }
}

/// Handle `cmd` when it belongs to this module; `None` for every other
/// command. An `Err` means a store failed and the command did not take
/// effect.
pub async fn control(cx: &Context<'_>, cmd: &Command) -> Result<Option<Effect>, String> {
    Ok(Some(match cmd.name.as_str() {
        "stop" => stop(cx).await?,
        "discard" => discard(cx).await?,
        "queue" => queue(cx, cmd),
        "steer" => steer(cx, cmd).await,
        name if answers(name) => answer(cx, cmd).await?,
        _ => return Ok(None),
    }))
}

fn reply(text: impl Into<String>) -> Effect {
    Effect::Reply(text.into())
}

/// The sender and the moment an answer belongs to.
fn snapshot(cx: &Context<'_>) -> Snapshot {
    Snapshot {
        k: cx.key.to_owned(),
        sid: cx.sid.to_owned(),
        generation: cx.generation,
        actor: cx.event.msg.user_id.clone(),
    }
}

/// Run one mailbox operation on this route off the reactor.
async fn mailbox<T: Send + 'static>(
    cx: &Context<'_>,
    operation: impl FnOnce(&Mailbox, &str) -> StoreResult<T> + Send + 'static,
) -> Result<T, String> {
    let (mailbox, k) = (cx.mailbox.clone(), cx.key.to_owned());
    tokio::task::spawn_blocking(move || operation(&mailbox, &k))
        .await
        .map_err(|err| format!("command worker failed: {err}"))?
        .map_err(|err| format!("messaging store: {err}"))
}

/// Claim the one right to act on `id`. `false` when it was used before.
pub(super) async fn claim(cx: &Context<'_>, id: &str) -> Result<bool, String> {
    let (id, now) = (id.to_owned(), cx.now);
    mailbox(cx, move |mailbox, k| mailbox.claim_control(k, &id, now)).await
}

/// Give back a claim this event was granted, because it did not act.
pub(super) async fn release(cx: &Context<'_>, id: &str) -> Result<(), String> {
    let id = id.to_owned();
    let released = mailbox(cx, move |mailbox, k| mailbox.release_control(k, &id)).await?;
    if released {
        Ok(())
    } else {
        Err("the claim on a command is gone".to_owned())
    }
}

// -------------------------------------------------- /stop and /discard

/// The one claim on the event is taken inside [`Live::stop`], together with
/// everything it cancels.
///
/// [`Live::stop`]: crate::messaging::busy::Live::stop
async fn stop(cx: &Context<'_>) -> Result<Effect, String> {
    let id = event_key(cx, &cx.event.event_id);
    let stopped = cx.live.stop(cx.mailbox, cx.key, &id, cx.now as f64).await?;
    if stopped == Stop::Duplicate {
        return Ok(Effect::Silence);
    }
    // A tool call waiting for an approval would keep the turn alive.
    let denied = cx.requests.stop(cx.key);
    Ok(reply(match stopped {
        Stop::Stopped {
            phase: Phase::Starting,
            ..
        } => STOPPED_STARTING,
        Stop::Idle if denied == 0 => STOP_IDLE,
        _ => STOPPED,
    }))
}

async fn discard(cx: &Context<'_>) -> Result<Effect, String> {
    Ok(match mailbox(cx, Mailbox::discard).await? {
        0 => reply(DISCARD_NONE),
        lost => reply(format!(
            "🗑️ Discarded {lost} lost turn(s); they were not re-run."
        )),
    })
}

// --------------------------------------------------- /queue and /steer

/// Why `prompt` cannot be handed on as a message: it is a command, and a
/// command is never text for a model.
fn not_a_message(cmd: &Command) -> Option<Effect> {
    let inner = parse(&cmd.args)?;
    (resolve(&inner.name).is_some() || RESERVED.contains(&inner.name.as_str())).then(|| {
        reply(format!(
            "`/{}` takes a message, not a command. Nothing was queued. Send `/{}` on its own.",
            cmd.name, inner.name
        ))
    })
}

/// Whether the command carries something to say: text, or a file alone.
fn has_payload(cx: &Context<'_>, cmd: &Command) -> bool {
    !cmd.args.is_empty() || !cx.event.files.is_empty()
}

fn queue(cx: &Context<'_>, cmd: &Command) -> Effect {
    if !has_payload(cx, cmd) {
        return reply(QUEUE_USAGE);
    }
    not_a_message(cmd).unwrap_or_else(|| Effect::Queue {
        prompt: cmd.args.clone(),
    })
}

async fn steer(cx: &Context<'_>, cmd: &Command) -> Effect {
    if !has_payload(cx, cmd) {
        return reply(if running(cx).await {
            STEER_USAGE
        } else {
            STEER_USAGE_IDLE
        });
    }
    not_a_message(cmd).unwrap_or_else(|| Effect::Steer {
        prompt: cmd.args.clone(),
    })
}

/// Whether a turn is running here, whatever the caller saw earlier.
pub(super) async fn running(cx: &Context<'_>) -> bool {
    cx.busy || cx.live.view(cx.key).await.is_some()
}

/// What became of an effect that starts a turn.
#[derive(Debug)]
pub struct Submitted {
    /// What happened to it, and the worker the caller must drive.
    pub admitted: Admitted,
    /// What to tell the sender now. `None` when the answer speaks for
    /// itself, and when the event was accepted before.
    pub notice: Option<String>,
}

/// Put an effect that starts a turn into the mailbox, under the event of
/// `cx` and with its files. `None` for an effect that starts none.
///
/// `Err` means nothing was stored. Call it again with the same effect
/// rather than dispatching the command again: a command such as `/retry`
/// has done its part and will not repeat it.
pub async fn submit(cx: &Context<'_>, effect: &Effect) -> Result<Option<Submitted>, String> {
    let (prompt, notice, model) = match effect {
        Effect::Queue { prompt } | Effect::Steer { prompt } => (prompt, None, None),
        Effect::Turn {
            prompt,
            notice,
            model,
        } => (prompt, notice.clone(), model.clone()),
        _ => return Ok(None),
    };
    let steering = matches!(effect, Effect::Steer { .. });
    let mut event = cx.event.clone();
    event.msg.text.clone_from(prompt);
    event.callback = None;
    let plain = event.files.is_empty();
    let arrival = Arrival {
        k: cx.key.to_owned(),
        id: event_key(cx, &cx.event.event_id),
        mode: Mode::Queue,
        queued: Queued {
            event,
            model,
            parent: None,
            fork: false,
        },
        now: cx.now as f64,
    };
    let phase = cx.live.view(cx.key).await.map(|view| view.phase);
    let admitted = if steering {
        cx.live.steer(cx.mailbox, arrival).await?
    } else {
        cx.live.accept(cx.mailbox, arrival).await?
    };
    let notice = match admitted.action {
        Action::Start => notice,
        Action::Duplicate => None,
        Action::Full => Some(format!(
            "⚠️ {MAILBOX_CAPACITY} messages are already waiting in this chat, so this one was not \
             accepted. Try again after the next answer, or end everything with `/stop`."
        )),
        Action::Steered => Some(format!(
            "⏩ Steer queued into current run — arrives after the next tool call: '{}'",
            preview(prompt)
        )),
        Action::Queued if steering && plain && phase == Some(Phase::Starting) => {
            Some(STEER_STARTING.to_owned())
        }
        Action::Queued | Action::Interrupted => {
            let queued = queued(cx).await;
            Some(notice.map_or(queued.clone(), |notice| format!("{notice}\n{queued}")))
        }
    };
    Ok(Some(Submitted { admitted, notice }))
}

/// The acknowledgement of a message that now waits. It is stored already,
/// so a depth that cannot be read is left out and nothing fails.
async fn queued(cx: &Context<'_>) -> String {
    match mailbox(cx, Mailbox::waiting).await {
        Ok(Some((depth, _))) if depth > 1 => format!("{QUEUED} ({depth} queued)"),
        Ok(_) => QUEUED.to_owned(),
        Err(err) => {
            eprintln!("{LOG}: could not count the waiting messages: {err}");
            QUEUED.to_owned()
        }
    }
}

/// The beginning of `text`, on one line.
fn preview(text: &str) -> String {
    let line = text.split_whitespace().collect::<Vec<_>>().join(" ");
    match line.char_indices().nth(STEER_PREVIEW_CHARS) {
        Some((end, _)) => format!("{}...", &line[..end]),
        None => line,
    }
}

// --------------------------------------------------------------- answers

/// Whether `name` answers a question rather than asking for something.
pub(super) fn answers(name: &str) -> bool {
    matches!(name, "approve" | "deny") || RESERVED.contains(&name)
}

/// The command this sender was asked to confirm here, if any, left waiting.
/// Whether it can still be answered is for its module to decide.
fn pending(cx: &Context<'_>) -> Option<Command> {
    let found = RefCell::new(None);
    let left = cx
        .requests
        .take_slash(&snapshot(cx), cx.now, false, |command| {
            *found.borrow_mut() = Some(command.clone());
            false
        });
    debug_assert_eq!(left, Slash::Absent, "nothing was claimed");
    found.into_inner()
}

/// Why this sender may not answer with `cmd`; `None` when they may.
///
/// Confirming a command needs the permission that command needs, at this
/// moment, and no other. Dropping one's own command needs none. Everything
/// else is an answer to a tool approval, which has a permission of its own.
pub(super) fn answer_refusal(cx: &Context<'_>, cmd: &Command) -> Option<String> {
    match pending(cx) {
        Some(_) if matches!(cmd.name.as_str(), "deny" | "cancel") => None,
        Some(waiting) => preferences::access(cx.config, cx.event, &waiting).err(),
        None => tool_refusal(cx, cmd),
    }
}

/// Why this sender may not answer a tool approval with `cmd`. `/always` and
/// `/cancel` are no commands of their own and count as what they mean.
fn tool_refusal(cx: &Context<'_>, cmd: &Command) -> Option<String> {
    let name = match cmd.name.as_str() {
        "always" => "approve",
        "cancel" => "deny",
        name => name,
    };
    let cmd = Command {
        name: name.to_owned(),
        args: cmd.args.clone(),
    };
    preferences::access(cx.config, cx.event, &cmd).err()
}

/// Answer the one question that waits for this sender. The caller has
/// checked [`answer_refusal`].
async fn answer(cx: &Context<'_>, cmd: &Command) -> Result<Effect, String> {
    if let Some(waiting) = pending(cx) {
        // Only the module that asked is asked. It refuses an answer that
        // could also be for a tool approval, and changes nothing then.
        let answered = match owner(&waiting.name) {
            Some(Owner::Session) => session::dispatch(cx, cmd).await?,
            Some(Owner::History) => history::dispatch(cx, cmd).await?,
            Some(Owner::Knowledge) => knowledge::dispatch(cx, cmd).await?,
            Some(Owner::Workspace) => workspace::dispatch(cx, cmd).await?,
            Some(Owner::Operator) => operator::dispatch(cx, cmd).await?,
            _ => {
                eprintln!("{LOG}: nobody answers for a waiting /{}", waiting.name);
                None
            }
        };
        if let Some(effect) = answered {
            return Ok(effect);
        }
        // It had expired, and a tool approval waits as well.
        if let Some(refusal) = tool_refusal(cx, cmd) {
            return Ok(reply(refusal));
        }
    }
    // Rebuilt from the parsed command: the approval parser would ignore an
    // `@name` suffix that ours has refused.
    let text = format!("/{} {}", cmd.name, cmd.args);
    Ok(reply(match approvals::Command::parse(&text) {
        Some(command) => {
            let at = snapshot(cx);
            cx.requests.resolve(cx.mailbox, &at, &command).await.text
        }
        None => NOTHING_TO_CONFIRM.to_owned(),
    }))
}

/// A plain word that may answer a question. `None` when none waits that it
/// could be for: it is then an ordinary message, and stays unclaimed.
async fn plain(cx: &Context<'_>, word: Word) -> Result<Option<Effect>, String> {
    let at = snapshot(cx);
    let command = |name: &str, args: &str| Command {
        name: name.to_owned(),
        args: args.to_owned(),
    };
    match cx.requests.take_slash(&at, cx.now, true, |_| true) {
        Slash::Ambiguous => {
            // Asked the way that shares both questions, the module that
            // asked refuses and explains.
            let refusing = word.confirmation == Some("cancel");
            let name = if refusing { "deny" } else { "approve" };
            return dispatch(cx, &command(name, "")).await.map(Some);
        }
        Slash::Taken(confirmation) => {
            cx.requests.retry_slash(confirmation);
            return match word.confirmation {
                Some(name) => dispatch(cx, &command(name, "")).await.map(Some),
                None => Ok(None),
            };
        }
        Slash::Absent | Slash::Stale(_) => {}
    }
    let Some((name, args)) = word.tool else {
        return Ok(None);
    };
    if cx.requests.pending() == 0 {
        return Ok(None);
    }
    let cmd = command(name, args);
    if let Some(refusal) = tool_refusal(cx, &cmd) {
        // Whether the request is theirs cannot be told without resolving
        // it. The actor of the running turn is the one who is asked.
        let view = cx.live.view(cx.key).await;
        if view.is_none_or(|view| view.actor != at.actor) {
            return Ok(None);
        }
        let id = event_key(cx, &cx.event.event_id);
        return Ok(Some(if claim(cx, &id).await? {
            reply(refusal)
        } else {
            Effect::Silence
        }));
    }
    let Some(answer) = approvals::Command::parse(&format!("/{name} {args}")) else {
        return Ok(None);
    };
    let id = event_key(cx, &cx.event.event_id);
    if !claim(cx, &id).await? {
        return Ok(Some(Effect::Silence));
    }
    let resolved = cx.requests.resolve(cx.mailbox, &at, &answer).await;
    if resolved.count > 0 {
        return Ok(Some(reply(resolved.text)));
    }
    release(cx, &id).await?;
    Ok(None)
}

/// A press of an approval button. It is never a command or a message, also
/// when its text looks like one.
async fn button(cx: &Context<'_>) -> Result<Effect, String> {
    let pressed = cx.event.callback.as_ref();
    let Some((query, choice)) =
        pressed.and_then(|(query, data)| Some((query, decode_callback(data)?.0)))
    else {
        eprintln!("{LOG}: ignored a button that is not an approval's");
        return Ok(Effect::Silence);
    };
    let platform = cx.event.msg.platform.as_str();
    let Some(adapter) = cx.registry.get(platform) else {
        return Err(format!("no live {platform} connection to answer a button"));
    };
    let refusal = tool_refusal(
        cx,
        &Command {
            name: if choice == Choice::Deny {
                "deny"
            } else {
                "approve"
            }
            .to_owned(),
            args: choice.token().to_owned(),
        },
    );
    if !claim(cx, &event_key(cx, &cx.event.event_id)).await? {
        return Ok(Effect::Silence);
    }
    if let Some(refusal) = refusal {
        return Ok(match adapter.answer_callback(query, &refusal).await {
            Ok(()) => Effect::Silence,
            Err(err) => {
                eprintln!("{LOG}: could not answer a refused button ({err})");
                reply(refusal)
            }
        });
    }
    let at = snapshot(cx);
    let pressed = cx.requests.press(cx.mailbox, adapter, &at, cx.event).await;
    Ok(match pressed {
        // The platform showed the result at the button itself.
        Some(pressed) if pressed.acknowledged.is_err() && pressed.resolution.count > 0 => {
            reply(pressed.resolution.text)
        }
        _ => Effect::Silence,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use async_trait::async_trait;
    use hermes_agent::turn_factory::{ChatGate, ProcessEnvSnapshot, ProfileSecrets};
    use hermes_contracts::{EnsureSessionRequest, MessageRecord, SessionId, ToolCall};
    use hermes_gateway::{
        AdapterCapabilities, AdapterError, AdapterRegistry, FileKind, InboundMessage, Kind,
        OutboundMessage, PlatformAdapter, ReceiptId, RemoteFile, Route,
    };
    use hermes_store::messaging::Mailbox;
    use hermes_store::{MessageRepo as _, ReadOnlyStore, SessionRepo as _, StoreHolder};
    use serde_json::{Value, json};

    use crate::commands::{Access, BusyPolicy, CATALOG, Owner, route};
    use crate::cron_ticker::ProfileInfo;
    use crate::delivery::Outbox;
    use crate::messaging::approvals::{Choice, PromptGate, Requests, callback_data};
    use crate::messaging::busy::{
        Action, Adopted, Child, Lease, Live, NewChild, Next, Outcome, Turn,
    };
    use crate::state::RuntimeState;

    const NOW: i64 = 1_000;
    /// The one listed operator, where commands are restricted.
    const BOSS: &str = "42";
    const PLATFORM: &str = "telegram";
    const PATIENCE: Duration = Duration::from_secs(10);
    const POLL: Duration = Duration::from_millis(5);

    /// An adapter that delivers everything and remembers the approval ids
    /// it showed and the answers it gave to button presses.
    #[derive(Default)]
    struct Wire {
        asked: Mutex<Vec<String>>,
        answers: Mutex<Vec<String>>,
    }

    #[async_trait]
    impl PlatformAdapter for Wire {
        fn platform(&self) -> &str {
            PLATFORM
        }
        async fn send(&self, _msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
            Ok("prompt".to_owned())
        }
        async fn next_inbound(&self) -> Option<InboundMessage> {
            None
        }
        fn capabilities(&self) -> AdapterCapabilities {
            AdapterCapabilities::text_only()
        }
        async fn approval_to(
            &self,
            _route: &Route,
            _msg: &OutboundMessage,
            id: &str,
        ) -> Result<ReceiptId, AdapterError> {
            self.asked.lock().unwrap().push(id.to_owned());
            Ok("prompt".to_owned())
        }
        async fn answer_callback(&self, _id: &str, text: &str) -> Result<(), AdapterError> {
            self.answers.lock().unwrap().push(text.to_owned());
            Ok(())
        }
    }

    /// One profile whose chats are driven through [`receive`], as the
    /// worker of the messaging runtime does.
    struct Rig {
        home: tempfile::TempDir,
        profile: ProfileInfo,
        secrets: ProfileSecrets,
        config: Value,
        mailbox: Mailbox,
        state: Arc<RuntimeState>,
        registry: Arc<AdapterRegistry>,
        wire: Arc<Wire>,
        live: Arc<Live>,
        requests: Arc<Requests>,
    }

    fn rig() -> Rig {
        let home = tempfile::tempdir().unwrap();
        let env = ProcessEnvSnapshot::from_vars(std::iter::empty::<(&str, &str)>());
        let wire = Arc::new(Wire::default());
        let mut registry = AdapterRegistry::new();
        registry.register_shared(wire.clone()).unwrap();
        Rig {
            profile: ProfileInfo {
                name: "default".to_owned(),
                home: home.path().to_path_buf(),
                root: home.path().to_path_buf(),
                python_root: None,
            },
            secrets: ProfileSecrets::load(&env, home.path(), None),
            config: json!({}),
            mailbox: Mailbox::open(home.path()).unwrap(),
            state: Arc::new(RuntimeState::new(1, home.path().to_path_buf())),
            registry: Arc::new(registry),
            wire,
            live: Arc::new(Live::new(0.0)),
            requests: Arc::new(Requests::new()),
            home,
        }
    }

    fn key(chat: &str) -> String {
        json!([PLATFORM, "main", chat, "dm", null, null]).to_string()
    }

    /// What `actor` sends to chat A; `id` is the platform's event id.
    fn event(actor: &str, text: &str, id: &str) -> Event {
        let mut event = Event::legacy(InboundMessage {
            platform: PLATFORM.to_owned(),
            chat_id: "A".to_owned(),
            user_id: actor.to_owned(),
            text: text.to_owned(),
            message_id: Some(id.to_owned()),
            timestamp: NOW as f64,
        });
        event.route.kind = Kind::Dm;
        event
    }

    fn voice(text: &str, id: &str) -> Event {
        let mut event = event("u1", text, id);
        event.files.push(RemoteFile {
            id: "voice-1".to_owned(),
            kind: FileKind::Voice,
            name: None,
            mime: None,
            size: None,
        });
        event
    }

    fn reply(text: &str) -> Option<Effect> {
        Some(Effect::Reply(text.to_owned()))
    }

    impl Rig {
        fn sid(&self) -> String {
            let sid = self.mailbox.route(&key("A"), false).unwrap();
            sid.as_str().to_owned()
        }

        /// Run `f` with the context chat A has for `event` at this moment.
        async fn with<T>(&self, event: &Event, f: impl AsyncFnOnce(&Context<'_>) -> T) -> T {
            let k = key("A");
            let sid = self.sid();
            let view = self.live.view(&k).await;
            let cx = Context {
                profile: &self.profile,
                secrets: &self.secrets,
                config: &self.config,
                event,
                key: &k,
                sid: &sid,
                generation: view.as_ref().map_or(0, |view| view.generation),
                mailbox: &self.mailbox,
                state: &self.state,
                registry: &self.registry,
                live: &self.live,
                requests: &self.requests,
                account: "main",
                now: NOW,
                busy: view.is_some(),
                operator: preferences::is_operator(&self.config, event),
                confirmed: false,
            };
            f(&cx).await
        }

        async fn receive(&self, event: &Event) -> Result<Option<Effect>, String> {
            self.with(event, async |cx| receive(cx).await).await
        }

        /// `text` from u1, under an event id of its own.
        async fn send(&self, text: &str) -> Option<Effect> {
            let id = SessionId::fresh();
            self.receive(&event("u1", text, id.as_str())).await.unwrap()
        }

        /// Receive `event` and put what it asks for into the mailbox.
        async fn submit(&self, event: &Event) -> Submitted {
            let effect = self.receive(event).await.unwrap().expect("a command");
            let submitted = self
                .with(event, async |cx| submit(cx, &effect).await)
                .await
                .unwrap();
            submitted.unwrap_or_else(|| panic!("{effect:?} starts no turn"))
        }

        /// Accept a plain message of u1; `id` is also its text.
        async fn message(&self, id: &str) -> Submitted {
            let event = event("u1", id, id);
            let turn = Effect::Turn {
                prompt: id.to_owned(),
                notice: None,
                model: None,
            };
            self.with(&event, async |cx| submit(cx, &turn).await)
                .await
                .unwrap()
                .unwrap()
        }

        /// Run a turn in chat A up to the point where the agent works.
        async fn running(&self) -> (Lease, Turn) {
            let lease = self.message("first").await.admitted.lease.unwrap();
            let turn = self.live.begin(&self.mailbox, &lease).await.unwrap();
            let turn = turn.expect("a waiting row");
            assert!(self.live.running(&turn, &self.sid()).await);
            (lease, turn)
        }

        async fn complete(&self, lease: &Lease, turn: &Turn, outcome: Outcome) -> Next {
            self.live
                .complete(&self.mailbox, lease, turn, outcome, NOW as f64)
                .await
                .unwrap()
        }

        /// A tool call of `turn` that waits for u1's approval.
        async fn tool_call(&self, turn: &Turn) -> tokio::task::JoinHandle<bool> {
            let gate = PromptGate::new(
                Arc::clone(&self.requests),
                Outbox::new(self.registry.clone(), self.mailbox.clone()),
                PLATFORM,
                Route {
                    chat: "A".to_owned(),
                    kind: Kind::Dm,
                    thread: None,
                    scope: None,
                },
                Snapshot {
                    k: key("A"),
                    sid: self.sid(),
                    generation: turn.generation,
                    actor: "u1".to_owned(),
                },
            );
            let shown = self.wire.asked.lock().unwrap().len();
            let asked = tokio::spawn(async move {
                let call = ToolCall {
                    name: "terminal".to_owned(),
                    arguments: json!({ "command": "rm -rf build" }),
                };
                gate.ask(&call, "dangerous").await
            });
            tokio::time::timeout(PATIENCE, async {
                while self.wire.asked.lock().unwrap().len() == shown {
                    tokio::time::sleep(POLL).await;
                }
            })
            .await
            .expect("the tool call asks");
            asked
        }

        /// A background job of chat A.
        async fn child(&self) -> Child {
            let child = NewChild {
                sid: SessionId::fresh().as_str().to_owned(),
                label: "job".to_owned(),
                generation: 0,
                started: NOW as f64,
            };
            let adopted = self.live.adopt(&self.mailbox, &key("A"), child).await;
            match adopted.unwrap() {
                Adopted::Owned(child) => child,
                other => panic!("expected a child, got {other:?}"),
            }
        }

        fn row(&self, seq: i64) -> String {
            self.mailbox.state(seq).unwrap().expect("the row exists")
        }

        /// Only the boss may do everything; others get `commands`.
        fn restrict(&mut self, commands: &[&str]) {
            self.config = json!({ "platforms": { PLATFORM: { "extra": {
                "allow_admin_from": [BOSS],
                "user_allowed_commands": commands,
            }}}});
        }

        /// Give the chat's session two turns.
        fn talked(&self) -> SessionId {
            let session = SessionId::new(self.sid());
            let store = StoreHolder::open_own_db(&self.home.path().join("state.db")).unwrap();
            store
                .ensure_session(&EnsureSessionRequest {
                    session_id: session.clone(),
                    source: PLATFORM.to_owned(),
                    parent_session_id: None,
                    model: None,
                    user_id: None,
                    session_key: None,
                })
                .unwrap();
            let message = |role: &str, text: &str| MessageRecord {
                role: role.to_owned(),
                content: Some(text.to_owned()),
                tool_name: None,
                tool_calls: None,
                tool_call_id: None,
                timestamp: 1.0,
                message_uid: None,
            };
            store
                .append_messages(&hermes_contracts::AppendMessagesRequest {
                    session_id: session.clone(),
                    messages: vec![
                        message("user", "one"),
                        message("assistant", "1"),
                        message("user", "two"),
                        message("assistant", "2"),
                    ],
                })
                .unwrap();
            session
        }

        fn said(&self, session: &SessionId) -> usize {
            let db = self.home.path().join("state.db");
            let store = ReadOnlyStore::open_read_only(&db).unwrap();
            store.load_messages(session).unwrap().len()
        }
    }

    fn refused(effect: Option<Effect>) -> bool {
        matches!(effect, Some(Effect::Reply(text)) if text.contains('⛔'))
    }

    // ------------------------------------------------------- the registry

    #[tokio::test]
    async fn control_all_registered() {
        let rig = rig();
        let event = event("u1", "", "e");
        for descriptor in CATALOG {
            let name = descriptor.name;
            let own = owner(name).unwrap_or_else(|| panic!("/{name} has no handler"));
            let cmd = Command {
                name: name.to_owned(),
                args: String::new(),
            };
            for module in Owner::ALL {
                let handled = rig
                    .with(&event, async |cx| route(cx, module, &cmd).await)
                    .await
                    .unwrap_or_else(|err| panic!("/{name} in {module:?}: {err}"));
                // `/agents` is answered by the jobs module, which asks the
                // information module for a part of it. An answer belongs to
                // whoever asked, so each module looks for its own question.
                let part = (name, module) == ("agents", Owner::Info);
                assert_eq!(
                    handled.is_some(),
                    module == own || part,
                    "/{name} belongs to {own:?}, {module:?} said {handled:?}"
                );
            }
        }
        for name in ["always", "cancel"] {
            assert_eq!(owner(name), Some(Owner::Control));
        }
        for name in ["", "nope", "stop@other", "reset", "yes"] {
            assert_eq!(owner(name), None, "/{name}");
        }
    }

    // -------------------------------------------------------------- /stop

    #[tokio::test]
    async fn control_stop_pending() {
        let rig = rig();
        let lease = rig.message("first").await.admitted.lease.unwrap();
        rig.message("second").await;
        let job = rig.child().await;
        assert_eq!(
            rig.send("/stop").await,
            reply("⚡ Stopped. The agent hadn't started yet — you can continue this session.")
        );
        assert_eq!([1, 2].map(|seq| rig.row(seq)), ["cancelled"; 2]);
        assert!(job.cancel.is_cancelled());
        assert!(
            rig.live
                .begin(&rig.mailbox, &lease)
                .await
                .unwrap()
                .is_none(),
            "nothing is left to start"
        );
        assert!(rig.live.view(&key("A")).await.is_none());
    }

    #[tokio::test]
    async fn control_stop_is_bound_to_what_it_found() {
        let rig = rig();
        let (lease, turn) = rig.running().await;
        let call = rig.tool_call(&turn).await;
        rig.message("old").await;
        let stop = event("u1", "/stop", "stop");
        const STOPPED: &str = "⚡ Stopped. You can continue this session.";
        assert_eq!(rig.receive(&stop).await, Ok(reply(STOPPED)));
        assert!(turn.cancel.is_cancelled());
        assert!(!call.await.unwrap(), "the approval it waited for is denied");
        assert!(!rig.live.finishing(&turn).await, "a late answer is dropped");

        rig.message("later").await;
        assert_eq!(rig.receive(&stop).await, Ok(Some(Effect::Silence)));
        let Next::Turn(next) = rig.complete(&lease, &turn, Outcome::Cancelled).await else {
            panic!("what came after the stop runs");
        };
        assert_eq!(next.queued.event.msg.text, "later");
        // Delivered once more, the stop does not reach the new turn.
        assert_eq!(rig.receive(&stop).await, Ok(Some(Effect::Silence)));
        assert!(!next.cancel.is_cancelled());
    }

    #[tokio::test]
    async fn control_stop_without_a_turn() {
        let rig = rig();
        assert_eq!(rig.send("/stop").await, reply("No active task to stop."));
        let job = rig.child().await;
        assert_eq!(
            rig.send("/stop").await,
            reply("⚡ Stopped. You can continue this session.")
        );
        assert!(job.cancel.is_cancelled());
        assert_eq!(rig.send("/stop@other").await, {
            reply("Unknown command /stopother. Try /help.")
        });
    }

    #[tokio::test]
    async fn control_new_clears_the_old_queue() {
        let mut rig = rig();
        rig.config = json!({ "approvals": { "destructive_slash_confirm": false } });
        let (lease, turn) = rig.running().await;
        rig.message("old").await;
        let before = rig.sid();
        let worker = {
            let (live, mailbox) = (Arc::clone(&rig.live), rig.mailbox.clone());
            tokio::spawn(async move {
                turn.cancel.cancelled().await;
                live.complete(&mailbox, &lease, &turn, Outcome::Cancelled, NOW as f64)
                    .await
                    .unwrap()
            })
        };
        assert!(matches!(
            rig.send("/new").await,
            Some(Effect::Reply(text)) if text.starts_with("✨ New session started")
        ));
        assert!(matches!(worker.await.unwrap(), Next::Released));
        assert_eq!(rig.row(2), "cancelled");
        assert_ne!(rig.sid(), before);
    }

    // ------------------------------------------------------------ answers

    #[tokio::test]
    async fn control_approve_live() {
        let rig = rig();
        let (lease, turn) = rig.running().await;
        let call = rig.tool_call(&turn).await;
        assert!(matches!(rig.send("/approve").await, Some(Effect::Reply(_))));
        let approved = tokio::time::timeout(PATIENCE, call).await;
        assert!(approved.expect("answered while the turn runs").unwrap());
        let view = rig.live.view(&key("A")).await.unwrap();
        assert_eq!(view.generation, turn.generation, "the same turn goes on");

        let call = rig.tool_call(&turn).await;
        rig.send("/deny not now").await;
        assert!(!call.await.unwrap());
        assert!(matches!(
            rig.complete(&lease, &turn, Outcome::Done).await,
            Next::Released
        ));
    }

    #[tokio::test]
    async fn control_suffix_never_answers() {
        let rig = rig();
        let (_lease, turn) = rig.running().await;
        let call = rig.tool_call(&turn).await;
        for text in ["/approve@other", "/yes@other all", "/deny@other"] {
            assert!(
                matches!(rig.send(text).await, Some(Effect::Reply(r)) if r.starts_with("Unknown")),
                "{text}"
            );
            assert_eq!(rig.requests.pending(), 1, "{text}");
        }
        call.abort();
    }

    #[tokio::test]
    async fn control_plain_words_answer_only_what_waits() {
        let rig = rig();
        for text in ["yes", "No", "always", "cancel", "ok then"] {
            assert_eq!(rig.send(text).await, None, "{text} is a message");
        }
        let (_lease, turn) = rig.running().await;
        assert_eq!(rig.send("yes").await, None, "nothing waits");
        for (word, answer) in [(" Yes ", true), ("no", false), ("session", true)] {
            let call = rig.tool_call(&turn).await;
            let stranger = event("u2", word, SessionId::fresh().as_str());
            assert_eq!(rig.receive(&stranger).await, Ok(None), "not theirs");
            assert_eq!(rig.send("yes, and then?").await, None);
            assert_eq!(rig.requests.pending(), 1);
            assert!(matches!(rig.send(word).await, Some(Effect::Reply(_))));
            assert_eq!(call.await.unwrap(), answer, "{word}");
        }
    }

    #[tokio::test]
    async fn control_plain_word_is_not_spent_on_nothing() {
        let rig = rig();
        let (_lease, turn) = rig.running().await;
        let call = rig.tool_call(&turn).await;
        let stranger = event("u2", "yes", "same");
        assert_eq!(rig.receive(&stranger).await, Ok(None));
        // It was not claimed, so it can still be accepted as a message.
        let said = Effect::Turn {
            prompt: "yes".to_owned(),
            notice: None,
            model: None,
        };
        let submitted = rig
            .with(&stranger, async |cx| submit(cx, &said).await)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(submitted.admitted.action, Action::Queued);
        call.abort();
    }

    #[tokio::test]
    async fn control_confirmation_goes_to_who_asked() {
        let rig = rig();
        let session = rig.talked();
        for answer in ["/approve", "yes"] {
            let before = rig.said(&session);
            assert!(matches!(rig.send("/undo").await, Some(Effect::Confirm(_))));
            let stranger = event("u2", answer, SessionId::fresh().as_str());
            match rig.receive(&stranger).await.unwrap() {
                None => assert_eq!(answer, "yes"),
                Some(told) => assert_eq!(Some(told), reply("No pending command to approve.")),
            }
            assert_eq!(rig.said(&session), before, "{answer} of another user");
            assert!(matches!(rig.send(answer).await, Some(Effect::Reply(_))));
            assert_eq!(rig.said(&session), before - 2, "{answer}");
        }
        let sid = rig.sid();
        for answer in ["/cancel", "no", "/deny"] {
            assert!(matches!(rig.send("/new").await, Some(Effect::Confirm(_))));
            assert_eq!(
                rig.send(answer).await,
                reply("🟡 /new cancelled. Conversation unchanged.")
            );
        }
        assert_eq!(rig.sid(), sid);
        assert_eq!(rig.send("/always").await, reply(NOTHING_TO_CONFIRM));
        assert_eq!(rig.send("/cancel").await, reply(NOTHING_TO_CONFIRM));
        assert_eq!(
            rig.send("/deny").await,
            reply("No pending command to deny.")
        );
    }

    #[tokio::test]
    async fn control_ambiguous_answer_resolves_neither() {
        let rig = rig();
        let (_lease, turn) = rig.running().await;
        let call = rig.tool_call(&turn).await;
        assert!(matches!(rig.send("/new").await, Some(Effect::Confirm(_))));
        let sid = rig.sid();
        for answer in ["/approve", "/deny", "yes", "no", "always", "session"] {
            assert!(
                matches!(rig.send(answer).await, Some(Effect::Reply(r)) if r.contains("either")),
                "{answer}"
            );
            assert_eq!((rig.requests.pending(), rig.sid()), (1, sid.clone()));
            assert!(!turn.cancel.is_cancelled());
        }
        // `/cancel` can only mean the confirmation; then one is left.
        rig.send("/cancel").await;
        assert_eq!(rig.requests.pending(), 1);
        rig.send("/approve").await;
        assert!(call.await.unwrap());
    }

    #[tokio::test]
    async fn control_button_resolves_once() {
        let rig = rig();
        let (_lease, turn) = rig.running().await;
        let call = rig.tool_call(&turn).await;
        let id = rig.wire.asked.lock().unwrap()[0].clone();
        let press = |actor: &str, data: String, event_id: &str| {
            let mut press = event(actor, "/stop", event_id);
            press.msg.message_id = Some("prompt".to_owned());
            press.callback = Some((format!("q-{event_id}"), data));
            press
        };
        let data = callback_data(Choice::Once, &id).unwrap();
        let foreign = press("u2", data.clone(), "p1");
        assert_eq!(rig.receive(&foreign).await, Ok(Some(Effect::Silence)));
        let other = press("u1", "menu:open".to_owned(), "p2");
        assert_eq!(rig.receive(&other).await, Ok(Some(Effect::Silence)));
        assert_eq!(rig.requests.pending(), 1);
        assert!(!turn.cancel.is_cancelled(), "its text is never a command");

        // The gate learns the prompt's message id just after it was sent.
        let mut own = press("u1", data.clone(), "p3");
        tokio::time::timeout(PATIENCE, async {
            for n in 4.. {
                assert_eq!(rig.receive(&own).await, Ok(Some(Effect::Silence)));
                if rig.requests.pending() == 0 {
                    break;
                }
                tokio::time::sleep(POLL).await;
                own = press("u1", data.clone(), &format!("p{n}"));
            }
        })
        .await
        .expect("the press is accepted");
        assert!(call.await.unwrap());
        let answers = rig.wire.answers.lock().unwrap().len();
        assert_eq!(rig.receive(&own).await, Ok(Some(Effect::Silence)));
        assert_eq!(rig.wire.answers.lock().unwrap().len(), answers, "once");
    }

    // ------------------------------------------------------------- access

    #[tokio::test]
    async fn control_access_comes_first() {
        let mut rig = rig();
        let (_lease, turn) = rig.running().await;
        let call = rig.tool_call(&turn).await;
        rig.message("waiting").await;
        let sid = rig.sid();
        assert!(matches!(rig.send("/new").await, Some(Effect::Confirm(_))));
        rig.restrict(&["status"]);
        for text in [
            "/stop",
            "/discard",
            "/queue more",
            "/steer more",
            "/approve",
            "yes",
            "/new",
            "/bg work",
            "/not-installed",
        ] {
            let told = rig.send(text).await;
            assert!(refused(told.clone()), "{text}: {told:?}");
        }
        rig.send("/cancel").await;
        for text in ["/approve", "/deny", "yes", "no"] {
            let told = rig.send(text).await;
            assert!(refused(told.clone()), "{text}: {told:?}");
        }
        let id = rig.wire.asked.lock().unwrap()[0].clone();
        for (choice, event_id) in [(Choice::Always, "p1"), (Choice::Deny, "p2")] {
            let mut press = event("u1", "", event_id);
            press.msg.message_id = Some("prompt".to_owned());
            press.callback = Some(("q".to_owned(), callback_data(choice, &id).unwrap()));
            assert_eq!(rig.receive(&press).await, Ok(Some(Effect::Silence)));
        }
        let answers = rig.wire.answers.lock().unwrap().clone();
        assert!(answers.len() == 2 && answers.iter().all(|a| a.contains('⛔')));

        assert_eq!(rig.requests.pending(), 1, "the tool call still waits");
        assert!(!turn.cancel.is_cancelled());
        assert_eq!((rig.row(2).as_str(), rig.sid()), ("waiting", sid));
        assert_eq!(rig.send("/start").await, Some(Effect::Silence));
        // The boss is not restricted.
        let stop = event(BOSS, "/stop", "boss-stop");
        assert!(!refused(rig.receive(&stop).await.unwrap()));
        assert!(turn.cancel.is_cancelled());
        assert!(!call.await.unwrap());
    }

    /// The grant that let someone ask is needed again to go through with it,
    /// and it is the only one needed.
    #[tokio::test]
    async fn control_confirmation_needs_its_commands_grant() {
        let mut rig = rig();
        let sid = rig.sid();
        rig.restrict(&["new"]);
        assert!(matches!(rig.send("/new").await, Some(Effect::Confirm(_))));
        rig.restrict(&["status"]);
        assert!(refused(rig.send("/approve").await));
        assert_eq!(rig.sid(), sid);
        rig.restrict(&["new"]);
        assert!(!refused(rig.send("/approve").await));
        assert_ne!(rig.sid(), sid);
    }

    // ---------------------------------------------------- /queue and /steer

    #[tokio::test]
    async fn control_queue_media() {
        let rig = rig();
        let (lease, turn) = rig.running().await;
        let captioned = voice("/Queue Transcribe THIS", "v1");
        assert_eq!(
            rig.receive(&captioned).await,
            Ok(Some(Effect::Queue {
                prompt: "Transcribe THIS".to_owned()
            }))
        );
        let queued = rig.submit(&captioned).await;
        assert_eq!(queued.admitted.action, Action::Queued);
        assert_eq!(queued.notice.as_deref(), Some("Queued for the next turn."));
        // A voice message alone is a message as well.
        let alone = rig.submit(&voice("/queue", "v2")).await;
        assert_eq!(
            alone.notice.as_deref(),
            Some("Queued for the next turn. (2 queued)")
        );
        let again = rig.submit(&captioned).await;
        assert_eq!(
            (again.admitted.action, again.notice),
            (Action::Duplicate, None)
        );

        let mut heard = Vec::new();
        let mut next = rig.complete(&lease, &turn, Outcome::Done).await;
        while let Next::Turn(turn) = next {
            let event = &turn.queued.event;
            heard.push((event.msg.text.clone(), event.files[0].id.clone()));
            next = rig.complete(&lease, &turn, Outcome::Done).await;
        }
        assert_eq!(
            heard,
            [("Transcribe THIS", "voice-1"), ("", "voice-1")]
                .map(|(text, file)| (text.to_owned(), file.to_owned()))
        );
    }

    #[tokio::test]
    async fn control_queue_while_idle_is_a_turn() {
        let rig = rig();
        for (text, usage) in [
            ("/queue", "Usage: /queue <prompt>"),
            (
                "/steer",
                "Usage: /steer <prompt>  (no agent is running; sending as a normal message)",
            ),
        ] {
            assert_eq!(rig.send(text).await, reply(usage));
        }
        for (text, id) in [("/queue Do It", "q"), ("/steer Do It", "s")] {
            let started = rig.submit(&event("u1", text, id)).await;
            assert_eq!(
                (started.admitted.action, started.notice),
                (Action::Start, None)
            );
            let lease = started.admitted.lease.unwrap();
            let turn = rig.live.begin(&rig.mailbox, &lease).await.unwrap().unwrap();
            assert_eq!(turn.queued.event.msg.text, "Do It");
            rig.complete(&lease, &turn, Outcome::Done).await;
        }
    }

    #[tokio::test]
    async fn control_steer_reaches_only_a_running_turn() {
        let rig = rig();
        let lease = rig.message("first").await.admitted.lease.unwrap();
        let early = rig.submit(&event("u1", "/steer early", "s1")).await;
        assert_eq!(early.admitted.action, Action::Queued);
        assert_eq!(
            early.notice.as_deref(),
            Some("Agent still starting — /steer queued for the next turn.")
        );
        let turn = rig.live.begin(&rig.mailbox, &lease).await.unwrap().unwrap();
        assert!(rig.live.running(&turn, &rig.sid()).await);
        assert_eq!(rig.send("/steer").await, reply("Usage: /steer <prompt>"));

        let long = "x".repeat(70);
        let steered = rig.submit(&event("u1", &format!("/s {long}"), "s2")).await;
        assert_eq!(steered.admitted.action, Action::Steered);
        assert_eq!(
            steered.notice,
            Some(format!(
                "⏩ Steer queued into current run — arrives after the next tool call: '{}...'",
                "x".repeat(60)
            ))
        );
        assert_eq!(turn.steer.drain(&rig.sid()), [long]);
        let file = rig.submit(&voice("/steer look", "s3")).await;
        assert_eq!(file.admitted.action, Action::Queued);
        assert_eq!(
            file.notice.as_deref(),
            Some("Queued for the next turn. (2 queued)")
        );
    }

    #[tokio::test]
    async fn control_text_is_never_queued_for_a_model() {
        let rig = rig();
        let (_lease, turn) = rig.running().await;
        for text in [
            "/queue /stop",
            "/steer /Approve all",
            "/q /cancel",
            "/s /reset",
        ] {
            assert!(
                matches!(rig.send(text).await, Some(Effect::Reply(r)) if r.contains("not a command")),
                "{text}"
            );
        }
        assert!(!turn.cancel.is_cancelled());
        assert_eq!(rig.mailbox.waiting(&key("A")).unwrap(), None);
        // A path or an unknown word is ordinary text.
        assert_eq!(
            rig.send("/queue /home/me/a.txt please").await,
            Some(Effect::Queue {
                prompt: "/home/me/a.txt please".to_owned()
            })
        );
    }

    #[tokio::test]
    async fn control_full_queue_is_said() {
        let rig = rig();
        let (_lease, _turn) = rig.running().await;
        for n in 0..hermes_store::messaging::MAILBOX_CAPACITY {
            rig.message(&format!("m{n}")).await;
        }
        let over = rig.submit(&event("u1", "/queue more", "over")).await;
        assert_eq!(over.admitted.action, Action::Full);
        assert!(over.notice.unwrap().contains("was not accepted"));
    }

    // ----------------------------------------------------------- /discard

    #[tokio::test]
    async fn control_discard_drops_only_lost_turns() {
        let rig = rig();
        assert_eq!(
            rig.send("/discard").await,
            reply("Nothing to discard: this chat has no turn lost in a restart.")
        );
        let session = rig.talked();
        let (lease, turn) = rig.running().await;
        drop((lease, turn));
        rig.mailbox.recover().unwrap();
        let lost = 2;
        assert_eq!(rig.row(lost), "uncertain");
        rig.mailbox
            .enqueue(&key("B"), r#"["telegram","main","B","x"]"#, b"x", 1)
            .unwrap();
        rig.mailbox.take(&key("B")).unwrap().unwrap();
        rig.mailbox.recover().unwrap();

        let discard = event("u1", "/discard", "d1");
        assert_eq!(
            rig.receive(&discard).await,
            Ok(reply("🗑️ Discarded 1 lost turn(s); they were not re-run."))
        );
        assert_eq!(rig.receive(&discard).await, Ok(Some(Effect::Silence)));
        assert_eq!(
            (rig.row(lost).as_str(), rig.row(3).as_str()),
            ("acknowledged", "uncertain")
        );
        assert_eq!(rig.said(&session), 4, "the transcript stays");
        assert!(rig.mailbox.take(&key("A")).unwrap().is_none(), "not run");
    }

    // ---------------------------------------------------- policy and claims

    #[tokio::test]
    async fn control_busy_policy_is_checked_first() {
        let rig = rig();
        let session = rig.talked();
        let (_lease, _turn) = rig.running().await;
        for descriptor in CATALOG {
            let name = descriptor.name;
            let own = ["model", "moa", "memory", "skills"].contains(&name);
            let operators = descriptor.access == Access::Operator;
            if descriptor.busy != BusyPolicy::Reject || own || operators {
                continue;
            }
            assert_eq!(
                rig.send(&format!("/{name}")).await,
                Some(Effect::Reply(format!(
                    "⏳ Agent is running — `/{name}` can't run mid-turn. Wait for the current \
                     response or `/stop` first."
                )))
            );
        }
        assert_eq!(rig.said(&session), 4);
        assert_eq!(
            rig.send("/moa think").await,
            reply("Agent is running — wait or /stop first, then run /moa.")
        );
        assert_eq!(
            rig.send("/model other").await,
            reply("Agent is running — wait or /stop first, then switch models.")
        );
        // What the running turn wants to write is reviewed while it waits.
        for text in ["/memory", "/memory pending", "/skills", "/memory deny all"] {
            assert!(
                matches!(rig.send(text).await, Some(Effect::Reply(r)) if !r.contains("mid-turn")),
                "{text}"
            );
        }
        for text in ["/memory approval off", "/skills mode on"] {
            assert!(
                matches!(rig.send(text).await, Some(Effect::Reply(r)) if r.contains("mid-turn")),
                "{text}"
            );
        }
    }

    #[tokio::test]
    async fn control_redelivered_command_acts_once() {
        let rig = rig();
        let session = rig.talked();
        let retry = event("u1", "/retry", "r1");
        let Some(effect) = rig.receive(&retry).await.unwrap() else {
            panic!("a command");
        };
        assert!(matches!(&effect, Effect::Turn { prompt, .. } if prompt == "two"));
        assert_eq!(rig.said(&session), 2);
        // Its turn was never stored: nothing is cut off a second time, and
        // the sender is told.
        assert!(matches!(
            rig.receive(&retry).await,
            Ok(Some(Effect::Reply(text))) if text.contains("already carried out")
        ));
        assert_eq!(rig.receive(&retry).await, Ok(Some(Effect::Silence)));
        assert_eq!(rig.said(&session), 2);

        // Stored: the claim is the stored message.
        let retry = event("u1", "/retry", "r2");
        let started = rig.submit(&retry).await;
        assert_eq!(started.admitted.action, Action::Start);
        assert_eq!(rig.receive(&retry).await, Ok(Some(Effect::Silence)));
        assert_eq!(rig.said(&session), 0);
        drop(started);

        let mute = event("u1", "/mute 1h", "m1");
        assert!(matches!(
            rig.receive(&mute).await,
            Ok(Some(Effect::Reply(_)))
        ));
        assert_eq!(rig.receive(&mute).await, Ok(Some(Effect::Silence)));
    }

    #[tokio::test]
    async fn control_failed_command_can_be_delivered_again() {
        let rig = rig();
        let db = rig.home.path().join("state.db");
        std::fs::create_dir(&db).unwrap();
        let title = event("u1", "/title Trip", "t1");
        assert!(rig.receive(&title).await.is_err());
        std::fs::remove_dir(&db).unwrap();
        rig.talked();
        assert!(matches!(
            rig.receive(&title).await,
            Ok(Some(Effect::Reply(text))) if text.contains("Trip")
        ));
        assert_eq!(rig.receive(&title).await, Ok(Some(Effect::Silence)));
    }

    #[tokio::test]
    async fn control_gated_commands_stay_off() {
        let rig = rig();
        for text in ["/verbose all", "/skills"] {
            assert!(
                matches!(rig.send(text).await, Some(Effect::Reply(r)) if r.contains("config.yaml")
                    || r.contains("not enabled") || r.contains("off")),
                "{text}"
            );
        }
    }

    #[tokio::test]
    async fn control_classifies_before_anything_runs() {
        assert_eq!(classify(&event("u1", "hello", "e")), Class::Message);
        assert_eq!(classify(&event("u1", "/home/me/x", "e")), Class::Message);
        assert!(matches!(
            classify(&event("u1", "YES", "e")),
            Class::Answer(_)
        ));
        assert_eq!(classify(&voice("yes", "e")), Class::Message);
        assert!(matches!(
            classify(&event("u1", "/Stop now", "e")),
            Class::Command(cmd) if (cmd.name.as_str(), cmd.args.as_str()) == ("stop", "now")
        ));
        let mut press = event("u1", "/stop", "e");
        press.callback = Some(("q".to_owned(), "x".to_owned()));
        assert_eq!(classify(&press), Class::Button);
    }
}
