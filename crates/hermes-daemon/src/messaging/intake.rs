//! Intake: what becomes of an event between the platform and a chat.
//!
//! [`accept_event`] runs before the platform is told that an event arrived,
//! one event at a time. In this order it finds the binding, reads the
//! profile, checks the form of the event and asks the one access gate. Only
//! then is a session looked up. What was admitted is a button, a command, an
//! answer or a message, and [`receive`] carries out everything but the last.
//!
//! **Once.** Everything an event does is under its id I in the mailbox: a
//! message by the row it is stored in, a command by the claim it takes, and
//! work that is put off by a claim taken here. An event that was committed
//! before is `Ok(None)`. An `Err` means that nothing was committed, and the
//! platform may deliver the event again.
//!
//! **Routes.** Once its sender is admitted, the adapter may give an event
//! another route, such as a thread of its own ([`Arrived::planned`]). That
//! happens before K is derived, so the route is part of what is committed,
//! and it never touches I: an event that is delivered again is the same
//! event wherever it would go now. The planned route is made real by the
//! work, before anything is said there.
//!
//! **Verdicts.** A transport that must answer its provider is told what
//! became of a command or a press ([`Arrived::report`]): `false` for a sender
//! who may not, and `true` for a command that is claimed or a press that
//! resolved its prompt. It is no settlement: an `Err` is not acknowledged,
//! whatever was reported.
//!
//! **Never waiting.** Accepting does not wait for a provider, a tool or the
//! network, because every other event, the answer to an approval among them,
//! waits behind it. What may take long becomes the returned [`Work`]. Where
//! later input of the chat must not overtake it, it holds a [`Place`] in the
//! chat's line from the moment it was accepted. Only that chat waits for it,
//! and its controls do not.
//!
//! **One owner.** A turn is run by whoever holds the chat's lease. Work that
//! panics has given its lease up by the time it is noticed; the turn it ran
//! is marked uncertain and the next one is started before the panic is
//! passed on ([`tracked`]).

use std::collections::{BTreeMap, BTreeSet};
use std::panic::AssertUnwindSafe;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use futures::FutureExt as _;
use hermes_agent::CancellationToken;
use hermes_agent::policy::{estop_is_engaged, estop_paused_notice};
use hermes_agent::turn_factory::ProfileSecrets;
use hermes_gateway::messaging::chat_key;
use hermes_gateway::{AdapterError, Event, Kind, MediaMessage};
use hermes_security::{RegexSecretScanner, SecretScanner};
use hermes_store::messaging::{Claim, MAILBOX_CAPACITY, MAX_BODY_BYTES, MAX_KEY_BYTES};
use serde_json::{Value, json};

use super::approvals::{Choice, Snapshot, decode_callback};
use super::busy::{Action, Arrival, Lease, Queued};
use super::{ACTIVE_CHATS, ChatHandler};
use crate::chat_access::{DmRule, Policy, Verdict, check};
use crate::commands::control::{self, Class, classify, receive};
use crate::commands::jobs::Started;
use crate::commands::operator::{self, Submission};
use crate::commands::settings::ChatSettings;
use crate::commands::{Command, Context, Effect, OperatorAction, preferences};
use crate::delivery::Part;
use crate::platforms::{Binding, isolated_secrets};
use crate::supervisor::Work;

const LOG: &str = "hermes-daemon intake";

/// Why an event is not acknowledged. Fixed texts: the cause is in the log.
const ERR_PROFILE: &str = "the profile cannot be read";
const ERR_ACCESS: &str = "the sender could not be judged";
const ERR_ROUTE: &str = "the event could not be given its route";
const ERR_STORE: &str = "the event could not be stored";
const ERR_FULL: &str = "too many messages are waiting in this chat";
const ERR_RESETTING: &str = "the chat is changing to a new session";

/// What the chat is told when a command fails that was already acknowledged.
const COMMAND_FAILED: &str = "⚠️ This command failed. Please send it again.";
const TOO_LARGE: &str = "⚠️ This message is too large. Nothing was run. Please send a shorter one.";
const ALREADY_REQUESTED: &str =
    "⏳ The gateway is already restarting or updating. Nothing more was started.";

/// Steps of one event that the mailbox or the ledger keeps under an id of
/// their own. The event id stands behind the name of the step in I, and
/// before it in an obligation.
const STEP_ACCEPT: &str = "accept";
const STEP_NOTICE: &str = "notice";
const STEP_REPLY: &str = "reply";
const STEP_OPERATOR: &str = "operator";
/// Room an id leaves for the name of a step and the number of a part.
const STEP_ROOM: usize = 64;

/// How often a turn a command asked for is offered to the mailbox. The
/// command has done its part by then and will not do it again.
const SUBMIT_TRIES: usize = 3;

/// First and longest wait before recovery is tried again.
const RECOVER_FIRST: Duration = Duration::from_millis(100);
const RECOVER_LONGEST: Duration = Duration::from_secs(30);
/// Most of a failure's cause that is logged, in characters.
const LOG_MAX_CHARS: usize = 500;

/// Who shares a conversation, as `platforms.<platform>.extra` or the top
/// level of the configuration says, and what holds when neither does.
const GROUP_PER_USER: (&str, bool) = ("group_sessions_per_user", true);
const THREAD_PER_USER: (&str, bool) = ("thread_sessions_per_user", false);

/// Commands that act on what the chat does right now, or only look at it.
/// They never stand in line.
const AT_ONCE: [&str; 11] = [
    "start", "help", "stop", "approve", "deny", "always", "cancel", "pause", "status", "context",
    "agents",
];
/// Commands that may wait for a provider, the network or another process.
const SLOW: [&str; 9] = [
    "model", "goal", "compress", "login", "update", "restart", "sethome", "curator", "diff",
];
/// The command that replaces the session.
const RESET: &str = "new";
/// The command everybody may give, and that does nothing.
const START: &str = "start";

// ------------------------------------------------------------------ places

/// One chat of one profile.
type Chat = (PathBuf, String);

/// Work that is accepted and not done, and that later input of its chat
/// comes after.
struct Held {
    id: u64,
    /// The session is replaced by it.
    resets: bool,
    done: CancellationToken,
}

/// What the chats of this process are in the middle of, beside what
/// [`Live`](super::busy::Live) and the mailbox know. It is one for the
/// process because every clone of a [`ChatHandler`] must see the same; the
/// home of the profile keeps two profiles apart.
#[derive(Default)]
struct Lines {
    held: BTreeMap<Chat, Vec<Held>>,
    /// Chats with a backlog and nobody who runs it.
    stranded: BTreeSet<Chat>,
}

static LINES: Mutex<Lines> = Mutex::new(Lines {
    held: BTreeMap::new(),
    stranded: BTreeSet::new(),
});
static NEXT_PLACE: AtomicU64 = AtomicU64::new(0);

/// Never held across an await; what it guards is whole after a panic.
fn lines() -> MutexGuard<'static, Lines> {
    LINES.lock().unwrap_or_else(PoisonError::into_inner)
}

/// What a chat's line holds at this moment.
#[derive(Default)]
struct Ahead {
    waits: Vec<CancellationToken>,
    resets: bool,
}

impl Ahead {
    fn of(chat: &Chat) -> Self {
        let lines = lines();
        let held = lines.held.get(chat).map_or(&[][..], Vec::as_slice);
        Self {
            waits: held.iter().map(|held| held.done.clone()).collect(),
            resets: held.iter().any(|held| held.resets),
        }
    }

    fn is_empty(&self) -> bool {
        self.waits.is_empty()
    }

    /// Wait until all of it is done, or has died.
    async fn done(&self) {
        for done in &self.waits {
            done.cancelled().await;
        }
    }
}

/// A place in the line of a chat. Dropping it lets the next one go on,
/// however its owner ended.
struct Place {
    chat: Chat,
    id: u64,
}

impl Place {
    /// The last place, and what is before it.
    fn take(chat: Chat, resets: bool) -> (Self, Ahead) {
        let ahead = Ahead::of(&chat);
        let id = NEXT_PLACE.fetch_add(1, Ordering::Relaxed);
        let held = Held {
            id,
            resets,
            done: CancellationToken::new(),
        };
        lines().held.entry(chat.clone()).or_default().push(held);
        (Self { chat, id }, ahead)
    }
}

impl Drop for Place {
    fn drop(&mut self) {
        let mut lines = lines();
        let Some(held) = lines.held.get_mut(&self.chat) else {
            return;
        };
        for held in held.iter().filter(|held| held.id == self.id) {
            held.done.cancel();
        }
        held.retain(|held| held.id != self.id);
        if held.is_empty() {
            lines.held.remove(&self.chat);
        }
    }
}

// ----------------------------------------------------------------- arrival

/// The profile as it is when an event is judged.
struct Profile {
    secrets: ProfileSecrets,
    config: Value,
}

impl Profile {
    /// An unreadable configuration is an error: it may hold the very grant
    /// or refusal the event is judged by.
    async fn read(chats: &ChatHandler) -> Result<Self, String> {
        let (profile, env) = (chats.catalog.profile.clone(), Arc::clone(&chats.env));
        blocking(move || {
            Ok(Self {
                config: crate::serve::read_profile_doc_checked(&profile.home)?,
                secrets: isolated_secrets(&profile, &env),
            })
        })
        .await
    }

    /// The value of a conversation switch. One that is no boolean counts as
    /// not set.
    fn switch(&self, platform: &str, (name, default): (&str, bool)) -> bool {
        let platform = self.config.get("platforms").and_then(|p| p.get(platform));
        platform
            .and_then(|platform| platform.get("extra")?.get(name))
            .or_else(|| self.config.get(name))
            .and_then(Value::as_bool)
            .unwrap_or(default)
    }
}

/// An event of a known chat.
#[derive(Clone)]
struct Arrived {
    chats: Arc<ChatHandler>,
    event: Event,
    /// Canonical route key K.
    k: String,
    /// The account of the binding the event came through.
    account: String,
    /// The route is not the one it arrived on, and may not exist yet.
    moved: bool,
}

impl Arrived {
    /// The chat `event` belongs to. `None` when it does not name one: a
    /// blank or overlong id, a route that contradicts the message, or no
    /// time.
    fn of(chats: Arc<ChatHandler>, profile: &Profile, event: Event) -> Option<Self> {
        let (message, route) = (&event.msg, &event.route);
        let account = chats
            .catalog
            .bindings
            .get(&message.platform)?
            .account
            .clone();
        let named = [
            &message.platform,
            &account,
            &message.chat_id,
            &message.user_id,
            &event.event_id,
        ]
        .iter()
        .all(|id| !id.trim().is_empty() && !id.chars().any(char::is_control));
        if !named || route.chat != message.chat_id || !message.timestamp.is_finite() {
            return None;
        }
        let key = chat_key(
            &chats.catalog.profile.name,
            &event,
            profile.switch(&message.platform, GROUP_PER_USER),
            profile.switch(&message.platform, THREAD_PER_USER),
        );
        let given = |part: &Option<String>| part.clone().filter(|part| !part.is_empty());
        let (thread, scope) = (given(&route.thread), given(&route.scope));
        let k = json!([message.platform, account, key, route.kind, thread, scope]).to_string();
        let arrived = Self {
            chats,
            event,
            k,
            account,
            moved: false,
        };
        let longest = arrived.k.len().max(arrived.id().len()) + STEP_ROOM;
        (longest <= MAX_KEY_BYTES).then_some(arrived)
    }

    /// The same event on the route its adapter plans for it. Its sender must
    /// have been admitted.
    ///
    /// `None` when the plan is unusable: it changes more than the route, or
    /// leaves the chat or the kind of chat the sender was judged for. An
    /// `Err` is a failure that may pass.
    fn planned(self, profile: &Profile) -> Result<Option<Self>, &'static str> {
        let Some(binding) = self.binding() else {
            return Ok(None);
        };
        let mut event = self.event.clone();
        match binding.adapter.plan_route(&mut event) {
            Ok(()) => {}
            Err(error @ AdapterError::Malformed { .. }) => {
                log("ignored an event", &error.to_string());
                return Ok(None);
            }
            Err(error) => {
                log(ERR_ROUTE, &error.to_string());
                return Err(ERR_ROUTE);
            }
        }
        if event == self.event {
            return Ok(Some(self));
        }
        let (from, to) = (&self.event.route, &event.route);
        let judged = from.chat == to.chat && (from.kind == Kind::Dm) == (to.kind == Kind::Dm);
        if !judged || !same_but_route(&self.event, &event) {
            log("ignored an event", "its adapter planned more than a route");
            return Ok(None);
        }
        let planned = Self::of(self.chats, profile, event);
        if planned.is_none() {
            log("ignored an event", "its planned route has no valid key");
        }
        Ok(planned.map(|planned| Self {
            moved: true,
            ..planned
        }))
    }

    /// The binding of the event, once its route can be used. Only a planned
    /// route needs anything for that.
    async fn ready(&self) -> Result<&Binding, String> {
        let binding = self.binding().ok_or("the platform is gone")?;
        if self.moved {
            let mut event = self.event.clone();
            let prepared = binding.adapter.prepare_route(&mut event).await;
            prepared.map_err(|error| error.to_string())?;
            // The text may be enriched, for a model. Where it goes may not.
            event.msg.text.clone_from(&self.event.msg.text);
            if event != self.event {
                return Err("the committed event changed while its route was prepared".to_owned());
            }
        }
        Ok(binding)
    }

    /// Tell the adapter what became of a command or a press.
    fn report(&self, authorized: bool) {
        if let Some(binding) = self.binding() {
            binding.adapter.report_verdict(&self.event, authorized);
        }
    }

    fn binding(&self) -> Option<&Binding> {
        self.chats.catalog.bindings.get(&self.event.msg.platform)
    }

    /// The id I of the event.
    fn id(&self) -> String {
        self.key(&self.event.event_id)
    }

    fn key(&self, event_id: &str) -> String {
        let message = &self.event.msg;
        json!([message.platform, self.account, message.chat_id, event_id]).to_string()
    }

    /// The obligation to say `step` of this event.
    fn obligation(&self, step: &str) -> String {
        let (message, id) = (&self.event.msg, &self.event.event_id);
        json!([message.platform, self.account, message.chat_id, id, step]).to_string()
    }

    fn chat(&self) -> Chat {
        (self.chats.catalog.profile.home.clone(), self.k.clone())
    }

    /// What the access gate says to the event. `dm` is what an unknown
    /// sender of a direct message gets.
    async fn judge(&self, profile: &Profile, dm: DmRule) -> Result<Verdict, String> {
        let Some(binding) = self.binding() else {
            return Ok(Verdict::Ignore);
        };
        let of = &self.chats.catalog.profile;
        let mut policy = Policy::of(binding, of, &profile.secrets, &profile.config);
        policy.dm = dm;
        check(&policy, &self.event, seconds().unsigned_abs()).await
    }

    /// Claim the one right to act on `id`; `false` when it was used before.
    async fn claim(&self, id: String) -> Result<bool, &'static str> {
        let (mailbox, k) = (self.chats.mailbox.clone(), self.k.clone());
        let claimed = blocking(move || {
            let claimed = mailbox.claim_control(&k, &id, seconds());
            claimed.map_err(|error| error.to_string())
        });
        claimed.await.map_err(|error| unstored(&error))
    }

    fn tracked(&self, work: impl Future<Output = ()> + Send + 'static) -> Work {
        tracked(Arc::clone(&self.chats), self.k.clone(), work)
    }

    /// Say `text` as `step` of this event, once. A delivery that fails is
    /// counted: the ledger keeps it, and nothing here sends it again.
    async fn say(&self, step: &str, text: &str) {
        let id = self.obligation(step);
        let out = &self.chats.out;
        let sent = match self.ready().await {
            Ok(binding) => out.reply(&self.event, &id, binding.reply, text).await,
            Err(error) => Err(error),
        };
        if let Err(error) = sent {
            self.undelivered(&error);
        }
    }

    async fn say_document(&self, document: MediaMessage) {
        let id = self.obligation(STEP_REPLY);
        let parts = vec![Part::Document(document)];
        let out = &self.chats.out;
        let sent = match self.ready().await {
            Ok(binding) => {
                out.reply_with_media(&self.event, &id, binding.reply, "", parts)
                    .await
            }
            Err(error) => Err(error),
        };
        if let Err(error) = sent {
            self.undelivered(&error);
        }
    }

    /// Tell the chat what will happen, and only then have the host do it.
    async fn hand_over(&self, action: OperatorAction) {
        let chats = &self.chats;
        let running = ACTIVE_CHATS.saturating_sub(chats.permits.available_permits());
        let notice = Part::Text(operator::notice(action, running));
        let (id, platform) = (self.obligation(STEP_OPERATOR), &self.event.msg.platform);
        let route = &self.event.route;
        let told = match self.ready().await {
            Ok(_) => chats.out.send(platform, route, &id, None, notice).await,
            Err(error) => Err(error),
        };
        if let Err(error) = told {
            self.undelivered(&error);
            return;
        }
        let (mailbox, host) = (chats.mailbox.clone(), chats.actions.clone());
        let submitted =
            blocking(move || operator::submit_acknowledged(&mailbox, &id, action, &host));
        match submitted.await {
            Ok(Submission::Submitted) => {}
            Ok(Submission::AlreadyRequested) => self.say(STEP_REPLY, ALREADY_REQUESTED).await,
            Ok(Submission::Unacknowledged) => self.undelivered("the notice has no receipt"),
            Err(error) => {
                log("an action was not handed to the host", &error);
                self.say(STEP_REPLY, COMMAND_FAILED).await;
            }
        }
    }

    fn undelivered(&self, error: &str) {
        log("a reply was not delivered", error);
        self.chats.state.note_handler_failure();
    }
}

// ------------------------------------------------------------------- scene

/// What a command sees: its event, and the chat at this moment.
struct Scene {
    at: Arrived,
    profile: Profile,
    sid: String,
    generation: u64,
    busy: bool,
    operator: bool,
    now: i64,
}

impl Scene {
    /// The chat of `at`, which was admitted under `profile`. Gives a chat
    /// that is new its session.
    async fn look(at: Arrived, profile: Profile) -> Result<Self, String> {
        let (mailbox, k) = (at.chats.mailbox.clone(), at.k.clone());
        let sid = blocking(move || {
            let sid = mailbox
                .route(&k, false)
                .map_err(|error| error.to_string())?;
            Ok(sid.as_str().to_owned())
        });
        let sid = sid.await?;
        let view = at.chats.live.view(&at.k).await;
        Ok(Self {
            operator: preferences::is_operator(&profile.config, &at.event),
            sid,
            generation: view.as_ref().map_or(0, |view| view.generation),
            busy: view.is_some(),
            now: seconds(),
            at,
            profile,
        })
    }

    /// The chat of `at` as it is after a wait. `None` when the sender was
    /// admitted then and no longer is.
    async fn again(at: &Arrived) -> Result<Option<Self>, String> {
        let profile = Profile::read(&at.chats).await?;
        if at.judge(&profile, DmRule::Ignore).await? != Verdict::Allow {
            return Ok(None);
        }
        Self::look(at.clone(), profile).await.map(Some)
    }

    fn context(&self) -> Context<'_> {
        let chats = &self.at.chats;
        Context {
            profile: &chats.catalog.profile,
            secrets: &self.profile.secrets,
            config: &self.profile.config,
            event: &self.at.event,
            key: &self.at.k,
            sid: &self.sid,
            generation: self.generation,
            mailbox: &chats.mailbox,
            state: &chats.state,
            registry: &chats.catalog.registry,
            live: &chats.live,
            requests: &chats.requests,
            account: &self.at.account,
            now: self.now,
            busy: self.busy,
            operator: self.operator,
            confirmed: false,
        }
    }

    /// The command this sender was asked to confirm here, left waiting.
    fn asked(&self) -> Option<Command> {
        let at = Snapshot {
            k: self.at.k.clone(),
            sid: self.sid.clone(),
            generation: self.generation,
            actor: self.at.event.msg.user_id.clone(),
        };
        let found = Mutex::new(None);
        self.at
            .chats
            .requests
            .take_slash(&at, self.now, false, |command| {
                *found.lock().unwrap_or_else(PoisonError::into_inner) = Some(command.clone());
                // Nothing is taken.
                false
            });
        found.into_inner().unwrap_or_else(PoisonError::into_inner)
    }

    /// Whether the sender may do what the event asks for, as [`receive`] is
    /// going to judge it. To be asked before that: an answer spends the
    /// confirmation it is judged by.
    fn permitted(&self, class: &Class) -> bool {
        let may =
            |cmd: &Command| preferences::access(&self.profile.config, &self.at.event, cmd).is_ok();
        // An answer to a tool approval; see `control::answer_refusal`.
        let may_answer = |name: &str, args: &str| {
            may(&Command {
                name: name.to_owned(),
                args: args.to_owned(),
            })
        };
        match class {
            Class::Button => {
                let pressed = self.at.event.callback.as_ref();
                pressed
                    .and_then(|(_, data)| decode_callback(data))
                    .is_some_and(|(choice, _)| match choice {
                        Choice::Deny => may_answer("deny", choice.token()),
                        _ => may_answer("approve", choice.token()),
                    })
            }
            Class::Command(cmd) if answers(&cmd.name) => {
                let drops = matches!(cmd.name.as_str(), "deny" | "cancel");
                match self.asked() {
                    Some(_) if drops => true,
                    Some(asked) => may(&asked),
                    None => may_answer(if drops { "deny" } else { "approve" }, &cmd.args),
                }
            }
            // Sent by the platform itself when a chat is opened.
            Class::Command(cmd) => cmd.name == START || may(cmd),
            Class::Answer(_) | Class::Message => true,
        }
    }

    /// Carry the event out, unless it is a message.
    async fn act(&self) -> Result<Option<Next>, Refusal> {
        match receive(&self.context()).await {
            Ok(Some(effect)) => apply_effect(self, effect).await.map(Some),
            Ok(None) => Ok(None),
            Err(error) => Err(Refusal::Store(error)),
        }
    }

    /// [`Self::act`] for an event that was accepted before. A press gets its
    /// verdict here, unless it gets as far as `Requests::press`, which
    /// reports what it did.
    async fn act_accepted(&self) -> Result<Option<Next>, Refusal> {
        let class = classify(&self.at.event);
        if class != Class::Button {
            return self.act().await;
        }
        let permitted = self.permitted(&class);
        if !permitted {
            self.at.report(false);
        }
        let acted = self.act().await;
        if permitted && acted.is_err() {
            self.at.report(false);
        }
        acted
    }

    async fn tell(&self, say: Say) {
        match say {
            Say::Text(text) => self.at.say(STEP_REPLY, &text).await,
            Say::Document(document) => self.at.say_document(document).await,
            Say::Operator(action) => self.at.hand_over(action).await,
        }
    }

    async fn run(&self, run: Run) {
        let (chats, k) = (&self.at.chats, &self.at.k);
        match run {
            Run::Turn(lease) => Arc::clone(chats).work(lease).await,
            Run::Child { prompt, fork } => {
                match chats.start_child(&self.context(), &prompt, fork).await {
                    Ok(Started::Running(job)) => {
                        self.at.say(STEP_REPLY, &job.notice).await;
                        Arc::clone(chats).run_child(k.clone(), job).await;
                    }
                    Ok(Started::Refused(reason)) => self.at.say(STEP_REPLY, &reason).await,
                    Err(error) => {
                        log("a child was not started", &error);
                        self.at.say(STEP_REPLY, COMMAND_FAILED).await;
                    }
                }
            }
        }
    }

    /// Say what there is to say, then run what there is to run.
    async fn finish(&self, next: Next) {
        if let Some(say) = next.say {
            self.tell(say).await;
        }
        if let Some(run) = next.run {
            self.run(run).await;
        }
    }
}

// ------------------------------------------------------------------ effect

/// What is left to do for an effect. All of it may wait for the platform or
/// a provider.
#[derive(Default)]
struct Next {
    say: Option<Say>,
    run: Option<Run>,
}

impl Next {
    fn is_nothing(&self) -> bool {
        self.say.is_none() && self.run.is_none()
    }
}

enum Say {
    Text(String),
    Document(MediaMessage),
    /// The notice of a host action, and then the action.
    Operator(OperatorAction),
}

enum Run {
    /// The chat's worker, which this event now owns.
    Turn(Lease),
    /// A child beside it.
    Child { prompt: String, fork: bool },
}

/// Why an effect could not be applied. Nothing was stored.
enum Refusal {
    /// The chat's queue is full; what to tell the sender.
    Full(String),
    /// The cause, for the log.
    Store(String),
}

/// Put `effect` where it belongs: a turn into the mailbox, at most once, and
/// the rest into what is returned. Nothing is sent and nothing is run here.
async fn apply_effect(scene: &Scene, effect: Effect) -> Result<Next, Refusal> {
    let say = |say| {
        Ok(Next {
            say: Some(say),
            run: None,
        })
    };
    match effect {
        Effect::Silence => Ok(Next::default()),
        Effect::Reply(text) | Effect::Confirm(text) => say(Say::Text(text)),
        Effect::Document(document) => say(Say::Document(document)),
        Effect::Operator(action) => say(Say::Operator(action)),
        Effect::Child { prompt, fork } => Ok(Next {
            say: None,
            run: Some(Run::Child { prompt, fork }),
        }),
        Effect::Turn { .. } | Effect::Queue { .. } | Effect::Steer { .. } => {
            submit(scene, &effect).await
        }
    }
}

async fn submit(scene: &Scene, effect: &Effect) -> Result<Next, Refusal> {
    let cx = scene.context();
    let mut tried = 1;
    let submitted = loop {
        match control::submit(&cx, effect).await {
            Ok(submitted) => break submitted,
            Err(error) if tried < SUBMIT_TRIES => {
                log("a turn was not stored; trying again", &error);
                tried += 1;
            }
            Err(error) => return Err(Refusal::Store(error)),
        }
    };
    let Some(submitted) = submitted else {
        return Err(Refusal::Store("the effect starts no turn".to_owned()));
    };
    if submitted.admitted.action == Action::Full {
        let notice = submitted.notice.unwrap_or_else(|| ERR_FULL.to_owned());
        return Err(Refusal::Full(notice));
    }
    Ok(Next {
        say: submitted.notice.map(Say::Text),
        run: submitted.admitted.lease.map(Run::Turn),
    })
}

// ------------------------------------------------------------------ accept

/// Take in one event; see the module. Never waits for the network.
pub async fn accept_event(
    chats: Arc<ChatHandler>,
    event: Event,
) -> Result<Option<Work>, &'static str> {
    let Some(binding) = chats.catalog.bindings.get(&event.msg.platform) else {
        log(
            "ignored an event",
            "its platform is not bound to this profile",
        );
        return Ok(None);
    };
    let dm = binding.dm;
    let profile = Profile::read(&chats).await.map_err(|error| {
        log(ERR_PROFILE, &error);
        ERR_PROFILE
    })?;
    let Some(at) = Arrived::of(chats, &profile, event) else {
        // It would be no better the next time it is delivered.
        log(
            "ignored an event",
            "it has no valid chat, sender, id or time",
        );
        return Ok(None);
    };
    let verdict = at.judge(&profile, dm).await.map_err(|error| {
        log(ERR_ACCESS, &error);
        ERR_ACCESS
    })?;
    let class = classify(&at.event);
    if verdict != Verdict::Allow && matches!(class, Class::Button | Class::Command(_)) {
        at.report(false);
    }
    match verdict {
        Verdict::Allow => {}
        Verdict::Notice(text) if at.event.route.kind == Kind::Dm => {
            return tell_once(at, text).await;
        }
        Verdict::Notice(_) | Verdict::Ignore => return Ok(None),
    }
    let Some(at) = at.planned(&profile)? else {
        return Ok(None);
    };

    if class == Class::Message {
        return message(at, &profile).await;
    }
    let scene = Scene::look(at, profile)
        .await
        .map_err(|error| unstored(&error))?;
    // A press has no verdict before it was tried.
    let command = matches!(class, Class::Command(_)).then(|| scene.permitted(&class));
    let way = Way::of(&class, &scene);
    if way != Way::Now {
        return put_off(scene.at, way, command).await;
    }
    match scene.act().await {
        Ok(Some(next)) => {
            if let Some(permitted) = command {
                if next.is_nothing() {
                    // A command without any effect has claimed nothing yet.
                    scene.at.claim(scene.at.id()).await?;
                }
                scene.at.report(permitted);
            }
            if next.is_nothing() {
                return Ok(None);
            }
            let at = scene.at.clone();
            Ok(Some(at.tracked(async move { scene.finish(next).await })))
        }
        // A word that answers no question.
        Ok(None) => message(scene.at, &scene.profile).await,
        Err(Refusal::Full(_)) => Err(full(&scene.at)),
        Err(Refusal::Store(error)) => Err(unstored(&error)),
    }
}

/// Say `text` instead of doing what the event asks for. Only its id is kept.
async fn tell_once(at: Arrived, text: String) -> Result<Option<Work>, &'static str> {
    if !at.claim(at.id()).await? {
        return Ok(None);
    }
    Ok(Some(Box::pin(async move {
        at.say(STEP_NOTICE, &text).await;
    })))
}

/// When something other than a message is carried out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Way {
    /// Before the event is acknowledged.
    Now,
    /// In work of its own that nothing waits for.
    Beside,
    /// At once, in work that later input of the chat comes after.
    First { resets: bool },
    /// In work that comes after everything before it in the chat.
    InLine,
}

impl Way {
    fn of(class: &Class, scene: &Scene) -> Self {
        let name = match class {
            // The platform is told at the button itself.
            Class::Button => return Self::Beside,
            Class::Command(Command { name, .. }) if name == RESET => {
                return Self::First { resets: true };
            }
            Class::Command(Command { name, .. }) => Some(name.as_str()),
            Class::Answer(_) | Class::Message => None,
        };
        if name.is_none_or(answers)
            && let Some(asked) = scene.asked()
        {
            // It may carry out the command that waits, whatever that takes.
            let resets = asked.name == RESET;
            return Self::First { resets };
        }
        match name {
            Some(name) if AT_ONCE.contains(&name) => Self::Now,
            Some(name) if SLOW.contains(&name) => Self::InLine,
            Some(_) if !Ahead::of(&scene.at.chat()).is_empty() => Self::InLine,
            _ => Self::Now,
        }
    }
}

/// Accept the event of `at` now and carry it out in the returned work.
/// `command` is whether its sender may give it, if it is a command.
async fn put_off(
    at: Arrived,
    way: Way,
    command: Option<bool>,
) -> Result<Option<Work>, &'static str> {
    let step = format!("{STEP_ACCEPT}:{}", at.event.event_id);
    let new = at.claim(at.key(&step)).await?;
    if let Some(permitted) = command {
        at.report(permitted);
    }
    if !new {
        // A press that is delivered again has no verdict of its own: the
        // first one stands, or is still to come.
        return Ok(None);
    }
    let (place, ahead) = match way {
        Way::Now | Way::Beside => (None, Ahead::default()),
        Way::First { resets } => (Some(Place::take(at.chat(), resets).0), Ahead::default()),
        Way::InLine => {
            let (place, ahead) = Place::take(at.chat(), false);
            (Some(place), ahead)
        }
    };
    let work = carry_out(at.clone(), place, ahead);
    Ok(Some(at.tracked(work)))
}

/// Carry out an event that was accepted before. It cannot be delivered
/// again, so the sender is told when it fails.
async fn carry_out(at: Arrived, place: Option<Place>, ahead: Ahead) {
    ahead.done().await;
    let unpressed = || {
        if at.event.callback.is_some() {
            at.report(false);
        }
    };
    let scene = match Scene::again(&at).await {
        Ok(Some(scene)) => scene,
        Ok(None) => {
            log("a command was refused", "its sender is no longer admitted");
            unpressed();
            return;
        }
        Err(error) => {
            log("a command failed", &error);
            unpressed();
            at.say(STEP_REPLY, COMMAND_FAILED).await;
            return;
        }
    };
    let run = match scene.act_accepted().await {
        Ok(Some(Next { say, run })) => {
            if let Some(say) = say {
                scene.tell(say).await;
            }
            run
        }
        Ok(None) => {
            drop(place);
            match message(scene.at, &scene.profile).await {
                Ok(Some(work)) => work.await,
                Ok(None) => {}
                Err(_logged) => at.say(STEP_REPLY, COMMAND_FAILED).await,
            }
            return;
        }
        Err(Refusal::Full(notice)) => {
            at.say(STEP_REPLY, &notice).await;
            None
        }
        Err(Refusal::Store(error)) => {
            log("a command failed", &error);
            at.say(STEP_REPLY, COMMAND_FAILED).await;
            None
        }
    };
    drop(place);
    // The command may have held the chat while messages arrived, or left a
    // backlog nobody runs.
    let backlog = Arc::clone(&at.chats).drive(at.k.clone());
    match run {
        Some(run) => {
            tokio::join!(scene.run(run), backlog);
        }
        None => backlog.await,
    }
}

/// Take in a message for the model.
async fn message(at: Arrived, profile: &Profile) -> Result<Option<Work>, &'static str> {
    if at.event.msg.text.trim().is_empty() && at.event.files.is_empty() {
        return Ok(None);
    }
    let settings = {
        let (mailbox, k) = (at.chats.mailbox.clone(), at.k.clone());
        let read = blocking(move || mailbox.settings(&k).map_err(|error| error.to_string()));
        read.await.map_err(|error| unstored(&error))?
    };
    let settings = ChatSettings::parse(&settings).unwrap_or_else(|error| {
        log("the settings of a chat are ignored", &error);
        ChatSettings::default()
    });
    if settings.ignores(&at.event.msg.text, seconds()) {
        return Ok(None);
    }
    let queued = Queued {
        event: at.event.clone(),
        model: None,
        parent: None,
        fork: false,
    };
    let Ok(body) = serde_json::to_vec(&queued) else {
        log("ignored an event", "it cannot be stored");
        return Ok(None);
    };
    if body.len() > MAX_BODY_BYTES {
        return tell_once(at, TOO_LARGE.to_owned()).await;
    }
    let ahead = Ahead::of(&at.chat());
    if ahead.resets {
        // It would be stopped with the old session, or land in it.
        return Err(ERR_RESETTING);
    }
    if at.chats.live.view(&at.k).await.is_none() {
        let home = at.chats.catalog.profile.home.clone();
        let paused =
            blocking(move || Ok(estop_is_engaged(&home).then(|| estop_paused_notice(&home))));
        if let Some(notice) = paused.await.map_err(|error| unstored(&error))? {
            return tell_once(at, notice).await;
        }
        if !ahead.is_empty() {
            return behind(at, body, ahead).await;
        }
    }
    let arrival = Arrival {
        k: at.k.clone(),
        id: at.id(),
        mode: settings.busy_mode(&profile.config),
        queued,
        now: now(),
    };
    let admitted = at.chats.live.accept(&at.chats.mailbox, arrival).await;
    let admitted = admitted.map_err(|error| unstored(&error))?;
    match admitted.action {
        Action::Full => Err(full(&at)),
        // Without a lease somebody else owns the chat and will run it.
        _ => Ok(admitted.lease.map(|lease| {
            let chats = Arc::clone(&at.chats);
            at.tracked(chats.work(lease))
        })),
    }
}

/// Store a message for an idle chat that has work before it, and start the
/// chat after that.
async fn behind(at: Arrived, body: Vec<u8>, ahead: Ahead) -> Result<Option<Work>, &'static str> {
    let (mailbox, k, id) = (at.chats.mailbox.clone(), at.k.clone(), at.id());
    let claim = blocking(move || {
        let claim = mailbox.enqueue(&k, &id, &body, seconds());
        claim.map_err(|error| error.to_string())
    });
    match claim.await.map_err(|error| unstored(&error))? {
        Claim::Duplicate => Ok(None),
        Claim::Full => Err(full(&at)),
        Claim::New(_) => {
            let (chats, k) = (Arc::clone(&at.chats), at.k.clone());
            Ok(Some(at.tracked(async move {
                ahead.done().await;
                chats.drive(k).await;
            })))
        }
    }
}

/// Refuse an event whose chat is full. The backlog may have nobody who runs
/// it, and would then stay full; [`owed`] sees to that.
fn full(at: &Arrived) -> &'static str {
    lines().stranded.insert(at.chat());
    ERR_FULL
}

fn unstored(error: &str) -> &'static str {
    log(ERR_STORE, error);
    ERR_STORE
}

// ---------------------------------------------------------- owed and lost

/// Work for the chats of this profile that were refused a message because
/// they are full. It ends at once where somebody already runs the chat.
pub fn owed(chats: &Arc<ChatHandler>) -> Vec<Work> {
    let home = &chats.catalog.profile.home;
    let stranded: Vec<Chat> = lines()
        .stranded
        .extract_if(.., |(of, _)| of == home)
        .collect();
    stranded
        .into_iter()
        .map(|(_, k)| driven(chats, k))
        .collect()
}

fn driven(chats: &Arc<ChatHandler>, k: String) -> Work {
    let work = Arc::clone(chats).drive(k.clone());
    tracked(Arc::clone(chats), k, work)
}

/// Settle what the process before this one left in the mailbox, and return
/// the work for every chat in which messages wait.
///
/// What was running is uncertain and never run again. A waiting message is
/// judged by the worker when its turn comes, as every stored message is:
/// its place, its account and its sender. A chat of another account than
/// the platform has now is uncertain as a whole; it is not for this bot to
/// answer, and the key stays what it was. A chat of a platform that is
/// switched off keeps waiting.
pub async fn recover(chats: Arc<ChatHandler>) -> Vec<Work> {
    let mut shutdown = chats.shutdown.clone();
    let mut wait = RECOVER_FIRST;
    let waiting = loop {
        if *shutdown.borrow() {
            return Vec::new();
        }
        let mailbox = chats.mailbox.clone();
        match blocking(move || mailbox.recover().map_err(|error| error.to_string())).await {
            Ok(waiting) => break waiting,
            Err(error) => log("could not recover the mailbox; trying again", &error),
        }
        tokio::select! {
            () = tokio::time::sleep(wait) => {}
            // The flag is looked at above. Without a sender the wait is
            // over a little early.
            _ = shutdown.wait_for(|closing| *closing) => {}
        }
        wait = (wait * 4).min(RECOVER_LONGEST);
    };
    let mut work = Vec::new();
    for k in waiting {
        let parts: Vec<Value> = serde_json::from_str(&k).unwrap_or_default();
        let part = |index: usize| parts.get(index).and_then(Value::as_str);
        let binding = part(0).and_then(|platform| chats.catalog.bindings.get(platform));
        match binding {
            None => log("messages keep waiting", "their platform is not enabled"),
            Some(binding) if part(1) == Some(binding.account.as_str()) => {
                work.push(driven(&chats, k));
            }
            Some(_) => {
                let mailbox = chats.mailbox.clone();
                match blocking(move || set_aside(&mailbox, &k)).await {
                    Ok(count) => {
                        let cause = format!("{count} messages are for an account no longer bound");
                        log("marked uncertain", &cause);
                    }
                    Err(error) => {
                        // Nothing runs them: no worker fits their account.
                        log("messages of an old account keep waiting", &error);
                        chats.state.note_handler_failure();
                    }
                }
            }
        }
    }
    work
}

/// Mark everything that waits in `k` as uncertain, and return how much.
fn set_aside(mailbox: &hermes_store::messaging::Mailbox, k: &str) -> Result<usize, String> {
    let mut count = 0;
    while let Some((seq, _)) = mailbox.take(k).map_err(|error| error.to_string())? {
        let finished = mailbox.finish(seq, "uncertain");
        finished.map_err(|error| error.to_string())?;
        count += 1;
    }
    Ok(count)
}

/// `work` for chat `k`, with what its panic would leave undone: nobody may
/// wait for an approval of a turn that is gone, and the turn must be settled
/// as uncertain before anything else runs in the chat. The panic itself goes
/// on to the supervisor, which counts it.
fn tracked(
    chats: Arc<ChatHandler>,
    k: String,
    work: impl Future<Output = ()> + Send + 'static,
) -> Work {
    Box::pin(async move {
        // The lease is gone with the work when this is bound.
        let ended = AssertUnwindSafe(work).catch_unwind().await;
        let Err(mut panic) = ended else {
            return;
        };
        log("work panicked", "its turn, if it ran one, is uncertain");
        // Every further panic costs one waiting message.
        for _ in 0..=MAILBOX_CAPACITY {
            if chats.live.view(&k).await.is_some() {
                break;
            }
            chats.requests.stop(&k);
            let next = Arc::clone(&chats).drive(k.clone());
            match AssertUnwindSafe(next).catch_unwind().await {
                Ok(()) => break,
                Err(again) => panic = again,
            }
        }
        std::panic::resume_unwind(panic);
    })
}

// ----------------------------------------------------------------- helpers

/// Whether two events differ in nothing but their routes.
fn same_but_route(one: &Event, other: &Event) -> bool {
    let placed = Event {
        route: other.route.clone(),
        ..one.clone()
    };
    placed == *other
}

/// Whether the command `name` answers a question.
fn answers(name: &str) -> bool {
    matches!(name, "approve" | "deny") || crate::commands::RESERVED.contains(&name)
}

/// Run `step`, which reads files or a database, off the reactor.
async fn blocking<T: Send + 'static>(
    step: impl FnOnce() -> Result<T, String> + Send + 'static,
) -> Result<T, String> {
    tokio::task::spawn_blocking(step)
        .await
        .map_err(|_| "a blocking step failed".to_owned())?
}

/// Log `cause` on one line and without credentials. A provider's error can
/// repeat a request.
fn log(what: &str, cause: &str) {
    let cause = RegexSecretScanner::new().redact_text(cause);
    let words: Vec<&str> = cause.split_whitespace().collect();
    let cause: String = words
        .join(" ")
        .chars()
        .filter(|c| !c.is_control())
        .take(LOG_MAX_CHARS)
        .collect();
    eprintln!("{LOG}: {what}: {cause}");
}

/// Current time, UTC seconds.
fn now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |elapsed| elapsed.as_secs_f64())
}

fn seconds() -> i64 {
    now() as i64
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, HashSet, VecDeque};
    use std::path::Path;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicUsize};
    use std::time::Duration;

    use async_trait::async_trait;
    use axum::extract::State;
    use axum::http::header;
    use axum::response::IntoResponse;
    use hermes_agent::turn_factory::ProcessEnvSnapshot;
    use hermes_gateway::admission::PlatformAdmission;
    use hermes_gateway::messaging::Choice;
    use hermes_gateway::{
        AdapterCapabilities, AdapterError, AdapterRegistry, ChatInfo, Download, FileKind,
        InboundMessage, Limits, OutboundMessage, PlatformAdapter, ReceiptId, RemoteFile, Route,
    };
    use hermes_store::messaging::Mailbox;
    use serde_json::json;
    use tokio::sync::Notify;

    #[cfg(unix)]
    use super::super::approvals::EXPIRED_BUTTON_TEXT;
    use super::*;
    use crate::chat_access::{DmRule, ReplyMode};
    use crate::commands::OperatorAction;
    use crate::cron_ticker::ProfileInfo;
    use crate::platforms::{Binding, Catalog};
    use crate::state::RuntimeState;
    use crate::{InboundHandler as _, Supervisor, SupervisorConfig};

    const PLATFORM: &str = "telegram";
    const ACCOUNT: &str = "main";
    const USER: &str = "71";
    /// Admitted by the profile's `.env` only, so that it can be taken back.
    const GUEST: &str = "72";
    const STRANGER: &str = "99";
    /// Longest a test waits for something that must happen.
    const PATIENCE: Duration = Duration::from_secs(60);

    // ---------------------------------------------------- scripted model

    /// What the model answers to one request.
    enum Step {
        Say(&'static str),
        #[cfg_attr(not(unix), allow(dead_code))]
        Call(&'static str, Value),
        /// Announce the request and answer once released.
        Hold(&'static str),
    }

    #[derive(Default)]
    struct Model {
        script: Mutex<VecDeque<Step>>,
        /// The last user text of each request.
        seen: Mutex<Vec<String>>,
        asked: Notify,
        release: Notify,
    }

    async fn answer(State(model): State<Arc<Model>>, body: String) -> axum::response::Response {
        let request: Value = serde_json::from_str(&body).unwrap();
        let rows = request["messages"].as_array().unwrap();
        let asked = rows.iter().rfind(|row| row["role"] == "user").unwrap();
        let asked = asked["content"].as_str().unwrap_or_default().to_owned();
        model.seen.lock().unwrap().push(asked);
        let step = model.script.lock().unwrap().pop_front();
        let (mut message, reason) = match step {
            Some(Step::Say(text)) => (json!({"content": text}), "stop"),
            Some(Step::Call(name, args)) => {
                let function = json!({"name": name, "arguments": args.to_string()});
                let call =
                    json!({"index": 0, "id": "c1", "type": "function", "function": function});
                (json!({"tool_calls": [call]}), "tool_calls")
            }
            Some(Step::Hold(text)) => {
                model.asked.notify_one();
                model.release.notified().await;
                (json!({"content": text}), "stop")
            }
            None => (json!({"content": "unscripted"}), "stop"),
        };
        if request["stream"] != true {
            message["role"] = json!("assistant");
            let body = json!({"choices": [{"message": message, "finish_reason": reason}]});
            return axum::Json(body).into_response();
        }
        let delta = json!({"choices": [{"delta": message}]});
        let finish = json!({"choices": [{"delta": {}, "finish_reason": reason}]});
        let body = format!("data: {delta}\n\ndata: {finish}\n\ndata: [DONE]\n\n");
        ([(header::CONTENT_TYPE, "text/event-stream")], body).into_response()
    }

    impl Model {
        async fn serve(script: Vec<Step>) -> (Arc<Self>, String) {
            let model = Arc::new(Self {
                script: Mutex::new(script.into()),
                ..Self::default()
            });
            let app = axum::Router::new()
                .fallback(answer)
                .with_state(Arc::clone(&model));
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let base = format!("http://{}/v1", listener.local_addr().unwrap());
            tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            (model, base)
        }

        fn seen(&self) -> Vec<String> {
            self.seen.lock().unwrap().clone()
        }
    }

    // ----------------------------------------------------------- adapter

    type Plan = Box<dyn Fn(usize, &mut Event) -> Result<(), AdapterError> + Send + Sync>;

    /// A prompt with controls, as the platform shows it.
    #[cfg_attr(not(unix), allow(dead_code))]
    #[derive(Clone)]
    struct Card {
        route: Route,
        choices: Vec<Choice>,
        receipt: String,
    }

    #[derive(Default)]
    struct Wire {
        sent: Mutex<Vec<(String, String)>>,
        /// The thread each message was sent to.
        threads: Mutex<Vec<Option<String>>>,
        /// What planning a route does, given how many were planned.
        plan: Mutex<Option<Plan>>,
        /// The events whose route was planned, and prepared.
        planned: Mutex<Vec<String>>,
        prepared: Mutex<Vec<String>>,
        /// What preparing a route does.
        prepare: Mutex<Option<Plan>>,
        /// Every verdict, and how many events were claimed at that moment.
        verdicts: Mutex<Vec<(String, bool, usize)>>,
        mailbox: Mutex<Option<Mailbox>>,
        /// Prompts are shown with controls.
        native: AtomicBool,
        cards: Mutex<Vec<Card>>,
        /// `(query, text)` of every answered press.
        answers: Mutex<Vec<(String, String)>>,
        /// Names the bot in every receipt.
        bot: String,
        /// Downloads that were asked for.
        downloads: AtomicUsize,
        /// Every send is refused.
        refuse: AtomicBool,
        /// The next worker of this adapter panics.
        explode: AtomicBool,
        /// Looking a chat up announces itself here and waits.
        looked: Notify,
        found: Notify,
    }

    #[async_trait]
    impl PlatformAdapter for Wire {
        fn platform(&self) -> &str {
            PLATFORM
        }
        async fn send(&self, msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
            if self.refuse.load(Ordering::SeqCst) {
                return Err(AdapterError::unsupported(PLATFORM, "send"));
            }
            let mut sent = self.sent.lock().unwrap();
            sent.push((msg.chat_id.clone(), msg.text.clone()));
            Ok(format!("{}-{}", self.bot, sent.len()))
        }
        async fn send_to(
            &self,
            route: &Route,
            msg: &OutboundMessage,
        ) -> Result<ReceiptId, AdapterError> {
            self.threads.lock().unwrap().push(route.thread.clone());
            self.send(msg).await
        }
        fn plan_route(&self, event: &mut Event) -> Result<(), AdapterError> {
            let mut planned = self.planned.lock().unwrap();
            planned.push(event.event_id.clone());
            let plan = self.plan.lock().unwrap();
            plan.as_ref()
                .map_or(Ok(()), |plan| plan(planned.len(), event))
        }
        async fn prepare_route(&self, event: &mut Event) -> Result<(), AdapterError> {
            let mut prepared = self.prepared.lock().unwrap();
            prepared.push(event.event_id.clone());
            let prepare = self.prepare.lock().unwrap();
            prepare
                .as_ref()
                .map_or(Ok(()), |prepare| prepare(prepared.len(), event))
        }
        fn report_verdict(&self, event: &Event, authorized: bool) {
            let mailbox = self.mailbox.lock().unwrap();
            let claimed = mailbox.as_ref().map_or(0, |mailbox| rows(mailbox).len());
            let verdict = (event.event_id.clone(), authorized, claimed);
            self.verdicts.lock().unwrap().push(verdict);
        }
        async fn send_choices(
            &self,
            route: &Route,
            _text: &str,
            choices: &[Choice],
        ) -> Result<ReceiptId, AdapterError> {
            if !self.native.load(Ordering::SeqCst) {
                return Err(AdapterError::unsupported(PLATFORM, "send_choices"));
            }
            let mut cards = self.cards.lock().unwrap();
            let receipt = format!("card-{}", cards.len() + 1);
            cards.push(Card {
                route: route.clone(),
                choices: choices.to_vec(),
                receipt: receipt.clone(),
            });
            Ok(receipt)
        }
        async fn answer_callback(&self, query: &str, text: &str) -> Result<(), AdapterError> {
            let answer = (query.to_owned(), text.to_owned());
            self.answers.lock().unwrap().push(answer);
            Ok(())
        }
        /// The platform stays open and says nothing.
        async fn next_inbound(&self) -> Option<InboundMessage> {
            std::future::pending().await
        }
        fn capabilities(&self) -> AdapterCapabilities {
            AdapterCapabilities {
                chat_info: true,
                ..AdapterCapabilities::text_only()
            }
        }
        fn limits(&self) -> Limits {
            assert!(!self.explode.swap(false, Ordering::SeqCst), "boom");
            Limits::default()
        }
        async fn get_chat_info(&self, chat: &str) -> Result<ChatInfo, AdapterError> {
            self.looked.notify_one();
            self.found.notified().await;
            Ok(ChatInfo {
                name: format!("Chat {chat}"),
                chat_type: "dm".to_owned(),
                username: None,
            })
        }
        async fn download(&self, _: &RemoteFile, _: usize) -> Result<Download, AdapterError> {
            self.downloads.fetch_add(1, Ordering::SeqCst);
            Err(AdapterError::unsupported(PLATFORM, "download"))
        }
    }

    impl Wire {
        fn plans(
            &self,
            plan: impl Fn(usize, &mut Event) -> Result<(), AdapterError> + Send + Sync + 'static,
        ) {
            *self.plan.lock().unwrap() = Some(Box::new(plan));
        }

        /// Every event gets a thread of its own, even the same one twice.
        fn plans_threads(&self) {
            self.plans(|count, event| {
                event.route.kind = Kind::Thread;
                event.route.thread = Some(format!("t{count}"));
                Ok(())
            });
        }

        fn verdicts(&self) -> Vec<(String, bool)> {
            let verdicts = self.verdicts.lock().unwrap();
            verdicts
                .iter()
                .map(|(id, ok, _)| (id.clone(), *ok))
                .collect()
        }
    }

    /// The states of all events the mailbox knows.
    fn rows(mailbox: &Mailbox) -> Vec<String> {
        (1..).map_while(|seq| mailbox.state(seq).unwrap()).collect()
    }

    // --------------------------------------------------------------- rig

    /// A profile folder with a scripted model, which handlers can be opened
    /// on one after the other, as a restart does.
    struct Rig {
        home: tempfile::TempDir,
        name: &'static str,
        account: &'static str,
        wire: Arc<Wire>,
        model: Arc<Model>,
        base: String,
        chats: Arc<ChatHandler>,
        _stop: crate::ShutdownSender,
        host: tokio::sync::mpsc::Receiver<OperatorAction>,
    }

    fn open(
        home: &Path,
        name: &str,
        account: &str,
        wire: &Arc<Wire>,
    ) -> (
        Arc<ChatHandler>,
        crate::ShutdownSender,
        tokio::sync::mpsc::Receiver<OperatorAction>,
    ) {
        let mut registry = AdapterRegistry::new();
        registry.register_shared(wire.clone()).unwrap();
        let binding = Binding {
            adapter: wire.clone(),
            account: account.to_owned(),
            webhook: None,
            admission: PlatformAdmission::allow_users([USER]),
            home: None,
            require_mention: false,
            group_users: HashSet::new(),
            dm: DmRule::Pair,
            reply: ReplyMode::Off,
        };
        let catalog = Catalog {
            profile: ProfileInfo {
                name: name.to_owned(),
                home: home.to_path_buf(),
                root: home.to_path_buf(),
                python_root: None,
            },
            registry: Arc::new(registry),
            bindings: BTreeMap::from([(PLATFORM.to_owned(), binding)]),
        };
        let env = ProcessEnvSnapshot::from_vars(std::iter::empty::<(&str, &str)>());
        let state = RuntimeState::new(1, home.to_path_buf());
        let (stop, shutdown) = crate::shutdown_pair();
        let (actions, host) = tokio::sync::mpsc::channel(1);
        let chats = ChatHandler::new(
            Arc::new(catalog),
            Arc::new(env),
            Arc::new(state),
            shutdown,
            actions,
        );
        (Arc::new(chats.unwrap()), stop, host)
    }

    async fn rig(script: Vec<Step>) -> Rig {
        rig_of("default", ACCOUNT, script, "").await
    }

    async fn rig_of(
        name: &'static str,
        account: &'static str,
        script: Vec<Step>,
        config: &str,
    ) -> Rig {
        let (model, base) = Model::serve(script).await;
        let home = tempfile::tempdir().unwrap();
        std::fs::write(home.path().join("config.yaml"), config).unwrap();
        let wire = Arc::new(Wire {
            bot: account.to_owned(),
            ..Wire::default()
        });
        let (chats, stop, host) = open(home.path(), name, account, &wire);
        let rig = Rig {
            home,
            name,
            account,
            wire,
            model,
            base,
            chats,
            _stop: stop,
            host,
        };
        rig.allow("");
        rig
    }

    /// A direct message of [`USER`] in chat A.
    fn dm(id: &str, text: &str) -> Event {
        let mut event = Event::legacy(InboundMessage {
            platform: PLATFORM.to_owned(),
            chat_id: "A".to_owned(),
            user_id: USER.to_owned(),
            text: text.to_owned(),
            message_id: Some(id.to_owned()),
            timestamp: 1_000.0,
        });
        event.route.kind = Kind::Dm;
        event
    }

    fn from(user: &str, event: Event) -> Event {
        let mut event = event;
        event.msg.user_id = user.to_owned();
        event
    }

    fn key(account: &str) -> String {
        let chat = format!("agent:main:{PLATFORM}:dm:A");
        json!([PLATFORM, account, chat, "dm", null, null]).to_string()
    }

    impl Rig {
        /// Write the profile's credentials; `guests` are admitted by them.
        fn allow(&self, guests: &str) {
            let dotenv = format!(
                "OPENAI_API_KEY=chat-test-key\nHERMES_LLM_BASE_URL={}\n\
                 GATEWAY_ALLOWED_USERS={guests}\n",
                self.base
            );
            std::fs::write(self.home.path().join(".env"), dotenv).unwrap();
        }

        /// End this process and start another one on the same folder.
        fn reopen(&mut self, account: &'static str) {
            let (chats, stop, host) = open(self.home.path(), self.name, account, &self.wire);
            (self.chats, self._stop, self.host, self.account) = (chats, stop, host, account);
        }

        async fn accept(&self, event: Event) -> Result<Option<Work>, &'static str> {
            let accepted = Arc::clone(&self.chats).accept(event);
            let accepted = tokio::time::timeout(PATIENCE, accepted).await;
            accepted.expect("accepting does not wait")
        }

        /// Accept `event` and run what it starts to its end.
        async fn take(&self, event: Event) {
            if let Some(work) = self.accept(event).await.unwrap() {
                done(tokio::spawn(work)).await;
            }
        }

        /// Accept `event` and run what it starts beside the test.
        async fn start(&self, event: Event) -> tokio::task::JoinHandle<()> {
            tokio::spawn(self.accept(event).await.unwrap().expect("work to do"))
        }

        fn texts(&self) -> Vec<String> {
            let sent = self.wire.sent.lock().unwrap();
            sent.iter().map(|(_, text)| text.clone()).collect()
        }

        fn sid(&self) -> String {
            let sid = self.chats.mailbox.route(&key(self.account), false);
            sid.unwrap().as_str().to_owned()
        }

        fn states(&self) -> Vec<String> {
            rows(&self.chats.mailbox)
        }

        /// Everything the mailbox has on disk.
        fn stored(&self) -> String {
            let mut bytes = Vec::new();
            for name in ["messaging.db", "messaging.db-wal"] {
                bytes.extend(std::fs::read(self.home.path().join(name)).unwrap_or_default());
            }
            String::from_utf8_lossy(&bytes).into_owned()
        }
    }

    async fn done(work: tokio::task::JoinHandle<()>) {
        let ended = tokio::time::timeout(PATIENCE, work).await;
        ended.expect("the work ends").expect("the work lives");
    }

    async fn within(what: &str, done: impl Future<Output = ()>) {
        let waited = tokio::time::timeout(PATIENCE, done).await;
        waited.unwrap_or_else(|_| panic!("waited too long for {what}"));
    }

    async fn until(what: &str, check: impl Fn() -> bool) {
        within(what, async {
            while !check() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await;
    }

    fn photo(event: Event) -> Event {
        let mut event = event;
        event.files.push(RemoteFile {
            id: "f1".to_owned(),
            kind: FileKind::Image,
            name: None,
            mime: None,
            size: None,
        });
        event
    }

    fn in_group(event: Event, thread: Option<&str>) -> Event {
        let mut event = event;
        event.route.kind = Kind::Group;
        event.route.thread = thread.map(str::to_owned);
        event
    }

    fn verdict(id: &str, authorized: bool) -> (String, bool) {
        (id.to_owned(), authorized)
    }

    // ------------------------------------------------------------ routes

    #[tokio::test]
    async fn route_preparation_follows_admission() {
        let rig = rig(vec![Step::Say("hi")]).await;
        rig.wire.plans_threads();
        let denied = in_group(from(STRANGER, dm("1", "Hello")), None);
        assert!(rig.accept(denied).await.unwrap().is_none());
        assert_eq!(*rig.wire.planned.lock().unwrap(), [""; 0]);

        let event = in_group(dm("2", "Hello"), None);
        let work = rig.accept(event.clone()).await.unwrap().expect("a turn");
        assert_eq!(*rig.wire.planned.lock().unwrap(), ["2"]);
        assert_eq!(*rig.wire.prepared.lock().unwrap(), [""; 0], "no provider");
        assert!(rig.stored().contains(r#""thread":"t1""#), "it is committed");
        done(tokio::spawn(work)).await;
        let chat = format!("agent:main:{PLATFORM}:thread:A:t1");
        let k = json!([PLATFORM, ACCOUNT, chat, "thread", "t1", null]).to_string();
        assert_eq!(rig.chats.mailbox.owned(&k).unwrap().len(), 1);
        let threads = rig.wire.threads.lock().unwrap().clone();
        assert_eq!(threads, [Some("t1".to_owned())]);

        // Another plan does not make it another event.
        assert!(rig.accept(event).await.unwrap().is_none());
        assert_eq!(*rig.wire.planned.lock().unwrap(), ["2", "2"]);
        assert_eq!(rig.states(), ["done"]);
        assert_eq!(rig.model.seen(), ["Hello"]);
    }

    #[tokio::test]
    async fn route_plan_moves_the_route_and_nothing_else() {
        let rig = rig(vec![Step::Say("hi")]).await;
        let changes: [fn(&mut Event); 8] = [
            |event| event.msg.user_id = GUEST.to_owned(),
            |event| event.msg.platform = "other".to_owned(),
            |event| event.msg.text = "Something else".to_owned(),
            |event| event.event_id = "other".to_owned(),
            |event| event.callback = Some(("q".to_owned(), "ea:once:1".to_owned())),
            |event| event.route.chat = "B".to_owned(),
            |event| {
                event.msg.chat_id = "B".to_owned();
                event.route.chat = "B".to_owned();
            },
            // It was judged by the rules for groups.
            |event| event.route.kind = Kind::Dm,
        ];
        for change in changes {
            rig.wire.plans(move |_, event| {
                change(event);
                Ok(())
            });
            let accepted = rig.accept(in_group(dm("1", "Hello"), None)).await;
            assert!(matches!(accepted, Ok(None)));
        }
        // It would be no better the next time.
        rig.wire.plans(|_, _| {
            Err(AdapterError::Malformed {
                platform: PLATFORM.to_owned(),
                detail: "no parent".to_owned(),
            })
        });
        let malformed = rig.accept(in_group(dm("1", "Hello"), None)).await;
        assert!(matches!(malformed, Ok(None)));
        // This may be, so it is delivered again.
        rig.wire
            .plans(|_, _| Err(AdapterError::Unavailable("reconnecting".to_owned())));
        let refused = rig.accept(in_group(dm("1", "Hello"), None)).await;
        assert!(refused.is_err());
        assert_eq!(rig.states(), [""; 0]);
        rig.wire.plans(|_, _| Ok(()));
        rig.take(in_group(dm("1", "Hello"), None)).await;
        assert_eq!(rig.texts(), ["hi"]);
    }

    #[tokio::test]
    async fn route_is_prepared_before_a_command_is_answered() {
        let rig = rig(vec![]).await;
        rig.take(in_group(dm("1", "/help"), None)).await;
        assert_eq!(*rig.wire.prepared.lock().unwrap(), [""; 0], "not moved");
        rig.wire.plans_threads();
        rig.take(in_group(dm("2", "/help"), None)).await;
        assert_eq!(*rig.wire.prepared.lock().unwrap(), ["2"]);
        // A long answer comes in parts, which all go the same way.
        let mut threads = rig.wire.threads.lock().unwrap().clone();
        threads.dedup();
        assert_eq!(threads, [None, Some("t2".to_owned())]);
        let said = rig.texts().len();

        // Without its route nothing is said, there or anywhere else.
        let failures: [Plan; 2] = [
            Box::new(|_, _| Err(AdapterError::Unavailable("no thread".to_owned()))),
            Box::new(|_, event| {
                event.route.thread = None;
                Ok(())
            }),
        ];
        for (count, (failure, id)) in failures.into_iter().zip(["3", "4"]).enumerate() {
            *rig.wire.prepare.lock().unwrap() = Some(failure);
            rig.take(in_group(dm(id, "/help"), None)).await;
            assert_eq!(rig.texts().len(), said);
            assert_eq!(rig.chats.state.handler_failures(), count + 1);
        }
    }

    // ---------------------------------------------------------- verdicts

    #[cfg(unix)]
    #[tokio::test]
    async fn foreign_choice_cannot_resolve() {
        let rig = rig(vec![]).await;
        rig.allow(GUEST);
        rig.wire.native.store(true, Ordering::SeqCst);
        let file = rig.home.path().join("probe");
        std::fs::write(&file, "").unwrap();
        let mode = || {
            let mode = std::fs::metadata(&file).unwrap().permissions();
            std::os::unix::fs::PermissionsExt::mode(&mode) & 0o777
        };
        let command = format!("chmod 777 {}", file.display());
        let script = [
            Step::Call("terminal", json!({"command": command})),
            Step::Say("Ran."),
        ];
        *rig.model.script.lock().unwrap() = script.into();
        // Both users share the conversation of this thread.
        let thread = |event| in_group(event, Some("7"));
        let worker = rig.start(thread(dm("1", "Do it"))).await;
        until("the prompt", || !rig.wire.cards.lock().unwrap().is_empty()).await;
        let card = rig.wire.cards.lock().unwrap()[0].clone();
        assert_eq!(card.route, thread(dm("1", "Do it")).route);
        assert_eq!(card.choices.len(), 4);
        let action = card.choices[0].action.clone();
        let request = action.strip_prefix("ea:once:").unwrap().to_owned();
        until("the receipt", || {
            let receipt = rig.chats.requests.registered_message(&request);
            receipt.as_deref() == Some("card-1")
        })
        .await;

        let press = |user: &str, id: &str, receipt: &str| {
            let mut press = thread(from(user, dm(id, "")));
            press.msg.message_id = Some(receipt.to_owned());
            press.callback = Some((format!("q-{id}"), action.clone()));
            press
        };
        let before = mode();
        assert_ne!(before, 0o777);
        rig.take(press(GUEST, "2", &card.receipt)).await;
        rig.take(press(USER, "3", "card-2")).await;
        assert_eq!(rig.chats.requests.pending(), 1, "it still waits");
        assert_eq!(mode(), before);
        let refused = [verdict("2", false), verdict("3", false)];
        assert_eq!(rig.wire.verdicts(), refused);

        rig.take(press(USER, "4", &card.receipt)).await;
        done(worker).await;
        assert_eq!(mode(), 0o777, "the approved call ran");
        assert_eq!(rig.wire.verdicts()[2..], [verdict("4", true)]);

        // The same press again says nothing new, another one resolves
        // nothing.
        let again = rig.accept(press(USER, "4", &card.receipt)).await;
        assert!(again.unwrap().is_none());
        assert_eq!(rig.wire.verdicts().len(), 3);
        rig.take(press(USER, "5", &card.receipt)).await;
        assert_eq!(rig.wire.verdicts()[3..], [verdict("5", false)]);

        let answers = rig.wire.answers.lock().unwrap().clone();
        let queries: Vec<&str> = answers.iter().map(|(query, _)| query.as_str()).collect();
        assert_eq!(queries, ["q-2", "q-3", "q-4", "q-5"]);
        let expired = |at: usize| answers[at].1 == EXPIRED_BUTTON_TEXT;
        assert_eq!([0, 1, 2, 3].map(expired), [true, true, false, true]);
        assert_eq!(rig.model.seen().len(), 2, "a press starts no turn");
    }

    #[tokio::test]
    async fn verdict_of_a_command_follows_its_claim() {
        let rig = rig(vec![]).await;
        *rig.wire.mailbox.lock().unwrap() = Some(rig.chats.mailbox.clone());
        let last = || rig.wire.verdicts.lock().unwrap().last().cloned().unwrap();

        let stranger = in_group(from(STRANGER, dm("1", "/help")), None);
        assert!(rig.accept(stranger).await.unwrap().is_none());
        assert_eq!(last(), ("1".to_owned(), false, 0));
        // At once, in line, and without any effect: there when accepting
        // returns, and not before the event was claimed.
        let mut works = Vec::new();
        for (count, (id, text)) in [("2", "/help"), ("3", "/model"), ("4", "/start")]
            .into_iter()
            .enumerate()
        {
            works.extend(rig.accept(dm(id, text)).await.unwrap());
            assert_eq!(last(), (id.to_owned(), true, count + 1), "{text}");
        }
        for work in works {
            done(tokio::spawn(work)).await;
        }
        // Delivered again it is as authorized as before, and not repeated.
        let said = rig.texts().len();
        rig.take(dm("2", "/help")).await;
        assert_eq!(rig.wire.verdicts()[4..], [verdict("2", true)]);
        assert_eq!(rig.texts().len(), said);

        // For operators only, whether put off or not.
        rig.take(dm("5", "/sethome")).await;
        assert_eq!(rig.wire.verdicts()[5..], [verdict("5", false)]);
        // A message has none.
        rig.take(dm("6", "Hello")).await;
        assert_eq!(rig.wire.verdicts().len(), 6);
        // Nor has what could not be judged.
        std::fs::write(rig.home.path().join("config.yaml"), "a: [").unwrap();
        assert!(rig.accept(dm("7", "/help")).await.is_err());
        assert_eq!(rig.wire.verdicts().len(), 6);
    }

    #[tokio::test]
    async fn verdict_of_a_command_needs_its_grant() {
        let config = "platforms:\n  telegram:\n    extra:\n      allow_admin_from: [1]\n      \
                      user_allowed_commands: [new]\napprovals:\n  destructive_slash_confirm: true\n";
        let rig = rig_of("default", ACCOUNT, vec![], config).await;
        let press = |id: &str, action: &str| {
            let mut press = dm(id, "");
            press.callback = Some((format!("q-{id}"), action.to_owned()));
            press
        };
        for (event, authorized) in [
            (dm("1", "/status"), false),
            (dm("2", "/approve"), false),
            (dm("3", "/new"), true),
            // This one answers the confirmation of /new.
            (dm("4", "/cancel"), true),
            (dm("5", "/cancel"), false),
            (dm("6", "/new"), true),
            (dm("7", "/approve"), true),
            // A press that is no approval's, and one that is not theirs.
            (press("8", "menu:open"), false),
            (press("9", "ea:once:abc"), false),
        ] {
            let (id, text) = (event.event_id.clone(), event.msg.text.clone());
            rig.take(event).await;
            let verdicts = rig.wire.verdicts();
            assert_eq!(verdicts.last(), Some(&verdict(&id, authorized)), "{text}");
            assert_eq!(verdicts.len().to_string(), id, "one each");
        }
    }

    // --------------------------------------------------------- admission

    #[tokio::test]
    async fn intake_stranger() {
        let rig = rig(vec![]).await;
        let message = photo(from(STRANGER, dm("1", "Let me in")));
        rig.take(message.clone()).await;
        // Delivered again it is answered no second time.
        rig.take(message.clone()).await;

        let texts = rig.texts();
        assert_eq!(texts.len(), 1, "{texts:?}");
        assert!(texts[0].contains("pairing approve telegram"), "{texts:?}");
        // The answer is in the ledger.
        let notice = json!([PLATFORM, ACCOUNT, "A", "1", "notice"]);
        let notice = rig.chats.mailbox.send_state(&format!("{notice}:final:0"));
        assert_eq!(notice.unwrap().unwrap().0, "delivered");

        // A group, a button and a command of theirs get nothing at all.
        let mut group = message.clone();
        group.route.kind = Kind::Group;
        group.event_id = "2".to_owned();
        let mut button = from(STRANGER, dm("3", ""));
        button.callback = Some(("q".to_owned(), "ea:once:1".to_owned()));
        let mut bot = from(USER, dm("4", "beep"));
        bot.bot = true;
        for event in [group, button, bot] {
            assert!(rig.accept(event).await.unwrap().is_none());
        }
        rig.take(from(STRANGER, dm("5", "/stop"))).await;
        assert!(rig.texts().iter().all(|text| !text.contains("No active")));

        assert_eq!(rig.model.seen(), [""; 0]);
        assert_eq!(rig.wire.downloads.load(Ordering::SeqCst), 0);
        assert_eq!(rig.chats.mailbox.owned(&key(ACCOUNT)).unwrap(), [""; 0]);
        assert!(!rig.home.path().join("state.db").exists());
        assert!(!rig.stored().contains("Let me in"), "no body is kept");
    }

    #[tokio::test]
    async fn intake_refuses_what_has_no_place() {
        let rig = rig(vec![]).await;
        let with = |change: fn(&mut Event)| {
            let mut event = dm("1", "hello");
            change(&mut event);
            event
        };
        for event in [
            with(|event| event.msg.platform = "other".to_owned()),
            with(|event| event.msg.chat_id = " ".to_owned()),
            with(|event| event.route.chat = "B".to_owned()),
            with(|event| event.msg.user_id = String::new()),
            with(|event| event.event_id = " ".to_owned()),
            with(|event| event.event_id = "1".repeat(5_000)),
            with(|event| event.msg.timestamp = f64::NAN),
            with(|event| event.msg.text = " ".to_owned()),
        ] {
            let accepted = rig.accept(event).await;
            assert!(matches!(accepted, Ok(None)), "settled, and nothing to do");
        }
        assert_eq!(rig.states(), [""; 0]);

        // A configuration nobody can read admits nobody, for now.
        std::fs::write(rig.home.path().join("config.yaml"), "a: [").unwrap();
        assert!(rig.accept(dm("2", "hello")).await.is_err());
        std::fs::write(rig.home.path().join("config.yaml"), "").unwrap();
        rig.take(dm("2", "hello")).await;
        assert_eq!(rig.texts(), ["unscripted"]);
    }

    #[tokio::test]
    async fn intake_revoke() {
        let rig = rig(vec![Step::Hold("first answer")]).await;
        rig.allow(GUEST);
        let worker = rig.start(dm("1", "First")).await;
        within("the question", rig.model.asked.notified()).await;
        rig.take(dm("b", "/busy queue")).await;
        let queued = rig.accept(from(GUEST, dm("2", "Me too"))).await.unwrap();
        assert!(queued.is_none(), "the running worker owns the chat");
        rig.allow("");
        rig.model.release.notify_one();
        done(worker).await;

        assert_eq!(rig.model.seen(), ["First"], "the model never sees it");
        assert_eq!(rig.texts().last().unwrap(), "first answer");
        assert_eq!(rig.states(), ["done", "done", "failed"]);
    }

    // ------------------------------------------------------- idempotency

    #[tokio::test]
    async fn intake_replay() {
        let mut rig = rig(vec![Step::Say("Blue.")]).await;
        let event = dm("1", "What colour is the sky?");
        rig.take(event.clone()).await;
        assert!(rig.accept(event.clone()).await.unwrap().is_none());
        rig.reopen(ACCOUNT);
        assert!(rig.accept(event).await.unwrap().is_none());
        let owed = Arc::clone(&rig.chats).recover().await;
        assert!(owed.is_empty(), "nothing is left to run");

        assert_eq!(rig.model.seen(), ["What colour is the sky?"]);
        assert_eq!(rig.texts(), ["Blue."]);
        assert_eq!(rig.states(), ["done"]);
        let turn = json!([PLATFORM, ACCOUNT, "A", "1", "turn"]);
        let receipt = rig.chats.mailbox.send_state(&format!("{turn}:final:0"));
        let delivered = ("delivered".to_owned(), Some("main-1".to_owned()));
        assert_eq!(receipt.unwrap(), Some(delivered));
    }

    #[tokio::test]
    async fn intake_replayed_control_acts_once() {
        let mut rig = rig(vec![Step::Hold("too late"), Step::Say("next")]).await;
        let worker = rig.start(dm("1", "First")).await;
        within("the question", rig.model.asked.notified()).await;
        rig.take(dm("2", "/stop")).await;
        done(worker).await;
        assert_eq!(rig.texts().len(), 1, "{:?}", rig.texts());

        // The same stop does not reach what came after it.
        assert!(rig.accept(dm("2", "/stop")).await.unwrap().is_none());
        rig.reopen(ACCOUNT);
        assert!(rig.accept(dm("2", "/stop")).await.unwrap().is_none());
        rig.take(dm("3", "Go on")).await;
        assert_eq!(rig.texts().last().unwrap(), "next");
        assert_eq!(rig.states(), ["cancelled", "done", "done"]);
    }

    #[tokio::test]
    async fn intake_two_profiles() {
        let one = rig_of("default", "bot1", vec![Step::Say("one")], "").await;
        let two = rig_of("work", "bot2", vec![Step::Say("two")], "").await;
        let mut event = dm("1", "Who are you?");
        event.route.thread = Some("7".to_owned());
        one.take(event.clone()).await;
        two.take(event).await;
        assert_eq!(
            (one.texts(), two.texts()),
            (vec!["one".into()], vec!["two".into()])
        );

        let place = |rig: &Rig, space: &str| {
            let chat = format!("agent:{space}:{PLATFORM}:dm:A:7");
            let k = json!([PLATFORM, rig.account, chat, "dm", "7", null]).to_string();
            let sids = rig.chats.mailbox.owned(&k).unwrap();
            assert_eq!(sids.len(), 1, "{k}");
            let turn = json!([PLATFORM, rig.account, "A", "1", "turn"]);
            let sent = rig.chats.mailbox.send_state(&format!("{turn}:final:0"));
            (sids[0].clone(), sent.unwrap().unwrap().1.unwrap())
        };
        let (first, second) = (place(&one, "main"), place(&two, "work"));
        assert_ne!(first.0, second.0);
        assert_eq!((first.1.as_str(), second.1.as_str()), ("bot1-1", "bot2-1"));
    }

    // ---------------------------------------------------------- recovery

    #[tokio::test]
    async fn intake_crash_recovery() {
        let mut rig = rig(vec![Step::Say("recovered")]).await;
        // A process that died in the middle of its first turn, with one
        // message waiting behind it and an answer on its way.
        let died = rig.accept(dm("1", "Lost")).await.unwrap();
        assert!(rig.accept(dm("2", "Waiting")).await.unwrap().is_none());
        drop(died);
        let mailbox = rig.chats.mailbox.clone();
        assert!(mailbox.take(&key(ACCOUNT)).unwrap().is_some());
        assert!(mailbox.reserve("answer:final:0", 1_000).unwrap());
        // A message for a bot this profile no longer runs.
        let old = json!([PLATFORM, "old", "A", "3"]).to_string();
        let body = serde_json::to_vec(&Queued {
            event: dm("3", "For the old bot"),
            model: None,
            parent: None,
            fork: false,
        });
        mailbox
            .enqueue(&key("old"), &old, &body.unwrap(), 1_000)
            .unwrap();

        rig.reopen(ACCOUNT);
        let (stop, shutdown) = crate::shutdown_pair();
        let supervisor = Supervisor::shared(
            vec![rig.wire.clone()],
            rig.chats.clone(),
            SupervisorConfig {
                kanban_notify_interval: None,
                ..SupervisorConfig::default()
            },
        );
        let state = Arc::clone(&rig.chats.state);
        let run = tokio::spawn(supervisor.run(Arc::clone(&state), shutdown));
        until("the recovered answer", || !rig.texts().is_empty()).await;
        until("the worker's end", || state.inflight() == 0).await;
        stop.send(true).unwrap();
        let report = tokio::time::timeout(PATIENCE, run).await.unwrap().unwrap();

        assert!(report.drained_clean);
        assert_eq!(report.completed, 1, "the recovered chat is tracked");
        assert_eq!(rig.states(), ["uncertain", "done", "uncertain"]);
        assert_eq!(rig.model.seen(), ["Waiting"]);
        assert_eq!(rig.texts(), ["recovered"]);
        let sending = mailbox.send_state("answer:final:0").unwrap().unwrap();
        assert_eq!(sending.0, "uncertain");
        assert!(mailbox.waiting(&key("old")).unwrap().is_none());
    }

    #[tokio::test]
    async fn intake_recovery_judges_the_sender_again() {
        let mut rig = rig(vec![]).await;
        rig.allow(GUEST);
        drop(rig.accept(from(GUEST, dm("1", "Let me"))).await.unwrap());
        rig.allow("");
        rig.reopen(ACCOUNT);
        for work in Arc::clone(&rig.chats).recover().await {
            done(tokio::spawn(work)).await;
        }
        assert_eq!(rig.states(), ["failed"]);
        assert_eq!(rig.model.seen(), [""; 0]);
        assert_eq!(rig.texts(), [""; 0]);
    }

    #[tokio::test]
    async fn intake_panic() {
        let rig = rig(vec![Step::Say("after")]).await;
        let first = rig.accept(dm("1", "Boom")).await.unwrap().unwrap();
        assert!(rig.accept(dm("2", "Next")).await.unwrap().is_none());
        rig.wire.explode.store(true, Ordering::SeqCst);
        let ended = tokio::time::timeout(PATIENCE, tokio::spawn(first)).await;
        let panicked = ended.unwrap().expect_err("the supervisor counts it");
        assert!(panicked.is_panic());
        assert_eq!(rig.states(), ["uncertain", "done"]);
        assert_eq!(rig.texts(), ["after"]);
        assert!(rig.chats.live.view(&key(ACCOUNT)).await.is_none());
    }

    #[tokio::test]
    async fn intake_full() {
        let rig = rig(vec![]).await;
        let k = key(ACCOUNT);
        // A backlog nobody owns, as a failed worker leaves it.
        for at in 0..MAILBOX_CAPACITY {
            let queued = Queued {
                event: dm(&format!("w{at}"), "Waiting"),
                model: None,
                parent: None,
                fork: false,
            };
            let id = json!([PLATFORM, ACCOUNT, "A", format!("w{at}")]).to_string();
            let body = serde_json::to_vec(&queued).unwrap();
            rig.chats.mailbox.enqueue(&k, &id, &body, 1_000).unwrap();
        }
        let refused = rig.accept(dm("x", "One more")).await;
        assert!(refused.is_err(), "it is not acknowledged");
        assert!(rig.accept(dm("y", "/queue one more")).await.is_err());
        assert_eq!(rig.states().len(), MAILBOX_CAPACITY, "nothing was stored");

        // The refusal leaves a worker for the backlog, so it can end.
        let mut owed = Arc::clone(&rig.chats).owed();
        assert_eq!(owed.len(), 1);
        done(tokio::spawn(owed.remove(0))).await;
        assert!(Arc::clone(&rig.chats).owed().is_empty());
        assert_eq!(rig.model.seen().len(), MAILBOX_CAPACITY);
        rig.take(dm("x", "One more")).await;
        assert_eq!(rig.model.seen().last().unwrap(), "One more");
    }

    // ---------------------------------------------------------- controls

    #[cfg(unix)]
    #[tokio::test]
    async fn intake_approval_while_the_turn_waits() {
        let rig = rig(vec![]).await;
        let file = rig.home.path().join("probe");
        std::fs::write(&file, "").unwrap();
        let command = format!("chmod 777 {}", file.display());
        let script = [
            Step::Call("terminal", json!({"command": command})),
            Step::Say("Ran."),
        ];
        *rig.model.script.lock().unwrap() = script.into();
        let worker = rig.start(dm("1", "Do it")).await;
        until("the prompt", || {
            rig.chats.requests.pending() == 1 && !rig.texts().is_empty()
        })
        .await;
        rig.take(dm("2", "/approve")).await;
        done(worker).await;
        let mode = std::fs::metadata(&file).unwrap().permissions();
        let mode = std::os::unix::fs::PermissionsExt::mode(&mode) & 0o777;
        assert_eq!(mode, 0o777, "the approved call ran");
        assert!(rig.texts().contains(&"Ran.".to_owned()));
        assert!(!rig.stored().contains("/approve"), "an answer is not kept");
        assert_eq!(rig.states(), ["done", "done"]);
    }

    #[tokio::test]
    async fn intake_mute_and_pause() {
        let rig = rig(vec![Step::Say("awake")]).await;
        rig.take(dm("1", "/mute 1h")).await;
        let said = rig.texts().len();
        assert!(rig.accept(dm("2", "Psst")).await.unwrap().is_none());
        assert_eq!(rig.texts().len(), said);
        rig.take(dm("3", "/mute")).await;

        hermes_agent::policy::estop_engage(rig.home.path(), "maintenance").unwrap();
        let before = rig.texts().len();
        rig.take(dm("4", "Hello?")).await;
        rig.take(dm("4", "Hello?")).await;
        let texts = rig.texts();
        assert_eq!(texts.len(), before + 1, "said once: {texts:?}");
        assert!(texts[before].contains("maintenance"), "{texts:?}");
        assert!(!rig.stored().contains("Hello?"));
        assert_eq!(rig.model.seen(), [""; 0]);

        assert!(hermes_agent::policy::estop_disengage(rig.home.path()));
        rig.take(dm("5", "Hello again")).await;
        assert_eq!(rig.texts().last().unwrap(), "awake");
    }

    #[tokio::test]
    async fn intake_slow_command_keeps_its_place() {
        let config = "platforms:\n  telegram:\n    extra:\n      allow_admin_from: [71]\n";
        let script = vec![Step::Say("after the command")];
        let rig = rig_of("default", ACCOUNT, script, config).await;
        // Accepting returns although the platform does not answer.
        let slow = rig.start(dm("1", "/sethome")).await;
        within("the lookup", rig.wire.looked.notified()).await;
        assert!(rig.accept(dm("1", "/sethome")).await.unwrap().is_none());
        let message = rig.start(dm("2", "And then this")).await;
        // A control does not stand in line.
        rig.take(dm("3", "/help")).await;
        let helped = rig.texts().len();
        assert!(helped > 0);
        assert_eq!(rig.model.seen(), [""; 0], "the message waits its turn");

        rig.wire.found.notify_one();
        done(slow).await;
        done(message).await;
        let texts = rig.texts();
        assert!(texts[helped].contains("Chat A"), "{texts:?}");
        assert_eq!(texts[helped + 1..], ["after the command"]);
    }

    #[tokio::test]
    async fn intake_reset_of_a_running_turn() {
        let config = "approvals:\n  destructive_slash_confirm: false\n";
        let script = vec![Step::Hold("too late"), Step::Say("fresh")];
        let rig = rig_of("default", ACCOUNT, script, config).await;
        let worker = rig.start(dm("1", "First")).await;
        within("the question", rig.model.asked.notified()).await;
        let before = rig.sid();
        // The turn is stopped when this returns, the new session comes with
        // the work.
        let reset = rig.accept(dm("2", "/new")).await.unwrap().unwrap();
        let early = rig.accept(dm("3", "Hello")).await;
        assert!(early.is_err(), "it would land in the old session");
        done(tokio::spawn(reset)).await;
        done(worker).await;
        assert_ne!(rig.sid(), before);

        rig.take(dm("3", "Hello")).await;
        assert_eq!(rig.texts().last().unwrap(), "fresh");
        assert!(!rig.texts().contains(&"too late".to_owned()));
        assert_eq!(rig.model.seen(), ["First", "Hello"]);
    }

    #[tokio::test]
    async fn intake_answers_a_confirmation() {
        let rig = rig(vec![Step::Say("a message"), Step::Say("fresh")]).await;
        let before = rig.sid();
        rig.take(dm("1", "/new")).await;
        assert_eq!(rig.sid(), before, "it asks first");
        // A word for a tool approval only, and none waits.
        rig.take(dm("2", "session")).await;
        assert_eq!(rig.model.seen(), ["session"]);
        assert_eq!(rig.sid(), before);

        let reset = rig.accept(dm("3", "/approve")).await.unwrap().unwrap();
        assert!(rig.accept(dm("4", "Hello")).await.is_err());
        assert!(rig.accept(dm("3", "/approve")).await.unwrap().is_none());
        done(tokio::spawn(reset)).await;
        assert_ne!(rig.sid(), before);
        rig.take(dm("4", "Hello")).await;
        assert_eq!(rig.texts().last().unwrap(), "fresh");
    }

    #[tokio::test]
    async fn intake_put_off_command_judges_the_sender_again() {
        let config = "platforms:\n  telegram:\n    extra:\n      allow_admin_from: [72]\n";
        let rig = rig_of("default", ACCOUNT, vec![], config).await;
        rig.allow(GUEST);
        let command = rig.accept(from(GUEST, dm("1", "/sethome"))).await;
        rig.allow("");
        done(tokio::spawn(command.unwrap().unwrap())).await;
        assert_eq!(rig.texts(), [""; 0]);
        // It is no longer in anybody's way.
        rig.take(dm("2", "Hello")).await;
        assert_eq!(rig.texts(), ["unscripted"]);
    }

    #[tokio::test]
    async fn intake_interrupts_and_child() {
        let script = vec![
            Step::Hold("too late"),
            Step::Say("second"),
            Step::Say("job"),
        ];
        let rig = rig(script).await;
        let worker = rig.start(dm("1", "First")).await;
        within("the question", rig.model.asked.notified()).await;
        // The default mode of a chat.
        let second = rig.accept(dm("2", "No, this")).await.unwrap();
        assert!(second.is_none(), "there is one owner");
        done(worker).await;
        assert_eq!(rig.texts(), ["second"]);

        let before = rig.sid();
        rig.take(dm("3", "/bg count the files")).await;
        let texts = rig.texts();
        assert!(texts[1].contains("Background task started"), "{texts:?}");
        assert!(texts[2].ends_with("job"), "{texts:?}");
        assert_eq!(rig.sid(), before, "a child does not move the chat");
        assert_eq!(rig.states(), ["cancelled", "done", "done"]);
    }

    #[tokio::test]
    async fn intake_counts_failed_deliveries() {
        let rig = rig(vec![]).await;
        assert!(rig.accept(from("", dm("1", "x"))).await.unwrap().is_none());
        assert_eq!(rig.chats.state.handler_failures(), 0, "ignored, not failed");
        rig.wire.refuse.store(true, Ordering::SeqCst);
        rig.take(dm("2", "/help")).await;
        assert_eq!(rig.chats.state.handler_failures(), 1);
        // It is not sent again under the same id.
        rig.wire.refuse.store(false, Ordering::SeqCst);
        rig.take(dm("2", "/help")).await;
        assert_eq!(rig.texts(), [""; 0]);
    }

    #[tokio::test]
    async fn intake_operator_acts_after_the_notice() {
        let mut rig = rig(vec![]).await;
        let scene = |id: &str| {
            let at = Arrived {
                chats: Arc::clone(&rig.chats),
                event: dm(id, "/approve"),
                k: key(ACCOUNT),
                account: ACCOUNT.to_owned(),
                moved: false,
            };
            async move {
                let profile = Profile::read(&at.chats).await.unwrap();
                Scene::look(at, profile).await.unwrap()
            }
        };
        let (told, untold) = (scene("1").await, scene("2").await);
        rig.wire.refuse.store(true, Ordering::SeqCst);
        let restart = || Effect::Operator(OperatorAction::Restart);
        let next = apply_effect(&untold, restart()).await;
        untold.finish(next.unwrap_or_default()).await;
        assert!(rig.host.try_recv().is_err(), "nobody was told");
        rig.wire.refuse.store(false, Ordering::SeqCst);
        let next = apply_effect(&told, restart()).await;
        told.finish(next.unwrap_or_default()).await;
        assert_eq!(rig.texts().len(), 1);
        assert_eq!(rig.host.try_recv().unwrap(), OperatorAction::Restart);
    }

    #[tokio::test]
    async fn intake_legacy_message() {
        let rig = rig(vec![Step::Say("hi")]).await;
        let message = dm("1", "hello").msg;
        rig.chats.handle(message.clone()).await;
        rig.chats.handle(message).await;
        assert_eq!(rig.texts(), ["hi"], "a clone shares the live chats");
        assert_eq!(rig.states(), ["done"]);
    }
}
