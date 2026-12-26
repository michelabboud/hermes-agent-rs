//! The worker of a chat: it runs the stored messages of one K, in order,
//! one turn at a time.
//!
//! **Ownership.** A [`Lease`] makes one worker the owner of its chat.
//! [`ChatHandler::work`] drives a lease somebody else took, and
//! [`ChatHandler::drive`] takes one for a chat that has messages waiting but
//! nobody to run them: after a restart, or after a command that held the
//! chat. A turn settles its own row, also when it failed, and the same
//! worker goes on with the next. Nothing is ever run twice: what a vanished
//! worker left is [`Live`](super::busy::Live)'s to settle.
//!
//! **Trust.** A stored message may have waited for a long time, so it is
//! judged again when its turn comes: its place must fit the chat and the
//! binding, and its sender must still be admitted under credentials read at
//! that moment. A message that fails is settled as failed, without a word
//! to anybody.
//!
//! **One future.** The agent and the [`Pump`] that shows its answer run side
//! by side in the worker's own future. Nothing is spawned for a turn, so
//! nothing of it can outlive the worker.
//!
//! **What is said.** An answer is delivered once, whole, and only when the
//! turn completed. Everything else is one of the fixed texts below; the
//! cause goes to the log, without credentials. Attachments are files this
//! turn's own media generators made ([`Artifacts`]), never a path that only
//! the model names.
//!
//! **Children.** `/bg` and `/btw` run beside the chat's turn in a session of
//! their own ([`ChatHandler::run_child`]) and never move the chat's route.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use hermes_agent::policy::{estop_is_engaged, estop_paused_notice};
use hermes_agent::turn_factory::{
    ChatGate, ChatTurn, DiscordOrigin, ProfileSecrets, UnattendedTurnOutcome,
    ensure_shared_holder_matches, resolve_chat_model, run_chat_turn,
};
use hermes_agent::{CancellationToken, SteerInbox};
use hermes_contracts::{EnsureSessionRequest, SessionId};
use hermes_gateway::admission::{AdmissionConfig, parse_allowlist};
use hermes_gateway::messaging::chat_key;
use hermes_gateway::{Event, Kind};
use hermes_security::{RegexSecretScanner, SecretScanner};
use hermes_store::messaging::Mailbox;
use hermes_store::{SessionRepo, StoreError, StoreHolder, StoreResult};
use serde_json::Value;
use tokio::sync::oneshot;

use super::approvals::{PromptGate, Snapshot};
use super::busy::{Child, Lease, Next, Outcome, Queued, SteerReceipts, Turn};
use super::media;
use super::stream::{Artifact, Artifacts, Finish, Preview, Pump, StreamConfig, is_silent};
use hermes_agent::turn_factory::speech::tts_tool_config_with_chat_speech;

use super::{
    AutoVoiceOutcome, BoundedSpeechOutbox, ChatHandler, deliver_speech, echo_voice_transcripts,
    event_has_voice_audio, resolve_voice_speech, should_auto_voice_reply, strip_speech_directives,
    synthesize_and_deliver_auto_voice, voice_auto_tts_enabled, voice_transcription_echo_enabled,
};
use crate::chat_access::{DmRule, Policy, ReplyMode, Verdict, check};
use crate::commands::Context;
use crate::commands::jobs::{self, Job, Started};
use crate::commands::preferences::BypassGate;
use crate::commands::settings::ChatSettings;
use crate::delivery::Outbox;
use crate::platforms::{Binding, isolated_secrets};
use crate::state::InflightSessionGuard;

const LOG: &str = "hermes-daemon worker";

/// The profile's transcript store.
const STATE_DB_FILE: &str = "state.db";

/// What the chat is told when a turn fails for a reason inside Hermes.
const TURN_FAILED: &str = "Agent turn failed. Please try again.";
/// The store stayed with another process for longer than a turn may wait.
const STORE_BUSY: &str = "⏳ This profile's session store is in use by another Hermes process. Nothing was run. \
     Please send your message again in a moment.";
/// The daemon began to shut down while the message waited for its agent.
const RESTARTING: &str =
    "⏳ The gateway is restarting. Nothing was run. Please send your message again in a moment.";
/// A side question without a conversation to copy.
const NO_CONVERSATION: &str =
    "No conversation yet — send your question as a normal message instead.";

/// Users admitted on every platform.
const GLOBAL_USERS_KEY: &str = "GATEWAY_ALLOWED_USERS";
/// Admit everybody; loses against any allowlist.
const ALLOW_ALL_KEY: &str = "GATEWAY_ALLOW_ALL_USERS";

/// First and longest wait before a mailbox step is tried again.
const RETRY_FIRST: Duration = Duration::from_millis(100);
const RETRY_LONGEST: Duration = Duration::from_secs(30);
/// Most of a failure's cause that is logged, in characters.
const LOG_MAX_CHARS: usize = 500;
/// How much of a child's request its answer repeats, in characters.
const PREVIEW_CHARS: usize = 60;
/// What a footer shows when the configuration does not say.
const FOOTER_FIELDS: [&str; 3] = ["model", "context_pct", "cwd"];
const FOOTER_SEPARATOR: &str = " · ";
/// Marks an attachment in an answer.
const MEDIA_TAG: &str = "MEDIA:";

/// The last finished answer of a session. A running turn stores its rows as
/// it goes; what comes after this one may be part of it.
const SETTLED_TAIL: &str = "SELECT MAX(id) FROM messages WHERE session_id = ?1 AND active = 1 \
     AND role = 'assistant' AND (tool_calls IS NULL OR tool_calls IN ('', '[]', 'null'))";

/// The session that continues ?1 after it was compressed. A branch, a
/// delegate, a reset and a tool's session have the same parent and continue
/// nothing.
const CONTINUATION: &str = "SELECT c.id FROM sessions p JOIN sessions c ON c.parent_session_id = p.id \
     WHERE p.id = ?1 AND p.end_reason = 'compression' AND COALESCE(c.source, '') <> 'tool' \
     AND COALESCE(json_extract(CASE WHEN json_valid(c.model_config) THEN c.model_config ELSE '{}' END, \
         '$._branched_from'), '') <> p.id \
     AND COALESCE(json_extract(CASE WHEN json_valid(c.model_config) THEN c.model_config ELSE '{}' END, \
         '$._delegate_from'), '') <> p.id \
     AND COALESCE(json_extract(CASE WHEN json_valid(c.model_config) THEN c.model_config ELSE '{}' END, \
         '$._reset_from'), '') <> p.id \
     ORDER BY COALESCE(c.end_reason, '') = 'compression' DESC, c.ended_at IS NULL DESC, \
         c.started_at DESC, c.id DESC LIMIT 1";

const TITLE_TAKEN: &str = "SELECT EXISTS(SELECT 1 FROM sessions WHERE title = ?1 AND id <> ?2)";

/// Why a turn has no answer.
#[derive(Debug, PartialEq, Eq)]
pub enum Failure {
    /// It was interrupted or stopped: nobody is told anything.
    Cancelled,
    /// A fixed text the chat may see.
    Notice(String),
    /// The cause, for the log only.
    Internal(String),
}

impl From<String> for Failure {
    fn from(cause: String) -> Self {
        Self::Internal(cause)
    }
}

impl From<StoreError> for Failure {
    fn from(error: StoreError) -> Self {
        match error {
            StoreError::WriterLockHeld { .. } | StoreError::WriteBusy { .. } => {
                Self::Notice(STORE_BUSY.to_owned())
            }
            error => Self::Internal(error.to_string()),
        }
    }
}

/// The profile's open `state.db`, shared by whatever runs in the profile at
/// the same moment and closed with the last of it.
///
/// The store has one writer at a time, so every turn and child of a profile
/// must work on the same holder. It is opened under one lock: two turns that
/// start together never compete for the file.
#[derive(Default)]
pub struct StoreCache(tokio::sync::Mutex<Weak<StoreHolder>>);

impl StoreCache {
    /// The holder, when something has it open.
    pub async fn current(&self) -> Option<Arc<StoreHolder>> {
        self.0.lock().await.upgrade()
    }

    /// The holder of the profile at `home`, opened when nothing has it. A
    /// holder of any other profile is refused.
    pub async fn open(&self, home: &Path) -> Result<Arc<StoreHolder>, Failure> {
        let mut cached = self.0.lock().await;
        let store = match cached.upgrade() {
            Some(store) => store,
            None => {
                let path = home.join(STATE_DB_FILE);
                let store = blocking(move || Ok(StoreHolder::open_own_db(&path)?)).await?;
                let store = Arc::new(store);
                *cached = Arc::downgrade(&store);
                store
            }
        };
        ensure_shared_holder_matches(&store, home)?;
        Ok(store)
    }
}

/// What to run, whether it is the chat's turn or a child beside it.
struct Work<'a> {
    k: &'a str,
    queued: &'a Queued,
    cancel: &'a CancellationToken,
    steer: Arc<SteerInbox>,
    receipts: SteerReceipts,
    place: Place<'a>,
}

#[derive(Clone, Copy)]
enum Place<'a> {
    /// The turn that owns the chat.
    Chat(&'a Turn),
    /// A child, in its own session, which already exists when it is a copy.
    Beside(&'a Child),
}

impl<'a> Work<'a> {
    fn turn(turn: &'a Turn) -> Self {
        Self {
            k: &turn.k,
            queued: &turn.queued,
            cancel: &turn.cancel,
            steer: Arc::clone(&turn.steer),
            receipts: turn.receipts.clone(),
            place: Place::Chat(turn),
        }
    }

    fn child(k: &'a str, job: &'a Job) -> Self {
        Self {
            k,
            queued: &job.queued,
            cancel: &job.child.cancel,
            steer: Arc::new(SteerInbox::new()),
            receipts: SteerReceipts::default(),
            place: Place::Beside(&job.child),
        }
    }

    fn generation(&self) -> u64 {
        match self.place {
            Place::Chat(turn) => turn.generation,
            Place::Beside(child) => child.generation,
        }
    }

    /// The obligation under which the answer is delivered, once.
    fn obligation(&self, account: &str) -> String {
        let message = &self.queued.event.msg;
        let event = self.queued.event.event_id.as_str();
        let (platform, chat) = (&message.platform, &message.chat_id);
        match self.place {
            Place::Chat(_) => serde_json::json!([platform, account, chat, event, "turn"]),
            Place::Beside(child) => {
                serde_json::json!([platform, account, chat, event, "child", child.sid])
            }
        }
        .to_string()
    }

    /// What stands above the answer of a child, which arrives out of turn.
    fn header(&self, answered: bool) -> Option<String> {
        self.queued.parent.as_ref()?;
        let preview = inline(&self.queued.event.msg.text, PREVIEW_CHARS);
        Some(match (self.queued.fork, answered) {
            (true, _) => format!("💬 /btw: \"{preview}\"\n\n"),
            (false, true) => format!("✅ Background task complete\nPrompt: \"{preview}\"\n\n"),
            (false, false) => format!("❌ Background task\nPrompt: \"{preview}\"\n\n"),
        })
    }
}

/// The profile as it is when a message's turn comes.
struct Fresh {
    secrets: ProfileSecrets,
    config: Value,
    /// The chat's settings, as the mailbox has them.
    settings: String,
    /// The model the chat chose.
    model: Option<String>,
    /// The chat's session.
    sid: String,
}

/// Held until the agent has returned: its place among the agents of the
/// profile.
type Permit = tokio::sync::OwnedSemaphorePermit;

impl ChatHandler {
    /// Run what waits in chat `k`, when nobody else does. For a chat whose
    /// messages outlived their worker: after a restart, or after a command
    /// that held the chat while they arrived.
    pub async fn drive(self: Arc<Self>, k: String) {
        let mut retry = Retry::default();
        let lease = loop {
            if self.closing() {
                return;
            }
            match self.live.reserve(&self.mailbox, &k, now()).await {
                Ok(Some(lease)) => break lease,
                Ok(None) => return,
                Err(error) => self.wait(&mut retry, "take a chat", &error).await,
            }
        };
        self.work(lease).await;
    }

    /// Run the chat of `lease` until nothing waits in it.
    ///
    /// A daemon that shuts down starts nothing new: what waits stays in the
    /// mailbox for the next start.
    pub async fn work(self: Arc<Self>, lease: Lease) {
        let mut retry = Retry::default();
        let mut turn = loop {
            if self.closing() {
                return;
            }
            match self.live.begin(&self.mailbox, &lease).await {
                Ok(Some(turn)) => break Box::new(turn),
                Ok(None) => return,
                Err(error) => self.wait(&mut retry, "begin a turn", &error).await,
            }
        };
        loop {
            // A failure has been told and logged where it happened.
            let outcome = self.run_one(&turn).await.unwrap_or(Outcome::Failed);
            let mut retry = Retry::default();
            turn = loop {
                if self.closing() && self.leave(&turn, outcome).await {
                    return;
                }
                let next = self
                    .live
                    .complete(&self.mailbox, &lease, &turn, outcome, now());
                match next.await {
                    Ok(Next::Turn(next)) => break next,
                    Ok(Next::Released | Next::Stale) => return,
                    Err(error) if self.closing() => {
                        // Recovery finds the row and calls it uncertain.
                        log("could not settle a turn before shutdown", &error);
                        return;
                    }
                    Err(error) => self.wait(&mut retry, "settle a turn", &error).await,
                }
            };
        }
    }

    /// Run the stored message of `turn` and deliver its answer. Its row is
    /// the caller's to settle.
    ///
    /// `Err` is a fixed text: the turn failed, and unless the message itself
    /// was refused, the chat has been told so in these words. A delivery
    /// that failed is recorded with its obligation and changes nothing
    /// here, because the model is not run again for it.
    pub async fn run_one(&self, turn: &Turn) -> Result<Outcome, String> {
        self.perform(&Work::turn(turn)).await
    }

    /// Start a child of the chat in `cx`. It copies from the running turn's
    /// own store, which nobody else could open now.
    pub async fn start_child(
        &self,
        cx: &Context<'_>,
        prompt: &str,
        fork: bool,
    ) -> Result<Started, String> {
        jobs::start(cx, prompt, fork, self.store.current().await).await
    }

    /// Run a child of chat `k` to its end and deliver its answer there. The
    /// chat owns the child until this returns.
    pub async fn run_child(self: Arc<Self>, k: String, job: Box<Job>) {
        if let Err(reason) = self.perform(&Work::child(&k, &job)).await {
            log("a child failed", &reason);
        }
    }

    async fn perform(&self, work: &Work<'_>) -> Result<Outcome, String> {
        let event = &work.queued.event;
        let Some(binding) = self.seat(work.k, work.queued) else {
            log("a stored message was refused", "it does not fit its chat");
            return Err(TURN_FAILED.to_owned());
        };
        // Waiting comes first: what is read after it is still true when the
        // agent starts.
        let permit = match self.permit(work.cancel).await {
            Err(Failure::Cancelled) => return Ok(Outcome::Cancelled),
            permit => permit,
        };
        let fresh = match self.fresh(work.k).await {
            Ok(fresh) => fresh,
            Err(error) => {
                // Without credentials and settings nobody can be judged,
                // and so nobody is answered.
                log("a stored message could not be judged", &error);
                return Err(TURN_FAILED.to_owned());
            }
        };
        match self.admitted(binding, event, &fresh.secrets).await {
            Ok(true) => {}
            Ok(false) => {
                log("a stored message was refused", "its sender is not admitted");
                return Err(TURN_FAILED.to_owned());
            }
            Err(error) => {
                log("a stored message could not be judged", &error);
                return Err(TURN_FAILED.to_owned());
            }
        }

        // The adapter prepares the committed route after access was
        // rechecked and before anything is typed, downloaded or modelled.
        // The enriched event is what the turn runs on from here: text may
        // have grown, but the route and the sender may not have changed.
        let prepared = match self.prepared(work, binding).await {
            Ok(event) => event,
            Err(failure) => {
                // No model call: the error path tells the chat, then the
                // turn settles as failed like any other failed turn.
                let (finish, result) = self.conclude(work, &fresh, Err(failure)).await;
                if let Some(finish) = finish {
                    let id = work.obligation(&binding.account);
                    if let Err(error) = self
                        .deliver_finish(&work.queued.event, binding.reply, &id, finish)
                        .await
                    {
                        log("an answer was not delivered", &error);
                    }
                }
                return result;
            }
        };
        let mut stored = work.queued.clone();
        stored.event = prepared;
        let work = &Work {
            k: work.k,
            queued: &stored,
            cancel: work.cancel,
            steer: Arc::clone(&work.steer),
            receipts: work.receipts.clone(),
            place: work.place,
        };
        let event = &work.queued.event;

        // Plan 07 S14a: one bounded speech outbox for this admitted
        // event, bound to its profile, route, platform, and turn
        // generation. The worker retains it until the turn settles
        // below; cancelled and failed turns discard the list.
        let speech_outbox = Arc::new(BoundedSpeechOutbox::new(
            self.catalog.profile.name.clone(),
            event.msg.platform.clone(),
            event.route.chat.clone(),
            work.generation(),
        ));

        // A private reply stays on its own route: no typing, no previews,
        // no public sends. The pump never starts; the finished reply goes
        // out directly through send_for with the trusted event.
        if binding.adapter.private_reply(event) {
            let (preview, _) = Preview::new(binding.adapter.limits().text);
            let preview = preview.with_receipts(work.receipts.clone());
            let id = work.obligation(&binding.account);
            let (answer, auto_text) = match self
                .answer(work, &fresh, preview, permit, &speech_outbox)
                .await
            {
                Ok((finish, auto_text)) => (Ok(finish), auto_text),
                Err(error) => (Err(error), None),
            };
            let (finish, result) = self.conclude(work, &fresh, answer).await;
            if let Some(finish) = finish {
                let suppress = self
                    .auto_voice_finish(work, &fresh, &id, &finish, &auto_text)
                    .await;
                if !suppress
                    && let Err(error) = self.deliver_finish(event, binding.reply, &id, finish).await
                {
                    log("an answer was not delivered", &error);
                }
            }
            settle_speech_outbox(
                &self.out,
                &speech_outbox,
                &result,
                event,
                &self.catalog.profile.name,
                work.generation(),
                &id,
                work.cancel,
            )
            .await;
            return result;
        }

        let streaming = match work.place {
            Place::Chat(_) => StreamConfig::of(&fresh.config).unwrap_or_else(|error| {
                log("previews are off", &error);
                unstreamed()
            }),
            // Two previews in one chat could not be told apart.
            Place::Beside(_) => unstreamed(),
        };
        let (preview, frames) = Preview::new(binding.adapter.limits().text);
        let preview = preview.with_receipts(work.receipts.clone());
        let (done, finish) = oneshot::channel();
        let id = work.obligation(&binding.account);
        let pump = Pump::new(streaming);
        let shown = pump.run(
            event,
            &self.out,
            binding.reply,
            &id,
            frames,
            work.cancel.clone(),
            finish,
        );
        let answered = async {
            let (answer, auto_text) = match self
                .answer(work, &fresh, preview, permit, &speech_outbox)
                .await
            {
                Ok((finish, auto_text)) => (Ok(finish), auto_text),
                Err(error) => (Err(error), None),
            };
            let (mut finish, result) = self.conclude(work, &fresh, answer).await;
            let suppress = match &finish {
                Some(current) => {
                    self.auto_voice_finish(work, &fresh, &id, current, &auto_text)
                        .await
                }
                None => false,
            };
            if suppress {
                finish = Some(Finish::Silent);
            }
            match finish {
                // The pump has already failed when nobody takes it.
                Some(finish) => drop(done.send(finish)),
                None => drop(done),
            }
            result
        };
        let (result, shown) = tokio::join!(answered, shown);
        let result = match shown {
            Err(error) if !matches!(result, Ok(Outcome::Cancelled)) => {
                if work.cancel.is_cancelled() && result.is_ok() {
                    Ok(Outcome::Cancelled)
                } else {
                    log("an answer was not delivered", &error);
                    result
                }
            }
            _ => result,
        };
        settle_speech_outbox(
            &self.out,
            &speech_outbox,
            &result,
            event,
            &self.catalog.profile.name,
            work.generation(),
            &id,
            work.cancel,
        )
        .await;
        result
    }

    /// The binding a stored message belongs to. `None` when the message does
    /// not fit its chat: then it was not written by this version, not for
    /// this profile, or not by Hermes at all.
    fn seat(&self, k: &str, queued: &Queued) -> Option<&Binding> {
        let (event, message) = (&queued.event, &queued.event.msg);
        let parts: [Value; 6] = serde_json::from_str(k).ok()?;
        let [platform, account, chat, kind, ..] = parts.each_ref().map(Value::as_str);
        let binding = self.catalog.bindings.get(platform?)?;
        // Whether a group's members share a conversation is configuration,
        // which may have changed since.
        let chats = [(true, false), (false, false), (true, true), (false, true)]
            .map(|(group, thread)| chat_key(&self.catalog.profile.name, event, group, thread));
        let fits = platform == Some(message.platform.as_str())
            && account == Some(binding.account.as_str())
            && chats.iter().any(|known| chat == Some(known.as_str()))
            && kind == Some(kind_name(event.route.kind))
            && event.callback.is_none()
            && event.route.chat == message.chat_id
            && message.timestamp.is_finite();
        let named = [&message.chat_id, &message.user_id, &event.event_id]
            .iter()
            .all(|id| !id.trim().is_empty());
        let says = !message.text.trim().is_empty() || !event.files.is_empty();
        (fits && named && says).then_some(binding)
    }

    /// Wait for a place among the profile's agents.
    async fn permit(&self, cancel: &CancellationToken) -> Result<Permit, Failure> {
        let mut shutdown = self.shutdown.clone();
        let closing = async {
            if shutdown.wait_for(|closing| *closing).await.is_err() {
                // Whoever could shut the daemon down is gone.
                std::future::pending::<()>().await;
            }
        };
        tokio::select! {
            biased;
            () = cancel.cancelled() => Err(Failure::Cancelled),
            () = closing => Err(Failure::Notice(RESTARTING.to_owned())),
            permit = Arc::clone(&self.permits).acquire_owned() => {
                permit.map_err(|_| Failure::Notice(RESTARTING.to_owned()))
            }
        }
    }

    async fn fresh(&self, k: &str) -> Result<Fresh, String> {
        let (profile, env) = (self.catalog.profile.clone(), Arc::clone(&self.env));
        let (mailbox, k) = (self.mailbox.clone(), k.to_owned());
        let read = blocking(move || {
            let config = crate::serve::read_profile_doc_checked(&profile.home);
            Ok(Fresh {
                secrets: isolated_secrets(&profile, &env),
                // Nothing it could allow is allowed then.
                config: config.unwrap_or_else(|error| {
                    log("config.yaml is ignored", error);
                    Value::Null
                }),
                sid: mailbox.route(&k, false)?.as_str().to_owned(),
                settings: mailbox.settings(&k)?,
                model: mailbox.model(&k)?,
            })
        });
        read.await.map_err(|error| cause(&error).to_owned())
    }

    /// Whether the sender may still talk to this profile.
    async fn admitted(
        &self,
        binding: &Binding,
        event: &Event,
        secrets: &ProfileSecrets,
    ) -> Result<bool, String> {
        let platform = event.msg.platform.as_str();
        let mut grants =
            AdmissionConfig::deny_all().with_platform(platform, binding.admission.clone());
        grants.global_allowed_users = secrets
            .get(GLOBAL_USERS_KEY)
            .map(parse_allowlist)
            .unwrap_or_default();
        grants.allow_all_users = secrets.get(ALLOW_ALL_KEY).is_some_and(|raw| {
            let raw = raw.trim().to_lowercase();
            matches!(raw.as_str(), "1" | "true" | "yes" | "on")
        });
        let policy = Policy {
            grants,
            group_users: binding.group_users.clone(),
            // Pairing codes and refusals are for intake, not for a message
            // that was admitted before.
            dm: DmRule::Ignore,
            profile: self.catalog.profile.name.clone(),
            home: self.catalog.profile.home.clone(),
            platform: platform.to_owned(),
            decline_message: None,
        };
        let verdict = check(&policy, event, seconds().unsigned_abs()).await?;
        Ok(verdict == Verdict::Allow)
    }

    /// Enrich the stored event for its turn: run the adapter's
    /// prepare_route after access was rechecked, and refuse anything that
    /// no longer matches the committed row. Only text may have grown; the
    /// route and the sender must be the committed ones, or the turn ends
    /// here through the worker error path, without a model call.
    async fn prepared(&self, work: &Work<'_>, binding: &Binding) -> Result<Event, Failure> {
        let mut event = work.queued.event.clone();
        if let Err(error) = binding.adapter.prepare_route(&mut event).await {
            log("a route could not be prepared", &error.to_string());
            return Err(Failure::Notice(error.to_string()));
        }
        let committed = &work.queued.event;
        let same_route = event.route == committed.route;
        let same_sender = event.msg.platform == committed.msg.platform
            && event.msg.user_id == committed.msg.user_id;
        if !same_route || !same_sender {
            log(
                "a prepared event did not match its committed row",
                "the route or the sender changed",
            );
            return Err(Failure::Internal(
                "the prepared route did not match its committed row".to_owned(),
            ));
        }
        Ok(event)
    }

    /// Deliver a finished reply without the streaming pump: the pump never
    /// starts for a private event, and it has not started yet when a turn
    /// fails while its route is prepared. Text chunks travel through
    /// send_for with the trusted event, so a private reply never reaches
    /// the public send path and skips the media fallback there.
    async fn deliver_finish(
        &self,
        event: &Event,
        mode: ReplyMode,
        id: &str,
        finish: Finish,
    ) -> Result<Vec<String>, String> {
        match finish {
            Finish::Silent => Ok(Vec::new()),
            Finish::Reply(text) => self.out.reply(event, id, mode, &text).await,
            Finish::Attached(text, files) => {
                self.out
                    .reply_with_media(event, id, mode, &text, files)
                    .await
            }
            Finish::Error(text) => self.out.reply(event, id, mode, &text).await,
        }
    }

    /// Try the automatic voice reply for one finished plain-text reply
    /// of a chat turn (plan 07 S15b) and say whether the final text
    /// must then be withheld: withheld only when a caption carrying
    /// the whole text was confirmed, or when a send's outcome is
    /// uncertain (the delivery ledger owns that obligation and nothing
    /// may duplicate it). Every other outcome — no candidate, a
    /// failed or hushed turn (never a plain `Reply`), a child beside
    /// the chat, synthesis or definite delivery failure — leaves the
    /// final text to be sent once by the caller. The spoken candidate
    /// comes from [`answer`](Self::answer); no model call is made here.
    async fn auto_voice_finish(
        &self,
        work: &Work<'_>,
        fresh: &Fresh,
        base_id: &str,
        finish: &Finish,
        auto_text: &Option<String>,
    ) -> bool {
        if !matches!(work.place, Place::Chat(_)) {
            return false;
        }
        let (Some(spoken), Finish::Reply(caption_text)) = (auto_text, finish) else {
            return false;
        };
        let outcome = self
            .auto_voice_reply(work, fresh, base_id, spoken, caption_text)
            .await;
        match outcome {
            AutoVoiceOutcome::CaptionConfirmed => true,
            AutoVoiceOutcome::Uncertain => {
                log(
                    "an automatic voice reply is uncertain; nothing is resent",
                    "the delivery ledger owns the outcome",
                );
                true
            }
            AutoVoiceOutcome::VoiceConfirmed => false,
            AutoVoiceOutcome::TextFallback => {
                log(
                    "an automatic voice reply was not sent; text follows",
                    "synthesis or delivery failed",
                );
                false
            }
        }
    }

    /// Synthesize and deliver one automatic voice reply over this
    /// profile's captured TTS config (plan 07 S15b, via S13
    /// `tts_tool_config`): the same handler a `text_to_speech` tool
    /// call runs, with the bounded typed outbox and the private
    /// artifact root bound inside
    /// [`synthesize_and_deliver_auto_voice`].
    async fn auto_voice_reply(
        &self,
        work: &Work<'_>,
        fresh: &Fresh,
        base_id: &str,
        spoken_text: &str,
        caption_text: &str,
    ) -> AutoVoiceOutcome {
        let transport: Arc<dyn hermes_media::HttpTransport> =
            Arc::new(hermes_media::ReqwestTransport::new());
        let cfg = tts_tool_config_with_chat_speech(
            &self.catalog.profile.home,
            &fresh.config,
            Some(&fresh.secrets),
            transport,
            &work.queued.event.msg.platform,
            None,
        );
        synthesize_and_deliver_auto_voice(
            &self.out,
            &work.queued.event,
            &self.catalog.profile.name,
            work.generation(),
            base_id,
            work.cancel,
            cfg,
            spoken_text,
            caption_text,
        )
        .await
    }

    /// Run the agent and make its answer deliverable. Alongside the
    /// finish, the spoken candidate of an automatic voice reply (plan
    /// 07 S15b) when this turn qualifies for one: an admitted voice
    /// input (the S15 speech scope above resolved), automatic replies
    /// on for the chat, a successful turn, nonempty text and no
    /// explicit media. `None` on every other path.
    async fn answer(
        &self,
        work: &Work<'_>,
        fresh: &Fresh,
        preview: Preview,
        permit: Result<Permit, Failure>,
        speech_outbox: &BoundedSpeechOutbox,
    ) -> Result<(Finish, Option<String>), Failure> {
        let _permit = permit?;
        let home = self.catalog.profile.home.as_path();
        let paused = {
            let home = home.to_path_buf();
            blocking(move || Ok(estop_is_engaged(&home).then(|| estop_paused_notice(&home))))
        };
        if let Some(notice) = paused.await? {
            return Err(Failure::Notice(notice));
        }
        // A command looks at this before it touches the session, so the
        // session is marked from here on.
        let session = self.session(work, fresh).await?;
        let mut inflight = self.track(&session);
        let binding = self
            .catalog
            .bindings
            .get(&work.queued.event.msg.platform)
            .ok_or_else(|| "the platform is gone".to_owned())?;
        // Plan 07 S15: inside this claimed, re-admitted turn only,
        // resolve one STT client from the profile's current secrets
        // and config before the first download or upload. Disabled
        // or unconfigured STT resolves to no integration (zero
        // provider I/O) and preparation keeps the untranscribed
        // audio marker; a platform without bounded download never
        // reaches transcription. The resolution error is logged in
        // fixed words only.
        let prepared = async {
            let speech = if event_has_voice_audio(&work.queued.event) {
                match resolve_voice_speech(home, &fresh.config, &fresh.secrets).await {
                    Ok(speech) => Some(speech),
                    Err(_) => {
                        log(
                            "voice messages are not transcribed for this profile",
                            "speech-to-text is unavailable",
                        );
                        None
                    }
                }
            } else {
                None
            };
            let prepared = media::prepare_with(
                home,
                &work.queued.event,
                binding.adapter.as_ref(),
                speech.as_ref().map(|s| s as &dyn media::Speech),
            )
            .await;
            (prepared, speech)
        };
        let (prepared, voice_speech) = uncancelled(work.cancel, prepared).await?;
        let (prompt, images) = prepared?;
        // Echo each transcript before the turn runs, on the original
        // route, when the profile asks for echoes. An echo refusal
        // is logged and never fails the turn: caption and media
        // marker are already in the prompt.
        if let Some(speech) = &voice_speech
            && voice_transcription_echo_enabled(&fresh.config)
        {
            let id = work.obligation(&binding.account);
            if let Err(error) = echo_voice_transcripts(
                &self.out,
                &work.queued.event,
                &id,
                speech.memo(),
                work.cancel,
            )
            .await
            {
                log("a voice transcript was not echoed", &error);
            }
        }
        let store = uncancelled(work.cancel, self.store.open(home)).await??;

        let started = Instant::now();
        let artifacts = preview.artifacts();
        let ran = async {
            let session = self.settle_session(work, fresh, session, &store).await?;
            inflight = self.track(&session);
            self.run(
                work,
                fresh,
                &session,
                &prompt,
                &images,
                &store,
                preview,
                speech_outbox,
            )
            .await
        };
        let ran = ran.await;
        // Closing a database can block.
        let closed = blocking(move || {
            drop(store);
            Ok(())
        });
        closed.await?;
        let outcome = ran?;
        drop(inflight);

        let footer = self.footer(work, fresh, started.elapsed())?;
        let header = work.header(true);
        let home = home.to_path_buf();
        let speech_pending = speech_outbox.pending_media();
        // Plan 07 S15b: the S15 scope above resolved exactly when this
        // turn's input was admitted voice (its memo holds whatever was
        // transcribed; nothing is transcribed again here). The chat's
        // `/voice` choice wins over `voice.auto_tts`.
        let admitted_voice = voice_speech.is_some();
        let auto_enabled = match ChatSettings::parse(&fresh.settings) {
            Ok(settings) => voice_auto_tts_enabled(&fresh.config, &settings),
            Err(error) => {
                log("automatic voice replies are off for this turn", &error);
                false
            }
        };
        let finish = blocking(move || {
            let (text, files) = deliverable(&outcome, &artifacts, &home)?;
            // Speech goes typed at settlement; drop only its own
            // duplicate directives from the words, before extraction
            // would degrade them. Speech alone is not a blank answer.
            let text = strip_speech_directives(&text, &speech_pending);
            if text.trim().is_empty() && files.is_empty() && !speech_pending.is_empty() {
                return Ok((Finish::Silent, None));
            }
            // Explicit media is a generated attachment of this turn or
            // speech the model already asked for; either speaks for
            // itself and must not be answered twice.
            let explicit_media = !files.is_empty() || !speech_pending.is_empty();
            let candidate =
                should_auto_voice_reply(auto_enabled, admitted_voice, true, &text, explicit_media)
                    .then(|| text.clone());
            let finish = compose(&home, text, &files, footer.as_deref(), header.as_deref())?;
            Ok((finish, candidate))
        });
        finish.await
    }

    fn track(&self, sid: &str) -> InflightSessionGuard {
        self.state
            .track_inflight_session(&self.catalog.profile.home, sid)
    }

    /// The session the work runs in.
    async fn session(&self, work: &Work<'_>, fresh: &Fresh) -> Result<String, Failure> {
        if let Place::Beside(child) = work.place {
            return Ok(child.sid.clone());
        }
        let Some(parent) = work.queued.parent.clone() else {
            return Ok(fresh.sid.clone());
        };
        let (mailbox, k) = (self.mailbox.clone(), work.k.to_owned());
        if !blocking(move || Ok(mailbox.owns(&k, &parent)?)).await? {
            return Err(Failure::Internal(
                "a stored child names a session that is not its chat's".to_owned(),
            ));
        }
        Ok(SessionId::fresh().as_str().to_owned())
    }

    /// Bring the store and the route in line before the agent starts: follow
    /// a compression, apply a title that waited for the session, copy the
    /// conversation a stored child starts from. Returns the session to use.
    async fn settle_session(
        &self,
        work: &Work<'_>,
        fresh: &Fresh,
        sid: String,
        store: &Arc<StoreHolder>,
    ) -> Result<String, Failure> {
        if matches!(work.place, Place::Beside(_)) {
            return Ok(sid);
        }
        let (mailbox, store, k) = (self.mailbox.clone(), Arc::clone(store), work.k.to_owned());
        if let Some(parent) = work.queued.parent.clone() {
            let fork = work.queued.fork;
            return blocking(move || {
                if fork && !copy(&store, &parent, &sid)? {
                    return Err(Failure::Notice(NO_CONVERSATION.to_owned()));
                }
                Ok(sid)
            })
            .await;
        }
        let message = &work.queued.event.msg;
        let request = EnsureSessionRequest {
            session_id: SessionId::new(sid.as_str()),
            source: message.platform.clone(),
            parent_session_id: None,
            model: self.model(work, fresh).map(str::to_owned),
            user_id: Some(message.user_id.clone()),
            session_key: Some(k.clone()),
        };
        blocking(move || {
            let tip = continuation(&store, &sid)?;
            if tip != sid {
                if mailbox.adopt(&k, &sid, &tip)? {
                    return Ok(tip);
                }
                // Reset in the meantime: the route decides.
                return Ok(mailbox.route(&k, false)?.as_str().to_owned());
            }
            // The answer matters more than the title.
            if let Err(error) = entitle(&mailbox, &store, &k, &request) {
                log("a title was not applied", &error.to_string());
            }
            Ok(sid)
        })
        .await
    }

    /// The model chosen for this message or this chat, if any.
    fn model<'a>(&self, work: &Work<'a>, fresh: &'a Fresh) -> Option<&'a str> {
        work.queued.model.as_deref().or(fresh.model.as_deref())
    }

    #[expect(clippy::too_many_arguments, reason = "the parts of one agent turn")]
    async fn run(
        &self,
        work: &Work<'_>,
        fresh: &Fresh,
        sid: &str,
        prompt: &str,
        images: &[PathBuf],
        store: &Arc<StoreHolder>,
        preview: Preview,
        speech_outbox: &BoundedSpeechOutbox,
    ) -> Result<UnattendedTurnOutcome, Failure> {
        let (profile, event) = (&self.catalog.profile, &work.queued.event);
        // Approvals are answered in the chat, and so by its session.
        let asks = work.queued.parent.as_deref().unwrap_or(sid);
        let gate: Arc<dyn ChatGate> = Arc::new(PromptGate::new(
            Arc::clone(&self.requests),
            self.out.clone(),
            event.msg.platform.as_str(),
            event.route.clone(),
            Snapshot {
                k: work.k.to_owned(),
                sid: asks.to_owned(),
                generation: work.generation(),
                actor: event.msg.user_id.clone(),
            },
        ));
        let gate = BypassGate::new(gate, &self.mailbox, &fresh.config, event, work.k, asks);
        let preferences: Value = serde_json::from_str(&fresh.settings)
            .map_err(|_| "the chat's settings are not readable".to_owned())?;
        // From here on the turn can be steered and interrupted.
        if let Place::Chat(turn) = work.place
            && !self.live.running(turn, sid).await
        {
            return Err(Failure::Cancelled);
        }
        if work.cancel.is_cancelled() {
            return Err(Failure::Cancelled);
        }
        // T3: the admitted Discord origin for this turn, derived
        // only from the post-admission event's authenticated guild
        // scope and native channel (thread id inside threads). Any
        // other platform, or a missing actor/guild/channel, carries
        // no platform tool authority.
        let thread = (event.route.kind == Kind::Thread)
            .then(|| event.route.thread.as_deref())
            .flatten();
        let discord_origin = DiscordOrigin::from_event_parts(
            event.msg.platform.as_str(),
            event.msg.user_id.as_str(),
            event.route.scope.as_deref(),
            event.route.chat.as_str(),
            thread,
        );
        let outcome = run_chat_turn(ChatTurn {
            home: &profile.home,
            profile: &profile.name,
            python_root: profile.python_root.as_deref(),
            secrets: &fresh.secrets,
            skills: &profile.skills_roots(),
            session: sid,
            source: &event.msg.platform,
            prompt,
            images,
            model: self.model(work, fresh),
            cancel: work.cancel.clone(),
            store: Some(Arc::clone(store)),
            preferences: &preferences,
            steer: Arc::clone(&work.steer),
            observer: Arc::new(preview),
            gate: Arc::new(gate),
            discord_origin,
            speech: Some(speech_outbox.chat_speech()),
        })
        .await;
        if work.cancel.is_cancelled() {
            return Err(Failure::Cancelled);
        }
        Ok(outcome?)
    }

    fn footer(
        &self,
        work: &Work<'_>,
        fresh: &Fresh,
        elapsed: Duration,
    ) -> Result<Option<String>, Failure> {
        let platform = work.queued.event.msg.platform.as_str();
        if !ChatSettings::parse(&fresh.settings)?.footer(&fresh.config, platform) {
            return Ok(None);
        }
        let profile = &self.catalog.profile;
        let model = match self.model(work, fresh) {
            Some(model) => model.to_owned(),
            None => resolve_chat_model(
                &profile.home,
                profile.python_root.as_deref(),
                &fresh.secrets,
            ),
        };
        Ok(footer(&fresh.config, platform, &model, elapsed))
    }

    /// What to show for `answer`, and how the turn ended. Nothing is shown
    /// for a turn that was cancelled up to this moment; from here on only a
    /// stop can still cancel it.
    async fn conclude(
        &self,
        work: &Work<'_>,
        fresh: &Fresh,
        answer: Result<Finish, Failure>,
    ) -> (Option<Finish>, Result<Outcome, String>) {
        let cancelled = (None, Ok(Outcome::Cancelled));
        if let Place::Chat(turn) = work.place
            && !self.live.finishing(turn).await
        {
            return cancelled;
        }
        if work.cancel.is_cancelled() {
            return cancelled;
        }
        let (finish, result) = match answer {
            Ok(finish) => (finish, Ok(Outcome::Done)),
            Err(Failure::Cancelled) => return cancelled,
            Err(failure) => {
                let text = match failure {
                    Failure::Notice(text) => text,
                    failure => {
                        log("a turn failed", cause(&failure));
                        TURN_FAILED.to_owned()
                    }
                };
                let shown = format!("{}{text}", work.header(false).unwrap_or_default());
                (Finish::Error(shown), Err(text))
            }
        };
        match self.hushed(work.k, fresh).await {
            Ok(false) => (Some(finish), result),
            Ok(true) => (Some(Finish::Silent), result),
            Err(error) => {
                // An answer too many is better than one that is lost.
                log("the chat's settings could not be read", &error);
                (Some(finish), result)
            }
        }
    }

    /// Whether the chat was muted while the turn ran. A chat that was muted
    /// before only admits what asks for an answer, and gets it.
    async fn hushed(&self, k: &str, fresh: &Fresh) -> Result<bool, String> {
        let (mailbox, k) = (self.mailbox.clone(), k.to_owned());
        let settings = blocking(move || Ok(mailbox.settings(&k)?)).await;
        let settings = settings.map_err(|error| cause(&error).to_owned())?;
        let muted = |json: &str| Ok::<_, String>(ChatSettings::parse(json)?.muted(seconds()));
        Ok(muted(&settings)? && !muted(&fresh.settings)?)
    }

    fn closing(&self) -> bool {
        *self.shutdown.borrow()
    }

    /// Settle the last turn before shutdown, when more is waiting, without
    /// taking the next one: a message that was taken is never run again.
    /// `false` leaves it to the usual way. A steer the turn did not read
    /// becomes uncertain at the next start.
    async fn leave(&self, turn: &Turn, outcome: Outcome) -> bool {
        let (mailbox, k, seq) = (self.mailbox.clone(), turn.k.clone(), turn.seq);
        let state = match outcome {
            Outcome::Done => "done",
            Outcome::Failed => "failed",
            Outcome::Cancelled => "cancelled",
        };
        let left = blocking(move || {
            if mailbox.waiting(&k)?.is_none() {
                return Ok(false);
            }
            mailbox.finish(seq, state)?;
            Ok(true)
        });
        left.await.unwrap_or_else(|error| {
            log("a turn was not settled before shutdown", cause(&error));
            false
        })
    }

    /// Wait before a mailbox step is tried again. It is needed for anything
    /// the chat does next, so it is tried until it works or the daemon ends.
    async fn wait(&self, retry: &mut Retry, what: &str, error: &str) {
        log(&format!("could not {what}; trying again"), error);
        let mut shutdown = self.shutdown.clone();
        tokio::select! {
            () = tokio::time::sleep(retry.next()) => {}
            // The caller looks at the flag itself. Without a sender it
            // never comes, and the wait is over a little early.
            _ = shutdown.wait_for(|closing| *closing) => {}
        }
    }
}

/// Growing waits between attempts.
struct Retry(Duration);

impl Default for Retry {
    fn default() -> Self {
        Self(RETRY_FIRST)
    }
}

impl Retry {
    fn next(&mut self) -> Duration {
        let wait = self.0;
        self.0 = (wait * 4).min(RETRY_LONGEST);
        wait
    }
}

fn unstreamed() -> StreamConfig {
    StreamConfig {
        enabled: false,
        ..StreamConfig::default()
    }
}

fn kind_name(kind: Kind) -> &'static str {
    match kind {
        Kind::Dm => "dm",
        Kind::Group => "group",
        Kind::Channel => "channel",
        Kind::Thread => "thread",
    }
}

/// `work`, unless the turn is cancelled first.
async fn uncancelled<T>(
    cancel: &CancellationToken,
    work: impl Future<Output = T>,
) -> Result<T, Failure> {
    tokio::select! {
        biased;
        () = cancel.cancelled() => Err(Failure::Cancelled),
        done = work => Ok(done),
    }
}

/// Run `step`, which reads files or a database, off the reactor.
async fn blocking<T: Send + 'static>(
    step: impl FnOnce() -> Result<T, Failure> + Send + 'static,
) -> Result<T, Failure> {
    tokio::task::spawn_blocking(step)
        .await
        .map_err(|_| Failure::Internal("a blocking step failed".to_owned()))?
}

fn cause(failure: &Failure) -> &str {
    match failure {
        Failure::Cancelled => "cancelled",
        Failure::Notice(cause) | Failure::Internal(cause) => cause,
    }
}

/// Log `cause` without credentials. A provider's error can repeat a request.
fn log(what: &str, cause: &str) {
    let cause = RegexSecretScanner::new().redact_text(cause);
    let cause = inline(&cause, LOG_MAX_CHARS);
    eprintln!("{LOG}: {what}: {cause}");
}

/// `raw` on one line, without invisible characters, at most `max` long.
fn inline(raw: &str, max: usize) -> String {
    let visible: String = raw
        .chars()
        .filter(|c| c.is_whitespace() || !(c.is_control() || is_invisible(*c)))
        .collect();
    let text = visible.split_whitespace().collect::<Vec<_>>().join(" ");
    match text.char_indices().nth(max) {
        Some((end, _)) => format!("{}...", &text[..end]),
        None => text,
    }
}

fn is_invisible(c: char) -> bool {
    matches!(c, '\u{200b}'..='\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2060}'..='\u{2069}'
        | '\u{feff}' | '\u{fff9}'..='\u{fffc}')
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

// ----------------------------------------------------------------- session

/// The session that continues `sid` now: itself, or the end of the chain of
/// compressions that started from it.
fn continuation(store: &StoreHolder, sid: &str) -> StoreResult<String> {
    store.with_connection(|conn| {
        let mut chain = vec![sid.to_owned()];
        loop {
            let last = &chain[chain.len() - 1];
            let mut found = conn.prepare(CONTINUATION)?;
            let mut rows = found.query([last])?;
            let next: Option<String> = match rows.next()? {
                Some(row) => Some(row.get(0)?),
                None => None,
            };
            match next {
                Some(next) if !chain.contains(&next) => chain.push(next),
                // A chain that returns to itself is damaged: stay.
                Some(_) => return Ok(sid.to_owned()),
                None => return Ok(last.clone()),
            }
        }
    })
}

/// Give the session of `request` the title that waited for it.
fn entitle(
    mailbox: &Mailbox,
    store: &StoreHolder,
    k: &str,
    request: &EnsureSessionRequest,
) -> StoreResult<()> {
    let sid = &request.session_id;
    let Some(title) = mailbox.pending_title(k, sid.as_str())? else {
        return Ok(());
    };
    store.ensure_session(request)?;
    let taken: bool = store.with_connection(|conn| {
        Ok(
            conn.query_row(TITLE_TAKEN, [title.as_str(), sid.as_str()], |row| {
                row.get(0)
            })?,
        )
    })?;
    if taken {
        log("a title was not applied", "another session has it");
    } else {
        store.set_session_title(sid, &title)?;
    }
    mailbox.clear_pending_title(k, sid.as_str())
}

/// Copy `parent` up to its last finished answer into the new session `sid`.
/// `false` when there is none.
fn copy(store: &StoreHolder, parent: &str, sid: &str) -> StoreResult<bool> {
    let tail: Option<i64> = store
        .with_connection(|conn| Ok(conn.query_row(SETTLED_TAIL, [parent], |row| row.get(0))?))?;
    if tail.is_some() {
        store.fork_session(&SessionId::new(parent), &SessionId::new(sid), None, tail)?;
    }
    Ok(tail.is_some())
}

// ------------------------------------------------------------------ answer

/// Settle one turn's speech outbox (plan 07 S14): a completed turn
/// delivers its pending list once, to the original event, under
/// the turn's obligation id; every other outcome discards the
/// list. A delivery refusal is logged without attachment bytes.
#[allow(
    clippy::too_many_arguments,
    reason = "the parts of one turn settlement"
)]
async fn settle_speech_outbox(
    out: &Outbox,
    outbox: &BoundedSpeechOutbox,
    result: &Result<Outcome, String>,
    event: &Event,
    profile: &str,
    generation: u64,
    base_id: &str,
    cancel: &CancellationToken,
) {
    match result {
        Ok(Outcome::Done) => {
            if let Err(error) =
                deliver_speech(out, outbox, event, profile, generation, base_id, cancel).await
            {
                log("speech was not delivered", &error);
            }
        }
        _ => outbox.discard(),
    }
}

/// The text and the files of a finished turn. Without a text the files are
/// the answer, unless the turn was interrupted.
fn deliverable(
    outcome: &UnattendedTurnOutcome,
    artifacts: &Artifacts,
    home: &Path,
) -> Result<(String, Vec<Artifact>), Failure> {
    let files = artifacts.verified(home);
    match outcome.require_completed_text() {
        Ok(text) => Ok((text, files)),
        Err(_) if !outcome.interrupted && outcome.text.trim().is_empty() && !files.is_empty() => {
            Ok((String::new(), files))
        }
        Err(reason) => Err(Failure::Internal(reason)),
    }
}

/// What to send for the answer `text` of a turn that made `files`.
///
/// The text is split from its attachments once, here. A generated file the
/// answer does not attach itself is added, as long as it attaches nothing
/// at all. The footer belongs to words, not to a file alone.
fn compose(
    home: &Path,
    mut text: String,
    files: &[Artifact],
    footer: Option<&str>,
    header: Option<&str>,
) -> Result<Finish, Failure> {
    if text.trim().is_empty() {
        if files.is_empty() {
            return Err(Failure::Internal("the answer is blank".to_owned()));
        }
    } else if is_silent(&text) {
        return Ok(Finish::Silent);
    }
    for Artifact { named, path } in files {
        // The model knows a file by the name its tool gave it.
        if let Some(path) = path.to_str().filter(|path| *path != named.as_str()) {
            text = text.replace(named.as_str(), path);
        }
    }
    if !text.contains(MEDIA_TAG) {
        for file in files.iter().take(media::MAX_FILES) {
            text.push_str(&format!("\n{MEDIA_TAG}\"{}\"", file.path.display()));
        }
    }
    let paths: Vec<PathBuf> = files.iter().map(|file| file.path.clone()).collect();
    let (mut text, parts) = media::extract(home, &text, &paths)?;
    if !text.trim().is_empty()
        && let Some(footer) = footer
    {
        text = format!("{}\n\n{footer}", text.trim_end());
    }
    if let Some(header) = header {
        text.insert_str(0, header);
    }
    Ok(if parts.is_empty() {
        Finish::Reply(text)
    } else {
        Finish::Attached(text, parts)
    })
}

/// The line under an answer: the configured fields that are known. How full
/// the context is, is not known here, so `context_pct` is left out, like a
/// field nobody knows.
fn footer(config: &Value, platform: &str, model: &str, elapsed: Duration) -> Option<String> {
    fn fields(section: Option<&Value>) -> Option<Vec<&str>> {
        let fields = section?.get("runtime_footer")?.get("fields")?.as_array()?;
        let fields: Vec<&str> = fields.iter().filter_map(Value::as_str).collect();
        (!fields.is_empty()).then_some(fields)
    }
    let display = config.get("display");
    let own = display.and_then(|display| display.get("platforms")?.get(platform));
    let fields = fields(own)
        .or_else(|| fields(display))
        .unwrap_or_else(|| FOOTER_FIELDS.to_vec());
    let shown: Vec<String> = fields
        .into_iter()
        .filter_map(|field| match field {
            "model" => model.rsplit('/').next().map(str::to_owned),
            "cwd" => working_directory(),
            "latency" => Some(latency(elapsed)),
            _ => None,
        })
        .filter(|value| !value.is_empty())
        .collect();
    (!shown.is_empty()).then(|| shown.join(FOOTER_SEPARATOR))
}

/// The directory the agent's tools work in, `~` for the user's home.
fn working_directory() -> Option<String> {
    let path = std::env::current_dir().ok()?;
    let home = std::env::var_os("HOME").filter(|home| !home.is_empty());
    let inside = home.and_then(|home| path.strip_prefix(home).ok().map(Path::to_path_buf));
    Some(match inside {
        Some(rest) if rest.as_os_str().is_empty() => "~".to_owned(),
        Some(rest) => format!("~/{}", rest.display()),
        None => path.display().to_string(),
    })
}

fn latency(elapsed: Duration) -> String {
    match elapsed.as_secs() {
        0 => "<1s".to_owned(),
        seconds @ 1..60 => format!("{seconds}s"),
        seconds => format!("{}m{:02}s", seconds / 60, seconds % 60),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, HashSet, VecDeque};
    use std::sync::Mutex;

    use async_trait::async_trait;
    use axum::extract::State;
    use axum::http::{StatusCode, header};
    use axum::response::IntoResponse;
    use hermes_agent::TurnObserver;
    use hermes_agent::turn_factory::ProcessEnvSnapshot;
    use hermes_gateway::admission::PlatformAdmission;
    use hermes_gateway::{
        AdapterCapabilities, AdapterError, AdapterRegistry, InboundMessage, MediaMessage,
        MediaSource, OutboundMessage, PlatformAdapter, ReceiptId,
    };
    use serde_json::json;
    use tokio::sync::Notify;

    use super::*;
    use crate::chat_access::ReplyMode;
    #[cfg(unix)]
    use crate::commands::{Command, Effect};
    use crate::cron_ticker::ProfileInfo;
    use crate::delivery::{Outbox, Part};
    use crate::messaging::approvals::Requests;
    use crate::messaging::busy::{Action, Admitted, Arrival, Live, Mode, Stop};
    use crate::platforms::{Catalog, DmRule};
    use crate::state::RuntimeState;

    const PLATFORM: &str = "telegram";
    const USER: &str = "71";
    const PNG: &[u8] = b"\x89PNG\r\n\x1a\n0000IHDR";
    /// Longest a test waits for something that must happen.
    const PATIENCE: Duration = Duration::from_secs(60);

    // ---------------------------------------------------- scripted model

    /// What the model answers to one request.
    enum Step {
        Say(&'static str),
        Call(&'static str, Value),
        /// Announce the request and answer once released.
        Hold(&'static str),
        Refuse(&'static str),
    }

    #[derive(Default)]
    struct Model {
        script: Mutex<VecDeque<Step>>,
        seen: Mutex<Vec<Value>>,
        asked: Notify,
        release: Notify,
    }

    async fn answer(State(model): State<Arc<Model>>, body: String) -> axum::response::Response {
        let request: Value = serde_json::from_str(&body).unwrap();
        let streamed = request["stream"] == true;
        model.seen.lock().unwrap().push(request);
        let step = model.script.lock().unwrap().pop_front();
        let (message, reason) = match step {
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
            Some(Step::Refuse(text)) => {
                return (StatusCode::UNAUTHORIZED, text).into_response();
            }
            None => (json!({"content": "unscripted"}), "stop"),
        };
        if !streamed {
            let mut message = message;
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

        fn requests(&self) -> Vec<Value> {
            self.seen.lock().unwrap().clone()
        }

        /// The roles and texts of request `at`.
        fn rows(&self, at: usize) -> Vec<(String, String)> {
            let requests = self.requests();
            let rows = requests[at]["messages"].as_array().unwrap();
            let text = |row: &Value| row["content"].as_str().unwrap_or_default().to_owned();
            rows.iter()
                .map(|row| (row["role"].as_str().unwrap().to_owned(), text(row)))
                .collect()
        }
    }

    // ----------------------------------------------------------- adapter

    #[derive(Debug, Clone, PartialEq)]
    enum Sent {
        Text(String),
        Media(Vec<u8>, Option<String>),
    }

    #[derive(Default)]
    struct Wire {
        sent: Mutex<Vec<Sent>>,
        refuse: std::sync::atomic::AtomicBool,
        typed: Notify,
    }

    #[async_trait]
    impl PlatformAdapter for Wire {
        fn platform(&self) -> &str {
            PLATFORM
        }
        async fn send(&self, msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
            if self.refuse.load(std::sync::atomic::Ordering::SeqCst) {
                return Err(AdapterError::unsupported(PLATFORM, "send"));
            }
            let mut sent = self.sent.lock().unwrap();
            sent.push(Sent::Text(msg.text.clone()));
            Ok(format!("m{}", sent.len()))
        }
        async fn next_inbound(&self) -> Option<InboundMessage> {
            None
        }
        fn capabilities(&self) -> AdapterCapabilities {
            AdapterCapabilities {
                media_send: true,
                typing: true,
                ..AdapterCapabilities::text_only()
            }
        }
        async fn send_media(&self, msg: &MediaMessage) -> Result<ReceiptId, AdapterError> {
            let MediaSource::Bytes(bytes) = &msg.source else {
                panic!("only verified bytes are sent");
            };
            let mut sent = self.sent.lock().unwrap();
            sent.push(Sent::Media(bytes.clone(), msg.caption.clone()));
            Ok(format!("m{}", sent.len()))
        }
        async fn send_typing(&self, _chat: &str) -> Result<(), AdapterError> {
            self.typed.notify_one();
            Ok(())
        }
    }

    // --------------------------------------------------------------- rig

    struct Rig {
        home: tempfile::TempDir,
        chats: Arc<ChatHandler>,
        wire: Arc<Wire>,
        model: Arc<Model>,
        _stop: crate::ShutdownSender,
        _actions: tokio::sync::mpsc::Receiver<crate::commands::OperatorAction>,
    }

    fn key(chat: &str) -> String {
        let chat = format!("agent:main:{PLATFORM}:dm:{chat}");
        json!([PLATFORM, "main", chat, "dm", null, null]).to_string()
    }

    /// A direct message of [`USER`] in chat `chat`; `id` is its event id.
    fn message(chat: &str, id: &str, text: &str) -> Queued {
        let mut event = Event::legacy(InboundMessage {
            platform: PLATFORM.to_owned(),
            chat_id: chat.to_owned(),
            user_id: USER.to_owned(),
            text: text.to_owned(),
            message_id: Some(id.to_owned()),
            timestamp: 1_000.0,
        });
        event.route.kind = Kind::Dm;
        Queued {
            event,
            model: None,
            parent: None,
            fork: false,
        }
    }

    async fn rig(script: Vec<Step>) -> Rig {
        rig_with(script, "").await
    }

    async fn rig_with(script: Vec<Step>, config: &str) -> Rig {
        let (model, base) = Model::serve(script).await;
        let home = tempfile::tempdir().unwrap();
        let dotenv = format!("OPENAI_API_KEY=chat-test-key\nHERMES_LLM_BASE_URL={base}\n");
        std::fs::write(home.path().join(".env"), dotenv).unwrap();
        std::fs::write(home.path().join("config.yaml"), config).unwrap();
        let wire = Arc::new(Wire::default());
        let mut registry = AdapterRegistry::new();
        registry.register_shared(wire.clone()).unwrap();
        let registry = Arc::new(registry);
        let binding = Binding {
            adapter: wire.clone(),
            account: "main".to_owned(),
            webhook: None,
            admission: PlatformAdmission::allow_users([USER]),
            home: None,
            require_mention: false,
            group_users: HashSet::new(),
            dm: DmRule::Pair,
            reply: ReplyMode::Off,
        };
        let mailbox = Mailbox::open(home.path()).unwrap();
        let (stop, shutdown) = crate::shutdown_pair();
        let (actions, host) = tokio::sync::mpsc::channel(1);
        let chats = Arc::new(ChatHandler {
            catalog: Arc::new(Catalog {
                profile: ProfileInfo {
                    name: "default".to_owned(),
                    home: home.path().to_path_buf(),
                    root: home.path().to_path_buf(),
                    python_root: None,
                },
                registry: Arc::clone(&registry),
                bindings: BTreeMap::from([(PLATFORM.to_owned(), binding)]),
            }),
            env: Arc::new(ProcessEnvSnapshot::from_vars(std::iter::empty::<(
                &str,
                &str,
            )>())),
            state: Arc::new(RuntimeState::new(1, home.path().to_path_buf())),
            mailbox: mailbox.clone(),
            live: Arc::new(Live::new(0.0)),
            requests: Arc::new(Requests::new()),
            out: Outbox::new(registry, mailbox),
            shutdown,
            actions,
            permits: Arc::new(tokio::sync::Semaphore::new(4)),
            store: Arc::default(),
        });
        Rig {
            home,
            chats,
            wire,
            model,
            _stop: stop,
            _actions: host,
        }
    }

    impl Rig {
        async fn offer(&self, chat: &str, mode: Mode, queued: Queued) -> Admitted {
            let id = json!([PLATFORM, "main", chat, queued.event.event_id]).to_string();
            let arrival = Arrival {
                k: key(chat),
                id,
                mode,
                queued,
                now: 1_000.0,
            };
            let accepted = self.chats.live.accept(&self.chats.mailbox, arrival).await;
            accepted.unwrap()
        }

        /// Accept a message that must start a worker, and start it.
        async fn start(&self, chat: &str, queued: Queued) -> tokio::task::JoinHandle<()> {
            let admitted = self.offer(chat, Mode::Queue, queued).await;
            assert_eq!(admitted.action, Action::Start);
            tokio::spawn(Arc::clone(&self.chats).work(admitted.lease.unwrap()))
        }

        /// Have a message of chat A answered, with all that waits behind it.
        async fn ask(&self, id: &str, text: &str) {
            finished(self.start("A", message("A", id, text)).await).await;
        }

        fn sent(&self) -> Vec<Sent> {
            self.wire.sent.lock().unwrap().clone()
        }

        fn texts(&self) -> Vec<String> {
            let text = |sent: Sent| match sent {
                Sent::Text(text) => text,
                Sent::Media(_, caption) => panic!("a file was sent: {caption:?}"),
            };
            self.sent().into_iter().map(text).collect()
        }

        fn sid(&self, chat: &str) -> String {
            let sid = self.chats.mailbox.route(&key(chat), false).unwrap();
            sid.as_str().to_owned()
        }

        fn states(&self) -> Vec<String> {
            let state = |seq| self.chats.mailbox.state(seq).unwrap();
            (1..).map_while(state).collect()
        }

        fn store(&self) -> StoreHolder {
            StoreHolder::open_own_db(&self.home.path().join("state.db")).unwrap()
        }

        fn inflight(&self) -> usize {
            let state = &self.chats.state;
            state.inflight_session_ids_for(self.home.path()).len()
        }

        /// A file the image generator could have made.
        fn generated(&self, name: &str) -> PathBuf {
            let dir = self.home.path().canonicalize().unwrap();
            let dir = dir.join("cache/generated/images");
            std::fs::create_dir_all(&dir).unwrap();
            let path = dir.join(name);
            std::fs::write(&path, PNG).unwrap();
            path
        }
    }

    async fn finished(worker: tokio::task::JoinHandle<()>) {
        let ended = tokio::time::timeout(PATIENCE, worker).await;
        ended.expect("the worker ends").expect("the worker lives");
    }

    async fn within(what: &str, done: impl Future<Output = ()>) {
        let waited = tokio::time::timeout(PATIENCE, done).await;
        waited.unwrap_or_else(|_| panic!("waited too long for {what}"));
    }

    fn said(texts: &[&str]) -> Vec<String> {
        texts.iter().map(|text| (*text).to_owned()).collect()
    }

    // ------------------------------------------------------------- tests

    #[tokio::test]
    async fn worker_history() {
        let rig = rig(vec![Step::Say("It is blue."), Step::Say("You did.")]).await;
        rig.ask("1", "What colour is the sky?").await;
        rig.ask("2", "Who asked?").await;

        assert_eq!(rig.texts(), said(&["It is blue.", "You did."]));
        let rows = rig.model.rows(1);
        let roles: Vec<&str> = rows.iter().map(|(role, _)| role.as_str()).collect();
        assert_eq!(roles, ["system", "user", "assistant", "user"]);
        assert_eq!(rows[1].1, "What colour is the sky?");
        assert_eq!(rows[2].1, "It is blue.");
        assert_eq!(rows[3].1, "Who asked?");
        assert_eq!(rig.states(), ["done", "done"]);

        // Another chat of the profile shares nothing of it.
        assert_ne!(rig.sid("A"), rig.sid("B"));
        assert_eq!(rig.inflight(), 0);
        assert!(
            rig.chats.store.current().await.is_none(),
            "no turn, no store"
        );
    }

    #[tokio::test]
    async fn worker_cancel() {
        let script = vec![Step::Hold("too late"), Step::Say("fresh")];
        let rig = rig(script).await;
        let worker = rig.start("A", message("A", "1", "Slow one")).await;
        within("the question", rig.model.asked.notified()).await;
        let sid = rig.sid("A");
        let chats = &rig.chats;
        assert!(chats.state.has_inflight_session(rig.home.path(), &sid));
        assert!(
            chats.store.current().await.is_some(),
            "a command shares the turn's store"
        );

        let stop = json!([PLATFORM, "main", "A", "stop"]).to_string();
        let k = key("A");
        let stopped = chats.live.stop(&chats.mailbox, &k, &stop, 1_001.0).await;
        assert!(matches!(stopped, Ok(Stop::Stopped { .. })));
        rig.model.release.notify_one();
        finished(worker).await;

        assert_eq!(rig.sent(), [], "a late answer is not delivered");
        assert_eq!(rig.states()[0], "cancelled");
        assert_eq!(rig.inflight(), 0);
        assert_eq!(chats.requests.pending(), 0);
        assert!(chats.live.view(&key("A")).await.is_none());

        // The conversation goes on as before.
        rig.ask("2", "Again").await;
        assert_eq!(rig.texts(), ["fresh"]);
        assert_eq!(rig.sid("A"), sid);
    }

    #[tokio::test]
    async fn worker_interrupt_runs_the_next_message() {
        let script = vec![Step::Hold("too late"), Step::Say("second")];
        let rig = rig(script).await;
        let worker = rig.start("A", message("A", "1", "First")).await;
        within("the question", rig.model.asked.notified()).await;
        let next = message("A", "2", "No, this");
        let admitted = rig.offer("A", Mode::Interrupt, next).await;
        assert_eq!(admitted.action, Action::Interrupted);
        rig.model.release.notify_one();
        finished(worker).await;
        assert_eq!(rig.texts(), ["second"]);
        assert_eq!(rig.states(), ["cancelled", "done"]);
    }

    #[tokio::test]
    async fn worker_steer_is_settled_by_its_receipt() {
        let script = vec![
            Step::Hold("first answer"),
            Step::Say("with the steer"),
            Step::Say("unscripted turn"),
        ];
        let rig = rig(script).await;
        let worker = rig.start("A", message("A", "1", "First")).await;
        within("the question", rig.model.asked.notified()).await;
        let steer = message("A", "2", "Also this");
        let admitted = rig.offer("A", Mode::Steer, steer).await;
        assert_eq!(admitted.action, Action::Steered);
        rig.model.release.notify_one();
        finished(worker).await;
        // Read by the turn or left for the next one, but never unknown.
        assert_eq!(rig.states(), ["done", "done"]);
        let asked = rig.model.requests().len();
        let last = rig.model.rows(asked - 1);
        assert_eq!(last.last().unwrap().1, "Also this");
    }

    #[tokio::test]
    async fn worker_media() {
        // What the generator reports is attached, with or without a tag.
        let rig = rig(vec![]).await;
        let home = rig.home.path();
        let image = rig.generated("cat.png");
        let result = json!({"success": true, "image": image}).to_string();
        let observe = |name: &str, is_error: bool, result: &str| {
            let (preview, _frames) = Preview::new(100);
            preview.on_tool_result_full(name, is_error, "", result, &Value::Null);
            preview.artifacts().verified(home)
        };
        let files = observe("image_generate", false, &result);
        let paths: Vec<_> = files.iter().map(|file| file.path.clone()).collect();
        assert_eq!(paths, std::slice::from_ref(&image));
        let tagged = format!("Here it is.\nMEDIA:{}", image.display());
        for text in [tagged.as_str(), "Here it is.", ""] {
            let finish = compose(home, text.to_owned(), &files, None, None).unwrap();
            let Finish::Attached(text, parts) = finish else {
                panic!("not attached: {finish:?}");
            };
            assert!(text.is_empty() || text.trim() == "Here it is.", "{text:?}");
            let [Part::Media(file, false)] = parts.as_slice() else {
                panic!("one image");
            };
            assert_eq!(file.source, MediaSource::Bytes(PNG.to_vec()));
        }

        // Nothing else is.
        let secret = home.join("cache/secret.png");
        std::fs::write(&secret, PNG).unwrap();
        let named = |path: &Path| json!({"success": true, "image": path}).to_string();
        let url = json!({"success": true, "image": "https://example.com/cat.png"});
        let failed = json!({"success": false, "image": image});
        let video = json!({"success": true, "video": image});
        for (tool, is_error, result) in [
            ("read_file", false, result.clone()),
            ("terminal", false, result.clone()),
            ("image_generate", true, result.clone()),
            ("image_generate", false, failed.to_string()),
            ("image_generate", false, url.to_string()),
            ("image_generate", false, video.to_string()),
            ("video_generate", false, video.to_string()),
            ("image_generate", false, named(&secret)),
            ("image_generate", false, named(&home.join("gone.png"))),
            (
                "image_generate",
                false,
                format!("MEDIA:{}", image.display()),
            ),
        ] {
            assert_eq!(observe(tool, is_error, &result), [], "{tool}: {result}");
        }
        #[cfg(unix)]
        {
            let link = home.join("cache/generated/images/link.png");
            std::os::unix::fs::symlink(&secret, &link).unwrap();
            let link_result = named(&link);
            assert_eq!(
                observe("image_generate", false, &link_result),
                [],
                "image_generate: {link_result}"
            );
        }
    }

    #[tokio::test]
    async fn worker_media_of_another_tool_is_not_sent() {
        let rig = rig(vec![]).await;
        let image = rig.generated("cat.png");
        let note = rig.home.path().join("note.json");
        let result = json!({"success": true, "image": image}).to_string();
        std::fs::write(&note, result).unwrap();
        let tagged: &'static str =
            Box::leak(format!("Done.\nMEDIA:{}", image.display()).into_boxed_str());
        *rig.model.script.lock().unwrap() = VecDeque::from([
            Step::Call("read_file", json!({"path": note})),
            Step::Say(tagged),
        ]);
        rig.ask("1", "Show me the cat").await;
        assert_eq!(rig.model.requests().len(), 2, "the tool ran");
        assert_eq!(rig.texts(), ["Done.\nAttachment unavailable."]);
    }

    #[tokio::test]
    async fn worker_delivers_a_generated_file_once() {
        let rig = rig(vec![]).await;
        let image = rig.generated("cat.png");
        let file = Artifact {
            named: image.to_str().unwrap().to_owned(),
            path: image,
        };
        let home = rig.home.path();
        let finish = compose(home, "Meow.".to_owned(), &[file], None, None).unwrap();
        let (_preview, frames) = Preview::new(100);
        let (done, finished) = tokio::sync::oneshot::channel();
        done.send(finish).unwrap();
        let event = message("A", "1", "Draw a cat").event;
        let pump = Pump::new(StreamConfig::default());
        let receipts = pump.run(
            &event,
            &rig.chats.out,
            ReplyMode::Off,
            "id",
            frames,
            CancellationToken::new(),
            finished,
        );
        assert_eq!(receipts.await.unwrap(), ["m1"]);
        let caption = Some("Meow.".to_owned());
        assert_eq!(rig.sent(), [Sent::Media(PNG.to_vec(), caption)]);
    }

    #[tokio::test]
    async fn worker_failure() {
        let script = vec![Step::Refuse("no credit for sk-secret"), Step::Say("Back.")];
        let rig = rig(script).await;
        let first = rig.offer("A", Mode::Queue, message("A", "1", "Hi")).await;
        let second = rig.offer("A", Mode::Queue, message("A", "2", "Hi?")).await;
        assert_eq!(second.action, Action::Queued);
        let (live, mailbox) = (&rig.chats.live, &rig.chats.mailbox);
        let lease = first.lease.unwrap();
        let turn = live.begin(mailbox, &lease).await.unwrap().unwrap();
        let sid = rig.sid("A");

        let failed = rig.chats.run_one(&turn).await;
        assert_eq!(failed, Err(TURN_FAILED.to_owned()));
        assert_eq!(rig.texts(), [TURN_FAILED]);
        assert!(!rig.chats.state.has_inflight_session(rig.home.path(), &sid));
        assert_eq!(rig.sid("A"), sid);
        drop(lease);

        // The message behind a failed one is answered.
        let third = rig.start("B", message("B", "3", "Hello")).await;
        finished(third).await;
        assert_eq!(rig.texts(), [TURN_FAILED, "Back."]);
    }

    #[tokio::test]
    async fn worker_goes_on_after_a_failed_turn() {
        let rig = rig(vec![Step::Refuse("boom"), Step::Say("Back.")]).await;
        let first = rig.offer("A", Mode::Queue, message("A", "1", "Hi")).await;
        rig.offer("A", Mode::Queue, message("A", "2", "Hi?")).await;
        let worker = Arc::clone(&rig.chats).work(first.lease.unwrap());
        within("both turns", worker).await;
        assert_eq!(rig.texts(), [TURN_FAILED, "Back."]);
        assert_eq!(rig.states(), ["failed", "done"]);
        assert!(rig.chats.live.view(&key("A")).await.is_none());
    }

    #[tokio::test]
    async fn worker_delivery_failure_does_not_run_the_model_again() {
        let rig = rig(vec![Step::Say("Lost."), Step::Say("Seen.")]).await;
        let refuse = &rig.wire.refuse;
        refuse.store(true, std::sync::atomic::Ordering::SeqCst);
        rig.ask("1", "Hi").await;
        refuse.store(false, std::sync::atomic::Ordering::SeqCst);
        assert_eq!(rig.states(), ["done"]);
        rig.ask("2", "Hi?").await;
        assert_eq!(rig.texts(), ["Seen."]);
        assert_eq!(rig.model.requests().len(), 2);
    }

    #[tokio::test]
    async fn worker_silence_and_blank_answers() {
        let rig = rig_with(
            vec![Step::Say("NO_REPLY"), Step::Say("Hi.")],
            "display:\n  runtime_footer:\n    enabled: true\n    fields: [model]\n",
        )
        .await;
        rig.ask("1", "Nothing to say?").await;
        assert_eq!(rig.sent(), [], "not even a footer");
        rig.ask("2", "Hello").await;
        assert_eq!(rig.texts(), ["Hi.\n\ngpt-4o-mini"]);
        assert_eq!(rig.states(), ["done", "done"]);

        let home = rig.home.path();
        assert!(compose(home, " \n".to_owned(), &[], None, None).is_err());
    }

    #[tokio::test]
    async fn worker_mute_during_a_turn_silences_it() {
        let rig = rig(vec![Step::Hold("psst"), Step::Say("loud")]).await;
        let worker = rig.start("A", message("A", "1", "Tell me")).await;
        within("the question", rig.model.asked.notified()).await;
        let mailbox = &rig.chats.mailbox;
        mailbox
            .set_settings(&key("A"), r#"{"mute_until": -1}"#)
            .unwrap();
        rig.model.release.notify_one();
        finished(worker).await;
        assert_eq!(rig.sent(), []);
        assert_eq!(rig.states(), ["done"]);
        // What a muted chat still admits is answered: only a command is.
        rig.ask("2", "a command's prompt").await;
        assert_eq!(rig.texts(), ["loud"]);
    }

    #[tokio::test]
    async fn worker_rejects_malformed_and_revoked_messages() {
        let rig = rig(vec![Step::Say("Hi.")]).await;
        // The event names another chat than its route.
        let mut astray = message("A", "1", "Hi");
        astray.event.route.chat = "Z".to_owned();
        finished(rig.start("A", astray).await).await;
        // There is nothing in it.
        finished(rig.start("A", message("A", "2", " ")).await).await;
        // Its platform is not one of this profile.
        let mut foreign = message("A", "3", "Hi");
        foreign.event.msg.platform = "matrix".to_owned();
        finished(rig.start("A", foreign).await).await;
        // Its sender is not admitted, or not any more. A denied sender gets
        // no pairing code here: that is for intake.
        let mut stranger = message("A", "4", "Hi");
        stranger.event.msg.user_id = "72".to_owned();
        finished(rig.start("A", stranger).await).await;

        assert_eq!(rig.sent(), []);
        assert_eq!(rig.model.requests().len(), 0);
        assert_eq!(rig.states(), ["failed"; 4]);
        rig.ask("5", "Hi").await;
        assert_eq!(rig.texts(), ["Hi."]);
    }

    #[tokio::test]
    async fn worker_skips_an_unreadable_envelope() {
        let rig = rig(vec![Step::Say("Hi.")]).await;
        let (k, mailbox) = (key("A"), &rig.chats.mailbox);
        let id = json!([PLATFORM, "main", "A", "0"]).to_string();
        mailbox.enqueue(&k, &id, b"{\"event\": 1}", 1_000).unwrap();
        rig.ask("1", "Hi").await;
        assert_eq!(rig.texts(), ["Hi."]);
        assert_eq!(rig.states(), ["failed", "done"]);
    }

    #[tokio::test]
    async fn worker_seat_fits_chat_and_account() {
        let rig = rig(vec![]).await;
        let mut queued = message("-5", "1", "Hi");
        queued.event.route.kind = Kind::Group;
        let seat = |account: &str, chat: &str, kind: &str, queued: &Queued| {
            let k = json!([PLATFORM, account, chat, kind, null, null]).to_string();
            rig.chats.seat(&k, queued).is_some()
        };
        // A group's members may or may not share the conversation.
        let own = format!("agent:main:{PLATFORM}:group:-5:{USER}");
        let shared = format!("agent:main:{PLATFORM}:group:-5");
        assert!(seat("main", &own, "group", &queued));
        assert!(seat("main", &shared, "group", &queued));
        assert!(!seat("other", &shared, "group", &queued), "another bot");
        assert!(!seat("main", &shared, "dm", &queued));
        let stranger = format!("agent:main:{PLATFORM}:group:-5:72");
        assert!(!seat("main", &stranger, "group", &queued));
        let other = format!("agent:work:{PLATFORM}:group:-5");
        assert!(!seat("main", &other, "group", &queued), "another profile");
        assert!(rig.chats.seat("not a key", &queued).is_none());
        queued.event.callback = Some(("1".to_owned(), "ea:once:1".to_owned()));
        assert!(!seat("main", &shared, "group", &queued));
    }

    #[tokio::test]
    async fn worker_global_grants_admit() {
        let rig = rig(vec![Step::Say("Hi.")]).await;
        let dotenv = rig.home.path().join(".env");
        let mut secrets = std::fs::read_to_string(&dotenv).unwrap();
        secrets.push_str("GATEWAY_ALLOWED_USERS=77,72\n");
        std::fs::write(&dotenv, secrets).unwrap();
        let mut guest = message("A", "1", "Hi");
        guest.event.msg.user_id = "72".to_owned();
        finished(rig.start("A", guest).await).await;
        assert_eq!(rig.texts(), ["Hi."]);
    }

    #[tokio::test]
    async fn worker_store_is_shared_and_checked() {
        let home = tempfile::tempdir().unwrap();
        let cache = StoreCache::default();
        let (first, second) = tokio::join!(cache.open(home.path()), cache.open(home.path()));
        let (first, second) = (first.ok().unwrap(), second.ok().unwrap());
        assert!(Arc::ptr_eq(&first, &second));
        let other = tempfile::tempdir().unwrap();
        assert!(
            matches!(cache.open(other.path()).await, Err(Failure::Internal(_))),
            "a store of another profile is refused"
        );
        drop((first, second));
        assert!(cache.current().await.is_none());
        assert!(cache.open(other.path()).await.is_ok());
    }

    #[tokio::test]
    async fn worker_busy_store_keeps_the_session() {
        let rig = rig(vec![Step::Say("Hi.")]).await;
        let sid = rig.sid("A");
        let other = rig.store();
        rig.ask("1", "Hi").await;
        assert_eq!(rig.texts(), [STORE_BUSY]);
        assert_eq!(rig.states(), ["failed"]);
        assert_eq!(rig.sid("A"), sid);
        assert_eq!(rig.model.requests().len(), 0);
        drop(other);
        rig.ask("2", "Hi").await;
        assert_eq!(rig.texts(), [STORE_BUSY, "Hi."]);
        assert_eq!(rig.sid("A"), sid);
    }

    #[tokio::test]
    async fn worker_chat_choices_reach_the_turn() {
        let script = vec![Step::Say("a"), Step::Say("b"), Step::Say("c")];
        let rig = rig(script).await;
        let (mailbox, k) = (&rig.chats.mailbox, key("A"));
        let old = rig.sid("A");
        mailbox.rotate(&k, &old, Some("Trip")).unwrap().unwrap();
        mailbox.set_model(&k, Some("chat-model")).unwrap();
        rig.ask("1", "Hi").await;
        let mut once = message("A", "2", "Hi");
        once.model = Some("once-model".to_owned());
        finished(rig.start("A", once).await).await;
        rig.ask("3", "Hi").await;

        let requests = rig.model.requests();
        let models: Vec<_> = requests.iter().map(|r| r["model"].clone()).collect();
        assert_eq!(models, ["chat-model", "once-model", "chat-model"]);
        let sid = rig.sid("A");
        assert_eq!(mailbox.pending_title(&k, &sid).unwrap(), None);
        let title: String = rig
            .store()
            .with_connection(|conn| {
                let sql = "SELECT title FROM sessions WHERE id = ?1";
                Ok(conn.query_row(sql, [&sid], |row| row.get(0))?)
            })
            .unwrap();
        assert_eq!(title, "Trip");
    }

    #[tokio::test]
    async fn worker_follows_a_verified_continuation() {
        let rig = rig(vec![Step::Say("Hi.")]).await;
        let sid = rig.sid("A");
        {
            let store = rig.store();
            let session = |id: &str, parent: Option<&str>| EnsureSessionRequest {
                session_id: SessionId::new(id),
                source: PLATFORM.to_owned(),
                parent_session_id: parent.map(SessionId::new),
                model: None,
                user_id: None,
                session_key: None,
            };
            SessionRepo::ensure_session(&store, &session(&sid, None)).unwrap();
            for child in ["branch", "tip"] {
                SessionRepo::ensure_session(&store, &session(child, Some(&sid))).unwrap();
            }
            store
                .with_connection(|conn| {
                    conn.execute(
                        "UPDATE sessions SET end_reason = 'compression', ended_at = 1 WHERE id = ?1",
                        [&sid],
                    )?;
                    conn.execute(
                        "UPDATE sessions SET model_config = json_object('_branched_from', ?1) \
                         WHERE id = 'branch'",
                        [&sid],
                    )?;
                    Ok(())
                })
                .unwrap();
        }
        rig.ask("1", "Hi").await;
        assert_eq!(rig.texts(), ["Hi."]);
        assert_eq!(rig.sid("A"), "tip");
    }

    #[tokio::test]
    async fn worker_drives_what_waited_during_a_compression() {
        let rig = rig(vec![Step::Say("Now.")]).await;
        let (live, mailbox) = (&rig.chats.live, &rig.chats.mailbox);
        let held = live.reserve(mailbox, &key("A"), 1_000.0).await;
        let held = held.unwrap().unwrap();
        let waiting = rig.offer("A", Mode::Queue, message("A", "1", "Hi")).await;
        assert_eq!(waiting.action, Action::Queued);
        Arc::clone(&rig.chats).drive(key("A")).await;
        assert_eq!(rig.sent(), [], "the chat has an owner");
        drop(held);
        within(
            "the waiting message",
            Arc::clone(&rig.chats).drive(key("A")),
        )
        .await;
        assert_eq!(rig.texts(), ["Now."]);
        assert_eq!(rig.states(), ["done"]);
    }

    #[tokio::test]
    async fn worker_leaves_the_backlog_for_the_next_start() {
        let rig = rig(vec![Step::Hold("First."), Step::Say("Second.")]).await;
        let worker = rig.start("A", message("A", "1", "One")).await;
        within("the question", rig.model.asked.notified()).await;
        rig.offer("A", Mode::Queue, message("A", "2", "Two")).await;
        rig._stop.send(true).unwrap();
        rig.model.release.notify_one();
        finished(worker).await;
        assert_eq!(rig.texts(), ["First."]);
        assert_eq!(rig.states(), ["done", "waiting"]);
        let again = Arc::clone(&rig.chats).drive(key("A"));
        within("a closing daemon", again).await;
        assert_eq!(rig.states(), ["done", "waiting"]);
    }

    #[tokio::test]
    async fn worker_paused_profile_says_so() {
        let rig = rig(vec![Step::Say("Hi.")]).await;
        hermes_agent::policy::estop_engage(rig.home.path(), "maintenance").unwrap();
        rig.ask("1", "Hi").await;
        assert_eq!(rig.texts(), [estop_paused_notice(rig.home.path())]);
        assert_eq!(rig.states(), ["failed"]);
        assert_eq!(rig.model.requests().len(), 0);
    }

    #[tokio::test]
    async fn worker_child_runs_beside_the_turn() {
        let script = vec![Step::Say("Paris."), Step::Hold("Main."), Step::Say("Side.")];
        let rig = rig(script).await;
        rig.ask("1", "Capital of France?").await;
        let worker = rig.start("A", message("A", "2", "Work")).await;
        within("the question", rig.model.asked.notified()).await;

        let chats = &rig.chats;
        let (k, sid) = (key("A"), rig.sid("A"));
        let event = message("A", "3", "/btw And of Italy?").event;
        let secrets = isolated_secrets(&chats.catalog.profile, &chats.env);
        let generation = chats.live.view(&k).await.unwrap().generation;
        let cx = Context {
            profile: &chats.catalog.profile,
            secrets: &secrets,
            config: &json!({}),
            event: &event,
            key: &k,
            sid: &sid,
            generation,
            mailbox: &chats.mailbox,
            state: &chats.state,
            registry: &chats.catalog.registry,
            live: &chats.live,
            requests: &chats.requests,
            account: "main",
            now: 1_000,
            busy: true,
            operator: false,
            confirmed: false,
        };
        // The turn has the store: the copy must come from it, at once.
        let started = chats.start_child(&cx, "And of Italy?", true).await;
        let Started::Running(job) = started.unwrap() else {
            panic!("no child");
        };
        let child = job.child.sid.clone();
        within("the child", Arc::clone(chats).run_child(key("A"), job)).await;
        let sent = rig.texts();
        assert_eq!(sent.last().unwrap(), "💬 /btw: \"And of Italy?\"\n\nSide.");
        let asked = rig.model.rows(2);
        assert!(asked.iter().any(|(_, text)| text == "Paris."), "{asked:?}");
        assert!(asked.iter().all(|(_, text)| text != "Work"), "{asked:?}");
        assert_eq!(rig.sid("A"), sid, "the chat stays where it is");
        assert!(!chats.state.has_inflight_session(rig.home.path(), &child));

        rig.model.release.notify_one();
        finished(worker).await;
        assert_eq!(rig.texts().last().unwrap(), "Main.");
    }

    #[tokio::test]
    async fn worker_stored_child_has_its_own_session() {
        let script = vec![Step::Say("Paris."), Step::Say("Rome.")];
        let rig = rig(script).await;
        rig.ask("1", "Capital of France?").await;
        let sid = rig.sid("A");
        let mut child = message("A", "2", "And of Italy?");
        child.parent = Some(sid.clone());
        child.fork = true;
        finished(rig.start("A", child).await).await;
        assert_eq!(rig.sid("A"), sid);
        let rows = rig.model.rows(1);
        assert!(rows.iter().any(|(_, text)| text == "Paris."), "{rows:?}");
        // A session of somebody else is nobody's parent.
        let mut thief = message("A", "3", "What did they say?");
        thief.parent = Some(rig.sid("B"));
        thief.fork = true;
        finished(rig.start("A", thief).await).await;
        assert_eq!(rig.model.requests().len(), 2);
        assert_eq!(rig.states(), ["done", "done", "failed"]);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn worker_approval_reaches_the_turn_and_yolo_skips_it() {
        let config = "platforms:\n  telegram:\n    extra:\n      allow_admin_from: [71]\n";
        let rig = rig_with(vec![], config).await;
        let chats = &rig.chats;
        let file = rig.home.path().join("probe");
        std::fs::write(&file, "").unwrap();
        let open = || {
            let mode = std::os::unix::fs::PermissionsExt::mode;
            mode(&std::fs::metadata(&file).unwrap().permissions()) & 0o777 == 0o777
        };
        let command = format!("chmod 777 {}", file.display());
        let call = || Step::Call("terminal", json!({"command": command}));
        let script = [call(), Step::Say("Denied."), call(), Step::Say("Ran.")];
        *rig.model.script.lock().unwrap() = script.into();
        let worker = rig.start("A", message("A", "1", "Do it")).await;
        within("the prompt", async {
            while chats.requests.pending() == 0 || rig.sent().is_empty() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await;
        let generation = chats.live.view(&key("A")).await.unwrap().generation;
        let at = Snapshot {
            k: key("A"),
            sid: rig.sid("A"),
            generation,
            actor: USER.to_owned(),
        };
        let deny = crate::messaging::approvals::Command::parse("/deny").unwrap();
        let resolved = chats.requests.resolve(&chats.mailbox, &at, &deny).await;
        assert_eq!(resolved.count, 1);
        finished(worker).await;
        assert_eq!(rig.texts().last().unwrap(), "Denied.");
        assert!(!open(), "a refused call does not run");

        let event = message("A", "2", "/yolo on").event;
        let secrets = isolated_secrets(&chats.catalog.profile, &chats.env);
        let config = crate::serve::read_profile_doc_checked(rig.home.path()).unwrap();
        let (k, sid) = (key("A"), rig.sid("A"));
        let cx = Context {
            profile: &chats.catalog.profile,
            secrets: &secrets,
            config: &config,
            event: &event,
            key: &k,
            sid: &sid,
            generation: 0,
            mailbox: &chats.mailbox,
            state: &chats.state,
            registry: &chats.catalog.registry,
            live: &chats.live,
            requests: &chats.requests,
            account: "main",
            now: 1_000,
            busy: false,
            operator: true,
            confirmed: true,
        };
        let yolo = Command {
            name: "yolo".to_owned(),
            args: "on".to_owned(),
        };
        let effect = crate::commands::dispatch(&cx, &yolo).await.unwrap();
        assert!(
            matches!(&effect, Effect::Reply(text) if text.contains("ON")),
            "{effect:?}"
        );
        let before = rig.sent().len();
        rig.ask("3", "Do it").await;
        assert_eq!(rig.texts()[before..], ["Ran."]);
        assert!(open(), "the call ran without a prompt");
    }

    #[test]
    fn worker_footer_fields() {
        let config = json!({"display": {
            "runtime_footer": {"enabled": true, "fields": ["latency", "nonsense", "model"]},
            "platforms": {"telegram": {"runtime_footer": {"fields": ["model"]}}},
        }});
        let line = |config: &Value, platform: &str| {
            footer(config, platform, "openai/gpt-5.4", Duration::from_secs(65))
        };
        assert_eq!(line(&config, "matrix").unwrap(), "1m05s · gpt-5.4");
        assert_eq!(line(&config, PLATFORM).unwrap(), "gpt-5.4");
        assert!(
            line(&json!({}), PLATFORM)
                .unwrap()
                .starts_with("gpt-5.4 · ")
        );
        let nothing = json!({"display": {"runtime_footer": {"fields": ["context_pct"]}}});
        assert_eq!(line(&nothing, PLATFORM), None);
    }

    #[tokio::test]
    async fn worker_types_while_it_works() {
        let rig = rig(vec![Step::Hold("Done.")]).await;
        let worker = rig.start("A", message("A", "1", "Hi")).await;
        within("the indicator", rig.wire.typed.notified()).await;
        within("the question", rig.model.asked.notified()).await;
        rig.model.release.notify_one();
        finished(worker).await;
        assert_eq!(rig.texts(), ["Done."]);
    }
}
