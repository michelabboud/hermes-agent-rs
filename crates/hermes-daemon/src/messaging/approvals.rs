//! Approval conversations for chat turns.
//!
//! A chat turn's runner asks its [`ChatGate`] before an Ask-class tool
//! call runs. [`PromptGate`] is that gate for messaging: it registers a
//! pending request in the profile's [`Requests`], delivers one prompt
//! through the [`Outbox`] and waits for the answer a human sends back
//! with `/approve` or `/deny`. The runner bounds the wait
//! (`chat_policy::await_grant`) and drops the ask when it gives up, which
//! removes the request.
//!
//! Who may answer is decided by binding, never by text: each request is
//! bound to its route key K, the route's session id, the session's
//! generation and the user who started the turn (the actor). An answer
//! carries the same four values as seen when it arrives, and
//! [`Requests::resolve`] rechecks all of them, and that the request is
//! still registered, under one lock before it resolves anything. In a
//! shared topic each user can therefore only answer their own requests,
//! and an answer that arrives after a reset (new session, new generation)
//! matches nothing.
//!
//! What is remembered is an exact call, never a pattern and never the
//! call itself: [`fingerprint`] is the SHA-256 of the tool name and the
//! canonical arguments, and only that digest is kept in memory, in the
//! mailbox's `grants` table and in any log line. `/approve session`
//! grants the same call for this actor, K and session; `/approve always`
//! for this actor and K across sessions. That is deliberately narrower
//! than the Python gateway's pattern grants.
//!
//! A once-only ask ([`ChatGate::ask_once`]) remembers its request the
//! same way but never consults those grants, persists none, and is
//! resolved only by an exact Once approval or a denial: a Session/Always
//! answer leaves it pending.
//!
//! Platforms with action buttons deliver the same prompt with Once,
//! Session, Always and Deny buttons through the adapter's `approval_to`
//! verb: Telegram with its own, the others with its default, which offers
//! the same actions through `send_choices`. A button carries `ea:<choice>:<request id>` and
//! nothing else. [`Requests::press`] decodes exactly that, never any
//! other callback text, and resolves through the same
//! [`Requests::resolve`] path as the text commands, narrowed to the
//! one request id and to the bot message the prompt was delivered as.
//! The delivery's message id is recorded on the pending request
//! afterwards, so a button is refused until it is known and refused
//! when it arrives on any other message.
//!
//! The same [`Requests`] also remembers which slash command a user was
//! asked to confirm before it discards something ([`Requests::ask_slash`]).
//! That is a separate kind with a separate list: it has no waiting call
//! and no fingerprint, [`Requests::resolve`] and [`Requests::press`] never
//! see it, and answering one never answers the other. A user's lasting
//! "do not ask me again" for a command is kept under its own scope, which
//! no tool approval reads or writes ([`remember_slash`]).
//!
//! A change of the profile's memory or skills ([`WriteArea`]) is a kind of
//! its own too. It waits in the same list and is bound the same way, but
//! only its own commands answer it, by id: [`Requests::writes`] lists an
//! actor's and [`Requests::settle_writes`] answers them. A plain `/approve`,
//! a `/deny` and every button pass it by, because none of them says that a
//! lasting change is meant. An approval covers the one waiting call: no grant
//! is read or stored for a write, and an answer carries no path or content,
//! so the call that runs is the one the gate held. What people see is built
//! from that call's arguments alone, redacted and cut to length; no file of
//! the profile is read for it.
//!
//! The prompt shows the tool name, the action with secrets redacted, the
//! classifier's reason and the reply choices. An action that cannot be
//! shown in full and as it is (unknown tool, invisible or control
//! characters, a code fence that could forge the prompt, over
//! [`SUMMARY_MAX_CHARS`]) is denied without a prompt, as is a prompt that
//! cannot be delivered.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use async_trait::async_trait;
use hermes_agent::turn_factory::ChatGate;
use hermes_contracts::{SessionId, ToolCall};
use hermes_gateway::{Event, PlatformAdapter, Route};
use hermes_security::{RegexSecretScanner, SecretScanner};
use hermes_store::StoreResult;
use hermes_store::messaging::Mailbox;
use serde_json::Value;
use sha2::{Digest, Sha256};
use tokio::sync::oneshot;

use crate::commands;
use crate::delivery::{Outbox, Part};

/// Grant scope of `/approve always`; a session grant uses the session id.
pub const ALWAYS_SCOPE: &str = "always";
/// Scope of a remembered slash confirmation. It is neither
/// [`ALWAYS_SCOPE`] nor a session id, so no tool call is ever covered by it.
const SLASH_SCOPE: &str = "slash_confirm";
/// How long a slash command waits for its confirmation, in seconds (the
/// default of `approvals.timeout`).
pub const SLASH_CONFIRM_SECONDS: i64 = 300;
/// The reply choices every prompt ends with.
pub const PROMPT_CHOICES: &str = "/approve · /approve session · /approve always · /deny [reason]";
/// The reply choices a once-only prompt ends with: no persistent scope
/// is offered, because none could resolve it.
pub const PROMPT_CHOICES_ONCE: &str = "/approve · /deny [reason]";
/// Longest action, in characters, a prompt shows. A longer one cannot
/// be shown in full, so it is denied rather than approved half-seen.
pub const SUMMARY_MAX_CHARS: usize = 3000;
/// Longest `/deny` reason kept (the Python gateway's cap).
pub const DENY_REASON_MAX_CHARS: usize = 280;
/// Longest classifier reason shown on a prompt.
const LABEL_MAX_CHARS: usize = 120;
/// Reason shown when the classifier label is unusable.
const DEFAULT_LABEL: &str = "dangerous command";
/// First line of every prompt.
const PROMPT_HEADER: &str = "⚠️ Hermes wants to run a command that needs your OK";
/// Markdown fence around the action; an action containing one could
/// close it and forge the rest of the prompt.
const CODE_FENCE: &str = "```";
/// Denial label when the action cannot be shown safely and whole.
pub const UNSHOWABLE_LABEL: &str = "the action cannot be shown safely in chat for approval";
/// Denial label when the approval prompt could not be delivered.
pub const UNDELIVERED_LABEL: &str = "the approval prompt could not be delivered to the chat";
/// The tool that changes the profile's memory.
const MEMORY_TOOL: &str = "memory";
/// Longest change to a skill a review shows, in characters.
const SKILL_DIFF_MAX_CHARS: usize = SUMMARY_MAX_CHARS;
/// Longest change to the memory a review shows, in characters. A whole
/// memory file would fit in [`SUMMARY_MAX_CHARS`], and a review may be read
/// by a group.
const MEMORY_DIFF_MAX_CHARS: usize = 600;
/// Longest one-line account of a write.
const GIST_MAX_CHARS: usize = 200;
/// Longest name or path in such an account.
const GIST_NAME_MAX_CHARS: usize = 64;
/// Length of a write's id, which people type.
const WRITE_ID_CHARS: usize = 8;
/// First segment of the obligation a write's prompt is delivered as.
const WRITE_SEGMENT: &str = "write";
/// Longest tool name echoed into a log line.
const LOG_NAME_MAX_CHARS: usize = 64;

/// First field of a button's `callback_data`.
pub const CALLBACK_PREFIX: &str = "ea";
/// Longest request id a button may carry, in bytes. With the longest
/// prefix (`ea:session:`) it keeps `callback_data` within the 64 bytes
/// Telegram allows.
pub const CALLBACK_ID_MAX_BYTES: usize = 53;
/// What a button press is answered with when it resolved nothing: the
/// request timed out, was answered elsewhere, or the press did not come
/// from the prompt's own message and actor.
pub const EXPIRED_BUTTON_TEXT: &str =
    "⌛ Approval expired — command was not run (it already timed out or resolved elsewhere).";

const APPROVE_NONE: &str = "No pending command to approve.";
const APPROVE_EXPIRED: &str =
    "⚠️ Approval expired (agent is no longer waiting). Ask the agent to try again.";
const DENY_NONE: &str = "No pending command to deny.";
const DENY_STALE: &str = "❌ Command denied (approval was stale).";
const GRANT_NOT_SAVED: &str =
    "⚠️ The approval could not be saved for later, so it covers this request only.";

/// Where a request was asked, or an answer arrived: route key K, the
/// route's session id, the session generation and the user.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Snapshot {
    /// Canonical route key K.
    pub k: String,
    /// The route's current session id.
    pub sid: String,
    /// The session's generation; a reset advances it.
    pub generation: u64,
    /// Platform user id of the person who may answer.
    pub actor: String,
}

impl Snapshot {
    /// Every field equal. The actor is compared without an early exit.
    fn matches(&self, other: &Self) -> bool {
        let actor = ct_eq(&self.actor, &other.actor);
        actor
            & (self.k == other.k)
            & (self.sid == other.sid)
            & (self.generation == other.generation)
    }
}

/// How far an approval reaches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scope {
    /// This request only; nothing is persisted.
    Once,
    /// The same exact call for this actor and K in this session.
    Session,
    /// The same exact call for this actor and K, in every session.
    Always,
}

/// A parsed `/approve` or `/deny` command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Command {
    /// `/approve` or `/yes`, with `all` and the widest scope named.
    Approve { all: bool, scope: Scope },
    /// `/deny` or `/no`, with `all` and an optional one-line reason.
    Deny { all: bool, reason: Option<String> },
}

impl Command {
    /// Parse a chat message. `None` unless it starts with `/approve`,
    /// `/yes`, `/deny` or `/no` (case-insensitive, an `@bot` suffix
    /// allowed). Approve arguments: `all`, `session`/`ses`, and
    /// `always`/`permanent`/`permanently`; always wins over session.
    /// Deny: a leading `all`, then the reason (first line, control and
    /// invisible characters removed, capped at [`DENY_REASON_MAX_CHARS`]).
    pub fn parse(text: &str) -> Option<Self> {
        let rest = text.trim_start().strip_prefix('/')?;
        let word_end = rest.find(char::is_whitespace).unwrap_or(rest.len());
        let (word, args) = rest.split_at(word_end);
        let name = word.split('@').next().unwrap_or_default().to_lowercase();
        match name.as_str() {
            "approve" | "yes" => {
                let tokens: Vec<String> = args.split_whitespace().map(str::to_lowercase).collect();
                let has = |words: &[&str]| tokens.iter().any(|t| words.contains(&t.as_str()));
                let scope = if has(&["always", "permanent", "permanently"]) {
                    Scope::Always
                } else if has(&["session", "ses"]) {
                    Scope::Session
                } else {
                    Scope::Once
                };
                Some(Self::Approve {
                    all: has(&["all"]),
                    scope,
                })
            }
            "deny" | "no" => {
                let args = args.trim_start();
                let (all, raw) = match args.split_whitespace().next() {
                    Some(first) if first.eq_ignore_ascii_case("all") => {
                        (true, &args[first.len()..])
                    }
                    _ => (false, args),
                };
                Some(Self::Deny {
                    all,
                    reason: one_line(raw, DENY_REASON_MAX_CHARS),
                })
            }
            _ => None,
        }
    }
}

/// What [`Requests::resolve`] did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Resolution {
    /// The reply to send to the chat.
    pub text: String,
    /// Requests whose waiting call received this answer.
    pub count: usize,
}

/// The answer a waiting call receives.
#[derive(Debug, Clone)]
enum Answer {
    Approve,
    Deny(Option<String>),
}

/// What a write that needs a review changes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WriteArea {
    /// The profile's memory, reviewed with `/memory`.
    Memory,
    /// The profile's skills, reviewed with `/skills`.
    Skills,
}

impl WriteArea {
    /// The command that reviews it, which is also its settings section.
    pub fn name(self) -> &'static str {
        match self {
            Self::Memory => "memory",
            Self::Skills => "skills",
        }
    }

    /// The area `tool` writes to, if it is one that does.
    fn of(tool: &str) -> Option<Self> {
        match tool {
            MEMORY_TOOL => Some(Self::Memory),
            hermes_tools::SKILL_MANAGE_NAME => Some(Self::Skills),
            _ => None,
        }
    }
}

/// A write waiting for its actor's review, as it may be shown in a chat.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingWrite {
    /// The id the review commands take.
    pub id: String,
    /// What it does, on one line and without markup.
    pub summary: String,
    /// The change, redacted and cut to length. It holds no code fence, so it
    /// can be shown inside one.
    pub diff: String,
}

/// What [`Requests::settle_writes`] did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Settled {
    /// Writes whose waiting call received the answer.
    pub count: usize,
    /// Writes whose call had stopped waiting. Nothing became of those.
    pub stale: usize,
}

/// The reviewable side of a write.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Review {
    area: WriteArea,
    summary: String,
    diff: String,
}

/// One pending request: where it was asked, the exact call it is for,
/// and the channel to the waiting call.
struct Binding {
    at: Snapshot,
    fingerprint: String,
    /// Set for a write, which only its review commands may answer.
    review: Option<Review>,
    /// A once-only ask: a stored grant never resolves it, a
    /// Session/Always answer never resolves it, and no answer to it is
    /// ever persisted. Only an exact Once or a denial ends it.
    once_only: bool,
    /// The provider's id of the delivered prompt, once known. A button
    /// press is accepted only on this message.
    message: Option<String>,
    reply: oneshot::Sender<Answer>,
}

/// One request a button press may resolve: its id and the message the
/// press arrived on.
#[derive(Clone, Copy)]
struct Target<'a> {
    id: &'a str,
    message: &'a str,
}

/// A button on an approval prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Choice {
    /// Approve this request only.
    Once,
    /// Approve the same call for this session.
    Session,
    /// Approve the same call for every session.
    Always,
    /// Deny this request.
    Deny,
}

impl Choice {
    /// Every button, in display order.
    pub const ALL: [Self; 4] = [Self::Once, Self::Session, Self::Always, Self::Deny];

    /// The `choice` field of `callback_data`.
    pub fn token(self) -> &'static str {
        match self {
            Self::Once => "once",
            Self::Session => "session",
            Self::Always => "always",
            Self::Deny => "deny",
        }
    }

    fn from_token(token: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|c| c.token() == token)
    }

    /// The text command this button stands for. No reason is attached
    /// to a button denial.
    fn command(self) -> Command {
        match self {
            Self::Once => Command::Approve {
                all: false,
                scope: Scope::Once,
            },
            Self::Session => Command::Approve {
                all: false,
                scope: Scope::Session,
            },
            Self::Always => Command::Approve {
                all: false,
                scope: Scope::Always,
            },
            Self::Deny => Command::Deny {
                all: false,
                reason: None,
            },
        }
    }
}

/// Whether `id` can ride in a button: nonempty ASCII letters, digits,
/// `-` and `_`, within [`CALLBACK_ID_MAX_BYTES`], so it can neither add
/// a field nor push the action over the platform's limit.
fn button_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= CALLBACK_ID_MAX_BYTES
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

/// The `callback_data` of `choice` for request `id`, or `None` when the
/// id cannot ride in a button.
pub fn callback_data(choice: Choice, id: &str) -> Option<String> {
    button_id(id).then(|| format!("{CALLBACK_PREFIX}:{}:{id}", choice.token()))
}

/// Decode `data` as exactly `ea:<choice>:<id>`: three fields, a known
/// choice, and a request id that [`callback_data`] could have produced.
/// Anything else is not an approval button, and is `None`.
pub fn decode_callback(data: &str) -> Option<(Choice, &str)> {
    let mut fields = data.split(':');
    let (prefix, choice, id) = (fields.next()?, fields.next()?, fields.next()?);
    if fields.next().is_some() || prefix != CALLBACK_PREFIX {
        return None;
    }
    let choice = Choice::from_token(choice)?;
    button_id(id).then_some((choice, id))
}

/// What [`Requests::press`] did with an approval button.
#[derive(Debug)]
pub struct Pressed {
    /// The resolution. A press that resolved nothing has `count` 0 and
    /// the text the user was shown ([`EXPIRED_BUTTON_TEXT`]).
    pub resolution: Resolution,
    /// Whether the platform accepted the one answer to the press. A
    /// failure here never undoes or repeats the resolution.
    pub acknowledged: Result<(), String>,
}

/// A slash command waiting for its sender to confirm it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlashConfirmation {
    /// Where and by whom it was sent.
    pub at: Snapshot,
    /// The command, with its arguments.
    pub command: commands::Command,
    /// When it was sent, UTC seconds.
    pub asked: i64,
}

impl SlashConfirmation {
    /// Whether it waits for this actor on this K, whatever the session.
    fn same_asker(&self, at: &Snapshot) -> bool {
        ct_eq(&self.at.actor, &at.actor) & (self.at.k == at.k)
    }

    /// Whether an answer from `at` may still act on it.
    fn fresh(&self, at: &Snapshot, now: i64) -> bool {
        self.at.matches(at) && now.saturating_sub(self.asked) <= SLASH_CONFIRM_SECONDS
    }
}

/// What [`Requests::take_slash`] found for an answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Slash {
    /// Nothing of this kind is waiting for this user here.
    Absent,
    /// The user also has a tool approval waiting, and the answer does not
    /// say which one it is for. Both still wait.
    Ambiguous,
    /// The session, the generation or the time has moved on. The
    /// confirmation is gone and must not be acted on.
    Stale(commands::Command),
    /// Confirmed, and gone from the list: it can be acted on once.
    Taken(SlashConfirmation),
}

/// The pending approval requests of one profile, oldest first, and the
/// slash commands waiting for a confirmation.
///
/// Ids are random ([`SessionId::fresh`]). The lock is never held across
/// an await, and a binding is removed by id when its ask ends for any
/// reason (answer, drop, timeout) and by K on [`Requests::stop`] or
/// [`Requests::reset`]; [`Requests::drain`] removes them all. Removing a
/// binding drops its sender, which the waiting call reads as a denial.
#[derive(Default)]
pub struct Requests {
    bindings: Mutex<Vec<(String, Binding)>>,
    /// At most one per route key and actor.
    slash: Mutex<Vec<SlashConfirmation>>,
}

impl Requests {
    /// No pending requests.
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of pending tool approvals.
    pub fn pending(&self) -> usize {
        self.lock().len()
    }

    /// Deny every pending request of K because its turn stopped.
    pub fn stop(&self, k: &str) -> usize {
        self.remove_route(k)
    }

    /// Deny every pending request of K because its session was reset, and
    /// forget its slash confirmations, whoever was asked.
    pub fn reset(&self, k: &str) -> usize {
        self.slash().retain(|waiting| waiting.at.k != k);
        self.remove_route(k)
    }

    /// Deny every pending request and forget every slash confirmation
    /// (shutdown).
    pub fn drain(&self) -> usize {
        self.slash().clear();
        let drained = std::mem::take(&mut *self.lock());
        drained.len()
    }

    /// Remember that the user at `confirmation.at` was asked to confirm a
    /// slash command. It replaces an earlier one of theirs on this K.
    /// Those nobody answered in time are dropped here, which bounds the
    /// list.
    pub fn ask_slash(&self, confirmation: SlashConfirmation) {
        let now = confirmation.asked;
        let mut slash = self.slash();
        slash.retain(|waiting| {
            !waiting.same_asker(&confirmation.at)
                && now.saturating_sub(waiting.asked) <= SLASH_CONFIRM_SECONDS
        });
        slash.push(confirmation);
    }

    /// Put back a confirmation whose command could not be carried out, so
    /// the user can answer again. One they were asked since wins.
    pub fn retry_slash(&self, confirmation: SlashConfirmation) {
        let mut slash = self.slash();
        if !slash
            .iter()
            .any(|waiting| waiting.same_asker(&confirmation.at))
        {
            slash.push(confirmation);
        }
    }

    /// Take the slash confirmation the user at `at` is answering.
    ///
    /// Only a command `owned` by the caller is considered; another module's
    /// is [`Slash::Absent`]. K, session, generation and actor must all equal
    /// `at` and the answer must be in time. `shared` marks an answer that
    /// could equally be for a tool approval, such as a plain `/approve`:
    /// while one of those waits too it is [`Slash::Ambiguous`], or, when
    /// this confirmation is stale anyway, left to the tool approval.
    pub fn take_slash(
        &self,
        at: &Snapshot,
        now: i64,
        shared: bool,
        owned: impl Fn(&commands::Command) -> bool,
    ) -> Slash {
        let mut slash = self.slash();
        let Some(index) = slash
            .iter()
            .position(|waiting| waiting.same_asker(at) && owned(&waiting.command))
        else {
            return Slash::Absent;
        };
        let fresh = slash[index].fresh(at, now);
        // A write is not answered by anything that answers a confirmation.
        let contested = shared
            && self
                .lock()
                .iter()
                .any(|(_, b)| b.review.is_none() && b.at.matches(at));
        match (fresh, contested) {
            (true, true) => Slash::Ambiguous,
            (true, false) => Slash::Taken(slash.remove(index)),
            (false, true) => {
                slash.remove(index);
                Slash::Absent
            }
            (false, false) => Slash::Stale(slash.remove(index).command),
        }
    }

    /// Answer the requests `command` selects for the user at `at`.
    ///
    /// Under one lock: select the actor's requests whose K, session,
    /// generation and actor all equal `at` (the oldest, or all of them
    /// with `all`), remove them, and hand each its answer. A write is not
    /// among them ([`Self::settle_writes`]). A request
    /// whose waiting call is already gone is stale: the answer is spent
    /// on it, never moved to another request, and nothing is granted.
    /// After the lock is released, a session or always approval is
    /// persisted for each call that accepted it.
    pub async fn resolve(&self, mailbox: &Mailbox, at: &Snapshot, command: &Command) -> Resolution {
        self.resolve_inner(mailbox, at, command, None).await
    }

    /// Handle one callback `event` on an approval prompt, for the user
    /// at `at` (built from the event's route, as for a text command).
    ///
    /// `None` unless the event is a callback whose data decodes as
    /// exactly `ea:<choice>:<id>` ([`decode_callback`]): any other
    /// callback is not ours, is never read as a chat command, and is
    /// not answered here. Otherwise the press resolves only request
    /// `<id>`, and only when the event's native message id is the one
    /// the prompt was delivered as and every identity field of the
    /// request equals `at` and the event's sender. A press that matches
    /// nothing (expired, replayed, on another message, from another
    /// user or session) resolves nothing and the request stays as it
    /// was. Whether the press resolved its request is reported to `adapter`
    /// as the verdict on `event`, before anything goes over the network.
    /// The press is then answered through `adapter` exactly once, with
    /// the confirmation or [`EXPIRED_BUTTON_TEXT`]; if that answer
    /// fails, the resolution stands and nothing is retried.
    pub async fn press(
        &self,
        mailbox: &Mailbox,
        adapter: &dyn PlatformAdapter,
        at: &Snapshot,
        event: &Event,
    ) -> Option<Pressed> {
        let (query, data) = event.callback.as_ref()?;
        let (choice, id) = decode_callback(data)?;
        let native = event.msg.message_id.as_deref().filter(|m| !m.is_empty());
        let sender_is_actor = ct_eq(&event.msg.user_id, &at.actor);
        let resolution = match native {
            Some(message) if sender_is_actor => {
                let target = Target { id, message };
                let resolved = self
                    .resolve_inner(mailbox, at, &choice.command(), Some(target))
                    .await;
                if resolved.count > 0 {
                    resolved
                } else {
                    expired()
                }
            }
            _ => expired(),
        };
        adapter.report_verdict(event, resolution.count > 0);
        let acknowledged = adapter
            .answer_callback(query, &resolution.text)
            .await
            .map_err(|error| {
                eprintln!(
                    "hermes-daemon approvals: could not answer an approval button ({error}); \
                     the result stands"
                );
                error.to_string()
            });
        Some(Pressed {
            resolution,
            acknowledged,
        })
    }
}

/// Whether `command` may resolve `binding`. A once-only request is
/// only ever resolved by an exact Once approval or a denial: a
/// Session/Always scope skips it, so it stays pending and no grant is
/// ever persisted for it. Anything else resolves as before.
fn scope_resolves(command: &Command, binding: &Binding) -> bool {
    if !binding.once_only {
        return true;
    }
    match command {
        Command::Deny { .. } => true,
        Command::Approve { scope, .. } => matches!(scope, Scope::Once),
    }
}

impl Requests {
    async fn resolve_inner(
        &self,
        mailbox: &Mailbox,
        at: &Snapshot,
        command: &Command,
        target: Option<Target<'_>>,
    ) -> Resolution {
        let (all, answer) = match command {
            Command::Approve { all, .. } => (*all, Answer::Approve),
            Command::Deny { all, reason } => (*all, Answer::Deny(reason.clone())),
        };
        let mut accepted: Vec<String> = Vec::new();
        let mut stale = 0usize;
        {
            let mut bindings = self.lock();
            let mut index = 0;
            while index < bindings.len() {
                let (id, binding) = &bindings[index];
                let hit = binding.review.is_none()
                    & binding.at.matches(at)
                    & scope_resolves(command, binding)
                    & target.is_none_or(|target| {
                        let id = ct_eq(id, target.id);
                        let message = binding
                            .message
                            .as_deref()
                            .is_some_and(|message| ct_eq(message, target.message));
                        id & message
                    });
                if !hit {
                    index += 1;
                    continue;
                }
                let (_, binding) = bindings.remove(index);
                match binding.reply.send(answer.clone()) {
                    Ok(()) => accepted.push(binding.fingerprint),
                    Err(_) => stale += 1,
                }
                if !all {
                    break;
                }
            }
        }
        let count = accepted.len();
        match command {
            Command::Approve { scope, .. } => {
                if count == 0 {
                    let text = if stale > 0 {
                        APPROVE_EXPIRED
                    } else {
                        APPROVE_NONE
                    };
                    return Resolution {
                        text: text.to_owned(),
                        count,
                    };
                }
                let mut text = approved_text(*scope, count);
                let grant_scope = match scope {
                    Scope::Once => None,
                    Scope::Session => Some(at.sid.clone()),
                    Scope::Always => Some(ALWAYS_SCOPE.to_owned()),
                };
                if let Some(grant_scope) = grant_scope
                    && !persist_grants(mailbox, at, &grant_scope, accepted).await
                {
                    text.push('\n');
                    text.push_str(GRANT_NOT_SAVED);
                }
                Resolution { text, count }
            }
            Command::Deny { reason, .. } => {
                let text = if count > 0 {
                    denied_text(count, reason.as_deref())
                } else if stale > 0 {
                    DENY_STALE.to_owned()
                } else {
                    DENY_NONE.to_owned()
                };
                Resolution { text, count }
            }
        }
    }

    /// The writes to `area` the user at `at` may review, oldest first.
    pub fn writes(&self, at: &Snapshot, area: WriteArea) -> Vec<PendingWrite> {
        self.lock()
            .iter()
            .filter(|(_, binding)| binding.at.matches(at) && !binding.reply.is_closed())
            .filter_map(|(id, binding)| {
                let review = binding.review.as_ref().filter(|r| r.area == area)?;
                Some(PendingWrite {
                    id: id.clone(),
                    summary: review.summary.clone(),
                    diff: review.diff.clone(),
                })
            })
            .collect()
    }

    /// Let the writes to `area` of the user at `at` go ahead, or refuse
    /// them: the one named `id`, or all of them.
    ///
    /// As in [`Self::resolve`], everything is checked and answered under one
    /// lock, and an answered write is gone from the list, so each waiting
    /// call hears at most one answer. Nothing is granted for later. Whether
    /// the user may approve a write at all is for the caller to check.
    pub fn settle_writes(
        &self,
        at: &Snapshot,
        area: WriteArea,
        id: Option<&str>,
        approve: bool,
    ) -> Settled {
        let mut settled = Settled::default();
        let mut bindings = self.lock();
        let (chosen, kept): (Vec<_>, Vec<_>) = std::mem::take(&mut *bindings)
            .into_iter()
            .partition(|(candidate, binding)| {
                binding.review.as_ref().is_some_and(|r| r.area == area)
                    && binding.at.matches(at)
                    && id.is_none_or(|id| ct_eq(candidate, id))
            });
        *bindings = kept;
        for (_, binding) in chosen {
            let answer = if approve {
                Answer::Approve
            } else {
                Answer::Deny(None)
            };
            match binding.reply.send(answer) {
                Ok(()) => settled.count += 1,
                Err(_) => settled.stale += 1,
            }
        }
        settled
    }

    /// Register a write for `at`; returns an id short enough to type, which
    /// no other pending request has, and the receiving end of its answer
    /// channel.
    fn register_write(
        &self,
        at: Snapshot,
        fingerprint: String,
        review: Review,
    ) -> (String, oneshot::Receiver<Answer>) {
        let (reply, answer) = oneshot::channel();
        let mut bindings = self.lock();
        let id = loop {
            let id: String = SessionId::fresh()
                .as_str()
                .chars()
                .take(WRITE_ID_CHARS)
                .collect();
            if bindings.iter().all(|(taken, _)| *taken != id) {
                break id;
            }
        };
        bindings.push((
            id.clone(),
            Binding {
                at,
                fingerprint,
                review: Some(review),
                once_only: false,
                message: None,
                reply,
            },
        ));
        (id, answer)
    }

    /// Register a request for `at` and the call `fingerprint`; returns
    /// its fresh id and the receiving end of its answer channel.
    fn register(&self, at: Snapshot, fingerprint: String) -> (String, oneshot::Receiver<Answer>) {
        self.register_inner(at, fingerprint, false)
    }

    /// Register a once-only request for `at` and the call
    /// `fingerprint`; returns its fresh id and the receiving end of its
    /// answer channel. See [`Binding::once_only`].
    fn register_once(
        &self,
        at: Snapshot,
        fingerprint: String,
    ) -> (String, oneshot::Receiver<Answer>) {
        self.register_inner(at, fingerprint, true)
    }

    /// Register a request for `at` and the call `fingerprint`, once-only
    /// or not; returns its fresh id and the receiving end of its answer
    /// channel.
    fn register_inner(
        &self,
        at: Snapshot,
        fingerprint: String,
        once_only: bool,
    ) -> (String, oneshot::Receiver<Answer>) {
        let id = SessionId::fresh().to_string();
        let (reply, answer) = oneshot::channel();
        self.lock().push((
            id.clone(),
            Binding {
                at,
                fingerprint,
                review: None,
                once_only,
                message: None,
                reply,
            },
        ));
        (id, answer)
    }

    /// Record `message`, the provider's id of the delivered prompt, on
    /// request `id`. `false` when the request is gone, the id is blank
    /// or one is already recorded (the first delivery's id stands).
    fn set_message(&self, id: &str, message: &str) -> bool {
        if message.trim().is_empty() {
            return false;
        }
        let mut bindings = self.lock();
        match bindings
            .iter_mut()
            .find(|(candidate, _)| ct_eq(candidate, id))
        {
            Some((_, binding)) if binding.message.is_none() => {
                binding.message = Some(message.to_owned());
                true
            }
            _ => false,
        }
    }

    /// The message id recorded on request `id`, for tests.
    #[cfg(test)]
    pub(super) fn registered_message(&self, id: &str) -> Option<String> {
        self.lock()
            .iter()
            .find(|(candidate, _)| ct_eq(candidate, id))
            .and_then(|(_, binding)| binding.message.clone())
    }

    /// Remove request `id`; `false` when it was no longer pending.
    fn remove(&self, id: &str) -> bool {
        let removed = {
            let mut bindings = self.lock();
            bindings
                .iter()
                .position(|(candidate, _)| ct_eq(candidate, id))
                .map(|index| bindings.remove(index))
        };
        removed.is_some()
    }

    fn remove_route(&self, k: &str) -> usize {
        let removed: Vec<(String, Binding)> = {
            let mut bindings = self.lock();
            let (gone, kept) = std::mem::take(&mut *bindings)
                .into_iter()
                .partition(|(_, binding)| binding.at.k == k);
            *bindings = kept;
            gone
        };
        removed.len()
    }

    /// The bindings. A panic while the lock was held cannot leave the
    /// list half-edited (every edit is one `Vec` call), so a poisoned
    /// lock is recovered rather than denying every later request.
    fn lock(&self) -> MutexGuard<'_, Vec<(String, Binding)>> {
        self.bindings.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The slash confirmations; a poisoned lock is recovered as above.
    /// Where both locks are held, this one is taken first.
    fn slash(&self) -> MutexGuard<'_, Vec<SlashConfirmation>> {
        self.slash.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// The key a remembered confirmation of slash command `name` is stored
/// under. A tool call's material starts with a length, this one does not,
/// so the two kinds cannot share a digest.
fn slash_fingerprint(name: &str) -> String {
    sha256_hex(&format!("slash_confirm:{name}"))
}

/// Remember that `actor` runs slash command `name` in K without being
/// asked. It covers no other actor, chat or command.
pub fn remember_slash(mailbox: &Mailbox, k: &str, actor: &str, name: &str) -> StoreResult<()> {
    mailbox.grant(k, actor, &slash_fingerprint(name), SLASH_SCOPE)
}

/// Whether [`remember_slash`] recorded exactly this K, actor and command.
pub fn slash_remembered(mailbox: &Mailbox, k: &str, actor: &str, name: &str) -> StoreResult<bool> {
    mailbox.granted(k, actor, &slash_fingerprint(name), SLASH_SCOPE)
}

/// Persist one grant per accepted call; `false` when any failed (each
/// failure is logged without the call).
async fn persist_grants(
    mailbox: &Mailbox,
    at: &Snapshot,
    scope: &str,
    fingerprints: Vec<String>,
) -> bool {
    let (mailbox, at, scope) = (mailbox.clone(), at.clone(), scope.to_owned());
    let saved = tokio::task::spawn_blocking(move || {
        let mut all_saved = true;
        for fingerprint in &fingerprints {
            if let Err(error) = mailbox.grant(&at.k, &at.actor, fingerprint, &scope) {
                eprintln!("hermes-daemon approvals: could not save an approval grant: {error}");
                all_saved = false;
            }
        }
        all_saved
    })
    .await;
    saved.unwrap_or_else(|_| {
        eprintln!("hermes-daemon approvals: the approval grant task failed");
        false
    })
}

/// Removes its request when the ask that registered it ends, however
/// it ends: answered, refused, timed out, cancelled or dropped.
struct Registered<'a> {
    requests: &'a Requests,
    id: String,
}

impl Drop for Registered<'_> {
    fn drop(&mut self) {
        self.requests.remove(&self.id);
    }
}

/// Why the current ask was refused: the request it registered, the
/// reason a human gave when denying a request (bound to that request's
/// id), or the gate's own fixed label when it refused without asking.
/// Reset at the start of every ask.
#[derive(Default)]
struct Denial {
    asked: Option<String>,
    reason: Option<(String, String)>,
    refusal: Option<&'static str>,
}

/// The [`ChatGate`] of one chat turn: asks in the turn's route and
/// accepts answers only from the turn's actor in the turn's snapshot.
pub struct PromptGate {
    requests: Arc<Requests>,
    outbox: Outbox,
    platform: String,
    route: Route,
    at: Snapshot,
    scanner: RegexSecretScanner,
    denial: Mutex<Denial>,
}

impl PromptGate {
    /// A gate that registers in `requests`, prompts on `platform` at
    /// `route` through `outbox`, and binds each request to `at`.
    pub fn new(
        requests: Arc<Requests>,
        outbox: Outbox,
        platform: impl Into<String>,
        route: Route,
        at: Snapshot,
    ) -> Self {
        Self {
            requests,
            outbox,
            platform: platform.into(),
            route,
            at,
            scanner: RegexSecretScanner::new(),
            denial: Mutex::new(Denial::default()),
        }
    }

    /// Whether this actor already granted this exact call for this K,
    /// always or in this session. A lookup failure is logged and treated
    /// as "not granted", so the human is asked instead.
    async fn already_granted(&self, fingerprint: &str) -> bool {
        let (mailbox, at, fingerprint) = (
            self.outbox.mailbox.clone(),
            self.at.clone(),
            fingerprint.to_owned(),
        );
        let lookup = tokio::task::spawn_blocking(move || -> StoreResult<bool> {
            Ok(
                mailbox.granted(&at.k, &at.actor, &fingerprint, ALWAYS_SCOPE)?
                    || mailbox.granted(&at.k, &at.actor, &fingerprint, &at.sid)?,
            )
        })
        .await;
        match lookup {
            Ok(Ok(granted)) => granted,
            Ok(Err(error)) => {
                eprintln!(
                    "hermes-daemon approvals: could not read approval grants ({error}); asking"
                );
                false
            }
            Err(_) => {
                eprintln!("hermes-daemon approvals: the approval grant lookup failed; asking");
                false
            }
        }
    }

    /// Hold `call`, a write to the profile's memory or skills, until its
    /// actor reviews it. The chat is told that it waits, as plain text: a
    /// button would be answered by [`Requests::press`], which no write is.
    async fn review(&self, call: &ToolCall, review: Review) -> bool {
        let (id, answer) =
            self.requests
                .register_write(self.at.clone(), fingerprint(call), review.clone());
        let _registered = Registered {
            requests: &self.requests,
            id: id.clone(),
        };
        let text = review_text(&id, &review);
        // The short id may have been used before; an obligation may not.
        let obligation = format!("{WRITE_SEGMENT}:{}", SessionId::fresh());
        let sent = self
            .outbox
            .send(
                &self.platform,
                &self.route,
                &obligation,
                None,
                Part::Text(text),
            )
            .await;
        if let Err(error) = sent {
            eprintln!(
                "hermes-daemon approvals: the review prompt was not delivered ({error}); denied"
            );
            self.denial().refusal = Some(UNDELIVERED_LABEL);
            return false;
        }
        // A dropped sender (stopped, reset, drained) is a refusal as well.
        matches!(answer.await, Ok(Answer::Approve))
    }

    /// The refusal of a call that cannot be shown.
    fn unshowable(&self, call: &ToolCall) -> bool {
        eprintln!(
            "hermes-daemon approvals: a '{}' call cannot be shown safely; denied without a prompt",
            log_name(&call.name)
        );
        self.denial().refusal = Some(UNSHOWABLE_LABEL);
        false
    }

    /// Same recovery as [`Requests::lock`]: the state is two plain
    /// fields, always written whole.
    fn denial(&self) -> MutexGuard<'_, Denial> {
        self.denial.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// The shared ask flow of [`PromptGate`]: the same actor/call binding,
/// delivery and wait as [`ChatGate::ask`]. A once-only ask registers a
/// once-only request, shows Once and Deny only, and never consults
/// stored grants; anything else is identical.
impl PromptGate {
    async fn ask_inner(&self, call: &ToolCall, reason: &str, once_only: bool) -> bool {
        *self.denial() = Denial::default();
        let policy_ask = reason == hermes_agent::policy::TOOL_POLICY_REASON;
        if !policy_ask && let Some(area) = WriteArea::of(&call.name) {
            return match describe_write(area, &call.arguments, &self.scanner) {
                Some(review) => self.review(call, review).await,
                None => self.unshowable(call),
            };
        }
        // Keep exact policy grants separate from existing shell and write
        // approvals even when both gates apply to the same invocation.
        let (action, fingerprint) = if policy_ask {
            let invocation =
                hermes_security::tool_policy::display_invocation(&call.name, &call.arguments);
            let Some(shown) = showable(&invocation) else {
                return self.unshowable(call);
            };
            (
                format!("{CODE_FENCE}\n{shown}\n{CODE_FENCE}\n"),
                format!("tool_policy:{}", fingerprint(call)),
            )
        } else {
            let Some(action) = describe(call, &self.scanner) else {
                return self.unshowable(call);
            };
            (action, fingerprint(call))
        };
        if !once_only && self.already_granted(&fingerprint).await {
            return true;
        }

        // Register before delivery, so an answer that beats the
        // provider's acknowledgement still finds its request.
        let (id, answer) = if once_only {
            self.requests.register_once(self.at.clone(), fingerprint)
        } else {
            self.requests.register(self.at.clone(), fingerprint)
        };
        let registered = Registered {
            requests: &self.requests,
            id: id.clone(),
        };
        self.denial().asked = Some(id.clone());
        let text = if once_only {
            prompt_text_once(&action, reason)
        } else {
            prompt_text(&action, reason)
        };
        match self
            .outbox
            .approval_prompt(&self.platform, &self.route, &id, &text)
            .await
        {
            // Until this is recorded no button is accepted. If the
            // request is already gone the wait below reads its closed
            // channel as a denial.
            Ok(message) => {
                self.requests.set_message(&id, &message);
            }
            Err(error) => {
                eprintln!(
                    "hermes-daemon approvals: the approval prompt was not delivered ({error}); \
                     denied"
                );
                self.denial().refusal = Some(UNDELIVERED_LABEL);
                return false;
            }
        }
        let answer = answer.await;
        drop(registered);
        match answer {
            Ok(Answer::Approve) => true,
            Ok(Answer::Deny(reason)) => {
                if let Some(reason) = reason {
                    self.denial().reason = Some((id, reason));
                }
                false
            }
            // Stopped, reset or drained: the sender was dropped.
            Err(_) => false,
        }
    }
}

#[async_trait]
impl ChatGate for PromptGate {
    async fn ask(&self, call: &ToolCall, reason: &str) -> bool {
        self.ask_inner(call, reason, false).await
    }

    async fn ask_once(&self, call: &ToolCall, reason: &str) -> bool {
        self.ask_inner(call, reason, true).await
    }

    fn denial_reason(&self) -> Option<String> {
        let denial = self.denial();
        match (&denial.asked, &denial.reason) {
            (Some(asked), Some((id, reason))) if ct_eq(asked, id) => Some(reason.clone()),
            _ => denial.refusal.map(str::to_owned),
        }
    }
}

/// SHA-256 (lowercase hex) of the tool name and the canonical form of
/// its arguments: object keys sorted at every depth, so the same call
/// hashes the same whatever order its arguments arrived in. The name is
/// length-prefixed so name and arguments cannot run into each other.
pub fn fingerprint(call: &ToolCall) -> String {
    let mut material = format!("{}:{}\n", call.name.len(), call.name);
    canonical(&call.arguments, &mut material);
    sha256_hex(&material)
}

/// Lowercase hex SHA-256 of `material`.
fn sha256_hex(material: &str) -> String {
    Sha256::digest(material.as_bytes())
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// Append the canonical JSON of `value`: sorted object keys, no
/// whitespace, serde_json's own escaping for strings and numbers. The
/// daemon's serde_json keeps insertion order (a workspace feature), so
/// plain serialization would not be canonical.
fn canonical(value: &Value, out: &mut String) {
    match value {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            out.push('{');
            for (index, key) in keys.into_iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                out.push_str(&Value::from(key.as_str()).to_string());
                out.push(':');
                canonical(&map[key], out);
            }
            out.push('}');
        }
        Value::Array(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                canonical(item, out);
            }
            out.push(']');
        }
        scalar => out.push_str(&scalar.to_string()),
    }
}

/// The prompt body for `call`: tool name, optional directory and the
/// redacted action, or `None` when it cannot be shown safely and whole.
fn describe(call: &ToolCall, scanner: &RegexSecretScanner) -> Option<String> {
    let field = |name: &str| call.arguments.get(name).and_then(Value::as_str);
    let (action, directory) = match call.name.as_str() {
        hermes_tools::TERMINAL_NAME => (field("command")?, field("workdir")),
        hermes_tools::EXECUTE_CODE_NAME => (field("code")?, None),
        hermes_tools::PROCESS_MANAGE_NAME => {
            let verb = field("action")?.trim().to_ascii_lowercase();
            if !matches!(
                verb.as_str(),
                "write" | "submit" | "send" | "stdin" | "input"
            ) {
                return None;
            }
            (field("data").or(field("stdin")).or(field("input"))?, None)
        }
        _ => return None,
    };
    let action = showable(action)?;
    let mut body = format!("Tool: {}\n", call.name);
    if let Some(directory) = directory.filter(|d| !d.trim().is_empty()) {
        let directory = showable(directory)?;
        if directory.contains('\n') {
            return None;
        }
        body.push_str(&format!("Directory: {}\n", scanner.redact_text(&directory)));
    }
    body.push_str(&format!(
        "{CODE_FENCE}\n{}\n{CODE_FENCE}\n",
        scanner.redact_text(&action)
    ));
    Some(body)
}

/// The text arguments of one write, read as the tool reads them: `null` is
/// absent, and anything else that is not text makes the call unusable.
struct Fields<'a>(&'a serde_json::Map<String, Value>);

impl<'a> Fields<'a> {
    /// `object`, unless it carries something other than `known` fields or
    /// text where text belongs (`flag` is the one that is a boolean).
    fn new(object: &'a Value, known: &[&str], flag: &str) -> Option<Self> {
        let map = object.as_object()?;
        let usable = map.iter().all(|(key, value)| {
            known.contains(&key.as_str())
                && (value.is_null()
                    || if key == flag {
                        value.is_boolean()
                    } else {
                        value.is_string()
                    })
        });
        usable.then_some(Self(map))
    }

    fn text(&self, key: &str) -> Option<&'a str> {
        self.0.get(key).and_then(Value::as_str)
    }

    /// The text of a field the action cannot do without.
    fn filled(&self, key: &str) -> Option<&'a str> {
        self.text(key).filter(|text| !text.trim().is_empty())
    }
}

/// What a reviewer sees of a write: one line and a diff, or `None` when the
/// call is not one the tool would carry out, so that nobody is asked about a
/// change other than the one that would be made.
fn describe_write(area: WriteArea, args: &Value, scanner: &RegexSecretScanner) -> Option<Review> {
    let (changes, limit) = match area {
        WriteArea::Memory => (vec![memory_change(args, scanner)?], MEMORY_DIFF_MAX_CHARS),
        WriteArea::Skills => (skill_changes(args, scanner)?, SKILL_DIFF_MAX_CHARS),
    };
    let gists: Vec<&str> = changes.iter().map(|(gist, _)| gist.as_str()).collect();
    let mut diff: Vec<&str> = changes.iter().map(|(_, diff)| diff.as_str()).collect();
    let summary = match gists.as_slice() {
        [] => return None,
        [only] => (*only).to_owned(),
        several => {
            // All of them come before the text of any, so that a long first
            // change does not push a later one out of sight.
            diff.splice(0..0, several.iter().copied().chain([""]));
            format!("{} changes: {}", several.len(), several.join("; "))
        }
    };
    Some(Review {
        area,
        summary: cut(&summary, GIST_MAX_CHARS),
        diff: cut_diff(&diff.join("\n"), limit),
    })
}

/// The gist and the diff of a `memory` call.
fn memory_change(args: &Value, scanner: &RegexSecretScanner) -> Option<(String, String)> {
    let fields = Fields::new(args, &["action", "target", "content", "old_text"], "")?;
    let about = match fields.text("target") {
        None | Some("memory") => "the notes",
        Some("user") => "the user profile",
        Some(_) => return None,
    };
    let (verb, old, new) = match fields.text("action")? {
        "add" => ("add to", None, Some(fields.filled("content")?)),
        "remove" => ("remove from", Some(fields.filled("old_text")?), None),
        "patch" => (
            "change in",
            Some(fields.filled("old_text")?),
            Some(fields.filled("content")?),
        ),
        _ => return None,
    };
    let excerpt = gist(new.or(old)?, GIST_NAME_MAX_CHARS, scanner);
    Some((
        format!("{verb} {about}: {excerpt}"),
        diff_text(old, new, scanner),
    ))
}

/// The gist and the diff of each operation of a `skill_manage` call.
fn skill_changes(args: &Value, scanner: &RegexSecretScanner) -> Option<Vec<(String, String)>> {
    match args.get("operations") {
        None => Some(vec![skill_change(args, None, scanner)?]),
        Some(Value::Array(operations)) => operations
            .iter()
            .map(|operation| {
                let inherited = args.get("name").and_then(Value::as_str);
                skill_change(operation, inherited, scanner)
            })
            .collect(),
        Some(_) => None,
    }
}

fn skill_change(
    operation: &Value,
    inherited: Option<&str>,
    scanner: &RegexSecretScanner,
) -> Option<(String, String)> {
    const KNOWN: [&str; 10] = [
        "action",
        "name",
        "content",
        "category",
        "file_path",
        "file_content",
        "old_string",
        "new_string",
        "replace_all",
        "absorbed_into",
    ];
    let fields = Fields::new(operation, &KNOWN, "replace_all")?;
    let short = |text: &str| gist(text, GIST_NAME_MAX_CHARS, scanner);
    let name = short(
        fields
            .filled("name")
            .or(inherited.filter(|name| !name.trim().is_empty()))?,
    );
    let into = |key: &str, what: &str| {
        fields
            .filled(key)
            .map(|text| format!(" {what} '{}'", short(text)))
            .unwrap_or_default()
    };
    let (gist, old, new) = match fields.text("action")? {
        verb @ ("create" | "edit") => {
            let content = fields.filled("content")?;
            let verb = if verb == "create" {
                "create"
            } else {
                "rewrite"
            };
            let size = content.chars().count();
            let place = into("category", "in category");
            let gist = format!("{verb} '{name}'{place} ({size} characters)");
            (gist, None, Some(content))
        }
        "patch" => {
            let (old, new) = (fields.filled("old_string")?, fields.text("new_string")?);
            let file = fields
                .filled("file_path")
                .map_or_else(|| "SKILL.md".to_owned(), short);
            let every = match operation.get("replace_all") {
                Some(Value::Bool(true)) => ", every occurrence",
                _ => "",
            };
            let (added, removed) = (new.lines().count(), old.lines().count());
            let gist = format!("patch '{name}' {file} (+{added}/-{removed} lines{every})");
            (gist, Some(old), Some(new))
        }
        "write_file" => {
            let file = short(fields.filled("file_path")?);
            let content = fields.text("file_content")?;
            let size = content.chars().count();
            let gist = format!("write {file} in '{name}' ({size} characters)");
            (gist, None, Some(content))
        }
        "remove_file" => {
            let file = short(fields.filled("file_path")?);
            (format!("remove {file} from '{name}'"), None, None)
        }
        "delete" => {
            let into = into("absorbed_into", "absorbed into");
            (format!("delete skill '{name}'{into}"), None, None)
        }
        _ => return None,
    };
    let body = diff_text(old, new, scanner);
    let diff = if body.is_empty() {
        gist.clone()
    } else {
        format!("{gist}\n{body}")
    };
    Some((gist, diff))
}

/// `old` as removed lines and `new` as added ones. Secrets are redacted
/// before anything else, so that no later step can cut one in two.
fn diff_text(old: Option<&str>, new: Option<&str>, scanner: &RegexSecretScanner) -> String {
    let mut lines = Vec::new();
    for (sign, text) in [('-', old), ('+', new)] {
        let text = visible(&scanner.redact_text(text.unwrap_or_default()));
        lines.extend(text.lines().map(|line| format!("{sign} {line}")));
    }
    lines.join("\n")
}

/// `text` with nothing in it that hides, reorders or closes a code fence:
/// such characters are spelled out, and a fence is loosened.
fn visible(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.replace("\r\n", "\n").chars() {
        if is_invisible(c) || (c.is_control() && c != '\n' && c != '\t') {
            out.extend(c.escape_unicode());
        } else {
            out.push(c);
        }
    }
    out.replace(CODE_FENCE, "` ` `")
}

/// Model-supplied text on one line of at most `max` characters, redacted
/// and without the characters that would make it markup.
fn gist(text: &str, max: usize, scanner: &RegexSecretScanner) -> String {
    let text: String = visible(&scanner.redact_text(text))
        .chars()
        .filter_map(|c| match c {
            '`' => Some('\''),
            '[' => Some('('),
            ']' => Some(')'),
            '*' => None,
            c => Some(c),
        })
        .collect();
    cut(&text.split_whitespace().collect::<Vec<_>>().join(" "), max)
}

/// At most `max` characters of `text`, marked when it is longer.
fn cut(text: &str, max: usize) -> String {
    match text.char_indices().nth(max) {
        Some((end, _)) => format!("{}…", &text[..end]),
        None => text.to_owned(),
    }
}

/// At most `max` characters of a diff, saying how much is left out.
fn cut_diff(diff: &str, max: usize) -> String {
    match diff.char_indices().nth(max) {
        Some((end, _)) => format!(
            "{}\n… {} more characters are not shown",
            &diff[..end],
            diff[end..].chars().count()
        ),
        None => diff.to_owned(),
    }
}

/// What a chat is told when write `id` waits.
fn review_text(id: &str, review: &Review) -> String {
    let area = review.area.name();
    format!(
        "📝 Hermes wants to change its {area} and needs your OK\n\
         • `{id}` — {}\n\n\
         `/{area} diff {id}` · `/{area} approve {id}` (operators only) · `/{area} reject {id}`",
        review.summary
    )
}

/// `text` as a prompt can show it: nonblank, within
/// [`SUMMARY_MAX_CHARS`], no code fence, no invisible characters, and no
/// control characters but newline and tab (CRLF is folded to LF).
fn showable(text: &str) -> Option<String> {
    let text = text.replace("\r\n", "\n");
    let shown = !text.trim().is_empty()
        && text.chars().count() <= SUMMARY_MAX_CHARS
        && !text.contains(CODE_FENCE)
        && !text
            .chars()
            .any(|c| is_invisible(c) || (c.is_control() && c != '\n' && c != '\t'));
    shown.then_some(text)
}

/// The full prompt message.
fn prompt_text(body: &str, reason: &str) -> String {
    prompt_text_with(body, reason, PROMPT_CHOICES)
}

/// The full prompt message for a once-only ask: it offers Once and
/// Deny only, because no persistent scope could resolve it.
fn prompt_text_once(body: &str, reason: &str) -> String {
    prompt_text_with(body, reason, PROMPT_CHOICES_ONCE)
}

/// The full prompt message ending in `choices`.
fn prompt_text_with(body: &str, reason: &str, choices: &str) -> String {
    let label = one_line(reason, LABEL_MAX_CHARS).unwrap_or_else(|| DEFAULT_LABEL.to_owned());
    format!("{PROMPT_HEADER}\n{body}Why it was flagged: {label}\n\nReply {choices}")
}

/// The first nonblank line of `raw`, without control or invisible
/// characters, capped at `max` characters and trimmed.
fn one_line(raw: &str, max: usize) -> Option<String> {
    let first = raw.trim_start().lines().next()?;
    let clean: String = first
        .chars()
        .filter(|c| !c.is_control() && !is_invisible(*c))
        .take(max)
        .collect();
    let trimmed = clean.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_owned())
}

/// Characters that render as nothing or reorder what follows, so the
/// human would not see the action that runs.
fn is_invisible(c: char) -> bool {
    matches!(
        c,
        '\u{00AD}'
            | '\u{034F}'
            | '\u{061C}'
            | '\u{115F}'
            | '\u{1160}'
            | '\u{17B4}'
            | '\u{17B5}'
            | '\u{180B}'..='\u{180F}'
            | '\u{200B}'..='\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2060}'..='\u{206F}'
            | '\u{3164}'
            | '\u{FE00}'..='\u{FE0F}'
            | '\u{FEFF}'
            | '\u{FFA0}'
            | '\u{FFF9}'..='\u{FFFB}'
            | '\u{E0000}'..='\u{E0FFF}'
    )
}

/// A model-supplied tool name, reduced to what a log line may carry.
fn log_name(name: &str) -> String {
    name.chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
        .take(LOG_NAME_MAX_CHARS)
        .collect()
}

/// The answer to a button press that resolved nothing.
fn expired() -> Resolution {
    Resolution {
        text: EXPIRED_BUTTON_TEXT.to_owned(),
        count: 0,
    }
}

/// Chat reply for an accepted approval (the Python `gateway.approve`
/// strings).
fn approved_text(scope: Scope, count: usize) -> String {
    let mode = match scope {
        Scope::Once => "",
        Scope::Session => " (pattern approved for this session)",
        Scope::Always => " (pattern approved permanently)",
    };
    if count == 1 {
        format!("✅ Command approved{mode}. The agent is resuming...")
    } else {
        format!("✅ Commands approved{mode} ({count} commands). The agent is resuming...")
    }
}

/// Chat reply for an accepted denial (the Python `gateway.deny`
/// strings).
fn denied_text(count: usize, reason: Option<&str>) -> String {
    let head = if count == 1 {
        "❌ Command denied.".to_owned()
    } else {
        format!("❌ Commands denied ({count} commands).")
    };
    match reason {
        Some(reason) => format!("{head} Reason relayed to the agent: \"{reason}\""),
        None => head,
    }
}

/// Equality without an early exit on content (the dashboard's
/// `secrets_eq` approach), for actor and request-id comparisons.
fn ct_eq(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    let mut diff = u8::from(a.len() != b.len());
    for i in 0..a.len().max(b.len()) {
        diff |= a.get(i).copied().unwrap_or(0) ^ b.get(i).copied().unwrap_or(0);
    }
    diff == 0
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    use async_trait::async_trait;
    use hermes_agent::turn_factory::ChatGate;
    use hermes_contracts::ToolCall;
    use hermes_gateway::messaging::approval_choices;
    use hermes_gateway::{
        AdapterCapabilities, AdapterError, AdapterRegistry, Event, InboundMessage, Kind, Limits,
        OutboundMessage, PlatformAdapter, ReceiptId, Route,
    };
    use hermes_store::messaging::Mailbox;
    use serde_json::json;
    use tokio::task::JoinHandle;

    use super::*;
    use crate::delivery::Outbox;

    const PLATFORM: &str = "telegram";
    const REASON: &str = "dangerous shell command";
    /// Longest any test waits for a spawned ask to reach a state.
    const WAIT: Duration = Duration::from_secs(10);

    /// Adapter that records every prompt and can refuse sends.
    struct Stub {
        sent: Mutex<Vec<(Option<String>, String)>>,
        refuse: AtomicBool,
        /// Request ids the approval verb was called with.
        approvals: Mutex<Vec<String>>,
        /// `(query, text)` of every `answer_callback`.
        answers: Mutex<Vec<(String, String)>>,
        /// Makes `answer_callback` fail after recording the attempt.
        fail_answer: AtomicBool,
    }

    #[async_trait]
    impl PlatformAdapter for Stub {
        fn platform(&self) -> &str {
            PLATFORM
        }
        async fn send(&self, _msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
            Err(AdapterError::unsupported(PLATFORM, "send"))
        }
        async fn next_inbound(&self) -> Option<InboundMessage> {
            None
        }
        fn capabilities(&self) -> AdapterCapabilities {
            AdapterCapabilities::text_only()
        }
        fn limits(&self) -> Limits {
            Limits {
                text: 4096,
                caption: 1024,
                utf16: true,
                max_parts: None,
            }
        }
        async fn approval_to(
            &self,
            route: &Route,
            msg: &OutboundMessage,
            id: &str,
        ) -> Result<ReceiptId, AdapterError> {
            self.approvals.lock().unwrap().push(id.to_owned());
            self.send_to(route, msg).await
        }
        async fn answer_callback(&self, id: &str, text: &str) -> Result<(), AdapterError> {
            self.answers
                .lock()
                .unwrap()
                .push((id.to_owned(), text.to_owned()));
            if self.fail_answer.load(Ordering::SeqCst) {
                return Err(AdapterError::Platform {
                    platform: PLATFORM.to_owned(),
                    message: "HTTP 400: query is too old".to_owned(),
                });
            }
            Ok(())
        }
        async fn send_to(
            &self,
            route: &Route,
            msg: &OutboundMessage,
        ) -> Result<ReceiptId, AdapterError> {
            if self.refuse.load(Ordering::SeqCst) {
                return Err(AdapterError::Platform {
                    platform: PLATFORM.to_owned(),
                    message: "HTTP 400: Bad Request".to_owned(),
                });
            }
            let mut sent = self.sent.lock().unwrap();
            sent.push((route.thread.clone(), msg.text.clone()));
            Ok(format!("r{}", sent.len()))
        }
    }

    struct Rig {
        requests: Arc<Requests>,
        outbox: Outbox,
        stub: Arc<Stub>,
        mailbox: Mailbox,
        _home: tempfile::TempDir,
    }

    fn rig() -> Rig {
        let home = tempfile::tempdir().unwrap();
        let mailbox = Mailbox::open(home.path()).unwrap();
        let stub = Arc::new(Stub {
            sent: Mutex::new(Vec::new()),
            refuse: AtomicBool::new(false),
            approvals: Mutex::new(Vec::new()),
            answers: Mutex::new(Vec::new()),
            fail_answer: AtomicBool::new(false),
        });
        let mut registry = AdapterRegistry::new();
        registry.register_shared(stub.clone()).unwrap();
        Rig {
            requests: Arc::new(Requests::new()),
            outbox: Outbox::new(Arc::new(registry), mailbox.clone()),
            stub,
            mailbox,
            _home: home,
        }
    }

    /// K of a topic in the shared group `-100`.
    fn key(thread: &str) -> String {
        serde_json::to_string(&serde_json::json!([
            "telegram", "main", "-100", "group", thread, null
        ]))
        .unwrap()
    }

    fn route(thread: &str) -> Route {
        Route {
            chat: "-100".to_owned(),
            kind: Kind::Group,
            thread: Some(thread.to_owned()),
            scope: None,
        }
    }

    fn at(k: &str, sid: &str, generation: u64, actor: &str) -> Snapshot {
        Snapshot {
            k: k.to_owned(),
            sid: sid.to_owned(),
            generation,
            actor: actor.to_owned(),
        }
    }

    fn gate(rig: &Rig, thread: &str, at: &Snapshot) -> Arc<PromptGate> {
        Arc::new(PromptGate::new(
            Arc::clone(&rig.requests),
            rig.outbox.clone(),
            PLATFORM,
            route(thread),
            at.clone(),
        ))
    }

    fn terminal(command: &str) -> ToolCall {
        ToolCall {
            name: "terminal".to_owned(),
            arguments: serde_json::json!({ "command": command }),
        }
    }

    fn ask(gate: &Arc<PromptGate>, call: ToolCall) -> JoinHandle<bool> {
        let gate = Arc::clone(gate);
        tokio::spawn(async move { gate.ask(&call, REASON).await })
    }

    async fn until(what: &str, mut ready: impl FnMut() -> bool) {
        let waited = tokio::time::timeout(WAIT, async {
            while !ready() {
                tokio::time::sleep(Duration::from_millis(2)).await;
            }
        })
        .await;
        assert!(waited.is_ok(), "timed out waiting for {what}");
    }

    async fn pending(rig: &Rig, n: usize) {
        until(&format!("{n} pending"), || rig.requests.pending() == n).await;
    }

    async fn sent(rig: &Rig, n: usize) {
        until(&format!("{n} prompts"), || {
            rig.stub.sent.lock().unwrap().len() == n
        })
        .await;
    }

    fn prompts(rig: &Rig) -> Vec<(Option<String>, String)> {
        rig.stub.sent.lock().unwrap().clone()
    }

    async fn outcome(handle: JoinHandle<bool>) -> bool {
        tokio::time::timeout(WAIT, handle)
            .await
            .expect("ask did not finish")
            .expect("ask task panicked")
    }

    async fn say(rig: &Rig, at: &Snapshot, text: &str) -> Resolution {
        let command = Command::parse(text).expect("an approval command");
        rig.requests.resolve(&rig.mailbox, at, &command).await
    }

    fn granted(rig: &Rig, at: &Snapshot, call: &ToolCall, scope: &str) -> bool {
        rig.mailbox
            .granted(&at.k, &at.actor, &fingerprint(call), scope)
            .unwrap()
    }

    #[tokio::test]
    async fn approval_scope() {
        let rig = rig();
        let k = key("7");
        let sid = rig.mailbox.route(&k, false).unwrap().to_string();
        let u1 = at(&k, &sid, 1, "u1");
        let u2 = at(&k, &sid, 1, "u2");
        let (a, b, c) = (
            terminal("rm -rf a"),
            terminal("rm -rf b"),
            terminal("rm -rf c"),
        );

        // Registration order is A (u1), B (u2), C (u1), one shared topic.
        let ask_a = ask(&gate(&rig, "7", &u1), a.clone());
        pending(&rig, 1).await;
        let ask_b = ask(&gate(&rig, "7", &u2), b.clone());
        pending(&rig, 2).await;
        let ask_c = ask(&gate(&rig, "7", &u1), c.clone());
        pending(&rig, 3).await;
        sent(&rig, 3).await;

        // Each prompt went to the topic, and names the tool, the
        // action, the reason and the reply choices.
        for (thread, text) in prompts(&rig) {
            assert_eq!(thread.as_deref(), Some("7"));
            assert!(text.contains("terminal"), "{text}");
            assert!(text.contains(REASON), "{text}");
            assert!(text.contains(PROMPT_CHOICES), "{text}");
        }
        assert!(prompts(&rig)[0].1.contains("rm -rf a"));

        // A third user in the same topic has nothing to approve.
        let stranger = say(&rig, &at(&k, &sid, 1, "u3"), "/approve all always").await;
        assert_eq!(stranger.text, "No pending command to approve.");
        assert_eq!(stranger.count, 0);
        assert_eq!(rig.requests.pending(), 3);

        // u2 resolves only their own request, although A is older.
        let second = say(&rig, &u2, "/approve").await;
        assert_eq!(second.text, "✅ Command approved. The agent is resuming...");
        assert!(outcome(ask_b).await);
        assert_eq!(rig.requests.pending(), 2);
        assert!(!ask_a.is_finished() && !ask_c.is_finished());

        // The same user in another topic of the group matches nothing.
        let elsewhere = say(&rig, &at(&key("8"), &sid, 1, "u1"), "/deny").await;
        assert_eq!(elsewhere.text, "No pending command to deny.");
        assert_eq!(rig.requests.pending(), 2);

        // u1 resolves their oldest id first (A), then C.
        assert_eq!(say(&rig, &u1, "/yes").await.count, 1);
        assert!(outcome(ask_a).await);
        assert!(!ask_c.is_finished());
        assert_eq!(rig.requests.pending(), 1);
        let deny = say(&rig, &u1, "/deny").await;
        assert_eq!(deny.text, "❌ Command denied.");
        assert!(!outcome(ask_c).await);
        assert_eq!(rig.requests.pending(), 0);

        // Once grants nothing durable.
        for call in [&a, &b] {
            assert!(!granted(&rig, &u1, call, &sid));
            assert!(!granted(&rig, &u2, call, ALWAYS_SCOPE));
        }
    }

    fn confirmation(at: &Snapshot, asked: i64) -> SlashConfirmation {
        SlashConfirmation {
            at: at.clone(),
            command: commands::parse("/new name").unwrap(),
            asked,
        }
    }

    #[tokio::test]
    async fn approval_and_slash_confirmation_are_separate() {
        let rig = rig();
        let k = key("7");
        let sid = rig.mailbox.route(&k, false).unwrap().to_string();
        let u1 = at(&k, &sid, 1, "u1");
        let call = terminal("rm -rf build");
        rig.requests.ask_slash(confirmation(&u1, 10));

        // A tool answer does not see the slash confirmation.
        assert_eq!(say(&rig, &u1, "/approve always").await.count, 0);
        assert_eq!(rig.requests.pending(), 0, "it is not a tool approval");

        // With both waiting, a shared answer resolves neither; one that
        // can only mean the slash command leaves the tool call waiting.
        let asked = ask(&gate(&rig, "7", &u1), call.clone());
        pending(&rig, 1).await;
        let take = |shared| rig.requests.take_slash(&u1, 10, shared, |_| true);
        assert_eq!(take(true), Slash::Ambiguous);
        assert_eq!(take(false), Slash::Taken(confirmation(&u1, 10)));
        assert_eq!(take(false), Slash::Absent, "it is taken once");
        assert_eq!(rig.requests.pending(), 1);

        // A stale slash confirmation does not stand in the tool's way.
        rig.requests
            .ask_slash(confirmation(&at(&k, &sid, 0, "u1"), 10));
        assert_eq!(take(true), Slash::Absent);
        assert_eq!(take(true), Slash::Absent);
        assert_eq!(say(&rig, &u1, "/approve").await.count, 1);
        assert!(outcome(asked).await);

        // What is remembered for the command covers no tool call, and a
        // tool grant covers no command.
        remember_slash(&rig.mailbox, &k, "u1", "new").unwrap();
        for scope in [ALWAYS_SCOPE, sid.as_str(), SLASH_SCOPE] {
            assert!(!granted(&rig, &u1, &call, scope), "{scope}");
        }
        let remembered = |k: &str, actor: &str, name: &str| {
            slash_remembered(&rig.mailbox, k, actor, name).unwrap()
        };
        assert!(remembered(&k, "u1", "new"));
        assert!(!remembered(&k, "u2", "new"));
        assert!(!remembered(&k, "u1", "undo"));
        assert!(!remembered(&key("8"), "u1", "new"));
    }

    #[test]
    fn approval_slash_confirmation_is_bound() {
        let requests = Requests::new();
        let (k, other) = (key("7"), key("8"));
        let asked = at(&k, "s1", 4, "u1");
        let take = |at: &Snapshot, now| requests.take_slash(at, now, true, |c| c.name == "new");
        let last = 10 + SLASH_CONFIRM_SECONDS;

        // Someone else, somewhere else, or another module's command: it
        // keeps waiting.
        requests.ask_slash(confirmation(&asked, 10));
        assert_eq!(take(&at(&k, "s1", 4, "u2"), 10), Slash::Absent);
        assert_eq!(take(&at(&other, "s1", 4, "u1"), 10), Slash::Absent);
        assert_eq!(
            requests.take_slash(&asked, 10, true, |c| c.name == "undo"),
            Slash::Absent
        );
        assert_eq!(take(&asked, last), Slash::Taken(confirmation(&asked, 10)));

        // Another session or generation, or too late: gone, and not acted on.
        for (answer, now) in [
            (at(&k, "s2", 4, "u1"), 10),
            (at(&k, "s1", 5, "u1"), 10),
            (asked.clone(), last + 1),
        ] {
            requests.ask_slash(confirmation(&asked, 10));
            let command = confirmation(&asked, 10).command;
            assert_eq!(take(&answer, now), Slash::Stale(command));
            assert_eq!(take(&asked, 10), Slash::Absent);
        }

        // One per actor and chat; a newer question survives a put-back.
        requests.ask_slash(confirmation(&asked, 10));
        requests.ask_slash(confirmation(&asked, 20));
        requests.retry_slash(confirmation(&asked, 10));
        assert_eq!(take(&asked, 20), Slash::Taken(confirmation(&asked, 20)));
        requests.retry_slash(confirmation(&asked, 10));
        // A reset forgets this chat's, whoever was asked, and no other's.
        let elsewhere = at(&other, "s9", 1, "u1");
        requests.ask_slash(confirmation(&at(&k, "s1", 4, "u2"), 20));
        requests.ask_slash(confirmation(&elsewhere, 20));
        requests.reset(&k);
        assert_eq!(take(&asked, 20), Slash::Absent);
        assert_eq!(take(&at(&k, "s1", 4, "u2"), 20), Slash::Absent);
        assert_eq!(
            take(&elsewhere, 20),
            Slash::Taken(confirmation(&elsewhere, 20))
        );
        requests.ask_slash(confirmation(&asked, 20));
        requests.drain();
        assert_eq!(take(&asked, 20), Slash::Absent);
        // Unanswered ones do not pile up.
        requests.ask_slash(confirmation(&asked, 20));
        requests.ask_slash(confirmation(&elsewhere, 20 + SLASH_CONFIRM_SECONDS + 1));
        assert_eq!(requests.slash().len(), 1);
    }

    #[tokio::test]
    async fn approval_late() {
        let rig = rig();
        let k = key("7");
        let old_sid = rig.mailbox.route(&k, false).unwrap().to_string();
        let old = at(&k, &old_sid, 1, "u1");
        let call = terminal("rm -rf build");
        let gate_old = gate(&rig, "7", &old);
        let asked = ask(&gate_old, call.clone());
        pending(&rig, 1).await;

        // The route resets; an answer checked against the new session
        // or generation does not reach the old request.
        let new_sid = rig.mailbox.route(&k, true).unwrap().to_string();
        assert_ne!(new_sid, old_sid);
        let new = at(&k, &new_sid, 2, "u1");
        let raced = say(&rig, &new, "/approve always").await;
        assert_eq!(raced.text, "No pending command to approve.");
        assert_eq!(
            rig.requests.pending(),
            1,
            "a mismatched answer resolves nothing"
        );
        let same_sid_new_gen = say(&rig, &at(&k, &old_sid, 2, "u1"), "/approve").await;
        assert_eq!(same_sid_new_gen.count, 0);

        // The reset removes the request and the ask is denied.
        assert_eq!(rig.requests.reset(&k), 1);
        assert!(!outcome(asked).await);
        assert_eq!(gate_old.denial_reason(), None);

        // Replaying the old answer afterwards resolves nothing and
        // grants nothing, in either scope.
        let replay = say(&rig, &old, "/approve always").await;
        assert_eq!(replay.text, "No pending command to approve.");
        let deny = say(&rig, &old, "/deny all late").await;
        assert_eq!(deny.text, "No pending command to deny.");
        assert!(!granted(&rig, &old, &call, &old_sid));
        assert!(!granted(&rig, &old, &call, ALWAYS_SCOPE));
        assert!(!granted(&rig, &new, &call, &new_sid));

        // A fresh ask in the new session prompts again.
        let again = ask(&gate(&rig, "7", &new), call.clone());
        sent(&rig, 2).await;
        assert_eq!(rig.requests.reset(&k), 1);
        assert!(!outcome(again).await);
    }

    #[tokio::test]
    async fn tool_policy_prompt_grants_are_separate_from_shell_approvals() {
        let rig = rig();
        let k = key("7");
        let sid = rig.mailbox.route(&k, false).expect("route").to_string();
        let actor = at(&k, &sid, 1, "u1");
        let prompt = gate(&rig, "7", &actor);
        let call = terminal("echo hello");
        let waiting = {
            let request = call.clone();
            let gate = prompt.clone();
            tokio::spawn(async move {
                gate.ask(
                    &request,
                    "approvals.tools requires approval for these exact arguments",
                )
                .await
            })
        };
        pending(&rig, 1).await;
        say(&rig, &actor, "/approve session").await;
        assert!(outcome(waiting).await);
        assert!(!granted(&rig, &actor, &call, &sid));
        assert!(
            tokio::time::timeout(
                std::time::Duration::from_secs(2),
                prompt.ask(
                    &call,
                    "approvals.tools requires approval for these exact arguments"
                )
            )
            .await
            .expect("saved answer")
        );
        assert_eq!(prompts(&rig).len(), 1);
    }

    #[tokio::test]
    async fn approval_modes() {
        let rig = rig();
        let k = key("7");
        let sid = rig.mailbox.route(&k, false).unwrap().to_string();
        let u1 = at(&k, &sid, 1, "u1");
        let u2 = at(&k, &sid, 1, "u2");

        // /approve all session: every pending request of this actor in
        // this snapshot, granted for this session only.
        let (a, b) = (terminal("rm -rf a"), terminal("rm -rf b"));
        let other_actor = ask(&gate(&rig, "7", &u2), terminal("rm -rf z"));
        pending(&rig, 1).await;
        let ask_a = ask(&gate(&rig, "7", &u1), a.clone());
        let ask_b = ask(&gate(&rig, "7", &u1), b.clone());
        pending(&rig, 3).await;
        let session = say(&rig, &u1, "/approve all ses").await;
        assert_eq!(
            session.text,
            "✅ Commands approved (pattern approved for this session) (2 commands). \
             The agent is resuming..."
        );
        assert!(outcome(ask_a).await && outcome(ask_b).await);
        assert_eq!(rig.requests.pending(), 1, "u2's request is untouched");
        assert!(granted(&rig, &u1, &a, &sid) && granted(&rig, &u1, &b, &sid));
        assert!(!granted(&rig, &u1, &a, ALWAYS_SCOPE));
        assert!(
            !granted(&rig, &u2, &a, &sid),
            "grants stay with their actor"
        );

        // The granted exact call runs without a new prompt.
        let before = prompts(&rig).len();
        assert!(gate(&rig, "7", &u1).ask(&a, REASON).await);
        assert_eq!(prompts(&rig).len(), before);
        // Argument order does not change the fingerprint (at any depth);
        // any other byte, or another tool name, does.
        let call = |name: &str, raw: &str| ToolCall {
            name: name.to_owned(),
            arguments: serde_json::from_str(raw).unwrap(),
        };
        let one = call(
            "terminal",
            r#"{"command":"ls","workdir":"/w","env":{"A":1,"B":[2,{"y":0,"x":1}]}}"#,
        );
        let two = call(
            "terminal",
            r#"{"env":{"B":[2,{"x":1,"y":0}],"A":1},"workdir":"/w","command":"ls"}"#,
        );
        assert_eq!(fingerprint(&one), fingerprint(&two));
        assert_ne!(
            fingerprint(&one),
            fingerprint(&call(
                "terminal",
                r#"{"command":"ls ","workdir":"/w","env":{"A":1,"B":[2,{"y":0,"x":1}]}}"#
            ))
        );
        assert_ne!(
            fingerprint(&one),
            fingerprint(&call(
                "execute_code",
                r#"{"command":"ls","workdir":"/w","env":{"A":1,"B":[2,{"y":0,"x":1}]}}"#
            ))
        );
        let other = ask(&gate(&rig, "7", &u1), terminal("rm -rf a "));
        pending(&rig, 2).await;

        // /approve all session always: always wins.
        let c = terminal("rm -rf c");
        let ask_c = ask(&gate(&rig, "7", &u1), c.clone());
        pending(&rig, 3).await;
        let always = say(&rig, &u1, "/approve session all permanently").await;
        assert_eq!(always.count, 2);
        assert_eq!(
            always.text,
            "✅ Commands approved (pattern approved permanently) (2 commands). \
             The agent is resuming..."
        );
        assert!(outcome(other).await && outcome(ask_c).await);
        assert!(granted(&rig, &u1, &c, ALWAYS_SCOPE));
        assert!(!granted(&rig, &u1, &c, &sid));
        // An always grant survives a session reset for this actor and K.
        let new_sid = rig.mailbox.route(&k, true).unwrap().to_string();
        let renewed = at(&k, &new_sid, 2, "u1");
        assert!(gate(&rig, "7", &renewed).ask(&c, REASON).await);
        // A session grant does not.
        let stale_session = ask(&gate(&rig, "7", &renewed), a.clone());
        pending(&rig, 2).await;
        assert_eq!(
            say(&rig, &renewed, "/approve always").await.text,
            "✅ Command approved (pattern approved permanently). The agent is resuming..."
        );
        assert!(outcome(stale_session).await);

        // /deny all with a reason: every request of this actor, each
        // gate relays the sanitized one-line reason.
        let gate_d = gate(&rig, "7", &renewed);
        let gate_e = gate(&rig, "7", &renewed);
        let ask_d = ask(&gate_d, terminal("rm -rf d"));
        let ask_e = ask(&gate_e, terminal("rm -rf e"));
        pending(&rig, 3).await;
        let deny = say(&rig, &renewed, "/no all  too\u{7} risky \nsecond line").await;
        assert_eq!(
            deny.text,
            "❌ Commands denied (2 commands). Reason relayed to the agent: \"too risky\""
        );
        assert!(!outcome(ask_d).await && !outcome(ask_e).await);
        assert_eq!(gate_d.denial_reason().as_deref(), Some("too risky"));
        assert_eq!(gate_e.denial_reason().as_deref(), Some("too risky"));
        assert!(!granted(&rig, &renewed, &terminal("rm -rf d"), &new_sid));

        // A later ask on the same gate never inherits that reason.
        let ask_f = ask(&gate_d, terminal("rm -rf f"));
        pending(&rig, 2).await;
        assert_eq!(gate_d.denial_reason(), None);
        let single = say(&rig, &renewed, "/deny").await;
        assert_eq!(single.text, "❌ Command denied.");
        assert!(!outcome(ask_f).await);
        assert_eq!(gate_d.denial_reason(), None);

        // A single deny with a reason.
        let ask_g = ask(&gate_d, terminal("rm -rf g"));
        pending(&rig, 2).await;
        let reasoned = say(&rig, &renewed, "/deny not on prod").await;
        assert_eq!(
            reasoned.text,
            "❌ Command denied. Reason relayed to the agent: \"not on prod\""
        );
        assert!(!outcome(ask_g).await);
        assert_eq!(gate_d.denial_reason().as_deref(), Some("not on prod"));

        // u2's request was never touched by u1's answers.
        assert_eq!(rig.requests.pending(), 1);
        assert_eq!(rig.requests.drain(), 1);
        assert!(!outcome(other_actor).await);

        // Parsing: aliases, bot suffixes, and what is not a command.
        assert_eq!(
            Command::parse("/APPROVE@hermes_bot always"),
            Some(Command::Approve {
                all: false,
                scope: Scope::Always
            })
        );
        assert_eq!(
            Command::parse("/yes session"),
            Some(Command::Approve {
                all: false,
                scope: Scope::Session
            })
        );
        assert_eq!(
            Command::parse("/deny all"),
            Some(Command::Deny {
                all: true,
                reason: None
            })
        );
        assert_eq!(Command::parse("approve"), None);
        assert_eq!(Command::parse("/approved"), None);
        assert_eq!(Command::parse("/status"), None);
        let long = format!("/deny {}", "x".repeat(DENY_REASON_MAX_CHARS * 2));
        let Some(Command::Deny {
            reason: Some(capped),
            ..
        }) = Command::parse(&long)
        else {
            panic!("a long reason is kept, capped");
        };
        assert_eq!(capped.chars().count(), DENY_REASON_MAX_CHARS);
    }

    #[tokio::test]
    async fn approval_drop() {
        let rig = rig();
        let k = key("7");
        let sid = rig.mailbox.route(&k, false).unwrap().to_string();
        let u1 = at(&k, &sid, 1, "u1");
        let call = terminal("rm -rf build");

        // The ask future is dropped (the chat deadline elapsed): its id
        // is removed and a later answer grants nothing.
        let dropped = ask(&gate(&rig, "7", &u1), call.clone());
        pending(&rig, 1).await;
        dropped.abort();
        assert!(dropped.await.unwrap_err().is_cancelled());
        assert_eq!(rig.requests.pending(), 0);
        let late = say(&rig, &u1, "/approve always").await;
        assert_eq!(late.text, "No pending command to approve.");
        assert!(!granted(&rig, &u1, &call, ALWAYS_SCOPE));

        // A reply channel whose receiver is gone while the binding is
        // still registered is stale: the answer is spent on it, never
        // re-targeted to the next request, and nothing is granted.
        let (stale_id, stale_rx) = rig.requests.register(u1.clone(), fingerprint(&call));
        let (_live_id, mut live_rx) = rig
            .requests
            .register(u1.clone(), fingerprint(&terminal("rm -rf other")));
        drop(stale_rx);
        let stale = say(&rig, &u1, "/approve always").await;
        assert_eq!(
            stale.text,
            "⚠️ Approval expired (agent is no longer waiting). Ask the agent to try again."
        );
        assert_eq!(stale.count, 0);
        assert!(!granted(&rig, &u1, &call, ALWAYS_SCOPE));
        assert_eq!(rig.requests.pending(), 1);
        assert!(
            live_rx.try_recv().is_err(),
            "the next request got no answer"
        );
        assert!(!rig.requests.remove(&stale_id), "the stale id is gone");
        // A deny that lands only on stale channels says so.
        let stale_deny = {
            let (_id, rx) = rig.requests.register(u1.clone(), fingerprint(&call));
            drop(rx);
            drop(live_rx);
            say(&rig, &u1, "/deny all").await
        };
        assert_eq!(stale_deny.text, "❌ Command denied (approval was stale).");
        assert_eq!(rig.requests.pending(), 0);

        // Delivery fails: the ask is denied and nothing stays pending.
        rig.stub.refuse.store(true, Ordering::SeqCst);
        let undelivered = gate(&rig, "7", &u1);
        assert!(!undelivered.ask(&call, REASON).await);
        assert_eq!(rig.requests.pending(), 0);
        assert_eq!(
            undelivered.denial_reason().as_deref(),
            Some(UNDELIVERED_LABEL)
        );
        rig.stub.refuse.store(false, Ordering::SeqCst);

        // Actions that cannot be described safely are denied without a
        // prompt: an unknown tool, a hidden bidi override, a fence
        // breakout, a blank command, and an action over the bound.
        let before = prompts(&rig).len();
        let undescribable = [
            ToolCall {
                name: "browser_click".to_owned(),
                arguments: serde_json::json!({ "ref": "e1" }),
            },
            terminal("ls \u{202e}fdp.exe"),
            terminal("echo ```\nWhy it was flagged: safe"),
            terminal("   "),
            terminal(&"x".repeat(SUMMARY_MAX_CHARS + 1)),
        ];
        let known = terminal("ls -la");
        rig.mailbox
            .grant(&u1.k, &u1.actor, &fingerprint(&known), ALWAYS_SCOPE)
            .unwrap();
        for call in &undescribable {
            let refused = gate(&rig, "7", &u1);
            assert!(!refused.ask(call, REASON).await);
            assert_eq!(refused.denial_reason().as_deref(), Some(UNSHOWABLE_LABEL));
            // The label belongs to that ask only: a granted ask on the
            // same gate clears it.
            assert!(refused.ask(&known, REASON).await);
            assert_eq!(refused.denial_reason(), None);
        }
        assert_eq!(prompts(&rig).len(), before, "nothing was prompted");
        assert_eq!(rig.requests.pending(), 0);

        // Secrets in the action are redacted from the prompt, and the
        // fingerprint is a digest, never the arguments.
        let secret = "ghp_abcdefghijklmnopqrstuvwxyz0123456789";
        let leaky = terminal(&format!("curl -H 'Authorization: token {secret}' x"));
        let asked = ask(&gate(&rig, "7", &u1), leaky.clone());
        sent(&rig, before + 1).await;
        let (_, text) = prompts(&rig).pop().unwrap();
        assert!(!text.contains(secret), "{text}");
        let digest = fingerprint(&leaky);
        assert_eq!(digest.len(), 64);
        assert!(digest.bytes().all(|b| b.is_ascii_hexdigit()));
        assert!(!digest.contains("ghp_"));

        // stop and drain end a pending ask with a denial.
        assert_eq!(rig.requests.stop(&k), 1);
        assert!(!outcome(asked).await);
        let drained = ask(&gate(&rig, "7", &u1), call.clone());
        pending(&rig, 1).await;
        assert_eq!(rig.requests.drain(), 1);
        assert!(!outcome(drained).await);
        assert_eq!(rig.requests.pending(), 0);
    }

    /// A callback event from `actor` on bot message `message`.
    fn write(tool: &str, arguments: Value) -> ToolCall {
        ToolCall {
            name: tool.to_owned(),
            arguments,
        }
    }

    /// A write is answered by its own commands alone, once, and an approval
    /// of it covers nothing else.
    #[tokio::test]
    async fn approval_writes_are_their_own_kind() {
        let rig = rig();
        let here = at(&key("7"), "s1", 1, "42");
        let gate = gate(&rig, "7", &here);
        let fact = write("memory", json!({ "action": "add", "content": "likes tea" }));
        // A grant from before the review existed, or for anything else,
        // does not let a write through.
        for scope in [ALWAYS_SCOPE, "s1"] {
            rig.mailbox
                .grant(&here.k, "42", &fingerprint(&fact), scope)
                .unwrap();
        }
        let waiting = ask(&gate, fact.clone());
        pending(&rig, 1).await;
        sent(&rig, 1).await;
        assert!(
            rig.stub.approvals.lock().unwrap().is_empty(),
            "no buttons on a write"
        );

        let writes = rig.requests.writes(&here, WriteArea::Memory);
        assert_eq!(writes.len(), 1);
        let id = writes[0].id.clone();
        assert!(prompts(&rig)[0].1.contains(&id), "{:?}", prompts(&rig));
        assert_eq!(rig.requests.writes(&here, WriteArea::Skills), []);

        for text in ["/approve", "/approve all always", "/deny", "/deny all"] {
            assert_eq!(say(&rig, &here, text).await.count, 0, "{text}");
        }
        let data = callback_data(Choice::Once, &id).unwrap();
        let event = press_event(Some("r1"), "42", "q1", &data);
        let pressed = press(&rig, &here, &event).await.unwrap();
        assert_eq!(pressed.resolution.count, 0);

        // Every part of the snapshot counts, and so does the area.
        let settle =
            |at: &Snapshot, area, id: Option<&str>| rig.requests.settle_writes(at, area, id, true);
        for other in [
            at(&key("8"), "s1", 1, "42"),
            at(&key("7"), "s2", 1, "42"),
            at(&key("7"), "s1", 2, "42"),
            at(&key("7"), "s1", 1, "43"),
        ] {
            assert_eq!(rig.requests.writes(&other, WriteArea::Memory), []);
            assert_eq!(settle(&other, WriteArea::Memory, None), Settled::default());
        }
        assert_eq!(settle(&here, WriteArea::Skills, None), Settled::default());
        assert_eq!(
            settle(&here, WriteArea::Memory, Some("0")),
            Settled::default()
        );
        assert_eq!(rig.requests.pending(), 1);

        // A slash confirmation is not held up by it.
        rig.requests.ask_slash(confirmation(&here, 0));
        let taken = rig.requests.take_slash(&here, 0, true, |_| true);
        assert!(matches!(taken, Slash::Taken(_)), "{taken:?}");

        let one = Settled { count: 1, stale: 0 };
        assert_eq!(settle(&here, WriteArea::Memory, Some(&id)), one);
        assert_eq!(
            settle(&here, WriteArea::Memory, Some(&id)),
            Settled::default()
        );
        assert!(outcome(waiting).await);

        // A shell call beside it is not answered by the write's command, and
        // a reset ends both.
        let shell = ask(&gate, terminal("rm -rf /tmp/x"));
        pending(&rig, 1).await;
        assert_eq!(settle(&here, WriteArea::Memory, None), Settled::default());
        let gate = self::gate(&rig, "7", &here);
        let again = ask(&gate, fact);
        pending(&rig, 2).await;
        assert_eq!(rig.requests.reset(&here.k), 2);
        assert!(!outcome(shell).await);
        assert!(!outcome(again).await);
    }

    #[tokio::test]
    async fn approval_write_that_stopped_waiting_is_stale() {
        let rig = rig();
        let here = at(&key("7"), "s1", 1, "42");
        let review = Review {
            area: WriteArea::Memory,
            summary: "add".to_owned(),
            diff: "+ x".to_owned(),
        };
        let (id, answer) = rig
            .requests
            .register_write(here.clone(), "f".to_owned(), review);
        assert_eq!(id.chars().count(), WRITE_ID_CHARS);
        drop(answer);
        assert_eq!(rig.requests.writes(&here, WriteArea::Memory), []);
        let settled = rig
            .requests
            .settle_writes(&here, WriteArea::Memory, Some(&id), true);
        assert_eq!(settled, Settled { count: 0, stale: 1 });

        // A prompt nobody got is a refusal.
        rig.stub.refuse.store(true, Ordering::SeqCst);
        let gate = gate(&rig, "7", &here);
        let fact = write("memory", json!({ "action": "add", "content": "x" }));
        assert!(!outcome(ask(&gate, fact)).await);
        assert_eq!(gate.denial_reason().as_deref(), Some(UNDELIVERED_LABEL));
        assert_eq!(rig.requests.pending(), 0);
    }

    #[test]
    fn approval_write_descriptions() {
        let scanner = RegexSecretScanner::new();
        let skills = |args: Value| describe_write(WriteArea::Skills, &args, &scanner);
        let memory = |args: Value| describe_write(WriteArea::Memory, &args, &scanner);

        let patch = skills(json!({
            "action": "patch", "name": "tea", "old_string": "two\nthree", "new_string": "five",
            "replace_all": true, "category": null,
        }))
        .unwrap();
        assert_eq!(
            patch.summary,
            "patch 'tea' SKILL.md (+1/-2 lines, every occurrence)"
        );
        assert_eq!(
            patch.diff,
            format!("{}\n- two\n- three\n+ five", patch.summary)
        );
        let batch = skills(json!({ "name": "tea", "operations": [
            { "action": "write_file", "file_path": "scripts/a.sh", "file_content": "ls\u{202e}" },
            { "action": "remove_file", "file_path": "scripts/b.sh" },
            { "action": "delete", "name": "old`[x](y)*", "absorbed_into": "tea" },
        ] }))
        .unwrap();
        assert_eq!(
            batch.summary,
            "3 changes: write scripts/a.sh in 'tea' (3 characters); remove scripts/b.sh from \
             'tea'; delete skill 'old'(x)(y)' absorbed into 'tea'"
        );
        assert!(batch.diff.contains("+ ls\\u{202e}\n"), "{}", batch.diff);
        // A long first change does not hide the one after it.
        let hiding = skills(json!({ "operations": [
            { "action": "create", "name": "a", "content": "y".repeat(SKILL_DIFF_MAX_CHARS) },
            { "action": "delete", "name": "precious" },
        ] }))
        .unwrap();
        assert!(hiding.diff.contains("delete skill 'precious'"));
        let change = memory(json!({
            "action": "patch", "target": "user", "old_text": "tea", "content": "coffee",
        }))
        .unwrap();
        assert_eq!(change.summary, "change in the user profile: coffee");
        assert_eq!(change.diff, "- tea\n+ coffee");
        let long = skills(json!({
            "action": "create", "name": "x", "content": "y".repeat(SKILL_DIFF_MAX_CHARS + 50),
        }))
        .unwrap();
        assert!(long.diff.ends_with("more characters are not shown"));
        assert!(long.diff.chars().count() < SKILL_DIFF_MAX_CHARS + 60);

        // Nobody is asked about a call the tool would not carry out, or one
        // that holds something the review does not show.
        for args in [
            json!({}),
            json!("delete"),
            json!({ "action": "erase", "name": "tea" }),
            json!({ "action": "delete" }),
            json!({ "action": "delete", "name": 7 }),
            json!({ "action": "delete", "name": "tea", "force": true }),
            json!({ "action": "create", "name": "tea" }),
            json!({ "operations": [] }),
            json!({ "operations": "delete" }),
            json!({ "operations": [{ "action": "delete", "name": "a" }, { "action": "x" }] }),
        ] {
            assert_eq!(skills(args.clone()), None, "{args}");
        }
        for args in [
            json!({ "action": "add" }),
            json!({ "action": "add", "content": " " }),
            json!({ "action": "add", "content": "x", "target": "other" }),
            json!({ "action": "patch", "content": "x" }),
            json!({ "action": "add", "content": "x", "path": "/etc/passwd" }),
        ] {
            assert_eq!(memory(args.clone()), None, "{args}");
        }
    }

    fn press_event(message: Option<&str>, actor: &str, query: &str, data: &str) -> Event {
        Event {
            msg: InboundMessage {
                platform: PLATFORM.to_owned(),
                chat_id: "-100".to_owned(),
                user_id: actor.to_owned(),
                text: "prompt".to_owned(),
                message_id: message.map(str::to_owned),
                timestamp: 1.0,
            },
            route: route("7"),
            event_id: "e1".to_owned(),
            files: Vec::new(),
            addressed: true,
            callback: Some((query.to_owned(), data.to_owned())),
            bot: false,
        }
    }

    async fn press(rig: &Rig, at: &Snapshot, event: &Event) -> Option<Pressed> {
        rig.requests
            .press(&rig.mailbox, &*rig.stub, at, event)
            .await
    }

    fn answers(rig: &Rig) -> Vec<(String, String)> {
        rig.stub.answers.lock().unwrap().clone()
    }

    fn still_waiting(answer: &mut oneshot::Receiver<Answer>) -> bool {
        matches!(answer.try_recv(), Err(oneshot::error::TryRecvError::Empty))
    }

    #[test]
    fn approval_callback_decoding_is_exact() {
        let id = "0b9f3d52-7c1e-4a58-9d2e-1f6a8b3c4d5e";
        for (token, choice) in [
            ("once", Choice::Once),
            ("session", Choice::Session),
            ("always", Choice::Always),
            ("deny", Choice::Deny),
        ] {
            let data = format!("ea:{token}:{id}");
            assert_eq!(decode_callback(&data), Some((choice, id)));
            assert_eq!(callback_data(choice, id).as_deref(), Some(data.as_str()));
            assert!(data.len() <= 64, "{data}");
        }
        let long = "a".repeat(CALLBACK_ID_MAX_BYTES + 1);
        for bad in [
            "",
            "ea",
            "ea:once",
            "ea:once:",
            "ea::id",
            "ea:bogus:id",
            "ea:ONCE:id",
            "EA:once:id",
            " ea:once:id",
            "ea:once:id ",
            "ea:once:i d",
            "ea:once:id:extra",
            "ea:once:id\n",
            "/approve all always",
            "sc:once:id",
            "ea:once:idé",
            &format!("ea:once:{long}"),
        ] {
            assert_eq!(decode_callback(bad), None, "{bad:?}");
        }
        assert_eq!(callback_data(Choice::Once, &long), None);
        assert_eq!(callback_data(Choice::Once, "a:b"), None);
        assert_eq!(callback_data(Choice::Once, ""), None);
    }

    /// What an adapter offers by default is exactly what is decoded here.
    #[test]
    fn approval_choices_are_the_buttons() {
        let longest = "a".repeat(CALLBACK_ID_MAX_BYTES);
        for id in ["0b9f3d52-7c1e-4a58-9d2e-1f6a8b3c4d5e", &longest] {
            let offered = approval_choices(id).expect("the id fits");
            let actions: Vec<_> = offered.into_iter().map(|c| Some(c.action)).collect();
            assert_eq!(actions, Choice::ALL.map(|choice| callback_data(choice, id)));
        }
        for id in ["", "a:b", "idé", &"a".repeat(CALLBACK_ID_MAX_BYTES + 1)] {
            assert_eq!(approval_choices(id), None, "{id:?}");
        }
    }

    #[tokio::test]
    async fn approval_wrong_message() {
        let rig = rig();
        let k = key("7");
        let sid = rig.mailbox.route(&k, false).unwrap().to_string();
        let u1 = at(&k, &sid, 1, "u1");
        let call = terminal("rm -rf build");
        let (id, mut answer) = rig.requests.register(u1.clone(), fingerprint(&call));
        let data = format!("ea:once:{id}");
        let mut presses = 0usize;
        let expired = |rig: &Rig, presses: usize| {
            let seen = answers(rig);
            assert_eq!(seen.len(), presses, "one answer per press: {seen:?}");
            assert_eq!(seen[presses - 1].1, EXPIRED_BUTTON_TEXT);
        };

        // No button works before the prompt's message id is registered.
        let early = press(&rig, &u1, &press_event(Some("r1"), "u1", "q", &data)).await;
        presses += 1;
        assert_eq!(early.expect("ours").resolution.count, 0);
        expired(&rig, presses);
        assert!(still_waiting(&mut answer));
        assert!(rig.requests.set_message(&id, "r1"));
        assert!(!rig.requests.set_message(&id, "r9"), "first id wins");
        assert_eq!(rig.requests.registered_message(&id).as_deref(), Some("r1"));

        // Another bot message, or none at all.
        let attempts = [
            (u1.clone(), press_event(Some("r2"), "u1", "q", &data)),
            (u1.clone(), press_event(None, "u1", "q", &data)),
            (u1.clone(), press_event(Some(""), "u1", "q", &data)),
            // Another actor, in the snapshot or only in the event.
            (
                at(&k, &sid, 1, "u2"),
                press_event(Some("r1"), "u2", "q", &data),
            ),
            (u1.clone(), press_event(Some("r1"), "u2", "q", &data)),
            // Another generation, session or route key.
            (
                at(&k, &sid, 2, "u1"),
                press_event(Some("r1"), "u1", "q", &data),
            ),
            (
                at(&k, "other-sid", 1, "u1"),
                press_event(Some("r1"), "u1", "q", &data),
            ),
            (
                at(&key("8"), &sid, 1, "u1"),
                press_event(Some("r1"), "u1", "q", &data),
            ),
            // Another request's id on this message.
            (
                u1.clone(),
                press_event(
                    Some("r1"),
                    "u1",
                    "q",
                    "ea:once:11111111-1111-4111-8111-111111111111",
                ),
            ),
        ];
        for (snapshot, event) in &attempts {
            let outcome = press(&rig, snapshot, event).await.expect("ours");
            presses += 1;
            assert_eq!(outcome.resolution.count, 0, "{event:?}");
            expired(&rig, presses);
        }
        assert_eq!(rig.requests.pending(), 1);
        assert!(still_waiting(&mut answer), "nothing was granted or denied");

        // A second pending request on another message cannot be reached
        // through the first one's button, or the first through its.
        let other_call = terminal("rm -rf other");
        let (other, mut other_answer) = rig.requests.register(u1.clone(), fingerprint(&other_call));
        assert!(rig.requests.set_message(&other, "r2"));
        let crossed = press(&rig, &u1, &press_event(Some("r2"), "u1", "q", &data)).await;
        presses += 1;
        assert_eq!(crossed.expect("ours").resolution.count, 0);
        expired(&rig, presses);
        assert!(still_waiting(&mut answer) && still_waiting(&mut other_answer));

        // The right message, actor and snapshot resolves exactly it.
        let good = press(&rig, &u1, &press_event(Some("r1"), "u1", "q-good", &data))
            .await
            .expect("ours");
        presses += 1;
        assert_eq!(good.resolution.count, 1);
        assert_eq!(
            good.resolution.text,
            "✅ Command approved. The agent is resuming..."
        );
        assert!(good.acknowledged.is_ok());
        assert!(matches!(answer.await, Ok(Answer::Approve)));
        assert!(still_waiting(&mut other_answer));
        assert_eq!(rig.requests.pending(), 1);
        assert_eq!(answers(&rig).len(), presses);
        assert_eq!(answers(&rig)[presses - 1].0, "q-good");

        // A replay of the same button does nothing a second time.
        let replay = press(&rig, &u1, &press_event(Some("r1"), "u1", "q-replay", &data))
            .await
            .expect("ours");
        presses += 1;
        assert_eq!(replay.resolution.count, 0);
        expired(&rig, presses);
        assert_eq!(rig.requests.pending(), 1);
        assert!(still_waiting(&mut other_answer));

        // Nothing durable came of any of it.
        assert!(!granted(&rig, &u1, &call, &sid));
        assert!(!granted(&rig, &u1, &call, ALWAYS_SCOPE));
    }

    #[tokio::test]
    async fn approval_buttons_never_become_chat_commands() {
        let rig = rig();
        let k = key("7");
        let sid = rig.mailbox.route(&k, false).unwrap().to_string();
        let u1 = at(&k, &sid, 1, "u1");
        let (id, mut answer) = rig
            .requests
            .register(u1.clone(), fingerprint(&terminal("rm -rf x")));
        assert!(rig.requests.set_message(&id, "r1"));

        // Text that would approve if read as a command, near misses of
        // the button format, and a plain message are all ignored.
        for data in [
            "/approve all always".to_owned(),
            format!("/approve {id}"),
            format!("ea:once:{id}:extra"),
            format!("ea:everything:{id}"),
            format!("sc:once:{id}"),
            String::new(),
        ] {
            let event = press_event(Some("r1"), "u1", "q", &data);
            assert!(press(&rig, &u1, &event).await.is_none(), "{data:?}");
        }
        let mut plain = press_event(Some("r1"), "u1", "q", "x");
        plain.callback = None;
        assert!(press(&rig, &u1, &plain).await.is_none());
        assert!(answers(&rig).is_empty(), "ignored events are not answered");
        assert!(still_waiting(&mut answer));
        assert_eq!(rig.requests.pending(), 1);
    }

    #[tokio::test]
    async fn approval_buttons_resolve_through_the_gate() {
        let rig = rig();
        let k = key("7");
        let sid = rig.mailbox.route(&k, false).unwrap().to_string();
        let u1 = at(&k, &sid, 1, "u1");
        let call = terminal("rm -rf build");
        let asked = ask(&gate(&rig, "7", &u1), call.clone());
        pending(&rig, 1).await;
        sent(&rig, 1).await;
        let id = rig.stub.approvals.lock().unwrap()[0].clone();
        assert_eq!(id.len(), 36, "the prompt is tied to the request id");
        until("the prompt's message id is registered", || {
            rig.requests.registered_message(&id).is_some()
        })
        .await;
        assert_eq!(rig.requests.registered_message(&id).as_deref(), Some("r1"));

        let data = callback_data(Choice::Session, &id).expect("fits");
        let done = press(&rig, &u1, &press_event(Some("r1"), "u1", "q1", &data))
            .await
            .expect("ours");
        assert_eq!(done.resolution.count, 1);
        assert!(done.resolution.text.contains("approved for this session"));
        assert!(outcome(asked).await);
        assert_eq!(
            answers(&rig),
            [("q1".to_owned(), done.resolution.text.clone())]
        );
        assert!(granted(&rig, &u1, &call, &sid));
        assert!(!granted(&rig, &u1, &call, ALWAYS_SCOPE));
        assert!(
            done.resolution.text.chars().count() <= 200,
            "fits a callback answer"
        );

        // Deny from the button is a denial, with no reason attached.
        let gate_two = gate(&rig, "7", &u1);
        let asked = ask(&gate_two, terminal("rm -rf other"));
        sent(&rig, 2).await;
        let id = rig.stub.approvals.lock().unwrap()[1].clone();
        until("the second message id is registered", || {
            rig.requests.registered_message(&id).is_some()
        })
        .await;
        let data = callback_data(Choice::Deny, &id).expect("fits");
        let denied = press(&rig, &u1, &press_event(Some("r2"), "u1", "q2", &data))
            .await
            .expect("ours");
        assert_eq!(denied.resolution.text, "❌ Command denied.");
        assert!(!outcome(asked).await);
        assert_eq!(gate_two.denial_reason(), None);
    }

    #[tokio::test]
    async fn approval_ack_failure_keeps_the_resolution() {
        let rig = rig();
        let k = key("7");
        let sid = rig.mailbox.route(&k, false).unwrap().to_string();
        let u1 = at(&k, &sid, 1, "u1");
        let asked = ask(&gate(&rig, "7", &u1), terminal("rm -rf build"));
        sent(&rig, 1).await;
        let id = rig.stub.approvals.lock().unwrap()[0].clone();
        until("the message id is registered", || {
            rig.requests.registered_message(&id).is_some()
        })
        .await;
        rig.stub.fail_answer.store(true, Ordering::SeqCst);

        let data = callback_data(Choice::Once, &id).expect("fits");
        let event = press_event(Some("r1"), "u1", "q1", &data);
        let done = press(&rig, &u1, &event).await.expect("ours");
        assert_eq!(done.resolution.count, 1, "resolved before the answer");
        let failure = done.acknowledged.expect_err("the answer was refused");
        assert!(failure.contains("query is too old"), "{failure}");
        assert!(outcome(asked).await, "the approval stands");

        // Retrying the button cannot run the call again, and is answered
        // once more with the expiry text.
        let replay = press(&rig, &u1, &event).await.expect("ours");
        assert_eq!(replay.resolution.count, 0);
        assert_eq!(answers(&rig).len(), 2);
        assert_eq!(answers(&rig)[1].1, EXPIRED_BUTTON_TEXT);
        assert_eq!(rig.requests.pending(), 0);
    }

    /// A once-only ask is never resolved by a stored grant or by a
    /// Session/Always answer; only an exact Once (or a denial) ends it,
    /// and no answer persists a grant.
    #[tokio::test]
    async fn discord_once_approval_refuses_persistent_grant() {
        let rig = rig();
        let k = key("7");
        let sid = rig.mailbox.route(&k, false).unwrap().to_string();
        let u1 = at(&k, &sid, 1, "u1");
        let call = terminal("rm -rf build");
        // A persistent grant predates the ask.
        rig.mailbox
            .grant(&u1.k, &u1.actor, &fingerprint(&call), ALWAYS_SCOPE)
            .unwrap();

        let gate = gate(&rig, "7", &u1);
        let asked = tokio::spawn({
            let gate = Arc::clone(&gate);
            let call = call.clone();
            async move { gate.ask_once(&call, REASON).await }
        });
        pending(&rig, 1).await;
        sent(&rig, 1).await;
        assert!(
            !asked.is_finished(),
            "a stored grant never resolves a once-only ask"
        );

        // The prompt offers Once and Deny only.
        let id = rig.stub.approvals.lock().unwrap()[0].clone();
        until("the prompt's message id is registered", || {
            rig.requests.registered_message(&id).is_some()
        })
        .await;
        let (_, text) = prompts(&rig).pop().expect("one prompt");
        assert!(text.contains("/approve"), "{text}");
        assert!(text.contains("/deny"), "{text}");
        assert!(!text.contains("session"), "{text}");
        assert!(!text.contains("always"), "{text}");

        // An Always button resolves nothing; the request stays pending.
        let always = callback_data(Choice::Always, &id).expect("fits");
        let pressed = press(
            &rig,
            &u1,
            &press_event(Some("r1"), "u1", "q-always", &always),
        )
        .await
        .expect("ours");
        assert_eq!(pressed.resolution.count, 0);
        assert_eq!(rig.requests.pending(), 1);
        assert!(!asked.is_finished());

        // A typed persistent approval resolves nothing either.
        let typed = say(&rig, &u1, "/approve always").await;
        assert_eq!(typed.count, 0);
        assert_eq!(rig.requests.pending(), 1);
        assert!(!asked.is_finished());

        // An exact Once resolves it, and persists no grant.
        let once = callback_data(Choice::Once, &id).expect("fits");
        let done = press(&rig, &u1, &press_event(Some("r1"), "u1", "q-once", &once))
            .await
            .expect("ours");
        assert_eq!(done.resolution.count, 1);
        assert!(outcome(asked).await);
        assert_eq!(rig.requests.pending(), 0);
        assert!(!granted(&rig, &u1, &call, &sid));
        assert!(
            granted(&rig, &u1, &call, ALWAYS_SCOPE),
            "the earlier grant is untouched"
        );
    }
}
