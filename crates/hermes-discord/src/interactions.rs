//! Discord slash-command and button interactions (plan-02 D3).
//!
//! Gateway `INTERACTION_CREATE` events for type 2 application commands
//! and type 3 message components are decoded here, admitted through
//! the trusted shard's READY application id plus the thread/parent and
//! channel rules, and answered through Discord's interaction callback
//! endpoint. Everything secret stays in memory only:
//!
//! * Interaction tokens live in a bounded expiring table keyed by the
//!   nonsecret interaction id (at most 15 minutes, up to 256 entries)
//!   and never enter [`Event`], SQLite, logs, errors, or serialized
//!   output. The callback path carries the token and is never logged.
//! * Callbacks (`POST /interactions/{id}/{token}/callback`) and the
//!   `@original` cleanup (`DELETE
//!   /webhooks/{application_id}/{token}/messages/@original`) go through
//!   a no-auth, no-redirect client pinned to the fixed Discord origin.
//!   Bot-auth REST (choices, button retirement) reuses the paced
//!   transport.
//! * Exactly one ACK is ever sent per interaction id: unknown or
//!   already-answered ids get no second ACK. An expired token is
//!   reported locally and suppresses dependent work.
//! * Refusals send only the ephemeral type-4 message; an authorized
//!   verdict alone may retire the prompt's buttons via PATCH, so an
//!   unauthorized click can never edit the prompt.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::sync::Mutex as StdMutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use hermes_gateway::messaging::{Choice, Event, Kind, Route};
use hermes_gateway::{AdapterError, InboundMessage};
use serde_json::{Value, json};

use crate::adapter::{DiscordRouting, MAX_APPLICATION_COMMANDS};
use crate::pacing::BucketPacer;
use crate::payload::{
    ButtonSpec, ButtonStyle, MAX_MESSAGE_LENGTH, SlashCommandSpec, action_row_payload,
    application_command_payload, button_payload, parse_snowflake,
};
use crate::transport::{
    DEFAULT_API_BASE, RateLimitHeaders, RestOutcome, RestTransport, request_paced,
};

/// How long an interaction token stays usable in memory.
pub const INTERACTION_TOKEN_TTL: Duration = Duration::from_secs(15 * 60);
/// Upper bound on remembered interaction tokens (oldest evicted first).
pub const MAX_INTERACTION_TOKENS: usize = 256;
/// How long admission waits for both settlement and the core verdict
/// before answering the interaction (Discord expects an ACK fast).
pub const ACK_WAIT: Duration = Duration::from_millis(2500);
/// Required prefix on button `custom_id` values owned by Hermes; any
/// other component belongs to another app and is ignored.
pub const HERMES_CUSTOM_ID_PREFIX: &str = "hermes:";
/// Fixed user-visible refusal for denied interactions.
pub const REFUSAL_CONTENT: &str = "This action is unavailable.";
/// Maximum choice buttons carried on one prompt message.
pub const MAX_CHOICES_PER_MESSAGE: usize = 5;
/// Request timeout for the no-auth interaction client.
const NOAUTH_TIMEOUT: Duration = Duration::from_secs(15);
/// Largest interaction-callback response body read into memory.
const NOAUTH_MAX_BODY_BYTES: usize = 64 * 1024;

fn malformed(detail: impl Into<String>) -> AdapterError {
    AdapterError::Malformed {
        platform: "discord".to_owned(),
        detail: detail.into(),
    }
}

fn platform_err(message: impl Into<String>) -> AdapterError {
    AdapterError::Platform {
        platform: "discord".to_owned(),
        message: message.into(),
    }
}

/// Whether an interaction is a slash command or a button press.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InteractionKind {
    /// Type 2 application command.
    Slash,
    /// Type 3 message component (button owned via the `hermes:` prefix).
    Button,
}

/// One admitted interaction: the rich event for the core plus the
/// secret token and routing metadata the ACK path needs. The token is
/// kept here only; [`Event`] never carries it.
pub struct DecodedInteraction {
    /// Rich event: `event_id` is the nonsecret interaction id, the
    /// message id is the interaction id (slash) or the prompt receipt
    /// (button), and `callback` is `Some((interaction_id, action))`
    /// with an empty action for slash commands.
    pub event: Event,
    /// Secret callback token (memory only, never logged or serialized).
    pub token: String,
    /// Slash or button.
    pub kind: InteractionKind,
    /// Native channel the interaction arrived in (thread id when
    /// threaded); button retirement PATCH targets this channel.
    pub channel_id: String,
    /// Prompt message id a button press answers (`message.id`).
    pub receipt: Option<String>,
    /// Application id the interaction was issued for.
    pub application_id: String,
}

/// Ephemeral refusal body for denied interactions.
pub fn refusal_body() -> Value {
    json!({
        "type": 4,
        "data": {"flags": 64, "content": REFUSAL_CONTENT},
    })
}

/// Accepted-slash ACK: deferred ephemeral channel message.
pub fn slash_ack_body() -> Value {
    json!({"type": 5, "data": {"flags": 64}})
}

/// Accepted-button ACK: deferred message update.
pub fn button_ack_body() -> Value {
    json!({"type": 6})
}

/// Interaction callback path. The token segment is secret: never log
/// the result of this function.
pub fn callback_path(interaction_id: &str, token: &str) -> String {
    format!("interactions/{interaction_id}/{token}/callback")
}

/// `@original` cleanup path for a deferred slash. The token segment
/// is secret: never log the result of this function.
pub fn original_message_path(application_id: &str, token: &str) -> String {
    format!("webhooks/{application_id}/{token}/messages/@original")
}

/// Empty-components body retiring a prompt's buttons.
pub fn retire_prompt_body() -> Value {
    json!({"components": []})
}

/// Render slash text as `/<name> <string option>`: the command name
/// capped at 32 characters per D6 plus each string-valued option in
/// order (subcommand/group names are kept as path segments, mirroring
/// how the Python adapter flattens templates into one command string).
pub fn render_slash_text(name: &str, options: &Value) -> String {
    let short: String = name.chars().take(32).collect();
    let mut parts = vec![format!("/{short}")];
    collect_string_options(options, &mut parts);
    let text = parts.join(" ");
    if text.chars().count() > MAX_MESSAGE_LENGTH {
        text.chars().take(MAX_MESSAGE_LENGTH).collect()
    } else {
        text
    }
}

/// Append string-valued options depth-first; nested `options` arrays
/// (subcommands/groups) contribute their own name before recursing.
fn collect_string_options(options: &Value, out: &mut Vec<String>) {
    let Some(items) = options.as_array() else {
        return;
    };
    for item in items {
        let Some(option) = item.as_object() else {
            continue;
        };
        if let Some(nested) = option.get("options") {
            if let Some(name) = option.get("name").and_then(Value::as_str) {
                let short: String = name.chars().take(32).collect();
                if !short.is_empty() {
                    out.push(short);
                }
            }
            collect_string_options(nested, out);
            continue;
        }
        if let Some(text) = option.get("value").and_then(Value::as_str) {
            if !text.is_empty() {
                out.push(text.to_owned());
            }
        }
    }
}

/// Decode one raw `INTERACTION_CREATE` payload into the rich event and
/// its secret token. Returns `Ok(None)` for interactions this port
/// ignores: non-command/component types, foreign application ids,
/// components without the `hermes:` prefix, non-chat-input commands,
/// and channel/DM policy drops. `parent` is the validated thread
/// parent (`None` for DMs and plain channels); `now` is the event
/// timestamp (interactions carry none). The READY application id,
/// thread/parent and channel rules are all checked here.
pub fn decode_interaction(
    value: &Value,
    ready_application_id: &str,
    routing: &DiscordRouting,
    parent: Option<&str>,
    now: f64,
) -> Result<Option<DecodedInteraction>, AdapterError> {
    let object = value
        .as_object()
        .ok_or_else(|| malformed("interaction is not a JSON object"))?;
    let kind = match object.get("type").and_then(Value::as_u64) {
        Some(2) => InteractionKind::Slash,
        Some(3) => InteractionKind::Button,
        _ => return Ok(None),
    };
    let interaction_id = snowflake_field(object, "id")?;
    let token = object
        .get("token")
        .and_then(Value::as_str)
        .filter(|token| !token.is_empty())
        .ok_or_else(|| malformed("interaction token is missing"))?
        .to_owned();
    // Only the READY application may be answered through this shard;
    // anyone else's component is ignored, never refused in their name.
    let application_id = snowflake_field(object, "application_id")?;
    if application_id != ready_application_id {
        return Ok(None);
    }
    // Guild actor is member.user.id, DM actor is user.id (Python
    // `_build_slash_event` / component auth read the same fields).
    let (actor, bot) = actor_of_object(object)?;
    let channel_id = channel_of(object)?;
    let guild_id = optional_snowflake(object, "guild_id")?;
    let data = object.get("data").unwrap_or(&Value::Null);
    let (text, receipt, action) = match kind {
        InteractionKind::Slash => {
            let data = data
                .as_object()
                .ok_or_else(|| malformed("slash interaction has no data"))?;
            // Only chat-input commands (type 1) render as slash text;
            // user/message commands have no text form here.
            if let Some(command_type) = data.get("type").and_then(Value::as_u64) {
                if command_type != 1 {
                    return Ok(None);
                }
            }
            let name = data
                .get("name")
                .and_then(Value::as_str)
                .filter(|name| !name.is_empty())
                .ok_or_else(|| malformed("slash interaction has no command name"))?;
            let options = data.get("options").unwrap_or(&Value::Null);
            (render_slash_text(name, options), None, String::new())
        }
        InteractionKind::Button => {
            let data = data
                .as_object()
                .ok_or_else(|| malformed("button interaction has no data"))?;
            // Only this port's own prompt buttons are decoded; foreign
            // components are ignored, never failed.
            let custom_id = data.get("custom_id").and_then(Value::as_str).unwrap_or("");
            let action = custom_id
                .strip_prefix(HERMES_CUSTOM_ID_PREFIX)
                .unwrap_or("");
            if action.is_empty() {
                return Ok(None);
            }
            let message = object
                .get("message")
                .and_then(Value::as_object)
                .ok_or_else(|| malformed("button interaction has no message"))?;
            let receipt = snowflake_field(message, "id")?;
            (String::new(), Some(receipt), action.to_owned())
        }
    };
    // Channel rules mirror message admission (D1): ignored channels
    // always win, a non-empty allowlist must match the channel, its
    // thread parent, or "*". DMs bypass the mention gate unless
    // disabled. No mention check: pressing a button or invoking a
    // command addresses the bot by construction.
    let route = match &guild_id {
        None => {
            if routing.disable_dms {
                return Ok(None);
            }
            Route {
                chat: channel_id.clone(),
                kind: Kind::Dm,
                thread: None,
                scope: None,
            }
        }
        Some(guild) => {
            let mut keys = vec![channel_id.clone()];
            if let Some(parent) = parent {
                keys.push(parent.to_owned());
            }
            let listed = |list: &[String]| {
                list.iter()
                    .any(|entry| entry == "*" || keys.iter().any(|key| key == entry))
            };
            if listed(&routing.ignored_channels) {
                return Ok(None);
            }
            if !routing.allowed_channels.is_empty() && !listed(&routing.allowed_channels) {
                return Ok(None);
            }
            match parent {
                Some(parent_id) => {
                    if parent_id == channel_id {
                        return Err(malformed("thread parent id equals the thread channel id"));
                    }
                    parse_snowflake(parent_id, "parent")?;
                    Route {
                        chat: parent_id.to_owned(),
                        kind: Kind::Thread,
                        thread: Some(channel_id.clone()),
                        scope: Some(guild.clone()),
                    }
                }
                None => Route {
                    chat: channel_id.clone(),
                    kind: Kind::Channel,
                    thread: None,
                    scope: Some(guild.clone()),
                },
            }
        }
    };
    // The nonsecret interaction id is the event id. The message id is
    // the interaction id for slash (no reply anchor exists for it: the
    // reply path must not reference it) and the prompt receipt for
    // buttons. The token never enters the event.
    let message_id = receipt.clone().unwrap_or_else(|| interaction_id.clone());
    Ok(Some(DecodedInteraction {
        event: Event {
            msg: InboundMessage {
                platform: "discord".to_owned(),
                chat_id: channel_id.clone(),
                user_id: actor,
                text,
                message_id: Some(message_id),
                timestamp: now,
            },
            route,
            event_id: interaction_id.clone(),
            files: Vec::new(),
            addressed: true,
            callback: Some((interaction_id, action)),
            bot,
        },
        token,
        kind,
        channel_id,
        receipt,
        application_id,
    }))
}

/// Required snowflake id field: decimal string or JSON number naming a
/// nonzero `u64`, nothing else.
fn snowflake_field(
    object: &serde_json::Map<String, Value>,
    field: &str,
) -> Result<String, AdapterError> {
    match object.get(field) {
        Some(Value::String(raw)) => Ok(parse_snowflake(raw, field)?.to_string()),
        Some(Value::Number(number)) => Ok(parse_snowflake(&number.to_string(), field)?.to_string()),
        _ => Err(malformed(format!(
            "interaction field {field} is missing or not an id"
        ))),
    }
}

/// Optional snowflake id field; absent or null yields `None`.
fn optional_snowflake(
    object: &serde_json::Map<String, Value>,
    field: &str,
) -> Result<Option<String>, AdapterError> {
    match object.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(raw)) => Ok(Some(parse_snowflake(raw, field)?.to_string())),
        Some(Value::Number(number)) => Ok(Some(
            parse_snowflake(&number.to_string(), field)?.to_string(),
        )),
        Some(_) => Err(malformed(format!("interaction field {field} is not an id"))),
    }
}

/// Invoking actor and bot flag: guild interactions read
/// `member.user`, DMs read `user`. A missing actor fails closed.
fn actor_of_object(
    object: &serde_json::Map<String, Value>,
) -> Result<(String, bool), AdapterError> {
    if let Some(user) = object
        .get("member")
        .and_then(Value::as_object)
        .and_then(|member| member.get("user"))
    {
        return user_id_of(user);
    }
    if let Some(user) = object.get("user") {
        return user_id_of(user);
    }
    Err(malformed("interaction has no invoking user"))
}

fn user_id_of(user: &Value) -> Result<(String, bool), AdapterError> {
    let object = user
        .as_object()
        .ok_or_else(|| malformed("interaction user is not an object"))?;
    let id = snowflake_field(object, "id")?;
    let bot = object.get("bot").and_then(Value::as_bool).unwrap_or(false);
    Ok((id, bot))
}

/// Native channel of the interaction: `channel_id`, falling back to
/// the deprecated-less `channel.id` object form.
fn channel_of(object: &serde_json::Map<String, Value>) -> Result<String, AdapterError> {
    match object.get("channel_id") {
        None | Some(Value::Null) => {
            let channel = object
                .get("channel")
                .and_then(Value::as_object)
                .ok_or_else(|| malformed("interaction field channel_id is missing or not an id"))?;
            snowflake_field(channel, "id")
        }
        Some(_) => snowflake_field(object, "channel_id"),
    }
}

/// Native channel plus optional guild of a raw interaction payload,
/// for parent resolution before full decoding.
pub fn channel_and_guild(value: &Value) -> Result<(String, Option<String>), AdapterError> {
    let object = value
        .as_object()
        .ok_or_else(|| malformed("interaction is not a JSON object"))?;
    Ok((channel_of(object)?, optional_snowflake(object, "guild_id")?))
}

/// Whether a callback response means the token already expired:
/// Discord's unknown-interaction error (code 10062, HTTP 404).
pub fn is_unknown_interaction(status: u16, body: &[u8]) -> bool {
    if status != 404 {
        return false;
    }
    let rendered = match serde_json::from_slice::<Value>(body) {
        Ok(value) => {
            if value.get("code").and_then(Value::as_i64) == Some(10062) {
                return true;
            }
            match value.get("message").and_then(Value::as_str) {
                Some(message) => message.to_owned(),
                None => return false,
            }
        }
        Err(_) => String::from_utf8_lossy(body).into_owned(),
    };
    rendered.to_lowercase().contains("unknown interaction")
}

/// Build a `POST channels/{id}/messages` body carrying `text` with one
/// action row of `hermes:<action>` buttons and all mentions suppressed
/// (`allowed_mentions.parse == []`). Labels are bounded through
/// [`button_payload`] (over-long labels truncate at 80 characters;
/// empty labels and oversized ids are explicit errors, never silent
/// loss). At most five choices ride one message.
pub fn choices_payload(text: &str, choices: &[Choice]) -> Result<Value, AdapterError> {
    if text.is_empty() {
        return Err(malformed("choices text must not be empty"));
    }
    if text.chars().count() > MAX_MESSAGE_LENGTH {
        return Err(malformed(format!(
            "choices text exceeds {MAX_MESSAGE_LENGTH} characters"
        )));
    }
    if choices.is_empty() || choices.len() > MAX_CHOICES_PER_MESSAGE {
        return Err(malformed(format!(
            "choices need 1..={MAX_CHOICES_PER_MESSAGE} entries, got {}",
            choices.len()
        )));
    }
    let mut buttons = Vec::with_capacity(choices.len());
    for choice in choices {
        if choice.label.trim().is_empty() {
            return Err(malformed("choice label must not be empty"));
        }
        // Label bounds come from the payload validator: truncate to 80
        // characters (documented, deterministic), never fail silently
        // on display text the operator chose.
        let label: String = choice.label.chars().take(80).collect();
        if choice.action.trim().is_empty() {
            return Err(malformed("choice action must not be empty"));
        }
        let custom_id = format!("{HERMES_CUSTOM_ID_PREFIX}{}", choice.action);
        if custom_id.chars().count() > 100 {
            return Err(malformed("choice action is too long to ride in a button"));
        }
        let style = if choice.action.to_lowercase().contains("deny") {
            ButtonStyle::Danger
        } else {
            ButtonStyle::Primary
        };
        buttons.push(button_payload(&ButtonSpec {
            custom_id: Some(custom_id),
            url: None,
            label: Some(label),
            style,
            disabled: false,
        })?);
    }
    let row = action_row_payload(buttons)?;
    Ok(json!({
        "content": text,
        "components": [row],
        "allowed_mentions": {"parse": []},
    }))
}

/// Outcome of one [`InteractionRegistry::acknowledge`] call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AckOutcome {
    /// Accepted interaction deferred (type 5 slash / type 6 button).
    Acked,
    /// Denied (or undecided after the wait): ephemeral refusal sent.
    Refused,
    /// Token expired or missing before the ACK: nothing was sent and
    /// dependent work is suppressed.
    Expired,
    /// Unknown or already-answered id: no second ACK.
    Unknown,
    /// The ACK POST failed after the exactly-once claim: nothing is
    /// retried.
    Failed,
}

/// Bounded expiring interaction-token table plus the settlement/verdict
/// rendezvous behind one ACK. Shared between the live shard (inserts),
/// the adapter's [`settled`](`hermes_gateway::PlatformAdapter::settled`)
/// / `report_verdict` hooks (signals), and the reply path (webhook
/// cleanup). This type never spawns: callers arm the timeout waiter and
/// the signal-driven ACK around [`acknowledge`](Self::acknowledge).
pub struct InteractionRegistry {
    /// Pending interactions by id plus insertion order for eviction.
    state: StdMutex<RegistryState>,
    /// No-auth, no-redirect client for callbacks and `@original`
    /// cleanup (replaceable for tests).
    noauth: StdMutex<Arc<dyn RestTransport>>,
    /// Bot-auth transport for button-retirement PATCH.
    bot: Arc<dyn RestTransport>,
    /// Pacing for the bot-auth PATCH (same policy as all bot REST).
    bot_pacer: StdMutex<BucketPacer>,
    /// ACK POST attempts and failures (fixed counters only; paths and
    /// tokens are never recorded).
    ack_attempts: AtomicU64,
    ack_failures: AtomicU64,
}

struct RegistryState {
    entries: HashMap<String, PendingInteraction>,
    order: VecDeque<String>,
}

struct PendingInteraction {
    /// Secret token (`None` once consumed by `@original` cleanup).
    token: Option<String>,
    kind: InteractionKind,
    channel_id: String,
    receipt: Option<String>,
    application_id: String,
    inserted: Instant,
    settled: Option<bool>,
    verdict: Option<bool>,
    answered: bool,
    defer_sent: bool,
    original_deleted: bool,
}

impl InteractionRegistry {
    /// Build over the bot-auth transport (button retirement) and the
    /// no-auth callback transport.
    pub fn new(bot: Arc<dyn RestTransport>, noauth: Arc<dyn RestTransport>) -> Self {
        Self {
            state: StdMutex::new(RegistryState {
                entries: HashMap::new(),
                order: VecDeque::new(),
            }),
            noauth: StdMutex::new(noauth),
            bot,
            bot_pacer: StdMutex::new(BucketPacer::new()),
            ack_attempts: AtomicU64::new(0),
            ack_failures: AtomicU64::new(0),
        }
    }

    /// Replace the no-auth client (tests).
    pub fn set_noauth(&self, transport: Arc<dyn RestTransport>) {
        *self
            .noauth
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = transport;
    }

    /// Insert an admitted interaction, evicting the oldest past the
    /// cap. Unknown ids stay unknown: inserting never answers.
    pub fn insert(&self, decoded: DecodedInteraction) {
        let pending = PendingInteraction {
            channel_id: decoded.channel_id,
            receipt: decoded.receipt,
            application_id: decoded.application_id,
            token: Some(decoded.token),
            kind: decoded.kind,
            inserted: Instant::now(),
            settled: None,
            verdict: None,
            answered: false,
            defer_sent: false,
            original_deleted: false,
        };
        let id = decoded.event.event_id;
        let mut state = self.lock_state();
        if state.entries.insert(id.clone(), pending).is_none() {
            state.order.push_back(id);
            while state.order.len() > MAX_INTERACTION_TOKENS {
                if let Some(oldest) = state.order.pop_front() {
                    state.entries.remove(&oldest);
                }
            }
        }
    }

    /// Record core settlement; returns true when both signals are now
    /// present and the ACK is still unclaimed (caller sends it).
    pub fn note_settled(&self, interaction_id: &str, accepted: bool) -> bool {
        {
            let mut state = self.lock_state();
            match state.entries.get_mut(interaction_id) {
                Some(entry) => entry.settled = Some(accepted),
                None => return false,
            }
        }
        self.ready(interaction_id)
    }

    /// Record the core authorization verdict; returns true when both
    /// signals are now present and the ACK is still unclaimed.
    pub fn note_verdict(&self, interaction_id: &str, authorized: bool) -> bool {
        {
            let mut state = self.lock_state();
            match state.entries.get_mut(interaction_id) {
                Some(entry) => entry.verdict = Some(authorized),
                None => return false,
            }
        }
        self.ready(interaction_id)
    }

    /// Both signals present and the ACK unclaimed.
    fn ready(&self, interaction_id: &str) -> bool {
        self.lock_state()
            .entries
            .get(interaction_id)
            .is_some_and(|entry| {
                !entry.answered && entry.settled.is_some() && entry.verdict.is_some()
            })
    }

    /// Lock the token table (poison-tolerant; never held across await).
    fn lock_state(&self) -> std::sync::MutexGuard<'_, RegistryState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Claim the exactly-once ACK for `interaction_id` and send it:
    /// defer (type 5 slash / type 6 button) when settlement accepted
    /// and the verdict authorized, otherwise the ephemeral refusal.
    /// An authorized button verdict also retires the prompt's buttons
    /// via PATCH (bot-auth, paced, best-effort UI cleanup that never
    /// fails the ACK). Unknown or already-answered ids, and expired or
    /// missing tokens, send nothing.
    pub async fn acknowledge(&self, interaction_id: &str) -> AckOutcome {
        struct Claim {
            token: String,
            kind: InteractionKind,
            channel_id: String,
            receipt: Option<String>,
            settled: Option<bool>,
            verdict: Option<bool>,
        }
        let claim = {
            let mut state = self.lock_state();
            let Some(entry) = state.entries.get_mut(interaction_id) else {
                return AckOutcome::Unknown;
            };
            if entry.answered {
                return AckOutcome::Unknown;
            }
            entry.answered = true;
            let fresh = entry.inserted.elapsed() <= INTERACTION_TOKEN_TTL;
            let token = entry.token.clone().filter(|token| !token.is_empty());
            match (fresh, token) {
                (true, Some(token)) => Claim {
                    token,
                    kind: entry.kind,
                    channel_id: entry.channel_id.clone(),
                    receipt: entry.receipt.clone(),
                    settled: entry.settled,
                    verdict: entry.verdict,
                },
                // Expired or consumed token: report expiry locally and
                // suppress dependent work (no ACK, no prompt edit).
                _ => {
                    state.entries.remove(interaction_id);
                    state.order.retain(|key| key != interaction_id);
                    return AckOutcome::Expired;
                }
            }
        };
        let accepted = claim.settled == Some(true) && claim.verdict == Some(true);
        let (body, deferring) = match (accepted, claim.kind) {
            (true, InteractionKind::Slash) => (slash_ack_body(), true),
            (true, InteractionKind::Button) => (button_ack_body(), true),
            _ => (refusal_body(), false),
        };
        // The callback path carries the token: built, used, never logged.
        let path = callback_path(interaction_id, &claim.token);
        self.ack_attempts.fetch_add(1, Ordering::SeqCst);
        let posted = self.noauth_request("POST", &path, &body).await;
        let outcome = match posted {
            Ok(done) if (200..300).contains(&done.status) => {
                if deferring {
                    if let Some(entry) = self.lock_state().entries.get_mut(interaction_id) {
                        entry.defer_sent = true;
                    }
                }
                if deferring {
                    AckOutcome::Acked
                } else {
                    AckOutcome::Refused
                }
            }
            Ok(done) if is_unknown_interaction(done.status, &done.body) => {
                // Discord dropped the token (expired ACK window):
                // report expiry locally, no retry, no second ACK.
                let mut state = self.lock_state();
                state.entries.remove(interaction_id);
                state.order.retain(|key| key != interaction_id);
                AckOutcome::Expired
            }
            _ => {
                self.ack_failures.fetch_add(1, Ordering::SeqCst);
                AckOutcome::Failed
            }
        };
        // An authorized verdict retires the prompt's buttons via PATCH.
        // The verdict alone gates the edit: an unauthorized click can
        // never reach it. Expiry suppresses it with everything else.
        // The edit is cosmetic UI cleanup (the decision is already
        // recorded), so its result never fails the ACK.
        if outcome != AckOutcome::Expired
            && claim.verdict == Some(true)
            && claim.kind == InteractionKind::Button
        {
            if let Some(receipt) = claim.receipt.as_deref() {
                let retire_path = format!("channels/{}/messages/{}", claim.channel_id, receipt);
                let _ = request_paced(
                    self.bot.as_ref(),
                    &self.bot_pacer,
                    "PATCH",
                    &retire_path,
                    &retire_prompt_body(),
                )
                .await;
            }
        }
        outcome
    }

    /// Claim the one `@original` cleanup for a deferred slash: returns
    /// the application id and token only once, only when the defer was
    /// sent and the token is still valid. Clears the stored token.
    pub(crate) fn claim_original(&self, interaction_id: &str) -> Option<(String, String)> {
        let mut state = self.lock_state();
        let entry = state.entries.get_mut(interaction_id)?;
        if entry.kind != InteractionKind::Slash
            || !entry.defer_sent
            || entry.original_deleted
            || entry.inserted.elapsed() > INTERACTION_TOKEN_TTL
        {
            return None;
        }
        let token = entry.token.clone().filter(|token| !token.is_empty())?;
        // Single cleanup: clear the token and mark it done together.
        entry.token = None;
        entry.original_deleted = true;
        Some((entry.application_id.clone(), token))
    }

    /// Perform one no-auth request (callback ACK, `@original` delete).
    pub(crate) async fn noauth_request(
        &self,
        method: &str,
        path: &str,
        body: &Value,
    ) -> Result<RestOutcome, AdapterError> {
        let client = self
            .noauth
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        client.request(method, path, body).await
    }

    /// (ACK attempts, ACK failures) for health checks. Paths and
    /// tokens are never recorded, only these fixed counters.
    pub fn ack_stats(&self) -> (u64, u64) {
        (
            self.ack_attempts.load(Ordering::SeqCst),
            self.ack_failures.load(Ordering::SeqCst),
        )
    }

    /// Pending entries (tests).
    #[cfg(test)]
    fn len(&self) -> usize {
        self.lock_state().entries.len()
    }
}

/// No-auth Discord REST client for interaction callbacks and webhook
/// cleanup: no `Authorization` header is ever attached, redirects are
/// never followed (a 3xx fails instead of replaying the token-bearing
/// path elsewhere), and only the fixed `https://discord.com` origin is
/// ever requested. Failures are fixed messages that never echo the
/// token-bearing path.
///
/// `Debug` is manual: the base URL stays out of diagnostics because a
/// proxy base may embed credentials, and there is no token to show
/// (this client never holds one).
pub struct NoAuthTransport {
    /// Built once; every request through it fails with the stored
    /// reason when construction failed.
    client: Result<reqwest::Client, &'static str>,
    /// Fixed API base (always the Discord origin).
    base_url: String,
}

impl Default for NoAuthTransport {
    /// Pin to Discord's API origin.
    fn default() -> Self {
        Self::discord()
    }
}

impl std::fmt::Debug for NoAuthTransport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NoAuthTransport")
            .field("client_ready", &self.client.is_ok())
            .finish_non_exhaustive()
    }
}

impl NoAuthTransport {
    /// Pin to Discord's API origin.
    pub fn discord() -> Self {
        Self {
            client: reqwest::Client::builder()
                .timeout(NOAUTH_TIMEOUT)
                .redirect(reqwest::redirect::Policy::none())
                .build()
                .map_err(|_| "Discord no-auth HTTP client could not be initialized."),
            base_url: DEFAULT_API_BASE.to_owned(),
        }
    }
}

#[async_trait]
impl RestTransport for NoAuthTransport {
    /// Null bodies on `GET`/`DELETE` send no request body. Every
    /// failure is a fixed message: the path carries the token and the
    /// reqwest error may embed the token-bearing URL, so neither is
    /// ever interpolated or logged.
    async fn request(
        &self,
        method: &str,
        path: &str,
        body: &Value,
    ) -> Result<RestOutcome, AdapterError> {
        // Absolute URLs and parent traversal never leave this client:
        // it follows the fixed Discord origin only.
        if path.starts_with("http://")
            || path.starts_with("https://")
            || path.contains("..")
            || path.contains('\\')
        {
            return Err(platform_err(
                "Discord no-auth request target is outside the fixed API origin.",
            ));
        }
        let method = match method {
            "POST" => reqwest::Method::POST,
            "PUT" => reqwest::Method::PUT,
            "PATCH" => reqwest::Method::PATCH,
            "DELETE" => reqwest::Method::DELETE,
            "GET" => reqwest::Method::GET,
            _ => return Err(platform_err("unsupported no-auth REST method")),
        };
        let client = self
            .client
            .as_ref()
            .map_err(|reason| platform_err(*reason))?;
        let url = format!(
            "{}/{}",
            self.base_url.trim_end_matches('/'),
            path.trim_start_matches('/')
        );
        if !url.starts_with("https://discord.com/") {
            return Err(platform_err(
                "Discord no-auth request target is outside the fixed API origin.",
            ));
        }
        let bodyless =
            body.is_null() && matches!(method, reqwest::Method::GET | reqwest::Method::DELETE);
        let mut response = (if bodyless {
            client.request(method, url)
        } else {
            client.request(method, url).json(body)
        })
        .send()
        .await
        .map_err(|_| platform_err("Discord interaction request failed."))?;
        if response.status().is_redirection() {
            return Err(platform_err("Discord interaction request was redirected."));
        }
        let status = response.status().as_u16();
        if response
            .content_length()
            .is_some_and(|announced| announced > NOAUTH_MAX_BODY_BYTES as u64)
        {
            return Err(platform_err(
                "Discord interaction response body exceeded 65536 bytes.",
            ));
        }
        let mut raw = Vec::new();
        while let Some(chunk) = response
            .chunk()
            .await
            .map_err(|_| platform_err("Discord interaction response body could not be read."))?
        {
            if chunk.len() > NOAUTH_MAX_BODY_BYTES - raw.len() {
                return Err(platform_err(
                    "Discord interaction response body exceeded 65536 bytes.",
                ));
            }
            raw.extend_from_slice(&chunk);
        }
        Ok(RestOutcome {
            status,
            headers: RateLimitHeaders::default(),
            body: raw,
        })
    }
}

/// Slash-command sync mode (owned by D6; lived in `live` as a
/// setup carrier, defined here so the sync worker, the gateway job
/// and the tests share one enum without a feature gate).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommandSync {
    /// Diff the remote registry: GET the current commands, POST
    /// missing managed commands, PATCH changed ones by id. Foreign
    /// definitions are preserved, never deleted or rewritten.
    Safe,
    /// Replace the whole remote set with one bulk PUT.
    Bulk,
    /// Never sync: zero requests.
    Off,
}

/// Fixed warning surfaced when safe sync stops adding at Discord's
/// 100-command cap (managed commands beyond capacity are skipped,
/// never applied partially).
pub const COMMAND_SYNC_CAP_WARNING: &str =
    "Discord slash command sync reached the 100-command cap; extra managed commands were skipped.";

/// Outcome counts of one [`sync_slash_commands`] run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CommandSyncSummary {
    /// Managed commands already matching the remote registry.
    pub unchanged: usize,
    /// Managed commands created with POST.
    pub created: usize,
    /// Managed commands rewritten with PATCH by id.
    pub updated: usize,
    /// Managed commands skipped past the 100-command cap.
    pub skipped_over_cap: usize,
    /// Commands replaced by one bulk PUT (Bulk mode only).
    pub replaced: usize,
}

impl CommandSyncSummary {
    /// Whether managed commands were left out at the cap.
    pub fn at_capacity(&self) -> bool {
        self.skipped_over_cap > 0
    }
}

/// Map a non-2xx sync outcome to a platform error carrying Discord's
/// own message (capped). Rate-limit exhaustion after
/// [`request_paced`]'s retries is terminal here: the caller records
/// the failure without retrying, so there are no retry storms.
fn sync_outcome_error(outcome: &RestOutcome, action: &str) -> AdapterError {
    let detail = match serde_json::from_slice::<Value>(&outcome.body) {
        Ok(value) => value
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("no error message")
            .to_owned(),
        Err(_) => String::from_utf8_lossy(&outcome.body).into_owned(),
    };
    let detail: String = if detail.chars().count() > 512 {
        detail.chars().take(512).collect()
    } else {
        detail
    };
    if outcome.status == 429 {
        platform_err(format!(
            "{action}: rate limited (HTTP 429) after retries: {detail}"
        ))
    } else {
        platform_err(format!("{action}: HTTP {}: {detail}", outcome.status))
    }
}

/// Semantic projection of one desired spec: the fields Hermes
/// manages. Provider-added defaults (ids, versions, permissions,
/// install types, contexts) are ignored in the comparison.
fn desired_projection(spec: &SlashCommandSpec) -> Value {
    json!({
        "name": spec.name,
        "description": spec.description,
        "type": 1,
        "options": spec.options.iter().map(|option| json!({
            "name": option.name,
            "description": option.description,
            "type": option.option_type,
            "required": option.required,
        })).collect::<Vec<_>>(),
    })
}

/// Semantic projection of one remote registry entry, reduced to the
/// same managed fields. Entries carrying extra provider fields or
/// richer option shapes still compare equal when the managed subset
/// matches.
fn remote_projection(remote: &Value) -> Value {
    let options = remote
        .get("options")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .map(|option| {
                    json!({
                        "name": option.get("name").and_then(Value::as_str).unwrap_or(""),
                        "description": option.get("description").and_then(Value::as_str).unwrap_or(""),
                        "type": option.get("type").and_then(Value::as_u64).unwrap_or(0),
                        "required": option.get("required").and_then(Value::as_bool).unwrap_or(false),
                    })
                })
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    json!({
        "name": remote.get("name").and_then(Value::as_str).unwrap_or(""),
        "description": remote.get("description").and_then(Value::as_str).unwrap_or(""),
        "type": remote.get("type").and_then(Value::as_u64).unwrap_or(1),
        "options": options,
    })
}

/// Dispatch slash-command sync by policy. Safe diffs the registry,
/// Bulk replaces it through the shared bulk PUT, Off performs zero
/// requests. Only commands the port can handle are advertised: every
/// spec is validated through [`application_command_payload`] first,
/// so one invalid spec fails the sync before any request is made.
pub async fn sync_slash_commands(
    transport: &dyn RestTransport,
    pacer: &StdMutex<BucketPacer>,
    application_id: &str,
    commands: &[SlashCommandSpec],
    mode: CommandSync,
) -> Result<CommandSyncSummary, AdapterError> {
    match mode {
        CommandSync::Off => Ok(CommandSyncSummary::default()),
        CommandSync::Safe => sync_commands_safe(transport, pacer, application_id, commands).await,
        CommandSync::Bulk => {
            crate::adapter::put_application_commands(transport, pacer, application_id, commands)
                .await?;
            Ok(CommandSyncSummary {
                replaced: commands.len(),
                ..CommandSyncSummary::default()
            })
        }
    }
}

/// Safe sync: GET the current `applications/{id}/commands` registry,
/// POST managed commands missing remotely, PATCH managed commands
/// whose semantic fields changed (by id). Foreign definitions are
/// preserved: they are never deleted, rewritten, or taken over, and
/// provider-added defaults are ignored in the comparison. Creating
/// stops at Discord's 100-command cap (updates need no capacity);
/// an unchanged remote registry costs exactly one GET.
pub async fn sync_commands_safe(
    transport: &dyn RestTransport,
    pacer: &StdMutex<BucketPacer>,
    application_id: &str,
    commands: &[SlashCommandSpec],
) -> Result<CommandSyncSummary, AdapterError> {
    let application_id = parse_snowflake(application_id, "application_id")?;
    // Validate every spec up front: one unhandled command fails the
    // sync before any mutation, never halfway through it.
    let mut desired: Vec<(&SlashCommandSpec, Value)> = Vec::with_capacity(commands.len());
    {
        let mut seen = std::collections::HashSet::new();
        for spec in commands {
            if !seen.insert(spec.name.to_lowercase()) {
                return Err(malformed(format!(
                    "command sync: duplicate managed command {:?}",
                    spec.name
                )));
            }
            desired.push((spec, application_command_payload(spec)?));
        }
    }
    let path = format!("applications/{application_id}/commands");
    let listing = request_paced(transport, pacer, "GET", &path, &Value::Null).await?;
    if !(200..300).contains(&listing.status) {
        return Err(sync_outcome_error(&listing, "command sync list"));
    }
    let remote: Vec<Value> = serde_json::from_slice(&listing.body)
        .map_err(|error| malformed(format!("command sync list: unreadable body: {error}")))?;
    // Remote chat-input commands by lowercase name. Other command
    // types belong to another surface and count only toward the cap.
    let mut by_name: HashMap<String, &Value> = HashMap::new();
    for entry in &remote {
        if entry.get("type").and_then(Value::as_u64).unwrap_or(1) != 1 {
            continue;
        }
        if let Some(name) = entry.get("name").and_then(Value::as_str) {
            by_name.entry(name.to_lowercase()).or_insert(entry);
        }
    }
    let mut summary = CommandSyncSummary::default();
    let mut total = remote.len();
    for (spec, body) in &desired {
        match by_name.get(&spec.name.to_lowercase()) {
            None => {
                if total >= MAX_APPLICATION_COMMANDS {
                    summary.skipped_over_cap += 1;
                    continue;
                }
                let created = request_paced(transport, pacer, "POST", &path, body).await?;
                if !(200..300).contains(&created.status) {
                    return Err(sync_outcome_error(&created, "command sync create"));
                }
                summary.created += 1;
                total += 1;
            }
            Some(current) => {
                if remote_projection(current) == desired_projection(spec) {
                    summary.unchanged += 1;
                    continue;
                }
                let id = current
                    .get("id")
                    .and_then(Value::as_str)
                    .filter(|id| !id.is_empty())
                    .ok_or_else(|| malformed("command sync: remote command has no id"))?;
                parse_snowflake(id, "command id")?;
                let patch_path = format!("{path}/{id}");
                let patched = request_paced(transport, pacer, "PATCH", &patch_path, body).await?;
                if !(200..300).contains(&patched.status) {
                    return Err(sync_outcome_error(&patched, "command sync update"));
                }
                summary.updated += 1;
            }
        }
    }
    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::collections::VecDeque;
    use std::sync::Mutex as TestMutex;

    /// Scripted transport recording every call (paths here carry test
    /// tokens only, never real ones).
    struct FakeTransport {
        scripted: TestMutex<VecDeque<RestOutcome>>,
        calls: TestMutex<Vec<(String, String, Value)>>,
    }

    impl FakeTransport {
        fn new(outcomes: Vec<RestOutcome>) -> Self {
            Self {
                scripted: TestMutex::new(outcomes.into()),
                calls: TestMutex::new(Vec::new()),
            }
        }

        fn calls(&self) -> Vec<(String, String, Value)> {
            self.calls.lock().expect("lock").clone()
        }
    }

    #[async_trait]
    impl RestTransport for FakeTransport {
        async fn request(
            &self,
            method: &str,
            path: &str,
            body: &Value,
        ) -> Result<RestOutcome, AdapterError> {
            self.calls.lock().expect("lock").push((
                method.to_owned(),
                path.to_owned(),
                body.clone(),
            ));
            self.scripted
                .lock()
                .expect("lock")
                .pop_front()
                .ok_or_else(|| {
                    AdapterError::Unavailable("fake transport script exhausted".to_owned())
                })
        }
    }

    fn outcome(status: u16, body: &str) -> RestOutcome {
        RestOutcome {
            status,
            headers: RateLimitHeaders::default(),
            body: body.as_bytes().to_vec(),
        }
    }

    fn button_value() -> Value {
        json!({
            "id": "5",
            "application_id": "42",
            "type": 3,
            "token": "test-token-secret",
            "channel_id": "7",
            "guild_id": "6",
            "member": {"user": {"id": "8", "username": "clicker", "bot": false}},
            "data": {"component_type": 2, "custom_id": "hermes:a"},
            "message": {"id": "9", "channel_id": "7"},
        })
    }

    #[test]
    fn interaction_button_preserves_actor_and_prompt() {
        let routing = DiscordRouting::default();
        let decoded = decode_interaction(&button_value(), "42", &routing, None, 1_700_000_000.0)
            .expect("decode ok")
            .expect("button admitted");
        assert_eq!(
            decoded.event.callback,
            Some(("5".to_owned(), "a".to_owned()))
        );
        assert_eq!(decoded.event.msg.user_id, "8");
        assert_eq!(decoded.event.msg.message_id.as_deref(), Some("9"));
        assert_eq!(decoded.event.event_id, "5");
        let serialized = serde_json::to_string(&decoded.event).expect("event serializes");
        assert!(
            !serialized.contains("test-token-secret"),
            "token leaked into event: {serialized}"
        );
    }

    #[tokio::test]
    async fn unapproved_interaction_never_mutates_card() {
        let bot = Arc::new(FakeTransport::new(vec![outcome(200, r#"{"id":"9"}"#)]));
        let noauth = Arc::new(FakeTransport::new(vec![outcome(200, "{}")]));
        let registry = InteractionRegistry::new(bot.clone(), noauth.clone());
        let routing = DiscordRouting::default();
        let decoded = decode_interaction(&button_value(), "42", &routing, None, 1_700_000_000.0)
            .expect("decode ok")
            .expect("button admitted");
        registry.insert(decoded);
        assert_eq!(registry.len(), 1);
        assert!(!registry.note_settled("5", true));
        assert!(registry.note_verdict("5", false));
        assert_eq!(registry.acknowledge("5").await, AckOutcome::Refused);

        let callback_calls = noauth.calls();
        assert_eq!(callback_calls.len(), 1, "exactly one ACK");
        assert_eq!(callback_calls[0].0, "POST");
        assert!(
            callback_calls[0].1.starts_with("interactions/5/")
                && callback_calls[0].1.ends_with("/callback"),
            "unexpected callback path shape"
        );
        assert_eq!(callback_calls[0].2, refusal_body());

        assert!(
            bot.calls().is_empty(),
            "unapproved click must never PATCH the prompt: {:?}",
            bot.calls()
        );

        assert_eq!(registry.acknowledge("5").await, AckOutcome::Unknown);
        assert_eq!(noauth.calls().len(), 1, "no second ACK");
    }

    #[tokio::test]
    async fn approved_button_verdict_retires_prompt() {
        let bot = Arc::new(FakeTransport::new(vec![outcome(200, r#"{"id":"9"}"#)]));
        let noauth = Arc::new(FakeTransport::new(vec![outcome(200, "{}")]));
        let registry = InteractionRegistry::new(bot.clone(), noauth.clone());
        let routing = DiscordRouting::default();
        let decoded = decode_interaction(&button_value(), "42", &routing, None, 1_700_000_000.0)
            .expect("decode ok")
            .expect("button admitted");
        registry.insert(decoded);
        assert_eq!(registry.len(), 1);
        assert!(!registry.note_settled("5", true));
        assert!(registry.note_verdict("5", true));
        assert_eq!(registry.acknowledge("5").await, AckOutcome::Acked);

        let callback_calls = noauth.calls();
        assert_eq!(callback_calls.len(), 1, "exactly one ACK");
        assert_eq!(callback_calls[0].2, button_ack_body());

        let bot_calls = bot.calls();
        assert_eq!(bot_calls.len(), 1, "one prompt retirement PATCH");
        assert_eq!(bot_calls[0].0, "PATCH");
        assert_eq!(bot_calls[0].1, "channels/7/messages/9");
        assert_eq!(bot_calls[0].2, retire_prompt_body());
    }

    fn slash_spec(name: &str, description: &str) -> SlashCommandSpec {
        SlashCommandSpec {
            name: name.to_owned(),
            description: description.to_owned(),
            options: Vec::new(),
        }
    }

    fn remote_command(id: &str, name: &str, description: &str) -> Value {
        json!({
            "id": id,
            "type": 1,
            "name": name,
            "description": description,
            "options": [],
            "default_member_permissions": null,
            "dm_permission": true,
            "version": "1",
        })
    }

    #[tokio::test]
    async fn safe_sync_preserves_foreign_slash() {
        let remote = vec![
            remote_command("111", "help", "Show help"),
            remote_command("222", "weather", "Foreign weather"),
        ];
        let bot = Arc::new(FakeTransport::new(vec![
            outcome(
                200,
                &serde_json::to_string(&remote).expect("remote serializes"),
            ),
            outcome(201, r#"{"id":"333","name":"stop"}"#),
        ]));
        let pacer = TestMutex::new(BucketPacer::new());
        let summary = sync_slash_commands(
            bot.as_ref(),
            &pacer,
            "42",
            &[
                slash_spec("help", "Show help"),
                slash_spec("stop", "Stop session"),
            ],
            CommandSync::Safe,
        )
        .await
        .expect("safe sync ok");
        assert_eq!(summary.unchanged, 1, "help must not be rewritten");
        assert_eq!(summary.created, 1, "stop must be created");
        assert_eq!(summary.updated, 0, "nothing changed in place");
        let calls = bot.calls();
        assert_eq!(calls.len(), 2, "GET plus one POST, no more: {calls:?}");
        assert_eq!(calls[0].0, "GET");
        assert_eq!(calls[0].1, "applications/42/commands");
        assert_eq!(calls[1].0, "POST");
        assert_eq!(calls[1].1, "applications/42/commands");
        assert_eq!(calls[1].2["name"], json!("stop"));
        assert!(
            !calls.iter().any(|(_, path, _)| path.contains("222")),
            "the foreign weather command must never be touched: {calls:?}"
        );
    }

    #[tokio::test]
    async fn off_sync_makes_no_request() {
        let bot = Arc::new(FakeTransport::new(vec![]));
        let pacer = TestMutex::new(BucketPacer::new());
        let summary = sync_slash_commands(
            bot.as_ref(),
            &pacer,
            "42",
            &[slash_spec("stop", "Stop session")],
            CommandSync::Off,
        )
        .await
        .expect("off sync ok");
        assert_eq!(summary, CommandSyncSummary::default());
        assert!(
            bot.calls().is_empty(),
            "off must perform zero requests: {:?}",
            bot.calls()
        );
    }
}
