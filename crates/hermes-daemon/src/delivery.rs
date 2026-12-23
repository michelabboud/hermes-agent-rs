//! Durable outbound delivery for chat replies.
//!
//! [`Outbox`] sends one provider message per obligation and never sends
//! the same obligation twice. Every send follows the same order:
//!
//! 1. resolve the adapter (an unknown platform consumes no obligation);
//! 2. [`Mailbox::reserve`] the obligation id durably (`sending`);
//! 3. [`send_recorded`] over a short-lived [`InMemoryLedger`], which
//!    records the obligation before the provider future is first polled;
//! 4. settle the durable row exactly once: `delivered` with the
//!    receipt, `failed` when the provider definitely refused, or
//!    `uncertain` when the provider may have acted.
//!
//! A row that is `sending` or `uncertain` is never sent again, and a
//! `failed` row only by a new, explicit retry identity (a different
//! `id`): the daemon cannot tell a lost acknowledgement from a lost
//! message, so it never guesses. [`Outbox::reply`] chunks a final reply
//! into parts, one obligation per part, and stops at the first failure.
//!
//! An answer belongs to the stored event it answers, and its texts go
//! through [`PlatformAdapter::send_for`] with that event. Where only the
//! sender may see it ([`PlatformAdapter::private_reply`]) nothing else is
//! ever called: whatever `send_for` cannot carry is refused or said in
//! words, and a failure stays a failure. [`Outbox::answering`] binds an
//! outbox to its event for everything a turn has to say.
//!
//! No message body is ever written to the mailbox or the in-memory
//! ledger: both carry a fixed kind label only, so pairing codes,
//! approval text and replies never reach durable storage from here.

use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use hermes_gateway::ledger::send_recorded;
use hermes_gateway::messaging::chunks;
use hermes_gateway::{
    AdapterError, AdapterRegistry, Event, InMemoryLedger, MediaMessage, MediaSource,
    OutboundMessage, PlatformAdapter, ReceiptId, Route, SendLedger, SendLedgerError,
};
use hermes_store::messaging::Mailbox;

use crate::chat_access::ReplyMode;
use crate::messaging::media::UNAVAILABLE;

/// Longest a single provider call may run before its outcome is
/// recorded as `uncertain`. Above the Telegram client's own 120 s HTTP
/// timeout, so the adapter's error normally arrives first.
const PROVIDER_CALL_TIMEOUT: Duration = Duration::from_secs(150);

/// File name of the upload that replaces a reply over a platform's
/// part cap.
const RESPONSE_FILE_NAME: &str = "response.md";

/// Largest receipt the mailbox stores. Mirrors the store's own bound so
/// an unusable receipt is classified here, as a malformed provider
/// reply, instead of surfacing as a settle error.
const MAX_RECEIPT_BYTES: usize = 1024;

/// Obligation id segment between the reply id and the part index.
const FINAL_SEGMENT: &str = "final";

/// Obligation id segment between the reply id and an attachment index.
const MEDIA_SEGMENT: &str = "media";

/// Obligation id prefix of an approval prompt, before the request id.
const APPROVAL_SEGMENT: &str = "approval";

/// Message the timeout path reports; also what [`is_transport_loss`]
/// recognises, so a timeout always classifies as `uncertain`.
const TIMEOUT_DETAIL: &str = "provider call timed out";

const KIND_TEXT: &str = "text";
const KIND_EDIT: &str = "edit";
const KIND_MEDIA: &str = "media";
const KIND_VOICE: &str = "voice";
const KIND_APPROVAL: &str = "approval";
const KIND_DOCUMENT: &str = "document";

const STATE_DELIVERED: &str = "delivered";
const STATE_FAILED: &str = "failed";
const STATE_UNCERTAIN: &str = "uncertain";

/// Fragments of a platform error that mean the request may have
/// reached the provider. [`AdapterError::Platform`] does not say
/// whether the provider refused the call or the connection died around
/// it, so anything that reads like transport trouble is `uncertain`.
/// The list errs toward `uncertain`: both outcomes block an automatic
/// resend, and only an honest `failed` invites a new retry identity.
const TRANSPORT_LOSS_MARKERS: [&str; 9] = [
    "timeout",
    "timed out",
    "transport",
    "connect",
    "reset",
    "closed",
    "broken pipe",
    "reading",
    "response failed",
];

/// One provider operation to deliver.
pub enum Part {
    /// A plain text message.
    Text(String),
    /// Replace the text of an earlier message: `(message_id, text)`.
    Edit(String, String),
    /// A media or voice message; the flag is `true` for voice.
    Media(MediaMessage, bool),
    /// An approval prompt: `(text, request_id)`. Platforms with action
    /// controls tie them to the request id; the rest send the text.
    Approval(String, String),
    /// A file sent as a document, never as a photo, video or voice note.
    Document(MediaMessage),
}

/// Durable, at-most-once outbound delivery over the adapter registry.
#[derive(Clone)]
pub struct Outbox {
    /// Adapters that reach the providers.
    pub registry: Arc<AdapterRegistry>,
    /// Durable record of every obligation.
    pub mailbox: Mailbox,
    /// The event everything sent from here answers, if it is one.
    answering: Option<Arc<Answering>>,
}

/// The event an outbox answers.
struct Answering {
    /// As it was stored: its sender, chat and thread say who may read.
    event: Event,
    /// Decided once, so an adapter that changes its mind half way cannot
    /// turn the rest of a private answer public.
    private: bool,
}

/// A provider operation with every borrowed input resolved.
enum Call {
    Text(OutboundMessage),
    Edit {
        chat_id: String,
        message_id: String,
        content: String,
    },
    Media(MediaMessage, bool),
    Approval(OutboundMessage, String),
    Document(MediaMessage),
}

impl Call {
    /// Fixed label recorded in place of the body.
    fn kind(&self) -> &'static str {
        match self {
            Self::Text(_) => KIND_TEXT,
            Self::Edit { .. } => KIND_EDIT,
            Self::Media(_, false) => KIND_MEDIA,
            Self::Media(_, true) => KIND_VOICE,
            Self::Approval(..) => KIND_APPROVAL,
            Self::Document(_) => KIND_DOCUMENT,
        }
    }

    fn reply_to(&self) -> Option<&str> {
        match self {
            Self::Text(msg) => msg.reply_to.as_deref(),
            Self::Edit { .. } => None,
            Self::Media(msg, _) | Self::Document(msg) => msg.reply_to.as_deref(),
            Self::Approval(msg, _) => msg.reply_to.as_deref(),
        }
    }

    /// Whether the text says it all, so that any adapter can send it. An
    /// approval can be answered in words where it has no controls.
    fn is_text(&self) -> bool {
        matches!(self, Self::Text(_) | Self::Approval(..))
    }

    /// The operation the adapter must support, for a refusal message.
    fn operation(&self) -> &'static str {
        match self {
            Self::Text(_) => "send",
            Self::Edit { .. } => "edit_message",
            Self::Media(_, false) => "send_media",
            Self::Media(_, true) => "send_voice",
            Self::Approval(..) => "send",
            Self::Document(_) => "send_document",
        }
    }
}

impl Outbox {
    /// An outbox delivering through `registry` and recording in `mailbox`.
    pub fn new(registry: Arc<AdapterRegistry>, mailbox: Mailbox) -> Self {
        Self {
            registry,
            mailbox,
            answering: None,
        }
    }

    /// This outbox for what answers `event`, which must be the event as it
    /// was stored. It sends to the route of `event` only, and to its sender
    /// only where the adapter says so.
    pub fn answering(&self, event: &Event) -> Result<Self, String> {
        if self.answering.as_ref().is_some_and(|at| at.event == *event) {
            return Ok(self.clone());
        }
        let private = self.adapter(&event.msg.platform)?.private_reply(event);
        Ok(Self {
            answering: Some(Arc::new(Answering {
                event: event.clone(),
                private,
            })),
            ..self.clone()
        })
    }

    /// Whether only the sender of the answered event may see what is sent.
    pub fn is_private(&self) -> bool {
        self.answering.as_ref().is_some_and(|at| at.private)
    }

    /// Deliver one `part` to `route` as obligation `id`, at most once.
    ///
    /// `anchor` is the provider message a text or media part quotes; an
    /// edit ignores it. Returns the provider receipt. A duplicate `id`
    /// returns the stored receipt when it was delivered and an error
    /// otherwise: a `sending` or `uncertain` obligation is never sent
    /// again, and a `failed` one needs a new retry identity.
    pub async fn send(
        &self,
        platform: &str,
        route: &Route,
        id: &str,
        anchor: Option<String>,
        part: Part,
    ) -> Result<String, String> {
        self.deliver(
            &InMemoryLedger::new(),
            PROVIDER_CALL_TIMEOUT,
            platform,
            route,
            id,
            anchor,
            part,
        )
        .await
    }

    /// Deliver a final reply as one obligation per part.
    ///
    /// The text is split to the adapter's [`Limits`](hermes_gateway::Limits).
    /// When that exceeds its part cap and the adapter can send media,
    /// the whole text goes once as a `response.md` upload instead;
    /// without media support, or when the reply is private, every text
    /// part is sent. Obligation `i` is
    /// `"{id}:final:{i}"`, so replaying the same `id` skips parts that
    /// were delivered. `mode` decides which parts quote the inbound
    /// message: the first, all, or none. The first failure stops the
    /// reply; the parts already delivered stay delivered. Returns the
    /// receipts in part order.
    pub async fn reply(
        &self,
        event: &Event,
        id: &str,
        mode: ReplyMode,
        text: &str,
    ) -> Result<Vec<String>, String> {
        self.answering(event)?
            .reply_text(event, id, mode, text, 0)
            .await
    }

    /// Deliver a final reply that carries attachments.
    ///
    /// `media` holds the parts [`crate::messaging::media::extract`]
    /// produced: [`Part::Media`] or [`Part::Document`] with verified
    /// bytes. Any other part, or a part that names a path or URL, is
    /// refused before anything is reserved, so a model-supplied location
    /// never reaches an adapter. Each attachment is obligation
    /// `"{id}:media:{i}"`, sent in order to the event's route; the first
    /// carries as much of `text` as fits the adapter's caption limit (in
    /// UTF-16 units where the platform counts them, cut at a word break
    /// when one exists) and the rest follows as normal text parts
    /// `"{id}:final:{j}"`. An attachment the adapter cannot send is
    /// reported as [`UNAVAILABLE`] in the text, as is every attachment of a
    /// private reply, and audio goes as plain media where voice notes are
    /// unsupported. `mode` quotes the inbound
    /// message from the first part sent. The reply is complete only when
    /// every part has a receipt: the first failure stops it, and a replay
    /// of the same `id` answers delivered parts from their rows.
    pub async fn reply_with_media(
        &self,
        event: &Event,
        id: &str,
        mode: ReplyMode,
        text: &str,
        media: Vec<Part>,
    ) -> Result<Vec<String>, String> {
        let this = self.answering(event)?;
        let platform = event.msg.platform.as_str();
        let adapter = self.adapter(platform)?;
        let caps = adapter.capabilities();
        let limits = adapter.limits();
        // No adapter call shows a file to one person only.
        let files = !this.is_private();

        let mut attachments: Vec<Part> = Vec::with_capacity(media.len());
        for part in media {
            let (msg, voice) = match part {
                Part::Media(msg, voice) => (msg, Some(voice)),
                Part::Document(msg) => (msg, None),
                _ => {
                    return Err("a media reply carries only media and document parts".to_owned());
                }
            };
            if !matches!(msg.source, MediaSource::Bytes(_)) {
                return Err(
                    "a media reply carries only verified file bytes; a path or URL part was refused"
                        .to_owned(),
                );
            }
            attachments.push(match voice {
                Some(voice) => Part::Media(msg, voice),
                None => Part::Document(msg),
            });
        }

        let mut text = text.to_owned();
        let mut sendable: Vec<Part> = Vec::with_capacity(attachments.len());
        for part in attachments {
            let part = match part {
                Part::Media(msg, true) if files && caps.voice_send => Part::Media(msg, true),
                Part::Media(msg, _) if files && caps.media_send => Part::Media(msg, false),
                Part::Document(msg) if files && caps.media_send => Part::Document(msg),
                _ => {
                    if !text.is_empty() {
                        text.push('\n');
                    }
                    text.push_str(UNAVAILABLE);
                    continue;
                }
            };
            sendable.push(part);
        }

        let mut rest = text;
        if !sendable.is_empty() && !rest.trim().is_empty() && limits.caption > 0 {
            let (caption, remainder) = split_caption(&rest, limits.caption, limits.utf16);
            if !caption.is_empty()
                && let Some(Part::Media(msg, _) | Part::Document(msg)) = sendable.first_mut()
            {
                msg.caption = Some(caption);
                rest = remainder;
            }
        }

        let route = &event.route;
        let mut receipts = Vec::with_capacity(sendable.len() + 1);
        let count = sendable.len();
        for (index, mut part) in sendable.into_iter().enumerate() {
            if let Part::Media(msg, _) | Part::Document(msg) = &mut part {
                msg.chat_id = route.chat.clone();
                msg.reply_to = None;
                if index > 0 {
                    msg.caption = None;
                }
            }
            let obligation = format!("{id}:{MEDIA_SEGMENT}:{index}");
            receipts.push(
                this.send(
                    platform,
                    route,
                    &obligation,
                    anchor_for(event, mode, index),
                    part,
                )
                .await?,
            );
        }
        receipts.extend(this.reply_text(event, id, mode, &rest, count).await?);
        Ok(receipts)
    }

    /// The text half of a reply, from an outbox that answers `event`: chunk `text` into obligations
    /// `"{id}:final:{i}"`, quoting as if it started at part `offset`.
    async fn reply_text(
        &self,
        event: &Event,
        id: &str,
        mode: ReplyMode,
        text: &str,
        offset: usize,
    ) -> Result<Vec<String>, String> {
        let platform = event.msg.platform.as_str();
        let route = &event.route;
        let adapter = self.adapter(platform)?;
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let limits = adapter.limits();
        let parts = chunks(text, limits.text, limits.utf16);
        if parts.is_empty() {
            return Err(format!(
                "cannot split a reply for {platform}: text limit {} is below two units",
                limits.text
            ));
        }

        let over_cap = limits.max_parts.is_some_and(|max| parts.len() > max);
        let upload = over_cap && adapter.capabilities().media_send && !self.is_private();
        let units: Vec<Part> = if upload {
            vec![Part::Media(
                MediaMessage {
                    chat_id: route.chat.clone(),
                    source: MediaSource::Bytes(text.as_bytes().to_vec()),
                    caption: None,
                    file_name: Some(RESPONSE_FILE_NAME.to_owned()),
                    reply_to: None,
                },
                false,
            )]
        } else {
            parts.into_iter().map(Part::Text).collect()
        };

        let mut receipts = Vec::with_capacity(units.len());
        for (index, part) in units.into_iter().enumerate() {
            let obligation = format!("{id}:{FINAL_SEGMENT}:{index}");
            receipts.push(
                self.send(
                    platform,
                    route,
                    &obligation,
                    anchor_for(event, mode, offset + index),
                    part,
                )
                .await?,
            );
        }
        Ok(receipts)
    }

    /// Deliver one approval prompt for pending request `request`.
    ///
    /// The prompt is one message or nothing: a reply the human can only
    /// see in pieces is not something they can approve, so text over the
    /// adapter's limit (or blank text) is refused before any obligation is
    /// reserved. The obligation is `"approval:{request}"`, so a replayed
    /// prompt for the same request is never sent twice. The text is never
    /// recorded; the mailbox keeps only the obligation id and receipt.
    pub async fn approval_prompt(
        &self,
        platform: &str,
        route: &Route,
        request: &str,
        text: &str,
    ) -> Result<String, String> {
        let adapter = self.adapter(platform)?;
        let limits = adapter.limits();
        if text.trim().is_empty() {
            return Err(format!(
                "approval prompt for {platform} is blank; nothing was sent"
            ));
        }
        let units: usize = if limits.utf16 {
            text.encode_utf16().count()
        } else {
            text.chars().count()
        };
        if units > limits.text {
            return Err(format!(
                "approval prompt is {units} units, over the {platform} limit of {}; \
                 nothing was sent",
                limits.text
            ));
        }
        let obligation = format!("{APPROVAL_SEGMENT}:{request}");
        self.send(
            platform,
            route,
            &obligation,
            None,
            Part::Approval(text.to_owned(), request.to_owned()),
        )
        .await
    }

    fn adapter(&self, platform: &str) -> Result<Arc<dyn PlatformAdapter>, String> {
        self.registry
            .shared(platform)
            .ok_or_else(|| format!("no adapter registered for platform '{platform}'"))
    }

    /// [`Self::send`] with the ledger and the provider timeout supplied.
    #[allow(clippy::too_many_arguments)]
    async fn deliver(
        &self,
        ledger: &dyn SendLedger,
        timeout: Duration,
        platform: &str,
        route: &Route,
        id: &str,
        anchor: Option<String>,
        part: Part,
    ) -> Result<String, String> {
        let adapter = self.adapter(platform)?;
        let answering = self.answering.as_deref();
        if answering.is_some_and(|at| at.event.msg.platform != platform || at.event.route != *route)
        {
            return Err(format!(
                "send {id} leaves the conversation it answers; nothing was sent"
            ));
        }
        let call = into_call(route, anchor, part);
        refuse_unsupported(&*adapter, platform, &call)?;
        if self.is_private() && !call.is_text() {
            return Err(format!(
                "send {id}: {} cannot answer one person only; nothing was sent",
                call.operation()
            ));
        }

        // Reserve before anything else can reach the provider.
        let reserved = {
            let (mailbox, id) = (self.mailbox.clone(), id.to_owned());
            blocking(move || mailbox.reserve(&id, now_secs())).await?
        };
        if !reserved {
            return self.duplicate(id).await;
        }

        let ledger_msg = OutboundMessage {
            chat_id: route.chat.clone(),
            text: call.kind().to_owned(),
            reply_to: call.reply_to().map(str::to_owned),
        };
        let provider = async {
            let sent = provider_call(&*adapter, answering, route, &call);
            match tokio::time::timeout(timeout, sent).await {
                Ok(result) => result,
                Err(_) => Err(AdapterError::Platform {
                    platform: platform.to_owned(),
                    message: TIMEOUT_DETAIL.to_owned(),
                }),
            }
        };
        let outcome = send_recorded(ledger, platform, &ledger_msg, provider).await;

        match outcome {
            Ok(receipt) if receipt_is_storable(&receipt) => {
                self.settle(id, STATE_DELIVERED, Some(receipt.clone()))
                    .await
                    .map_err(|e| {
                        format!("send {id} was delivered but could not be settled: {e}")
                    })?;
                Ok(receipt)
            }
            Ok(_) => {
                self.settle(id, STATE_UNCERTAIN, None).await?;
                Err(format!(
                    "send {id}: {platform} returned an unusable receipt; outcome is uncertain"
                ))
            }
            Err(err) => {
                let state = settle_state(&err);
                let detail = err.to_string();
                self.settle(id, state, None).await?;
                Err(detail)
            }
        }
    }

    /// Answer a send whose obligation already has a row.
    async fn duplicate(&self, id: &str) -> Result<String, String> {
        let stored = {
            let (mailbox, id) = (self.mailbox.clone(), id.to_owned());
            blocking(move || mailbox.send_state(&id)).await?
        };
        match stored {
            Some((state, Some(receipt))) if state == STATE_DELIVERED => Ok(receipt),
            Some((state, _)) if state == STATE_FAILED => Err(format!(
                "send {id} failed earlier; sending again needs a new retry identity"
            )),
            Some((state, _)) => Err(format!(
                "send {id} is {state}; it may have reached the provider and is not sent again"
            )),
            None => Err(format!("send {id} has no durable row to answer from")),
        }
    }

    async fn settle(
        &self,
        id: &str,
        state: &'static str,
        receipt: Option<String>,
    ) -> Result<(), String> {
        let (mailbox, id) = (self.mailbox.clone(), id.to_owned());
        blocking(move || mailbox.settle(&id, state, receipt.as_deref())).await
    }
}

/// The provider message part `index` of a reply quotes under `mode`:
/// the inbound message for the first part, for all parts, or none.
fn anchor_for(event: &Event, mode: ReplyMode, index: usize) -> Option<String> {
    let quoted = event.msg.message_id.as_deref().filter(|m| !m.is_empty());
    match mode {
        ReplyMode::First if index == 0 => quoted.map(str::to_owned),
        ReplyMode::All => quoted.map(str::to_owned),
        ReplyMode::First | ReplyMode::Off => None,
    }
}

/// Split `text` into a caption of at most `limit` units (UTF-16 code
/// units when `utf16`, else scalars) and the remainder. The cut never
/// splits a scalar and falls on the last whitespace before the limit
/// when there is one; both halves are trimmed at the cut.
fn split_caption(text: &str, limit: usize, utf16: bool) -> (String, String) {
    let width = |ch: char| if utf16 { ch.len_utf16() } else { 1 };
    let mut used = 0;
    let mut cut = 0;
    for (at, ch) in text.char_indices() {
        if used + width(ch) > limit {
            break;
        }
        used += width(ch);
        cut = at + ch.len_utf8();
    }
    if cut == text.len() {
        return (text.trim().to_owned(), String::new());
    }
    let at_break = text[cut..].starts_with(char::is_whitespace);
    let split = if at_break {
        cut
    } else {
        text[..cut]
            .rfind(char::is_whitespace)
            .filter(|&at| !text[..at].trim().is_empty())
            .unwrap_or(cut)
    };
    (
        text[..split].trim_end().to_owned(),
        text[split..].trim_start().to_owned(),
    )
}

/// Resolve the borrowed inputs of `part` into an owned [`Call`].
fn into_call(route: &Route, anchor: Option<String>, part: Part) -> Call {
    match part {
        Part::Text(text) => Call::Text(OutboundMessage {
            chat_id: route.chat.clone(),
            text,
            reply_to: anchor,
        }),
        Part::Edit(message_id, content) => Call::Edit {
            chat_id: route.chat.clone(),
            message_id,
            content,
        },
        Part::Media(mut msg, voice) => {
            if anchor.is_some() {
                msg.reply_to = anchor;
            }
            Call::Media(msg, voice)
        }
        Part::Approval(text, id) => Call::Approval(
            OutboundMessage {
                chat_id: route.chat.clone(),
                text,
                reply_to: anchor,
            },
            id,
        ),
        Part::Document(mut msg) => {
            if anchor.is_some() {
                msg.reply_to = anchor;
            }
            Call::Document(msg)
        }
    }
}

/// Refuse an operation the adapter reports it cannot do, before any
/// obligation is reserved: the id stays usable on a platform that can.
fn refuse_unsupported(
    adapter: &dyn PlatformAdapter,
    platform: &str,
    call: &Call,
) -> Result<(), String> {
    let caps = adapter.capabilities();
    let supported = match call {
        Call::Text(_) | Call::Approval(..) => caps.text_send,
        Call::Edit { .. } => caps.edit_message,
        Call::Media(_, false) | Call::Document(_) => caps.media_send,
        Call::Media(_, true) => caps.voice_send,
    };
    if supported {
        Ok(())
    } else {
        Err(format!(
            "unsupported operation {} on platform {platform}",
            call.operation()
        ))
    }
}

/// The one provider call for `call`. What answers an event is sent for that
/// event; a private answer is never sent in any other way.
async fn provider_call(
    adapter: &dyn PlatformAdapter,
    answering: Option<&Answering>,
    route: &Route,
    call: &Call,
) -> Result<ReceiptId, AdapterError> {
    if let Some(Answering { event, private }) = answering {
        match call {
            Call::Text(msg) => return adapter.send_for(event, msg).await,
            Call::Approval(msg, _) if *private => return adapter.send_for(event, msg).await,
            // Refused before it was reserved, too.
            _ if *private => {
                let platform = adapter.platform();
                return Err(AdapterError::unsupported(platform, call.operation()));
            }
            _ => {}
        }
    }
    match call {
        Call::Text(msg) => adapter.send_to(route, msg).await,
        Call::Edit {
            chat_id,
            message_id,
            content,
        } => adapter.edit_message(chat_id, message_id, content).await,
        Call::Media(msg, voice) => adapter.media_to(route, msg, *voice).await,
        Call::Approval(msg, id) => adapter.approval_to(route, msg, id).await,
        Call::Document(msg) => adapter.document_to(route, msg).await,
    }
}

/// Durable state for a failed provider call: `failed` only when the
/// provider definitely did not act.
fn settle_state(err: &SendLedgerError) -> &'static str {
    match err {
        SendLedgerError::NoAdapter { .. } => STATE_FAILED,
        SendLedgerError::Adapter(error) => match error {
            // Refused before any request left the process.
            AdapterError::Unsupported { .. } | AdapterError::Unavailable(_) => STATE_FAILED,
            // The provider answered, but not with something we can read.
            AdapterError::Malformed { .. } => STATE_UNCERTAIN,
            AdapterError::Platform { message, .. } => {
                if is_transport_loss(message) {
                    STATE_UNCERTAIN
                } else {
                    STATE_FAILED
                }
            }
        },
    }
}

fn is_transport_loss(message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    TRANSPORT_LOSS_MARKERS
        .iter()
        .any(|marker| lower.contains(marker))
}

/// Whether the mailbox will accept `receipt` (nonblank, bounded, no
/// control characters).
fn receipt_is_storable(receipt: &str) -> bool {
    !receipt.trim().is_empty()
        && receipt.len() <= MAX_RECEIPT_BYTES
        && !receipt.chars().any(char::is_control)
}

fn now_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_secs()).unwrap_or(i64::MAX))
}

/// Run a blocking mailbox call off the async workers.
async fn blocking<T: Send + 'static>(
    f: impl FnOnce() -> hermes_store::StoreResult<T> + Send + 'static,
) -> Result<T, String> {
    tokio::task::spawn_blocking(f)
        .await
        .map_err(|_| "mailbox task failed".to_owned())?
        .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, Ordering};

    use async_trait::async_trait;
    use hermes_gateway::{AdapterCapabilities, InboundMessage, Kind, LedgerStatus, Limits};

    use super::*;

    const PLATFORM: &str = "telegram";

    /// How the stub answers its next provider call.
    #[derive(Clone, Copy)]
    enum Step {
        Ok,
        Refuse,
        Garble,
        Blank,
        Hang,
    }

    /// What the stub saw on one provider call.
    #[derive(Debug, Clone, Default)]
    struct Seen {
        verb: &'static str,
        thread: Option<String>,
        reply_to: Option<String>,
        text: String,
        bytes: Option<Vec<u8>>,
        file_name: Option<String>,
        /// Caption a media or document part carried.
        caption: Option<String>,
        /// Request id an approval prompt was tied to.
        request: Option<String>,
        /// Durable state of the obligation at the moment of the call.
        state: Option<String>,
    }

    struct Stub {
        limits: Limits,
        caps: AdapterCapabilities,
        script: Mutex<VecDeque<Step>>,
        seen: Mutex<Vec<Seen>>,
        /// Obligation ids the next calls are expected to carry.
        expect: Mutex<VecDeque<String>>,
        /// Whether answers are for the sender only.
        private: AtomicBool,
        /// The events of every `send_for`, public ones too.
        answered: Mutex<Vec<Event>>,
        probe: Mailbox,
    }

    impl Stub {
        fn record(&self, mut seen: Seen) -> Step {
            let id = self.expect.lock().unwrap().pop_front();
            seen.state = id
                .and_then(|id| self.probe.send_state(&id).unwrap())
                .map(|(state, _)| state);
            self.seen.lock().unwrap().push(seen);
            self.script.lock().unwrap().pop_front().unwrap_or(Step::Ok)
        }

        async fn answer(&self, step: Step, receipt: String) -> Result<ReceiptId, AdapterError> {
            match step {
                Step::Ok => Ok(receipt),
                Step::Blank => Ok("  ".to_owned()),
                Step::Refuse => Err(AdapterError::Platform {
                    platform: PLATFORM.to_owned(),
                    message: "HTTP 400: Bad Request".to_owned(),
                }),
                Step::Garble => Err(AdapterError::Malformed {
                    platform: PLATFORM.to_owned(),
                    detail: "not json".to_owned(),
                }),
                Step::Hang => {
                    std::future::pending::<()>().await;
                    unreachable!("pending never resolves")
                }
            }
        }

        fn calls(&self) -> Vec<Seen> {
            self.seen.lock().unwrap().clone()
        }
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
            self.caps
        }
        fn limits(&self) -> Limits {
            self.limits.clone()
        }
        fn private_reply(&self, _event: &Event) -> bool {
            self.private.load(Ordering::SeqCst)
        }
        async fn send_for(
            &self,
            event: &Event,
            msg: &OutboundMessage,
        ) -> Result<ReceiptId, AdapterError> {
            self.answered.lock().unwrap().push(event.clone());
            if !self.private_reply(event) {
                return self.send_to(&event.route, msg).await;
            }
            let step = self.record(Seen {
                verb: "send_for",
                thread: event.route.thread.clone(),
                reply_to: msg.reply_to.clone(),
                text: msg.text.clone(),
                ..Seen::default()
            });
            let n = self.calls().len();
            self.answer(step, format!("r{n}")).await
        }
        async fn send_to(
            &self,
            route: &Route,
            msg: &OutboundMessage,
        ) -> Result<ReceiptId, AdapterError> {
            let step = self.record(Seen {
                verb: "send_to",
                thread: route.thread.clone(),
                reply_to: msg.reply_to.clone(),
                text: msg.text.clone(),
                ..Seen::default()
            });
            let n = self.calls().len();
            self.answer(step, format!("r{n}")).await
        }
        async fn edit_message(
            &self,
            _chat_id: &str,
            message_id: &str,
            content: &str,
        ) -> Result<ReceiptId, AdapterError> {
            let step = self.record(Seen {
                verb: "edit_message",
                reply_to: Some(message_id.to_owned()),
                text: content.to_owned(),
                ..Seen::default()
            });
            let n = self.calls().len();
            self.answer(step, format!("r{n}")).await
        }
        async fn approval_to(
            &self,
            route: &Route,
            msg: &OutboundMessage,
            id: &str,
        ) -> Result<ReceiptId, AdapterError> {
            let step = self.record(Seen {
                verb: "approval_to",
                thread: route.thread.clone(),
                reply_to: msg.reply_to.clone(),
                text: msg.text.clone(),
                request: Some(id.to_owned()),
                ..Seen::default()
            });
            let n = self.calls().len();
            self.answer(step, format!("r{n}")).await
        }
        async fn document_to(
            &self,
            route: &Route,
            msg: &MediaMessage,
        ) -> Result<ReceiptId, AdapterError> {
            let bytes = match &msg.source {
                MediaSource::Bytes(bytes) => Some(bytes.clone()),
                _ => None,
            };
            let step = self.record(Seen {
                verb: "document_to",
                thread: route.thread.clone(),
                reply_to: msg.reply_to.clone(),
                bytes,
                file_name: msg.file_name.clone(),
                caption: msg.caption.clone(),
                ..Seen::default()
            });
            let n = self.calls().len();
            self.answer(step, format!("r{n}")).await
        }
        async fn media_to(
            &self,
            route: &Route,
            msg: &MediaMessage,
            voice: bool,
        ) -> Result<ReceiptId, AdapterError> {
            let bytes = match &msg.source {
                MediaSource::Bytes(bytes) => Some(bytes.clone()),
                _ => None,
            };
            let step = self.record(Seen {
                verb: if voice { "voice" } else { "media" },
                thread: route.thread.clone(),
                reply_to: msg.reply_to.clone(),
                bytes,
                file_name: msg.file_name.clone(),
                caption: msg.caption.clone(),
                ..Seen::default()
            });
            let n = self.calls().len();
            self.answer(step, format!("r{n}")).await
        }
    }

    struct Rig {
        outbox: Outbox,
        stub: Arc<Stub>,
        _home: tempfile::TempDir,
    }

    fn small_limits(max_parts: Option<usize>) -> Limits {
        Limits {
            text: 10,
            caption: 5,
            utf16: false,
            max_parts,
        }
    }

    fn all_caps() -> AdapterCapabilities {
        AdapterCapabilities {
            media_send: true,
            voice_send: true,
            edit_message: true,
            ..AdapterCapabilities::text_only()
        }
    }

    fn rig(limits: Limits, caps: AdapterCapabilities, script: &[Step]) -> Rig {
        let home = tempfile::tempdir().unwrap();
        let mailbox = Mailbox::open(home.path()).unwrap();
        let stub = Arc::new(Stub {
            limits,
            caps,
            script: Mutex::new(script.iter().copied().collect()),
            seen: Mutex::new(Vec::new()),
            expect: Mutex::new(VecDeque::new()),
            private: AtomicBool::new(false),
            answered: Mutex::new(Vec::new()),
            probe: mailbox.clone(),
        });
        let mut registry = AdapterRegistry::new();
        registry.register_shared(stub.clone()).unwrap();
        Rig {
            outbox: Outbox::new(Arc::new(registry), mailbox),
            stub,
            _home: home,
        }
    }

    fn expect_ids(rig: &Rig, ids: &[&str]) {
        *rig.stub.expect.lock().unwrap() = ids.iter().map(|s| (*s).to_owned()).collect();
    }

    fn event(thread: Option<&str>) -> Event {
        Event {
            msg: InboundMessage {
                platform: PLATFORM.to_owned(),
                chat_id: "-8".to_owned(),
                user_id: "42".to_owned(),
                text: "question".to_owned(),
                message_id: Some("m1".to_owned()),
                timestamp: 1.0,
            },
            route: Route {
                chat: "-8".to_owned(),
                kind: Kind::Group,
                thread: thread.map(str::to_owned),
                scope: None,
            },
            event_id: "e1".to_owned(),
            files: Vec::new(),
            addressed: true,
            callback: None,
            bot: false,
        }
    }

    /// Three parts of at most ten scalars each.
    const THREE_PARTS: &str = "aaaa bbbb cccc dddd eeee";

    fn state_of(rig: &Rig, id: &str) -> Option<(String, Option<String>)> {
        rig.outbox.mailbox.send_state(id).unwrap()
    }

    #[tokio::test]
    async fn delivery_topic() {
        for (mode, quotes) in [
            (ReplyMode::First, [Some("m1"), None, None]),
            (ReplyMode::All, [Some("m1"), Some("m1"), Some("m1")]),
            (ReplyMode::Off, [None, None, None]),
        ] {
            let rig = rig(small_limits(None), all_caps(), &[]);
            let ids = ["t1:final:0", "t1:final:1", "t1:final:2"];
            expect_ids(&rig, &ids);
            let receipts = rig
                .outbox
                .reply(&event(Some("7")), "t1", mode, THREE_PARTS)
                .await
                .unwrap();
            assert_eq!(receipts, ["r1", "r2", "r3"]);

            let calls = rig.stub.calls();
            assert_eq!(calls.len(), 3);
            let texts: String = calls.iter().map(|c| c.text.as_str()).collect();
            assert_eq!(texts, THREE_PARTS, "parts rejoin to the reply");
            for (call, quote) in calls.iter().zip(quotes) {
                assert_eq!(call.verb, "send_to");
                assert_eq!(
                    call.thread.as_deref(),
                    Some("7"),
                    "topic route reaches the adapter"
                );
                assert_eq!(call.reply_to.as_deref(), quote, "{mode:?}");
                assert_eq!(
                    call.state.as_deref(),
                    Some("sending"),
                    "obligation is durable before the provider call"
                );
            }
            for (id, receipt) in ids.iter().zip(&receipts) {
                assert_eq!(
                    state_of(&rig, id),
                    Some(("delivered".to_owned(), Some(receipt.clone())))
                );
            }
        }
    }

    fn private_rig(limits: Limits, script: &[Step]) -> Rig {
        let rig = rig(limits, all_caps(), script);
        rig.stub.private.store(true, Ordering::SeqCst);
        rig
    }

    /// The verb and the text of every provider call.
    fn said(rig: &Rig) -> Vec<(&'static str, String)> {
        let calls = rig.stub.calls().into_iter();
        calls.map(|call| (call.verb, call.text)).collect()
    }

    #[tokio::test]
    async fn private_command_reply_never_uses_public_send() {
        // Over the part cap, where a public reply becomes one upload.
        let rig = private_rig(small_limits(Some(2)), &[]);
        let ids = ["p1:final:0", "p1:final:1", "p1:final:2"];
        expect_ids(&rig, &ids);
        let asked = event(Some("7"));
        let receipts = rig
            .outbox
            .reply(&asked, "p1", ReplyMode::First, THREE_PARTS)
            .await
            .unwrap();
        assert_eq!(receipts, ["r1", "r2", "r3"], "the receipts of send_for");

        let calls = rig.stub.calls();
        let public = calls.iter().filter(|call| call.verb != "send_for");
        assert_eq!(public.count(), 0, "{calls:?}");
        let texts: String = calls.iter().map(|call| call.text.as_str()).collect();
        assert_eq!(texts, THREE_PARTS);
        let answered = rig.stub.answered.lock().unwrap().clone();
        assert_eq!(answered, vec![asked; 3], "the stored event, every time");
        for ((call, id), receipt) in calls.iter().zip(ids).zip(&receipts) {
            assert_eq!(call.state.as_deref(), Some("sending"), "claimed first");
            let settled = ("delivered".to_owned(), Some(receipt.clone()));
            assert_eq!(state_of(&rig, id), Some(settled));
        }
    }

    #[tokio::test]
    async fn private_reply_names_its_attachments_and_sends_none() {
        let rig = private_rig(telegram_limits(), &[]);
        let media = vec![
            bytes_part(b"png", "a.png", false),
            bytes_part(b"ogg", "a.ogg", true),
        ];
        let asked = event(None);
        rig.outbox
            .reply_with_media(&asked, "p1", ReplyMode::Off, "Here:", media)
            .await
            .unwrap();
        let text = format!("Here:\n{UNAVAILABLE}\n{UNAVAILABLE}");
        assert_eq!(said(&rig), [("send_for", text)]);
        assert_eq!(state_of(&rig, "p1:media:0"), None);
    }

    #[tokio::test]
    async fn private_failure_is_settled_and_never_goes_public() {
        for (step, state) in [(Step::Refuse, "failed"), (Step::Garble, "uncertain")] {
            let rig = private_rig(small_limits(None), &[Step::Ok, step]);
            let asked = event(None);
            let reply = || rig.outbox.reply(&asked, "p1", ReplyMode::Off, THREE_PARTS);
            assert!(reply().await.is_err());
            assert_eq!(state_of(&rig, "p1:final:1").unwrap().0, state);
            assert_eq!(state_of(&rig, "p1:final:2"), None, "it stops there");
            // The same answer after a restart: what was delivered is known,
            // and what may have been is not sent again.
            let stored = serde_json::to_string(&asked).unwrap();
            let restored: Event = serde_json::from_str(&stored).unwrap();
            let outbox = Outbox::new(Arc::clone(&rig.outbox.registry), rig.outbox.mailbox.clone());
            let again = outbox
                .reply(&restored, "p1", ReplyMode::Off, THREE_PARTS)
                .await;
            assert!(again.is_err());
            let verbs: Vec<_> = rig.stub.calls().iter().map(|call| call.verb).collect();
            assert_eq!(verbs, ["send_for"; 2]);
        }
    }

    #[tokio::test]
    async fn private_outbox_says_everything_to_the_sender() {
        let rig = private_rig(small_limits(None), &[]);
        let asked = event(Some("7"));
        let out = rig.outbox.answering(&asked).unwrap();
        assert!(out.is_private() && !rig.outbox.is_private());
        // What is private stays private, whatever the adapter says later.
        rig.stub.private.store(false, Ordering::SeqCst);
        assert!(out.answering(&asked).unwrap().is_private());
        rig.stub.private.store(true, Ordering::SeqCst);

        // A prompt has no controls here and is answered in words.
        out.approval_prompt(PLATFORM, &asked.route, "q1", "approve?")
            .await
            .unwrap();
        let notice = Part::Text("notice".to_owned());
        out.send(PLATFORM, &asked.route, "n1", None, notice)
            .await
            .unwrap();
        let sent = [
            ("send_for", "approve?".to_owned()),
            ("send_for", "notice".to_owned()),
        ];
        assert_eq!(said(&rig), sent);

        // Nothing else can be said to one person, or said elsewhere.
        for (id, part) in [
            ("x1", Part::Edit("r1".to_owned(), "new".to_owned())),
            ("x2", bytes_part(b"png", "a.png", false)),
            ("x3", bytes_part(b"ogg", "a.ogg", true)),
        ] {
            let refused = out.send(PLATFORM, &asked.route, id, None, part).await;
            assert!(refused.is_err());
            assert_eq!(state_of(&rig, id), None, "nothing was reserved");
        }
        let elsewhere = event(Some("8")).route;
        let notice = Part::Text("notice".to_owned());
        let astray = out.send(PLATFORM, &elsewhere, "n2", None, notice).await;
        assert!(astray.unwrap_err().contains("leaves the conversation"));
        assert_eq!(state_of(&rig, "n2"), None);
        assert_eq!(said(&rig), sent);
    }

    #[tokio::test]
    async fn delivery_public_reply_hands_over_its_event() {
        let rig = rig(small_limits(None), all_caps(), &[]);
        let asked = event(Some("7"));
        rig.outbox
            .reply(&asked, "t1", ReplyMode::Off, "short")
            .await
            .unwrap();
        assert_eq!(said(&rig), [("send_to", "short".to_owned())]);
        assert_eq!(*rig.stub.answered.lock().unwrap(), [asked]);
    }

    #[tokio::test]
    async fn delivery_approval_prompt_is_one_part_once() {
        let rig = rig(small_limits(None), all_caps(), &[]);
        let route = event(Some("7")).route;
        expect_ids(&rig, &["approval:req1"]);
        let receipt = rig
            .outbox
            .approval_prompt(PLATFORM, &route, "req1", "approve?")
            .await
            .unwrap();
        assert_eq!(receipt, "r1");
        let calls = rig.stub.calls();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].thread.as_deref(), Some("7"));
        assert_eq!(calls[0].state.as_deref(), Some("sending"));
        assert_eq!(
            state_of(&rig, "approval:req1"),
            Some(("delivered".to_owned(), Some("r1".to_owned())))
        );

        // A replayed prompt answers from the durable row, never resends.
        let again = rig
            .outbox
            .approval_prompt(PLATFORM, &route, "req1", "approve?")
            .await
            .unwrap();
        assert_eq!(again, "r1");
        assert_eq!(rig.stub.calls().len(), 1);

        // Over the limit (10 units here) or blank: refused before any
        // obligation is reserved, so nothing reaches the provider.
        let long = rig
            .outbox
            .approval_prompt(PLATFORM, &route, "req2", "approve this?")
            .await;
        assert!(long.unwrap_err().contains("over the"));
        let blank = rig
            .outbox
            .approval_prompt(PLATFORM, &route, "req3", "  \n ")
            .await;
        assert!(blank.is_err());
        assert_eq!(state_of(&rig, "approval:req2"), None);
        assert_eq!(state_of(&rig, "approval:req3"), None);
        assert_eq!(rig.stub.calls().len(), 1);

        // An unknown platform is refused without a reservation too.
        assert!(
            rig.outbox
                .approval_prompt("nowhere", &route, "req4", "approve?")
                .await
                .is_err()
        );
        assert_eq!(state_of(&rig, "approval:req4"), None);
    }

    #[tokio::test]
    async fn delivery_approval_and_document_use_their_own_verbs() {
        let full = rig(small_limits(None), all_caps(), &[]);
        let route = event(Some("7")).route;
        expect_ids(&full, &["a1", "d1"]);
        let receipt = full
            .outbox
            .send(
                PLATFORM,
                &route,
                "a1",
                Some("m1".to_owned()),
                Part::Approval("approve?".to_owned(), "req1".to_owned()),
            )
            .await
            .unwrap();
        assert_eq!(receipt, "r1");
        let file = MediaMessage {
            chat_id: "-8".to_owned(),
            source: MediaSource::Bytes(b"report".to_vec()),
            caption: None,
            file_name: Some("report.pdf".to_owned()),
            reply_to: None,
        };
        let receipt = full
            .outbox
            .send(PLATFORM, &route, "d1", None, Part::Document(file))
            .await
            .unwrap();
        assert_eq!(receipt, "r2");

        let calls = full.stub.calls();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].verb, "approval_to");
        assert_eq!(calls[0].request.as_deref(), Some("req1"));
        assert_eq!(calls[0].text, "approve?");
        assert_eq!(calls[0].thread.as_deref(), Some("7"));
        assert_eq!(calls[0].reply_to.as_deref(), Some("m1"));
        assert_eq!(calls[1].verb, "document_to");
        assert_eq!(calls[1].thread.as_deref(), Some("7"));
        assert_eq!(calls[1].bytes.as_deref(), Some(b"report".as_slice()));
        assert_eq!(calls[1].file_name.as_deref(), Some("report.pdf"));
        for call in &calls {
            assert_eq!(
                call.state.as_deref(),
                Some("sending"),
                "both reserve through the same ledger first"
            );
        }

        // A replay answers from the durable row; nothing is resent.
        let again = full
            .outbox
            .send(
                PLATFORM,
                &route,
                "a1",
                None,
                Part::Approval("approve?".to_owned(), "req1".to_owned()),
            )
            .await
            .unwrap();
        assert_eq!(again, "r1");
        assert_eq!(full.stub.calls().len(), 2);

        // Without media support a document is refused before any
        // obligation is reserved, so its id stays usable elsewhere.
        let text_only = rig(small_limits(None), AdapterCapabilities::text_only(), &[]);
        let refused = text_only
            .outbox
            .send(
                PLATFORM,
                &route,
                "d2",
                None,
                Part::Document(MediaMessage {
                    chat_id: "-8".to_owned(),
                    source: MediaSource::Bytes(b"x".to_vec()),
                    caption: None,
                    file_name: None,
                    reply_to: None,
                }),
            )
            .await
            .unwrap_err();
        assert!(refused.contains("send_document"), "{refused}");
        assert_eq!(state_of(&text_only, "d2"), None);
        assert!(text_only.stub.calls().is_empty());
    }

    #[tokio::test]
    async fn delivery_ledger_keeps_labels_not_bodies() {
        let rig = rig(small_limits(None), all_caps(), &[]);
        let ledger = InMemoryLedger::new();
        let route = event(None).route;
        let deliver = |id: &'static str, part: Part| {
            let (outbox, ledger, route) = (&rig.outbox, &ledger, &route);
            async move {
                outbox
                    .deliver(
                        ledger,
                        PROVIDER_CALL_TIMEOUT,
                        PLATFORM,
                        route,
                        id,
                        None,
                        part,
                    )
                    .await
            }
        };
        deliver("k1", Part::Text("pairing code ABCD-1234".to_owned()))
            .await
            .unwrap();
        deliver(
            "k2",
            Part::Edit("9".to_owned(), "approve rm -rf".to_owned()),
        )
        .await
        .unwrap();
        let media = MediaMessage {
            chat_id: "-8".to_owned(),
            source: MediaSource::Bytes(b"secret bytes".to_vec()),
            caption: Some("secret caption".to_owned()),
            file_name: None,
            reply_to: None,
        };
        deliver("k3", Part::Media(media.clone(), false))
            .await
            .unwrap();
        deliver("k4", Part::Media(media, true)).await.unwrap();

        let entries = ledger.entries().await;
        let labels: Vec<&str> = entries.iter().map(|e| e.text.as_str()).collect();
        assert_eq!(labels, ["text", "edit", "media", "voice"]);
        assert!(
            entries
                .iter()
                .all(|e| matches!(e.status, LedgerStatus::Delivered { .. }))
        );
        // The provider still received the real bodies.
        let calls = rig.stub.calls();
        assert_eq!(calls[0].text, "pairing code ABCD-1234");
        assert_eq!(calls[1].text, "approve rm -rf");
    }

    #[tokio::test]
    async fn delivery_replay() {
        let rig = rig(small_limits(None), all_caps(), &[Step::Ok, Step::Refuse]);
        let ev = event(None);

        // Part 2 is definitely refused: the reply stops there.
        let err = rig
            .outbox
            .reply(&ev, "t1", ReplyMode::First, THREE_PARTS)
            .await
            .unwrap_err();
        assert!(err.contains("HTTP 400"), "{err}");
        assert_eq!(rig.stub.calls().len(), 2, "part 3 is never attempted");
        assert_eq!(state_of(&rig, "t1:final:0").unwrap().0, "delivered");
        assert_eq!(
            state_of(&rig, "t1:final:1"),
            Some(("failed".to_owned(), None))
        );
        assert_eq!(state_of(&rig, "t1:final:2"), None);

        // Replay with the same identity: part 1 is answered from the
        // durable row, part 2 is not retried, nothing reaches the provider.
        let err = rig
            .outbox
            .reply(&ev, "t1", ReplyMode::First, THREE_PARTS)
            .await
            .unwrap_err();
        assert!(err.contains("new retry identity"), "{err}");
        assert_eq!(rig.stub.calls().len(), 2, "no provider call on replay");

        // An explicit new identity is a fresh send of every part.
        let receipts = rig
            .outbox
            .reply(&ev, "t1-retry1", ReplyMode::First, THREE_PARTS)
            .await
            .unwrap();
        assert_eq!(receipts.len(), 3);
        assert_eq!(rig.stub.calls().len(), 5);

        // A fully delivered reply replays as its original receipts.
        let again = rig
            .outbox
            .reply(&ev, "t1-retry1", ReplyMode::First, THREE_PARTS)
            .await
            .unwrap();
        assert_eq!(again, receipts);
        assert_eq!(rig.stub.calls().len(), 5);
    }

    #[tokio::test]
    async fn delivery_replay_never_resends_uncertain_or_sending() {
        let rig = rig(small_limits(None), all_caps(), &[Step::Ok, Step::Garble]);
        let ev = event(None);
        let err = rig
            .outbox
            .reply(&ev, "t2", ReplyMode::Off, THREE_PARTS)
            .await
            .unwrap_err();
        assert!(err.contains("malformed payload"), "{err}");
        assert_eq!(state_of(&rig, "t2:final:1").unwrap().0, "uncertain");

        let err = rig
            .outbox
            .reply(&ev, "t2", ReplyMode::Off, THREE_PARTS)
            .await
            .unwrap_err();
        assert!(err.contains("uncertain"), "{err}");
        assert_eq!(rig.stub.calls().len(), 2, "uncertain is never resent");

        // A claim left `sending` (crash before settle) is never resent.
        assert!(rig.outbox.mailbox.reserve("t3:final:0", 1).unwrap());
        let err = rig
            .outbox
            .reply(&ev, "t3", ReplyMode::Off, THREE_PARTS)
            .await
            .unwrap_err();
        assert!(err.contains("sending"), "{err}");
        assert_eq!(rig.stub.calls().len(), 2);
    }

    #[tokio::test]
    async fn delivery_nine_parts() {
        let nine = "aaaaaaaaa bbbbbbbbb ccccccccc ddddddddd eeeeeeeee fffffffff ggggggggg hhhhhhhhh iiiiiiiii";
        let rig = rig(small_limits(Some(8)), all_caps(), &[]);
        assert_eq!(chunks(nine, 10, false).len(), 9);
        expect_ids(&rig, &["n1:final:0"]);

        let receipts = rig
            .outbox
            .reply(&event(Some("7")), "n1", ReplyMode::First, nine)
            .await
            .unwrap();
        assert_eq!(receipts.len(), 1);
        let calls = rig.stub.calls();
        assert_eq!(calls.len(), 1, "one upload, no text parts");
        assert_eq!(calls[0].verb, "media");
        assert_eq!(calls[0].file_name.as_deref(), Some("response.md"));
        assert_eq!(calls[0].bytes.as_deref(), Some(nine.as_bytes()));
        assert_eq!(calls[0].thread.as_deref(), Some("7"));
        assert_eq!(calls[0].reply_to.as_deref(), Some("m1"));
        assert_eq!(calls[0].state.as_deref(), Some("sending"));

        // Exactly the cap still goes as text parts.
        let rig = rig_text_cap(8);
        let eight =
            "aaaaaaaaa bbbbbbbbb ccccccccc ddddddddd eeeeeeeee fffffffff ggggggggg hhhhhhhhh";
        let receipts = rig
            .outbox
            .reply(&event(None), "n2", ReplyMode::Off, eight)
            .await
            .unwrap();
        assert_eq!(receipts.len(), 8);
        assert!(rig.stub.calls().iter().all(|c| c.verb == "send_to"));
    }

    fn rig_text_cap(max: usize) -> Rig {
        rig(small_limits(Some(max)), all_caps(), &[])
    }

    #[tokio::test]
    async fn delivery_nine_parts_without_media_sends_text() {
        let nine = "aaaaaaaaa bbbbbbbbb ccccccccc ddddddddd eeeeeeeee fffffffff ggggggggg hhhhhhhhh iiiiiiiii";
        let rig = rig(small_limits(Some(8)), AdapterCapabilities::text_only(), &[]);
        let receipts = rig
            .outbox
            .reply(&event(None), "n3", ReplyMode::First, nine)
            .await
            .unwrap();
        assert_eq!(receipts.len(), 9);
        let calls = rig.stub.calls();
        assert!(calls.iter().all(|c| c.verb == "send_to"));
        let joined: String = calls.iter().map(|c| c.text.as_str()).collect();
        assert_eq!(joined, nine);
    }

    #[tokio::test]
    async fn delivery_split_edge_cases() {
        // Empty text sends nothing.
        let rig = rig(small_limits(None), all_caps(), &[]);
        assert!(
            rig.outbox
                .reply(&event(None), "e1", ReplyMode::First, "")
                .await
                .unwrap()
                .is_empty()
        );

        // A budget that cannot hold a scalar is an error, not silence.
        let rig = self::rig(
            Limits {
                text: 1,
                ..small_limits(None)
            },
            all_caps(),
            &[],
        );
        let err = rig
            .outbox
            .reply(&event(None), "e2", ReplyMode::First, "hello")
            .await
            .unwrap_err();
        assert!(err.contains("below two units"), "{err}");
        assert!(rig.stub.calls().is_empty());
    }

    #[tokio::test]
    async fn delivery_edit_media_and_refusals() {
        let rig = rig(small_limits(None), all_caps(), &[]);
        let route = event(None).route;
        let receipt = rig
            .outbox
            .send(
                PLATFORM,
                &route,
                "x1",
                None,
                Part::Edit("9".into(), "new".into()),
            )
            .await
            .unwrap();
        assert_eq!(receipt, "r1");
        assert_eq!(rig.stub.calls()[0].verb, "edit_message");
        assert_eq!(rig.stub.calls()[0].reply_to.as_deref(), Some("9"));

        // Unknown platform: nothing reserved.
        let err = rig
            .outbox
            .send("nowhere", &route, "x2", None, Part::Text("hi".into()))
            .await
            .unwrap_err();
        assert!(err.contains("no adapter"), "{err}");
        assert_eq!(state_of(&rig, "x2"), None);

        // An operation the adapter does not support reserves nothing,
        // so the same id can still go to a platform that supports it.
        let text_only = self::rig(small_limits(None), AdapterCapabilities::text_only(), &[]);
        let err = text_only
            .outbox
            .send(
                PLATFORM,
                &route,
                "x3",
                None,
                Part::Edit("9".into(), "new".into()),
            )
            .await
            .unwrap_err();
        assert!(err.contains("unsupported operation edit_message"), "{err}");
        assert_eq!(state_of(&text_only, "x3"), None);
        assert!(text_only.stub.calls().is_empty());

        // Delivered duplicates answer from the row, without a call.
        let again = rig
            .outbox
            .send(
                PLATFORM,
                &route,
                "x1",
                None,
                Part::Edit("9".into(), "new".into()),
            )
            .await
            .unwrap();
        assert_eq!(again, "r1");
        assert_eq!(rig.stub.calls().len(), 1);
    }

    fn bytes_part(bytes: &[u8], name: &str, voice: bool) -> Part {
        Part::Media(
            MediaMessage {
                chat_id: String::new(),
                source: MediaSource::Bytes(bytes.to_vec()),
                caption: None,
                file_name: Some(name.to_owned()),
                reply_to: None,
            },
            voice,
        )
    }

    fn telegram_limits() -> Limits {
        Limits {
            text: 4096,
            caption: 1024,
            utf16: true,
            max_parts: None,
        }
    }

    #[tokio::test]
    async fn delivery_media_reply() {
        // The caption is clamped to 1024 UTF-16 units (an emoji is two)
        // and the rest goes as normal text after every media part.
        let rig = rig(telegram_limits(), all_caps(), &[]);
        let e = event(Some("5"));
        let text = "😀".repeat(600);
        expect_ids(&rig, &["r1:media:0", "r1:media:1", "r1:final:0"]);
        let media = vec![
            bytes_part(b"png", "chart.png", false),
            Part::Document(MediaMessage {
                chat_id: "ignored".to_owned(),
                source: MediaSource::Bytes(b"pdf".to_vec()),
                caption: Some("model caption is replaced".to_owned()),
                file_name: Some("report.pdf".to_owned()),
                reply_to: None,
            }),
        ];
        let receipts = rig
            .outbox
            .reply_with_media(&e, "r1", ReplyMode::First, &text, media)
            .await
            .unwrap();
        assert_eq!(receipts, ["r1", "r2", "r3"]);
        let calls = rig.stub.calls();
        let verbs: Vec<_> = calls.iter().map(|c| c.verb).collect();
        assert_eq!(verbs, ["media", "document_to", "send_to"]);
        let caption = calls[0].caption.clone().unwrap();
        assert_eq!(caption.encode_utf16().count(), 1024);
        assert_eq!(calls[0].bytes.as_deref(), Some(&b"png"[..]));
        assert_eq!(calls[0].file_name.as_deref(), Some("chart.png"));
        assert_eq!(calls[0].reply_to.as_deref(), Some("m1"));
        assert_eq!(calls[1].caption, None);
        assert_eq!(calls[1].reply_to, None);
        assert_eq!(calls[2].text, "😀".repeat(88));
        assert!(calls.iter().all(|c| c.thread.as_deref() == Some("5")));
        assert!(calls.iter().all(|c| c.state.as_deref() == Some("sending")));

        // A replay is complete from the rows, with no provider call.
        let again = rig
            .outbox
            .reply_with_media(
                &e,
                "r1",
                ReplyMode::First,
                &text,
                vec![
                    bytes_part(b"png", "chart.png", false),
                    bytes_part(b"pdf", "report.pdf", false),
                ],
            )
            .await
            .unwrap();
        assert_eq!(again, receipts);
        assert_eq!(rig.stub.calls().len(), 3);

        // A short reply rides entirely in the caption; words are not cut.
        let rig = self::rig(telegram_limits(), all_caps(), &[]);
        let receipts = rig
            .outbox
            .reply_with_media(
                &e,
                "r2",
                ReplyMode::Off,
                "here you go",
                vec![bytes_part(b"ogg", "v.ogg", true)],
            )
            .await
            .unwrap();
        assert_eq!(receipts.len(), 1);
        let calls = rig.stub.calls();
        assert_eq!(calls[0].verb, "voice");
        assert_eq!(calls[0].caption.as_deref(), Some("here you go"));
        let words = format!("{} tail", "word ".repeat(250));
        let rig = self::rig(telegram_limits(), all_caps(), &[]);
        rig.outbox
            .reply_with_media(
                &e,
                "r3",
                ReplyMode::Off,
                &words,
                vec![bytes_part(b"p", "p.png", false)],
            )
            .await
            .unwrap();
        let calls = rig.stub.calls();
        let caption = calls[0].caption.clone().unwrap();
        assert!(caption.ends_with("word"), "{caption:?}");
        assert_eq!(format!("{caption} {}", calls[1].text), words.trim_end());
    }

    #[tokio::test]
    async fn delivery_media_reply_refusals_and_failures() {
        let e = event(None);
        // Only verified bytes are delivered: a path or URL part is
        // refused before anything is reserved or sent.
        for source in [
            MediaSource::FilePath("/etc/passwd".to_owned()),
            MediaSource::Url("https://example.com/x.png".to_owned()),
        ] {
            let rig = rig(telegram_limits(), all_caps(), &[]);
            let part = Part::Media(
                MediaMessage {
                    chat_id: String::new(),
                    source,
                    caption: None,
                    file_name: None,
                    reply_to: None,
                },
                false,
            );
            let err = rig
                .outbox
                .reply_with_media(&e, "f1", ReplyMode::Off, "hi", vec![part])
                .await
                .unwrap_err();
            assert!(
                !err.contains("/etc/passwd") && !err.contains("example.com"),
                "{err}"
            );
            assert!(rig.stub.calls().is_empty());
            assert_eq!(state_of(&rig, "f1:media:0"), None);
        }
        let rig = rig(telegram_limits(), all_caps(), &[]);
        let err = rig
            .outbox
            .reply_with_media(&e, "f2", ReplyMode::Off, "hi", vec![Part::Text("x".into())])
            .await
            .unwrap_err();
        assert!(err.contains("media"), "{err}");
        assert!(rig.stub.calls().is_empty());

        // The first failed part stops the reply: the text is not sent
        // and the reply is not complete.
        let rig = rig_failing();
        let err = rig
            .outbox
            .reply_with_media(
                &e,
                "f3",
                ReplyMode::Off,
                "caption",
                vec![
                    bytes_part(b"a", "a.png", false),
                    bytes_part(b"b", "b.png", false),
                ],
            )
            .await
            .unwrap_err();
        assert!(err.contains("400"), "{err}");
        assert_eq!(rig.stub.calls().len(), 2);
        assert_eq!(state_of(&rig, "f3:media:1").unwrap().0, "failed");
        assert_eq!(state_of(&rig, "f3:final:0"), None);

        // Without media support the attachment is reported, never
        // silently dropped; without voice support audio goes as media.
        let rig = self::rig(telegram_limits(), AdapterCapabilities::text_only(), &[]);
        rig.outbox
            .reply_with_media(
                &e,
                "f4",
                ReplyMode::Off,
                "see file",
                vec![bytes_part(b"a", "a.png", false)],
            )
            .await
            .unwrap();
        let calls = rig.stub.calls();
        assert_eq!(calls.len(), 1);
        assert_eq!(
            calls[0].text,
            format!("see file\n{}", crate::messaging::media::UNAVAILABLE)
        );
        let no_voice = AdapterCapabilities {
            voice_send: false,
            ..all_caps()
        };
        let rig = self::rig(telegram_limits(), no_voice, &[]);
        rig.outbox
            .reply_with_media(
                &e,
                "f5",
                ReplyMode::Off,
                "",
                vec![bytes_part(b"o", "o.ogg", true)],
            )
            .await
            .unwrap();
        assert_eq!(rig.stub.calls()[0].verb, "media");
    }

    fn rig_failing() -> Rig {
        rig(telegram_limits(), all_caps(), &[Step::Ok, Step::Refuse])
    }

    #[tokio::test]
    async fn delivery_unusable_receipt_is_uncertain() {
        let rig = rig(small_limits(None), all_caps(), &[Step::Blank]);
        let route = event(None).route;
        let err = rig
            .outbox
            .send(PLATFORM, &route, "b1", None, Part::Text("hi".into()))
            .await
            .unwrap_err();
        assert!(err.contains("unusable receipt"), "{err}");
        assert_eq!(state_of(&rig, "b1"), Some(("uncertain".to_owned(), None)));
        let err = rig
            .outbox
            .send(PLATFORM, &route, "b1", None, Part::Text("hi".into()))
            .await
            .unwrap_err();
        assert!(err.contains("uncertain"), "{err}");
        assert_eq!(rig.stub.calls().len(), 1);
    }

    #[tokio::test]
    async fn delivery_timeout_is_uncertain() {
        let rig = rig(small_limits(None), all_caps(), &[Step::Hang]);
        let route = event(None).route;
        let err = rig
            .outbox
            .deliver(
                &InMemoryLedger::new(),
                Duration::from_millis(50),
                PLATFORM,
                &route,
                "h1",
                None,
                Part::Text("hi".into()),
            )
            .await
            .unwrap_err();
        assert!(err.contains("timed out"), "{err}");
        assert_eq!(state_of(&rig, "h1"), Some(("uncertain".to_owned(), None)));

        let err = rig
            .outbox
            .send(PLATFORM, &route, "h1", None, Part::Text("hi".into()))
            .await
            .unwrap_err();
        assert!(err.contains("uncertain"), "{err}");
        assert_eq!(rig.stub.calls().len(), 1);
    }

    #[test]
    fn delivery_error_classification() {
        let platform = |message: &str| {
            settle_state(&SendLedgerError::Adapter(AdapterError::Platform {
                platform: PLATFORM.to_owned(),
                message: message.to_owned(),
            }))
        };
        assert_eq!(
            platform("HTTP 400: Bad Request: message is too long"),
            "failed"
        );
        assert_eq!(platform("HTTP 403: Forbidden: bot was blocked"), "failed");
        assert_eq!(
            platform("transport error calling sendMessage: timeout"),
            "uncertain"
        );
        assert_eq!(platform("reading sendMessage response failed"), "uncertain");
        assert_eq!(platform("provider call timed out"), "uncertain");
        assert_eq!(
            settle_state(&SendLedgerError::Adapter(AdapterError::Malformed {
                platform: PLATFORM.to_owned(),
                detail: "x".to_owned(),
            })),
            "uncertain"
        );
        assert_eq!(
            settle_state(&SendLedgerError::Adapter(AdapterError::unsupported(
                PLATFORM,
                "edit_message"
            ))),
            "failed"
        );
        assert_eq!(
            settle_state(&SendLedgerError::Adapter(AdapterError::Unavailable(
                "stopped".to_owned()
            ))),
            "failed"
        );
        assert!(receipt_is_storable("42"));
        assert!(!receipt_is_storable("  "));
        assert!(!receipt_is_storable("a\nb"));
        assert!(!receipt_is_storable(&"x".repeat(MAX_RECEIPT_BYTES + 1)));
    }
}
