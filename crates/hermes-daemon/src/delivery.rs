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
        Self { registry, mailbox }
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
    /// without media support every text part is sent. Obligation `i` is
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
        let quoted = event.msg.message_id.as_deref().filter(|m| !m.is_empty());
        let anchor_for = |index: usize| -> Option<String> {
            match mode {
                ReplyMode::First if index == 0 => quoted.map(str::to_owned),
                ReplyMode::All => quoted.map(str::to_owned),
                ReplyMode::First | ReplyMode::Off => None,
            }
        };

        let over_cap = limits.max_parts.is_some_and(|max| parts.len() > max);
        let units: Vec<Part> = if over_cap && adapter.capabilities().media_send {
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
                self.send(platform, route, &obligation, anchor_for(index), part)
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
        let call = into_call(route, anchor, part);
        refuse_unsupported(&*adapter, platform, &call)?;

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
            match tokio::time::timeout(timeout, provider_call(&*adapter, route, &call)).await {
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

/// The one provider call for `call`.
async fn provider_call(
    adapter: &dyn PlatformAdapter,
    route: &Route,
    call: &Call,
) -> Result<ReceiptId, AdapterError> {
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
