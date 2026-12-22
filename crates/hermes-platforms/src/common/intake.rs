//! Acknowledged webhook intake (plan 03 P03-01b).
//!
//! A callback adapter submits one verified batch, and the HTTP caller
//! may only answer 2xx once Plan 01 has durably admitted every event
//! in it. [`WebhookIntake`] carries that contract: a bounded channel
//! of `(Event, oneshot)` pairs plus the in-flight settlement map.
//! The supervisor dequeues with [`WebhookIntake::next`], which
//! installs the exact event id and its sender before returning the
//! event, and later calls [`WebhookIntake::settled`] matched on that
//! id. Plan 01 guarantees one outstanding admission per adapter.
//!
//! Settlement outcomes: every acknowledgment `true` admits the batch;
//! a `false`, a dropped sender, or the single [`SETTLE_TIMEOUT`]
//! covering all acks returns [`IntakeError::Retry`]. A timeout can
//! precede the durable commit, so the retry duty stays with the same
//! stable event ids and the core mailbox dedups any event it already
//! admitted. This module never dedups and never evicts: the legacy
//! [`super::Inbox`] keeps its own push/pop semantics untouched.
//!
//! [`WebhookIntake::close`] is the quiesce hook an adapter calls from
//! its `quiesce`: it refuses new batches, wakes a pending read (the
//! channel drains queued events first, then yields `None`), and
//! drops every installed settlement sender so a pending submit
//! resolves as [`IntakeError::Retry`] at once instead of waiting out
//! the timeout. Queued-but-not-yet-dequeued batches still resolve
//! through settlement or the timeout.

use hermes_gateway::messaging::Event;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::sync::Mutex;
use std::time::Duration;
use tokio::sync::{Mutex as AsyncMutex, mpsc, oneshot};

/// One wall-clock budget covering every acknowledgment of a batch.
pub const SETTLE_TIMEOUT: Duration = Duration::from_secs(10);

/// Why a submitted batch was not acknowledged as durably admitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntakeError {
    /// The bounded channel could not fit the whole batch. Nothing
    /// from the batch was enqueued.
    Full,
    /// The intake is closed (quiesced). Nothing was enqueued.
    Closed,
    /// Settlement was refused or dropped, or [`SETTLE_TIMEOUT`]
    /// elapsed. The provider must retry with the same stable event
    /// ids; the core mailbox discards any event it already admitted.
    Retry,
}

impl IntakeError {
    /// HTTP status for an unacknowledged batch: providers retry on
    /// any non-2xx response, so every refusal is a 503.
    pub fn http_status(self) -> u16 {
        503
    }

    /// Short stable tag for provider-shaped error bodies.
    pub fn reason(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Closed => "closed",
            Self::Retry => "retry",
        }
    }
}

/// Acknowledgment sender handed to the supervisor beside each event.
type AckSender = oneshot::Sender<bool>;
/// One queued admission: the event plus its settlement sender.
type QueuedEvent = (Event, AckSender);

struct IntakeState {
    /// Sender half; taken (dropped) by [`WebhookIntake::close`].
    tx: Option<mpsc::Sender<QueuedEvent>>,
    closed: bool,
    /// Installed settlements by exact event id, awaiting
    /// [`WebhookIntake::settled`]. A vec per id so a batch carrying
    /// the same stable id twice still settles every sender once.
    pending: HashMap<String, Vec<AckSender>>,
}

/// Bounded acknowledged intake for one callback adapter. The
/// concrete adapter delegates its Plan 01 `next_event` to
/// [`WebhookIntake::next`], `settled` to [`WebhookIntake::settled`],
/// and `quiesce` to [`WebhookIntake::close`].
pub struct WebhookIntake {
    state: Mutex<IntakeState>,
    /// One receiver behind a Tokio mutex: the supervisor polls each
    /// adapter serially, so exactly one read is ever in flight.
    rx: AsyncMutex<mpsc::Receiver<QueuedEvent>>,
}

impl WebhookIntake {
    /// Intake holding at most `capacity` unadmitted events. A
    /// capacity of zero is clamped to one, like [`super::Inbox::new`].
    pub fn new(capacity: usize) -> Self {
        let (tx, rx) = mpsc::channel(capacity.max(1));
        Self {
            state: Mutex::new(IntakeState {
                tx: Some(tx),
                closed: false,
                pending: HashMap::new(),
            }),
            rx: AsyncMutex::new(rx),
        }
    }

    /// Enqueue the whole batch atomically, then wait for every
    /// acknowledgment under the single [`SETTLE_TIMEOUT`] deadline.
    /// An empty batch succeeds at once. When the batch cannot fit,
    /// [`IntakeError::Full`] is returned and nothing was enqueued.
    pub async fn submit(&self, events: Vec<Event>) -> Result<(), IntakeError> {
        if events.is_empty() {
            return Ok(());
        }
        let mut acks = Vec::with_capacity(events.len());
        {
            // The reserve and the sends are one synchronous critical
            // section: `try_reserve_many` either takes every slot or
            // none, and `Permit::send` cannot fail, so the batch is
            // never partially enqueued. No lock is held across await.
            let state = self.state.lock().expect("intake lock");
            if state.closed {
                return Err(IntakeError::Closed);
            }
            let Some(tx) = state.tx.as_ref() else {
                return Err(IntakeError::Closed);
            };
            let permits = match tx.try_reserve_many(events.len()) {
                Ok(permits) => permits,
                Err(mpsc::error::TrySendError::Full(())) => return Err(IntakeError::Full),
                Err(mpsc::error::TrySendError::Closed(())) => {
                    return Err(IntakeError::Closed);
                }
            };
            for (permit, event) in permits.zip(events) {
                let (ack_tx, ack_rx) = oneshot::channel();
                acks.push(ack_rx);
                permit.send((event, ack_tx));
            }
        }
        let deadline = tokio::time::Instant::now() + SETTLE_TIMEOUT;
        for ack in acks {
            match tokio::time::timeout_at(deadline, ack).await {
                Ok(Ok(true)) => {}
                Ok(Ok(false)) | Ok(Err(_)) | Err(_) => {
                    return Err(IntakeError::Retry);
                }
            }
        }
        Ok(())
    }

    /// Dequeue the oldest admitted event, installing its exact id
    /// and settlement sender under the synchronous lock before
    /// returning it, so a [`WebhookIntake::settled`] for that id can
    /// never arrive before its sender exists. Returns `None` once
    /// the intake is closed and drained.
    pub async fn next(&self) -> Option<Event> {
        let mut rx = self.rx.lock().await;
        let (event, ack_tx) = rx.recv().await?;
        let id = event.event_id.clone();
        {
            let mut state = self.state.lock().expect("intake lock");
            state.pending.entry(id).or_default().push(ack_tx);
        }
        Some(event)
    }

    /// Complete the installed settlement for `id`, if any. Unknown
    /// or already-settled ids are ignored: a settlement landing
    /// after its submitter timed out is still matched here, and the
    /// durable admission behind it stands.
    pub fn settled(&self, id: &str, accepted: bool) {
        let senders = {
            let mut state = self.state.lock().expect("intake lock");
            state.pending.remove(id).unwrap_or_default()
        };
        for sender in senders {
            let _ = sender.send(accepted);
        }
    }

    /// Quiesce hook: refuse new batches, drop the sender so pending
    /// reads wake after the queue drains, and drop every installed
    /// settlement sender so pending writes wake as
    /// [`IntakeError::Retry`]. Idempotent.
    pub fn close(&self) {
        let pending = {
            let mut state = self.state.lock().expect("intake lock");
            if state.closed {
                return;
            }
            state.closed = true;
            state.tx = None;
            std::mem::take(&mut state.pending)
        };
        drop(pending);
    }
}

/// Stable event id for a provider without a native id (plan 03
/// P03-01b "If"): SHA-256 of the authenticated raw event bytes plus
/// the batch index, hex-encoded. The length prefix keeps the split
/// between bytes and index unambiguous. Never derived from the
/// current time, so a provider retry of the same delivery derives
/// the same id and the core mailbox can dedup it.
pub fn stable_event_id(raw_authenticated_bytes: &[u8], batch_index: u64) -> String {
    let mut hasher = Sha256::new();
    hasher.update((raw_authenticated_bytes.len() as u64).to_be_bytes());
    hasher.update(raw_authenticated_bytes);
    hasher.update(batch_index.to_be_bytes());
    let digest = hasher.finalize();
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in digest.iter() {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

/// Provider-native transient metadata beside an admitted event —
/// for example a single-use reply token — correlated by the
/// provider-native id. The callback path inserts a value only
/// after authentication succeeds ([`admit_batch`] is that seam);
/// the outbound path [`TransientMetadata::take`]s it beside the
/// event when sending. Values are single-use: whichever path
/// consumes or discards first wins, and a second take finds none.
pub struct TransientMetadata {
    entries: Mutex<HashMap<String, Vec<u8>>>,
}

impl TransientMetadata {
    /// Empty store.
    pub fn new() -> Self {
        Self {
            entries: Mutex::new(HashMap::new()),
        }
    }

    /// Stash `value` beside the event with native id `native_id`,
    /// replacing any previous value for that id.
    pub fn insert(&self, native_id: &str, value: Vec<u8>) {
        self.entries
            .lock()
            .expect("metadata lock")
            .insert(native_id.to_owned(), value);
    }

    /// Remove and return the value for `native_id`, if present.
    pub fn take(&self, native_id: &str) -> Option<Vec<u8>> {
        self.entries
            .lock()
            .expect("metadata lock")
            .remove(native_id)
    }

    /// Drop the value for `native_id`, if present. Used when intake
    /// rejects or expires a batch so no token outlives its event.
    pub fn discard(&self, native_id: &str) {
        let _ = self
            .entries
            .lock()
            .expect("metadata lock")
            .remove(native_id);
    }

    /// Whether the store currently holds nothing.
    pub fn is_empty(&self) -> bool {
        self.entries.lock().expect("metadata lock").is_empty()
    }
}

impl Default for TransientMetadata {
    fn default() -> Self {
        Self::new()
    }
}

/// One authenticated, parsed event plus its provider-native
/// transient metadata, correlated by `native_id`. Built by a
/// callback only after authentication and parsing succeed; the
/// legacy parse/ingest API stays on the adapter for its existing
/// callers, and this is the live-path seam beside it.
pub struct VerifiedEvent {
    /// Normalised event to submit to the intake.
    pub event: Event,
    /// Provider-native id correlating the transient metadata.
    pub native_id: String,
    /// Single-use provider metadata (for example a reply token),
    /// when the provider issued one with this event.
    pub transient: Option<Vec<u8>>,
}

/// Submit one verified callback batch through `intake`, stashing
/// each event's transient metadata beside it first. On any refusal
/// — full, closed, refused/dropped settlement, or timeout — the
/// batch's metadata is discarded so nothing outlives an unadmitted
/// event. On success the metadata stays keyed by native id until
/// the outbound path takes it.
pub async fn admit_batch(
    intake: &WebhookIntake,
    metadata: &TransientMetadata,
    batch: Vec<VerifiedEvent>,
) -> Result<(), IntakeError> {
    let mut events = Vec::with_capacity(batch.len());
    let mut native_ids = Vec::with_capacity(batch.len());
    for verified in batch {
        if let Some(value) = verified.transient {
            metadata.insert(&verified.native_id, value);
        }
        native_ids.push(verified.native_id);
        events.push(verified.event);
    }
    match intake.submit(events).await {
        Ok(()) => Ok(()),
        Err(error) => {
            for native_id in &native_ids {
                metadata.discard(native_id);
            }
            Err(error)
        }
    }
}

/// Provider-shaped body for an unacknowledged batch. Each concrete
/// callback implements this with its provider's error shape and
/// hands it to [`unavailable_response`]; this module invents no
/// provider body.
pub trait IntakeBodyShape {
    /// Render the response body for `error`.
    fn unavailable_body(&self, error: IntakeError) -> String;
}

/// Translate an intake refusal to its HTTP form: status
/// [`IntakeError::http_status`] (always 503, so the provider
/// retries) and the provider-shaped body from `shape`.
pub fn unavailable_response<S: IntakeBodyShape>(error: IntakeError, shape: &S) -> (u16, String) {
    (error.http_status(), shape.unavailable_body(error))
}

#[cfg(test)]
mod tests {
    use super::*;
    use hermes_gateway::{InboundMessage, messaging::Event};
    use std::sync::Arc;
    use std::time::Duration;

    fn test_event(id: &str, text: &str) -> Event {
        let mut event = Event::legacy(InboundMessage {
            platform: "demo".to_owned(),
            chat_id: "chat-1".to_owned(),
            user_id: "user-1".to_owned(),
            text: text.to_owned(),
            message_id: Some(id.to_owned()),
            timestamp: 1.0,
        });
        event.event_id = id.to_owned();
        event
    }

    #[tokio::test]
    async fn batch_stays_pending_until_settled() {
        let intake = Arc::new(WebhookIntake::new(4));
        let submitter = Arc::clone(&intake);
        let pending = tokio::spawn(async move {
            submitter
                .submit(vec![test_event("e1", "one"), test_event("e2", "two")])
                .await
        });

        let first = intake.next().await.expect("first event");
        assert_eq!(first.event_id, "e1", "events dequeue in batch order");
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(!pending.is_finished(), "no ack yet: batch stays pending");

        intake.settled("e1", true);
        let second = intake.next().await.expect("second event");
        assert_eq!(second.event_id, "e2", "events dequeue in batch order");
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(
            !pending.is_finished(),
            "2xx eligibility only after BOTH acks"
        );

        intake.settled("e2", true);
        let result = tokio::time::timeout(Duration::from_secs(5), pending)
            .await
            .expect("submit settles after both acks")
            .expect("submitter joins");
        assert_eq!(result, Ok(()));

        // A false settlement returns Retry so the provider redelivers.
        let intake2 = Arc::new(WebhookIntake::new(2));
        let submitter2 = Arc::clone(&intake2);
        let rejected =
            tokio::spawn(async move { submitter2.submit(vec![test_event("e3", "three")]).await });
        let event = intake2.next().await.expect("event");
        assert_eq!(event.event_id, "e3");
        intake2.settled("e3", false);
        let result2 = tokio::time::timeout(Duration::from_secs(5), rejected)
            .await
            .expect("submit settles after rejection")
            .expect("submitter joins");
        assert_eq!(result2, Err(IntakeError::Retry));
    }

    #[tokio::test]
    async fn full_batch_never_partially_enqueues() {
        let intake = Arc::new(WebhookIntake::new(2));
        let submitter = Arc::clone(&intake);
        let first =
            tokio::spawn(async move { submitter.submit(vec![test_event("a", "first")]).await });
        // Let the one-event batch land: exactly one slot remains.
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(!first.is_finished(), "first batch waits for its ack");

        // Two events cannot fit in the one remaining slot: the whole
        // batch is refused and neither event is enqueued.
        let refused = tokio::time::timeout(
            Duration::from_secs(5),
            intake.submit(vec![test_event("b", "second"), test_event("c", "third")]),
        )
        .await
        .expect("full batch is refused at once, not after a timeout");
        assert_eq!(refused, Err(IntakeError::Full));

        let head = intake.next().await.expect("queued event");
        assert_eq!(head.event_id, "a");
        intake.settled("a", true);
        assert_eq!(
            first.await.expect("first submitter joins"),
            Ok(()),
            "the admitted batch still settles normally"
        );

        // Draining after close proves b and c were never enqueued.
        intake.close();
        assert!(
            intake.next().await.is_none(),
            "refused batch left nothing partial behind"
        );
    }

    #[tokio::test]
    async fn timed_out_sender_does_not_lose_durable_ack() {
        let intake = Arc::new(WebhookIntake::new(4));
        let submitter = Arc::clone(&intake);
        let start = std::time::Instant::now();
        let pending_submit =
            tokio::spawn(async move { submitter.submit(vec![test_event("wamid.1", "hi")]).await });

        let admitted = intake.next().await.expect("event reaches supervisor");
        assert_eq!(admitted.event_id, "wamid.1");

        // The HTTP caller gives up after the single 10 s batch timeout,
        // with no settlement arriving. This is the one slow test in
        // the module: the deadline is real.
        let timed_out = tokio::time::timeout(Duration::from_secs(20), pending_submit)
            .await
            .expect("submitter resolves on the batch deadline, not forever")
            .expect("submitter joins");
        assert_eq!(
            timed_out,
            Err(IntakeError::Retry),
            "settlement timeout asks the provider to retry"
        );
        assert!(
            start.elapsed() >= SETTLE_TIMEOUT,
            "the refusal came from the 10 s deadline, not an early drop"
        );

        // The core durably admits the event after the HTTP timeout.
        // Settlement still matches by id and must not panic even though
        // the original submitter is gone.
        intake.settled("wamid.1", true);

        // The provider retries the same delivery. The same stable id is
        // delivered again so the core mailbox can dedup it instead of
        // running a second turn.
        let retry_submitter = Arc::clone(&intake);
        let retry_pending = tokio::spawn(async move {
            retry_submitter
                .submit(vec![test_event("wamid.1", "hi")])
                .await
        });
        let redelivered = intake.next().await.expect("retry redelivers");
        assert_eq!(redelivered.event_id, "wamid.1");
        intake.settled("wamid.1", true);
        assert_eq!(retry_pending.await.expect("retry joins"), Ok(()));
    }

    #[tokio::test]
    async fn empty_batch_and_close_wake_pending_work() {
        let intake = Arc::new(WebhookIntake::new(2));
        assert_eq!(
            intake.submit(vec![]).await,
            Ok(()),
            "empty batch succeeds at once"
        );

        let reading = Arc::clone(&intake);
        let read = tokio::spawn(async move { reading.next().await });
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(!read.is_finished(), "next waits on an empty open intake");
        intake.close();
        assert!(
            read.await.expect("reader joins").is_none(),
            "close wakes a pending read"
        );
        assert_eq!(
            intake.submit(vec![test_event("late", "x")]).await,
            Err(IntakeError::Closed),
            "submit after close is refused"
        );

        // An installed, still-unsettled admission wakes as Retry on close.
        let intake2 = Arc::new(WebhookIntake::new(2));
        let submitter = Arc::clone(&intake2);
        let pending_write =
            tokio::spawn(async move { submitter.submit(vec![test_event("w1", "x")]).await });
        let event = intake2.next().await.expect("event");
        assert_eq!(event.event_id, "w1");
        intake2.close();
        assert_eq!(
            pending_write.await.expect("writer joins"),
            Err(IntakeError::Retry),
            "close wakes a pending write as a dropped acknowledgment"
        );
    }

    #[test]
    fn stable_ids_are_deterministic_and_indexed() {
        let raw = br#"{"events":[{"id":"x"}]}"#;
        let first = stable_event_id(raw, 0);
        assert_eq!(first, stable_event_id(raw, 0), "same bytes: same id");
        assert_eq!(first.len(), 64, "full SHA-256 hex digest");
        assert!(
            first.bytes().all(|b| b.is_ascii_hexdigit()),
            "lowercase hex digest"
        );
        assert_ne!(first, stable_event_id(raw, 1), "batch index matters");
        assert_ne!(
            first,
            stable_event_id(b"other bytes", 0),
            "authenticated bytes matter"
        );
    }

    #[tokio::test]
    async fn transient_metadata_is_discarded_when_intake_rejects() {
        let intake = Arc::new(WebhookIntake::new(1));
        let metadata = Arc::new(TransientMetadata::new());

        // Occupy the single slot with an unrelated pending batch.
        let submitter = Arc::clone(&intake);
        let filler =
            tokio::spawn(async move { submitter.submit(vec![test_event("filler", "x")]).await });
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(!filler.is_finished());

        // The verified batch cannot fit: its transient metadata must be
        // cleaned up, never left beside an event that was not admitted.
        let refused = admit_batch(
            &intake,
            &metadata,
            vec![VerifiedEvent {
                event: test_event("n1", "hi"),
                native_id: "n1".to_owned(),
                transient: Some(b"reply-token".to_vec()),
            }],
        )
        .await;
        assert_eq!(refused, Err(IntakeError::Full));
        assert!(
            metadata.take("n1").is_none(),
            "rejected intake discards transient metadata"
        );

        let head = intake.next().await.expect("filler event");
        assert_eq!(head.event_id, "filler");
        intake.settled("filler", true);
        assert_eq!(filler.await.expect("filler joins"), Ok(()));

        // An admitted batch keeps its metadata beside the event, once.
        let admitted = Arc::clone(&intake);
        let admitted_metadata = Arc::clone(&metadata);
        let pending = tokio::spawn(async move {
            admit_batch(
                &admitted,
                &admitted_metadata,
                vec![VerifiedEvent {
                    event: test_event("n2", "hello"),
                    native_id: "n2".to_owned(),
                    transient: Some(b"reply-token-2".to_vec()),
                }],
            )
            .await
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        let event = intake.next().await.expect("admitted event");
        assert_eq!(event.event_id, "n2");
        intake.settled("n2", true);
        assert_eq!(pending.await.expect("admit joins"), Ok(()));
        assert_eq!(
            metadata.take("n2").expect("metadata kept beside event"),
            b"reply-token-2".to_vec()
        );
        assert!(metadata.take("n2").is_none(), "metadata is single-use");
    }

    #[test]
    fn unavailable_response_uses_provider_shape() {
        struct Shape;
        impl IntakeBodyShape for Shape {
            fn unavailable_body(&self, error: IntakeError) -> String {
                format!("provider says no: {}", error.reason())
            }
        }
        let (status, body) = unavailable_response(IntakeError::Full, &Shape);
        assert_eq!(status, 503);
        assert_eq!(body, "provider says no: full");
        assert_eq!(IntakeError::Closed.http_status(), 503);
        assert_eq!(IntakeError::Retry.http_status(), 503);
    }
}
