//! Chat messaging: what sits between the platform adapters and a turn.
//!
//! [`ChatHandler`] holds everything the chats of one profile share. Its
//! [`intake`] half judges each event and gives it its place, and its
//! [`worker`] half runs the stored messages of each chat, one turn at a
//! time.

use std::sync::{Arc, Mutex, PoisonError};

use async_trait::async_trait;
use hermes_agent::turn_factory::ProcessEnvSnapshot;
use hermes_agent::turn_factory::speech::ChatSpeech;
use hermes_gateway::{Event, InboundMessage};
use hermes_store::messaging::Mailbox;
use hermes_tools::text_to_speech::{
    MAX_SPEECH_ATTACHMENTS_PER_TURN, MAX_SPEECH_BYTES_PER_TURN, SpeechAttachment, SpeechSink,
};

use crate::commands::OperatorAction;
use crate::delivery::Outbox;
use crate::platforms::{Catalog, isolated_secrets};
use crate::state::RuntimeState;
use crate::supervisor::{InboundHandler, ShutdownReceiver, Work};

pub mod approvals;
pub mod busy;
pub mod intake;
pub mod media;
pub mod stream;
pub mod worker;

/// How many agents of one profile may run at the same time.
pub const ACTIVE_CHATS: usize = 32;

/// State of one admitted event's speech outbox (plan 07 S14a).
struct SpeechOutboxState {
    /// Profile the event was admitted under.
    profile: String,
    /// Platform the event arrived on.
    platform: String,
    /// Chat the event arrived in.
    route_chat: String,
    /// Turn generation the outbox was created for.
    generation: u64,
    /// Attachments accepted so far, in invocation order.
    pending: Vec<SpeechAttachment>,
    /// Sum of pending attachment bytes.
    pending_bytes: usize,
    /// Set once the list has been taken or discarded.
    closed: bool,
}

/// The bounded typed speech outbox of one admitted event (plan 07
/// S14a). The worker creates a new one per admitted event, bound
/// to that event's profile, route, platform, and turn generation;
/// the turn's `text_to_speech` tool exports into it through
/// [`BoundedSpeechOutbox::sink`] alone — never through result
/// text. The list is retained until the worker settles the turn:
/// [`BoundedSpeechOutbox::take`] consumes it exactly once on
/// success (plan 07 S14 delivers what it returns), and
/// [`BoundedSpeechOutbox::discard`] drops it for cancelled or
/// failed turns. Acceptance is all-or-nothing per invocation and
/// bounded by [`MAX_SPEECH_ATTACHMENTS_PER_TURN`] attachments and
/// [`MAX_SPEECH_BYTES_PER_TURN`] pending bytes per turn. There is
/// no socket or process-wide session state: the sink is handed to
/// this turn's registry only.
pub struct BoundedSpeechOutbox {
    state: Arc<Mutex<SpeechOutboxState>>,
}

impl BoundedSpeechOutbox {
    /// A new empty outbox bound to `profile`, `platform`, and
    /// `route_chat` at `generation`.
    pub fn new(
        profile: impl Into<String>,
        platform: impl Into<String>,
        route_chat: impl Into<String>,
        generation: u64,
    ) -> Self {
        Self {
            state: Arc::new(Mutex::new(SpeechOutboxState {
                profile: profile.into(),
                platform: platform.into(),
                route_chat: route_chat.into(),
                generation,
                pending: Vec::new(),
                pending_bytes: 0,
                closed: false,
            })),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, SpeechOutboxState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The arrival platform this outbox is bound to.
    pub fn platform(&self) -> String {
        self.lock().platform.clone()
    }

    /// The `(profile, platform, route chat, generation)` binding
    /// this outbox was created for, so a consumer can verify the
    /// pending list belongs to the event it is about to deliver
    /// for.
    pub fn binding(&self) -> (String, String, String, u64) {
        let state = self.lock();
        (
            state.profile.clone(),
            state.platform.clone(),
            state.route_chat.clone(),
            state.generation,
        )
    }

    /// The [`ChatSpeech`] handed to this turn's `ChatTurn`: the
    /// bound arrival platform and this outbox's sink.
    pub fn chat_speech(&self) -> ChatSpeech {
        ChatSpeech {
            platform: self.platform(),
            sink: self.sink(),
        }
    }

    /// The sink bound into this turn's `text_to_speech`. A batch
    /// is accepted whole or refused whole: refusal (closed outbox
    /// or a breached per-turn bound) rejects the invoking tool
    /// call, which reverts only its own just-created artifacts.
    pub fn sink(&self) -> SpeechSink {
        let state = Arc::clone(&self.state);
        Arc::new(move |items: Vec<SpeechAttachment>| {
            let mut state = state.lock().unwrap_or_else(PoisonError::into_inner);
            if state.closed {
                return Err("speech outbox for this turn is closed".to_owned());
            }
            let mut batch_bytes: usize = 0;
            for item in &items {
                batch_bytes = batch_bytes.checked_add(item.bytes.len()).ok_or_else(|| {
                    "speech attachments exceed the per-turn outbox limits".to_owned()
                })?;
            }
            let over_limit = state
                .pending
                .len()
                .checked_add(items.len())
                .is_none_or(|total| total > MAX_SPEECH_ATTACHMENTS_PER_TURN)
                || state
                    .pending_bytes
                    .checked_add(batch_bytes)
                    .is_none_or(|total| total > MAX_SPEECH_BYTES_PER_TURN);
            if over_limit {
                return Err("speech attachments exceed the per-turn outbox limits".to_owned());
            }
            state.pending_bytes += batch_bytes;
            state.pending.extend(items);
            Ok(())
        })
    }

    /// Consume the pending list once and close the outbox: a
    /// second take returns nothing, and the sink refuses further
    /// batches.
    pub fn take(&self) -> Vec<SpeechAttachment> {
        let mut state = self.lock();
        state.closed = true;
        state.pending_bytes = 0;
        std::mem::take(&mut state.pending)
    }

    /// Drop the pending list and close the outbox (cancelled or
    /// failed turns).
    pub fn discard(&self) {
        let mut state = self.lock();
        state.closed = true;
        state.pending_bytes = 0;
        state.pending.clear();
    }
}

/// The chats of one profile. One coordinator owns all these handles; every
/// chat of the profile works on the same ones, and so does every clone.
#[derive(Clone)]
pub struct ChatHandler {
    /// The profile and its enabled platforms.
    pub catalog: Arc<Catalog>,
    /// The process environment as it was at startup.
    pub env: Arc<ProcessEnvSnapshot>,
    /// Shared daemon state.
    pub state: Arc<RuntimeState>,
    /// The profile's durable routes, settings and waiting messages.
    pub mailbox: Mailbox,
    /// The profile's live chats.
    pub live: Arc<busy::Live>,
    /// Pending tool approvals.
    pub requests: Arc<approvals::Requests>,
    /// Durable delivery over the profile's adapters.
    pub out: Outbox,
    /// Set when the daemon begins to shut down.
    pub shutdown: ShutdownReceiver,
    /// Where a command hands an action to the host.
    pub actions: tokio::sync::mpsc::Sender<OperatorAction>,
    /// How many agents of this profile may run at the same time.
    pub permits: Arc<tokio::sync::Semaphore>,
    /// The profile's `state.db`, open while a turn uses it.
    pub store: Arc<worker::StoreCache>,
}

impl ChatHandler {
    /// The chats of the profile `catalog` was built for, with nothing live
    /// yet. Opens the profile's mailbox; what a previous process left in it
    /// is taken up by [`InboundHandler::recover`].
    pub fn new(
        catalog: Arc<Catalog>,
        env: Arc<ProcessEnvSnapshot>,
        state: Arc<RuntimeState>,
        shutdown: ShutdownReceiver,
        actions: tokio::sync::mpsc::Sender<OperatorAction>,
    ) -> Result<Self, String> {
        let profile = &catalog.profile;
        hermes_home::validate_profile_name(&profile.name)
            .map_err(|_| "the profile of the chats has no valid name".to_owned())?;
        let mailbox = Mailbox::open(&profile.home)
            .map_err(|error| format!("the mailbox of the chats cannot be opened: {error}"))?;
        let grace = busy::followup_grace(&isolated_secrets(profile, &env));
        Ok(Self {
            out: Outbox::new(Arc::clone(&catalog.registry), mailbox.clone()),
            catalog,
            env,
            state,
            mailbox,
            live: Arc::new(busy::Live::new(grace)),
            requests: Arc::new(approvals::Requests::new()),
            shutdown,
            actions,
            permits: Arc::new(tokio::sync::Semaphore::new(ACTIVE_CHATS)),
            store: Arc::default(),
        })
    }
}

#[async_trait]
impl InboundHandler for ChatHandler {
    /// Take in a message that came without an event, and run what it starts
    /// to its end. The clone works on the same live chats.
    async fn handle(&self, msg: InboundMessage) {
        match Arc::new(self.clone()).accept(Event::legacy(msg)).await {
            Ok(Some(work)) => work.await,
            Ok(None) => {}
            Err(reason) => {
                eprintln!("hermes-daemon messaging: a message was not accepted: {reason}");
            }
        }
    }

    async fn accept(self: Arc<Self>, event: Event) -> Result<Option<Work>, &'static str> {
        intake::accept_event(self, event).await
    }

    async fn recover(self: Arc<Self>) -> Vec<Work> {
        intake::recover(self).await
    }

    fn owed(self: Arc<Self>) -> Vec<Work> {
        intake::owed(&self)
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::BoundedSpeechOutbox;
    use hermes_tools::text_to_speech::{
        MAX_SPEECH_ATTACHMENTS_PER_TURN, MAX_SPEECH_BYTES_PER_TURN, SpeechAttachment,
    };

    fn attachment(name: &str, bytes: Vec<u8>) -> SpeechAttachment {
        SpeechAttachment {
            name: name.to_owned(),
            path: PathBuf::from(name),
            bytes,
            voice: false,
        }
    }

    #[test]
    fn speech_outbox_is_bounded_and_consumed_once() {
        let outbox = BoundedSpeechOutbox::new("default", "telegram", "chat-1", 7);
        assert_eq!(
            outbox.binding(),
            (
                "default".to_owned(),
                "telegram".to_owned(),
                "chat-1".to_owned(),
                7
            ),
            "the outbox stays bound to its admitted event"
        );
        let sink = outbox.sink();

        sink(vec![attachment("a.ogg", vec![1, 2, 3])]).expect("first batch accepted");
        let taken = outbox.take();
        assert_eq!(taken.len(), 1);
        assert_eq!(taken[0].name, "a.ogg");
        assert!(outbox.take().is_empty(), "the list is consumed once");
        assert!(
            sink(vec![attachment("b.ogg", vec![4])]).is_err(),
            "a consumed outbox refuses further batches"
        );

        let capped = BoundedSpeechOutbox::new("default", "telegram", "chat-1", 8);
        let capped_sink = capped.sink();
        let batch: Vec<SpeechAttachment> = (0..MAX_SPEECH_ATTACHMENTS_PER_TURN)
            .map(|i| attachment(&format!("part{i}.ogg"), vec![0]))
            .collect();
        capped_sink(batch).expect("a full batch at the cap is accepted");
        assert!(
            capped_sink(vec![attachment("overflow.ogg", vec![0])]).is_err(),
            "one attachment past the per-turn cap is refused whole"
        );
        assert_eq!(
            capped.take().len(),
            MAX_SPEECH_ATTACHMENTS_PER_TURN,
            "the refused batch added nothing"
        );

        let bytes_capped = BoundedSpeechOutbox::new("default", "telegram", "chat-1", 9);
        let bytes_sink = bytes_capped.sink();
        bytes_sink(vec![attachment(
            "full.ogg",
            vec![0; MAX_SPEECH_BYTES_PER_TURN - 1],
        )])
        .expect("bytes just under the cap are accepted");
        assert!(
            bytes_sink(vec![attachment("over.ogg", vec![0, 0])]).is_err(),
            "one byte past the per-turn byte cap is refused whole"
        );
        bytes_capped.discard();
        assert!(
            bytes_sink(vec![attachment("late.ogg", vec![0])]).is_err(),
            "a discarded outbox refuses further batches"
        );
        assert!(bytes_capped.take().is_empty(), "discard drops the list");
    }
}
