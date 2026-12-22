//! Acknowledged inbox: the items the polling task and webhook ingress
//! queue for the consumer, and the single outstanding acknowledgment
//! that ties a delivered event to its settlement.
//!
//! The producer (poller or webhook handler) attaches a oneshot sender
//! to each rich event and waits on the receiver. The consumer's
//! `next_event` installs that sender in one synchronous slot the
//! moment the item leaves the channel — no `.await` in between, so a
//! cancelled poll can never strand an acknowledgment — and `settled`
//! signals exactly the sender whose event id matches.
//!
//! The slot holds one acknowledgment, never a map: two deliveries of
//! the same update id (a provider retry) are accepted one after the
//! other, and a later install can never silently replace a waiting
//! sender. Installing over an unsettled acknowledgment resolves the
//! older one as *not accepted*, so its producer retries instead of
//! losing the reply.

use std::sync::{Arc, Mutex, MutexGuard};

use hermes_gateway::Event;
use tokio::sync::oneshot;

/// One queued inbound event and, for acknowledged ingress, the
/// sender its producer is waiting on.
#[derive(Debug)]
pub(crate) struct InboxItem {
    /// The normalised inbound event.
    pub(crate) event: Event,
    /// Settlement channel; `None` for legacy, unacknowledged ingress.
    pub(crate) ack: Option<oneshot::Sender<bool>>,
}

/// Addressing identity used to parse rich events: the bot's decimal
/// user id, its handle, whether groups require a mention, and the
/// chats that are free of that requirement. Absent until ingress is
/// started; rich ingress fails closed without it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Identity {
    pub(crate) bot_id: String,
    pub(crate) username: String,
    pub(crate) require_mention: bool,
    pub(crate) free: Vec<String>,
}

/// The acknowledgment of the one event the consumer holds.
#[derive(Debug)]
struct Pending {
    event_id: String,
    ack: oneshot::Sender<bool>,
}

/// Single outstanding acknowledgment, behind a synchronous mutex so
/// installation and settlement never await.
#[derive(Debug, Default)]
pub(crate) struct AckSlot {
    pending: Mutex<Option<Pending>>,
}

impl AckSlot {
    /// The slot holds plain data with no invariant a panicking holder
    /// could break, so a poisoned lock is recovered, not propagated.
    fn lock(&self) -> MutexGuard<'_, Option<Pending>> {
        self.pending
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Accept a received item for the rich consumer: install its
    /// acknowledgment as the outstanding one and hand back the event.
    /// An older unsettled acknowledgment is resolved as rejected so
    /// its producer redelivers rather than waiting on a lost reply.
    pub(crate) fn install(&self, item: InboxItem) -> Event {
        let InboxItem { event, ack } = item;
        let previous = {
            let mut slot = self.lock();
            let next = ack.map(|ack| Pending {
                event_id: event.event_id.clone(),
                ack,
            });
            std::mem::replace(&mut *slot, next)
        };
        if let Some(stale) = previous {
            // The producer may have given up already (timeout or
            // fence); a closed receiver needs no reply.
            let _ = stale.ack.send(false);
        }
        event
    }

    /// Signal the outstanding acknowledgment when it belongs to
    /// `event_id`. Returns whether a matching acknowledgment was
    /// found; a mismatched id leaves the slot untouched.
    pub(crate) fn settle(&self, event_id: &str, accepted: bool) -> bool {
        let taken = {
            let mut slot = self.lock();
            match slot.as_ref() {
                Some(pending) if pending.event_id == event_id => slot.take(),
                _ => None,
            }
        };
        match taken {
            Some(pending) => {
                // A producer that timed out or was fenced dropped its
                // receiver; the settlement then has no one to inform.
                let _ = pending.ack.send(accepted);
                true
            }
            None => false,
        }
    }

    /// Reject whatever acknowledgment is outstanding (shutdown).
    pub(crate) fn cancel(&self) {
        let taken = self.lock().take();
        if let Some(pending) = taken {
            let _ = pending.ack.send(false);
        }
    }
}

/// Legacy receive: settle an item's acknowledgment immediately as
/// accepted and return the event. Legacy consumers have no settlement
/// step, so holding the producer would deadlock it.
pub(crate) fn accept_immediately(item: InboxItem) -> Event {
    if let Some(ack) = item.ack {
        let _ = ack.send(true);
    }
    item.event
}

/// Snapshot of the identity at the moment a batch or update is
/// parsed, so a concurrent reconfiguration never splits one parse.
pub(crate) type IdentitySnapshot = Option<Arc<Identity>>;

#[cfg(test)]
mod tests {
    use hermes_gateway::InboundMessage;

    use super::*;

    fn event(id: &str) -> Event {
        let mut event = Event::legacy(InboundMessage {
            platform: "telegram".to_owned(),
            chat_id: "1".to_owned(),
            user_id: "1".to_owned(),
            text: String::new(),
            message_id: None,
            timestamp: 0.0,
        });
        event.event_id = id.to_owned();
        event
    }

    fn acked(id: &str) -> (InboxItem, oneshot::Receiver<bool>) {
        let (tx, rx) = oneshot::channel();
        (
            InboxItem {
                event: event(id),
                ack: Some(tx),
            },
            rx,
        )
    }

    #[test]
    fn settle_signals_only_the_matching_id() {
        let slot = AckSlot::default();
        let (item, mut rx) = acked("5");
        assert_eq!(slot.install(item).event_id, "5");
        assert!(!slot.settle("6", true), "mismatched id must not settle");
        assert!(rx.try_recv().is_err(), "still pending");
        assert!(slot.settle("5", true));
        assert_eq!(rx.try_recv(), Ok(true));
        assert!(!slot.settle("5", true), "settled exactly once");
    }

    #[test]
    fn same_id_retries_settle_sequentially_without_losing_a_reply() {
        let slot = AckSlot::default();
        let (first, mut first_rx) = acked("7");
        let (second, mut second_rx) = acked("7");
        slot.install(first);
        assert!(slot.settle("7", false));
        assert_eq!(first_rx.try_recv(), Ok(false));
        slot.install(second);
        assert!(slot.settle("7", true));
        assert_eq!(second_rx.try_recv(), Ok(true));
    }

    #[test]
    fn install_over_unsettled_rejects_the_older_ack() {
        let slot = AckSlot::default();
        let (first, mut first_rx) = acked("1");
        let (second, mut second_rx) = acked("1");
        slot.install(first);
        slot.install(second);
        assert_eq!(first_rx.try_recv(), Ok(false), "older reply not lost");
        assert!(second_rx.try_recv().is_err());
        assert!(slot.settle("1", true));
        assert_eq!(second_rx.try_recv(), Ok(true));
    }

    #[test]
    fn cancel_rejects_outstanding_and_legacy_accepts_immediately() {
        let slot = AckSlot::default();
        let (item, mut rx) = acked("3");
        slot.install(item);
        slot.cancel();
        assert_eq!(rx.try_recv(), Ok(false));
        let (item, mut rx) = acked("4");
        assert_eq!(accept_immediately(item).event_id, "4");
        assert_eq!(rx.try_recv(), Ok(true));
    }
}
