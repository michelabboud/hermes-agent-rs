//! Live-child steering: a bounded per-session steer inbox drained by
//! the agent loop between iterations, plus the process-wide child
//! registry the CLI layer reaches to steer/interrupt a running child
//! by session id.
//!
//! Ports the delivery half of Python `agent/interrupt_control.py`
//! `AIAgent.steer()` + `agent/subagents/registry.py`
//! `steer_subagent()`: steer text is queued without interrupting the
//! child, and delivered as its own user-role message after the
//! child's current tool batch finishes — never mid-tool-call. The
//! Python queue is unbounded text parts; this port bounds each
//! session queue at [`STEER_QUEUE_CAPACITY`] and names the overflow
//! ([`SteerError::SteerFull`]) instead of dropping or growing without
//! limit. Empty/whitespace text is refused by name
//! ([`SteerError::EmptyMessage`]), matching upstream `steer()`
//! returning `False` for empty text.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, OnceLock};

use tokio_util::sync::CancellationToken;

/// Maximum queued steer messages per child session. A push beyond
/// this fails with [`SteerError::SteerFull`]; nothing is dropped.
pub const STEER_QUEUE_CAPACITY: usize = 16;

/// Why a steer push was refused. Every refusal is named — a steer is
/// never silently dropped, truncated, or delivered to the wrong child.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SteerError {
    /// The session's queue already holds [`STEER_QUEUE_CAPACITY`]
    /// undelivered messages.
    #[error(
        "steer queue full for child session '{session_id}': {capacity} undelivered messages already queued; message not accepted"
    )]
    SteerFull {
        /// Session whose queue is full.
        session_id: String,
        /// Queue bound that was hit.
        capacity: usize,
    },
    /// No live child is registered under this session id (unknown id,
    /// or the child already finished and unregistered).
    #[error("unknown child session '{session_id}': no live child registered to steer")]
    UnknownChild {
        /// Session id that matched no live child.
        session_id: String,
    },
    /// Empty or whitespace-only steer text (upstream refuses it too).
    #[error("steer message is empty")]
    EmptyMessage,
}

/// Bounded per-session steer queues. One inbox serves many sessions;
/// the agent loop drains its own session's queue at iteration
/// boundaries via [`SteerInbox::drain`].
#[derive(Debug, Default)]
pub struct SteerInbox {
    queues: Mutex<HashMap<String, VecDeque<String>>>,
}

impl SteerInbox {
    /// Empty inbox (no session queues).
    pub fn new() -> Self {
        Self::default()
    }

    /// Queue `msg` for delivery to `session_id` at its next iteration
    /// boundary. Text is trimmed (upstream `steer()` parity); empty
    /// text and a full queue are named errors, never silent drops.
    pub fn push(&self, session_id: &str, msg: &str) -> Result<(), SteerError> {
        let text = msg.trim();
        if text.is_empty() {
            return Err(SteerError::EmptyMessage);
        }
        let mut queues = self.queues.lock().unwrap();
        let queue = queues.entry(session_id.to_owned()).or_default();
        if queue.len() >= STEER_QUEUE_CAPACITY {
            return Err(SteerError::SteerFull {
                session_id: session_id.to_owned(),
                capacity: STEER_QUEUE_CAPACITY,
            });
        }
        queue.push_back(text.to_owned());
        Ok(())
    }

    /// Take every queued message for `session_id` in push order
    /// (empty when nothing is pending). Drained messages are removed:
    /// the loop persists them before the next model call, so a crash
    /// after drain cannot redeliver, and a persistence failure aborts
    /// the turn loudly instead of requeueing.
    pub fn drain(&self, session_id: &str) -> Vec<String> {
        let mut queues = self.queues.lock().unwrap();
        match queues.get_mut(session_id) {
            Some(queue) => {
                let drained: Vec<String> = queue.drain(..).collect();
                if queue.is_empty() {
                    queues.remove(session_id);
                }
                drained
            }
            None => Vec::new(),
        }
    }

    /// Undelivered message count for `session_id` (0 when none).
    pub fn pending(&self, session_id: &str) -> usize {
        self.queues
            .lock()
            .unwrap()
            .get(session_id)
            .map_or(0, VecDeque::len)
    }
}

#[derive(Debug)]
struct ChildHandle {
    inbox: Arc<SteerInbox>,
    cancel: CancellationToken,
}

/// Process-wide registry of live child sessions: `session_id` ->
/// steer inbox + cancellation handle. Child turns register when they
/// start and unregister when they end (integration wiring in the CLI
/// turn factory); control surfaces steer/interrupt through this
/// registry without holding the child's `Agent`.
#[derive(Debug, Default)]
pub struct ChildSteerRegistry {
    children: Mutex<HashMap<String, ChildHandle>>,
}

impl ChildSteerRegistry {
    /// Empty registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a live child. Returns the previous handle's inbox if
    /// the session id was already registered (a recycled id replaces
    /// the stale child; its queued steers are discarded with it and
    /// the replacement starts empty).
    pub fn register(
        &self,
        session_id: &str,
        inbox: Arc<SteerInbox>,
        cancel: CancellationToken,
    ) -> Option<Arc<SteerInbox>> {
        self.children
            .lock()
            .unwrap()
            .insert(
                session_id.to_owned(),
                ChildHandle {
                    inbox: inbox.clone(),
                    cancel,
                },
            )
            .map(|old| old.inbox)
    }

    /// Remove a child (its turn ended). `true` when a live child was
    /// registered under `session_id`.
    pub fn unregister(&self, session_id: &str) -> bool {
        self.children.lock().unwrap().remove(session_id).is_some()
    }

    /// The steer inbox registered for a live child, if any. Turn
    /// factories use this to inject the child's inbox into its agent
    /// loop (`Agent::with_steer_inbox`) at build time.
    pub fn inbox_for(&self, session_id: &str) -> Option<Arc<SteerInbox>> {
        self.children
            .lock()
            .unwrap()
            .get(session_id)
            .map(|handle| handle.inbox.clone())
    }

    /// Whether a live child is registered under `session_id`.
    pub fn is_live(&self, session_id: &str) -> bool {
        self.children.lock().unwrap().contains_key(session_id)
    }

    /// Queue a steer into the live child registered under
    /// `session_id`. Unknown/finished child and full queue are named
    /// errors ([`SteerError::UnknownChild`] /
    /// [`SteerError::SteerFull`]); the message is never silently lost.
    pub fn push(&self, session_id: &str, msg: &str) -> Result<(), SteerError> {
        let inbox = {
            let children = self.children.lock().unwrap();
            children
                .get(session_id)
                .map(|handle| handle.inbox.clone())
                .ok_or_else(|| SteerError::UnknownChild {
                    session_id: session_id.to_owned(),
                })?
        };
        inbox.push(session_id, msg)
    }

    /// Request that the live child under `session_id` stop at its next
    /// iteration boundary (fires its cancellation token; the agent
    /// loop observes it and exits `interrupted`). `true` iff a live
    /// child was found and signalled — the analogue of upstream
    /// `interrupt_subagent`.
    pub fn interrupt(&self, session_id: &str) -> bool {
        let children = self.children.lock().unwrap();
        match children.get(session_id) {
            Some(handle) => {
                handle.cancel.cancel();
                true
            }
            None => false,
        }
    }
}

/// The one process-wide child registry. CLI control arms (steer /
/// stop) reach live children through this accessor; child turns
/// register/unregister around their run.
pub fn child_registry() -> &'static ChildSteerRegistry {
    static REGISTRY: OnceLock<ChildSteerRegistry> = OnceLock::new();
    REGISTRY.get_or_init(ChildSteerRegistry::new)
}

/// Register a live child in the process-wide registry with a fresh
/// inbox, returning the inbox to inject into its agent loop
/// (`Agent::with_steer_inbox`). Pair with [`unregister_child`] when
/// the turn ends so steer pushes to a finished child fail by name
/// ([`SteerError::UnknownChild`]) instead of queueing into the void.
pub fn register_child(session_id: &str, cancel: CancellationToken) -> Arc<SteerInbox> {
    let inbox = Arc::new(SteerInbox::new());
    child_registry().register(session_id, inbox.clone(), cancel);
    inbox
}

/// Unregister a finished child from the process-wide registry.
pub fn unregister_child(session_id: &str) -> bool {
    child_registry().unregister(session_id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn queue_delivers_in_push_order_then_empty() {
        let inbox = SteerInbox::new();
        inbox.push("s1", "first").unwrap();
        inbox.push("s1", "  second  ").unwrap();
        inbox.push("s2", "other").unwrap();
        assert_eq!(inbox.pending("s1"), 2);
        assert_eq!(inbox.drain("s1"), ["first", "second"]);
        assert_eq!(inbox.drain("s1"), Vec::<String>::new());
        assert_eq!(inbox.drain("s2"), ["other"]);
        assert_eq!(inbox.drain("never-seen"), Vec::<String>::new());
    }

    #[test]
    fn queue_full_is_named_error_and_drops_nothing() {
        let inbox = SteerInbox::new();
        for i in 0..STEER_QUEUE_CAPACITY {
            inbox.push("s1", &format!("m{i}")).unwrap();
        }
        let err = inbox.push("s1", "one too many").unwrap_err();
        assert_eq!(
            err,
            SteerError::SteerFull {
                session_id: "s1".to_owned(),
                capacity: STEER_QUEUE_CAPACITY,
            }
        );
        // The 17th message was refused by name; the first 16 survive.
        assert_eq!(inbox.pending("s1"), STEER_QUEUE_CAPACITY);
        assert_eq!(inbox.drain("s1")[0], "m0");
    }

    #[test]
    fn empty_steer_is_named_error() {
        let inbox = SteerInbox::new();
        assert_eq!(inbox.push("s1", "   "), Err(SteerError::EmptyMessage));
        assert_eq!(inbox.pending("s1"), 0);
    }

    #[test]
    fn registry_unknown_child_and_interrupt() {
        let registry = ChildSteerRegistry::new();
        assert_eq!(
            registry.push("ghost", "hi"),
            Err(SteerError::UnknownChild {
                session_id: "ghost".to_owned(),
            })
        );
        assert!(!registry.interrupt("ghost"));

        let token = CancellationToken::new();
        let inbox = Arc::new(SteerInbox::new());
        registry.register("child-1", inbox.clone(), token.clone());
        assert!(registry.is_live("child-1"));
        registry.push("child-1", "focus on tests").unwrap();
        assert_eq!(inbox.drain("child-1"), ["focus on tests"]);

        assert!(registry.interrupt("child-1"));
        assert!(token.is_cancelled(), "interrupt fires the child token");

        assert!(registry.unregister("child-1"));
        assert!(!registry.is_live("child-1"));
        assert!(!registry.interrupt("child-1"));
        assert_eq!(
            registry.push("child-1", "too late"),
            Err(SteerError::UnknownChild {
                session_id: "child-1".to_owned(),
            })
        );
    }

    #[test]
    fn global_registry_register_child_roundtrip() {
        // Unique id: the global registry is shared across tests.
        let sid = format!("child-global-{}", std::process::id());
        let token = CancellationToken::new();
        let inbox = register_child(&sid, token.clone());
        assert!(child_registry().is_live(&sid));
        child_registry().push(&sid, "via registry").unwrap();
        assert_eq!(inbox.drain(&sid), ["via registry"]);
        assert!(child_registry().interrupt(&sid));
        assert!(token.is_cancelled());
        assert!(unregister_child(&sid));
        assert!(!child_registry().is_live(&sid));
    }
}
