//! Chat messaging: what sits between the platform adapters and a turn.
//!
//! [`ChatHandler`] holds everything the chats of one profile share. Its
//! [`worker`] half runs the stored messages of each chat, one turn at a
//! time.

use std::sync::Arc;

use hermes_agent::turn_factory::ProcessEnvSnapshot;
use hermes_store::messaging::Mailbox;

use crate::ShutdownReceiver;
use crate::commands::OperatorAction;
use crate::delivery::Outbox;
use crate::platforms::Catalog;
use crate::state::RuntimeState;

pub mod approvals;
pub mod busy;
pub mod media;
pub mod stream;
pub mod worker;

/// The chats of one profile. One coordinator owns all these handles; every
/// chat of the profile works on the same ones.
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
