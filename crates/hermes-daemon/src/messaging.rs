//! Chat messaging: what sits between the platform adapters and a turn.
//!
//! [`ChatHandler`] holds everything the chats of one profile share. Its
//! [`intake`] half judges each event and gives it its place, and its
//! [`worker`] half runs the stored messages of each chat, one turn at a
//! time.

use std::sync::Arc;

use async_trait::async_trait;
use hermes_agent::turn_factory::ProcessEnvSnapshot;
use hermes_gateway::{Event, InboundMessage};
use hermes_store::messaging::Mailbox;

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
