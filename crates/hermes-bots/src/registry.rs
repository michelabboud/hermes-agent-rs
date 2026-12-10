//! Bot identity registry over [`PlatformAdapter`]s.
//!
//! A `BotRegistry` binds a caller-chosen bot id to one adapter. Multiple
//! bot ids may name the same platform (two Telegram bots are two bots);
//! one bot id names at most one adapter. Registration is runtime-mutable
//! (unlike the gateway's build-time `AdapterRegistry`): bots come and go
//! while the process lives.
//!
//! [`BotRegistry::drain`] is the shutdown path: it closes registration,
//! waits for every in-flight fan-out started through this registry to
//! finish, then shuts each adapter down and empties the registry. A
//! fan-out that starts after draining began is refused with
//! [`BotRegistryError::Closed`] instead of racing the shutdown.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use hermes_gateway::{OutboundMessage, PlatformAdapter};

use crate::fanout::{FanoutPolicy, FanoutReport, fan_out};

/// Public identity of one registered bot: its registry id plus the
/// platform its adapter reports.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct BotIdentity {
    bot_id: String,
    platform: String,
}

impl BotIdentity {
    /// Registry bot id, e.g. `"ops"` or `"telegram-main"`.
    pub fn bot_id(&self) -> &str {
        &self.bot_id
    }

    /// Platform id reported by the bot's adapter, e.g. `"telegram"`.
    pub fn platform(&self) -> &str {
        &self.platform
    }

    /// Routing handle in the style of Python's roster (`@<bot_id>`).
    pub fn handle(&self) -> String {
        format!("@{}", self.bot_id)
    }
}

/// Failure to register, unregister, or dispatch through a [`BotRegistry`].
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum BotRegistryError {
    /// The bot id is already registered; the first adapter is retained.
    #[error("duplicate bot id '{bot_id}'")]
    Duplicate {
        /// Colliding bot id.
        bot_id: String,
    },
    /// The bot id is empty or all whitespace.
    #[error("bot id must not be empty")]
    EmptyBotId,
    /// The adapter reported an empty platform id.
    #[error("adapter platform id must not be empty")]
    EmptyPlatform,
    /// No bot is registered under this id.
    #[error("unknown bot id '{bot_id}'")]
    UnknownBot {
        /// The id that was not found.
        bot_id: String,
    },
    /// The registry is draining (or drained); registration and dispatch
    /// are refused.
    #[error("bot registry is draining")]
    Closed,
}

#[derive(Default)]
struct Inner {
    state: Mutex<State>,
    zero_in_flight: tokio::sync::Notify,
}

#[derive(Default)]
struct State {
    adapters: HashMap<String, Arc<dyn PlatformAdapter>>,
    closed: bool,
    in_flight: usize,
}

/// Live bot registry. Cheap to clone: clones share the same registry, so
/// a shutdown task and dispatch tasks can hold separate handles.
#[derive(Clone, Default)]
pub struct BotRegistry {
    inner: Arc<Inner>,
}

impl BotRegistry {
    /// Empty, open registry.
    pub fn new() -> Self {
        Self::default()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        // The lock is only ever held for map/counter mutation, never
        // across an await, so poisoning can only come from a panic in
        // those few lines. Recovering the guard keeps a poisoned lock
        // from wedging every later dispatch.
        self.inner
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Register `adapter` under `bot_id`.
    ///
    /// Fails when the registry is draining ([`BotRegistryError::Closed`]),
    /// the id is blank, the adapter's platform is blank, or the id is
    /// already taken (the previously registered adapter is retained).
    pub fn register(
        &self,
        bot_id: &str,
        adapter: Arc<dyn PlatformAdapter>,
    ) -> Result<BotIdentity, BotRegistryError> {
        if bot_id.trim().is_empty() {
            return Err(BotRegistryError::EmptyBotId);
        }
        let platform = adapter.platform().to_owned();
        if platform.trim().is_empty() {
            return Err(BotRegistryError::EmptyPlatform);
        }
        let mut state = self.lock();
        if state.closed {
            return Err(BotRegistryError::Closed);
        }
        if state.adapters.contains_key(bot_id) {
            return Err(BotRegistryError::Duplicate {
                bot_id: bot_id.to_owned(),
            });
        }
        state.adapters.insert(bot_id.to_owned(), adapter);
        Ok(BotIdentity {
            bot_id: bot_id.to_owned(),
            platform,
        })
    }

    /// Remove the bot registered under `bot_id`, returning its adapter so
    /// the caller can shut it down. Fails with
    /// [`BotRegistryError::UnknownBot`] when no such bot is registered.
    /// In-flight dispatches are unaffected: they hold their own snapshot
    /// of adapter references.
    pub fn unregister(&self, bot_id: &str) -> Result<Arc<dyn PlatformAdapter>, BotRegistryError> {
        match self.lock().adapters.remove(bot_id) {
            Some(adapter) => Ok(adapter),
            None => Err(BotRegistryError::UnknownBot {
                bot_id: bot_id.to_owned(),
            }),
        }
    }

    /// Adapter registered under `bot_id`, if any.
    pub fn get(&self, bot_id: &str) -> Option<Arc<dyn PlatformAdapter>> {
        self.lock().adapters.get(bot_id).cloned()
    }

    /// Identity of the bot registered under `bot_id`, if any.
    pub fn identity(&self, bot_id: &str) -> Option<BotIdentity> {
        let state = self.lock();
        state.adapters.get(bot_id).map(|adapter| BotIdentity {
            bot_id: bot_id.to_owned(),
            platform: adapter.platform().to_owned(),
        })
    }

    /// Identities of every registered bot, sorted by bot id for
    /// deterministic reporting.
    pub fn identities(&self) -> Vec<BotIdentity> {
        let state = self.lock();
        let mut identities: Vec<BotIdentity> = state
            .adapters
            .iter()
            .map(|(bot_id, adapter)| BotIdentity {
                bot_id: bot_id.clone(),
                platform: adapter.platform().to_owned(),
            })
            .collect();
        identities.sort_by(|a, b| a.bot_id.cmp(&b.bot_id));
        identities
    }

    /// Number of registered bots.
    pub fn len(&self) -> usize {
        self.lock().adapters.len()
    }

    /// Whether no bot is registered.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether the registry is draining or drained.
    pub fn is_closed(&self) -> bool {
        self.lock().closed
    }

    /// Number of fan-outs currently running through this registry.
    pub fn in_flight(&self) -> usize {
        self.lock().in_flight
    }

    /// Dispatch `msg` to every currently registered bot's adapter under
    /// `policy`, snapshotted in bot-id order. Refused with
    /// [`BotRegistryError::Closed`] once draining has begun.
    pub async fn fan_out(
        &self,
        msg: &OutboundMessage,
        policy: &FanoutPolicy,
    ) -> Result<FanoutReport, BotRegistryError> {
        let adapters: Vec<Arc<dyn PlatformAdapter>> = {
            let mut state = self.lock();
            if state.closed {
                return Err(BotRegistryError::Closed);
            }
            state.in_flight += 1;
            let mut bots: Vec<(String, Arc<dyn PlatformAdapter>)> = state
                .adapters
                .iter()
                .map(|(id, a)| (id.clone(), a.clone()))
                .collect();
            bots.sort_by(|a, b| a.0.cmp(&b.0));
            bots.into_iter().map(|(_, adapter)| adapter).collect()
        };

        let report = fan_out(adapters, msg, policy).await;

        {
            let mut state = self.lock();
            state.in_flight = state.in_flight.saturating_sub(1);
            if state.in_flight == 0 {
                self.inner.zero_in_flight.notify_waiters();
            }
        }
        Ok(report)
    }

    /// Close the registry, wait for in-flight fan-outs to finish, shut
    /// every registered adapter down, and empty the registry. Returns the
    /// identities that were drained. Idempotent: a second drain shuts
    /// nothing down and returns an empty list.
    pub async fn drain(&self) -> Vec<BotIdentity> {
        let drained: Vec<(String, Arc<dyn PlatformAdapter>)> = {
            let mut state = self.lock();
            state.closed = true;
            state
                .adapters
                .iter()
                .map(|(id, a)| (id.clone(), a.clone()))
                .collect()
        };

        loop {
            let notified = self.inner.zero_in_flight.notified();
            tokio::pin!(notified);
            // Register wake interest before re-checking the counter so a
            // fan-out finishing between the check and the await cannot be
            // missed.
            let _ = notified.as_mut().enable();
            if self.lock().in_flight == 0 {
                break;
            }
            notified.await;
        }

        let adapters: Vec<Arc<dyn PlatformAdapter>> = {
            let mut state = self.lock();
            state.adapters.drain().map(|(_, adapter)| adapter).collect()
        };
        for adapter in &adapters {
            adapter.shutdown().await;
        }

        let mut identities: Vec<BotIdentity> = drained
            .into_iter()
            .map(|(bot_id, adapter)| BotIdentity {
                bot_id,
                platform: adapter.platform().to_owned(),
            })
            .collect();
        identities.sort_by(|a, b| a.bot_id.cmp(&b.bot_id));
        identities
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests_support::FakeAdapter;

    fn msg() -> OutboundMessage {
        OutboundMessage {
            chat_id: "c1".to_owned(),
            text: "hi".to_owned(),
            reply_to: None,
        }
    }

    fn fake(platform: &str) -> Arc<dyn PlatformAdapter> {
        Arc::new(FakeAdapter::simple(platform))
    }

    #[tokio::test]
    async fn register_identity_and_lookup() {
        let registry = BotRegistry::new();
        let identity = registry
            .register("ops", fake("telegram"))
            .expect("register");
        assert_eq!(identity.bot_id(), "ops");
        assert_eq!(identity.platform(), "telegram");
        assert_eq!(identity.handle(), "@ops");
        assert_eq!(registry.len(), 1);
        assert!(!registry.is_empty());
        assert!(registry.get("ops").is_some());
        assert!(registry.get("nope").is_none());
        assert_eq!(registry.identity("ops"), Some(identity.clone()));
        assert_eq!(registry.identities(), [identity]);
    }

    #[tokio::test]
    async fn register_rejects_blank_and_duplicate() {
        let registry = BotRegistry::new();
        assert_eq!(
            registry.register("  ", fake("telegram")),
            Err(BotRegistryError::EmptyBotId)
        );
        assert_eq!(
            registry.register("ops", fake("")),
            Err(BotRegistryError::EmptyPlatform)
        );
        registry.register("ops", fake("telegram")).expect("first");
        assert_eq!(
            registry.register("ops", fake("discord")),
            Err(BotRegistryError::Duplicate {
                bot_id: "ops".to_owned()
            })
        );
        assert_eq!(registry.len(), 1);
    }

    #[tokio::test]
    async fn unregister_returns_adapter_and_forgets_bot() {
        let registry = BotRegistry::new();
        registry
            .register("ops", fake("telegram"))
            .expect("register");
        let removed = registry.unregister("ops").expect("unregister");
        assert_eq!(removed.platform(), "telegram");
        assert!(registry.is_empty());
        assert_eq!(
            registry.unregister("ops").map(|_| ()),
            Err(BotRegistryError::UnknownBot {
                bot_id: "ops".to_owned()
            })
        );
    }

    #[tokio::test]
    async fn fan_out_dispatches_to_snapshot_in_bot_order() {
        let registry = BotRegistry::new();
        registry
            .register("b-bot", fake("discord"))
            .expect("register");
        registry
            .register("a-bot", fake("telegram"))
            .expect("register");
        let report = registry
            .fan_out(&msg(), &FanoutPolicy::default())
            .await
            .expect("fan out");
        assert_eq!(report.len(), 2);
        assert!(report.all_delivered());
        // Bot-id order, not registration order.
        assert_eq!(report.outcomes()[0].platform(), "telegram");
        assert_eq!(report.outcomes()[1].platform(), "discord");
        assert_eq!(registry.in_flight(), 0);
    }

    #[tokio::test]
    async fn drain_empties_and_closes_registry() {
        let registry = BotRegistry::new();
        let adapter = FakeAdapter::simple("telegram");
        let sends = adapter.sent.clone();
        let shutdowns = adapter.shutdowns.clone();
        registry
            .register("ops", Arc::new(adapter))
            .expect("register");

        let drained = registry.drain().await;
        assert_eq!(drained.len(), 1);
        assert_eq!(drained[0].bot_id(), "ops");
        assert!(registry.is_empty());
        assert!(registry.is_closed());
        assert_eq!(shutdowns.load(std::sync::atomic::Ordering::SeqCst), 1);

        assert_eq!(
            registry.register("late", fake("slack")),
            Err(BotRegistryError::Closed)
        );
        assert_eq!(
            registry.fan_out(&msg(), &FanoutPolicy::default()).await,
            Err(BotRegistryError::Closed)
        );

        // Second drain is a no-op and shuts nothing down again.
        assert!(registry.drain().await.is_empty());
        assert_eq!(shutdowns.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert_eq!(sends.lock().expect("lock").len(), 0);
    }
}
