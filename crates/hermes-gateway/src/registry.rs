//! Platform adapter registry: one [`PlatformAdapter`] per platform id.
//!
//! Mirrors the Python gateway's adapter table (`runner.adapters`): the
//! router looks an adapter up by the platform id stamped on an inbound
//! message. Registration is build-time only (immutable afterwards), and a
//! duplicate platform id is rejected so two adapters can never silently
//! shadow each other.

use std::collections::HashMap;

use crate::adapter::PlatformAdapter;

/// Failure to register an adapter.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum RegistryError {
    /// An adapter for this platform id is already registered.
    #[error("duplicate adapter for platform '{platform}'")]
    Duplicate {
        /// Platform id that collided.
        platform: String,
    },
    /// The adapter reported an empty platform id.
    #[error("adapter platform id must not be empty")]
    EmptyPlatform,
}

/// Holds one boxed adapter per platform id.
///
/// Internal storage is `Box<dyn PlatformAdapter>` keyed by the adapter's
/// own [`PlatformAdapter::platform`] id, which is also the lookup key.
#[derive(Default)]
pub struct AdapterRegistry {
    adapters: HashMap<String, Box<dyn PlatformAdapter>>,
}

impl AdapterRegistry {
    /// Empty registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Register `adapter` under its own platform id.
    ///
    /// Fails with [`RegistryError::Duplicate`] when the platform id is
    /// already taken (the previously registered adapter is retained) or
    /// [`RegistryError::EmptyPlatform`] for a blank id.
    pub fn register(&mut self, adapter: Box<dyn PlatformAdapter>) -> Result<(), RegistryError> {
        let platform = adapter.platform().to_owned();
        if platform.trim().is_empty() {
            return Err(RegistryError::EmptyPlatform);
        }
        if self.adapters.contains_key(&platform) {
            return Err(RegistryError::Duplicate { platform });
        }
        self.adapters.insert(platform, adapter);
        Ok(())
    }

    /// Adapter for `platform`, if registered.
    pub fn get(&self, platform: &str) -> Option<&dyn PlatformAdapter> {
        self.adapters.get(platform).map(|boxed| &**boxed)
    }

    /// Whether an adapter is registered for `platform`.
    pub fn contains(&self, platform: &str) -> bool {
        self.adapters.contains_key(platform)
    }

    /// Number of registered adapters.
    pub fn len(&self) -> usize {
        self.adapters.len()
    }

    /// Whether no adapter is registered.
    pub fn is_empty(&self) -> bool {
        self.adapters.is_empty()
    }

    /// Registered platform ids in sorted order (deterministic for tests
    /// and status reporting).
    pub fn platforms(&self) -> Vec<String> {
        let mut ids: Vec<String> = self.adapters.keys().cloned().collect();
        ids.sort();
        ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adapter::{AdapterError, InboundMessage, OutboundMessage, ReceiptId};
    use async_trait::async_trait;

    struct FakeAdapter {
        platform: String,
        receipt: String,
    }

    #[async_trait]
    impl PlatformAdapter for FakeAdapter {
        fn platform(&self) -> &str {
            &self.platform
        }
        async fn send(&self, _msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
            Ok(self.receipt.clone())
        }
        async fn next_inbound(&self) -> Option<InboundMessage> {
            None
        }
    }

    fn fake(platform: &str, receipt: &str) -> Box<dyn PlatformAdapter> {
        Box::new(FakeAdapter {
            platform: platform.to_owned(),
            receipt: receipt.to_owned(),
        })
    }

    #[test]
    fn register_and_lookup_by_platform() {
        let mut registry = AdapterRegistry::new();
        assert!(registry.is_empty());
        registry
            .register(fake("telegram", "tg-1"))
            .expect("register");
        registry
            .register(fake("discord", "dc-1"))
            .expect("register");
        assert_eq!(registry.len(), 2);
        assert!(registry.contains("telegram"));
        assert!(!registry.contains("slack"));
        assert_eq!(registry.platforms(), ["discord", "telegram"]);
        assert_eq!(
            registry.get("telegram").expect("present").platform(),
            "telegram"
        );
        assert!(registry.get("slack").is_none());
    }

    #[test]
    fn duplicate_registration_is_rejected_and_first_wins() {
        let mut registry = AdapterRegistry::new();
        registry
            .register(fake("telegram", "first"))
            .expect("register");
        let err = registry
            .register(fake("telegram", "second"))
            .expect_err("duplicate must fail");
        assert_eq!(
            err,
            RegistryError::Duplicate {
                platform: "telegram".to_owned()
            }
        );
        assert_eq!(registry.len(), 1);
    }

    #[test]
    fn empty_platform_id_is_rejected() {
        let mut registry = AdapterRegistry::new();
        let err = registry
            .register(fake("  ", "r"))
            .expect_err("blank platform must fail");
        assert_eq!(err, RegistryError::EmptyPlatform);
        assert!(registry.is_empty());
    }
}
