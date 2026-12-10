//! OS-keyring seam: a trait now, a real backend in Wave 3+.
//!
//! Python reaches the OS keyring through the MCP SDK's
//! `KeyringTokenStorage` fallback (`tools/mcp/auth/storage.py`) and the
//! secret sources in `agent/secret_sources/`. This crate defines only
//! the storage trait and an in-memory implementation for tests and
//! ephemeral processes; it opens no credential database of its own
//! (that file belongs to `hermes-secrets`) and never touches the OS
//! keyring in Wave 2.

use std::collections::HashMap;
use std::sync::Mutex;

#[derive(Debug, thiserror::Error)]
pub enum CredentialError {
    #[error("credential backend error: {0}")]
    Backend(String),
    #[error("invalid credential locator: {0}")]
    InvalidInput(String),
}

fn validate(service: &str, account: &str) -> Result<(), CredentialError> {
    if service.trim().is_empty() {
        return Err(CredentialError::InvalidInput(
            "service must be non-empty".to_string(),
        ));
    }
    if account.trim().is_empty() {
        return Err(CredentialError::InvalidInput(
            "account must be non-empty".to_string(),
        ));
    }
    Ok(())
}

/// Synchronous credential storage (the `keyring` crate's shape).
pub trait CredentialStore: Send + Sync {
    fn get(&self, service: &str, account: &str) -> Result<Option<String>, CredentialError>;
    fn set(&self, service: &str, account: &str, value: &str) -> Result<(), CredentialError>;
    /// Returns `Ok(true)` when an entry was removed.
    fn delete(&self, service: &str, account: &str) -> Result<bool, CredentialError>;
}

/// Process-local store for tests and ephemeral runs. Values are kept in
/// plain memory and vanish with the process; never use it for durable
/// credentials.
#[derive(Debug, Default)]
pub struct InMemoryCredentialStore {
    entries: Mutex<HashMap<(String, String), String>>,
}

impl InMemoryCredentialStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.entries.lock().unwrap().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl CredentialStore for InMemoryCredentialStore {
    fn get(&self, service: &str, account: &str) -> Result<Option<String>, CredentialError> {
        validate(service, account)?;
        Ok(self
            .entries
            .lock()
            .unwrap()
            .get(&(service.to_string(), account.to_string()))
            .cloned())
    }

    fn set(&self, service: &str, account: &str, value: &str) -> Result<(), CredentialError> {
        validate(service, account)?;
        self.entries.lock().unwrap().insert(
            (service.to_string(), account.to_string()),
            value.to_string(),
        );
        Ok(())
    }

    fn delete(&self, service: &str, account: &str) -> Result<bool, CredentialError> {
        validate(service, account)?;
        Ok(self
            .entries
            .lock()
            .unwrap()
            .remove(&(service.to_string(), account.to_string()))
            .is_some())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_get_delete_roundtrip() {
        let store = InMemoryCredentialStore::new();
        assert_eq!(store.get("svc", "acct").unwrap(), None);
        store.set("svc", "acct", "s3cret").unwrap();
        assert_eq!(store.get("svc", "acct").unwrap().as_deref(), Some("s3cret"));
        assert!(store.delete("svc", "acct").unwrap());
        assert!(!store.delete("svc", "acct").unwrap());
        assert_eq!(store.get("svc", "acct").unwrap(), None);
    }

    #[test]
    fn empty_locator_rejected() {
        let store = InMemoryCredentialStore::new();
        assert!(matches!(
            store.set("", "acct", "v"),
            Err(CredentialError::InvalidInput(_))
        ));
        assert!(matches!(
            store.get("svc", ""),
            Err(CredentialError::InvalidInput(_))
        ));
    }

    #[test]
    fn trait_object_usage() {
        let store: Box<dyn CredentialStore> = Box::new(InMemoryCredentialStore::new());
        store.set("svc", "acct", "v").unwrap();
        assert_eq!(store.get("svc", "acct").unwrap().as_deref(), Some("v"));
    }
}
