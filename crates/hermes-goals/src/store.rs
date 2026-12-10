//! The `state_meta` storage seam.
//!
//! This crate owns **no database**. Goal and loop state lives in the
//! session store's `state_meta` table (owned by `hermes-store`) under
//! the keys `goal:<session_id>` and `loop:<session_id>`, exactly as
//! Python `hermes_cli/goals.py` / `loops.py` persist them. This module
//! defines the local trait `hermes-store` will implement; nothing here
//! opens, shares, or writes any `.db` file.
//!
//! Trait values are JSON text: Python's `state_meta` stores the
//! `to_json()` string, and its compare-and-set (`replace_meta` in
//! `persistence/sqlite/_holder.py`) matches on that raw text. Keeping
//! the trait string-valued preserves the raw-token CAS semantics.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use crate::error::{GoalsError, Result};

/// Key prefix for goal rows: `goal:<session_id>`.
pub const GOAL_KEY_PREFIX: &str = "goal:";
/// Key prefix for loop rows: `loop:<session_id>`.
pub const LOOP_KEY_PREFIX: &str = "loop:";

/// Database file names owned by sibling crates. Any key naming one is
/// refused by [`validate_meta_key`] — this crate must never address
/// another component's database (hard constraint 1 of the port plan).
pub const FOREIGN_DB_NAMES: [&str; 4] = ["state.db", "credentials.db", "cron.db", "metrics.db"];

/// Errors from a [`StateMetaStore`] implementation.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum StoreError {
    /// Backend failure with a human-readable detail (e.g. the store's
    /// SQL error string). The in-memory fake never produces this.
    #[error("{0}")]
    Backend(String),
}

/// Minimal `state_meta` surface goals/loops need.
///
/// Implementations must reject foreign-database keys (see
/// [`validate_meta_key`]) and must make [`Self::replace_meta`] atomic:
/// the write lands only when the stored value still equals `expected`
/// (or, when `expected` is `None`, only when the key is absent).
/// Python's holder implements this as one conditional `UPDATE`.
pub trait StateMetaStore: Send + Sync {
    /// Stored JSON text for `key`, or `None` when absent.
    fn get_meta(&self, key: &str) -> std::result::Result<Option<String>, StoreError>;
    /// Unconditional upsert (Python `state_meta.set`).
    fn set_meta(&self, key: &str, value: &str) -> std::result::Result<(), StoreError>;
    /// Remove `key` if present.
    fn delete_meta(&self, key: &str) -> std::result::Result<(), StoreError>;
    /// Atomic compare-and-swap. `expected: None` means "only if absent"
    /// (insert-if-absent); `Some(raw)` writes only over that exact raw
    /// value. Returns `true` when the write landed.
    fn replace_meta(
        &self,
        key: &str,
        expected: Option<&str>,
        value: &str,
    ) -> std::result::Result<bool, StoreError>;
    /// All `(key, value)` pairs whose key starts with `prefix`
    /// (Python `state_meta.list_prefix`).
    fn list_meta_prefix(
        &self,
        prefix: &str,
    ) -> std::result::Result<Vec<(String, String)>, StoreError>;
}

/// Validate a `state_meta` key for this crate: non-empty, bounded
/// length, and never naming a foreign database file.
pub fn validate_meta_key(key: &str) -> Result<()> {
    if key.is_empty() {
        return Err(GoalsError::InvalidInput("state_meta key is empty".into()));
    }
    if key.len() > 512 {
        return Err(GoalsError::InvalidInput(
            "state_meta key is too long".into(),
        ));
    }
    let lower = key.to_ascii_lowercase();
    if FOREIGN_DB_NAMES.iter().any(|name| lower == *name)
        || FOREIGN_DB_NAMES
            .iter()
            .any(|name| lower.ends_with(&format!("/{name}")))
        || lower.contains(".db")
    {
        return Err(GoalsError::ForeignDbKey(key.to_owned()));
    }
    Ok(())
}

/// Validate a session id and build its `goal:` key.
pub fn goal_key(session_id: &str) -> Result<String> {
    let key = format!("{GOAL_KEY_PREFIX}{}", validate_session(session_id)?);
    validate_meta_key(&key)?;
    Ok(key)
}

/// Validate a session id and build its `loop:` key.
pub fn loop_key(session_id: &str) -> Result<String> {
    let key = format!("{LOOP_KEY_PREFIX}{}", validate_session(session_id)?);
    validate_meta_key(&key)?;
    Ok(key)
}

/// Session ids are trimmed, non-empty, and must not smuggle a database
/// file name into the key (`validate_meta_key` backstops this).
pub fn validate_session(session_id: &str) -> Result<&str> {
    let sid = session_id.trim();
    if sid.is_empty() {
        return Err(GoalsError::InvalidSession(session_id.to_owned()));
    }
    if sid.contains(".db") || FOREIGN_DB_NAMES.contains(&sid) {
        return Err(GoalsError::ForeignDbKey(sid.to_owned()));
    }
    Ok(sid)
}

/// In-memory [`StateMetaStore`] fake for tests and development.
///
/// Clones share one backing map (interleaved-writer tests hold two
/// handles to the same store). It persists nothing and opens no file.
#[derive(Debug, Clone, Default)]
pub struct InMemoryStateMetaStore {
    map: Arc<Mutex<HashMap<String, String>>>,
}

impl InMemoryStateMetaStore {
    pub fn new() -> Self {
        Self::default()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<String, String>> {
        // A poisoned lock only means a panicked writer mid-update; the
        // map is still the best available truth. Never panic here.
        self.map.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Insert a raw row directly (test fixtures for legacy/corrupt rows).
    pub fn seed(&self, key: &str, value: impl Into<String>) {
        self.lock().insert(key.to_owned(), value.into());
    }

    /// Number of stored rows.
    pub fn len(&self) -> usize {
        self.lock().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl StateMetaStore for InMemoryStateMetaStore {
    fn get_meta(&self, key: &str) -> std::result::Result<Option<String>, StoreError> {
        validate_meta_key(key).map_err(|e| StoreError::Backend(e.to_string()))?;
        Ok(self.lock().get(key).cloned())
    }

    fn set_meta(&self, key: &str, value: &str) -> std::result::Result<(), StoreError> {
        validate_meta_key(key).map_err(|e| StoreError::Backend(e.to_string()))?;
        self.lock().insert(key.to_owned(), value.to_owned());
        Ok(())
    }

    fn delete_meta(&self, key: &str) -> std::result::Result<(), StoreError> {
        validate_meta_key(key).map_err(|e| StoreError::Backend(e.to_string()))?;
        self.lock().remove(key);
        Ok(())
    }

    fn replace_meta(
        &self,
        key: &str,
        expected: Option<&str>,
        value: &str,
    ) -> std::result::Result<bool, StoreError> {
        validate_meta_key(key).map_err(|e| StoreError::Backend(e.to_string()))?;
        let mut map = self.lock();
        match expected {
            None => {
                if map.contains_key(key) {
                    Ok(false)
                } else {
                    map.insert(key.to_owned(), value.to_owned());
                    Ok(true)
                }
            }
            Some(expected_raw) => {
                if map.get(key).is_some_and(|cur| cur == expected_raw) {
                    map.insert(key.to_owned(), value.to_owned());
                    Ok(true)
                } else {
                    Ok(false)
                }
            }
        }
    }

    fn list_meta_prefix(
        &self,
        prefix: &str,
    ) -> std::result::Result<Vec<(String, String)>, StoreError> {
        validate_meta_key(prefix).map_err(|e| StoreError::Backend(e.to_string()))?;
        let map = self.lock();
        let mut out: Vec<(String, String)> = map
            .iter()
            .filter(|(k, _)| k.starts_with(prefix))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        out.sort_by(|a, b| a.0.cmp(&b.0));
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn foreign_db_names_refused() {
        for key in [
            "state.db",
            "credentials.db",
            "cron.db",
            "metrics.db",
            "x/state.db",
        ] {
            assert!(
                matches!(validate_meta_key(key), Err(GoalsError::ForeignDbKey(_))),
                "{key}"
            );
        }
        assert!(validate_meta_key("goal:abc123").is_ok());
        assert!(validate_meta_key("loop:abc123").is_ok());
        assert!(matches!(
            goal_key("state.db"),
            Err(GoalsError::ForeignDbKey(_))
        ));
        assert!(matches!(goal_key("  "), Err(GoalsError::InvalidSession(_))));
    }

    #[test]
    fn cas_semantics() {
        let store = InMemoryStateMetaStore::new();
        // Insert-if-absent wins once.
        assert!(store.replace_meta("goal:s1", None, "v1").unwrap());
        assert!(!store.replace_meta("goal:s1", None, "v2").unwrap());
        // Expected must match exactly.
        assert!(!store.replace_meta("goal:s1", Some("nope"), "v2").unwrap());
        assert!(store.replace_meta("goal:s1", Some("v1"), "v2").unwrap());
        assert_eq!(store.get_meta("goal:s1").unwrap().as_deref(), Some("v2"));
        // Cloned handles share state (interleaved writers).
        let other = store.clone();
        other.set_meta("goal:s1", "v3").unwrap();
        assert_eq!(store.get_meta("goal:s1").unwrap().as_deref(), Some("v3"));
    }
}
