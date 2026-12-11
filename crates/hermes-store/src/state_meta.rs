//! `StateMetaStore` adapter over the holder's `state_meta` table.
//!
//! Implements the goals/loops storage seam
//! ([`hermes_goals::StateMetaStore`]) on [`StoreHolder`], so
//! `GoalStore`/`LoopStore` run against the real profile database
//! instead of the in-memory fake. Placement verdict (R2 P0 spec):
//! the impl lives here in `hermes-store` — the crate owning
//! `StoreHolder` — with a first-party `hermes-goals` path dependency
//! (playbook 1.5-exempt; the graph stays acyclic because
//! `hermes-goals` depends only on `hermes-session-rules`).
//!
//! Semantics mirror the in-memory store exactly: keys are validated
//! through [`hermes_goals::validate_meta_key`] (foreign database
//! names, empty, and over-long keys are refused), `replace_meta` is
//! an atomic compare-and-swap on the raw stored text (`None` =
//! insert-if-absent, `Some(raw)` = write only over that exact raw
//! value), and a lost race reports `false` — callers in
//! `hermes-goals` map that to their typed `Conflict` error. Every
//! write is a single statement inside [`crate::holder`]'s
//! `BEGIN IMMEDIATE` jittered-retry writer (`run_write`), so the CAS
//! check and the write commit atomically and contention waits out
//! the routine patience budget instead of failing on the 1000 ms
//! busy timeout. A row whose value is not valid UTF-8 text is
//! corrupt: reads surface a backend error naming the key rather
//! than silently reporting absence. (Malformed JSON text reads back
//! fine here; decoding it into `Corrupt` is `hermes-goals`' job.)

use std::sync::Arc;

use hermes_goals::{StateMetaStore as GoalsStateMetaStore, StoreError as GoalsStoreError};
use rusqlite::OptionalExtension;
use rusqlite::types::Value;

use crate::StoreError;
use crate::holder::{StoreHolder, WRITE_PATIENCE_S};

type GoalsResult<T> = Result<T, GoalsStoreError>;

fn backend(err: StoreError) -> GoalsStoreError {
    GoalsStoreError::Backend(err.to_string())
}

fn validate(key: &str) -> GoalsResult<()> {
    hermes_goals::validate_meta_key(key).map_err(|e| GoalsStoreError::Backend(e.to_string()))
}

fn corrupt(key: &str, detail: &str) -> GoalsStoreError {
    GoalsStoreError::Backend(format!("corrupt state_meta row at {key}: {detail}"))
}

/// Interpret a raw `state_meta.value` cell: text is the value, NULL
/// is absent, anything else (blob, number) is a corrupt row.
fn text_value(key: &str, value: Value) -> GoalsResult<Option<String>> {
    match value {
        Value::Text(text) => Ok(Some(text)),
        Value::Null => Ok(None),
        other => Err(corrupt(key, &format!("non-text value ({other:?})"))),
    }
}

impl StoreHolder {
    /// Stored `state_meta` text for `key`, or `None` when absent
    /// (a NULL-valued row also reads absent). Public holder surface
    /// for the goals/loops seam; see the module docs.
    pub fn get_state_meta(&self, key: &str) -> GoalsResult<Option<String>> {
        GoalsStateMetaStore::get_meta(self, key)
    }

    /// Unconditional upsert of `key` = `value`.
    pub fn set_state_meta(&self, key: &str, value: &str) -> GoalsResult<()> {
        GoalsStateMetaStore::set_meta(self, key, value)
    }

    /// Remove `key` if present.
    pub fn delete_state_meta(&self, key: &str) -> GoalsResult<()> {
        GoalsStateMetaStore::delete_meta(self, key)
    }

    /// Atomic compare-and-swap on the raw stored text. `expected`
    /// `None` inserts only when absent; `Some(raw)` writes only
    /// over that exact raw value. Returns `true` when the write
    /// landed (rows affected == 1); `false` is a lost race.
    pub fn replace_state_meta(
        &self,
        key: &str,
        expected: Option<&str>,
        value: &str,
    ) -> GoalsResult<bool> {
        GoalsStateMetaStore::replace_meta(self, key, expected, value)
    }

    /// All `(key, value)` pairs whose key starts with `prefix`,
    /// sorted by key. NULL-valued rows are skipped.
    pub fn list_state_meta_prefix(&self, prefix: &str) -> GoalsResult<Vec<(String, String)>> {
        GoalsStateMetaStore::list_meta_prefix(self, prefix)
    }
}

impl GoalsStateMetaStore for StoreHolder {
    fn get_meta(&self, key: &str) -> GoalsResult<Option<String>> {
        validate(key)?;
        let stored = self
            .with_connection(|conn| {
                Ok(conn
                    .query_row(
                        "SELECT value FROM state_meta WHERE key = ?1",
                        rusqlite::params![key],
                        |row| row.get::<_, Value>(0),
                    )
                    .optional()?)
            })
            .map_err(backend)?;
        match stored {
            None => Ok(None),
            Some(value) => text_value(key, value),
        }
    }

    fn set_meta(&self, key: &str, value: &str) -> GoalsResult<()> {
        validate(key)?;
        let key = key.to_owned();
        let value = value.to_owned();
        self.run_write(WRITE_PATIENCE_S, move |conn| {
            conn.execute(
                "INSERT INTO state_meta (key, value) VALUES (?1, ?2) \
                 ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                rusqlite::params![key, value],
            )?;
            Ok(())
        })
        .map_err(backend)
    }

    fn delete_meta(&self, key: &str) -> GoalsResult<()> {
        validate(key)?;
        let key = key.to_owned();
        self.run_write(WRITE_PATIENCE_S, move |conn| {
            conn.execute(
                "DELETE FROM state_meta WHERE key = ?1",
                rusqlite::params![key],
            )?;
            Ok(())
        })
        .map_err(backend)
    }

    fn replace_meta(&self, key: &str, expected: Option<&str>, value: &str) -> GoalsResult<bool> {
        validate(key)?;
        let key = key.to_owned();
        let value = value.to_owned();
        let expected = expected.map(ToOwned::to_owned);
        self.run_write(WRITE_PATIENCE_S, move |conn| {
            // Single conditional statement per branch: the CAS check
            // and the write are one atomic statement, and replaying
            // the whole callback after a busy rollback is a no-op
            // the second time (insert-or-ignore / guarded update).
            let changed = match &expected {
                None => conn.execute(
                    "INSERT OR IGNORE INTO state_meta (key, value) VALUES (?1, ?2)",
                    rusqlite::params![key, value],
                )?,
                Some(expected_raw) => conn.execute(
                    "UPDATE state_meta SET value = ?1 WHERE key = ?2 AND value = ?3",
                    rusqlite::params![value, key, expected_raw],
                )?,
            };
            Ok(changed == 1)
        })
        .map_err(backend)
    }

    fn list_meta_prefix(&self, prefix: &str) -> GoalsResult<Vec<(String, String)>> {
        validate(prefix)?;
        let prefix = prefix.to_owned();
        // SQLite substr counts characters, not bytes.
        let prefix_chars = prefix.chars().count() as i64;
        let rows = self
            .with_connection(|conn| {
                let mut stmt = conn.prepare(
                    "SELECT key, value FROM state_meta \
                     WHERE substr(key, 1, ?1) = ?2 ORDER BY key ASC",
                )?;
                let mapped = stmt.query_map(rusqlite::params![prefix_chars, prefix], |row| {
                    Ok((row.get::<_, Value>(0)?, row.get::<_, Value>(1)?))
                })?;
                let mut out = Vec::new();
                for row in mapped {
                    out.push(row?);
                }
                Ok(out)
            })
            .map_err(backend)?;
        let mut out = Vec::with_capacity(rows.len());
        for (raw_key, raw_value) in rows {
            let row_key = match raw_key {
                Value::Text(text) => text,
                other => {
                    return Err(corrupt(
                        "<non-text key>",
                        &format!("non-text key ({other:?})"),
                    ));
                }
            };
            if let Some(text) = text_value(&row_key, raw_value)? {
                out.push((row_key, text));
            }
        }
        Ok(out)
    }
}

/// Cloneable handle for `GoalStore<S: Clone + StateMetaStore>`
/// call sites. `Arc<StoreHolder>` cannot carry the impl directly
/// (orphan rule: the trait is foreign and `Arc` is not a local
/// type), so this newtype is the R2-specified fallback — wrap the
/// holder once, clone the handle per store.
#[derive(Clone)]
pub struct StateMetaHolder(pub Arc<StoreHolder>);

impl StateMetaHolder {
    pub fn new(holder: Arc<StoreHolder>) -> Self {
        Self(holder)
    }

    /// The wrapped holder.
    pub fn holder(&self) -> &Arc<StoreHolder> {
        &self.0
    }
}

impl GoalsStateMetaStore for StateMetaHolder {
    fn get_meta(&self, key: &str) -> GoalsResult<Option<String>> {
        self.0.get_state_meta(key)
    }

    fn set_meta(&self, key: &str, value: &str) -> GoalsResult<()> {
        self.0.set_state_meta(key, value)
    }

    fn delete_meta(&self, key: &str) -> GoalsResult<()> {
        self.0.delete_state_meta(key)
    }

    fn replace_meta(&self, key: &str, expected: Option<&str>, value: &str) -> GoalsResult<bool> {
        self.0.replace_state_meta(key, expected, value)
    }

    fn list_meta_prefix(&self, prefix: &str) -> GoalsResult<Vec<(String, String)>> {
        self.0.list_state_meta_prefix(prefix)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hermes_goals::{GoalStore, GoalsError};

    fn open_holder() -> (tempfile::TempDir, StoreHolder) {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let holder = StoreHolder::open_own_db(&dir.path().join("state.db")).expect("open holder");
        (dir, holder)
    }

    #[test]
    fn cas_insert_once_and_exact_match() {
        let (_dir, holder) = open_holder();
        // Insert-if-absent wins exactly once.
        assert!(holder.replace_state_meta("goal:s1", None, "v1").unwrap());
        assert!(!holder.replace_state_meta("goal:s1", None, "v2").unwrap());
        assert_eq!(
            holder.get_state_meta("goal:s1").unwrap().as_deref(),
            Some("v1")
        );
        // Cas over the exact raw value lands; a stale token loses.
        assert!(
            !holder
                .replace_state_meta("goal:s1", Some("nope"), "v2")
                .unwrap()
        );
        assert!(
            holder
                .replace_state_meta("goal:s1", Some("v1"), "v2")
                .unwrap()
        );
        assert_eq!(
            holder.get_state_meta("goal:s1").unwrap().as_deref(),
            Some("v2")
        );
    }

    #[test]
    fn cas_lost_race_leaves_winner_value() {
        let (_dir, holder) = open_holder();
        holder.set_state_meta("goal:s1", "read-by-a").unwrap();
        // Writer B lands first; writer A's CAS over its stale read loses.
        holder.set_state_meta("goal:s1", "written-by-b").unwrap();
        assert!(
            !holder
                .replace_state_meta("goal:s1", Some("read-by-a"), "written-by-a")
                .unwrap()
        );
        assert_eq!(
            holder.get_state_meta("goal:s1").unwrap().as_deref(),
            Some("written-by-b")
        );
        // The same lost race at the GoalStore layer: GoalStore's
        // cas_write maps replace_meta == false to its typed Conflict
        // (goal_store.rs cas_write). Emulate its interleaving: read
        // the raw token, let another writer land, then CAS on the
        // stale token.
        let shared = Arc::new(holder);
        let goals = GoalStore::new(StateMetaHolder(shared.clone()));
        let created = goals.create_goal("s2", "ship it", 20, 1.0).unwrap();
        assert_eq!(created.goal, "ship it");
        let (_state, stale_raw) = goals.get_goal_raw("s2").unwrap().expect("goal exists");
        goals.pause_goal("s2", "other writer", 2.0).unwrap();
        assert!(
            !shared
                .replace_state_meta("goal:s2", Some(&stale_raw), "late write")
                .unwrap(),
            "stale raw token must lose the CAS"
        );
        assert_eq!(
            goals.get_goal("s2").unwrap().expect("goal exists").goal,
            "ship it"
        );
    }

    #[test]
    fn foreign_and_invalid_keys_refused() {
        let (_dir, holder) = open_holder();
        for key in [
            "state.db",
            "x/cron.db",
            "credentials.db",
            "",
            &"k".repeat(513),
        ] {
            assert!(
                holder.get_state_meta(key).is_err(),
                "get {key:?} must be refused"
            );
            assert!(
                holder.set_state_meta(key, "v").is_err(),
                "set {key:?} must be refused"
            );
            assert!(
                holder.replace_state_meta(key, None, "v").is_err(),
                "replace {key:?} must be refused"
            );
            assert!(
                holder.delete_state_meta(key).is_err(),
                "delete {key:?} must be refused"
            );
        }
        assert_eq!(
            holder.get_state_meta("goal:ok").unwrap(),
            None,
            "refused writes must land nothing"
        );
    }

    #[test]
    fn list_prefix_sorted_skips_null_and_delete() {
        let (_dir, holder) = open_holder();
        holder.set_state_meta("goal:b", "2").unwrap();
        holder.set_state_meta("goal:a", "1").unwrap();
        holder.set_state_meta("loop:a", "x").unwrap();
        holder
            .with_connection(|conn| {
                conn.execute(
                    "INSERT INTO state_meta (key, value) VALUES ('goal:nullrow', NULL)",
                    [],
                )?;
                Ok(())
            })
            .unwrap();
        assert_eq!(
            holder.list_state_meta_prefix("goal:").unwrap(),
            vec![
                ("goal:a".to_owned(), "1".to_owned()),
                ("goal:b".to_owned(), "2".to_owned()),
            ]
        );
        // NULL-valued row reads absent, like a missing key.
        assert_eq!(holder.get_state_meta("goal:nullrow").unwrap(), None);
        holder.delete_state_meta("goal:a").unwrap();
        assert_eq!(holder.get_state_meta("goal:a").unwrap(), None);
        assert_eq!(
            holder.list_state_meta_prefix("goal:").unwrap(),
            vec![("goal:b".to_owned(), "2".to_owned())]
        );
    }

    #[test]
    fn corrupt_row_surfaces_with_key_never_absent() {
        let (_dir, holder) = open_holder();
        holder
            .with_connection(|conn| {
                conn.execute(
                    "INSERT INTO state_meta (key, value) VALUES ('goal:bad', X'FFFE')",
                    [],
                )?;
                Ok(())
            })
            .unwrap();
        let err = holder
            .get_state_meta("goal:bad")
            .expect_err("blob value must surface as corrupt, not absent");
        assert!(
            err.to_string().contains("goal:bad"),
            "error must name the key, got {err}"
        );
        let err = holder
            .list_state_meta_prefix("goal:")
            .expect_err("list must surface the corrupt row");
        assert!(err.to_string().contains("goal:bad"), "got {err}");

        // Malformed JSON text is hermes-goals' Corrupt, keyed exactly.
        let shared = Arc::new(holder);
        shared.set_state_meta("goal:s9", "not json").unwrap();
        let goals = GoalStore::new(StateMetaHolder(shared));
        let err = goals.get_goal("s9").expect_err("corrupt JSON must error");
        assert!(
            matches!(&err, GoalsError::Corrupt { key, .. } if key == "goal:s9"),
            "expected Corrupt at goal:s9, got {err:?}"
        );
    }

    #[test]
    fn state_meta_holder_roundtrip_through_goal_store() {
        let (_dir, holder) = open_holder();
        let shared = Arc::new(holder);
        let goals = GoalStore::new(StateMetaHolder(shared.clone()));
        goals
            .create_goal("s1", "write the adapter", 20, 1.0)
            .unwrap();
        let bumped = goals.bump_turn("s1", 2.0).unwrap();
        assert_eq!(bumped.turns_used, 1);
        let raw = shared
            .get_state_meta("goal:s1")
            .unwrap()
            .expect("row exists");
        assert!(raw.contains("write the adapter"), "raw rows json: {raw}");
    }
}
