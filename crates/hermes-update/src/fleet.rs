//! Fleet registry: known Hermes instances recorded by the updater.
//!
//! One JSON file (`fleet.json`) in the caller-provided update
//! directory listing instances (id, home path, version, last seen).
//! Writes are atomic (temp + rename + fsync); a torn file is a
//! typed error on read, never a panic, and a missing file reads as
//! an empty fleet. Port of the fleet *inventory* half of Python
//! `update_inventory.py` / `update_fleet_scope.py` (restart
//! verification itself lives with the fleet-restart owner, W5-B
//! service units and beyond).

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::durable::{durable_write_bytes, now_unix_secs};
use crate::error::{UpdateError, UpdateResult};

/// Fleet registry file name inside the update directory.
pub const FLEET_FILENAME: &str = "fleet.json";

/// One known instance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FleetInstance {
    pub id: String,
    pub home_path: PathBuf,
    pub version: String,
    /// Unix seconds when this instance was last seen/touched.
    pub last_seen_unix: u64,
}

/// JSON-file fleet registry.
#[derive(Debug, Clone)]
pub struct FleetRegistry {
    path: PathBuf,
}

impl FleetRegistry {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    /// Registry in the given update directory (`fleet.json`).
    pub fn in_dir(dir: &Path) -> Self {
        Self::new(dir.join(FLEET_FILENAME))
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Load the fleet. Missing file = empty fleet; malformed JSON
    /// is a typed error.
    pub fn list(&self) -> UpdateResult<Vec<FleetInstance>> {
        match std::fs::read(&self.path) {
            Ok(bytes) => {
                let text = String::from_utf8_lossy(&bytes);
                if text.trim().is_empty() {
                    return Ok(Vec::new());
                }
                serde_json::from_str::<Vec<FleetInstance>>(&text).map_err(|e| {
                    UpdateError::MalformedData {
                        path: self.path.clone(),
                        detail: format!("fleet registry parse: {e}"),
                    }
                })
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Vec::new()),
            Err(e) => Err(UpdateError::io(self.path.clone(), e)),
        }
    }

    fn save(&self, instances: &[FleetInstance]) -> UpdateResult<()> {
        let json =
            serde_json::to_string_pretty(instances).map_err(|e| UpdateError::MalformedData {
                path: self.path.clone(),
                detail: format!("fleet registry serialize: {e}"),
            })?;
        durable_write_bytes(&self.path, format!("{json}\n").as_bytes())
    }

    /// Insert or replace the instance with the same `id`.
    pub fn add(&self, instance: FleetInstance) -> UpdateResult<FleetInstance> {
        let mut instances = self.list()?;
        if let Some(existing) = instances.iter_mut().find(|i| i.id == instance.id) {
            *existing = instance.clone();
        } else {
            instances.push(instance.clone());
        }
        self.save(&instances)?;
        Ok(instance)
    }

    /// Bump `last_seen_unix` for `id` to `now_unix`. Returns `false`
    /// when the id is unknown (no file write happens).
    pub fn touch(&self, id: &str, now_unix: u64) -> UpdateResult<bool> {
        let mut instances = self.list()?;
        let Some(entry) = instances.iter_mut().find(|i| i.id == id) else {
            return Ok(false);
        };
        entry.last_seen_unix = now_unix;
        self.save(&instances)?;
        Ok(true)
    }

    /// Touch with the wall clock (see [`FleetRegistry::touch`]).
    pub fn touch_now(&self, id: &str) -> UpdateResult<bool> {
        self.touch(id, now_unix_secs())
    }

    /// Remove entries last seen more than `max_age_secs` before
    /// `now_unix`. Entries with future timestamps are kept.
    /// Returns the number removed.
    pub fn prune_stale(&self, now_unix: u64, max_age_secs: u64) -> UpdateResult<usize> {
        let instances = self.list()?;
        let total = instances.len();
        let kept: Vec<FleetInstance> = instances
            .into_iter()
            .filter(|i| now_unix < i.last_seen_unix || now_unix - i.last_seen_unix <= max_age_secs)
            .collect();
        let removed = total - kept.len();
        if removed > 0 {
            self.save(&kept)?;
        }
        Ok(removed)
    }

    /// Remove one instance by id. Returns whether it existed.
    pub fn remove(&self, id: &str) -> UpdateResult<bool> {
        let mut instances = self.list()?;
        let before = instances.len();
        instances.retain(|i| i.id != id);
        if instances.len() == before {
            return Ok(false);
        }
        self.save(&instances)?;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn instance(id: &str, version: &str, last_seen: u64) -> FleetInstance {
        FleetInstance {
            id: id.into(),
            home_path: PathBuf::from(format!("/tmp/hermes-{id}")),
            version: version.into(),
            last_seen_unix: last_seen,
        }
    }

    #[test]
    fn missing_file_reads_as_empty_fleet() {
        let dir = tempfile::tempdir().expect("tempdir");
        let fleet = FleetRegistry::in_dir(dir.path());
        assert!(fleet.list().expect("list").is_empty());
        assert!(!fleet.touch("ghost", 10).expect("touch missing"));
    }

    #[test]
    fn add_list_roundtrip_and_replace_by_id() {
        let dir = tempfile::tempdir().expect("tempdir");
        let fleet = FleetRegistry::in_dir(dir.path());
        fleet.add(instance("alpha", "1.2.3", 100)).expect("add");
        fleet.add(instance("beta", "1.2.3", 200)).expect("add");
        let listed = fleet.list().expect("list");
        assert_eq!(listed.len(), 2);
        assert_eq!(listed[0].home_path, PathBuf::from("/tmp/hermes-alpha"));
        // Same id replaces (version bump), does not duplicate.
        fleet.add(instance("alpha", "1.3.0", 300)).expect("replace");
        let listed = fleet.list().expect("list");
        assert_eq!(listed.len(), 2);
        let alpha = listed.iter().find(|i| i.id == "alpha").expect("alpha");
        assert_eq!(alpha.version, "1.3.0");
        assert_eq!(alpha.last_seen_unix, 300);
    }

    #[test]
    fn touch_updates_last_seen_only_for_known_ids() {
        let dir = tempfile::tempdir().expect("tempdir");
        let fleet = FleetRegistry::in_dir(dir.path());
        fleet.add(instance("alpha", "1.0.0", 100)).expect("add");
        assert!(fleet.touch("alpha", 500).expect("touch known"));
        assert!(!fleet.touch("nope", 500).expect("touch unknown"));
        let listed = fleet.list().expect("list");
        assert_eq!(listed[0].last_seen_unix, 500);
    }

    #[test]
    fn prune_stale_removes_only_old_entries() {
        let dir = tempfile::tempdir().expect("tempdir");
        let fleet = FleetRegistry::in_dir(dir.path());
        fleet.add(instance("old", "1.0.0", 1_000)).expect("add old");
        fleet
            .add(instance("fresh", "1.0.0", 9_500))
            .expect("add fresh");
        fleet
            .add(instance("future", "1.0.0", 20_000))
            .expect("add future");
        // now=10_000, max age 1_000: old (age 9_000) pruned only.
        let removed = fleet.prune_stale(10_000, 1_000).expect("prune");
        assert_eq!(removed, 1);
        let listed = fleet.list().expect("list");
        let ids: Vec<&str> = listed.iter().map(|i| i.id.as_str()).collect();
        assert_eq!(ids, vec!["fresh", "future"]);
        // Idempotent second prune.
        assert_eq!(fleet.prune_stale(10_000, 1_000).expect("prune2"), 0);
    }

    #[test]
    fn prune_boundary_age_equal_to_max_is_kept() {
        let dir = tempfile::tempdir().expect("tempdir");
        let fleet = FleetRegistry::in_dir(dir.path());
        fleet.add(instance("edge", "1.0.0", 9_000)).expect("add");
        assert_eq!(fleet.prune_stale(10_000, 1_000).expect("prune"), 0);
        assert_eq!(fleet.list().expect("list").len(), 1);
    }

    #[test]
    fn remove_reports_existence() {
        let dir = tempfile::tempdir().expect("tempdir");
        let fleet = FleetRegistry::in_dir(dir.path());
        fleet.add(instance("alpha", "1.0.0", 1)).expect("add");
        assert!(fleet.remove("alpha").expect("remove"));
        assert!(!fleet.remove("alpha").expect("remove again"));
        assert!(fleet.list().expect("list").is_empty());
    }

    #[test]
    fn malformed_fleet_file_is_typed_error_not_panic() {
        let dir = tempfile::tempdir().expect("tempdir");
        let fleet = FleetRegistry::in_dir(dir.path());
        std::fs::write(fleet.path(), b"{\"not\":\"a fleet\"").expect("seed");
        let err = fleet.list().expect_err("malformed must err");
        assert!(matches!(err, UpdateError::MalformedData { .. }), "{err:?}");
    }
}
