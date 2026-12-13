//! Skill usage ledger (`tools/skill_usage.py`), stored as JSON at
//! `<profile>/skills/.usage.json`. A separate lock protects fresh reads
//! and atomic writes. Readers see the last published snapshot.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::SkillsError;
use crate::atomic_write;
use crate::io_err;
use crate::profile_file_lock::ProfileFileLock;

/// One usage record; field names mirror Python's `_empty_record()` so an
/// existing `.usage.json` reads and writes interchangeably.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UsageRecord {
    #[serde(default)]
    pub created_by: Option<String>,
    #[serde(default)]
    pub use_count: u64,
    #[serde(default)]
    pub view_count: u64,
    #[serde(default)]
    pub last_used_at: Option<String>,
    #[serde(default)]
    pub last_viewed_at: Option<String>,
    #[serde(default)]
    pub patch_count: u64,
    #[serde(default)]
    pub patch_generation: u64,
    #[serde(default)]
    pub last_reused_patch_generation: u64,
    #[serde(default)]
    pub last_patched_at: Option<String>,
    #[serde(default)]
    pub created_at: Option<String>,
    #[serde(default = "default_state")]
    pub state: String,
    #[serde(default)]
    pub pinned: bool,
    /// User-declared lock (`hermes curator lock` upstream): autonomous
    /// passes must not change this skill. Additive JSON field; old
    /// ledgers without it read as unlocked.
    #[serde(default)]
    pub locked: bool,
    #[serde(default)]
    pub archived_at: Option<String>,
    #[serde(default)]
    pub first_seen_at: Option<String>,
}

fn default_state() -> String {
    "active".to_string()
}

impl UsageRecord {
    pub fn new(now_iso: String) -> Self {
        Self {
            created_by: None,
            use_count: 0,
            view_count: 0,
            last_used_at: None,
            last_viewed_at: None,
            patch_count: 0,
            patch_generation: 0,
            last_reused_patch_generation: 0,
            last_patched_at: None,
            created_at: Some(now_iso),
            state: default_state(),
            pinned: false,
            locked: false,
            archived_at: None,
            first_seen_at: None,
        }
    }

    /// Total use+view+patch events.
    pub fn activity_count(&self) -> u64 {
        self.use_count + self.view_count + self.patch_count
    }

    /// Newest use/view/patch timestamp (upstream
    /// `latest_activity_at`); `created_at` excluded so never-active
    /// skills stay distinguishable. Compared by parsed epoch when
    /// parseable, else lexicographically.
    pub fn last_activity_at(&self) -> Option<String> {
        let stamps = [
            self.last_used_at.as_deref(),
            self.last_viewed_at.as_deref(),
            self.last_patched_at.as_deref(),
        ]
        .into_iter()
        .flatten();
        stamps
            .max_by(|a, b| {
                crate::curator::parse_iso_epoch(a)
                    .cmp(&crate::curator::parse_iso_epoch(b))
                    .then_with(|| a.cmp(b))
            })
            .map(str::to_owned)
    }
}

/// Current UTC time as `YYYY-MM-DDTHH:MM:SSZ` (no clock crate needed).
pub fn now_iso() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    format_iso(secs)
}

pub(crate) fn format_iso(secs: i64) -> String {
    let days = secs.div_euclid(86_400);
    let tod = secs.rem_euclid(86_400);
    // Civil-from-days (Howard Hinnant's algorithm).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    format!(
        "{year:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        tod / 3600,
        (tod % 3600) / 60,
        tod % 60
    )
}

/// The usage ledger: in-memory map + owned JSON path, persisted atomically
/// on every mutation.
#[derive(Debug)]
pub struct UsageLedger {
    path: Option<PathBuf>,
    records: BTreeMap<String, UsageRecord>,
    write_lock: Option<ProfileFileLock>,
}

impl Clone for UsageLedger {
    fn clone(&self) -> Self {
        Self {
            path: self.path.clone(),
            records: self.records.clone(),
            write_lock: None,
        }
    }
}

impl UsageLedger {
    /// In-memory only (no file); mutations are not persisted.
    pub fn ephemeral() -> Self {
        Self {
            path: None,
            records: BTreeMap::new(),
            write_lock: None,
        }
    }

    /// Load from `path`. Missing file → empty. Corrupt JSON or a
    /// non-object top level → [`SkillsError::CorruptLedger`]; non-object
    /// records are dropped (Python parity). A UTF-8 BOM is tolerated.
    pub fn load(path: &Path) -> Result<Self, SkillsError> {
        let raw = Self::read_map(path)?;
        Ok(Self {
            path: Some(path.to_path_buf()),
            records: Self::decode_records(path, &raw)?,
            write_lock: None,
        })
    }

    fn read_map(path: &Path) -> Result<Map<String, Value>, SkillsError> {
        let text = match std::fs::read_to_string(path) {
            Ok(text) => text,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Map::new()),
            Err(error) => return Err(io_err(path, error)),
        };
        let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
        if text.trim().is_empty() {
            return Ok(Map::new());
        }
        match serde_json::from_str(text) {
            Ok(Value::Object(map)) => Ok(map),
            Ok(value) => Err(SkillsError::CorruptLedger {
                path: path.to_path_buf(),
                detail: format!(
                    "top level is {}, not an object",
                    Self::value_type_name(&value)
                ),
            }),
            Err(error) => Err(SkillsError::CorruptLedger {
                path: path.to_path_buf(),
                detail: error.to_string(),
            }),
        }
    }

    fn decode_records(
        path: &Path,
        raw: &Map<String, Value>,
    ) -> Result<BTreeMap<String, UsageRecord>, SkillsError> {
        raw.iter()
            .filter(|(_, value)| value.is_object())
            .map(|(name, value)| {
                let record = serde_json::from_value(value.clone()).map_err(|error| {
                    SkillsError::CorruptLedger {
                        path: path.to_path_buf(),
                        detail: format!("invalid record for {name:?}: {error}"),
                    }
                })?;
                Ok((name.clone(), record))
            })
            .collect()
    }

    /// Check the latest ledger and perform a local file operation while
    /// holding the same lock as its mutators. Each mutator still publishes
    /// atomically and returns its own error. Do not take another profile
    /// lock or call a model while the callback runs.
    pub fn with_write_lock<T>(
        &mut self,
        edit: impl FnOnce(&mut Self) -> T,
    ) -> Result<T, SkillsError> {
        let Some(path) = self.path.as_deref().filter(|_| self.write_lock.is_none()) else {
            return Ok(edit(self));
        };
        let lock = ProfileFileLock::acquire(path).map_err(|error| io_err(path, error))?;
        let mut current = Self::load(path)?;
        current.write_lock = Some(lock);
        let outcome = edit(&mut current);
        self.records = current.records;
        Ok(outcome)
    }

    /// Read the latest ledger under its write lock, run a synchronous edit,
    /// and publish any changes together. Mutators on the supplied ledger
    /// edit the transaction's in-memory copy. Do not acquire another profile
    /// lock or call a model from the callback.
    pub fn update<T>(&mut self, edit: impl FnOnce(&mut Self) -> T) -> Result<T, SkillsError> {
        let Some(path) = &self.path else {
            return Ok(edit(self));
        };
        let _lock = self
            .write_lock
            .is_none()
            .then(|| ProfileFileLock::acquire(path).map_err(|error| io_err(path, error)))
            .transpose()?;
        let raw = Self::read_map(path)?;
        let before = Self::decode_records(path, &raw)?;
        let mut current = Self {
            path: None,
            records: before.clone(),
            write_lock: None,
        };
        let outcome = edit(&mut current);
        if current.records != before {
            Self::publish(path, raw, &before, &current.records)?;
        }
        self.records = current.records;
        Ok(outcome)
    }

    fn publish(
        path: &Path,
        mut raw: Map<String, Value>,
        before: &BTreeMap<String, UsageRecord>,
        after: &BTreeMap<String, UsageRecord>,
    ) -> Result<(), SkillsError> {
        let encode_error = |error| {
            io_err(
                path,
                std::io::Error::new(std::io::ErrorKind::InvalidData, error),
            )
        };
        for name in before.keys().filter(|name| !after.contains_key(*name)) {
            raw.remove(name);
        }
        for (name, record) in after {
            let old = before.get(name);
            if old == Some(record) {
                continue;
            }
            // Older and newer Hermes versions may store fields we don't know.
            // Keep those fields and the original representation of untouched fields.
            let fields = serde_json::to_value(record).map_err(encode_error)?;
            if let (Some(old), Some(row)) = (old, raw.get_mut(name).and_then(Value::as_object_mut))
            {
                let old = serde_json::to_value(old).map_err(encode_error)?;
                row.extend(
                    fields
                        .as_object()
                        .expect("usage record serializes as an object")
                        .iter()
                        .filter(|(field, value)| old.get(*field) != Some(*value))
                        .map(|(field, value)| (field.clone(), value.clone())),
                );
            } else {
                raw.insert(name.clone(), fields);
            }
        }
        let data = serde_json::to_vec_pretty(&raw).map_err(encode_error)?;
        atomic_write(path, &data)
    }

    /// Publish a staged whole-ledger restore beside its destination, using
    /// the same lock as usage and lifecycle updates.
    pub fn publish_staged(staged: &Path, destination: &Path) -> Result<(), SkillsError> {
        crate::profile_file_lock::publish_staged(staged, destination)
            .map_err(|error| io_err(destination, error))
    }

    fn value_type_name(v: &serde_json::Value) -> &'static str {
        match v {
            serde_json::Value::Null => "null",
            serde_json::Value::Bool(_) => "bool",
            serde_json::Value::Number(_) => "number",
            serde_json::Value::String(_) => "string",
            serde_json::Value::Array(_) => "array",
            serde_json::Value::Object(_) => "object",
        }
    }

    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    pub fn get(&self, name: &str) -> Option<&UsageRecord> {
        self.records.get(name)
    }

    pub fn all(&self) -> &BTreeMap<String, UsageRecord> {
        &self.records
    }

    fn entry_mut(&mut self, name: &str) -> &mut UsageRecord {
        self.records
            .entry(name.to_string())
            .or_insert_with(|| UsageRecord::new(now_iso()))
    }

    /// Bump `view_count` + `last_viewed_at`, then persist.
    pub fn bump_view(&mut self, name: &str) -> Result<(), SkillsError> {
        self.update(|ledger| {
            let rec = ledger.entry_mut(name);
            rec.view_count += 1;
            rec.last_viewed_at = Some(now_iso());
        })
    }

    /// Bump use count and record the patch generation that was reused.
    /// Returns whether this skill had been used before.
    pub fn bump_use(&mut self, name: &str) -> Result<bool, SkillsError> {
        self.update(|ledger| {
            let rec = ledger.entry_mut(name);
            let reused = rec.use_count > 0;
            rec.use_count += 1;
            rec.last_used_at = Some(now_iso());
            rec.last_reused_patch_generation = rec.patch_generation;
            reused
        })
    }

    /// Bump `patch_count` and `patch_generation` and stamp `last_patched_at`.
    pub fn bump_patch(&mut self, name: &str) -> Result<(), SkillsError> {
        self.update(|ledger| {
            let rec = ledger.entry_mut(name);
            rec.patch_count += 1;
            rec.patch_generation += 1;
            rec.last_patched_at = Some(now_iso());
        })
    }

    /// Record creation provenance and time. Provenance is supplied by the caller.
    pub fn record_created(
        &mut self,
        name: &str,
        created_by: Option<&str>,
    ) -> Result<(), SkillsError> {
        self.update(|ledger| {
            let rec = ledger.entry_mut(name);
            rec.created_by = created_by.map(str::to_owned);
            rec.created_at = Some(now_iso());
        })
    }

    /// Set an agent-created skill's lifecycle state. A transition to archived
    /// stamps `archived_at`; active clears it and stale leaves it untouched.
    pub fn set_state(
        &mut self,
        name: &str,
        state: &str,
        now_iso: &str,
    ) -> Result<bool, SkillsError> {
        if !matches!(state, "active" | "stale" | "archived") {
            return Ok(false);
        }
        self.update(|ledger| {
            let Some(rec) = ledger.agent_record_mut(name) else {
                return false;
            };
            if rec.state != state {
                rec.state = state.to_owned();
                if state != "stale" {
                    rec.archived_at = (state == "archived").then(|| now_iso.to_owned());
                }
            }
            true
        })
    }

    /// Set the pinned flag of an agent-created skill.
    pub fn set_pinned(&mut self, name: &str, pinned: bool) -> Result<bool, SkillsError> {
        self.update(|ledger| {
            let Some(rec) = ledger.agent_record_mut(name) else {
                return false;
            };
            rec.pinned = pinned;
            true
        })
    }

    fn agent_record_mut(&mut self, name: &str) -> Option<&mut UsageRecord> {
        self.records
            .get_mut(name)
            .filter(|rec| rec.created_by.as_deref() == Some("agent"))
    }

    /// Set the locked flag of any skill, creating a baseline record as needed.
    pub fn set_locked(&mut self, name: &str, locked: bool) -> Result<bool, SkillsError> {
        self.update(|ledger| {
            ledger.entry_mut(name).locked = locked;
            true
        })
    }

    /// Insert a baseline record anchored now, only when absent.
    pub fn seed_record_if_missing(
        &mut self,
        name: &str,
        now_iso: &str,
    ) -> Result<bool, SkillsError> {
        self.update(|ledger| {
            if name.is_empty() || ledger.records.contains_key(name) {
                return false;
            }
            let mut rec = UsageRecord::new(now_iso.to_owned());
            rec.first_seen_at = Some(now_iso.to_owned());
            ledger.records.insert(name.to_owned(), rec);
            true
        })
    }

    /// Start a skill's inactivity clock now and reactivate it if stale.
    pub fn reanchor_clock(&mut self, name: &str, now_iso: &str) -> Result<bool, SkillsError> {
        self.update(|ledger| {
            let Some(rec) = ledger.records.get_mut(name) else {
                return false;
            };
            rec.created_at = Some(now_iso.to_owned());
            rec.first_seen_at = Some(now_iso.to_owned());
            if rec.state == "stale" {
                rec.state = "active".to_owned();
            }
            true
        })
    }

    /// Drop a skill's entire record. Returns whether it was present.
    pub fn forget(&mut self, name: &str) -> Result<bool, SkillsError> {
        self.update(|ledger| ledger.records.remove(name).is_some())
    }

    /// Names carrying `locked: true`, sorted (upstream
    /// `locked_skill_names`).
    pub fn locked_skill_names(&self) -> Vec<String> {
        self.records
            .iter()
            .filter(|(_, rec)| rec.locked)
            .map(|(name, _)| name.clone())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::profile_file_lock::tests::{TEST_ACTION, TEST_PATH, Worker, wait_for_start};

    #[test]
    fn ledger_writer_process() {
        let Some(path) = std::env::var_os(TEST_PATH) else {
            return;
        };
        let mut ledger = UsageLedger::load(Path::new(&path)).unwrap();
        wait_for_start();
        match std::env::var(TEST_ACTION).unwrap().as_str() {
            "pin" => assert!(ledger.set_pinned("one", true).unwrap()),
            "count" => {
                ledger.bump_use("one").unwrap();
                ledger.bump_patch("one").unwrap();
            }
            _ => unreachable!(),
        }
    }

    #[test]
    fn simultaneous_pin_and_counters_preserve_each_change() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(".usage.json");
        std::fs::write(
            &path,
            r#"{"one":{"created_by":"agent","plugin":{"keep":true}},"legacy":3}"#,
        )
        .unwrap();
        let test = "ledger::tests::ledger_writer_process";
        let mut pin = Worker::spawn(test, &path, "pin");
        let mut first = Worker::spawn(test, &path, "count");
        let mut second = Worker::spawn(test, &path, "count");
        pin.wait_ready();
        first.wait_ready();
        second.wait_ready();

        let mut ledger = UsageLedger::load(&path).unwrap();
        ledger.set_locked("one", true).unwrap();
        ledger
            .set_state("one", "archived", "2026-12-13T00:00:00Z")
            .unwrap();
        pin.start();
        first.start();
        second.start();
        assert!(pin.finish().success());
        assert!(first.finish().success());
        assert!(second.finish().success());
        let final_ledger = UsageLedger::load(&path).unwrap();
        let record = final_ledger.get("one").unwrap();
        assert!(record.pinned);
        assert!(record.locked);
        assert_eq!(record.state, "archived");
        assert_eq!(record.use_count, 2);
        assert_eq!(record.patch_count, 2);
        let raw: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(raw["one"]["plugin"]["keep"], true);
        assert_eq!(raw["legacy"], 3);
    }

    #[test]
    fn invalid_flag_in_an_object_refuses_to_replace_the_ledger() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(".usage.json");
        let mut stale = UsageLedger::load(&path).unwrap();
        let damaged = r#"{"one":{"locked":"unrecognized"}}"#;
        std::fs::write(&path, damaged).unwrap();
        assert!(matches!(
            stale.bump_patch("one"),
            Err(SkillsError::CorruptLedger { .. })
        ));
        assert_eq!(std::fs::read_to_string(path).unwrap(), damaged);
    }

    #[test]
    fn iso_format_known_epochs() {
        assert_eq!(format_iso(0), "1970-01-01T00:00:00Z");
        assert_eq!(format_iso(1_700_000_000), "2023-11-14T22:13:20Z");
        assert_eq!(format_iso(951_782_400), "2000-02-29T00:00:00Z");
    }
}
