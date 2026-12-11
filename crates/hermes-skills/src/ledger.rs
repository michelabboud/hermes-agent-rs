//! Skill usage ledger (`tools/skill_usage.py`): a JSON sidecar keyed by
//! skill name (Python: `<profile>/skills/.usage.json`). This crate owns
//! that file only; writes are atomic (tempfile + rename). Python's
//! cross-process flock is not ported — callers serialize access, matching
//! the single-writer profile model. Deviation: a corrupt ledger is an
//! error here ([`SkillsError::CorruptLedger`]) instead of Python's silent
//! empty map, so damage is never overwritten unnoticed. A missing file is
//! an empty ledger.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::SkillsError;
use crate::atomic_write;
use crate::io_err;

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
#[derive(Debug, Clone)]
pub struct UsageLedger {
    path: Option<PathBuf>,
    records: BTreeMap<String, UsageRecord>,
}

impl UsageLedger {
    /// In-memory only (no file); mutations are not persisted.
    pub fn ephemeral() -> Self {
        Self {
            path: None,
            records: BTreeMap::new(),
        }
    }

    /// Load from `path`. Missing file → empty. Corrupt JSON or a
    /// non-object top level → [`SkillsError::CorruptLedger`]; non-object
    /// records are dropped (Python parity). A UTF-8 BOM is tolerated.
    pub fn load(path: &Path) -> Result<Self, SkillsError> {
        let mut ledger = Self {
            path: Some(path.to_path_buf()),
            records: BTreeMap::new(),
        };
        if !path.exists() {
            return Ok(ledger);
        }
        let text = std::fs::read_to_string(path).map_err(|e| io_err(path, e))?;
        let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
        if text.trim().is_empty() {
            return Ok(ledger);
        }
        let value: serde_json::Value =
            serde_json::from_str(text).map_err(|e| SkillsError::CorruptLedger {
                path: path.to_path_buf(),
                detail: e.to_string(),
            })?;
        let Some(map) = value.as_object() else {
            return Err(SkillsError::CorruptLedger {
                path: path.to_path_buf(),
                detail: format!(
                    "top level is {}, not an object",
                    Self::value_type_name(&value)
                ),
            });
        };
        for (k, v) in map {
            if let Ok(rec) = serde_json::from_value::<UsageRecord>(v.clone()) {
                ledger.records.insert(k.clone(), rec);
            }
        }
        Ok(ledger)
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
        let now = now_iso();
        let rec = self.entry_mut(name);
        rec.view_count += 1;
        rec.last_viewed_at = Some(now);
        self.save()
    }

    /// Bump `use_count` + `last_used_at`, stamp the current patch
    /// generation, then persist. Returns whether the skill had been used
    /// before (`reused`, Python parity).
    pub fn bump_use(&mut self, name: &str) -> Result<bool, SkillsError> {
        let now = now_iso();
        let rec = self.entry_mut(name);
        let reused = rec.use_count > 0;
        rec.use_count += 1;
        rec.last_used_at = Some(now);
        rec.last_reused_patch_generation = rec.patch_generation;
        self.save()?;
        Ok(reused)
    }

    /// Bump `patch_count` + `patch_generation` + `last_patched_at`.
    pub fn bump_patch(&mut self, name: &str) -> Result<(), SkillsError> {
        let now = now_iso();
        let rec = self.entry_mut(name);
        rec.patch_count += 1;
        rec.patch_generation += 1;
        rec.last_patched_at = Some(now);
        self.save()
    }

    /// Record creation provenance (`created_by: "agent"` for agent-created
    /// skills; never inferred from location) + `created_at`.
    pub fn record_created(
        &mut self,
        name: &str,
        created_by: Option<&str>,
    ) -> Result<(), SkillsError> {
        let now = now_iso();
        let rec = self.entry_mut(name);
        rec.created_by = created_by.map(str::to_string);
        rec.created_at = Some(now);
        self.save()
    }

    /// Set lifecycle state (`active`/`stale`/`archived`, upstream
    /// `set_state` minus lifecycle-hook emission — no hook bus in
    /// this crate). Curation-gated: only agent-created records are
    /// mutable here; returns whether the write landed. `archived_at`
    /// is stamped exactly when transitioning to `archived` and
    /// cleared on `active`; `stale` leaves it untouched.
    pub fn set_state(
        &mut self,
        name: &str,
        state: &str,
        now_iso: &str,
    ) -> Result<bool, SkillsError> {
        if !matches!(state, "active" | "stale" | "archived") {
            return Ok(false);
        }
        let Some(rec) = self.records.get_mut(name) else {
            return Ok(false);
        };
        if rec.created_by.as_deref() != Some("agent") {
            return Ok(false);
        }
        if rec.state != state {
            rec.state = state.to_owned();
            if state != "stale" {
                rec.archived_at = if state == "archived" {
                    Some(now_iso.to_owned())
                } else {
                    None
                };
            }
        }
        self.save()?;
        Ok(true)
    }

    /// Set the pinned flag (upstream `set_pinned`, curation-gated to
    /// agent-created records). Returns whether the write landed.
    pub fn set_pinned(&mut self, name: &str, pinned: bool) -> Result<bool, SkillsError> {
        let Some(rec) = self.records.get_mut(name) else {
            return Ok(false);
        };
        if rec.created_by.as_deref() != Some("agent") {
            return Ok(false);
        }
        rec.pinned = pinned;
        self.save()?;
        Ok(true)
    }

    /// Set the locked flag (upstream `set_locked`; NOT curation-gated
    /// — any skill may be locked). Creates a baseline record when
    /// absent (upstream `_mutate` setdefault parity). Returns whether
    /// the write landed.
    pub fn set_locked(&mut self, name: &str, locked: bool) -> Result<bool, SkillsError> {
        let rec = self.entry_mut(name);
        rec.locked = locked;
        self.save()?;
        Ok(true)
    }

    /// Insert a baseline record anchored now, only when absent
    /// (upstream `seed_record_if_missing`). Returns whether inserted.
    pub fn seed_record_if_missing(
        &mut self,
        name: &str,
        now_iso: &str,
    ) -> Result<bool, SkillsError> {
        if name.is_empty() || self.records.contains_key(name) {
            return Ok(false);
        }
        let mut rec = UsageRecord::new(now_iso.to_owned());
        rec.first_seen_at = Some(now_iso.to_owned());
        self.records.insert(name.to_owned(), rec);
        self.save()?;
        Ok(true)
    }

    /// Start a skill's inactivity clock now, once (upstream
    /// `reanchor_clock`): `created_at` and `first_seen_at` become
    /// `now_iso`, and a `stale` record reactivates. Absent records
    /// are not created. Returns whether the write landed.
    pub fn reanchor_clock(&mut self, name: &str, now_iso: &str) -> Result<bool, SkillsError> {
        let Some(rec) = self.records.get_mut(name) else {
            return Ok(false);
        };
        rec.created_at = Some(now_iso.to_owned());
        rec.first_seen_at = Some(now_iso.to_owned());
        if rec.state == "stale" {
            rec.state = "active".to_owned();
        }
        self.save()?;
        Ok(true)
    }

    /// Drop a skill's record entirely (upstream `forget`, called after a
    /// hard delete). Returns whether a record was present.
    pub fn forget(&mut self, name: &str) -> Result<bool, SkillsError> {
        let removed = self.records.remove(name).is_some();
        if removed {
            self.save()?;
        }
        Ok(removed)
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

    /// Persist the whole map atomically (pretty JSON, sorted keys).
    /// No-op for an ephemeral ledger.
    pub fn save(&self) -> Result<(), SkillsError> {
        let Some(path) = &self.path else {
            return Ok(());
        };
        let data = serde_json::to_string_pretty(&self.records).map_err(|e| {
            io_err(
                path,
                std::io::Error::new(std::io::ErrorKind::InvalidData, e),
            )
        })?;
        atomic_write(path, data.as_bytes())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iso_format_known_epochs() {
        assert_eq!(format_iso(0), "1970-01-01T00:00:00Z");
        assert_eq!(format_iso(1_700_000_000), "2023-11-14T22:13:20Z");
        assert_eq!(format_iso(951_782_400), "2000-02-29T00:00:00Z");
    }
}
