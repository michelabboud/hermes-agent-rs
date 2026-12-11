//! Deterministic curator transitions (upstream
//! `agent/curator.py::apply_automatic_transitions`, prune-only): move
//! agent-created skills between `active`/`stale`/`archived` by latest
//! activity. No LLM pass lives here — consolidation stays unwired
//! and honest at the call site.
//!
//! Deviations from upstream, all documented:
//! - Candidates are ledger records with `created_by == "agent"` only.
//!   Upstream also seeds agent-created skills that have no record yet;
//!   this build has no provenance marker beyond the ledger's
//!   `created_by`, so unpersisted seeding is deferred (discovered-only
//!   skills are never seeded).
//! - Archive moves the skill directory to `<skills_root>/.archive/`
//!   (flattened by skill name, timestamp suffix on collision) and
//!   flips the ledger state — but writes no mutation-audit ledger
//!   entry (no `skill_ledger` in this build) and does not touch the
//!   destination mtime (no utime without a new dependency).
//!   TODO(proto): audit ledger + utime with the snapshot follow-up.
//! - `PROTECTED_BUILTINS` ("plan", upstream curator prompt rule) is
//!   never archived here even if a stale agent record names it.

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};

use crate::SkillsError;
use crate::discovery::{RootTier, SkillEntry};
use crate::ledger::{UsageLedger, format_iso};

/// Skills never archived by transitions (upstream protected builtins).
pub const PROTECTED_BUILTINS: &[&str] = &["plan"];

/// Counters for one transitions pass (upstream counter dict keys).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TransitionCounts {
    pub marked_stale: usize,
    pub archived: usize,
    pub reactivated: usize,
    pub checked: usize,
    pub seeded: usize,
}

/// Outcome of [`apply_automatic_transitions`]: counts plus the names
/// acted on (or that would be acted on, when `dry_run`) and any
/// archive-move failures (state left untouched for those).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TransitionOutcome {
    pub counts: TransitionCounts,
    pub stale_names: Vec<String>,
    pub archived_names: Vec<String>,
    pub reactivated_names: Vec<String>,
    pub reanchored_names: Vec<String>,
    pub errors: Vec<String>,
}

/// Parse `YYYY-MM-DDTHH:MM:SS` (optional fractional seconds, optional
/// `Z` or `±HH:MM` offset) to epoch seconds. Naive stamps are treated
/// as UTC (upstream `_parse_iso_timestamp` parity for ledger stamps,
/// which this crate writes in UTC `Z` form anyway).
pub(crate) fn parse_iso_epoch(text: &str) -> Option<i64> {
    let text = text.trim();
    let (naive, offset_secs) = if let Some(stripped) = text.strip_suffix('Z') {
        (stripped, 0i64)
    } else if let Some(pos) = text.rfind(['+', '-']) {
        // Offset only when it follows the time part.
        if pos > 10 {
            let sign = if text.as_bytes()[pos] == b'-' { -1 } else { 1 };
            let off = &text[pos + 1..];
            let mut parts = off.split(':');
            let hours: i64 = parts.next()?.parse().ok()?;
            let minutes: i64 = parts.next().and_then(|m| m.parse().ok()).unwrap_or(0);
            (&text[..pos], sign * (hours * 3600 + minutes * 60))
        } else {
            (text, 0)
        }
    } else {
        (text, 0)
    };
    let (date, time) = naive.split_once('T').or_else(|| naive.split_once(' '))?;
    let mut dparts = date.split('-');
    let year: i64 = dparts.next()?.parse().ok()?;
    let month: u32 = dparts.next()?.parse().ok()?;
    let day: u32 = dparts.next()?.parse().ok()?;
    if dparts.next().is_some() || !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    let time_main = time.split('.').next().unwrap_or(time);
    let mut tparts = time_main.split(':');
    let hour: i64 = tparts.next()?.parse().ok()?;
    let minute: i64 = tparts.next()?.parse().ok()?;
    let second: i64 = tparts.next().and_then(|s| s.parse().ok()).unwrap_or(0);
    if hour > 23 || minute > 59 || second > 60 {
        return None;
    }
    // Days-from-civil (Howard Hinnant).
    let y = if month <= 2 { year - 1 } else { year };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = if month > 2 { month - 3 } else { month + 9 } as i64;
    let doy = (153 * mp + 2) / 5 + day as i64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    Some(days * 86_400 + hour * 3_600 + minute * 60 + second - offset_secs)
}

/// Move a skill directory into `<skills_root>/.archive/<name>`
/// (flattened; `<dirname>-<YYYYMMDDHHMMSS>` on collision, upstream
/// `archive_skill`). Rename first; cross-device falls back to a
/// recursive copy + remove. Returns the destination.
pub fn archive_skill_dir(
    entry: &SkillEntry,
    skills_root: &Path,
    now_epoch: i64,
) -> Result<PathBuf, String> {
    let archive_root = skills_root.join(".archive");
    std::fs::create_dir_all(&archive_root).map_err(|e| {
        format!(
            "failed to create archive dir {}: {e}",
            archive_root.display()
        )
    })?;
    let mut dest = archive_root.join(&entry.name);
    if dest.exists() {
        let stamp = format_iso(now_epoch)
            .chars()
            .filter(|c| c.is_ascii_digit())
            .take(14)
            .collect::<String>();
        let dir_name = entry
            .dir
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| entry.name.clone());
        dest = archive_root.join(format!("{dir_name}-{stamp}"));
    }
    move_dir(&entry.dir, &dest)?;
    Ok(dest)
}

fn move_dir(src: &Path, dest: &Path) -> Result<(), String> {
    match std::fs::rename(src, dest) {
        Ok(()) => Ok(()),
        Err(_) => copy_recursive(src, dest)
            .and_then(|()| std::fs::remove_dir_all(src).map_err(|e| e.to_string()))
            .map_err(|e| {
                format!(
                    "failed to move {} to {}: {e}",
                    src.display(),
                    dest.display()
                )
            }),
    }
}

fn copy_recursive(src: &Path, dest: &Path) -> Result<(), String> {
    std::fs::create_dir_all(dest).map_err(|e| e.to_string())?;
    for entry in std::fs::read_dir(src).map_err(|e| e.to_string())? {
        let entry = entry.map_err(|e| e.to_string())?;
        let from = entry.path();
        let to = dest.join(entry.file_name());
        if from.is_dir() && !from.is_symlink() {
            copy_recursive(&from, &to)?;
        } else {
            std::fs::copy(&from, &to).map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

/// Apply the deterministic transitions (upstream algorithm,
/// curator.py:210-264). `discovered` supplies tier + directory per
/// skill; `protected` names (e.g. cron-referenced) are treated as
/// pinned. With `dry_run`, nothing is mutated or moved — the outcome
/// reports what would happen. Ledger mutations persist via the
/// ledger's own atomic save (no-op for ephemeral/dry-run clones).
#[allow(clippy::too_many_arguments)]
pub fn apply_automatic_transitions(
    ledger: &mut UsageLedger,
    discovered: &[SkillEntry],
    protected: &HashSet<String>,
    skills_root: &Path,
    now_epoch: i64,
    stale_days: u64,
    archive_days: u64,
    dry_run: bool,
) -> Result<TransitionOutcome, SkillsError> {
    let now_iso = format_iso(now_epoch);
    let stale_cutoff = now_epoch - stale_days as i64 * 86_400;
    let archive_cutoff = now_epoch - archive_days as i64 * 86_400;
    let by_name: BTreeMap<&str, &SkillEntry> =
        discovered.iter().map(|e| (e.name.as_str(), e)).collect();
    let locked_names: HashSet<String> = ledger.locked_skill_names().into_iter().collect();

    // Snapshot candidate rows first: mutations below change the map.
    #[derive(Clone)]
    struct Row {
        name: String,
        state: String,
        pinned: bool,
        locked: bool,
        protected: bool,
        tier: Option<RootTier>,
        use_count: u64,
        last_activity: Option<String>,
        created_at: Option<String>,
        first_seen_at: Option<String>,
    }
    let mut rows: Vec<Row> = Vec::new();
    for (name, rec) in ledger.all() {
        if rec.created_by.as_deref() != Some("agent") {
            continue;
        }
        let entry = by_name.get(name.as_str()).copied();
        rows.push(Row {
            name: name.clone(),
            state: rec.state.clone(),
            pinned: rec.pinned,
            locked: rec.locked || locked_names.contains(name),
            protected: protected.contains(name),
            tier: entry.map(|e| e.tier),
            use_count: rec.use_count,
            last_activity: rec.last_activity_at(),
            created_at: rec.created_at.clone(),
            first_seen_at: rec.first_seen_at.clone(),
        });
    }

    let mut outcome = TransitionOutcome::default();
    for row in rows {
        outcome.counts.checked += 1;
        if row.pinned || row.protected || row.locked {
            continue;
        }
        // Bundled, never-active, never-anchored: start the clock now.
        if row.tier == Some(RootTier::Bundled)
            && row.use_count == 0
            && row.last_activity.is_none()
            && row.first_seen_at.is_none()
        {
            outcome.counts.seeded += 1;
            outcome.reanchored_names.push(row.name.clone());
            if !dry_run {
                ledger.reanchor_clock(&row.name, &now_iso)?;
            }
            continue;
        }
        let anchor = row
            .last_activity
            .as_deref()
            .and_then(parse_iso_epoch)
            .or_else(|| row.created_at.as_deref().and_then(parse_iso_epoch))
            .unwrap_or(now_epoch);
        let current = row.state.as_str();
        // Never-used-and-young: absence of evidence, not staleness.
        if row.use_count == 0 && anchor > stale_cutoff {
            if current == "stale" {
                outcome.counts.reactivated += 1;
                outcome.reactivated_names.push(row.name.clone());
                if !dry_run {
                    ledger.set_state(&row.name, "active", &now_iso)?;
                }
            }
            continue;
        }
        if anchor <= archive_cutoff && current != "archived" {
            if PROTECTED_BUILTINS.contains(&row.name.as_str()) {
                continue;
            }
            if row.tier != Some(RootTier::Profile) {
                // Archive moves only apply to profile-tier dirs;
                // anything else keeps its record state untouched.
                continue;
            }
            let Some(entry) = by_name.get(row.name.as_str()).copied() else {
                outcome.errors.push(format!(
                    "{}: no discovered skill directory to archive; record left unchanged",
                    row.name
                ));
                continue;
            };
            if !dry_run {
                match archive_skill_dir(entry, skills_root, now_epoch) {
                    Ok(_) => {
                        ledger.set_state(&row.name, "archived", &now_iso)?;
                    }
                    Err(e) => {
                        outcome
                            .errors
                            .push(format!("{}: {e}; record left unchanged", row.name));
                        continue;
                    }
                }
            }
            outcome.counts.archived += 1;
            outcome.archived_names.push(row.name.clone());
        } else if anchor <= stale_cutoff && current == "active" {
            outcome.counts.marked_stale += 1;
            outcome.stale_names.push(row.name.clone());
            if !dry_run {
                ledger.set_state(&row.name, "stale", &now_iso)?;
            }
        } else if anchor > stale_cutoff && current == "stale" {
            outcome.counts.reactivated += 1;
            outcome.reactivated_names.push(row.name.clone());
            if !dry_run {
                ledger.set_state(&row.name, "active", &now_iso)?;
            }
        }
    }
    Ok(outcome)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::discovery::SkillEntry;
    use crate::ledger::UsageRecord;

    const NOW: i64 = 1_800_000_000; // 2027-01-15T08:00:00Z approx (format_iso-checked below)

    fn iso(epoch: i64) -> String {
        format_iso(epoch)
    }

    fn entry(name: &str, tier: RootTier, dir: &Path) -> SkillEntry {
        SkillEntry {
            name: name.to_owned(),
            description: String::new(),
            category: String::new(),
            tier,
            root_index: 0,
            root: dir.to_path_buf(),
            path: dir.join("SKILL.md"),
            dir: dir.to_path_buf(),
        }
    }

    fn agent_record(last_used_epoch: i64) -> UsageRecord {
        let mut rec = UsageRecord::new(iso(last_used_epoch - 90 * 86_400));
        rec.created_by = Some("agent".into());
        rec.use_count = 3;
        rec.last_used_at = Some(iso(last_used_epoch));
        rec
    }

    fn ledger_with(name: &str, rec: UsageRecord, dir: &Path) -> UsageLedger {
        std::fs::create_dir_all(dir.join("skills")).expect("skills dir");
        let path = dir.join("skills").join(".usage.json");
        let mut ledger = UsageLedger::load(&path).expect("load empty");
        ledger
            .seed_record_if_missing(name, &iso(NOW))
            .expect("seed");
        // Replace the seeded record wholesale via a fresh ledger file.
        let map = BTreeMap::from([(name.to_owned(), rec)]);
        let text = serde_json::to_string_pretty(&map).expect("encode");
        std::fs::write(&path, text).expect("write ledger");
        UsageLedger::load(&path).expect("reload")
    }

    fn skill_dir(root: &Path, name: &str) -> PathBuf {
        let dir = root.join("skills").join(name);
        std::fs::create_dir_all(&dir).expect("skill dir");
        std::fs::write(dir.join("SKILL.md"), "# skill").expect("skill md");
        dir
    }

    #[test]
    fn stale_boundary_and_archive_move() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();
        let now_iso_check = iso(NOW);
        assert!(
            parse_iso_epoch(&now_iso_check) == Some(NOW),
            "{now_iso_check}"
        );

        // Exactly at the stale cutoff (14d old) -> stale.
        let d1 = skill_dir(root, "edge-stale");
        let mut ledger = ledger_with("edge-stale", agent_record(NOW - 14 * 86_400), root);
        let discovered = vec![entry("edge-stale", RootTier::Profile, &d1)];
        let out = apply_automatic_transitions(
            &mut ledger,
            &discovered,
            &HashSet::new(),
            &root.join("skills"),
            NOW,
            14,
            30,
            false,
        )
        .expect("transitions");
        assert_eq!(out.counts.marked_stale, 1, "{out:?}");
        assert_eq!(ledger.get("edge-stale").expect("rec").state, "stale");

        // One second inside the cutoff -> stays active.
        let d2 = skill_dir(root, "inside");
        let mut ledger = ledger_with("inside", agent_record(NOW - 14 * 86_400 + 1), root);
        let discovered = vec![entry("inside", RootTier::Profile, &d2)];
        let out = apply_automatic_transitions(
            &mut ledger,
            &discovered,
            &HashSet::new(),
            &root.join("skills"),
            NOW,
            14,
            30,
            false,
        )
        .expect("transitions");
        assert_eq!(out.counts.marked_stale, 0, "{out:?}");
        assert_eq!(ledger.get("inside").expect("rec").state, "active");

        // Past the archive cutoff (31d) -> dir moved + state archived.
        let d3 = skill_dir(root, "old-one");
        let mut ledger = ledger_with("old-one", agent_record(NOW - 31 * 86_400), root);
        let discovered = vec![entry("old-one", RootTier::Profile, &d3)];
        let out = apply_automatic_transitions(
            &mut ledger,
            &discovered,
            &HashSet::new(),
            &root.join("skills"),
            NOW,
            14,
            30,
            false,
        )
        .expect("transitions");
        assert_eq!(out.counts.archived, 1, "{out:?}");
        assert!(!d3.exists(), "source moved");
        assert!(
            root.join("skills")
                .join(".archive")
                .join("old-one")
                .join("SKILL.md")
                .exists()
        );
        let rec = ledger.get("old-one").expect("rec");
        assert_eq!(rec.state, "archived");
        assert_eq!(rec.archived_at.as_deref(), Some(iso(NOW).as_str()));
    }

    #[test]
    fn pinned_protected_locked_and_non_agent_skipped() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();
        let d = skill_dir(root, "pinned-one");
        let mut rec = agent_record(NOW - 40 * 86_400);
        rec.pinned = true;
        let mut ledger = ledger_with("pinned-one", rec, root);
        let discovered = vec![entry("pinned-one", RootTier::Profile, &d)];
        let out = apply_automatic_transitions(
            &mut ledger,
            &discovered,
            &HashSet::new(),
            &root.join("skills"),
            NOW,
            14,
            30,
            false,
        )
        .expect("transitions");
        assert_eq!(out.counts.checked, 1);
        assert_eq!(out.counts.archived, 0);
        assert!(d.exists());

        // Protected (cron-referenced) set skips.
        let d2 = skill_dir(root, "cron-skill");
        let mut ledger = ledger_with("cron-skill", agent_record(NOW - 40 * 86_400), root);
        let discovered = vec![entry("cron-skill", RootTier::Profile, &d2)];
        let protected: HashSet<String> = ["cron-skill".to_owned()].into_iter().collect();
        let out = apply_automatic_transitions(
            &mut ledger,
            &discovered,
            &protected,
            &root.join("skills"),
            NOW,
            14,
            30,
            false,
        )
        .expect("transitions");
        assert_eq!(out.counts.archived, 0);
        assert!(d2.exists());

        // Locked record skips (even past archive cutoff).
        let d3 = skill_dir(root, "locked-one");
        let mut ledger = ledger_with("locked-one", agent_record(NOW - 40 * 86_400), root);
        ledger.set_locked("locked-one", true).expect("lock");
        let discovered = vec![entry("locked-one", RootTier::Profile, &d3)];
        let out = apply_automatic_transitions(
            &mut ledger,
            &discovered,
            &HashSet::new(),
            &root.join("skills"),
            NOW,
            14,
            30,
            false,
        )
        .expect("transitions");
        assert_eq!(out.counts.archived, 0, "{out:?}");
        assert!(d3.exists());

        // Non-agent record is not a candidate at all.
        let d4 = skill_dir(root, "user-skill");
        let mut rec = agent_record(NOW - 40 * 86_400);
        rec.created_by = None;
        let mut ledger = ledger_with("user-skill", rec, root);
        let discovered = vec![entry("user-skill", RootTier::Profile, &d4)];
        let out = apply_automatic_transitions(
            &mut ledger,
            &discovered,
            &HashSet::new(),
            &root.join("skills"),
            NOW,
            14,
            30,
            false,
        )
        .expect("transitions");
        assert_eq!(out.counts.checked, 0, "{out:?}");
    }

    #[test]
    fn never_used_young_reactivates_and_bundled_reanchors() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();
        // use_count 0, anchor (created_at) 1d ago, state stale -> active.
        let d = skill_dir(root, "young");
        let mut rec = UsageRecord::new(iso(NOW - 86_400));
        rec.created_by = Some("agent".into());
        rec.state = "stale".into();
        let mut ledger = ledger_with("young", rec, root);
        let discovered = vec![entry("young", RootTier::Profile, &d)];
        let out = apply_automatic_transitions(
            &mut ledger,
            &discovered,
            &HashSet::new(),
            &root.join("skills"),
            NOW,
            14,
            30,
            false,
        )
        .expect("transitions");
        assert_eq!(out.counts.reactivated, 1, "{out:?}");
        assert_eq!(ledger.get("young").expect("rec").state, "active");

        // Bundled + never active + no first_seen -> reanchor (seeded++).
        let d2 = skill_dir(root, "bundled-one");
        let mut rec = UsageRecord::new(iso(NOW - 90 * 86_400));
        rec.created_by = Some("agent".into());
        let mut ledger = ledger_with("bundled-one", rec, root);
        let discovered = vec![entry("bundled-one", RootTier::Bundled, &d2)];
        let out = apply_automatic_transitions(
            &mut ledger,
            &discovered,
            &HashSet::new(),
            &root.join("skills"),
            NOW,
            14,
            30,
            false,
        )
        .expect("transitions");
        assert_eq!(out.counts.seeded, 1, "{out:?}");
        let rec = ledger.get("bundled-one").expect("rec");
        assert_eq!(rec.first_seen_at.as_deref(), Some(iso(NOW).as_str()));
        assert_eq!(rec.state, "active");
    }

    #[test]
    fn dry_run_mutates_nothing() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();
        let d = skill_dir(root, "dry-old");
        let mut ledger = ledger_with("dry-old", agent_record(NOW - 31 * 86_400), root);
        let ledger_path = root.join("skills").join(".usage.json");
        let before = std::fs::read(&ledger_path).expect("ledger bytes");
        let discovered = vec![entry("dry-old", RootTier::Profile, &d)];
        let out = apply_automatic_transitions(
            &mut ledger,
            &discovered,
            &HashSet::new(),
            &root.join("skills"),
            NOW,
            14,
            30,
            true,
        )
        .expect("transitions");
        assert_eq!(out.counts.archived, 1, "{out:?}");
        assert!(d.exists(), "dry run must not move");
        assert_eq!(std::fs::read(&ledger_path).expect("after"), before);
        assert_eq!(ledger.get("dry-old").expect("rec").state, "active");
    }

    #[test]
    fn archive_failure_leaves_record_unchanged() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();
        // Discovered entry whose dir does not exist on disk.
        let missing = root.join("skills").join("ghost");
        let mut ledger = ledger_with("ghost", agent_record(NOW - 31 * 86_400), root);
        let discovered = vec![entry("ghost", RootTier::Profile, &missing)];
        let out = apply_automatic_transitions(
            &mut ledger,
            &discovered,
            &HashSet::new(),
            &root.join("skills"),
            NOW,
            14,
            30,
            false,
        )
        .expect("transitions");
        assert_eq!(out.counts.archived, 0, "{out:?}");
        assert_eq!(out.errors.len(), 1, "{out:?}");
        assert_eq!(ledger.get("ghost").expect("rec").state, "active");
    }

    #[test]
    fn parse_iso_epoch_known_values() {
        assert_eq!(parse_iso_epoch("1970-01-01T00:00:00Z"), Some(0));
        assert_eq!(parse_iso_epoch("2023-11-14T22:13:20Z"), Some(1_700_000_000));
        assert_eq!(parse_iso_epoch("2023-11-14T22:13:20"), Some(1_700_000_000));
        assert_eq!(
            parse_iso_epoch("2023-11-15T00:13:20+02:00"),
            Some(1_700_000_000)
        );
        assert_eq!(parse_iso_epoch("garbage"), None);
        assert_eq!(parse_iso_epoch("2023-13-01T00:00:00Z"), None);
    }

    #[test]
    fn mutators_gate_and_stamp() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join(".usage.json");
        let mut ledger = UsageLedger::load(&path).expect("load");
        let now = iso(NOW);
        assert!(ledger.seed_record_if_missing("a", &now).expect("seed"));
        assert!(
            !ledger
                .seed_record_if_missing("a", &now)
                .expect("seed again")
        );
        // Not agent-created: set_state/set_pinned refuse.
        assert!(!ledger.set_state("a", "stale", &now).expect("state"));
        assert!(!ledger.set_pinned("a", true).expect("pin"));
        // set_locked is not curation-gated.
        assert!(ledger.set_locked("a", true).expect("lock"));
        assert_eq!(ledger.locked_skill_names(), vec!["a".to_owned()]);
        // Agent-created: transitions land + archived_at rules.
        ledger.record_created("a", Some("agent")).expect("created");
        assert!(ledger.set_state("a", "archived", &now).expect("archive"));
        assert_eq!(
            ledger.get("a").expect("rec").archived_at.as_deref(),
            Some(now.as_str())
        );
        assert!(ledger.set_state("a", "stale", &now).expect("stale"));
        // stale leaves archived_at untouched (upstream parity).
        assert_eq!(
            ledger.get("a").expect("rec").archived_at.as_deref(),
            Some(now.as_str())
        );
        assert!(ledger.set_state("a", "active", &now).expect("active"));
        assert_eq!(ledger.get("a").expect("rec").archived_at, None);
        // Invalid state / absent record refuse without writing.
        assert!(!ledger.set_state("a", "bogus", &now).expect("bogus"));
        assert!(!ledger.set_state("missing", "stale", &now).expect("missing"));
        assert!(!ledger.reanchor_clock("missing", &now).expect("reanchor"));
    }
}
