//! Archived-skill gate for cron job skill links (plan 11.10a).
//!
//! A skill name that sits in the profile `skills/.archive` (by canonical
//! frontmatter `name`, falling back to the archive directory name) or that
//! carries an archive record in the profile usage ledger, and that has no
//! live match in the profile skills dir, must not be newly attached to a
//! job. The store seam (`create_job`, `update_job`) is the single choke
//! point, so CLI, slash, tool, dashboard, and suggestion paths all inherit
//! the refusal.
//!
//! Fail-closed: an absent archive (no `.archive` dir, no ledger file) is
//! no constraint, but an unreadable one — a dir that cannot be listed, a
//! `SKILL.md` that cannot be read or parsed, a corrupt ledger, or a
//! discovery scan that errors — refuses the attach instead of silently
//! allowing it. [`check_new_skill_links`] does no work (and touches no
//! files) when no explicit skill names are passed.
//!
//! Callers must invoke this while holding the cron writer ownership (the
//! store mutex / write transaction), so the check and the subsequent
//! insert/update cannot interleave with another writer (no TOCTOU).

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use hermes_skills::UsageLedger;
use hermes_skills::discovery::{self, RootTier, SkillRoot};

use super::canonical_skill_names;
use crate::{CronError, CronResult};

/// Profile skills dir for a cron database path: `<db-parent>/skills`.
fn skills_root_for(db_path: &Path) -> PathBuf {
    db_path
        .parent()
        .map_or_else(|| PathBuf::from("skills"), |parent| parent.join("skills"))
}

/// Extract the canonical archived name from one parsed `SKILL.md`
/// frontmatter (frontmatter `name`, trimmed and capped at 64 chars like
/// discovery), falling back to the archive directory name.
fn archived_name(frontmatter: &serde_json::Value, dir_name: &str) -> String {
    match frontmatter.get("name") {
        Some(serde_json::Value::String(raw)) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                dir_name.to_owned()
            } else {
                trimmed.chars().take(64).collect()
            }
        }
        _ => dir_name.to_owned(),
    }
}

/// Refusal for an unreadable archive source: fail closed, never silently allow.
fn unreadable(detail: String) -> CronError {
    CronError::InvalidSchedule(format!("refusing skill link: {detail}"))
}

/// Collect canonical archived names from `skills/.archive` (absent dir =
/// no constraint) and from archive records in the usage ledger.
fn archived_names(skills_root: &Path) -> CronResult<BTreeSet<String>> {
    let mut names = BTreeSet::new();
    let archive_root = skills_root.join(".archive");
    match std::fs::symlink_metadata(&archive_root) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => {
            return Err(unreadable(format!(
                "cannot inspect skills archive at {}: {e}",
                archive_root.display()
            )));
        }
        Ok(_) => {
            let entries = std::fs::read_dir(&archive_root).map_err(|e| {
                unreadable(format!(
                    "cannot list skills archive at {}: {e}",
                    archive_root.display()
                ))
            })?;
            for entry in entries {
                let entry = entry.map_err(|e| {
                    unreadable(format!(
                        "cannot list skills archive at {}: {e}",
                        archive_root.display()
                    ))
                })?;
                let dir = entry.path();
                if !dir.is_dir() {
                    continue;
                }
                let dir_name = dir
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default();
                if dir_name.is_empty() {
                    continue;
                }
                let skill_md = dir.join("SKILL.md");
                if skill_md.is_file() {
                    let parsed = discovery::parse_skill_file(&skill_md).map_err(|e| {
                        unreadable(format!(
                            "cannot parse archived skill at {}: {e}",
                            skill_md.display()
                        ))
                    })?;
                    names.insert(archived_name(&parsed.frontmatter, &dir_name));
                } else {
                    names.insert(dir_name);
                }
            }
        }
    }
    let ledger_path = skills_root.join(".usage.json");
    let ledger = UsageLedger::load(&ledger_path).map_err(|e| {
        unreadable(format!(
            "cannot load skill usage ledger at {}: {e}",
            ledger_path.display()
        ))
    })?;
    for (name, record) in ledger.all() {
        if record.state == "archived" || record.archived_at.is_some() {
            names.insert(name.clone());
        }
    }
    Ok(
        canonical_skill_names(&names.into_iter().collect::<Vec<_>>())
            .into_iter()
            .collect(),
    )
}

/// Refuse archived skill names that have no live profile match.
///
/// `names` are the newly attached links (already canonicalized by the
/// caller or re-canonicalized here). Empty input is a no-op. A name with
/// a live match under the profile skills dir (via [`discovery`] +
/// `entry_matches_key`, so a restored or replacement install keeps the
/// link) passes; an archived name without one fails with the exact
/// `CronError::InvalidSchedule` refusal. Names never archived pass
/// untouched, including bundled skills (which live outside this root).
///
/// Must run under the already-held cron writer ownership.
pub(crate) fn check_new_skill_links(db_path: &Path, names: &[String]) -> CronResult<()> {
    let canonical = canonical_skill_names(names);
    if canonical.is_empty() {
        return Ok(());
    }
    let skills_root = skills_root_for(db_path);
    let archived = archived_names(&skills_root)?;
    if archived.is_empty() {
        return Ok(());
    }
    let archived_slugs: BTreeSet<String> = archived.iter().map(|n| discovery::slugify(n)).collect();
    let report = discovery::discover_skills(&[SkillRoot::new(&skills_root, RootTier::Profile)])
        .map_err(|e| {
            unreadable(format!(
                "cannot scan live skills at {}: {e}",
                skills_root.display()
            ))
        })?;
    for name in &canonical {
        if report
            .entries
            .iter()
            .any(|entry| discovery::entry_matches_key(entry, name))
        {
            continue;
        }
        if archived.contains(name) || archived_slugs.contains(&discovery::slugify(name)) {
            return Err(CronError::InvalidSchedule(format!(
                "Skill '{name}' is archived; restore it before scheduling it."
            )));
        }
    }
    Ok(())
}
