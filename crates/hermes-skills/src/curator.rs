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
//!   flips the ledger state, appending a mutation-audit entry (see
//!   [`crate::audit`]). Destination mtime is not touched (no utime
//!   without a new dependency).
//!   TODO(proto): utime to match upstream `archive_skill`.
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

/// [`move_dir`] for sibling modules (backup staging/restore).
pub(crate) fn move_dir_pub(src: &Path, dest: &Path) -> Result<(), String> {
    move_dir(src, dest)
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
                let before = crate::audit::capture_hashes(&entry.dir);
                match archive_skill_dir(entry, skills_root, now_epoch) {
                    Ok(dest) => {
                        ledger.set_state(&row.name, "archived", &now_iso)?;
                        audit_transition(
                            skills_root,
                            &row.name,
                            "archive",
                            &format!("moved to {}", dest.display()),
                            serde_json::json!({"before": before}),
                            now_epoch,
                            &mut outcome.errors,
                        );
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
                audit_transition(
                    skills_root,
                    &row.name,
                    "mark_stale",
                    "active -> stale (inactivity threshold)",
                    serde_json::json!({}),
                    now_epoch,
                    &mut outcome.errors,
                );
            }
        } else if anchor > stale_cutoff && current == "stale" {
            outcome.counts.reactivated += 1;
            outcome.reactivated_names.push(row.name.clone());
            if !dry_run {
                ledger.set_state(&row.name, "active", &now_iso)?;
                audit_transition(
                    skills_root,
                    &row.name,
                    "reactivate",
                    "stale -> active",
                    serde_json::json!({}),
                    now_epoch,
                    &mut outcome.errors,
                );
            }
        }
    }
    Ok(outcome)
}

/// Append one audit entry for a transition mutation. The profile
/// home is `skills_root`'s parent (`<home>/logs/curator/audit.jsonl`);
/// a rootless path (bare relative `skills`) audits under `./logs`.
/// Failures land in `errors` — the mutation already happened, and
/// the entry must never be silently claimed.
fn audit_transition(
    skills_root: &Path,
    skill: &str,
    action: &str,
    detail: &str,
    evidence: serde_json::Value,
    now_epoch: i64,
    errors: &mut Vec<String>,
) {
    let home = skills_root.parent().unwrap_or(Path::new("."));
    if let Err(e) =
        crate::audit::append_audit(home, "curator", action, skill, detail, evidence, now_epoch)
    {
        errors.push(format!("{skill}: audit entry ({action}) not written: {e}"));
    }
}

// ---------------------------------------------------------------------
// Consolidation (proposal-application model).
//
// Upstream forks a live agent (`agent/curator.py::_run_llm_review`)
// that mutates skills through `skill_manage` tool calls. This build
// has no such tool, so consolidation is single-shot: one judge call
// returns structured proposals WITH full umbrella `SKILL.md` bodies
// (`into_body`), and this module applies each proposal atomically
// under strict validation. A proposal without a body can never
// archive its sources — that is upstream's absorbed-content guard
// (`tools/skill_manager_guards.py` consolidation delete guard).
// Prompt text below is adapted from upstream
// `agent/curator.py::CURATOR_REVIEW_PROMPT` / `CURATOR_DRY_RUN_BANNER`.
// TODO(proto): fork-loop parity. Wave-8 assessment (R3 Design A,
// staging fork): the fork needs the agent-turn machinery
// (`spawn_turn`/`run_one_turn` in the TUI binary crate) behind a
// restricted registry that allows read_file plus write_file/patch
// ONLY under a staging dir — that machinery is not safely reachable
// from the synchronous consolidation stage today, so the single-shot
// judge above remains the honest implementation. When a
// skill_manage tool (or a staging-restricted turn port) lands, the
// parent-side `apply_consolidations` below is reused unchanged.
// Support-file demotion into umbrella `references/` is also deferred.
// ---------------------------------------------------------------------

/// Character budget for the consolidation judge context (candidate
/// list + bodies). Exceeding it refuses the whole pass with an
/// explicit error — never a silently truncated fake pass.
pub const MAX_CONSOLIDATION_CONTEXT_CHARS: usize = 120_000;

/// System prompt for the consolidation judge (adapted from upstream
/// `CURATOR_REVIEW_PROMPT` hard rules; see module note above).
pub const CURATOR_CONSOLIDATION_SYSTEM_PROMPT: &str = "\
You are the Hermes skill curator. Review the agent-created skills listed by the user and propose consolidations into umbrella skills.\n\
Hard rules:\n\
- Only merge skills that genuinely belong to one umbrella topic; when in doubt, leave them alone.\n\
- Never propose merging, pruning, or renaming a pinned skill.\n\
- Every consolidation MUST carry `into_body`: the FULL replacement SKILL.md text for the umbrella, inlining the distilled content of every source skill. A merge without the full body is useless.\n\
- The umbrella keeps a stable name; prefer an existing skill as `into` when one fits, otherwise name a new umbrella.\n\
- Do not propose deletions without absorption: prunings are refused by the applier, so express removals as consolidations.\n\
Reply with exactly one fenced ```yaml block and nothing else:\n\
```yaml\n\
consolidations:\n\
  - from: <source-skill>\n\
    into: <umbrella-skill>\n\
    reason: <why these belong together>\n\
    into_body: |\n\
      <full SKILL.md text for the umbrella>\n\
prunings: []\n\
```";

/// Dry-run banner prepended to the user prompt (upstream shape).
pub const CURATOR_DRY_RUN_BANNER: &str = "\
DRY RUN: proposals only — nothing will be applied. Still return the same YAML block.";

/// One consolidation candidate rendered into the judge prompt.
#[derive(Debug, Clone)]
pub struct ConsolidationCandidate {
    pub name: String,
    pub state: String,
    pub pinned: bool,
    pub body: String,
}

/// Build `(system, user)` for the consolidation judge. `Err` when
/// the rendered context exceeds [`MAX_CONSOLIDATION_CONTEXT_CHARS`].
pub fn build_consolidation_prompt(
    candidates: &[ConsolidationCandidate],
    dry_run: bool,
) -> Result<(String, String), String> {
    let mut user = String::new();
    if dry_run {
        user.push_str(CURATOR_DRY_RUN_BANNER);
        user.push_str("\n\n");
    }
    user.push_str("Candidate skills (name/state/pinned, then SKILL.md body):\n");
    for c in candidates {
        user.push_str(&format!(
            "\n--- skill: {} (state={}, pinned={}) ---\n{}\n",
            c.name, c.state, c.pinned, c.body
        ));
    }
    if user.chars().count() > MAX_CONSOLIDATION_CONTEXT_CHARS {
        return Err(format!(
            "consolidation context is {} chars, over the {MAX_CONSOLIDATION_CONTEXT_CHARS} budget; refusing the pass (nothing was merged)",
            user.chars().count()
        ));
    }
    Ok((CURATOR_CONSOLIDATION_SYSTEM_PROMPT.to_owned(), user))
}

/// One `consolidations[]` proposal from the judge.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ConsolidationProposal {
    pub from: String,
    pub into: String,
    pub reason: String,
    pub into_body: String,
}

/// One `prunings[]` proposal (always refused by the applier).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PruningProposal {
    pub name: String,
    pub reason: String,
}

/// Extract and parse the fenced ```yaml block of a consolidation
/// reply. `Err` (naming the problem) on a missing fence, malformed
/// YAML, or a non-mapping top level — the caller treats every
/// parse failure as prune-only, never as an empty success.
pub fn parse_consolidation_proposals(
    text: &str,
) -> Result<(Vec<ConsolidationProposal>, Vec<PruningProposal>), String> {
    let block = extract_yaml_fence(text)
        .ok_or_else(|| "no fenced ```yaml block in consolidation reply".to_string())?;
    let value = hermes_yaml::parse_yaml_to_value(&block)
        .map_err(|e| format!("consolidation YAML malformed: {e}"))?;
    let obj = value
        .as_object()
        .ok_or_else(|| "consolidation YAML top level is not a mapping".to_string())?;
    let str_field = |v: &serde_json::Value, key: &str| {
        v.get(key)
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default()
            .to_owned()
    };
    let mut consolidations = Vec::new();
    if let Some(items) = obj
        .get("consolidations")
        .and_then(serde_json::Value::as_array)
    {
        for item in items {
            consolidations.push(ConsolidationProposal {
                from: str_field(item, "from"),
                into: str_field(item, "into"),
                reason: str_field(item, "reason"),
                into_body: str_field(item, "into_body"),
            });
        }
    }
    let mut prunings = Vec::new();
    if let Some(items) = obj.get("prunings").and_then(serde_json::Value::as_array) {
        for item in items {
            prunings.push(PruningProposal {
                name: str_field(item, "name"),
                reason: str_field(item, "reason"),
            });
        }
    }
    Ok((consolidations, prunings))
}

fn extract_yaml_fence(text: &str) -> Option<String> {
    let mut inside = false;
    let mut block: Option<String> = None;
    for line in text.lines() {
        let trimmed = line.trim();
        if !inside && (trimmed == "```yaml" || trimmed == "```yml") {
            inside = true;
            block = Some(String::new());
        } else if inside && trimmed == "```" {
            return block;
        } else if inside {
            block.as_mut().expect("inside").push_str(line);
            block.as_mut().expect("inside").push('\n');
        }
    }
    None
}

/// One applied consolidation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppliedConsolidation {
    pub from: String,
    pub into: String,
    pub created: bool,
}

/// One refused proposal with its reason.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RefusedProposal {
    pub name: String,
    pub reason: String,
}

/// Outcome of [`apply_consolidations`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ConsolidationOutcome {
    pub applied: Vec<AppliedConsolidation>,
    pub refused: Vec<RefusedProposal>,
    pub errors: Vec<String>,
}

/// Validate and apply judge proposals, one proposal atomically.
///
/// Validation (any failure refuses that proposal, the pass
/// continues): `from` is a discovered profile-tier skill with an
/// agent-created ledger record, unpinned, unlocked, unprotected
/// (cron-referenced), and not a protected builtin; `into` is either
/// an existing skill passing the same checks or a new slug; no
/// duplicate `from`; `into_body` non-empty and scanner-clean when
/// a scanner is supplied. `prunings[]` entries are always refused
/// (deterministic transitions own staleness archival; a prune
/// without absorption is how content gets lost).
///
/// Apply order per proposal: write the umbrella body (backing up
/// the prior `SKILL.md` bytes in memory), then archive `from`.
/// Any failure restores the umbrella and leaves `from` untouched.
/// With `dry_run`, validation runs and would-apply proposals are
/// reported — zero writes, zero audit entries.
#[allow(clippy::too_many_arguments)]
pub fn apply_consolidations(
    ledger: &mut UsageLedger,
    discovered: &[SkillEntry],
    protected: &HashSet<String>,
    skills_root: &Path,
    proposals: &[ConsolidationProposal],
    prunings: &[PruningProposal],
    now_epoch: i64,
    dry_run: bool,
    scanner: Option<&dyn crate::SecretScanner>,
) -> ConsolidationOutcome {
    let now_iso = format_iso(now_epoch);
    let by_name: BTreeMap<&str, &SkillEntry> =
        discovered.iter().map(|e| (e.name.as_str(), e)).collect();
    let locked: HashSet<String> = ledger.locked_skill_names().into_iter().collect();
    let mut outcome = ConsolidationOutcome::default();
    let mut seen_from: HashSet<String> = HashSet::new();

    // Eligibility shared by `from` and an existing `into` (free fn
    // shape so the apply closure can mutably borrow the ledger).
    fn eligible(
        ledger: &UsageLedger,
        locked: &HashSet<String>,
        protected: &HashSet<String>,
        name: &str,
        entry: &SkillEntry,
    ) -> Result<(), String> {
        if PROTECTED_BUILTINS.contains(&name) {
            return Err(format!("{name} is a protected builtin"));
        }
        if entry.tier != RootTier::Profile {
            return Err(format!("{name} is not a profile-tier skill"));
        }
        let Some(rec) = ledger.get(name) else {
            return Err(format!("{name} has no usage record (not agent-curated)"));
        };
        if rec.created_by.as_deref() != Some("agent") {
            return Err(format!("{name} is not agent-created"));
        }
        if rec.pinned {
            return Err(format!("{name} is pinned"));
        }
        if rec.locked || locked.contains(name) {
            return Err(format!("{name} is locked"));
        }
        if protected.contains(name) {
            return Err(format!("{name} is referenced by a cron job"));
        }
        Ok(())
    }

    for proposal in proposals {
        let refuse = |outcome: &mut ConsolidationOutcome, reason: String| {
            outcome.refused.push(RefusedProposal {
                name: proposal.from.clone(),
                reason,
            });
        };
        if proposal.from.is_empty() || proposal.into.is_empty() {
            refuse(
                &mut outcome,
                "proposal is missing `from` or `into`".to_owned(),
            );
            continue;
        }
        if proposal.from == proposal.into {
            refuse(&mut outcome, "from and into are the same skill".to_owned());
            continue;
        }
        if !seen_from.insert(proposal.from.clone()) {
            refuse(
                &mut outcome,
                "duplicate `from` (first proposal wins)".to_owned(),
            );
            continue;
        }
        if proposal.into_body.trim().is_empty() {
            refuse(
                &mut outcome,
                "into_body is empty; a merge without the umbrella body would lose the source content".to_owned(),
            );
            continue;
        }
        if let Some(scanner) = scanner
            && !scanner.scan_text(&proposal.into_body).is_empty()
        {
            refuse(&mut outcome, "into_body failed the secret scan".to_owned());
            continue;
        }
        let Some(from_entry) = by_name.get(proposal.from.as_str()).copied() else {
            refuse(
                &mut outcome,
                format!("{} is not a discovered skill", proposal.from),
            );
            continue;
        };
        if let Err(e) = eligible(ledger, &locked, protected, &proposal.from, from_entry) {
            refuse(&mut outcome, e);
            continue;
        }
        // Resolve `into`: existing skill (same checks) or new slug.
        enum IntoTarget {
            Existing(SkillEntry),
            New { slug: String, dir: PathBuf },
        }
        let target: IntoTarget = match by_name.get(proposal.into.as_str()).copied() {
            Some(entry) => {
                if let Err(e) = eligible(ledger, &locked, protected, &proposal.into, entry) {
                    refuse(&mut outcome, e);
                    continue;
                }
                IntoTarget::Existing(entry.clone())
            }
            None => {
                let slug = crate::discovery::slugify(&proposal.into);
                if slug.is_empty() {
                    refuse(
                        &mut outcome,
                        format!(
                            "into {:?} does not slugify to a usable skill name",
                            proposal.into
                        ),
                    );
                    continue;
                }
                let dir = skills_root.join(&slug);
                if dir.exists() {
                    refuse(
                        &mut outcome,
                        format!(
                            "into directory {} exists but is not a discovered skill",
                            dir.display()
                        ),
                    );
                    continue;
                }
                IntoTarget::New { slug, dir }
            }
        };
        let (into_name, into_dir, into_path, created) = match &target {
            IntoTarget::Existing(entry) => (
                entry.name.clone(),
                entry.dir.clone(),
                entry.path.clone(),
                false,
            ),
            IntoTarget::New { slug, dir } => {
                (slug.clone(), dir.clone(), dir.join("SKILL.md"), true)
            }
        };
        if dry_run {
            outcome.applied.push(AppliedConsolidation {
                from: proposal.from.clone(),
                into: into_name,
                created,
            });
            continue;
        }
        // Apply: umbrella first (prior bytes kept for restore),
        // then archive the source.
        let before_bytes: Option<Vec<u8>> = if created {
            None
        } else {
            match std::fs::read(&into_path) {
                Ok(b) => Some(b),
                Err(e) => {
                    refuse(
                        &mut outcome,
                        format!("cannot read current {into_name} body: {e}"),
                    );
                    continue;
                }
            }
        };
        let before_hashes = if created {
            Vec::new()
        } else {
            crate::audit::capture_hashes(&into_dir)
        };
        let restore_into = |outcome: &mut ConsolidationOutcome| match &before_bytes {
            Some(bytes) => {
                if let Err(e) = crate::atomic_write(&into_path, bytes) {
                    outcome
                        .errors
                        .push(format!("{}: umbrella restore failed: {e}", proposal.from));
                }
            }
            None => {
                let _ = std::fs::remove_dir_all(&into_dir);
            }
        };
        let apply_result: Result<(), String> = (|| {
            std::fs::create_dir_all(&into_dir)
                .map_err(|e| format!("cannot create {}: {e}", into_dir.display()))?;
            crate::atomic_write(&into_path, proposal.into_body.as_bytes())
                .map_err(|e| format!("cannot write {}: {e}", into_path.display()))?;
            let dest = archive_skill_dir(from_entry, skills_root, now_epoch)?;
            match ledger.set_state(&proposal.from, "archived", &now_iso) {
                Ok(true) => {}
                Ok(false) => {
                    let _ = move_dir_pub(&dest, &from_entry.dir);
                    return Err(format!(
                        "ledger refused to archive {} after the move (moved back)",
                        proposal.from
                    ));
                }
                Err(e) => {
                    let _ = move_dir_pub(&dest, &from_entry.dir);
                    return Err(format!(
                        "cannot archive {} in ledger: {e} (moved back)",
                        proposal.from
                    ));
                }
            }
            if created {
                ledger
                    .record_created(&into_name, Some("agent"))
                    .map_err(|e| format!("cannot record creation of {into_name}: {e}"))?;
            } else {
                ledger
                    .bump_patch(&into_name)
                    .map_err(|e| format!("cannot bump patch count for {into_name}: {e}"))?;
            }
            Ok(())
        })();
        if let Err(e) = apply_result {
            restore_into(&mut outcome);
            outcome.refused.push(RefusedProposal {
                name: proposal.from.clone(),
                reason: format!("apply failed: {e}; umbrella restored, source left in place"),
            });
            continue;
        }
        audit_transition(
            skills_root,
            &proposal.from,
            "consolidate",
            &format!("absorbed into {into_name}"),
            serde_json::json!({
                "absorbed_into": into_name,
                "reason": proposal.reason,
            }),
            now_epoch,
            &mut outcome.errors,
        );
        audit_transition(
            skills_root,
            &into_name,
            if created { "create" } else { "patch" },
            &format!("umbrella for {}: {}", proposal.from, proposal.reason),
            serde_json::json!({"before": before_hashes, "from": proposal.from}),
            now_epoch,
            &mut outcome.errors,
        );
        outcome.applied.push(AppliedConsolidation {
            from: proposal.from.clone(),
            into: into_name,
            created,
        });
    }

    for pruning in prunings {
        outcome.refused.push(RefusedProposal {
            name: pruning.name.clone(),
            reason: "pruning proposals are refused: deterministic transitions own staleness archival, and a prune without absorption loses content".to_owned(),
        });
    }
    outcome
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

    fn two_skill_fixture() -> (tempfile::TempDir, UsageLedger, Vec<SkillEntry>, PathBuf) {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();
        let d1 = skill_dir(root, "src-one");
        let d2 = skill_dir(root, "src-two");
        std::fs::write(d1.join("SKILL.md"), "# one").expect("body1");
        std::fs::write(d2.join("SKILL.md"), "# two").expect("body2");
        // One ledger file holding both agent records.
        std::fs::create_dir_all(root.join("skills")).expect("skills dir");
        let map = BTreeMap::from([
            ("src-one".to_owned(), agent_record(NOW)),
            ("src-two".to_owned(), agent_record(NOW)),
        ]);
        let path = root.join("skills").join(".usage.json");
        std::fs::write(&path, serde_json::to_string_pretty(&map).expect("encode")).expect("ledger");
        let ledger = UsageLedger::load(&path).expect("reload");
        let discovered = vec![
            entry("src-one", RootTier::Profile, &d1),
            entry("src-two", RootTier::Profile, &d2),
        ];
        let skills_root = root.join("skills");
        (dir, ledger, discovered, skills_root)
    }

    #[test]
    fn consolidation_applies_and_refuses_per_proposal() {
        let (dir, mut ledger, discovered, skills_root) = two_skill_fixture();
        let root = dir.path();
        let proposals = vec![
            ConsolidationProposal {
                from: "src-one".into(),
                into: "Umbrella Topic".into(),
                reason: "same topic".into(),
                into_body: "# Umbrella\nmerged".into(),
            },
            // Duplicate from: refused, first wins.
            ConsolidationProposal {
                from: "src-one".into(),
                into: "src-two".into(),
                reason: "dup".into(),
                into_body: "x".into(),
            },
            // Empty body: refused.
            ConsolidationProposal {
                from: "src-two".into(),
                into: "umbrella-topic".into(),
                reason: "no body".into(),
                into_body: "  ".into(),
            },
        ];
        let prunings = vec![PruningProposal {
            name: "src-two".into(),
            reason: "stale".into(),
        }];
        let out = apply_consolidations(
            &mut ledger,
            &discovered,
            &HashSet::new(),
            &skills_root,
            &proposals,
            &prunings,
            NOW,
            false,
            None,
        );
        assert_eq!(out.applied.len(), 1, "{out:?}");
        assert_eq!(out.applied[0].into, "umbrella-topic");
        assert!(out.applied[0].created);
        assert_eq!(out.refused.len(), 3, "{out:?}");
        // Umbrella written, source archived, src-two untouched.
        assert_eq!(
            std::fs::read_to_string(skills_root.join("umbrella-topic/SKILL.md")).expect("umbrella"),
            "# Umbrella\nmerged"
        );
        assert!(!skills_root.join("src-one").exists());
        assert!(skills_root.join(".archive/src-one/SKILL.md").exists());
        assert!(skills_root.join("src-two").exists());
        assert_eq!(ledger.get("src-one").expect("rec").state, "archived");
        // Audit entries appended under <home>/logs/curator/.
        let audit = crate::audit::list_audit(root);
        assert!(
            audit
                .iter()
                .any(|e| e.action == "consolidate" && e.skill == "src-one"),
            "{audit:?}"
        );
        assert!(
            audit
                .iter()
                .any(|e| e.action == "create" && e.skill == "umbrella-topic"),
            "{audit:?}"
        );
    }

    #[test]
    fn consolidation_refuses_pinned_and_builtin_and_dry_run_writes_nothing() {
        let (dir, mut ledger, mut discovered, skills_root) = two_skill_fixture();
        let root = dir.path();
        // Pin src-one in the ledger file via the loaded ledger.
        ledger.set_pinned("src-one", true).expect("pin");
        // A protected builtin candidate.
        let d3 = skill_dir(root, "plan");
        std::fs::write(d3.join("SKILL.md"), "# plan").expect("plan body");
        let mut plan_rec = agent_record(NOW);
        plan_rec.created_by = Some("agent".into());
        ledger
            .seed_record_if_missing("plan", &iso(NOW))
            .expect("seed plan");
        // Force plan agent-created via record_created.
        ledger
            .record_created("plan", Some("agent"))
            .expect("plan agent");
        let _ = &mut plan_rec;
        discovered.push(entry("plan", RootTier::Profile, &d3));

        let proposals = vec![
            ConsolidationProposal {
                from: "src-one".into(),
                into: "umb".into(),
                reason: "pinned".into(),
                into_body: "body".into(),
            },
            ConsolidationProposal {
                from: "plan".into(),
                into: "umb".into(),
                reason: "builtin".into(),
                into_body: "body".into(),
            },
            ConsolidationProposal {
                from: "src-two".into(),
                into: "umb".into(),
                reason: "ok but dry".into(),
                into_body: "body".into(),
            },
        ];
        let out = apply_consolidations(
            &mut ledger,
            &discovered,
            &HashSet::new(),
            &skills_root,
            &proposals,
            &[],
            NOW,
            true,
            None,
        );
        assert_eq!(out.applied.len(), 1, "{out:?}");
        assert_eq!(out.refused.len(), 2, "{out:?}");
        assert!(!skills_root.join("umb").exists(), "dry run writes nothing");
        assert!(skills_root.join("src-two").exists());
        assert!(
            crate::audit::list_audit(root).is_empty(),
            "dry run audits nothing"
        );
    }

    #[test]
    fn parse_proposals_fence_and_failures() {
        let text = "here you go:\n```yaml\nconsolidations:\n  - from: a\n    into: b\n    reason: r\n    into_body: |\n      hello\nprunings:\n  - name: c\n    reason: old\n```\n";
        let (cons, prunes) = parse_consolidation_proposals(text).expect("parse");
        assert_eq!(cons.len(), 1);
        assert_eq!(cons[0].from, "a");
        assert_eq!(cons[0].into_body, "hello\n");
        assert_eq!(prunes.len(), 1);
        assert!(parse_consolidation_proposals("no fence").is_err());
        assert!(parse_consolidation_proposals("```yaml\n- just\n- a\n- list\n```").is_err());
        // Budget refusal is explicit, never silent truncation.
        let big = vec![ConsolidationCandidate {
            name: "big".into(),
            state: "active".into(),
            pinned: false,
            body: "x".repeat(MAX_CONSOLIDATION_CONTEXT_CHARS + 10),
        }];
        assert!(build_consolidation_prompt(&big, false).is_err());
    }

    #[test]
    fn transitions_append_audit_entries() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();
        let d = skill_dir(root, "old-one");
        let mut ledger = ledger_with("old-one", agent_record(NOW - 31 * 86_400), root);
        let discovered = vec![entry("old-one", RootTier::Profile, &d)];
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
        let audit = crate::audit::list_audit(root);
        assert_eq!(audit.len(), 1, "{audit:?}");
        assert_eq!(audit[0].action, "archive");
        assert_eq!(audit[0].actor, "curator");
        assert_eq!(audit[0].skill, "old-one");
    }
}
