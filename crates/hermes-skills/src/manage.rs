//! `skill_manage` core mutations (upstream
//! `tools/skill_manager_tool.py` + `skill_manager_guards.py` +
//! `skill_manager_batch.py`): create/edit/patch/delete/write_file/
//! remove_file plus the atomic multi-op batch, over the discovery
//! catalog this crate owns. Payloads are upstream-shaped JSON
//! (`{success, message, ...}` / `{success:false, error, ...}`);
//! finding kinds only are ever quoted — never matched secret text.
//!
//! Guard parity, and the honest deviations where upstream state has
//! no Rust counterpart today:
//!
//! - Locked skills: refused via [`UsageLedger`] + discovery in this
//!   module (the tool layer cannot reach `hermes-cli`'s
//!   `approval.rs` lock snapshot). Matching mirrors `approval.rs`:
//!   locked names matched by directory name OR frontmatter name. An
//!   unreadable ledger fails closed (upstream foreground turns open;
//!   the Rust approval gate fails closed, and so does this).
//! - Content scan: the injected [`SecretScanner`] runs over the
//!   resulting content BEFORE any write, so a block changes nothing
//!   (upstream scans post-write and restores; same observable). The
//!   scan always runs when a scanner is configured — upstream's
//!   opt-in `skills.guard_agent_created` config (default off) is not
//!   ported. Upstream's `skills_guard` threat patterns beyond secret
//!   shapes are likewise not ported; only scanner findings block.
//! - Approval staging (upstream write-approval gate) is not in this
//!   layer: dispatch does not flow through the file write gates, so
//!   locked/pinned/scan/path checks are applied explicitly here.
//! - Background-review guards (read-before-write marks, curator-only
//!   delete/archive) are not ported: there is no background fork in
//!   the tool layer, so foreground semantics apply (hard delete).
//! - Patch matching is exact-match (unique unless `replace_all`);
//!   upstream's fuzzy engine is not ported.
//! - `skills.create_dir` and `skills.index_desc_limit` configs are
//!   not ported: creates land in `<profile>/skills` and the
//!   description budget uses upstream's default limit (60).
//! - Not-found errors name no other profiles (single-profile here).
//! - Batch snapshots keep symlinks as symlinks (the link target is
//!   copied verbatim, never dereferenced) and refuse any other
//!   non-regular entry (fifo/socket/device) instead of copying it.
//!   Snapshot directory names are opaque (counter + pid), never
//!   derived from a supplied skill name, and every op is fully
//!   validated (names, targets, scans, locks) before the first
//!   snapshot copy. Usage-ledger and audit mutations are deferred
//!   until the whole batch succeeds, so a rolled-back batch leaves
//!   no ledger or audit trace of the reverted ops.

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{Value, json};

use crate::audit::append_audit;
use crate::discovery::{SUPPORT_DIRS, SkillEntry, SkillRoot};
use crate::ledger::UsageLedger;
use crate::{SecretScanner, SkillsError, atomic_write};

/// Max skill name / category length (upstream `MAX_NAME_LENGTH`).
pub const MAX_NAME_LENGTH: usize = 64;
/// Max frontmatter description length (upstream
/// `MAX_DESCRIPTION_LENGTH`).
pub const MAX_DESCRIPTION_LENGTH: usize = 1024;
/// Max `SKILL.md` (or single-file) content characters (upstream
/// `MAX_SKILL_CONTENT_CHARS`).
pub const MAX_SKILL_CONTENT_CHARS: usize = 100_000;
/// Max supporting-file bytes (upstream `MAX_SKILL_FILE_BYTES`, 1 MiB).
pub const MAX_SKILL_FILE_BYTES: usize = 1_048_576;
/// Default prompt-index description width (upstream
/// `SKILL_PROMPT_DESC_LIMIT`); the `skills.index_desc_limit` config
/// override is not ported, so the default always applies.
pub const DEFAULT_SKILL_DESC_LIMIT: usize = 60;
/// Skills that may never be deleted (upstream `ESSENTIAL_SKILLS`).
pub const ESSENTIAL_SKILLS: &[&str] = &["hermes-agent"];
/// Max ops per atomic batch (upstream `_BATCH_MAX_OPS`).
pub const BATCH_MAX_OPS: usize = 20;
/// Batchable actions (upstream `_BATCH_OP_ACTIONS`).
pub const BATCHABLE_ACTIONS: [&str; 4] = ["create", "patch", "remove_file", "write_file"];

/// Patch shape error: no `old_string` (upstream `_PATCH_NEEDS_OLD_STRING`).
pub const PATCH_NEEDS_OLD_STRING: &str = "old_string is required for 'patch' and must be the EXACT text currently in the file. Read the target file first (via skill_view) and copy the snippet verbatim, then retry 'patch'. Do NOT fall back to action='write_file' — that rewrites the entire file and destroys unrelated content.";
/// Patch shape error: no `new_string` (upstream `_PATCH_NEEDS_NEW_STRING`).
pub const PATCH_NEEDS_NEW_STRING: &str =
    "new_string is required for 'patch'. Use an empty string to delete matched text.";
/// Patch shape error: content mixed with old/new (upstream `_PATCH_EITHER_OR`).
pub const PATCH_EITHER_OR: &str = "Pass EITHER content (full SKILL.md rewrite) OR old_string/new_string (targeted replacement), not both.";

/// One `skill_manage` operation (flat shape or one batch op).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ManageOp {
    pub action: String,
    pub name: String,
    pub content: Option<String>,
    pub category: Option<String>,
    pub file_path: Option<String>,
    pub file_content: Option<String>,
    pub old_string: Option<String>,
    pub new_string: Option<String>,
    pub replace_all: bool,
    pub absorbed_into: Option<String>,
}

/// The roots/state one manage call runs over. `roots` are the search
/// roots in precedence order (first is the profile skills dir);
/// creates land in `create_root`; the usage ledger and the curator
/// audit ledger live at the paths derived from `profile_home`.
#[derive(Debug, Clone)]
pub struct ManageContext {
    pub roots: Vec<PathBuf>,
    pub create_root: PathBuf,
    pub ledger_path: PathBuf,
    pub audit_profile_home: PathBuf,
}

impl ManageContext {
    pub fn new(roots: Vec<PathBuf>, profile_home: &Path) -> Self {
        Self {
            roots,
            create_root: profile_home.join("skills"),
            ledger_path: profile_home.join("skills").join(".usage.json"),
            audit_profile_home: profile_home.to_path_buf(),
        }
    }

    fn skill_roots(&self) -> Vec<SkillRoot> {
        self.roots
            .iter()
            .enumerate()
            .map(|(i, p)| {
                SkillRoot::new(
                    p.clone(),
                    if i == 0 {
                        crate::RootTier::Profile
                    } else {
                        crate::RootTier::Bundled
                    },
                )
            })
            .collect()
    }
}

fn refusal(error: String) -> Value {
    json!({"success": false, "error": error})
}

fn refusal_extra(error: String, extra: Value) -> Value {
    let mut payload = json!({"success": false, "error": error});
    if let (Some(map), Some(extra_map)) = (payload.as_object_mut(), extra.as_object()) {
        for (k, v) in extra_map {
            map.insert(k.clone(), v.clone());
        }
    }
    payload
}

fn ok(payload: Value) -> Value {
    payload
}

/// True when `path` carries a `..` segment in either separator
/// spelling (upstream `has_traversal_component` subset).
pub fn has_traversal_component(path: &str) -> bool {
    path.split(['/', '\\']).any(|part| part == "..")
}

/// True when `name` is absolute or drive-prefixed in either OS
/// spelling (upstream `skill_lookup_path_error` subset).
fn name_is_absolute_or_drive(name: &str) -> bool {
    let trimmed = name.trim();
    if trimmed.starts_with('/') || trimmed.starts_with('\\') {
        return true;
    }
    let bytes = trimmed.as_bytes();
    bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':'
}

/// Upstream `skill_lookup_path_error` refusal text, or `None` when
/// `name` is a safe relative lookup inside the skills roots.
pub fn skill_lookup_path_error(name: &str) -> Option<String> {
    if name_is_absolute_or_drive(name) {
        return Some("Skill name must be a relative path within the skills directory.".to_owned());
    }
    if has_traversal_component(name.trim()) {
        return Some("Skill name cannot contain '..' path traversal components.".to_owned());
    }
    None
}

/// Upstream `_check_identifier`: length bound + `^[a-z0-9][a-z0-9._-]*$`.
fn check_identifier(value: &str, label: &str, invalid: &str) -> Option<String> {
    if value.chars().count() > MAX_NAME_LENGTH {
        return Some(format!("{label} exceeds {MAX_NAME_LENGTH} characters."));
    }
    let valid = value.chars().enumerate().all(|(i, ch)| {
        if i == 0 {
            ch.is_ascii_lowercase() || ch.is_ascii_digit()
        } else {
            ch.is_ascii_lowercase() || ch.is_ascii_digit() || matches!(ch, '.' | '_' | '-')
        }
    });
    if valid && !value.is_empty() {
        None
    } else {
        Some(invalid.to_owned())
    }
}

fn validate_name(name: &str) -> Option<String> {
    if name.is_empty() {
        return Some("Skill name is required.".to_owned());
    }
    check_identifier(
        name,
        "Skill name",
        &format!(
            "Invalid skill name '{name}'. Use lowercase letters, numbers, hyphens, dots, and underscores. Must start with a letter or digit."
        ),
    )
}

fn validate_category(category: Option<&str>) -> Option<String> {
    let category = category?;
    let category = category.trim();
    if category.is_empty() {
        return None;
    }
    let invalid = format!(
        "Invalid category '{category}'. Use lowercase letters, numbers, hyphens, dots, and underscores. Categories must be a single directory name."
    );
    if category.contains('/') || category.contains('\\') {
        return Some(invalid);
    }
    check_identifier(category, "Category", &invalid)
}

fn description_value(frontmatter: &Value) -> String {
    match frontmatter.get("description") {
        Some(Value::String(s)) => s.clone(),
        Some(other) => other.to_string(),
        None => String::new(),
    }
}

/// Normalized description of a `SKILL.md` text (upstream
/// `_description_of`); `None` when absent/unparseable.
fn description_of(content: &str) -> Option<String> {
    let (frontmatter, _) = crate::discovery::parse_frontmatter(content).ok()?;
    frontmatter.get("description")?;
    Some(
        description_value(&frontmatter)
            .trim()
            .trim_matches(|c| c == '\'' || c == '"')
            .to_string(),
    )
}

/// Upstream `_description_budget_error` at the default limit: a
/// description written by this call must fit the index width; an
/// unchanged legacy description stays editable.
fn description_budget_error(content: &str, before: Option<&str>) -> Option<String> {
    let desc = description_of(content).unwrap_or_default();
    if desc.chars().count() <= DEFAULT_SKILL_DESC_LIMIT {
        return None;
    }
    if let Some(before) = before
        && description_of(before).as_deref() == Some(desc.as_str())
    {
        return None;
    }
    Some(format!(
        "Description is {} chars; a skill description must fit the {DEFAULT_SKILL_DESC_LIMIT}-char skill index (one sentence, trigger first, ends with a period, without repeating the category name). The index clips anything longer. Move detail into the skill body.",
        desc.chars().count()
    ))
}

/// Upstream `_validate_frontmatter`: fenced mapping with name +
/// description, description within [`MAX_DESCRIPTION_LENGTH`], and a
/// non-empty body.
fn validate_frontmatter(content: &str) -> Option<String> {
    if content.trim().is_empty() {
        return Some("Content cannot be empty.".to_owned());
    }
    let stripped = content.strip_prefix('\u{feff}').unwrap_or(content);
    if !stripped.starts_with("---") {
        return Some(
            "SKILL.md must start with YAML frontmatter (---). See existing skills for format."
                .to_owned(),
        );
    }
    let (frontmatter, body) = match crate::discovery::parse_frontmatter(content) {
        Ok(pair) => pair,
        Err(SkillsError::MalformedFrontmatter { detail, .. }) => {
            return Some(format!("YAML frontmatter parse error: {detail}"));
        }
        Err(e) => return Some(format!("YAML frontmatter parse error: {e}")),
    };
    if frontmatter.as_object().is_some_and(|m| m.is_empty()) && body == stripped {
        return Some(
            "SKILL.md frontmatter is not closed. Ensure you have a closing '---' line.".to_owned(),
        );
    }
    for field in ["name", "description"] {
        if frontmatter.get(field).is_none() {
            return Some(format!("Frontmatter must include '{field}' field."));
        }
    }
    let desc = description_value(&frontmatter);
    if desc.chars().count() > MAX_DESCRIPTION_LENGTH {
        return Some(format!(
            "Description exceeds {MAX_DESCRIPTION_LENGTH} characters."
        ));
    }
    if body.trim().is_empty() {
        return Some(
            "SKILL.md must have content after the frontmatter (instructions, procedures, etc.)."
                .to_owned(),
        );
    }
    None
}

/// Thousands-grouped decimal (upstream `{n:,}` rendering).
fn grouped(n: usize) -> String {
    let digits = n.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, ch) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

fn validate_content_size(content: &str, label: &str) -> Option<String> {
    let count = content.chars().count();
    if count > MAX_SKILL_CONTENT_CHARS {
        return Some(format!(
            "{label} content is {} characters (limit: {}). Consider splitting into a smaller SKILL.md with supporting files in references/ or templates/.",
            grouped(count),
            grouped(MAX_SKILL_CONTENT_CHARS)
        ));
    }
    None
}

/// Upstream `_validate_file_path`: no traversal; either a root
/// `SKILL.md` form or a file under an allowed support subdir.
pub fn validate_file_path(file_path: &str) -> Option<String> {
    if file_path.is_empty() {
        return Some("file_path is required.".to_owned());
    }
    if has_traversal_component(file_path) {
        return Some("Path traversal ('..') is not allowed.".to_owned());
    }
    let parts: Vec<&str> = file_path.split('/').filter(|p| !p.is_empty()).collect();
    if parts.last().is_some_and(|last| *last == "SKILL.md") && (1..=2).contains(&parts.len()) {
        return None;
    }
    if parts
        .first()
        .is_none_or(|first| !SUPPORT_DIRS.contains(first))
    {
        let allowed: Vec<&str> = {
            let mut sorted = SUPPORT_DIRS.to_vec();
            sorted.sort_unstable();
            sorted
        };
        return Some(format!(
            "File must be under one of: {}. Got: '{file_path}'",
            allowed.join(", ")
        ));
    }
    if parts.len() < 2 {
        return Some(format!(
            "Provide a file path, not just a directory. Example: '{}/myfile.md'",
            parts[0]
        ));
    }
    None
}

/// Resolve `file_path` inside `skill_dir`, refusing escape through
/// `..`, absolute spellings, or a symlinked prefix that canonicalizes
/// outside the skill directory (upstream `validate_within_dir`).
pub fn resolve_within_skill_dir(skill_dir: &Path, file_path: &str) -> Result<PathBuf, String> {
    if Path::new(file_path).is_absolute() || name_is_absolute_or_drive(file_path) {
        return Err(format!(
            "path '{file_path}' must be relative to the skill directory"
        ));
    }
    let mut target = skill_dir.to_path_buf();
    for part in file_path.split('/').filter(|p| !p.is_empty() && *p != ".") {
        target.push(part);
    }
    let canonical_skill =
        std::fs::canonicalize(skill_dir).unwrap_or_else(|_| skill_dir.to_path_buf());
    let mut prefix = skill_dir.to_path_buf();
    for part in file_path.split('/').filter(|p| !p.is_empty() && *p != ".") {
        prefix.push(part);
        if std::fs::symlink_metadata(&prefix).is_ok()
            && let Ok(canonical) = std::fs::canonicalize(&prefix)
            && !canonical.starts_with(&canonical_skill)
        {
            return Err(format!(
                "path '{file_path}' escapes the skill directory through a link"
            ));
        }
    }
    Ok(target)
}

/// Canonical containment check for one skill file: the skill
/// directory must canonicalize strictly inside `canonical_root`
/// (a configured skills root, already canonicalized) and the file
/// must canonicalize inside that canonical skill directory. A
/// symlinked skill/category directory pointing outside the root,
/// or a `SKILL.md` symlink landing outside its own skill directory,
/// is refused. A symlink whose canonical target stays inside the
/// same root and skill directory is allowed (documented policy:
/// containment is judged on canonical paths, not on link-ness).
/// Returns the `(canonical_skill_dir, canonical_file)` pair: the
/// skill dir is canonical even when `SKILL.md` itself is a link to
/// a file in a subdirectory, so support-file resolution never
/// shifts its base to the link target's directory.
fn contained_skill_file(
    canonical_root: &Path,
    skill_dir: &Path,
    file: &Path,
) -> Result<(PathBuf, PathBuf), String> {
    let canonical_skill_dir = std::fs::canonicalize(skill_dir).map_err(|e| {
        format!(
            "cannot resolve skill directory {}: {e}",
            skill_dir.display()
        )
    })?;
    if canonical_skill_dir == canonical_root || !canonical_skill_dir.starts_with(canonical_root) {
        return Err(format!(
            "skill directory {} resolves outside the configured skills directories; refusing to follow it",
            skill_dir.display()
        ));
    }
    let canonical_file = std::fs::canonicalize(file)
        .map_err(|e| format!("cannot resolve {}: {e}", file.display()))?;
    if !canonical_file.starts_with(&canonical_skill_dir) {
        return Err(format!(
            "skill file {} resolves outside its skill directory; refusing to follow it",
            file.display()
        ));
    }
    Ok((canonical_skill_dir, canonical_file))
}

/// True when a discovered entry's canonical dir/file stay inside
/// its canonical root (see [`contained_skill_file`]). Discovery
/// does not follow symlinks today, so this is defense in depth:
/// an escaped entry is invisible to `skill_manage` rather than
/// writable outside the roots.
fn entry_contained(entry: &SkillEntry) -> bool {
    let (Ok(root), Ok(dir), Ok(file)) = (
        std::fs::canonicalize(&entry.root),
        std::fs::canonicalize(&entry.dir),
        std::fs::canonicalize(&entry.path),
    ) else {
        return false;
    };
    dir != root && dir.starts_with(&root) && file.starts_with(&dir)
}

/// The ONE canonical skill-file resolver shared by `skill_view`,
/// `skill_manage` (via [`entry_contained`] on discovery entries),
/// and the cron/CLI preload paths (`hermes_tools::skill_file_for`
/// and friends delegate here).
///
/// `name` must be a single directory name: no path separators, no
/// `..`, no absolute/drive spellings — lexically refused before
/// any filesystem touch, in every caller including preload. Each
/// configured root is canonicalized; the flat
/// `<root>/<name>/SKILL.md` candidate wins over categorized
/// `<root>/<category>/<name>/SKILL.md` candidates (categories in
/// sorted order), first root winning. The first properly
/// contained candidate wins; a candidate that exists but resolves
/// outside its root or skill directory is never followed — when
/// no contained candidate exists, the refusal is returned
/// honestly (`Err` naming the escape) rather than a silent
/// not-found. Returns the canonical file path on success,
/// `Ok(None)` when no root holds the skill.
pub fn resolve_skill_file_in_roots(
    roots: &[PathBuf],
    name: &str,
) -> Result<Option<PathBuf>, String> {
    Ok(resolve_skill_entry_in_roots(roots, name)?.map(|(_, file)| file))
}

/// [`resolve_skill_file_in_roots`] returning the
/// `(canonical_skill_dir, canonical_file)` pair: callers serving
/// support files (`skill_view` linked files) must resolve them
/// against the canonical skill directory, never against the
/// canonical file's parent — when `SKILL.md` is itself a link to
/// a file in a subdirectory of the skill dir, the file's parent
/// is that subdirectory and the support base would silently shift.
pub fn resolve_skill_entry_in_roots(
    roots: &[PathBuf],
    name: &str,
) -> Result<Option<(PathBuf, PathBuf)>, String> {
    let name = name.trim();
    if name.is_empty() {
        return Err("Skill name is required.".to_owned());
    }
    if let Some(err) = skill_lookup_path_error(name) {
        return Err(err);
    }
    if name == "." || name.contains('/') || name.contains('\\') {
        return Err(format!(
            "Invalid skill name '{name}': a skill name is a single directory name without path separators."
        ));
    }
    let mut refused: Option<String> = None;
    for root in roots {
        let Ok(canonical_root) = std::fs::canonicalize(root) else {
            continue;
        };
        let mut candidates = vec![root.join(name).join("SKILL.md")];
        if let Ok(entries) = std::fs::read_dir(root) {
            let mut categories: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
            categories.sort();
            for category in categories {
                candidates.push(category.join(name).join("SKILL.md"));
            }
        }
        for candidate in candidates {
            if !candidate.is_file() {
                continue;
            }
            let Some(skill_dir) = candidate.parent() else {
                continue;
            };
            match contained_skill_file(&canonical_root, skill_dir, &candidate) {
                Ok(pair) => return Ok(Some(pair)),
                Err(reason) => {
                    if refused.is_none() {
                        refused = Some(reason);
                    }
                }
            }
        }
    }
    match refused {
        Some(reason) => Err(reason),
        None => Ok(None),
    }
}

/// Extensions grouped as "other" support files (upstream
/// `_SKILL_FILE_EXTS`).
const SKILL_FILE_EXTS: [&str; 7] = [".md", ".py", ".yaml", ".yml", ".json", ".tex", ".sh"];

/// Non-`SKILL.md` files under `skill_dir`, grouped by support dir
/// (or `other`) with POSIX relative paths (upstream
/// `_available_skill_files`). Symlinked directories are not walked.
pub fn available_skill_files(skill_dir: &Path) -> Value {
    fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        let mut paths: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|e| e.path())).collect();
        paths.sort();
        for path in paths {
            let Ok(meta) = std::fs::symlink_metadata(&path) else {
                continue;
            };
            if meta.is_dir() {
                walk(&path, out);
            } else if path.is_file() && path.file_name().is_none_or(|n| n != "SKILL.md") {
                out.push(path);
            }
        }
    }
    let mut files = Vec::new();
    walk(skill_dir, &mut files);
    let mut groups: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for file in files {
        let Ok(rel) = file.strip_prefix(skill_dir) else {
            continue;
        };
        let rel_posix = rel.to_string_lossy().replace('\\', "/");
        let ext = file
            .extension()
            .map(|e| format!(".{}", e.to_string_lossy().to_lowercase()))
            .unwrap_or_default();
        let group = match rel_posix.split('/').next() {
            Some(top) if SUPPORT_DIRS.contains(&top) => top.to_owned(),
            _ if SKILL_FILE_EXTS.contains(&ext.as_str()) => "other".to_owned(),
            _ => continue,
        };
        groups.entry(group).or_default().push(rel_posix);
    }
    let mut out = serde_json::Map::new();
    for key in SUPPORT_DIRS.iter().chain(["other"].iter()) {
        if let Some(list) = groups.get(*key) {
            out.insert((*key).to_string(), json!(list));
        }
    }
    Value::Object(out)
}

/// Find a discovered skill by bare dir name, categorized relative
/// path (profile root only, upstream `_find_skill`), or frontmatter
/// name. Directory matches win over frontmatter matches.
pub fn find_skill(ctx: &ManageContext, name: &str) -> Option<SkillEntry> {
    let report = crate::discovery::discover_skills(&ctx.skill_roots()).ok()?;
    let dir_name_of = |entry: &SkillEntry| {
        entry
            .dir
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default()
    };
    for entry in &report.entries {
        if !entry_contained(entry) {
            continue;
        }
        if dir_name_of(entry) == name {
            return Some(entry.clone());
        }
        if entry.root_index == 0
            && let Ok(rel) = entry.dir.strip_prefix(&entry.root)
            && rel.to_string_lossy().replace('\\', "/") == name
        {
            return Some(entry.clone());
        }
    }
    report
        .entries
        .iter()
        .filter(|entry| entry_contained(entry))
        .find(|entry| crate::discovery::entry_matches_key(entry, name))
        .cloned()
}

fn skill_not_found_error(name: &str, suffix: &str) -> String {
    format!(
        "Skill '{name}' not found in active profile. Use skills_list() to see available skills.{suffix}"
    )
}

fn candidate_names(name: &str, entry: Option<&SkillEntry>) -> Vec<String> {
    let mut candidates = vec![name.to_owned()];
    if let Some(base) = Path::new(name).file_name() {
        let base = base.to_string_lossy().into_owned();
        if !candidates.contains(&base) {
            candidates.push(base);
        }
    }
    if let Some(entry) = entry {
        let dir_name = entry
            .dir
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        for candidate in [dir_name, entry.name.clone()] {
            if !candidate.is_empty() && !candidates.contains(&candidate) {
                candidates.push(candidate);
            }
        }
    }
    candidates
}

/// Locked-skill refusal for one op (upstream `_locked_guard`): every
/// mutating action except create, keyed by any candidate name. An
/// unreadable ledger fails closed (see module docs).
fn locked_refusal(
    ledger: &UsageLedger,
    op: &ManageOp,
    entry: Option<&SkillEntry>,
) -> Option<Value> {
    if op.action == "create" || op.name.is_empty() {
        return None;
    }
    let locked_name = candidate_names(&op.name, entry)
        .into_iter()
        .find(|name| ledger.get(name).is_some_and(|record| record.locked))?;
    Some(refusal_extra(
        format!(
            "Refusing {}: Skill '{locked_name}' is locked by the user, so the agent cannot change it: skill_manage, write_file, patch and terminal all refuse. Don't retry or work around it (no copying it under another name); tell the user what you would change. They can unlock it with `hermes curator unlock {locked_name}` or the lock switch in Desktop.",
            op.action
        ),
        json!({"_locked": true}),
    ))
}

/// Pinned/essential delete refusal (upstream `_pinned_guard`).
fn pinned_refusal(ledger: &UsageLedger, op: &ManageOp, entry: &SkillEntry) -> Option<String> {
    let candidates = candidate_names(&op.name, Some(entry));
    if candidates
        .iter()
        .any(|c| ESSENTIAL_SKILLS.contains(&c.as_str()))
    {
        return Some(format!(
            "Skill '{}' is essential to Hermes (the agent's own operating manual referenced by the system prompt) and cannot be deleted. Patches and edits are still allowed.",
            op.name
        ));
    }
    if candidates
        .iter()
        .any(|c| ledger.get(c).is_some_and(|r| r.pinned))
    {
        return Some(format!(
            "Skill '{}' is pinned and cannot be deleted by skill_manage. Ask the user to run `hermes curator unpin {}` if they want to delete it. Patches and edits are allowed on pinned skills; only deletion is blocked.",
            op.name, op.name
        ));
    }
    None
}

/// Pre-write content scan (see module docs). Quotes finding kinds
/// only — never the matched text.
fn scan_refusal(scanner: Option<&dyn SecretScanner>, content: &str) -> Option<String> {
    let scanner = scanner?;
    let findings = scanner.scan_text(content);
    if findings.is_empty() {
        return None;
    }
    let mut kinds: Vec<String> = findings.iter().map(|f| f.kind.clone()).collect();
    kinds.sort();
    kinds.dedup();
    Some(format!(
        "Security scan blocked this skill content ({} finding(s): {}). Remove the flagged credential-shaped content and retry. Nothing was changed.",
        findings.len(),
        kinds.join(", ")
    ))
}

fn now_epoch_seconds() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Post-success ledger + audit side effects (upstream
/// `_record_success` subset). Telemetry failures are surfaced as
/// `*_warning` keys on the success payload, never swallowed.
fn record_success(
    ctx: &ManageContext,
    ledger: &mut UsageLedger,
    op: &ManageOp,
    payload: &mut Value,
) {
    let mut warnings = Vec::new();
    let result = match op.action.as_str() {
        "create" => ledger.record_created(&op.name, None),
        "delete" => ledger.forget(&op.name).map(|_| ()),
        "edit" | "patch" | "write_file" | "remove_file" => ledger.bump_patch(&op.name),
        _ => Ok(()),
    };
    if let Err(error) = result {
        warnings.push(format!("usage ledger update failed: {error}"));
    }
    let mut evidence = serde_json::Map::new();
    if let Some(file_path) = &op.file_path {
        evidence.insert("file_path".to_owned(), json!(file_path));
    }
    if let Some(absorbed) = &op.absorbed_into {
        evidence.insert("absorbed_into".to_owned(), json!(absorbed));
    }
    let detail = payload
        .get("message")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    if let Err(e) = append_audit(
        &ctx.audit_profile_home,
        "skill_manage",
        &op.action,
        &op.name,
        &detail,
        Value::Object(evidence),
        now_epoch_seconds(),
    ) {
        warnings.push(format!("audit ledger append failed: {e}"));
    }
    if !warnings.is_empty()
        && let Some(map) = payload.as_object_mut()
    {
        map.insert("ledger_warnings".to_owned(), json!(warnings));
    }
}

/// Text-slot owner hints (upstream `_TEXT_SLOT_OWNER` subset).
fn misplaced_text_hint(action: &str, op: &ManageOp) -> String {
    let (reads, destination): (&[&str], &str) = match action {
        "create" | "edit" => (&["content"], "'content'"),
        "patch" => (
            &["content", "new_string"],
            "old_string/new_string (targeted) or 'content' (full rewrite, last resort)",
        ),
        "write_file" => (&["file_content"], "'file_content'"),
        _ => return String::new(),
    };
    let owners: [(&str, &str); 3] = [
        ("content", "create (and a full-rewrite patch)"),
        ("new_string", "a targeted patch (with old_string)"),
        ("file_content", "write_file"),
    ];
    let carried: Vec<String> = owners
        .iter()
        .filter(|(key, _)| !reads.contains(key))
        .filter(|(key, _)| match *key {
            "content" => op.content.is_some(),
            "new_string" => op.new_string.is_some(),
            "file_content" => op.file_content.is_some(),
            _ => false,
        })
        .map(|(key, owner)| format!("'{key}' (that key is for {owner})"))
        .collect();
    if carried.is_empty() {
        String::new()
    } else {
        format!(
            " Note: this op carries {} — move that text to {}.",
            carried.join(" and "),
            destination
        )
    }
}

/// Per-op argument-shape error (upstream `_op_shape_error`), checked
/// before any effect so a batch rejects a misfiled op up front.
pub fn op_shape_error(op: &ManageOp) -> Option<String> {
    let missing = |value: &Option<String>| value.as_deref().is_none_or(|v| v.is_empty());
    let error = match op.action.as_str() {
        "create" if missing(&op.content) => Some(
            "content is required for 'create'. Provide the full SKILL.md text (frontmatter + body)."
                .to_owned(),
        ),
        "edit" if missing(&op.content) => Some(
            "content is required for a full rewrite. Provide the full updated SKILL.md text."
                .to_owned(),
        ),
        "write_file" => {
            if missing(&op.file_path) {
                Some(
                    "file_path is required for 'write_file'. Example: 'references/api-guide.md'"
                        .to_owned(),
                )
            } else if op.file_content.is_none() {
                Some("file_content is required for 'write_file'.".to_owned())
            } else {
                None
            }
        }
        "remove_file" if missing(&op.file_path) => {
            Some("file_path is required for 'remove_file'.".to_owned())
        }
        "patch" => {
            let content = op.content.as_deref().unwrap_or("");
            if !content.is_empty()
                && (op.old_string.as_deref().is_some_and(|v| !v.is_empty())
                    || op.new_string.is_some())
            {
                Some(PATCH_EITHER_OR.to_owned())
            } else if !content.is_empty() {
                None
            } else if op.old_string.as_deref().is_none_or(|v| v.is_empty()) {
                Some(PATCH_NEEDS_OLD_STRING.to_owned())
            } else if op.new_string.is_none() {
                Some(PATCH_NEEDS_NEW_STRING.to_owned())
            } else {
                None
            }
        }
        _ => None,
    };
    error.map(|e| format!("{e}{}", misplaced_text_hint(&op.action, op)))
}

fn read_text_lossy(path: &Path) -> Result<String, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

fn write_atomic(path: &Path, content: &str) -> Result<(), String> {
    atomic_write(path, content.as_bytes())
        .map_err(|e| format!("cannot write {}: {e}", path.display()))
}

fn rmdir_if_empty(parent: &Path, stop: &Path) {
    if parent != stop
        && parent.is_dir()
        && std::fs::read_dir(parent).is_ok_and(|mut rd| rd.next().is_none())
    {
        let _ = std::fs::remove_dir(parent);
    }
}

fn canonical_or_lexical(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
}

/// Defense-in-depth delete target check (upstream
/// `_validate_delete_target`).
fn validate_delete_target(ctx: &ManageContext, skill_dir: &Path) -> Option<String> {
    if std::fs::symlink_metadata(skill_dir).is_ok_and(|m| m.file_type().is_symlink()) {
        return Some(format!(
            "Refusing to delete '{}': the skill directory is a symlink/junction. Remove the link target manually if intended.",
            skill_dir.display()
        ));
    }
    let resolved = canonical_or_lexical(skill_dir);
    for root in &ctx.roots {
        let canonical_root = canonical_or_lexical(root);
        if resolved == canonical_root {
            return Some(format!(
                "Refusing to delete '{}': resolves to the skills root itself, which would remove every installed skill.",
                skill_dir.display()
            ));
        }
        if resolved.starts_with(&canonical_root) {
            return None;
        }
    }
    Some(format!(
        "Refusing to delete '{}': path does not resolve inside any known skills root.",
        skill_dir.display()
    ))
}

fn containing_root(ctx: &ManageContext, skill_dir: &Path) -> PathBuf {
    let resolved = canonical_or_lexical(skill_dir);
    for root in &ctx.roots {
        if resolved.starts_with(canonical_or_lexical(root)) {
            return root.clone();
        }
    }
    ctx.create_root.clone()
}

fn locate(ctx: &ManageContext, op: &ManageOp, suffix: &str) -> Result<SkillEntry, Value> {
    find_skill(ctx, &op.name).ok_or_else(|| refusal(skill_not_found_error(&op.name, suffix)))
}

/// Validate the planned create target directory against the
/// canonical create root before anything is written (resolver
/// containment policy: judged on canonical paths, so a category
/// symlink landing inside the root is allowed, one escaping the
/// root is refused). Walks the existing component chain from the
/// create root to the target's parent: every existing prefix must
/// canonicalize inside the canonical create root and be a
/// directory. A missing create root has no link components to
/// escape through, so it validates here and is re-checked after
/// the directories are created. Residual: a link swapped between
/// this check and `create_dir` is caught by the caller re-running
/// this check after `create_dir_all` and by the canonical
/// skill-dir check before the write; a swap in the final window
/// is the documented TOCTOU residual.
fn validate_create_containment(ctx: &ManageContext, op: &ManageOp) -> Result<PathBuf, String> {
    let skill_dir = resolve_create_dir(ctx, op);
    let Some(parent) = skill_dir.parent() else {
        return Err(format!(
            "refusing to create skill '{}': target {} has no parent directory",
            op.name,
            skill_dir.display()
        ));
    };
    let canonical_root = match std::fs::canonicalize(&ctx.create_root) {
        Ok(root) => root,
        Err(source) => {
            if std::fs::symlink_metadata(&ctx.create_root).is_ok() {
                return Err(format!(
                    "refusing to create skill '{}': the skills create root {} cannot be \
                     resolved ({source}); nothing was written",
                    op.name,
                    ctx.create_root.display()
                ));
            }
            return Ok(skill_dir);
        }
    };
    let Ok(rel) = parent.strip_prefix(&ctx.create_root) else {
        return Err(format!(
            "refusing to create skill '{}': target {} is not inside the skills create \
             root {}",
            op.name,
            skill_dir.display(),
            ctx.create_root.display()
        ));
    };
    let mut lexical = ctx.create_root.clone();
    for component in rel.components() {
        lexical.push(component.as_os_str());
        if std::fs::symlink_metadata(&lexical).is_err() {
            break;
        }
        let canonical = std::fs::canonicalize(&lexical).map_err(|e| {
            format!(
                "refusing to create skill '{}': {} cannot be resolved ({e}); nothing was \
                 written",
                op.name,
                lexical.display()
            )
        })?;
        if !canonical.starts_with(&canonical_root) {
            return Err(format!(
                "refusing to create skill '{}': {} resolves to {}, outside the skills \
                 create root {}; remove or replace the link and retry",
                op.name,
                lexical.display(),
                canonical.display(),
                canonical_root.display()
            ));
        }
        if !canonical.is_dir() {
            return Err(format!(
                "refusing to create skill '{}': {} resolves to {}, which is not a \
                 directory; nothing was written",
                op.name,
                lexical.display(),
                canonical.display()
            ));
        }
    }
    Ok(skill_dir)
}

/// Preflight occupancy check for a batch `create`: the planned
/// target dir must not already exist as anything but an empty
/// directory. A nonempty (or non-directory, or symlinked, or
/// unreadable) target without a discoverable skill entry is a
/// validation error here — before any snapshot is taken — so
/// rollback is never handed a recorded path to a pre-existing
/// directory the batch does not own. Mirrors the refusal the
/// single-create path applies at write time.
fn validate_create_target_unoccupied(op_name: &str, target: &Path) -> Result<(), String> {
    let occupied = || {
        format!(
            "Cannot create skill '{op_name}': {} already exists (not an empty directory, \
             or unreadable). Choose another name, or move/remove that path and retry.",
            target.display()
        )
    };
    match std::fs::symlink_metadata(target) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!(
            "cannot check create target {} for skill '{op_name}': {e}",
            target.display()
        )),
        Ok(meta) if meta.file_type().is_symlink() => Err(occupied()),
        Ok(meta) if meta.is_dir() => match std::fs::read_dir(target) {
            Ok(mut rd) => {
                if rd.next().is_none() {
                    Ok(())
                } else {
                    Err(occupied())
                }
            }
            Err(_) => Err(occupied()),
        },
        Ok(_) => Err(occupied()),
    }
}

/// Final canonical containment check before a create writes:
/// both the create root and the skill dir must canonicalize,
/// and the skill dir must stay inside the root. A
/// canonicalization failure on either side is a refusal —
/// never a fall-through to the write attempt.
fn validate_final_create_containment(
    ctx: &ManageContext,
    op_name: &str,
    skill_dir: &Path,
) -> Result<(), String> {
    let canonical_root = std::fs::canonicalize(&ctx.create_root).map_err(|e| {
        format!(
            "refusing to create skill '{op_name}': the skills create root {} cannot be \
             resolved ({e}); nothing was written",
            ctx.create_root.display()
        )
    })?;
    let canonical_skill = std::fs::canonicalize(skill_dir).map_err(|e| {
        format!(
            "refusing to create skill '{op_name}': {} cannot be resolved ({e}); nothing \
             was written",
            skill_dir.display()
        )
    })?;
    if !canonical_skill.starts_with(&canonical_root) {
        return Err(format!(
            "refusing to create skill '{op_name}': {} resolves to {}, outside the skills \
             create root {}; nothing was written",
            skill_dir.display(),
            canonical_skill.display(),
            canonical_root.display()
        ));
    }
    Ok(())
}

fn create_skill(ctx: &ManageContext, scanner: Option<&dyn SecretScanner>, op: &ManageOp) -> Value {
    let content = op.content.as_deref().unwrap_or("");
    if let Some(err) = validate_name(&op.name)
        .or_else(|| validate_category(op.category.as_deref()))
        .or_else(|| validate_frontmatter(content))
        .or_else(|| validate_content_size(content, "SKILL.md"))
        .or_else(|| description_budget_error(content, None))
    {
        return refusal(err);
    }
    if let Some(existing) = find_skill(ctx, &op.name) {
        return refusal(format!(
            "A skill named '{}' already exists at {}.",
            op.name,
            existing.dir.display()
        ));
    }
    if let Some(err) = scan_refusal(scanner, content) {
        return refusal(err);
    }
    let category = op
        .category
        .as_deref()
        .map(str::trim)
        .filter(|c| !c.is_empty());
    // Category-symlink containment BEFORE any write (including
    // directory creation through a linked category).
    let skill_dir = match validate_create_containment(ctx, op) {
        Ok(dir) => dir,
        Err(e) => return refusal(e),
    };
    if let Some(parent) = skill_dir.parent()
        && let Err(e) = std::fs::create_dir_all(parent)
    {
        return refusal(format!("cannot create {}: {e}", parent.display()));
    }
    // Re-validate now that the parent chain exists (a chain that
    // was absent above is canonicalized for the first time here).
    let skill_dir = match validate_create_containment(ctx, op) {
        Ok(dir) => dir,
        Err(e) => return refusal(e),
    };
    let mut created_dir = false;
    match std::fs::create_dir(&skill_dir) {
        Ok(()) => created_dir = true,
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            let usable = std::fs::symlink_metadata(&skill_dir).is_ok_and(|m| {
                !m.file_type().is_symlink()
                    && m.is_dir()
                    && std::fs::read_dir(&skill_dir).is_ok_and(|mut rd| rd.next().is_none())
            });
            if !usable {
                return refusal(format!(
                    "Cannot create skill '{}': {} already exists (not an empty directory, or unreadable). Choose another name, or move/remove that path and retry.",
                    op.name,
                    skill_dir.display()
                ));
            }
        }
        Err(e) => {
            return refusal(format!("cannot create {}: {e}", skill_dir.display()));
        }
    }
    // Final canonical check on the skill dir itself before the
    // write: a parent swapped to an outside target after the
    // re-validation above must not receive the file, and a
    // canonicalization failure on either side refuses rather
    // than falling through to the write.
    if let Err(mut msg) = validate_final_create_containment(ctx, &op.name, &skill_dir) {
        if created_dir && let Err(cleanup) = std::fs::remove_dir(&skill_dir) {
            msg.push_str(&format!(
                "; cleanup of the created directory {} also failed: {cleanup}",
                skill_dir.display()
            ));
        }
        return refusal(msg);
    }
    let skill_md = skill_dir.join("SKILL.md");
    if let Err(e) = write_atomic(&skill_md, content) {
        let mut msg = e;
        if created_dir && let Err(cleanup) = std::fs::remove_dir(&skill_dir) {
            msg.push_str(&format!(
                "; cleanup of the created directory {} also failed: {cleanup}",
                skill_dir.display()
            ));
        }
        return refusal(msg);
    }
    let display = skill_dir
        .strip_prefix(&ctx.create_root)
        .map(|rel| rel.to_string_lossy().replace('\\', "/"))
        .unwrap_or_else(|_| skill_dir.display().to_string());
    let mut payload = json!({
        "success": true,
        "message": format!("Skill '{}' created.", op.name),
        "path": display,
        "skill_md": skill_md.display().to_string(),
        "hint": format!(
            "To add reference files, templates, or scripts, use skill_manage(action='write_file', name='{}', file_path='references/example.md', file_content='...')",
            op.name
        ),
    });
    if let Some(category) = category
        && let Some(map) = payload.as_object_mut()
    {
        map.insert("category".to_owned(), json!(category));
    }
    ok(payload)
}

fn edit_skill(ctx: &ManageContext, scanner: Option<&dyn SecretScanner>, op: &ManageOp) -> Value {
    let content = op.content.as_deref().unwrap_or("");
    if let Some(err) =
        validate_frontmatter(content).or_else(|| validate_content_size(content, "SKILL.md"))
    {
        return refusal(err);
    }
    let entry = match locate(ctx, op, "") {
        Ok(entry) => entry,
        Err(payload) => return payload,
    };
    let target = entry.dir.join("SKILL.md");
    let before = read_text_lossy(&target).ok();
    if let Some(err) = description_budget_error(content, before.as_deref()) {
        return refusal(err);
    }
    if let Some(err) = scan_refusal(scanner, content) {
        return refusal(err);
    }
    match write_atomic(&target, content) {
        Ok(()) => ok(json!({
            "success": true,
            "message": format!("Skill '{}' updated (full rewrite).", op.name),
            "path": entry.dir.display().to_string(),
        })),
        Err(e) => refusal(e),
    }
}

fn clip_chars(text: &str, n: usize) -> String {
    let mut clipped: String = text.chars().take(n).collect();
    if text.chars().count() > n {
        clipped.push_str("...");
    }
    clipped
}

fn patch_skill(ctx: &ManageContext, scanner: Option<&dyn SecretScanner>, op: &ManageOp) -> Value {
    // Content-only patch is a full rewrite (upstream `_act_patch`).
    if op.content.as_deref().is_some_and(|c| !c.is_empty()) {
        return edit_skill(ctx, scanner, op);
    }
    let old_string = op.old_string.as_deref().unwrap_or("");
    let new_string = op.new_string.as_deref().unwrap_or("");
    if old_string == new_string {
        return refusal(
            "old_string and new_string are identical; nothing would change. Provide a different replacement."
                .to_owned(),
        );
    }
    let entry = match locate(ctx, op, "") {
        Ok(entry) => entry,
        Err(payload) => return payload,
    };
    let file_path = op.file_path.as_deref().filter(|p| !p.trim().is_empty());
    let target = match file_path {
        Some(file_path) => {
            if let Some(err) = validate_file_path(file_path) {
                return refusal(err);
            }
            match resolve_within_skill_dir(&entry.dir, file_path) {
                Ok(target) => target,
                Err(err) => return refusal(err),
            }
        }
        None => entry.dir.join("SKILL.md"),
    };
    let label = file_path.unwrap_or("SKILL.md");
    if !target.is_file() {
        let rel = target
            .strip_prefix(&entry.dir)
            .map(|r| r.display().to_string())
            .unwrap_or_else(|_| label.to_owned());
        return refusal(format!("File not found: {rel}"));
    }
    let content = match read_text_lossy(&target) {
        Ok(content) => content,
        Err(e) => return refusal(e),
    };
    let matches = content.matches(old_string).count();
    if matches == 0 {
        return refusal_extra(
            format!(
                "No exact match for old_string in {label} of skill '{}'. Read the file via skill_view and copy the snippet verbatim.",
                op.name
            ),
            json!({"file_preview": clip_chars(&content, 500)}),
        );
    }
    if matches > 1 && !op.replace_all {
        return refusal_extra(
            format!(
                "old_string occurs {matches} times in {label} of skill '{}'; refusing to guess. Add surrounding context to make it unique, or pass replace_all=true.",
                op.name
            ),
            json!({"file_preview": clip_chars(&content, 500)}),
        );
    }
    let new_content = if op.replace_all {
        content.replace(old_string, new_string)
    } else {
        content.replacen(old_string, new_string, 1)
    };
    if let Some(err) = validate_content_size(&new_content, label) {
        return refusal(err);
    }
    let is_skill_md = target == entry.dir.join("SKILL.md");
    if file_path.is_none()
        && let Some(err) = validate_frontmatter(&new_content)
    {
        return refusal(format!("Patch would break SKILL.md structure: {err}"));
    }
    if is_skill_md && let Some(err) = description_budget_error(&new_content, Some(&content)) {
        return refusal(err);
    }
    if let Some(err) = scan_refusal(scanner, &new_content) {
        return refusal(err);
    }
    match write_atomic(&target, &new_content) {
        Ok(()) => ok(json!({
            "success": true,
            "message": format!(
                "Patched {label} in skill '{}' ({matches} replacement{}).",
                op.name,
                if matches > 1 { "s" } else { "" }
            ),
        })),
        Err(e) => refusal(e),
    }
}

fn delete_skill(ctx: &ManageContext, ledger: &UsageLedger, op: &ManageOp) -> Value {
    let entry = match locate(ctx, op, "") {
        Ok(entry) => entry,
        Err(payload) => return payload,
    };
    if let Some(err) = pinned_refusal(ledger, op, &entry) {
        return refusal(err);
    }
    let absorbed = op.absorbed_into.as_deref().map(str::trim).unwrap_or("");
    if !absorbed.is_empty() {
        if absorbed == op.name {
            return refusal(format!(
                "absorbed_into='{absorbed}' cannot equal the skill being deleted."
            ));
        }
        if find_skill(ctx, absorbed).is_none() {
            return refusal(format!(
                "absorbed_into='{absorbed}' does not exist. Create or patch the umbrella skill first, then retry the delete."
            ));
        }
    }
    if let Some(err) = validate_delete_target(ctx, &entry.dir) {
        return refusal(err);
    }
    let root = containing_root(ctx, &entry.dir);
    let parent = entry.dir.parent().map(Path::to_path_buf);
    if let Err(e) = std::fs::remove_dir_all(&entry.dir) {
        return refusal(format!("failed to delete skill '{}': {e}", op.name));
    }
    if let Some(parent) = parent {
        rmdir_if_empty(&parent, &root);
    }
    let note = if absorbed.is_empty() {
        String::new()
    } else {
        format!(" Content absorbed into '{absorbed}'.")
    };
    ok(json!({
        "success": true,
        "message": format!("Skill '{}' deleted.{note}", op.name),
    }))
}

fn write_support_file(
    ctx: &ManageContext,
    scanner: Option<&dyn SecretScanner>,
    op: &ManageOp,
) -> Value {
    let file_path = op.file_path.as_deref().unwrap_or("");
    if let Some(err) = validate_file_path(file_path) {
        return refusal(err);
    }
    let content = op.file_content.as_deref().unwrap_or("");
    let bytes = content.len();
    if bytes > MAX_SKILL_FILE_BYTES {
        return refusal(format!(
            "File content is {} bytes (limit: {} bytes / 1 MiB). Consider splitting into smaller files.",
            grouped(bytes),
            grouped(MAX_SKILL_FILE_BYTES)
        ));
    }
    if let Some(err) = validate_content_size(content, file_path) {
        return refusal(err);
    }
    let entry = match locate(ctx, op, " Create it first with action='create'.") {
        Ok(entry) => entry,
        Err(payload) => return payload,
    };
    let target = match resolve_within_skill_dir(&entry.dir, file_path) {
        Ok(target) => target,
        Err(err) => return refusal(err),
    };
    if target == entry.dir.join("SKILL.md") {
        let before = read_text_lossy(&target).ok();
        if let Some(err) = validate_frontmatter(content) {
            return refusal(err);
        }
        if let Some(err) = description_budget_error(content, before.as_deref()) {
            return refusal(err);
        }
    }
    if let Some(err) = scan_refusal(scanner, content) {
        return refusal(err);
    }
    match write_atomic(&target, content) {
        Ok(()) => ok(json!({
            "success": true,
            "message": format!("File '{file_path}' written to skill '{}'.", op.name),
            "path": target.display().to_string(),
        })),
        Err(e) => refusal(e),
    }
}

fn remove_support_file(ctx: &ManageContext, op: &ManageOp) -> Value {
    let file_path = op.file_path.as_deref().unwrap_or("");
    if let Some(err) = validate_file_path(file_path) {
        return refusal(err);
    }
    let entry = match locate(ctx, op, "") {
        Ok(entry) => entry,
        Err(payload) => return payload,
    };
    let target = match resolve_within_skill_dir(&entry.dir, file_path) {
        Ok(target) => target,
        Err(err) => return refusal(err),
    };
    if !target.is_file() {
        let available = available_skill_files(&entry.dir);
        let available = if available.as_object().is_some_and(|m| m.is_empty()) {
            Value::Null
        } else {
            available
        };
        return refusal_extra(
            format!("File '{file_path}' not found in skill '{}'.", op.name),
            json!({"available_files": available}),
        );
    }
    if let Err(e) = std::fs::remove_file(&target) {
        return refusal(format!("failed to remove '{file_path}': {e}"));
    }
    let mut parent = target.parent().map(Path::to_path_buf);
    while let Some(dir) = parent {
        if dir == entry.dir {
            break;
        }
        let next = dir.parent().map(Path::to_path_buf);
        rmdir_if_empty(&dir, &entry.dir);
        parent = next;
    }
    ok(json!({
        "success": true,
        "message": format!("File '{file_path}' removed from skill '{}'.", op.name),
    }))
}

/// Apply one `skill_manage` op. Always returns an upstream-shaped
/// payload (success or `{success:false, error}`); never panics.
/// On success the usage-ledger and audit side effects are recorded
/// immediately (see `record_success`).
pub fn apply_manage_op(
    ctx: &ManageContext,
    scanner: Option<&Arc<dyn SecretScanner>>,
    op: &ManageOp,
) -> Value {
    with_usage_write(ctx, |ledger| {
        apply_manage_op_inner(ctx, ledger, scanner, op, true)
    })
}

fn with_usage_write(ctx: &ManageContext, edit: impl FnOnce(&mut UsageLedger) -> Value) -> Value {
    let mut payload = Value::Null;
    let result = UsageLedger::load(&ctx.ledger_path)
        .and_then(|mut ledger| ledger.update(|current| payload = edit(current)));
    if let Err(error) = result {
        if payload["success"] != true {
            return refusal_extra(
                format!("Cannot verify skill lock state in skills/.usage.json: {error}"),
                json!({"_locked": true}),
            );
        }
        let mut warnings = payload["ledger_warnings"]
            .as_array()
            .cloned()
            .unwrap_or_default();
        warnings.push(json!(format!("usage ledger update failed: {error}")));
        payload["ledger_warnings"] = json!(warnings);
    }
    payload
}

/// As [`apply_manage_op`], with the ledger/audit side effects made
/// explicit: batch application passes `record: false` and records
/// every op only after the whole batch succeeds, so a rolled-back
/// batch leaves no ledger/audit trace of reverted ops.
fn apply_manage_op_inner(
    ctx: &ManageContext,
    ledger: &mut UsageLedger,
    scanner: Option<&Arc<dyn SecretScanner>>,
    op: &ManageOp,
    record: bool,
) -> Value {
    let scanner_ref = scanner.map(|s| s.as_ref() as &dyn SecretScanner);
    if let Some(err) = op_shape_error(op) {
        return refusal(err);
    }
    // Name validation keys on the basename for non-create actions
    // (upstream `skill_manage`), so `category/name` forms resolve.
    let name_to_validate: String = if op.action == "create" || op.name.is_empty() {
        op.name.clone()
    } else {
        Path::new(&op.name)
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| op.name.clone())
    };
    if let Some(err) = validate_name(&name_to_validate) {
        return refusal(err);
    }
    let entry = if op.action == "create" {
        None
    } else {
        find_skill(ctx, &op.name)
    };
    if let Some(payload) = locked_refusal(ledger, op, entry.as_ref()) {
        return payload;
    }
    let mut payload = match op.action.as_str() {
        "create" => create_skill(ctx, scanner_ref, op),
        "edit" => edit_skill(ctx, scanner_ref, op),
        "patch" => patch_skill(ctx, scanner_ref, op),
        "delete" => delete_skill(ctx, ledger, op),
        "write_file" => write_support_file(ctx, scanner_ref, op),
        "remove_file" => remove_support_file(ctx, op),
        other => {
            return refusal(format!(
                "Unknown action '{other}'. Use: create, edit, patch, delete, write_file, remove_file"
            ));
        }
    };
    if record && payload.get("success").and_then(Value::as_bool) == Some(true) {
        record_success(ctx, ledger, op, &mut payload);
    }
    payload
}

/// Recreate a symlink at `link` pointing at `target` (verbatim,
/// never resolved): snapshot and rollback both preserve links as
/// links instead of dereferencing them into regular files.
fn make_link(target: &Path, link: &Path) -> Result<(), String> {
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(target, link).map_err(|e| {
            format!(
                "cannot link {} -> {}: {e}",
                link.display(),
                target.display()
            )
        })
    }
    #[cfg(windows)]
    {
        let resolved = if target.is_absolute() {
            target.to_path_buf()
        } else {
            link.parent()
                .map(|parent| parent.join(target))
                .unwrap_or_else(|| target.to_path_buf())
        };
        let result = if resolved.is_dir() {
            std::os::windows::fs::symlink_dir(target, link)
        } else {
            std::os::windows::fs::symlink_file(target, link)
        };
        result.map_err(|e| {
            format!(
                "cannot link {} -> {}: {e}",
                link.display(),
                target.display()
            )
        })
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (target, link);
        Err("cannot recreate symlink on this platform".to_owned())
    }
}

/// Copy a skill tree for snapshot/rollback. Symlinks are recreated
/// as symlinks with their verbatim targets (a symlinked directory
/// is stored as a link, never descended); regular files are
/// copied; anything else (fifo, socket, device) is refused
/// honestly instead of being copied or silently dropped.
/// Unix mode bits (permission + set-id/sticky) of `path`, when
/// it can be stated and the platform exposes them.
fn dir_mode_bits(path: &Path) -> Option<u32> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        std::fs::metadata(path).ok().map(|m| m.mode() & 0o7777)
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        None
    }
}

/// Apply recorded unix mode bits to `path` (no-op without a
/// recorded mode or off unix).
fn apply_mode_bits(path: &Path, mode: Option<u32>) -> Result<(), String> {
    #[cfg(unix)]
    if let Some(mode) = mode {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode))
            .map_err(|e| format!("cannot restore mode of {}: {e}", path.display()))?;
    }
    #[cfg(not(unix))]
    {
        let _ = (path, mode);
    }
    Ok(())
}

fn copy_tree(src: &Path, dst: &Path) -> Result<(), String> {
    std::fs::create_dir_all(dst).map_err(|e| format!("cannot create {}: {e}", dst.display()))?;
    let entries =
        std::fs::read_dir(src).map_err(|e| format!("cannot read {}: {e}", src.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| e.to_string())?;
        let from = entry.path();
        let to = dst.join(entry.file_name());
        let meta = std::fs::symlink_metadata(&from).map_err(|e| e.to_string())?;
        let file_type = meta.file_type();
        if file_type.is_symlink() {
            let target = std::fs::read_link(&from)
                .map_err(|e| format!("cannot read link {}: {e}", from.display()))?;
            make_link(&target, &to)?;
        } else if file_type.is_dir() {
            copy_tree(&from, &to)?;
        } else if file_type.is_file() {
            std::fs::copy(&from, &to)
                .map_err(|e| format!("cannot copy {}: {e}", from.display()))?;
        } else {
            return Err(format!(
                "refusing to snapshot {}: unsupported file type (not a regular file, directory, or symlink)",
                from.display()
            ));
        }
    }
    // Directory modes survive the copy (snapshot and restore both
    // go through here), applied last so a restrictive source mode
    // cannot block copying its own children.
    apply_mode_bits(dst, dir_mode_bits(src))?;
    Ok(())
}

/// Recorded pre-batch identity of one touched skill: the exact
/// directory path apply will touch, its snapshot (when it
/// pre-existed), the mode bits of every real directory in it
/// (relative path, `""` for the skill dir itself), and any parent
/// directories a create will bring into existence. Rollback
/// operates on these recorded paths only — never on a fresh
/// discovery lookup, which skips symlinked/pruned skills and
/// could report "rolled back" while a created file remains.
///
/// Rollback is journaled: a recorded path alone does not make it
/// the batch's to remove or restore. `applied` is set only when
/// an op for this skill actually succeeded during apply, and
/// rollback touches `pre_dir` only then. A skill whose op was
/// never reached, or whose create was refused at apply, is left
/// exactly as it was — its recorded path may be a pre-existing
/// directory this batch never owned.
struct Snapshot {
    pre_dir: Option<PathBuf>,
    snap_dir: Option<PathBuf>,
    /// A create target dir existed (empty) before the batch: rollback
    /// recreates it empty instead of removing it outright.
    dir_pre_existed_empty: bool,
    /// `(relative dir, unix mode bits)` for every real directory
    /// under `pre_dir` at snapshot time; restored after rollback.
    dir_modes: Vec<(PathBuf, u32)>,
    /// Parent dirs of a to-be-created skill dir that did not exist
    /// before apply, shallow-first; removed (deepest first) on
    /// rollback when empty.
    created_parent_dirs: Vec<PathBuf>,
    /// Journal: an op for this skill succeeded in this batch.
    /// Only then may rollback remove `pre_dir` (no-snapshot case)
    /// or restore it from `snap_dir`.
    applied: bool,
    /// Journal: an op for this skill reached apply, success or
    /// failure. Gates `created_parent_dirs` cleanup only: a
    /// failed create may have brought empty parent dirs into
    /// existence (removed with `remove_dir`, empty only), but a
    /// skill-dir removal/restore still requires `applied`.
    attempted: bool,
}

/// Walk `root` recording mode bits for real directories only
/// (symlinked dirs are recorded by `copy_tree` as links and keep
/// no mode). Missing/unreadable dirs record nothing.
fn record_dir_modes(root: &Path) -> Vec<(PathBuf, u32)> {
    fn walk(dir: &Path, base: &Path, out: &mut Vec<(PathBuf, u32)>) {
        if let Some(mode) = dir_mode_bits(dir) {
            let rel = dir.strip_prefix(base).unwrap_or(dir).to_path_buf();
            out.push((rel, mode));
        }
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if std::fs::symlink_metadata(&path).is_ok_and(|m| m.is_dir()) {
                walk(&path, base, out);
            }
        }
    }
    let mut out = Vec::new();
    if std::fs::symlink_metadata(root).is_ok_and(|m| m.is_dir()) {
        walk(root, root, &mut out);
    }
    out
}

/// Restore recorded dir modes under `root`, deepest first (a
/// restrictive parent mode must not block restoring children).
fn restore_dir_modes(root: &Path, modes: &[(PathBuf, u32)]) -> Result<(), String> {
    let mut sorted: Vec<&(PathBuf, u32)> = modes.iter().collect();
    sorted.sort_by_key(|(rel, _)| std::cmp::Reverse(rel.components().count()));
    for (rel, mode) in sorted {
        apply_mode_bits(&root.join(rel), Some(*mode))?;
    }
    Ok(())
}

/// Remove the entry at a recorded path: a real dir tree, a plain
/// file, or a symlink (the link itself, never its target).
fn remove_recorded_path(path: &Path) -> Result<(), String> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => std::fs::remove_file(path)
            .map_err(|e| format!("cannot remove link {}: {e}", path.display())),
        Ok(meta) if meta.is_dir() => std::fs::remove_dir_all(path)
            .map_err(|e| format!("cannot remove {}: {e}", path.display())),
        Ok(_) => {
            std::fs::remove_file(path).map_err(|e| format!("cannot remove {}: {e}", path.display()))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!("cannot stat {}: {e}", path.display())),
    }
}

/// Roll back every journaled (applied) skill from its recorded
/// snapshot identity; snapshots the batch never applied an op
/// to are left untouched and are not failures. Returns
/// `(note, failed, remaining_paths)`: the note claims "all
/// touched skills rolled back" only when every applied recorded
/// path was actually restored/removed, and says plainly when
/// there was nothing to roll back; any failure is collected per
/// skill with the paths that may remain unrestored, and the
/// caller keeps the snapshots for manual recovery.
fn rollback_batch(
    snapshots: &BTreeMap<String, Snapshot>,
    snap_root: &Path,
) -> (String, bool, Vec<String>) {
    let mut notes: Vec<String> = Vec::new();
    let mut remaining: Vec<String> = Vec::new();
    // Parent dirs created by `create` ops are removed once, after
    // every skill dir is dealt with: several created skills can
    // share one new category dir, and removing it after the first
    // skill would falsely report a partial rollback.
    let mut created_parent_dirs: Vec<PathBuf> = Vec::new();
    let mut any_applied = false;
    for (name, snapshot) in snapshots {
        if snapshot.attempted {
            created_parent_dirs.extend(snapshot.created_parent_dirs.iter().cloned());
        }
        if !snapshot.applied {
            // Journaled rollback: this batch never created or
            // changed this skill (its op was never reached, or
            // its apply was refused), so its recorded path is
            // not ours to remove or restore — leave it exactly
            // as it was, even if it is a pre-existing directory.
            continue;
        }
        any_applied = true;
        let mut errors: Vec<String> = Vec::new();
        let mut own_remaining: Vec<String> = Vec::new();
        let mut fail = |error: String, path: &Path| {
            own_remaining.push(path.display().to_string());
            errors.push(error);
        };
        match (&snapshot.snap_dir, &snapshot.pre_dir) {
            (None, Some(pre_dir)) => {
                // Created by this batch (or its target pre-existed
                // empty): delete the recorded dir itself. No
                // discovery lookup — a skill created through a
                // linked category is invisible to discovery, and
                // rediscovering here previously reported success
                // while the created tree remained.
                if let Err(e) = remove_recorded_path(pre_dir) {
                    fail(e, pre_dir);
                } else if snapshot.dir_pre_existed_empty {
                    match std::fs::create_dir_all(pre_dir) {
                        Ok(()) => {
                            if let Err(e) = restore_dir_modes(pre_dir, &snapshot.dir_modes) {
                                fail(e, pre_dir);
                            }
                        }
                        Err(e) => {
                            fail(
                                format!("cannot recreate {}: {e}", pre_dir.display()),
                                pre_dir,
                            );
                        }
                    }
                }
            }
            (Some(snap), Some(pre_dir)) => {
                // Pre-existing skill: clear the recorded dir and
                // restore the snapshot there, by recorded identity.
                if let Err(e) = remove_recorded_path(pre_dir) {
                    fail(e, pre_dir);
                } else if let Err(e) = copy_tree(snap, pre_dir) {
                    fail(e, pre_dir);
                } else if let Err(e) = restore_dir_modes(pre_dir, &snapshot.dir_modes) {
                    fail(e, pre_dir);
                }
            }
            (Some(_), None) => {
                errors.push("snapshot has no recorded target dir".to_owned());
            }
            (None, None) => {
                errors.push("snapshot recorded no target dir".to_owned());
            }
        }
        if !errors.is_empty() {
            notes.push(format!(
                "ROLLBACK INCOMPLETE for '{name}' ({}); remaining path(s) may not be \
                 restored: {}; snapshot preserved at '{}'",
                errors.join("; "),
                own_remaining.join(", "),
                snap_root.display()
            ));
            remaining.extend(own_remaining);
        }
    }
    // Created parent dirs go back last, deepest first, each once.
    created_parent_dirs.sort();
    created_parent_dirs.dedup();
    created_parent_dirs.sort_by_key(|p| std::cmp::Reverse(p.components().count()));
    let mut parent_errors: Vec<String> = Vec::new();
    let mut parent_remaining: Vec<String> = Vec::new();
    for dir in &created_parent_dirs {
        if std::fs::symlink_metadata(dir).is_err() {
            continue;
        }
        if let Err(e) = std::fs::remove_dir(dir) {
            parent_errors.push(format!("cannot remove created dir {}: {e}", dir.display()));
            parent_remaining.push(dir.display().to_string());
        }
    }
    if !parent_errors.is_empty() {
        notes.push(format!(
            "ROLLBACK INCOMPLETE for created parent dir(s) ({}); remaining path(s) may not \
             be restored: {}; snapshot preserved at '{}'",
            parent_errors.join("; "),
            parent_remaining.join(", "),
            snap_root.display()
        ));
        remaining.extend(parent_remaining);
    }
    (
        if notes.is_empty() && any_applied {
            "all touched skills rolled back".to_owned()
        } else if notes.is_empty() {
            "no applied batch effects to roll back; untouched paths left unchanged".to_owned()
        } else {
            notes.join("; ")
        },
        !notes.is_empty(),
        remaining,
    )
}

fn resolve_create_dir(ctx: &ManageContext, op: &ManageOp) -> PathBuf {
    let category = op
        .category
        .as_deref()
        .map(str::trim)
        .filter(|c| !c.is_empty());
    match category {
        Some(category) => ctx.create_root.join(category).join(&op.name),
        None => ctx.create_root.join(&op.name),
    }
}

/// Opaque snapshot directory inside `snap_root`: a monotonic
/// counter plus the process id. No user-supplied name component
/// ever reaches the snapshot path, so a path-shaped skill name
/// cannot steer a snapshot copy outside the temp dir.
static SNAPSHOT_COUNTER: AtomicUsize = AtomicUsize::new(0);

fn opaque_snapshot_dir(snap_root: &Path) -> PathBuf {
    let n = SNAPSHOT_COUNTER.fetch_add(1, Ordering::Relaxed);
    snap_root.join(format!("snap-{}-{n}", std::process::id()))
}

/// Batch preflight refusal payload: the batch aborted before any
/// snapshot or effect, so nothing changed and nothing was recorded.
fn validation_failure(index: usize, action: &str, name: &str, err: String) -> Value {
    json!({
        "success": false,
        "error": format!(
            "operations[{index}] ({action} on '{name}') failed validation: {err} — batch aborted before any snapshot or effect; nothing was changed."
        ),
        "failed_index": index,
        "validated_before_failure": index,
    })
}

/// POSIX relative key for the batch virtual overlay.
fn rel_posix(file_path: &str) -> String {
    file_path
        .split('/')
        .filter(|p| !p.is_empty() && *p != ".")
        .collect::<Vec<_>>()
        .join("/")
}

/// Content of one skill file in the batch virtual state: the
/// overlay value when an earlier op touched the file (`None` =
/// removed), otherwise the current on-disk content.
fn virtual_read(
    overlay: &BTreeMap<(String, String), Option<String>>,
    name: &str,
    rel: &str,
    disk_path: &Path,
) -> Option<String> {
    match overlay.get(&(name.to_owned(), rel.to_owned())) {
        Some(value) => value.clone(),
        None => read_text_lossy(disk_path).ok(),
    }
}

/// Directory an op's skill will live in: the discovered entry's
/// dir, or the dir an earlier `create` op in this batch planned.
fn planned_skill_dir(
    name: &str,
    entry: Option<&SkillEntry>,
    create_dirs: &BTreeMap<String, PathBuf>,
) -> Option<PathBuf> {
    entry
        .map(|e| e.dir.clone())
        .or_else(|| create_dirs.get(name).cloned())
}

/// Full-rewrite validation shared by `edit` and content-mode
/// `patch` (mirrors `edit_skill` checks, no effects).
fn validate_full_rewrite(
    scanner: Option<&dyn SecretScanner>,
    op: &ManageOp,
    entry: Option<&SkillEntry>,
    create_dirs: &BTreeMap<String, PathBuf>,
    overlay: &mut BTreeMap<(String, String), Option<String>>,
) -> Result<(), String> {
    let content = op.content.as_deref().unwrap_or("");
    if let Some(err) =
        validate_frontmatter(content).or_else(|| validate_content_size(content, "SKILL.md"))
    {
        return Err(err);
    }
    let dir = planned_skill_dir(&op.name, entry, create_dirs)
        .ok_or_else(|| skill_not_found_error(&op.name, ""))?;
    let before = virtual_read(overlay, &op.name, "SKILL.md", &dir.join("SKILL.md"));
    if let Some(err) = description_budget_error(content, before.as_deref()) {
        return Err(err);
    }
    if let Some(err) = scan_refusal(scanner, content) {
        return Err(err);
    }
    overlay.insert(
        (op.name.clone(), "SKILL.md".to_owned()),
        Some(content.to_owned()),
    );
    Ok(())
}

/// Full pre-effect validation of one batch op against the virtual
/// state earlier ops leave behind. Mirrors the per-action appliers'
/// checks (resolve targets, scan supplied/resulting content,
/// frontmatter/shape guards, patch matching) so an op that passes
/// here fails at apply time only on real I/O errors, which the
/// snapshot rollback then covers honestly. Locks are checked by
/// the caller (`locked_refusal`), as in the appliers' caller.
fn validate_batch_op(
    ctx: &ManageContext,
    scanner: Option<&dyn SecretScanner>,
    op: &ManageOp,
    entry: Option<&SkillEntry>,
    create_dirs: &mut BTreeMap<String, PathBuf>,
    overlay: &mut BTreeMap<(String, String), Option<String>>,
) -> Result<(), String> {
    match op.action.as_str() {
        "create" => {
            let content = op.content.as_deref().unwrap_or("");
            if let Some(existing) = entry {
                return Err(format!(
                    "A skill named '{}' already exists at {}.",
                    op.name,
                    existing.dir.display()
                ));
            }
            if let Some(err) = validate_frontmatter(content)
                .or_else(|| validate_content_size(content, "SKILL.md"))
                .or_else(|| description_budget_error(content, None))
            {
                return Err(err);
            }
            if let Some(err) = scan_refusal(scanner, content) {
                return Err(err);
            }
            // Same category containment as the single-create path,
            // enforced during preflight so an escaping create
            // aborts the batch before any snapshot or effect.
            let target_dir = validate_create_containment(ctx, op)?;
            // Occupancy: an existing target that is not an empty
            // dir (a nonempty nondiscoverable dir, a file, a link)
            // aborts preflight before any snapshot records its
            // path for rollback.
            validate_create_target_unoccupied(&op.name, &target_dir)?;
            overlay.insert(
                (op.name.clone(), "SKILL.md".to_owned()),
                Some(content.to_owned()),
            );
            create_dirs.insert(op.name.clone(), target_dir);
            Ok(())
        }
        "edit" => validate_full_rewrite(scanner, op, entry, create_dirs, overlay),
        "patch" => {
            // Content-only patch is a full rewrite (as in `patch_skill`).
            if op.content.as_deref().is_some_and(|c| !c.is_empty()) {
                return validate_full_rewrite(scanner, op, entry, create_dirs, overlay);
            }
            let old_string = op.old_string.as_deref().unwrap_or("");
            let new_string = op.new_string.as_deref().unwrap_or("");
            if old_string == new_string {
                return Err(
                    "old_string and new_string are identical; nothing would change. Provide a different replacement."
                        .to_owned(),
                );
            }
            let dir = planned_skill_dir(&op.name, entry, create_dirs)
                .ok_or_else(|| skill_not_found_error(&op.name, ""))?;
            let file_path = op.file_path.as_deref().filter(|p| !p.trim().is_empty());
            let (target, rel) = match file_path {
                Some(file_path) => {
                    if let Some(err) = validate_file_path(file_path) {
                        return Err(err);
                    }
                    let target = resolve_within_skill_dir(&dir, file_path)?;
                    (target, rel_posix(file_path))
                }
                None => (dir.join("SKILL.md"), "SKILL.md".to_owned()),
            };
            let label = file_path.unwrap_or("SKILL.md");
            let content = virtual_read(overlay, &op.name, &rel, &target)
                .ok_or_else(|| format!("File not found: {rel}"))?;
            let matches = content.matches(old_string).count();
            if matches == 0 {
                return Err(format!(
                    "No exact match for old_string in {label} of skill '{}'. Read the file via skill_view and copy the snippet verbatim.",
                    op.name
                ));
            }
            if matches > 1 && !op.replace_all {
                return Err(format!(
                    "old_string occurs {matches} times in {label} of skill '{}'; refusing to guess. Add surrounding context to make it unique, or pass replace_all=true.",
                    op.name
                ));
            }
            let new_content = if op.replace_all {
                content.replace(old_string, new_string)
            } else {
                content.replacen(old_string, new_string, 1)
            };
            if let Some(err) = validate_content_size(&new_content, label) {
                return Err(err);
            }
            let is_skill_md = target == dir.join("SKILL.md");
            if file_path.is_none()
                && let Some(err) = validate_frontmatter(&new_content)
            {
                return Err(format!("Patch would break SKILL.md structure: {err}"));
            }
            if is_skill_md && let Some(err) = description_budget_error(&new_content, Some(&content))
            {
                return Err(err);
            }
            if let Some(err) = scan_refusal(scanner, &new_content) {
                return Err(err);
            }
            overlay.insert((op.name.clone(), rel), Some(new_content));
            Ok(())
        }
        "write_file" => {
            let file_path = op.file_path.as_deref().unwrap_or("");
            if let Some(err) = validate_file_path(file_path) {
                return Err(err);
            }
            let content = op.file_content.as_deref().unwrap_or("");
            if content.len() > MAX_SKILL_FILE_BYTES {
                return Err(format!(
                    "File content is {} bytes (limit: {} bytes / 1 MiB). Consider splitting into smaller files.",
                    grouped(content.len()),
                    grouped(MAX_SKILL_FILE_BYTES)
                ));
            }
            if let Some(err) = validate_content_size(content, file_path) {
                return Err(err);
            }
            let dir = planned_skill_dir(&op.name, entry, create_dirs).ok_or_else(|| {
                skill_not_found_error(&op.name, " Create it first with action='create'.")
            })?;
            let target = resolve_within_skill_dir(&dir, file_path)?;
            if target == dir.join("SKILL.md") {
                if let Some(err) = validate_frontmatter(content) {
                    return Err(err);
                }
                let before = virtual_read(overlay, &op.name, "SKILL.md", &target);
                if let Some(err) = description_budget_error(content, before.as_deref()) {
                    return Err(err);
                }
            }
            if let Some(err) = scan_refusal(scanner, content) {
                return Err(err);
            }
            overlay.insert(
                (op.name.clone(), rel_posix(file_path)),
                Some(content.to_owned()),
            );
            Ok(())
        }
        "remove_file" => {
            let file_path = op.file_path.as_deref().unwrap_or("");
            if let Some(err) = validate_file_path(file_path) {
                return Err(err);
            }
            let dir = planned_skill_dir(&op.name, entry, create_dirs)
                .ok_or_else(|| skill_not_found_error(&op.name, ""))?;
            let target = resolve_within_skill_dir(&dir, file_path)?;
            let rel = rel_posix(file_path);
            if virtual_read(overlay, &op.name, &rel, &target).is_none() {
                return Err(format!(
                    "File '{file_path}' not found in skill '{}'.",
                    op.name
                ));
            }
            overlay.insert((op.name.clone(), rel), None);
            Ok(())
        }
        // Unreachable: the batch loop refuses non-batchable actions
        // (and handles delete) before validation.
        _ => Ok(()),
    }
}

/// Apply an atomic multi-op batch (upstream `_skill_manage_batch`):
/// fully validate every op before any snapshot copy or effect,
/// snapshot every touched skill (opaque dir names), apply in
/// order, roll ALL of them back on any failure. Ledger/audit
/// recording is deferred until the batch succeeds, so rolled-back
/// ops leave no trace there. `delete` is legal only as the sole op.
pub fn apply_manage_batch(
    ctx: &ManageContext,
    scanner: Option<&Arc<dyn SecretScanner>>,
    operations: &[ManageOp],
    default_name: Option<&str>,
) -> Value {
    if operations.is_empty() {
        return refusal("operations must be a non-empty array.".to_owned());
    }
    if operations.len() > BATCH_MAX_OPS {
        return refusal(format!(
            "operations is capped at {BATCH_MAX_OPS} ops per call."
        ));
    }
    if operations.iter().any(|op| op.action == "delete") {
        if operations.len() != 1 {
            return refusal(
                "delete must be the SOLE op in its call — it doesn't compose with other ops' rollback."
                    .to_owned(),
            );
        }
        let mut op = operations[0].clone();
        if op.name.is_empty()
            && let Some(default_name) = default_name
        {
            op.name = default_name.to_owned();
        }
        if op.name.is_empty() {
            return refusal("operations[0] (delete) needs a 'name'.".to_owned());
        }
        return apply_manage_op(ctx, scanner, &op);
    }
    with_usage_write(ctx, |ledger| {
        apply_manage_batch_inner(ctx, ledger, scanner, operations, default_name)
    })
}

fn apply_manage_batch_inner(
    ctx: &ManageContext,
    ledger: &mut UsageLedger,
    scanner: Option<&Arc<dyn SecretScanner>>,
    operations: &[ManageOp],
    default_name: Option<&str>,
) -> Value {
    // Preflight: shape-check and fully validate EVERY op before
    // any snapshot copy or effect — names, categories, resolved
    // targets, frontmatter/sizes, secret scans, locks, and patch
    // matching against the virtual state earlier ops leave behind
    // (`validate_batch_op`). A refusal here changes nothing: no
    // snapshot is taken and no ledger/audit entry is written.
    let scanner_ref = scanner.map(|s| s.as_ref() as &dyn SecretScanner);
    let mut names: Vec<String> = Vec::with_capacity(operations.len());
    let mut entries: BTreeMap<String, Option<SkillEntry>> = BTreeMap::new();
    let mut create_dirs: BTreeMap<String, PathBuf> = BTreeMap::new();
    // Virtual file contents keyed by (skill name, POSIX rel path):
    // `Some(content)` after an op writes the file, `None` after an
    // op removes it; misses fall through to disk.
    let mut overlay: BTreeMap<(String, String), Option<String>> = BTreeMap::new();
    for (i, op) in operations.iter().enumerate() {
        if op.action.is_empty() {
            return refusal(format!("operations[{i}] needs an 'action'."));
        }
        if !BATCHABLE_ACTIONS.contains(&op.action.as_str()) {
            return refusal(format!(
                "operations[{i}]: unknown action '{}'. Batchable: {}; delete must be sole.",
                op.action,
                BATCHABLE_ACTIONS.join(", ")
            ));
        }
        let name = if op.name.is_empty() {
            default_name.unwrap_or("").to_owned()
        } else {
            op.name.clone()
        };
        if name.is_empty() {
            return refusal(format!(
                "operations[{i}] needs a 'name' (the skill it targets)."
            ));
        }
        let mut resolved = op.clone();
        resolved.name = name.clone();
        if let Some(shape) = op_shape_error(&resolved) {
            return refusal(format!(
                "operations[{i}] ({}) failed shape check: {shape}",
                op.action
            ));
        }
        // Name validation mirrors `apply_manage_op` (basename for
        // non-create actions) so a name that would fail at apply
        // time is refused before any snapshot copy.
        let name_to_validate: String = if op.action == "create" {
            name.clone()
        } else {
            Path::new(&name)
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| name.clone())
        };
        if let Some(err) = validate_name(&name_to_validate) {
            return validation_failure(i, &op.action, &name, err);
        }
        if op.action == "create"
            && let Some(cat_err) = validate_category(op.category.as_deref())
        {
            return refusal(format!("operations[{i}] (create on '{name}'): {cat_err}"));
        }
        if op.action == "create" && names.contains(&name) {
            return refusal(format!(
                "operations[{i}]: create for '{name}' must precede that skill's other ops."
            ));
        }
        let entry = entries
            .entry(name.clone())
            .or_insert_with(|| find_skill(ctx, &name))
            .clone();
        let mut guard_op = resolved.clone();
        guard_op.name = name.clone();
        if let Some(payload) = locked_refusal(ledger, &guard_op, entry.as_ref()) {
            return payload;
        }
        if let Err(err) = validate_batch_op(
            ctx,
            scanner_ref,
            &resolved,
            entry.as_ref(),
            &mut create_dirs,
            &mut overlay,
        ) {
            return validation_failure(i, &op.action, &name, err);
        }
        names.push(name);
    }
    // Clobber guard: one destructive op per (skill, file) per batch.
    let mut touched: HashSet<(String, String)> = HashSet::new();
    for (i, op) in operations.iter().enumerate() {
        let full_rewrite =
            op.action == "patch" && op.content.as_deref().is_some_and(|c| !c.is_empty());
        let fp = op.file_path.as_deref().map(str::trim).unwrap_or("");
        let target = if op.action == "create" || full_rewrite || fp.is_empty() {
            "SKILL.md".to_owned()
        } else {
            fp.trim_start_matches('/').to_owned()
        };
        let destructive =
            matches!(op.action.as_str(), "create" | "write_file" | "remove_file") || full_rewrite;
        if destructive && !touched.insert((names[i].clone(), target.clone())) {
            return refusal(format!(
                "operations[{i}]: {} on '{target}' of skill '{}' — an earlier op in this batch already touched that file, and this op would silently discard its work. One destructive op (write_file/remove_file/full rewrite) per file per batch; put it first, or fold the change in. Patch chains are fine.",
                op.action, names[i]
            ));
        }
        touched.insert((names[i].clone(), target));
    }
    // Snapshot every touched skill before the first effect. Dir
    // names are opaque (counter + pid): a supplied skill name —
    // path-shaped or not — never contributes a path component, so
    // no snapshot copy can land outside the temp snapshot root.
    let snap_root = match tempfile::tempdir() {
        Ok(dir) => dir,
        Err(e) => return refusal(format!("Could not snapshot skills for atomic batch: {e}")),
    };
    let mut snapshots: BTreeMap<String, Snapshot> = BTreeMap::new();
    for name in &names {
        if snapshots.contains_key(name) {
            continue;
        }
        let existing = entries.get(name).and_then(|e| e.as_ref());
        let (pre_dir, snap_dir, pre_existed_empty, dir_modes, created_parent_dirs) = match existing
        {
            Some(entry) => {
                let snap = opaque_snapshot_dir(snap_root.path());
                if let Err(e) = copy_tree(&entry.dir, &snap) {
                    return refusal(format!("Could not snapshot '{name}' for atomic batch: {e}"));
                }
                (
                    Some(entry.dir.clone()),
                    Some(snap),
                    false,
                    record_dir_modes(&entry.dir),
                    Vec::new(),
                )
            }
            None => {
                // Created by this batch (preflight registered its
                // dir); the fallback only guards unreachable state.
                // Record the exact target identity now: rollback
                // deletes this recorded path directly instead of
                // rediscovering the skill (discovery skips
                // symlinked/pruned locations).
                let target = create_dirs.get(name).cloned().unwrap_or_else(|| {
                    ctx.create_root.join(
                        Path::new(name)
                            .file_name()
                            .map(|n| n.to_os_string())
                            .unwrap_or_else(|| name.into()),
                    )
                });
                let empty = std::fs::symlink_metadata(&target).is_ok_and(|m| {
                    !m.file_type().is_symlink()
                        && m.is_dir()
                        && std::fs::read_dir(&target).is_ok_and(|mut rd| rd.next().is_none())
                });
                let modes = if empty {
                    record_dir_modes(&target)
                } else {
                    Vec::new()
                };
                // Parent dirs (between create root and target,
                // exclusive) that do not exist yet and will be
                // created by apply: journal them for rollback.
                let mut created_parents: Vec<PathBuf> = Vec::new();
                if let Ok(rel) = target.strip_prefix(&ctx.create_root) {
                    let parent_rel: Vec<_> = rel.components().collect();
                    let mut lexical = ctx.create_root.clone();
                    for component in parent_rel.iter().take(parent_rel.len().saturating_sub(1)) {
                        lexical.push(component.as_os_str());
                        if std::fs::symlink_metadata(&lexical).is_err() {
                            created_parents.push(lexical.clone());
                        }
                    }
                }
                (Some(target), None, empty, modes, created_parents)
            }
        };
        snapshots.insert(
            name.clone(),
            Snapshot {
                pre_dir,
                snap_dir,
                dir_pre_existed_empty: pre_existed_empty,
                dir_modes,
                created_parent_dirs,
                // Journal starts empty: apply sets these as ops
                // are attempted/succeed, so rollback only ever
                // touches paths this batch actually changed.
                applied: false,
                attempted: false,
            },
        );
    }
    let mut results: Vec<Value> = Vec::with_capacity(operations.len());
    let mut payloads: Vec<Value> = Vec::with_capacity(operations.len());
    for (i, op) in operations.iter().enumerate() {
        let mut resolved = op.clone();
        resolved.name = names[i].clone();
        // Deferred ledger/audit: `record_success` runs only after
        // every op succeeds (below), so a batch that fails here
        // and rolls back leaves no usage-ledger or audit trace of
        // the reverted ops.
        // Journal the attempt before applying: rollback may
        // clean up empty parent dirs this attempt created, but
        // may remove/restore the skill dir only once an op for
        // it has succeeded (`applied`, set below).
        if let Some(snapshot) = snapshots.get_mut(&names[i]) {
            snapshot.attempted = true;
        }
        let payload = apply_manage_op_inner(ctx, ledger, scanner, &resolved, false);
        if payload.get("success").and_then(Value::as_bool) != Some(true) {
            let (note, rollback_failed, remaining_paths) =
                rollback_batch(&snapshots, snap_root.path());
            let error = payload
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("unknown error")
                .to_owned();
            let mut failure = json!({
                "success": false,
                "error": format!(
                    "operations[{i}] ({} on '{}') failed: {error} — batch aborted, {note}.",
                    op.action, names[i]
                ),
                "failed_index": i,
                "completed_before_failure": i,
                // Honest rollback accounting: a partial rollback
                // never reads as a complete one, and a batch that
                // applied nothing rolled back nothing — untouched
                // paths are never claimed as rolled back.
                "rolled_back": !rollback_failed
                    && snapshots.values().any(|snapshot| snapshot.applied),
                "rollback_remaining_paths": remaining_paths,
            });
            if let (Some(map), Some(extra)) = (failure.as_object_mut(), payload.as_object()) {
                for (k, v) in extra {
                    if k != "success" && k != "error" && !v.is_null() {
                        map.entry(k.clone()).or_insert_with(|| v.clone());
                    }
                }
            }
            if rollback_failed {
                // Keep the snapshots so the operator can recover by hand.
                eprintln!(
                    "warning: skill_manage batch rollback failed; snapshots kept at {}",
                    snap_root.path().display()
                );
                std::mem::forget(snap_root);
            }
            return failure;
        }
        // The op succeeded: journal it as an applied effect so
        // a later op's failure may roll this skill back.
        if let Some(snapshot) = snapshots.get_mut(&names[i]) {
            snapshot.applied = true;
        }
        payloads.push(payload);
        results.push(json!({
            "name": names[i],
            "action": op.action,
            "file_path": op.file_path,
            "success": true,
        }));
    }
    // The batch succeeded: now (and only now) record the
    // usage-ledger and audit side effects for every op, surfacing
    // telemetry failures on the batch payload instead of hiding
    // them (`record_success` annotates each op payload; the batch
    // payload carries the flattened warnings).
    let mut ledger_warnings: Vec<String> = Vec::new();
    for (i, payload) in payloads.iter_mut().enumerate() {
        let mut resolved = operations[i].clone();
        resolved.name = names[i].clone();
        record_success(ctx, ledger, &resolved, payload);
        if let Some(warnings) = payload.get("ledger_warnings").and_then(Value::as_array) {
            ledger_warnings.extend(
                warnings
                    .iter()
                    .filter_map(|w| w.as_str().map(ToOwned::to_owned)),
            );
        }
    }
    let mut success = json!({
        "success": true,
        "operations_applied": results.len(),
        "results": results,
    });
    if !ledger_warnings.is_empty() {
        success["ledger_warnings"] = json!(ledger_warnings);
    }
    success
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skill_edit_holds_ledger_lock_from_policy_check_through_publication() {
        use crate::profile_file_lock::tests::{TEST_PATH, Worker, wait_for_start};

        if let Some(home) = std::env::var_os(TEST_PATH) {
            struct PausingScanner(hermes_security::RegexSecretScanner);
            impl SecretScanner for PausingScanner {
                fn scan_text(&self, text: &str) -> Vec<crate::ScanFinding> {
                    wait_for_start();
                    self.0.scan_text(text)
                }

                fn redact_text(&self, text: &str) -> String {
                    self.0.redact_text(text)
                }
            }
            let home = PathBuf::from(home);
            let ctx = ManageContext::new(vec![home.join("skills")], &home);
            let scanner: Arc<dyn SecretScanner> =
                Arc::new(PausingScanner(hermes_security::RegexSecretScanner::new()));
            let op = ManageOp {
                action: "edit".to_owned(),
                name: "demo".to_owned(),
                content: Some(test_skill_md("demo", "edited")),
                ..ManageOp::default()
            };
            assert_eq!(apply_manage_op(&ctx, Some(&scanner), &op)["success"], true);
            return;
        }

        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let skill = home.join("skills/demo/SKILL.md");
        std::fs::create_dir_all(skill.parent().unwrap()).unwrap();
        std::fs::write(&skill, test_skill_md("demo", "original")).unwrap();
        let ledger_path = home.join("skills/.usage.json");
        let mut ledger = UsageLedger::load(&ledger_path).unwrap();
        let mut editor = Worker::spawn(
            "manage::tests::skill_edit_holds_ledger_lock_from_policy_check_through_publication",
            home,
            "edit",
        );
        editor.wait_ready();
        let error = ledger.set_locked("demo", true).unwrap_err();
        assert!(error.to_string().contains("another writer holds the lock"));
        editor.start();
        assert!(editor.finish().success());
        ledger.set_locked("demo", true).unwrap();
        let record = ledger.get("demo").unwrap();
        assert!(record.locked);
        assert_eq!(record.patch_count, 1);
        assert!(std::fs::read_to_string(&skill).unwrap().contains("edited"));
    }

    #[test]
    fn shape_errors_name_the_misfiled_slot() {
        let misfiled = ManageOp {
            action: "create".to_owned(),
            name: "demo".to_owned(),
            file_content: Some("text".to_owned()),
            ..ManageOp::default()
        };
        let err = op_shape_error(&misfiled).expect("shape error");
        assert!(
            err.contains("'file_content' (that key is for write_file)"),
            "{err}"
        );
        assert!(err.contains("move that text to 'content'"), "{err}");

        let mixed_patch = ManageOp {
            action: "patch".to_owned(),
            name: "demo".to_owned(),
            content: Some("full rewrite".to_owned()),
            old_string: Some("x".to_owned()),
            ..ManageOp::default()
        };
        assert_eq!(
            op_shape_error(&mixed_patch).as_deref(),
            Some(PATCH_EITHER_OR)
        );
    }

    #[test]
    fn path_validation_refuses_traversal_and_escapes() {
        assert_eq!(
            validate_file_path("../evil.md").as_deref(),
            Some("Path traversal ('..') is not allowed.")
        );
        assert!(validate_file_path("references/api.md").is_none());
        assert!(validate_file_path("SKILL.md").is_none());
        assert!(validate_file_path("notes.md").is_some());
        assert!(has_traversal_component("a/../../b"));
        assert!(!has_traversal_component("references/..foo/bar.md"));
    }

    #[test]
    fn grouped_numbers_render_thousands() {
        assert_eq!(grouped(999), "999");
        assert_eq!(grouped(100_000), "100,000");
        assert_eq!(grouped(1_048_576), "1,048,576");
    }

    #[test]
    fn opaque_snapshot_dirs_stay_inside_the_snapshot_root() {
        let root = Path::new("/tmp/snap-root");
        let first = opaque_snapshot_dir(root);
        let second = opaque_snapshot_dir(root);
        assert_ne!(first, second);
        for dir in [&first, &second] {
            assert_eq!(dir.parent(), Some(root));
            assert!(
                dir.file_name()
                    .expect("name")
                    .to_string_lossy()
                    .starts_with("snap-"),
                "{dir:?}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn copy_tree_preserves_symlinks_as_links_and_refuses_other_types() {
        let dir = tempfile::tempdir().expect("tempdir");
        let src = dir.path().join("src");
        std::fs::create_dir_all(src.join("realdir")).expect("mkdir");
        std::fs::write(src.join("real.txt"), "real body").expect("write");
        std::fs::write(src.join("realdir/inner.txt"), "inner").expect("write");
        std::os::unix::fs::symlink("real.txt", src.join("filelink")).expect("link");
        std::os::unix::fs::symlink("realdir", src.join("dirlink")).expect("link");
        std::os::unix::fs::symlink("nowhere", src.join("dangling")).expect("link");

        let snap = dir.path().join("snap");
        copy_tree(&src, &snap).expect("copy preserves links");
        for link in ["filelink", "dirlink", "dangling"] {
            let meta = std::fs::symlink_metadata(snap.join(link)).expect("stat");
            assert!(meta.file_type().is_symlink(), "{link} must stay a link");
        }
        assert_eq!(
            std::fs::read_link(snap.join("filelink")).expect("read_link"),
            Path::new("real.txt")
        );
        assert_eq!(
            std::fs::read_link(snap.join("dirlink")).expect("read_link"),
            Path::new("realdir")
        );
        // Rollback uses the same copy: links survive the round trip.
        let restored = dir.path().join("restored");
        copy_tree(&snap, &restored).expect("restore preserves links");
        assert!(
            std::fs::symlink_metadata(restored.join("filelink"))
                .expect("stat")
                .file_type()
                .is_symlink()
        );

        // A fifo is neither regular, directory, nor link: refused.
        let status = std::process::Command::new("mkfifo")
            .arg(src.join("pipe"))
            .status()
            .expect("mkfifo");
        assert!(status.success());
        let err = copy_tree(&src, &dir.path().join("snap2")).expect_err("fifo refused");
        assert!(err.contains("unsupported file type"), "{err}");
    }

    #[cfg(unix)]
    #[test]
    fn resolver_refuses_escapes_and_bad_names_but_allows_in_root_links() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().join("skills");
        let outside = dir.path().join("outside");
        std::fs::create_dir_all(outside.join("evil")).expect("mkdir");
        std::fs::write(outside.join("evil/SKILL.md"), "outside body").expect("write");
        std::fs::create_dir_all(outside.join("catonly")).expect("mkdir");
        std::fs::write(outside.join("catonly/SKILL.md"), "cat body").expect("write");
        std::fs::create_dir_all(root.join("good")).expect("mkdir");
        std::fs::write(root.join("good/SKILL.md"), "good body").expect("write");
        std::os::unix::fs::symlink(outside.join("evil"), root.join("evil")).expect("link");
        std::os::unix::fs::symlink(&outside, root.join("catlink")).expect("link");
        // In-root alias: link to a real skill dir inside the root.
        std::os::unix::fs::symlink(root.join("good"), root.join("alias")).expect("link");
        // SKILL.md symlink landing in a sibling skill (inside the
        // root, outside its own skill dir): refused.
        std::fs::create_dir_all(root.join("weird")).expect("mkdir");
        std::os::unix::fs::symlink(root.join("good/SKILL.md"), root.join("weird/SKILL.md"))
            .expect("link");

        let roots = vec![root.clone()];
        // Symlinked skill dir escaping the root: refused by name.
        let err = resolve_skill_file_in_roots(&roots, "evil").expect_err("escape refused");
        assert!(err.contains("outside"), "{err}");
        // Symlinked category dir escaping the root: a skill only
        // reachable through the linked category is refused too.
        let err = resolve_skill_file_in_roots(&roots, "catonly").expect_err("escape refused");
        assert!(err.contains("outside"), "{err}");
        // SKILL.md resolving outside its own skill dir: refused.
        let err = resolve_skill_file_in_roots(&roots, "weird").expect_err("escape refused");
        assert!(err.contains("outside its skill directory"), "{err}");
        // Lexically invalid names: refused before any fs touch
        // (this is the preload path too — same resolver).
        for bad in ["../evil", "a/b", "a\\b", "/etc/passwd", ".", "..", ""] {
            assert!(resolve_skill_file_in_roots(&roots, bad).is_err(), "{bad:?}");
        }
        // Contained skills resolve; in-root alias follows the
        // documented canonical-containment policy.
        let good = resolve_skill_file_in_roots(&roots, "good")
            .expect("resolve")
            .expect("found");
        assert_eq!(std::fs::read_to_string(&good).expect("read"), "good body");
        let alias = resolve_skill_file_in_roots(&roots, "alias")
            .expect("resolve")
            .expect("found");
        assert_eq!(alias, good);
        assert_eq!(
            resolve_skill_file_in_roots(&roots, "ghost").expect("resolve"),
            None
        );
    }

    fn test_skill_md(name: &str, body: &str) -> String {
        format!(
            "---\nname: {name}\ndescription: Use when {name} testing is needed.\n---\n# {name}\n{body}\n"
        )
    }

    #[cfg(unix)]
    #[test]
    fn create_through_escaping_category_symlink_is_refused_and_writes_nothing() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().join("profile");
        let create_root = home.join("skills");
        std::fs::create_dir_all(&create_root).expect("create root");
        let outside = dir.path().join("outside");
        std::fs::create_dir_all(&outside).expect("outside");
        std::os::unix::fs::symlink(&outside, create_root.join("linkcat")).expect("linkcat");
        let ctx = ManageContext::new(vec![create_root.clone()], &home);
        let op = ManageOp {
            action: "create".to_owned(),
            name: "demo".to_owned(),
            content: Some(test_skill_md("demo", "demo body")),
            category: Some("linkcat".to_owned()),
            ..ManageOp::default()
        };
        let payload = apply_manage_op(&ctx, None, &op);
        assert_eq!(payload["success"], false, "{payload}");
        let err = payload["error"].as_str().expect("error");
        assert!(err.contains("outside the skills create root"), "{err}");
        assert!(
            !outside.join("demo").exists(),
            "nothing may be written outside the create root"
        );

        // Batch preflight refuses the same create before any effect.
        let batch = apply_manage_batch(&ctx, None, &[op], None);
        assert_eq!(batch["success"], false, "{batch}");
        assert!(
            !outside.join("demo").exists(),
            "batch create through the link also writes nothing"
        );
    }

    #[cfg(unix)]
    #[test]
    fn batch_rollback_removes_create_via_link_by_recorded_path_and_restores_dir_modes() {
        use std::os::unix::fs::PermissionsExt as _;
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().join("profile");
        let create_root = home.join("skills");
        std::fs::create_dir_all(&create_root).expect("create root");
        // Linked category whose real target is a directory
        // discovery prunes (`node_modules` is in EXCLUDED_DIRS and
        // the walker does not follow the category link), so a
        // discovery-based rollback cannot see the created skill.
        let pruned = create_root.join("node_modules");
        std::fs::create_dir_all(&pruned).expect("pruned dir");
        std::os::unix::fs::symlink(&pruned, create_root.join("linkcat")).expect("linkcat");
        // Existing skill `other` with a 0o750 subdir and a regular
        // FILE where a support dir will be requested (apply-time
        // failure for the last op).
        let other_dir = create_root.join("other");
        std::fs::create_dir_all(other_dir.join("assets")).expect("assets");
        std::fs::write(
            other_dir.join("SKILL.md"),
            test_skill_md("other", "other body"),
        )
        .expect("other skill");
        std::fs::write(other_dir.join("assets/file.txt"), "asset").expect("asset file");
        std::fs::set_permissions(
            other_dir.join("assets"),
            std::fs::Permissions::from_mode(0o750),
        )
        .expect("chmod assets");
        std::fs::write(other_dir.join("references"), "not a dir").expect("references file");

        let ctx = ManageContext::new(vec![create_root.clone()], &home);
        let ops = vec![
            ManageOp {
                action: "create".to_owned(),
                name: "demo".to_owned(),
                content: Some(test_skill_md("demo", "demo body")),
                category: Some("linkcat".to_owned()),
                ..ManageOp::default()
            },
            ManageOp {
                action: "patch".to_owned(),
                name: "other".to_owned(),
                old_string: Some("other body".to_owned()),
                new_string: Some("changed body".to_owned()),
                ..ManageOp::default()
            },
            ManageOp {
                action: "write_file".to_owned(),
                name: "other".to_owned(),
                file_path: Some("references/api.md".to_owned()),
                file_content: Some("api notes".to_owned()),
                ..ManageOp::default()
            },
        ];
        let payload = apply_manage_batch(&ctx, None, &ops, None);
        assert_eq!(payload["success"], false, "{payload}");
        assert_eq!(payload["rolled_back"], true, "{payload}");
        assert_eq!(
            payload["rollback_remaining_paths"],
            json!([]),
            "complete rollback reports no remaining paths: {payload}"
        );
        // The create-through-link is gone by its recorded path,
        // even though discovery cannot see it.
        assert!(
            !pruned.join("demo").exists(),
            "recorded-path rollback removes the created skill tree"
        );
        assert!(!create_root.join("linkcat/demo").exists());
        // The patched skill is restored from snapshot, dir modes
        // included.
        let restored = std::fs::read_to_string(other_dir.join("SKILL.md")).expect("restored");
        assert!(restored.contains("other body"), "{restored}");
        assert!(!restored.contains("changed body"), "{restored}");
        use std::os::unix::fs::MetadataExt as _;
        let mode = std::fs::metadata(other_dir.join("assets"))
            .expect("assets metadata")
            .mode()
            & 0o777;
        assert_eq!(mode, 0o750, "snapshot restore restores dir modes");
        assert_eq!(
            std::fs::read_to_string(other_dir.join("references")).expect("references file"),
            "not a dir"
        );
    }

    #[cfg(unix)]
    #[test]
    fn rollback_failure_is_reported_as_partial_with_remaining_paths() {
        use std::os::unix::fs::PermissionsExt as _;
        let dir = tempfile::tempdir().expect("tempdir");
        let pre_dir = dir.path().join("skill");
        let locked = pre_dir.join("locked");
        std::fs::create_dir_all(&locked).expect("locked dir");
        std::fs::write(locked.join("file.txt"), "body").expect("locked file");
        // Removing the file inside a read-only dir fails, so the
        // recorded-path deletion cannot complete.
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o555))
            .expect("chmod locked");
        let mut snapshots: BTreeMap<String, Snapshot> = BTreeMap::new();
        snapshots.insert(
            "skill".to_owned(),
            Snapshot {
                pre_dir: Some(pre_dir.clone()),
                snap_dir: None,
                dir_pre_existed_empty: false,
                dir_modes: Vec::new(),
                created_parent_dirs: Vec::new(),
                // This snapshot simulates a skill the batch itself
                // created (applied), so rollback must attempt the
                // removal and report the failure honestly.
                applied: true,
                attempted: true,
            },
        );
        let (note, failed, remaining) = rollback_batch(&snapshots, dir.path());
        // Restore writability before asserting/cleanup.
        let _ = std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o755));
        assert!(failed, "rollback failure must be reported");
        assert!(
            note.contains("ROLLBACK INCOMPLETE"),
            "partial rollback is named honestly: {note}"
        );
        assert!(
            !note.contains("all touched skills rolled back"),
            "never claim a complete rollback on error: {note}"
        );
        assert_eq!(remaining, vec![pre_dir.display().to_string()]);
        assert!(
            pre_dir.exists(),
            "unremovable tree remains for the operator"
        );
    }

    #[test]
    fn batch_create_into_occupied_nondiscoverable_dir_changes_nothing_and_leaves_it_intact() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().join("profile");
        let create_root = home.join("skills");
        let blocked = create_root.join("blocked");
        std::fs::create_dir_all(&blocked).expect("blocked dir");
        std::fs::write(blocked.join("keep.txt"), "keep me").expect("keep file");
        let ctx = ManageContext::new(vec![create_root.clone()], &home);
        assert!(
            find_skill(&ctx, "blocked").is_none(),
            "precondition: occupied dir has no discoverable skill"
        );
        let ops = vec![ManageOp {
            action: "create".to_owned(),
            name: "blocked".to_owned(),
            content: Some(test_skill_md("blocked", "blocked body")),
            ..ManageOp::default()
        }];
        let payload = apply_manage_batch(&ctx, None, &ops, None);
        assert_eq!(payload["success"], false, "{payload}");
        assert_eq!(
            std::fs::read_to_string(blocked.join("keep.txt")).expect("keep file survives"),
            "keep me",
            "rollback must never delete a pre-existing dir the batch did not create: {payload}"
        );
        assert!(
            payload.get("rolled_back") != Some(&Value::Bool(true)),
            "refused create with no effect must not claim rolled_back:true: {payload}"
        );
    }

    #[test]
    fn mixed_batch_with_occupied_create_target_leaves_preexisting_dir_intact() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().join("profile");
        let create_root = home.join("skills");
        let blocked = create_root.join("blocked");
        std::fs::create_dir_all(&blocked).expect("blocked dir");
        std::fs::write(blocked.join("keep.txt"), "keep me").expect("keep file");
        let ctx = ManageContext::new(vec![create_root.clone()], &home);
        let ops = vec![
            ManageOp {
                action: "create".to_owned(),
                name: "good".to_owned(),
                content: Some(test_skill_md("good", "good body")),
                ..ManageOp::default()
            },
            ManageOp {
                action: "create".to_owned(),
                name: "blocked".to_owned(),
                content: Some(test_skill_md("blocked", "blocked body")),
                ..ManageOp::default()
            },
        ];
        let payload = apply_manage_batch(&ctx, None, &ops, None);
        assert_eq!(payload["success"], false, "{payload}");
        assert_eq!(payload["failed_index"], 1, "{payload}");
        assert_eq!(
            std::fs::read_to_string(blocked.join("keep.txt")).expect("keep file survives"),
            "keep me",
            "mixed-batch rollback must leave the pre-existing target intact: {payload}"
        );
        assert!(
            payload.get("rolled_back") != Some(&Value::Bool(true)),
            "validation refusal applied nothing, so no rolled_back:true: {payload}"
        );
        assert!(
            !create_root.join("good").exists(),
            "preflight refusal happens before any effect, so 'good' was never created: {payload}"
        );
    }

    #[test]
    fn rollback_only_touches_journaled_applied_effects() {
        let dir = tempfile::tempdir().expect("tempdir");
        // A pre-existing dir the batch never applied an op to
        // (e.g. its create was refused at apply, or a later op
        // was never reached): rollback must not remove it.
        let blocked = dir.path().join("blocked");
        std::fs::create_dir_all(&blocked).expect("blocked dir");
        std::fs::write(blocked.join("keep.txt"), "keep me").expect("keep file");
        // A pre-existing skill whose op was attempted but failed:
        // also not applied, so no snapshot restore may overwrite it.
        let existing = dir.path().join("existing");
        std::fs::create_dir_all(&existing).expect("existing dir");
        std::fs::write(existing.join("SKILL.md"), "current body").expect("existing skill");
        let snap = dir.path().join("snap-existing");
        std::fs::create_dir_all(&snap).expect("snap dir");
        std::fs::write(snap.join("SKILL.md"), "snap body").expect("snap skill");
        // A skill this batch created (applied): rollback removes it.
        let created = dir.path().join("created");
        std::fs::create_dir_all(&created).expect("created dir");
        std::fs::write(created.join("SKILL.md"), "created body").expect("created skill");
        let mut snapshots: BTreeMap<String, Snapshot> = BTreeMap::new();
        snapshots.insert(
            "blocked".to_owned(),
            Snapshot {
                pre_dir: Some(blocked.clone()),
                snap_dir: None,
                dir_pre_existed_empty: false,
                dir_modes: Vec::new(),
                created_parent_dirs: Vec::new(),
                applied: false,
                attempted: false,
            },
        );
        snapshots.insert(
            "existing".to_owned(),
            Snapshot {
                pre_dir: Some(existing.clone()),
                snap_dir: Some(snap),
                dir_pre_existed_empty: false,
                dir_modes: Vec::new(),
                created_parent_dirs: Vec::new(),
                applied: false,
                attempted: true,
            },
        );
        snapshots.insert(
            "created".to_owned(),
            Snapshot {
                pre_dir: Some(created.clone()),
                snap_dir: None,
                dir_pre_existed_empty: false,
                dir_modes: Vec::new(),
                created_parent_dirs: Vec::new(),
                applied: true,
                attempted: true,
            },
        );
        let (_note, failed, remaining) = rollback_batch(&snapshots, dir.path());
        assert!(!failed, "untouched snapshots are not rollback failures");
        assert!(
            remaining.is_empty(),
            "nothing remains unrestored: {remaining:?}"
        );
        assert_eq!(
            std::fs::read_to_string(blocked.join("keep.txt")).expect("keep file survives"),
            "keep me",
            "never-applied recorded path must not be removed"
        );
        assert_eq!(
            std::fs::read_to_string(existing.join("SKILL.md")).expect("existing survives"),
            "current body",
            "never-applied skill must not be snapshot-restored"
        );
        assert!(!created.exists(), "applied creation is rolled back");
    }

    #[test]
    fn batch_rollback_removes_only_parent_dirs_the_batch_created() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().join("profile");
        let create_root = home.join("skills");
        std::fs::create_dir_all(&create_root).expect("create root");
        // Pre-existing empty category: not batch-created, must survive.
        std::fs::create_dir_all(create_root.join("emptycat")).expect("emptycat");
        // Existing skill `other` with a regular FILE where a
        // support dir will be requested (apply-time failure).
        let other_dir = create_root.join("other");
        std::fs::create_dir_all(&other_dir).expect("other dir");
        std::fs::write(
            other_dir.join("SKILL.md"),
            test_skill_md("other", "other body"),
        )
        .expect("other skill");
        std::fs::write(other_dir.join("references"), "not a dir").expect("references file");
        let ctx = ManageContext::new(vec![create_root.clone()], &home);
        let ops = vec![
            ManageOp {
                action: "create".to_owned(),
                name: "kid".to_owned(),
                content: Some(test_skill_md("kid", "kid body")),
                category: Some("newcat".to_owned()),
                ..ManageOp::default()
            },
            ManageOp {
                action: "create".to_owned(),
                name: "kid2".to_owned(),
                content: Some(test_skill_md("kid2", "kid2 body")),
                category: Some("emptycat".to_owned()),
                ..ManageOp::default()
            },
            ManageOp {
                action: "write_file".to_owned(),
                name: "other".to_owned(),
                file_path: Some("references/api.md".to_owned()),
                file_content: Some("api notes".to_owned()),
                ..ManageOp::default()
            },
        ];
        let payload = apply_manage_batch(&ctx, None, &ops, None);
        assert_eq!(payload["success"], false, "{payload}");
        assert_eq!(payload["rolled_back"], true, "{payload}");
        assert!(
            !create_root.join("newcat").exists(),
            "batch-created empty parent dir is cleaned up: {payload}"
        );
        assert!(
            create_root.join("emptycat").is_dir(),
            "pre-existing parent dir must survive rollback: {payload}"
        );
        assert_eq!(
            std::fs::read_to_string(other_dir.join("references")).expect("references file"),
            "not a dir",
            "failed op's skill is left intact: {payload}"
        );
    }

    #[test]
    fn final_create_containment_refuses_unresolvable_and_outside_dirs() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().join("profile");
        let create_root = home.join("skills");
        std::fs::create_dir_all(&create_root).expect("create root");
        let ctx = ManageContext::new(vec![create_root.clone()], &home);
        // Canonicalization failure must refuse, not fall through.
        let missing = create_root.join("ghost");
        let err = validate_final_create_containment(&ctx, "ghost", &missing)
            .expect_err("unresolvable skill dir refused");
        assert!(err.contains("cannot be resolved"), "{err}");
        assert!(err.contains("nothing was written"), "{err}");
        // A real dir inside the root passes.
        let real = create_root.join("real");
        std::fs::create_dir_all(&real).expect("real dir");
        assert!(
            validate_final_create_containment(&ctx, "real", &real).is_ok(),
            "contained dir passes"
        );
        // A real dir outside the root is refused.
        let outside = dir.path().join("outside");
        std::fs::create_dir_all(&outside).expect("outside dir");
        let err = validate_final_create_containment(&ctx, "outside", &outside)
            .expect_err("outside dir refused");
        assert!(err.contains("outside the skills create root"), "{err}");
    }
}
