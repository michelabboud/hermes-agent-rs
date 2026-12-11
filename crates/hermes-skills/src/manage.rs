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
//! - Batch snapshots refuse a skill tree containing a symlinked
//!   directory instead of copying links (nothing is applied).

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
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
fn locked_refusal(ctx: &ManageContext, op: &ManageOp, entry: Option<&SkillEntry>) -> Option<Value> {
    if op.action == "create" || op.name.is_empty() {
        return None;
    }
    match UsageLedger::load(&ctx.ledger_path) {
        Ok(ledger) => {
            let locked: HashSet<String> = ledger.locked_skill_names().into_iter().collect();
            if locked.is_empty() {
                return None;
            }
            let hit = candidate_names(&op.name, entry)
                .into_iter()
                .find(|c| locked.contains(c));
            hit.map(|locked_name| {
                refusal_extra(
                    format!(
                        "Refusing {}: Skill '{locked_name}' is locked by the user, so the agent cannot change it: skill_manage, write_file, patch and terminal all refuse. Don't retry or work around it (no copying it under another name); tell the user what you would change. They can unlock it with `hermes curator unlock {locked_name}` or the lock switch in Desktop.",
                        op.action
                    ),
                    json!({"_locked": true}),
                )
            })
        }
        Err(e) => Some(refusal_extra(
            format!(
                "Refusing {} for skill '{}': its lock state could not be verified because the skills/.usage.json sidecar is unreadable ({e}). Leave the skill alone and tell the user; they can repair the sidecar or move it aside.",
                op.action, op.name
            ),
            json!({"_locked": true}),
        )),
    }
}

/// Pinned/essential delete refusal (upstream `_pinned_guard`).
fn pinned_refusal(ctx: &ManageContext, op: &ManageOp, entry: &SkillEntry) -> Option<String> {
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
    if let Ok(ledger) = UsageLedger::load(&ctx.ledger_path)
        && candidates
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
fn record_success(ctx: &ManageContext, op: &ManageOp, payload: &mut Value) {
    let mut warnings: Vec<String> = Vec::new();
    match UsageLedger::load(&ctx.ledger_path) {
        Ok(mut ledger) => {
            let result = match op.action.as_str() {
                "create" => ledger.record_created(&op.name, None),
                "delete" => ledger.forget(&op.name).map(|_| ()),
                "edit" | "patch" | "write_file" | "remove_file" => ledger.bump_patch(&op.name),
                _ => Ok(()),
            };
            if let Err(e) = result {
                warnings.push(format!("usage ledger update failed: {e}"));
            }
        }
        Err(e) => warnings.push(format!("usage ledger update failed: {e}")),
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
    let skill_dir = match category {
        Some(category) => ctx.create_root.join(category).join(&op.name),
        None => ctx.create_root.join(&op.name),
    };
    if let Some(parent) = skill_dir.parent()
        && let Err(e) = std::fs::create_dir_all(parent)
    {
        return refusal(format!("cannot create {}: {e}", parent.display()));
    }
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
    let skill_md = skill_dir.join("SKILL.md");
    if let Err(e) = write_atomic(&skill_md, content) {
        if created_dir {
            let _ = std::fs::remove_dir(&skill_dir);
        }
        return refusal(e);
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

fn delete_skill(ctx: &ManageContext, op: &ManageOp) -> Value {
    let entry = match locate(ctx, op, "") {
        Ok(entry) => entry,
        Err(payload) => return payload,
    };
    if let Some(err) = pinned_refusal(ctx, op, &entry) {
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
pub fn apply_manage_op(
    ctx: &ManageContext,
    scanner: Option<&Arc<dyn SecretScanner>>,
    op: &ManageOp,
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
    if let Some(payload) = locked_refusal(ctx, op, entry.as_ref()) {
        return payload;
    }
    let mut payload = match op.action.as_str() {
        "create" => create_skill(ctx, scanner_ref, op),
        "edit" => edit_skill(ctx, scanner_ref, op),
        "patch" => patch_skill(ctx, scanner_ref, op),
        "delete" => delete_skill(ctx, op),
        "write_file" => write_support_file(ctx, scanner_ref, op),
        "remove_file" => remove_support_file(ctx, op),
        other => {
            return refusal(format!(
                "Unknown action '{other}'. Use: create, edit, patch, delete, write_file, remove_file"
            ));
        }
    };
    if payload.get("success").and_then(Value::as_bool) == Some(true) {
        record_success(ctx, op, &mut payload);
    }
    payload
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
        if meta.file_type().is_symlink() {
            if from.is_dir() {
                return Err(format!(
                    "refusing to snapshot symlinked directory {}",
                    from.display()
                ));
            }
            std::fs::copy(&from, &to)
                .map_err(|e| format!("cannot copy {}: {e}", from.display()))?;
        } else if meta.is_dir() {
            copy_tree(&from, &to)?;
        } else {
            std::fs::copy(&from, &to)
                .map_err(|e| format!("cannot copy {}: {e}", from.display()))?;
        }
    }
    Ok(())
}

struct Snapshot {
    pre_dir: Option<PathBuf>,
    snap_dir: Option<PathBuf>,
    /// A create target dir existed (empty) before the batch: rollback
    /// recreates it empty instead of removing it outright.
    dir_pre_existed_empty: bool,
}

fn rollback_batch(
    ctx: &ManageContext,
    snapshots: &BTreeMap<String, Snapshot>,
    snap_root: &Path,
) -> (String, bool) {
    let mut notes: Vec<String> = Vec::new();
    for (name, snapshot) in snapshots {
        let restore = |snapshot: &Snapshot| -> Result<(), String> {
            let current = find_skill_in(ctx, name);
            match &snapshot.snap_dir {
                None => {
                    if let Some(current) = &current {
                        std::fs::remove_dir_all(&current.dir)
                            .map_err(|e| format!("cannot remove {}: {e}", current.dir.display()))?;
                    }
                    if snapshot.dir_pre_existed_empty
                        && let Some(pre_dir) = &snapshot.pre_dir
                    {
                        std::fs::create_dir_all(pre_dir)
                            .map_err(|e| format!("cannot recreate {}: {e}", pre_dir.display()))?;
                    }
                    Ok(())
                }
                Some(snap) => {
                    let pre_dir = snapshot
                        .pre_dir
                        .clone()
                        .ok_or_else(|| "snapshot has no target dir".to_string())?;
                    if let Some(current) = &current
                        && current.dir != pre_dir
                    {
                        // Skill moved under a different categorized dir
                        // mid-batch (create+category): remove there too.
                        let _ = std::fs::remove_dir_all(&current.dir);
                    }
                    if pre_dir.exists() {
                        std::fs::remove_dir_all(&pre_dir)
                            .map_err(|e| format!("cannot clear {}: {e}", pre_dir.display()))?;
                    }
                    copy_tree(snap, &pre_dir)
                }
            }
        };
        if let Err(e) = restore(snapshot) {
            notes.push(format!(
                "ROLLBACK FAILED for '{name}' ({e}); snapshot preserved at '{}'",
                snap_root.display()
            ));
        }
    }
    (
        if notes.is_empty() {
            "all touched skills rolled back".to_owned()
        } else {
            notes.join("; ")
        },
        !notes.is_empty(),
    )
}

fn find_skill_in(ctx: &ManageContext, name: &str) -> Option<SkillEntry> {
    find_skill(ctx, name)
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

/// Apply an atomic multi-op batch (upstream `_skill_manage_batch`):
/// shape-check everything before any effect, snapshot every touched
/// skill, apply in order, roll ALL of them back on any failure.
/// `delete` is legal only as the sole op.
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
    // Preflight: shapes, names, categories, locked state — no effects.
    let mut names: Vec<String> = Vec::with_capacity(operations.len());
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
        let entry = if op.action == "create" {
            None
        } else {
            find_skill(ctx, &name)
        };
        let mut guard_op = resolved.clone();
        guard_op.name = name.clone();
        if let Some(payload) = locked_refusal(ctx, &guard_op, entry.as_ref()) {
            return payload;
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
    // Snapshot every touched skill before the first effect.
    let snap_root = match tempfile::tempdir() {
        Ok(dir) => dir,
        Err(e) => return refusal(format!("Could not snapshot skills for atomic batch: {e}")),
    };
    let mut snapshots: BTreeMap<String, Snapshot> = BTreeMap::new();
    for (i, op) in operations.iter().enumerate() {
        let name = &names[i];
        if snapshots.contains_key(name) {
            continue;
        }
        let existing = find_skill(ctx, name);
        let (pre_dir, snap_dir, pre_existed_empty) = match &existing {
            Some(entry) => {
                let snap = snap_root.path().join(name);
                if let Err(e) = copy_tree(&entry.dir, &snap) {
                    return refusal(format!("Could not snapshot '{name}' for atomic batch: {e}"));
                }
                (Some(entry.dir.clone()), Some(snap), false)
            }
            None => {
                let mut resolved = op.clone();
                resolved.name = name.clone();
                let target = resolve_create_dir(ctx, &resolved);
                let empty = std::fs::symlink_metadata(&target).is_ok_and(|m| {
                    !m.file_type().is_symlink()
                        && m.is_dir()
                        && std::fs::read_dir(&target).is_ok_and(|mut rd| rd.next().is_none())
                });
                (Some(target), None, empty)
            }
        };
        snapshots.insert(
            name.clone(),
            Snapshot {
                pre_dir,
                snap_dir,
                dir_pre_existed_empty: pre_existed_empty,
            },
        );
    }
    let mut results: Vec<Value> = Vec::with_capacity(operations.len());
    for (i, op) in operations.iter().enumerate() {
        let mut resolved = op.clone();
        resolved.name = names[i].clone();
        let payload = apply_manage_op(ctx, scanner, &resolved);
        if payload.get("success").and_then(Value::as_bool) != Some(true) {
            let (note, rollback_failed) = rollback_batch(ctx, &snapshots, snap_root.path());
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
        results.push(json!({
            "name": names[i],
            "action": op.action,
            "file_path": op.file_path,
            "success": true,
        }));
    }
    json!({
        "success": true,
        "operations_applied": results.len(),
        "results": results,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
