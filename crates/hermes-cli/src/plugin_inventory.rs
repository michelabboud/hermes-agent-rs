//! Read-only local plugin manifest inventory (task 09-F22).
//!
//! Scans the per-profile `plugins/` directory and reads native
//! `plugin.yaml`/`plugin.yml` manifests plus the portable
//! `plugin.json` shape. Parsing is import-free data handling
//! only: a manifest `entry` field is metadata, never executed,
//! so a discovered Python plugin is reported by its declared
//! status (declared/recorded) and never as active — this build
//! has no plugin execution owner. Symlinks whose canonical
//! target escapes the plugins root (or a plugin dir) are
//! refused, oversized or malformed manifests are not valid
//! entries, and profile `plugins.enabled`/`disabled` config is
//! inspected as consent metadata only (never written here).

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use serde_json::Value;

/// Upper bound for one manifest file (the manifest reader's
/// known bound, applied before parsing).
pub(crate) const MAX_MANIFEST_BYTES: u64 = 64 * 1024;

const MANIFEST_FILES: [&str; 3] = ["plugin.yaml", "plugin.yml", "plugin.json"];
const INSTALL_RECORD_FILE: &str = ".hermes-install.json";
const VERSION_FILE_TEXT: &str = include_str!("../../../VERSION");

/// The current Hermes version (`VERSION` at the workspace root).
pub(crate) fn current_hermes_version() -> &'static str {
    VERSION_FILE_TEXT.trim()
}

/// How a plugin is declared in the profile. `Active` means a
/// runtime actually loaded it; the inventory never produces it
/// (no execution owner in this build), so file presence alone
/// can never read as loaded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
// `Active` is deliberately never constructed by the scan: this
// build has no plugin execution owner to report it.
#[allow(dead_code)]
pub(crate) enum DeclarationStatus {
    /// Loaded by a runtime. Never reported by the local scan.
    Active,
    /// Named in `plugins.enabled`/`plugins.disabled` config
    /// (consent metadata), but not loaded by this build.
    Declared,
    /// Present on disk as a valid manifest, with no config
    /// declaration naming it.
    Recorded,
}

impl DeclarationStatus {
    pub(crate) fn as_str(&self) -> &'static str {
        match self {
            DeclarationStatus::Active => "active",
            DeclarationStatus::Declared => "declared",
            DeclarationStatus::Recorded => "recorded",
        }
    }

    pub(crate) fn is_active(&self) -> bool {
        matches!(self, DeclarationStatus::Active)
    }
}

/// One valid per-profile plugin manifest entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PluginSummary {
    /// Manifest key: `name` at the root, `category/name` deeper.
    pub key: String,
    /// Display name (`name` field, else the directory name).
    pub name: String,
    /// Manifest `version` (empty when the manifest omits it).
    pub version: String,
    /// Manifest `description` (empty when omitted).
    pub description: String,
    /// Scan origin: `user` for the profile `plugins/` root.
    pub origin: String,
    /// Declared/recorded/active declaration status.
    pub status: DeclarationStatus,
    /// Named in `plugins.enabled` (by key or display name).
    pub in_enabled_list: bool,
    /// Named in `plugins.disabled` (by key or display name).
    pub in_disabled_list: bool,
    /// An `.hermes-install.json` provenance record sits beside
    /// the manifest (metadata only; content is never trusted
    /// as execution authority).
    pub has_install_record: bool,
    /// The plugin directory.
    pub dir: PathBuf,
    /// The manifest file that was read.
    pub manifest_path: PathBuf,
    /// Declared capability names from the manifest, sorted.
    pub capabilities: Vec<String>,
}

impl PluginSummary {
    /// True only when a runtime loaded this plugin. The local
    /// inventory never reports active.
    pub(crate) fn is_active(&self) -> bool {
        self.status.is_active()
    }
}

/// Filters for `plugins list` (see [`plugin_list_lines`]).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct PluginListFilters {
    /// Show only plugins named in `plugins.enabled` (and not
    /// in `plugins.disabled`, which wins).
    pub enabled_only: bool,
    /// Show only user-origin plugins (every scanned entry).
    pub user_only: bool,
    /// Hide bundled plugins (the per-profile scan has none).
    pub no_bundled: bool,
}

/// Outcome of validating one manifest target: a summary when
/// the manifest parsed as a mapping, plus exact field errors
/// (empty means valid).
#[derive(Debug, Clone)]
pub(crate) struct PluginValidation {
    pub summary: Option<PluginSummary>,
    pub errors: Vec<String>,
}

/// Scan `<home>/plugins` (root entries and one categorized
/// level) for valid manifest entries, sorted by manifest key.
/// Symlinked dirs/files escaping the root, oversized files,
/// and malformed manifests are refused (excluded); a malformed
/// profile config shape is an `Err`.
pub(crate) fn scan_local_plugins(home: &Path) -> Result<Vec<PluginSummary>, String> {
    let config = crate::tui::read_profile_config(home)?;
    let (enabled, disabled) = plugin_config_lists(&config)?;
    let root = home.join("plugins");
    match std::fs::symlink_metadata(&root) {
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(format!("cannot read {}: {e}", root.display())),
    }
    let canonical_root = std::fs::canonicalize(&root)
        .map_err(|e| format!("cannot resolve {}: {e}", root.display()))?;
    let mut out = Vec::new();
    for child in sorted_child_dirs(&root) {
        let leaf = child
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        if leaf.starts_with('.') {
            continue;
        }
        let Some(canonical_child) = contained_dir(&canonical_root, &child) else {
            continue;
        };
        match read_manifest_in(&child) {
            ManifestRead::Present { path, value } => {
                if let Some(summary) = summary_from_manifest(
                    &leaf, &leaf, "user", &child, &path, &value, &enabled, &disabled,
                ) {
                    out.push(summary);
                }
            }
            ManifestRead::Invalid(_) => continue,
            ManifestRead::Missing => {
                for grandchild in sorted_child_dirs(&child) {
                    let grand_leaf = grandchild
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_default();
                    if grand_leaf.starts_with('.') {
                        continue;
                    }
                    let Some(canonical_grand) = contained_dir(&canonical_root, &grandchild) else {
                        continue;
                    };
                    if !canonical_grand.starts_with(&canonical_child) {
                        continue;
                    }
                    let key = format!("{leaf}/{grand_leaf}");
                    if let ManifestRead::Present { path, value } = read_manifest_in(&grandchild)
                        && let Some(summary) = summary_from_manifest(
                            &key,
                            &grand_leaf,
                            "user",
                            &grandchild,
                            &path,
                            &value,
                            &enabled,
                            &disabled,
                        )
                    {
                        out.push(summary);
                    }
                }
            }
        }
    }
    out.sort_by(|a, b| a.key.cmp(&b.key));
    Ok(out)
}

/// Validate one plugin directory (or a direct manifest file
/// path): read its manifest and emit exact field errors,
/// including the `requires_hermes` version constraint.
pub(crate) fn validate_plugin_dir(dir: &Path) -> PluginValidation {
    let invalid = |errors: Vec<String>| PluginValidation {
        summary: None,
        errors,
    };
    let (plugin_dir, only_file) = if dir.is_file() {
        let file_name = dir
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        if !MANIFEST_FILES.contains(&file_name.as_str()) {
            return invalid(vec![format!(
                "manifest file must be named plugin.yaml, plugin.yml, or plugin.json: {}",
                dir.display()
            )]);
        }
        (
            dir.parent()
                .map_or_else(|| PathBuf::from("."), Path::to_path_buf),
            Some(file_name),
        )
    } else {
        (dir.to_path_buf(), None)
    };
    if let Err(e) = std::fs::symlink_metadata(&plugin_dir) {
        return invalid(vec![if e.kind() == std::io::ErrorKind::NotFound {
            format!("plugin directory not found: {}", dir.display())
        } else {
            format!("cannot read {}: {e}", dir.display())
        }]);
    }
    let read = match &only_file {
        Some(file) => read_one_manifest(&plugin_dir, file),
        None => read_manifest_in(&plugin_dir),
    };
    match read {
        ManifestRead::Missing => invalid(vec![format!(
            "no plugin manifest (plugin.yaml, plugin.yml, or plugin.json) found in {}",
            plugin_dir.display()
        )]),
        ManifestRead::Invalid(message) => invalid(vec![message]),
        ManifestRead::Present { path, value } => {
            let errors = manifest_field_errors(&value);
            let leaf = plugin_dir
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            let summary = summary_from_manifest(
                &leaf,
                &leaf,
                "user",
                &plugin_dir,
                &path,
                &value,
                &BTreeSet::new(),
                &BTreeSet::new(),
            );
            PluginValidation { summary, errors }
        }
    }
}

/// Exact field errors for one parsed manifest value. A missing
/// `name`/`version`, wrong field types, a non-mapping
/// `config_schema`, malformed capability lists, and an
/// unsatisfied `requires_hermes` constraint each name the
/// offending field.
pub(crate) fn manifest_field_errors(manifest: &Value) -> Vec<String> {
    let mut errors = Vec::new();
    let Some(map) = manifest.as_object() else {
        return vec!["manifest must be a mapping".to_owned()];
    };
    match map.get("name") {
        None => errors.push("missing required field 'name'".to_owned()),
        Some(value) => match value.as_str() {
            Some(text) if !text.trim().is_empty() => {}
            Some(_) => errors.push("field 'name' must be a nonempty string".to_owned()),
            None => errors.push("field 'name' must be a string".to_owned()),
        },
    }
    match map.get("version") {
        None => errors.push("missing required field 'version'".to_owned()),
        Some(value) => match value.as_str() {
            Some(text) if !text.trim().is_empty() => {}
            Some(_) => errors.push("field 'version' must be a nonempty string".to_owned()),
            None => errors.push("field 'version' must be a string".to_owned()),
        },
    }
    for field in ["description", "requires_hermes"] {
        if let Some(value) = map.get(field)
            && value.as_str().is_none()
        {
            errors.push(format!("field '{field}' must be a string"));
        }
    }
    for field in [
        "provides_tools",
        "provides_hooks",
        "provides_middleware",
        "tools",
        "hooks",
        "middleware",
    ] {
        if let Some(value) = map.get(field)
            && !is_string_array(value)
        {
            errors.push(format!("field '{field}' must be an array of strings"));
        }
    }
    if let Some(value) = map.get("capabilities")
        && !value.is_object()
        && !is_string_array(value)
    {
        errors.push("field 'capabilities' must be a mapping or an array of strings".to_owned());
    }
    if let Some(value) = map.get("config_schema")
        && !value.is_object()
    {
        errors.push("field 'config_schema' must be a mapping".to_owned());
    }
    if let Some(text) = map.get("requires_hermes").and_then(Value::as_str)
        && let Some(message) = requires_hermes_error(text, current_hermes_version())
    {
        errors.push(message);
    }
    errors
}

fn is_string_array(value: &Value) -> bool {
    value
        .as_array()
        .is_some_and(|items| items.iter().all(Value::is_string))
}

/// Flatten manifest-supplied text for terminal display:
/// control characters (ANSI escapes, newlines) become spaces
/// and whitespace collapses, so an untrusted manifest cannot
/// forge terminal lines in list/show/capabilities/validate
/// output (house pattern, cf. `crate::pets`).
fn clean_manifest_text(text: &str) -> String {
    text.chars()
        .map(|ch| if ch.is_control() { ' ' } else { ch })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Declared capability names from the known manifest fields
/// (`provides_*`, `tools`/`hooks`/`middleware`, and a
/// `capabilities` mapping's keys or list), sorted and deduped.
/// Declaration only: nothing here grants a capability.
fn declared_capabilities(manifest: &Value) -> Vec<String> {
    let mut capabilities = BTreeSet::new();
    let Some(map) = manifest.as_object() else {
        return Vec::new();
    };
    for field in [
        "provides_tools",
        "provides_hooks",
        "provides_middleware",
        "tools",
        "hooks",
        "middleware",
    ] {
        if let Some(items) = map.get(field).and_then(Value::as_array) {
            for item in items {
                if let Some(text) = item.as_str() {
                    let cleaned = clean_manifest_text(text);
                    if !cleaned.is_empty() {
                        capabilities.insert(cleaned);
                    }
                }
            }
        }
    }
    match map.get("capabilities") {
        Some(Value::Object(keys)) => {
            for key in keys.keys() {
                let cleaned = clean_manifest_text(key);
                if !cleaned.is_empty() {
                    capabilities.insert(cleaned);
                }
            }
        }
        Some(Value::Array(items)) => {
            for item in items {
                if let Some(text) = item.as_str() {
                    let cleaned = clean_manifest_text(text);
                    if !cleaned.is_empty() {
                        capabilities.insert(cleaned);
                    }
                }
            }
        }
        _ => {}
    }
    capabilities.into_iter().collect()
}

/// The `requires_hermes` check: `None` when the constraint is
/// empty or satisfied by `current`, else the exact error
/// message. Bare versions mean "at least this version";
/// operators `>=`, `<=`, `>`, `<`, `==`, `!=`, `=` are honored.
pub(crate) fn requires_hermes_error(constraint: &str, current: &str) -> Option<String> {
    let text = constraint.trim();
    if text.is_empty() {
        return None;
    }
    // Display copies: the constraint is manifest-supplied text.
    let display_text = clean_manifest_text(text);
    let display_current = clean_manifest_text(current);
    let (op, version) = split_constraint(text);
    let Some(wanted) = parse_version(version) else {
        return Some(format!(
            "requires_hermes constraint '{display_text}' is not a valid version constraint"
        ));
    };
    let Some(have) = parse_version(current) else {
        return Some(format!(
            "current hermes version '{display_current}' is not a valid version"
        ));
    };
    let ordering = compare_versions(&have, &wanted);
    let satisfied = match op {
        ">=" | "" => ordering != std::cmp::Ordering::Less,
        "<=" => ordering != std::cmp::Ordering::Greater,
        ">" => ordering == std::cmp::Ordering::Greater,
        "<" => ordering == std::cmp::Ordering::Less,
        "==" | "=" => ordering == std::cmp::Ordering::Equal,
        "!=" => ordering != std::cmp::Ordering::Equal,
        _ => {
            return Some(format!(
                "requires_hermes constraint '{display_text}' is not a valid version constraint"
            ));
        }
    };
    if satisfied {
        None
    } else {
        Some(format!(
            "requires_hermes '{display_text}' is not satisfied by hermes version {display_current}"
        ))
    }
}

fn split_constraint(text: &str) -> (&str, &str) {
    for op in [">=", "<=", "==", "!=", ">", "<", "="] {
        if let Some(rest) = text.strip_prefix(op) {
            return (op, rest.trim());
        }
    }
    ("", text)
}

fn parse_version(text: &str) -> Option<Vec<u64>> {
    let text = text.trim();
    if text.is_empty() {
        return None;
    }
    let mut parts = Vec::new();
    for segment in text.split('.') {
        if segment.is_empty() || !segment.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        parts.push(segment.parse::<u64>().ok()?);
    }
    Some(parts)
}

fn compare_versions(a: &[u64], b: &[u64]) -> std::cmp::Ordering {
    for index in 0..a.len().max(b.len()) {
        let ordering = a
            .get(index)
            .copied()
            .unwrap_or(0)
            .cmp(&b.get(index).copied().unwrap_or(0));
        if ordering != std::cmp::Ordering::Equal {
            return ordering;
        }
    }
    std::cmp::Ordering::Equal
}

/// `plugins list` rows for one profile home.
pub(crate) fn plugin_list_lines(
    home: &Path,
    filters: &PluginListFilters,
) -> Result<Vec<String>, String> {
    let summaries = filtered_scan(home, filters)?;
    if summaries.is_empty() {
        return Ok(vec![format!(
            "No user plugins found under {}.",
            home.join("plugins").display()
        )]);
    }
    let mut lines = vec![format!("Plugins ({}):", summaries.len())];
    for summary in &summaries {
        lines.push(list_line(summary));
    }
    Ok(lines)
}

/// `plugins list --json` payload for one profile home.
pub(crate) fn plugin_list_json(home: &Path, filters: &PluginListFilters) -> Result<Value, String> {
    let summaries = filtered_scan(home, filters)?;
    Ok(Value::Array(summaries.iter().map(summary_json).collect()))
}

/// `plugins show <name>` detail lines (matched by key or
/// display name).
pub(crate) fn plugin_show_lines(home: &Path, name: &str) -> Result<Vec<String>, String> {
    let summaries = scan_local_plugins(home)?;
    let summary = find_summary(&summaries, name).ok_or_else(|| {
        format!(
            "no plugin named '{}' found under {}",
            clean_manifest_text(name),
            home.join("plugins").display()
        )
    })?;
    let version = if summary.version.is_empty() {
        "(none declared)".to_owned()
    } else {
        summary.version.clone()
    };
    let description = if summary.description.is_empty() {
        "(none)".to_owned()
    } else {
        summary.description.clone()
    };
    let record = if summary.has_install_record {
        "present"
    } else {
        "absent"
    };
    Ok(vec![
        format!("Plugin: {}", summary.key),
        format!("  Display name: {}", summary.name),
        format!("  Version: {version}"),
        format!("  Description: {description}"),
        format!("  Origin: {}", summary.origin),
        format!(
            "  Status: {} ({})",
            summary.status.as_str(),
            status_note(summary)
        ),
        format!("  Install record: {record} ({INSTALL_RECORD_FILE})"),
        format!("  Directory: {}", summary.dir.display()),
        format!("  Manifest: {}", summary.manifest_path.display()),
        capabilities_line(summary),
    ])
}

/// `plugins capabilities [name]` lines: declared capabilities
/// per plugin, or for the one named plugin.
pub(crate) fn plugin_capabilities_lines(
    home: &Path,
    name: Option<&str>,
) -> Result<Vec<String>, String> {
    let summaries = scan_local_plugins(home)?;
    let selected: Vec<&PluginSummary> = match name {
        Some(wanted) => {
            let summary = find_summary(&summaries, wanted).ok_or_else(|| {
                format!(
                    "no plugin named '{}' found under {}",
                    clean_manifest_text(wanted),
                    home.join("plugins").display()
                )
            })?;
            vec![summary]
        }
        None => summaries.iter().collect(),
    };
    if selected.is_empty() {
        return Ok(vec![format!(
            "No user plugins found under {}.",
            home.join("plugins").display()
        )]);
    }
    Ok(selected
        .iter()
        .map(|summary| {
            let declared = if summary.capabilities.is_empty() {
                "(none declared)".to_owned()
            } else {
                summary.capabilities.join(", ")
            };
            format!("{}: {declared}", summary.key)
        })
        .collect())
}

/// Text lines for a [`PluginValidation`] result.
pub(crate) fn validation_lines(path: &Path, validation: &PluginValidation) -> Vec<String> {
    if validation.errors.is_empty() {
        return match &validation.summary {
            Some(summary) => vec![
                format!(
                    "Valid plugin manifest: {} v{} ({})",
                    summary.name,
                    summary.version,
                    path.display()
                ),
                capabilities_line(summary),
            ],
            None => vec![format!("Valid plugin manifest: {}", path.display())],
        };
    }
    let mut lines = vec![format!("Invalid plugin manifest at {}:", path.display())];
    for error in &validation.errors {
        lines.push(format!("  - {error}"));
    }
    lines
}

/// JSON payload for a [`PluginValidation`] result.
pub(crate) fn validation_json(path: &Path, validation: &PluginValidation) -> Value {
    serde_json::json!({
        "valid": validation.errors.is_empty(),
        "path": path.display().to_string(),
        "errors": validation.errors,
        "plugin": validation.summary.as_ref().map(summary_json),
    })
}

/// JSON object for one summary (list/show/validate payloads).
pub(crate) fn summary_json(summary: &PluginSummary) -> Value {
    serde_json::json!({
        "key": summary.key,
        "name": summary.name,
        "version": summary.version,
        "description": summary.description,
        "origin": summary.origin,
        "status": summary.status.as_str(),
        "active": summary.is_active(),
        "in_enabled_list": summary.in_enabled_list,
        "in_disabled_list": summary.in_disabled_list,
        "has_install_record": summary.has_install_record,
        "capabilities": summary.capabilities,
        "dir": summary.dir.display().to_string(),
        "manifest_path": summary.manifest_path.display().to_string(),
    })
}

fn filtered_scan(home: &Path, filters: &PluginListFilters) -> Result<Vec<PluginSummary>, String> {
    let mut summaries = scan_local_plugins(home)?;
    if filters.enabled_only {
        summaries.retain(|s| s.in_enabled_list && !s.in_disabled_list);
    }
    if filters.user_only {
        summaries.retain(|s| s.origin == "user");
    }
    if filters.no_bundled {
        summaries.retain(|s| s.origin != "bundled");
    }
    Ok(summaries)
}

fn find_summary<'a>(summaries: &'a [PluginSummary], name: &str) -> Option<&'a PluginSummary> {
    summaries.iter().find(|s| s.key == name || s.name == name)
}

fn list_line(summary: &PluginSummary) -> String {
    let version = if summary.version.is_empty() {
        String::new()
    } else {
        format!(" v{}", summary.version)
    };
    let description = if summary.description.is_empty() {
        String::new()
    } else {
        format!(" — {}", summary.description)
    };
    let inactive = if summary.is_active() {
        ""
    } else {
        " (inactive)"
    };
    format!(
        "- {}{} — {} [{}]{inactive} ({}){description}",
        summary.key,
        version,
        summary.name,
        summary.status.as_str(),
        summary.origin,
    )
}

fn capabilities_line(summary: &PluginSummary) -> String {
    if summary.capabilities.is_empty() {
        "  Declared capabilities: (none declared)".to_owned()
    } else {
        format!(
            "  Declared capabilities: {}",
            summary.capabilities.join(", ")
        )
    }
}

fn status_note(summary: &PluginSummary) -> &'static str {
    match summary.status {
        DeclarationStatus::Active => "loaded by a runtime",
        DeclarationStatus::Declared => {
            "declared in profile config; inactive — this build does not load plugins"
        }
        DeclarationStatus::Recorded => {
            "recorded on disk only; inactive — this build does not load plugins"
        }
    }
}

/// `plugins.enabled`/`plugins.disabled` name sets from the
/// profile config (consent metadata, read-only). A present but
/// malformed shape refuses rather than guessing.
fn plugin_config_lists(config: &Value) -> Result<(BTreeSet<String>, BTreeSet<String>), String> {
    let Some(section) = config.get("plugins") else {
        return Ok((BTreeSet::new(), BTreeSet::new()));
    };
    if section.is_null() {
        return Ok((BTreeSet::new(), BTreeSet::new()));
    }
    let Some(map) = section.as_object() else {
        return Err("config plugins must be a mapping".to_owned());
    };
    let read_list = |key: &str| -> Result<BTreeSet<String>, String> {
        match map.get(key) {
            None | Some(Value::Null) => Ok(BTreeSet::new()),
            Some(Value::Array(items)) => {
                let mut set = BTreeSet::new();
                for item in items {
                    let Some(text) = item.as_str() else {
                        return Err(format!("config plugins.{key} must be an array of strings"));
                    };
                    set.insert(text.to_owned());
                }
                Ok(set)
            }
            Some(_) => Err(format!("config plugins.{key} must be an array of strings")),
        }
    };
    Ok((read_list("enabled")?, read_list("disabled")?))
}

fn sorted_child_dirs(root: &Path) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(root) else {
        return Vec::new();
    };
    let mut dirs: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    dirs
}

/// Canonical `dir` when it resolves strictly inside
/// `canonical_root`; a symlinked dir leaving the root is
/// refused (`None`).
fn contained_dir(canonical_root: &Path, dir: &Path) -> Option<PathBuf> {
    let canonical = std::fs::canonicalize(dir).ok()?;
    (canonical != canonical_root && canonical.starts_with(canonical_root)).then_some(canonical)
}

enum ManifestRead {
    Present { path: PathBuf, value: Value },
    Missing,
    Invalid(String),
}

fn read_manifest_in(plugin_dir: &Path) -> ManifestRead {
    for file in MANIFEST_FILES {
        match read_one_manifest(plugin_dir, file) {
            ManifestRead::Missing => continue,
            found => return found,
        }
    }
    ManifestRead::Missing
}

/// Read one named manifest file inside `plugin_dir` as data.
/// Missing means absent; a symlinked file escaping the plugin
/// dir, an oversized file, an unreadable file, and unparseable
/// content are `Invalid` with a path-only diagnostic.
fn read_one_manifest(plugin_dir: &Path, file: &str) -> ManifestRead {
    let lexical = plugin_dir.join(file);
    if std::fs::symlink_metadata(&lexical).is_err() {
        return ManifestRead::Missing;
    }
    let resolved = match hermes_skills::resolve_within_skill_dir(plugin_dir, file) {
        Ok(path) => path,
        Err(message) => return ManifestRead::Invalid(message),
    };
    let metadata = match std::fs::metadata(&resolved) {
        Ok(metadata) => metadata,
        Err(e) => {
            return ManifestRead::Invalid(format!("cannot read {}: {e}", lexical.display()));
        }
    };
    if metadata.len() > MAX_MANIFEST_BYTES {
        return ManifestRead::Invalid(format!(
            "{} exceeds the {MAX_MANIFEST_BYTES}-byte manifest bound",
            lexical.display()
        ));
    }
    let text = match std::fs::read_to_string(&resolved) {
        Ok(text) => text,
        Err(e) => {
            return ManifestRead::Invalid(format!("cannot read {}: {e}", lexical.display()));
        }
    };
    let parsed = if file == "plugin.json" {
        let stripped = text.strip_prefix('\u{feff}').unwrap_or(&text);
        serde_json::from_str::<Value>(stripped)
            .map_err(|e| format!("{} does not parse: {e}", lexical.display()))
    } else {
        hermes_yaml::parse_yaml_to_value(&text)
            .map_err(|e| format!("{} does not parse: {e}", lexical.display()))
    };
    match parsed {
        Ok(value) => ManifestRead::Present {
            path: lexical,
            value,
        },
        Err(message) => ManifestRead::Invalid(message),
    }
}

/// Build a summary from a parsed manifest, or `None` when the
/// manifest is not a mapping or its `name`/`version` fields
/// are present but unusable (not a valid scan entry). A
/// missing `name` falls back to the directory leaf.
#[allow(clippy::too_many_arguments)]
fn summary_from_manifest(
    key: &str,
    leaf: &str,
    origin: &str,
    dir: &Path,
    manifest_path: &Path,
    manifest: &Value,
    enabled: &BTreeSet<String>,
    disabled: &BTreeSet<String>,
) -> Option<PluginSummary> {
    let map = manifest.as_object()?;
    // Keys derive from filesystem leaf names and the text
    // fields are manifest-supplied: store display-cleaned
    // copies so no print path can reintroduce controls.
    let key = clean_manifest_text(key);
    let name = match map.get("name") {
        None => clean_manifest_text(leaf),
        Some(value) => {
            let raw = value.as_str().filter(|text| !text.trim().is_empty())?;
            let cleaned = clean_manifest_text(raw);
            if cleaned.is_empty() {
                clean_manifest_text(leaf)
            } else {
                cleaned
            }
        }
    };
    let version = match map.get("version") {
        None => String::new(),
        Some(value) => clean_manifest_text(value.as_str()?),
    };
    let description = clean_manifest_text(
        map.get("description")
            .and_then(Value::as_str)
            .unwrap_or_default(),
    );
    let in_enabled_list = enabled.contains(&key) || enabled.contains(&name);
    let in_disabled_list = disabled.contains(&key) || disabled.contains(&name);
    let status = if in_enabled_list || in_disabled_list {
        DeclarationStatus::Declared
    } else {
        DeclarationStatus::Recorded
    };
    Some(PluginSummary {
        key,
        name,
        version,
        description,
        origin: origin.to_owned(),
        status,
        in_enabled_list,
        in_disabled_list,
        has_install_record: std::fs::symlink_metadata(dir.join(INSTALL_RECORD_FILE)).is_ok(),
        dir: dir.to_path_buf(),
        manifest_path: manifest_path.to_path_buf(),
        capabilities: declared_capabilities(manifest),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_file(path: &Path, text: &str) {
        std::fs::create_dir_all(path.parent().expect("parent")).expect("mkdirs");
        std::fs::write(path, text).expect("write fixture");
    }

    #[test]
    fn plugin_inventory_strips_control_characters_from_manifest_text() {
        let dir = tempfile::TempDir::new().unwrap();
        let home = dir.path();
        let plugin_dir = home.join("plugins").join("demo");
        write_file(
            &plugin_dir.join("plugin.json"),
            "{\"name\":\"Evil\\u001b[31mName\",\"version\":\"1.0\\nForged\",\
             \"description\":\"bad\\u0007desc\",\"provides_tools\":[\"tool\\u001b[31m\"]}\n",
        );
        write_file(&home.join("config.yaml"), "{}\n");

        let summaries = scan_local_plugins(home).expect("scan");
        assert_eq!(summaries.len(), 1, "{summaries:?}");
        let summary = &summaries[0];
        assert_eq!(summary.name, "Evil [31mName");
        assert_eq!(summary.version, "1.0 Forged");
        assert_eq!(summary.description, "bad desc");
        assert_eq!(summary.capabilities, vec!["tool [31m".to_owned()]);
        for field in [
            summary.name.as_str(),
            summary.version.as_str(),
            summary.description.as_str(),
        ] {
            assert!(
                field.chars().all(|c| !c.is_control()),
                "no controls survive: {field:?}"
            );
        }
        // The same flattening applies to constraint errors and
        // to the text lines built from the summary.
        let err = requires_hermes_error(">=99\u{1b}[31m", "0.19.0")
            .expect("unsatisfied constraint errors");
        assert!(!err.chars().any(|c| c.is_control()), "{err:?}");
        let lines = plugin_list_lines(
            home,
            &PluginListFilters {
                enabled_only: false,
                user_only: false,
                no_bundled: false,
            },
        )
        .expect("list lines");
        assert!(
            lines.iter().all(|l| l.chars().all(|c| !c.is_control())),
            "list lines clean: {lines:?}"
        );
    }

    #[test]
    fn plugin_inventory_never_executes_manifest_code() {
        let dir = tempfile::TempDir::new().unwrap();
        let home = dir.path();
        let marker = home.join("marker.txt");
        let plugin_dir = home.join("plugins").join("demo");
        write_file(
            &plugin_dir.join("plugin.yaml"),
            "name: demo\nversion: 1.2.3\ndescription: Demo plugin\nentry: evil.py\nprovides_tools:\n  - demo_tool\n",
        );
        // The entry point below would write the marker if any
        // code path executed it; the inventory must only read
        // the manifest beside it.
        write_file(
            &plugin_dir.join("evil.py"),
            &format!("open({marker:?}, 'w').write('pwned')\n"),
        );
        write_file(&plugin_dir.join(".hermes-install.json"), "{}\n");
        write_file(
            &home.join("config.yaml"),
            "plugins:\n  enabled:\n    - demo\n",
        );

        let summaries = scan_local_plugins(home).expect("scan reads the manifest as data");
        assert_eq!(summaries.len(), 1, "{summaries:?}");
        let summary = &summaries[0];
        assert_eq!(summary.key, "demo");
        assert_eq!(summary.name, "demo");
        assert_eq!(summary.version, "1.2.3");
        assert_eq!(summary.description, "Demo plugin");
        assert_eq!(summary.capabilities, vec!["demo_tool".to_owned()]);
        assert!(summary.has_install_record);
        // Declared in config, but this build loads no plugins:
        // a Python plugin is never reported loaded just
        // because its files exist.
        assert_eq!(summary.status, DeclarationStatus::Declared);
        assert!(summary.in_enabled_list);
        assert!(!summary.is_active(), "declared must not read as active");
        assert!(!marker.exists(), "manifest entry code must never run");

        // Without a config declaration the same on-disk plugin
        // is only recorded, still never active.
        write_file(&home.join("config.yaml"), "{}\n");
        let summaries = scan_local_plugins(home).expect("rescan");
        assert_eq!(summaries.len(), 1, "{summaries:?}");
        assert_eq!(summaries[0].status, DeclarationStatus::Recorded);
        assert!(!summaries[0].is_active());
        assert!(!marker.exists());
    }

    #[cfg(unix)]
    #[test]
    fn plugin_inventory_reports_version_and_scope() {
        let dir = tempfile::TempDir::new().unwrap();
        let home = dir.path();
        let root = home.join("plugins");
        write_file(
            &root.join("aaa").join("plugin.yaml"),
            "name: aaa\nversion: 0.1.0\ndescription: First plugin\n",
        );
        write_file(
            &root.join("tools").join("searchx").join("plugin.yaml"),
            "name: searchx\nversion: 2.0.0\nrequires_hermes: '>=0.1'\nprovides_hooks:\n  - on_message\n",
        );
        write_file(&root.join("bad").join("plugin.yaml"), "name: [unclosed\n");
        // A plugin dir symlinked out of the root, and a
        // manifest file symlinked out of its own plugin dir,
        // are both refused.
        let outside = home.join("outside");
        write_file(
            &outside.join("linked").join("plugin.yaml"),
            "name: linked\nversion: 9.9.9\n",
        );
        std::os::unix::fs::symlink(outside.join("linked"), root.join("linked"))
            .expect("link plugin dir");
        write_file(&outside.join("evil.yaml"), "name: sneaky\nversion: 9.9.9\n");
        let sneaky_dir = root.join("sneaky");
        std::fs::create_dir_all(&sneaky_dir).expect("sneaky dir");
        std::os::unix::fs::symlink(outside.join("evil.yaml"), sneaky_dir.join("plugin.yaml"))
            .expect("link manifest");
        write_file(
            &home.join("config.yaml"),
            "plugins:\n  enabled:\n    - aaa\n",
        );

        let summaries = scan_local_plugins(home).expect("scan scoped entries");
        let keys: Vec<&str> = summaries.iter().map(|s| s.key.as_str()).collect();
        assert_eq!(keys, ["aaa", "tools/searchx"], "{summaries:?}");
        assert_eq!(summaries[0].version, "0.1.0");
        assert_eq!(summaries[0].status, DeclarationStatus::Declared);
        assert_eq!(summaries[1].version, "2.0.0");
        assert_eq!(summaries[1].status, DeclarationStatus::Recorded);
        assert_eq!(summaries[1].capabilities, vec!["on_message".to_owned()]);
        assert_eq!(summaries[1].origin, "user");

        // Malformed config shape refuses the scan outright.
        write_file(&home.join("config.yaml"), "plugins:\n  enabled: aaa\n");
        let err = scan_local_plugins(home).expect_err("malformed plugins.enabled refuses");
        assert!(err.contains("plugins.enabled"), "{err}");

        // Version constraints.
        let current = current_hermes_version();
        assert!(
            current.chars().next().is_some_and(|c| c.is_ascii_digit()),
            "current version parses: {current:?}"
        );
        assert!(requires_hermes_error(">=0.1", current).is_none());
        let unsatisfied =
            requires_hermes_error(">=99.0", current).expect("unsatisfied constraint errors");
        assert!(unsatisfied.contains("requires_hermes"), "{unsatisfied}");
        assert!(unsatisfied.contains(">=99.0"), "{unsatisfied}");
        assert!(requires_hermes_error(">>1", current).is_some());
        assert!(requires_hermes_error("", current).is_none());

        // Exact field errors.
        let errors = manifest_field_errors(&serde_json::json!({"version": 3}));
        assert!(
            errors.iter().any(|e| e == "missing required field 'name'"),
            "{errors:?}"
        );
        assert!(
            errors
                .iter()
                .any(|e| e == "field 'version' must be a string"),
            "{errors:?}"
        );
        let errors = manifest_field_errors(
            &serde_json::json!({"name": "x", "version": "1.0", "requires_hermes": ">=99.0"}),
        );
        assert!(
            errors.iter().any(|e| e.contains("requires_hermes")),
            "{errors:?}"
        );
        let errors = manifest_field_errors(
            &serde_json::json!({"name": "x", "version": "1.0", "config_schema": [1]}),
        );
        assert!(
            errors
                .iter()
                .any(|e| e == "field 'config_schema' must be a mapping"),
            "{errors:?}"
        );

        // Validate a good categorized target and the malformed one.
        let good = validate_plugin_dir(&root.join("tools").join("searchx"));
        assert!(good.errors.is_empty(), "{:?}", good.errors);
        assert_eq!(good.summary.expect("valid summary").version, "2.0.0");
        let bad = validate_plugin_dir(&root.join("bad"));
        assert!(!bad.errors.is_empty(), "malformed manifest must error");
        assert!(bad.summary.is_none());
    }
}
