//! Version-gated config migration ladder (Wave 2-E), effects-before-commit.
//!
//! Framework (mirrors Python `hermes_cli/config_migrations.py`, hardened
//! per the Wave 2-E task): steps run in ascending target order against a
//! private clone; a step's queued effects run only after *every* due step
//! has succeeded, and [`migrate_config_file`] writes the document back at
//! most once (atomic tempfile rewrite in the same directory, previous
//! bytes backed up to `<file>.bak-v<from_version>` — or the first free
//! `<file>.bak-v<from_version>.<n>` — first). The whole
//! pass — initial read through publication — runs under the shared
//! [`ConfigWriteLock`](crate::ConfigWriteLock), and the backup is taken
//! BEFORE any queued effect runs (validate → backup → effects →
//! publish); a publish failure restores the original bytes or names
//! the backup holding them. A failing step aborts the whole pass: no
//! document is returned and no file is touched.
//! (Python instead commits the steps before the failure and re-runs from
//! the failed one next start; the all-or-nothing rule here is the task's
//! stated semantics and tests pin it.)
//!
//! Gate rules: explicit stamps below [`MIN_SUPPORTED_CONFIG_VERSION`](crate::MIN_SUPPORTED_CONFIG_VERSION)
//! or above [`CURRENT_CONFIG_VERSION`](crate::CURRENT_CONFIG_VERSION) are refused
//! (error, never a write). Unversioned documents (stamp `0`) run only the
//! legacy-key steps — Python `LEGACY_KEY_STEPS`. Steps 46 and 50 are
//! stamp-independent: they run even at the current stamp. Stamp-only
//! versions (15, 18-20, 22, 24, 26-28, 30) have no step; the stamp bump
//! carries over them, exactly as in Python.
//!
//! Implemented document effects (evidenced from the Python bodies):
//! v12 custom_providers→providers (subset, see step), v14 stt.model move,
//! v16 tool_progress_overrides→platforms, v17 compression.summary_* move,
//! v21 plugins.enabled grandfathering (injected list; file helper scans
//! `<config-dir>/plugins`), v23 curator default seeding (current defaults
//! subset; `auxiliary.curator` seeding deferred), v25/v40 model_catalog
//! ttl rewrites, v29 write_mode→write_approval, v31/v32 verify_on_stop,
//! v33 max_async_children fold, v34 display.personality reset (system_prompt
//! scrub deferred — needs the personality registry), v35 background
//! notifications, v36/v57 delegation.max_iterations chain, v37
//! max_concurrent_children stale rewrite, v38 legacy relay plugin removal,
//! v39 retired `bfl` toolset removal, v42/v43/v50/v51 retired-key drops,
//! v44 curator stale rewrites, v46 MCP `disabled`→`enabled: false`,
//! v47 compression.threshold_tokens drop, v48 legacy sandbox image drops,
//! v49 vercel_runtime drop (document half; `.env` clearing is an effect
//! Python defers — not run here), v52 browser.backend/extension_control
//! drops (AGENT_BROWSER_* env move and left-core recording deferred),
//! v53 clarify_timeout stale rewrite, v54 template-seeded cache_ttl drop
//! (file helper proves seeding from raw bytes; pure runner keeps `"5m"`),
//! v56 retired MoA Codex advisor rewrite (list/mapping shapes; JSON-string
//! `reference_models` deferred), v58 existing chained-voice preservation,
//! v59/v61 exact GPT-Live saved-default removal, v60 opt-in/manual LSP defaults.
//!
//! Deferred steps (document no-op, stamp still advances; listed in
//! `unresolved` for the integrator): v13 `.env` clearing, v41 SOUL.md
//! rewrite, v45 connections-toolset append (needs the toolset registry),
//! v49 `.env` clearing, v52 env move, v55 left-core recording. The
//! post-migration suspicious-MCP disable (Python
//! `disable_suspicious_mcp_servers`) is also not ported — it needs the
//! MCP security validator that lives outside this crate.
//!
//! Other deliberate deviations: numeric stale-default comparisons treat
//! `24` and `24.0` as equal (Python `==`); a migration write strips
//! nothing (Python `_persist_migration` strips default-equal values via
//! `save_config` — our write-back emits the migrated document as-is,
//! because FileConfigStore deep-merges defaults at read time either way);
//! comments are lost on rewrite (hermes-yaml limitation; `.bak-v<N>`
//! preserves the original bytes).

use std::path::{Path, PathBuf};

use serde_json::{Map, Value, json};

use crate::{
    CURRENT_CONFIG_VERSION, ConfigError, ConfigMigration, ConfigWriteLock,
    check_migration_supported,
};

/// A deferred side effect queued by a migration step. Run by the caller
/// (see [`run_migration_effects`]) after all steps succeed and before any
/// write-back; a failing effect is a warning, never a failed step
/// (Python `finish_migration_effects` semantics).
pub type MigrationEffect = Box<dyn FnOnce() -> Result<(), String> + Send + 'static>;

/// Step inputs that cannot come from the document itself.
#[derive(Debug, Clone, Default)]
pub struct MigrationOptions {
    /// Installed user-plugin names for the v21 grandfathering step
    /// (the file helper scans the config dir's `plugins/` subtree).
    pub grandfathered_plugins: Vec<String>,
    /// v54: the raw file proved `prompt_caching.cache_ttl: "5m"` was
    /// template-seeded (its comment line). False in the pure runner.
    pub template_seeded_cache_ttl: bool,
}

/// Outcome of a pure [`run_migrations`] pass.
pub struct MigrationReport {
    /// The migrated document (stamped; caller must not have mutated input).
    pub document: Value,
    pub from_version: u32,
    pub to_version: u32,
    /// Target versions of steps that were due and ran, in order.
    pub applied_steps: Vec<u32>,
    /// Queued effects, in step order. Run via [`run_migration_effects`].
    pub effects: Vec<MigrationEffect>,
}

impl std::fmt::Debug for MigrationReport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MigrationReport")
            .field("document", &self.document)
            .field("from_version", &self.from_version)
            .field("to_version", &self.to_version)
            .field("applied_steps", &self.applied_steps)
            .field("effects", &self.effects.len())
            .finish()
    }
}

/// Outcome of [`migrate_config_file`].
#[derive(Debug, Clone)]
pub struct MigrateFileOutcome {
    pub from_version: u32,
    pub to_version: u32,
    pub applied_steps: Vec<u32>,
    /// True when the file was rewritten (document or stamp changed).
    pub wrote: bool,
    /// Backup path actually written (`<file>.bak-v<from>`, or the first
    /// free `<file>.bak-v<from>.<n>`) when [`wrote`](Self::wrote).
    pub backup_path: Option<PathBuf>,
    /// Effect failure warnings (effects run before the write; a failure
    /// never blocks the commit, per Python semantics).
    pub warnings: Vec<String>,
}

/// Legacy-key steps for unversioned documents (Python `LEGACY_KEY_STEPS`).
// Existing unstamped homes also need the voice billing guard and LSP reset.
// Model defaults remain explicit user choices there: v59/v61 are excluded.
const LEGACY_KEY_STEPS: &[u32] = &[
    12, 14, 16, 17, 29, 33, 38, 39, 42, 43, 46, 50, 51, 52, 56, 58, 60,
];

/// Steps that run whatever the stamp says (Python `STAMP_INDEPENDENT_STEPS`).
const STAMP_INDEPENDENT_STEPS: &[u32] = &[46, 50];

/// Run due migration steps against a clone of `value`.
///
/// The input is never mutated. On any step failure returns
/// [`ConfigError::MigrationFailed`] and no document — callers must not
/// write anything back. On success the returned document is stamped:
/// unversioned inputs stamp to [`CURRENT_CONFIG_VERSION`] (Python
/// `stamp_to = latest` when nothing failed); versioned inputs stamp to
/// the last applied target (or stay put when only stamp-independent
/// steps ran at the current stamp).
pub fn run_migrations(
    value: &Value,
    steps: &[Box<dyn ConfigMigration>],
    _options: &MigrationOptions,
) -> Result<MigrationReport, ConfigError> {
    let from_version = check_migration_supported(value)?;
    if !value.is_object() && !value.is_null() {
        return Err(ConfigError::InvalidShape {
            message: format!("config top level must be a mapping, got {}", kind_of(value)),
        });
    }
    let unversioned = from_version == 0;
    let mut working = if value.is_null() {
        json!({})
    } else {
        value.clone()
    };
    let mut ordered: Vec<&dyn ConfigMigration> = steps.iter().map(|s| s.as_ref()).collect();
    ordered.sort_by_key(|s| s.target_version());

    let mut applied_steps = Vec::new();
    let mut effects: Vec<MigrationEffect> = Vec::new();
    for step in ordered {
        let target = step.target_version();
        let due = target > from_version || STAMP_INDEPENDENT_STEPS.contains(&target);
        if !due || (unversioned && !LEGACY_KEY_STEPS.contains(&target)) {
            continue;
        }
        let mut candidate = working.clone();
        let mut step_effects: Vec<MigrationEffect> = Vec::new();
        step.apply_with_effects(&mut candidate, &mut step_effects)
            .map_err(|e| ConfigError::MigrationFailed {
                version: target,
                message: e.to_string(),
            })?;
        working = candidate;
        effects.extend(step_effects);
        applied_steps.push(target);
    }

    let to_version = if unversioned {
        CURRENT_CONFIG_VERSION
    } else {
        let last = applied_steps.last().copied().unwrap_or(from_version);
        from_version.max(last)
    };
    if let Value::Object(map) = &mut working {
        map.insert("_config_version".into(), json!(to_version));
    }
    Ok(MigrationReport {
        document: working,
        from_version,
        to_version,
        applied_steps,
        effects,
    })
}

/// Run queued effects in order; failures become warning strings.
pub fn run_migration_effects(effects: Vec<MigrationEffect>) -> Vec<String> {
    let mut warnings = Vec::new();
    for effect in effects {
        if let Err(message) = effect() {
            warnings.push(format!("config migration side effect failed: {message}"));
        }
    }
    warnings
}

fn kind_of(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "bool",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "mapping",
    }
}

/// No-op outcome for a missing config file (reads as current).
fn missing_file_outcome() -> MigrateFileOutcome {
    MigrateFileOutcome {
        from_version: CURRENT_CONFIG_VERSION,
        to_version: CURRENT_CONFIG_VERSION,
        applied_steps: Vec::new(),
        wrote: false,
        backup_path: None,
        warnings: Vec::new(),
    }
}

/// The home directory whose `config.yaml.lock` serializes config
/// writers for `path` (its parent, or `.` for a bare filename).
fn config_home_for(path: &Path) -> PathBuf {
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
        _ => PathBuf::from("."),
    }
}

/// Missing-file probe before locking: a missing config is a no-op
/// that creates nothing (no lock file, no directory), exactly as
/// before; any other stat error is an `Err` untouched.
fn missing_file_probe(path: &Path) -> Result<bool, ConfigError> {
    match std::fs::metadata(path) {
        Ok(_) => Ok(false),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(true),
        Err(e) => Err(ConfigError::Io {
            path: path.display().to_string(),
            message: e.to_string(),
        }),
    }
}

/// Read `path` under an already-held lock; a file that vanished
/// after the probe reads as missing (no-op), never an error.
fn read_locked(path: &Path) -> Result<Option<String>, ConfigError> {
    match std::fs::read_to_string(path) {
        Ok(text) => Ok(Some(text)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(ConfigError::Io {
            path: path.display().to_string(),
            message: e.to_string(),
        }),
    }
}

/// Keep the existing clean, missing-file no-op. A journal can restore a
/// missing config, so it must take precedence over that fast path.
fn read_config_for_migration(
    path: &Path,
) -> Result<Option<(ConfigWriteLock, String)>, ConfigError> {
    let home = config_home_for(path);
    if !ConfigWriteLock::recovery_pending(&home)? && missing_file_probe(path)? {
        return Ok(None);
    }
    let lock = ConfigWriteLock::acquire(&home)?;
    Ok(read_locked(path)?.map(|raw| (lock, raw)))
}

/// Migrate the config file at `path` in place (effects-before-commit).
///
/// The shared [`ConfigWriteLock`] is held from the initial read
/// through publication, so no cooperating writer can interleave
/// between our read and our atomic rewrite (or slip a different
/// document under the backup). Missing file: no-op outcome
/// (`wrote: false`, versions current) — a missing config reads as
/// current in Python. With no pending recovery, this path creates
/// neither the config nor the lock file.
/// Refused stamps (below floor, above current) and parse/non-mapping
/// errors return `Err` with the file byte-for-byte untouched.
pub fn migrate_config_file(path: &Path) -> Result<MigrateFileOutcome, ConfigError> {
    let Some((_lock, raw)) = read_config_for_migration(path)? else {
        return Ok(missing_file_outcome());
    };
    let options = MigrationOptions {
        grandfathered_plugins: scan_installed_plugins(path.parent().unwrap_or(Path::new("."))),
        template_seeded_cache_ttl: template_seeded_cache_ttl(&raw),
    };
    let steps = default_migration_steps(&options);
    migrate_config_file_locked(path, &steps, &raw)
}

/// [`migrate_config_file`] over caller-supplied steps (the seam tests use
/// to inject a failing step and prove the file stays untouched). Steps
/// carry their own [`MigrationOptions`] at construction time. Takes the
/// same [`ConfigWriteLock`] as [`migrate_config_file`] (from the
/// initial read through publication).
pub fn migrate_config_file_with_steps(
    path: &Path,
    steps: &[Box<dyn ConfigMigration>],
) -> Result<MigrateFileOutcome, ConfigError> {
    let Some((_lock, original_text)) = read_config_for_migration(path)? else {
        return Ok(missing_file_outcome());
    };
    migrate_config_file_locked(path, steps, &original_text)
}

/// Write `original_text` to the first free backup name beside the
/// config: the base `<file>.bak-v<from>` when unoccupied, else
/// `<file>.bak-v<from>.<n>` for the smallest free `n` — a prior
/// backup is never replaced. Creation is `create_new` (an existing
/// file, symlink included, is never opened for write) with Unix
/// mode `0600`: backups hold exact config bytes, which may sit next
/// to secrets. Returns the path actually written.
fn write_numbered_backup(
    dir: &Path,
    file_name: &str,
    from_version: u32,
    original_text: &str,
) -> Result<PathBuf, ConfigError> {
    let base = format!("{file_name}.bak-v{from_version}");
    let mut suffix: u32 = 0;
    loop {
        let name = if suffix == 0 {
            base.clone()
        } else {
            format!("{base}.{suffix}")
        };
        let candidate = dir.join(&name);
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            options.mode(0o600);
        }
        match options.open(&candidate) {
            Ok(mut file) => {
                use std::io::Write as _;
                file.write_all(original_text.as_bytes())
                    .map_err(|e| ConfigError::Io {
                        path: candidate.display().to_string(),
                        message: e.to_string(),
                    })?;
                return Ok(candidate);
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                suffix = suffix.checked_add(1).ok_or_else(|| ConfigError::Io {
                    path: candidate.display().to_string(),
                    message: "backup suffix space exhausted".to_owned(),
                })?;
            }
            Err(e) => {
                return Err(ConfigError::Io {
                    path: candidate.display().to_string(),
                    message: e.to_string(),
                });
            }
        }
    }
}

/// Validate → backup → effects → publish, entirely under the
/// caller's [`ConfigWriteLock`]: the pure ladder runs on a clone
/// (a failing step touches nothing and runs no effect); the exact
/// original bytes are backed up BEFORE any queued effect runs;
/// effects then run (failures warn only, per Python semantics);
/// the migrated document is published with one atomic rewrite.
/// A publish failure restores the original bytes from the backup
/// when the file no longer holds them, and the returned error
/// names the outcome (restored, or the backup holding the only
/// copy of the original) — never a silent partial state.
fn migrate_config_file_locked(
    path: &Path,
    steps: &[Box<dyn ConfigMigration>],
    original_text: &str,
) -> Result<MigrateFileOutcome, ConfigError> {
    let document = hermes_yaml::parse_yaml_to_value(original_text)?;
    if !document.is_object() && !document.is_null() {
        return Err(ConfigError::InvalidShape {
            message: format!(
                "config top level must be a mapping, got {}",
                kind_of(&document)
            ),
        });
    }
    // Gate before any step, backup, or effect: refused stamps never write.
    let from_version = check_migration_supported(&document)?;
    let options = MigrationOptions::default();
    let report = run_migrations(&document, steps, &options)?;
    debug_assert_eq!(report.from_version, from_version);

    let changed = report.document != document;

    // Render the replacement before any effect runs, so publication
    // below is a single atomic rename with no fallible prep left.
    let rendered = if changed {
        Some(hermes_yaml::emit_yaml(&report.document)?)
    } else {
        None
    };

    // Backup of the exact original bytes BEFORE effects run (only
    // when a publication will follow — an unchanged document
    // writes nothing and needs no backup). The backup never
    // replaces an existing file (first free numeric suffix) and is
    // private from birth.
    let backup_path = if changed {
        let dir = path.parent().unwrap_or_else(|| Path::new("."));
        let file_name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "config.yaml".to_string());
        Some(write_numbered_backup(
            dir,
            &file_name,
            report.from_version,
            original_text,
        )?)
    } else {
        None
    };

    // Effects run after the backup and before the single commit;
    // failures only warn.
    let warnings = run_migration_effects(report.effects);

    let Some(text) = rendered else {
        return Ok(MigrateFileOutcome {
            from_version: report.from_version,
            to_version: report.to_version,
            applied_steps: report.applied_steps,
            wrote: false,
            backup_path: None,
            warnings,
        });
    };

    // Publish atomically (same-directory temp, mode from birth,
    // fsync, rename). On failure the rename either never happened
    // (original intact) or left the file diverged — restore the
    // original bytes and name the outcome either way.
    if let Err(publish_err) = crate::atomic_write_config_file(path, text.as_bytes()) {
        let backup_display = backup_path
            .as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "<none>".to_owned());
        let current = std::fs::read_to_string(path).ok();
        let restored = current.as_deref() == Some(original_text)
            || crate::atomic_write_config_file(path, original_text.as_bytes()).is_ok();
        let state = if restored {
            "original bytes restored from backup; the file holds the pre-migration document"
        } else {
            "restore FAILED; the backup holds the only copy of the pre-migration document"
        };
        let warnings_note = if warnings.is_empty() {
            String::new()
        } else {
            format!(
                "; effect warnings already incurred: {}",
                warnings.join("; ")
            )
        };
        return Err(ConfigError::Io {
            path: path.display().to_string(),
            message: format!(
                "config migration publish failed: {publish_err}; backup at \
                 {backup_display}; {state}{warnings_note}"
            ),
        });
    }

    Ok(MigrateFileOutcome {
        from_version: report.from_version,
        to_version: report.to_version,
        applied_steps: report.applied_steps,
        wrote: true,
        backup_path,
        warnings,
    })
}

/// Installed user plugins for v21: `<home>/plugins/<dir>/plugin.yaml|yml`
/// (`name` field, else the directory name), minus the config's
/// `plugins.disabled`. Best-effort: any failure yields an empty list,
/// matching Python's `_installed_user_plugins` posture.
fn scan_installed_plugins(home: &Path) -> Vec<String> {
    let plugins_dir = home.join("plugins");
    let entries = match std::fs::read_dir(&plugins_dir) {
        Ok(entries) => entries,
        Err(_) => return Vec::new(),
    };
    let mut names: Vec<String> = entries
        .flatten()
        .filter(|e| e.path().is_dir())
        .filter_map(|e| {
            let dir = e.path();
            let manifest = ["plugin.yaml", "plugin.yml"]
                .iter()
                .map(|n| dir.join(n))
                .find(|p| p.exists())?;
            let text = std::fs::read_to_string(&manifest).ok()?;
            let doc = hermes_yaml::parse_yaml_to_value(&text).ok()?;

            doc.get("name")
                .and_then(|v| v.as_str())
                .map(str::to_string)
                .filter(|s| !s.is_empty())
                .or_else(|| dir.file_name().map(|n| n.to_string_lossy().into_owned()))
        })
        .collect();
    names.sort();
    names.dedup();
    names
}

/// v54 proof: a direct-child `cache_ttl` line under top-level
/// `prompt_caching:` carrying the template's exact comment. Manual scan
/// (no regex dep): the line must match
/// `cache_ttl: ["']?5m["']? # use "1h" for long sessions with pauses between turns`.
fn template_seeded_cache_ttl(raw: &str) -> bool {
    let lines: Vec<&str> = raw.lines().collect();
    let Some(start) = lines
        .iter()
        .position(|l| top_level_key(l) == Some("prompt_caching"))
    else {
        return false;
    };
    let mut child_indent: Option<usize> = None;
    for line in &lines[start + 1..] {
        let stripped = line.trim_start_matches([' ', '\t']);
        if stripped.is_empty() || stripped.starts_with('#') {
            continue;
        }
        if stripped.len() == line.len() {
            break; // back at column 0: block ended
        }
        let width = line.len() - stripped.len();
        match child_indent {
            None => child_indent = Some(width),
            Some(w) if width != w => continue,
            _ => {}
        }
        if is_template_cache_ttl_line(stripped) {
            return true;
        }
    }
    false
}

fn top_level_key(line: &str) -> Option<&str> {
    if line.starts_with([' ', '\t']) {
        return None; // indented lines are not top-level keys
    }
    let (key, _) = line.split_once(':')?;
    let key = key.trim().trim_matches(['"', '\'']);
    let mut chars = key.chars();
    match chars.next() {
        Some(c) if c.is_ascii_alphabetic() || c == '_' => {}
        _ => return None,
    }
    if !chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-') {
        return None;
    }
    Some(key)
}

fn is_template_cache_ttl_line(stripped: &str) -> bool {
    let Some(rest) = stripped.strip_prefix("cache_ttl:") else {
        return false;
    };
    let rest = rest.trim_start_matches([' ', '\t']);
    let rest = rest
        .strip_prefix('"')
        .or_else(|| rest.strip_prefix('\''))
        .unwrap_or(rest);
    let rest = match rest.strip_prefix("5m") {
        Some(r) => r,
        None => return false,
    };
    let rest = rest
        .strip_prefix('"')
        .or_else(|| rest.strip_prefix('\''))
        .unwrap_or(rest);
    let rest = rest.trim_start_matches([' ', '\t']);
    let Some(comment) = rest.strip_prefix('#') else {
        return false;
    };
    comment.trim_start_matches([' ', '\t'])
        == "use \"1h\" for long sessions with pauses between turns"
}

// ---- helpers -------------------------------------------------------------

/// JSON equality with Python number semantics (`24 == 24.0`).
fn json_eq(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => match (x.as_f64(), y.as_f64()) {
            (Some(p), Some(q)) => p == q,
            _ => x == y,
        },
        _ => a == b,
    }
}

fn is_number(v: &Value, expected: f64) -> bool {
    v.as_f64().is_some_and(|n| n == expected)
}

/// Mutable section map; creates `{}` when absent or non-mapping
/// (Python `_dict_at` callers that write back replace scalars).
fn section_mut<'a>(config: &'a mut Value, key: &str) -> &'a mut Map<String, Value> {
    let obj = config
        .as_object_mut()
        .expect("migration config is a mapping");
    let entry = obj.entry(key.to_string()).or_insert_with(|| json!({}));
    if !entry.is_object() {
        *entry = json!({});
    }
    entry
        .as_object_mut()
        .expect("section normalized to mapping")
}

fn section_get<'a>(config: &'a Value, key: &str) -> Option<&'a Map<String, Value>> {
    config.get(key).and_then(Value::as_object)
}

/// Rewrite `section.key` to `new` (`None` deletes) when it still equals
/// `old`; never clobbers a customized value. Returns whether it fired.
fn rewrite_stale(
    config: &mut Value,
    section: &str,
    key: &str,
    old: &Value,
    new: Option<Value>,
) -> bool {
    let Some(sec) = section_get(config, section) else {
        return false;
    };
    let Some(current) = sec.get(key) else {
        return false;
    };
    if !json_eq(current, old) {
        return false;
    }
    let sec = section_mut(config, section);
    match new {
        Some(v) => {
            sec.insert(key.to_string(), v);
        }
        None => {
            sec.remove(key);
        }
    }
    true
}

fn str_lower_trim(v: &Value) -> Option<String> {
    v.as_str().map(|s| s.trim().to_lowercase())
}

fn parse_boolish(v: &Value, default: bool) -> bool {
    match v {
        Value::Null => default,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => match s.trim().to_lowercase().as_str() {
            "true" | "1" | "yes" | "on" => true,
            "false" | "0" | "no" | "off" => false,
            _ => default,
        },
        _ => default,
    }
}

const LOCAL_WHISPER_MODELS: &[&str] = &[
    "tiny.en",
    "tiny",
    "base.en",
    "base",
    "small.en",
    "small",
    "medium.en",
    "medium",
    "large-v1",
    "large-v2",
    "large-v3",
    "large",
    "distil-large-v2",
    "distil-medium.en",
    "distil-small.en",
    "distil-large-v3",
    "distil-large-v3.5",
    "large-v3-turbo",
    "turbo",
];

const LEGACY_SANDBOX_IMAGES: &[&str] = &[
    "nikolaik/python-nodejs:python3.11-nodejs20",
    "nikolaik/python-nodejs:python3.14-nodejs22",
];

const NEUTRAL_PERSONALITY_NAMES: &[&str] = &["", "none", "default", "neutral"];

const LEGACY_RELAY_PLUGIN_KEYS: &[&str] = &["nemo_relay", "observability/nemo_relay"];

const RETIRED_TIRITH_KEYS: &[&str] = &[
    "tirith_enabled",
    "tirith_path",
    "tirith_timeout",
    "tirith_fail_open",
];

// ---- steps ---------------------------------------------------------------

type StepFn = fn(&mut Value, &MigrationOptions) -> Result<(), ConfigError>;

struct BuiltinStep {
    target: u32,
    options: MigrationOptions,
    run: StepFn,
}

impl ConfigMigration for BuiltinStep {
    fn source_version(&self) -> u32 {
        self.target - 1
    }
    fn target_version(&self) -> u32 {
        self.target
    }
    fn apply(&self, config: &mut Value) -> Result<(), ConfigError> {
        (self.run)(config, &self.options)
    }
}

/// The built-in v12..61 ladder subset (see module docs for coverage and
/// the deferred steps). `options` feeds the steps that need host facts
/// (v21 grandfathered plugins, v54 template proof).
pub fn default_migration_steps(options: &MigrationOptions) -> Vec<Box<dyn ConfigMigration>> {
    let mk = |target: u32, run: StepFn| -> Box<dyn ConfigMigration> {
        Box::new(BuiltinStep {
            target,
            options: options.clone(),
            run,
        })
    };
    vec![
        mk(12, step_to_12),
        mk(13, step_to_13_noop),
        mk(14, step_to_14),
        mk(16, step_to_16),
        mk(17, step_to_17),
        mk(21, step_to_21),
        mk(23, step_to_23),
        mk(25, step_to_25),
        mk(29, step_to_29),
        mk(31, step_to_31),
        mk(32, step_to_32),
        mk(33, step_to_33),
        mk(34, step_to_34),
        mk(35, step_to_35),
        mk(36, step_to_36),
        mk(37, step_to_37),
        mk(38, step_to_38),
        mk(39, step_to_39),
        mk(40, step_to_40),
        mk(41, step_noop),
        mk(42, step_to_42),
        mk(43, step_to_43),
        mk(44, step_to_44),
        mk(45, step_noop),
        mk(46, step_to_46),
        mk(47, step_to_47),
        mk(48, step_to_48),
        mk(49, step_to_49),
        mk(50, step_to_50),
        mk(51, step_to_51),
        mk(52, step_to_52),
        mk(53, step_to_53),
        mk(54, step_to_54),
        mk(55, step_noop),
        mk(56, step_to_56),
        mk(57, step_to_57),
        mk(58, step_to_58),
        mk(59, step_to_59),
        mk(60, step_to_60),
        mk(61, step_to_61),
    ]
}

/// Deferred-effect step (Python queues a local-file effect; the document
/// half is empty, so the stamp bump is the whole effect here).
fn step_noop(_config: &mut Value, _options: &MigrationOptions) -> Result<(), ConfigError> {
    Ok(())
}

/// v13 clears dead `LLM_MODEL`/`OPENAI_MODEL` from `.env` — an effect
/// with no document half; deferred (see module docs).
fn step_to_13_noop(config: &mut Value, options: &MigrationOptions) -> Result<(), ConfigError> {
    step_noop(config, options)
}

/// 11 → 12: `custom_providers` list → `providers` dict. Subset of
/// `_custom_provider_entry_to_provider_config`: `api` from
/// base_url/url/api, copied fields, `model`→`default_model`,
/// `api_mode`→`transport`; Python's entry normalization (coercions) is
/// not replicated. Entries without a URL are skipped; `custom_providers`
/// is dropped only when at least one entry migrated.
fn step_to_12(config: &mut Value, _options: &MigrationOptions) -> Result<(), ConfigError> {
    let Some(list) = config.get("custom_providers").and_then(Value::as_array) else {
        return Ok(());
    };
    if list.is_empty() {
        return Ok(());
    }
    let list = list.clone();
    let mut providers: Map<String, Value> = section_get(config, "providers")
        .cloned()
        .unwrap_or_default();
    let mut migrated = 0usize;
    for entry in &list {
        let Some(entry_map) = entry.as_object() else {
            continue;
        };
        let old_name = entry_map
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let old_url = ["base_url", "url", "api"]
            .iter()
            .find_map(|k| entry_map.get(*k).and_then(Value::as_str))
            .unwrap_or("")
            .to_string();
        if old_url.is_empty() {
            continue;
        }
        let mut key = old_name
            .trim()
            .to_lowercase()
            .replace(' ', "-")
            .replace(['(', ')'], "");
        while key.contains("--") {
            key = key.replace("--", "-");
        }
        key = key.trim_matches('-').to_string();
        if key.is_empty() {
            key = hostname_of(&old_url)
                .unwrap_or_else(|| format!("endpoint-{migrated}"))
                .replace('.', "-");
        }
        let base_key = key.clone();
        let mut suffix = migrated;
        while providers.contains_key(&key) {
            key = format!("{base_key}-{suffix}");
            suffix += 1;
        }
        let mut new_entry = Map::new();
        new_entry.insert("api".into(), json!(old_url));
        for field in [
            "name",
            "api_key",
            "key_env",
            "key_cmd",
            "models",
            "models_discovered",
            "context_length",
            "rate_limit_delay",
            "discover_models",
            "extra_body",
            "extra_headers",
            "session_affinity_header",
            "ssl_ca_cert",
            "ssl_verify",
            "catalog_provider",
        ] {
            if let Some(v) = entry_map.get(field) {
                new_entry.insert(field.to_string(), v.clone());
            }
        }
        if let Some(v) = entry_map.get("model") {
            new_entry.insert("default_model".into(), v.clone());
        }
        if let Some(v) = entry_map.get("api_mode") {
            new_entry.insert("transport".into(), v.clone());
        }
        if old_name.is_empty() {
            new_entry.remove("name");
        }
        if matches!(
            new_entry.get("api_key").and_then(Value::as_str),
            Some("no-key" | "no-key-required" | "")
        ) {
            new_entry.remove("api_key");
        }
        providers.insert(key, Value::Object(new_entry));
        migrated += 1;
    }
    if migrated > 0 {
        let obj = config.as_object_mut().expect("mapping");
        obj.insert("providers".into(), Value::Object(providers));
        obj.remove("custom_providers");
    }
    Ok(())
}

fn hostname_of(url: &str) -> Option<String> {
    let after_scheme = url.split("://").nth(1).unwrap_or(url);
    let host = after_scheme
        .split(['/', ':', '?', '#'])
        .next()
        .unwrap_or("")
        .trim()
        .trim_start_matches("www.");
    (!host.is_empty()).then(|| host.to_string())
}

/// 13 → 14: flat `stt.model` → `stt.<provider>.model`; an OpenAI-style
/// model name under the local provider is dropped (local defaults).
fn step_to_14(config: &mut Value, _options: &MigrationOptions) -> Result<(), ConfigError> {
    let Some(stt) = section_get(config, "stt").cloned() else {
        return Ok(());
    };
    let Some(legacy_model) = stt.get("model").cloned() else {
        return Ok(());
    };
    let provider = stt
        .get("provider")
        .and_then(Value::as_str)
        .unwrap_or("local")
        .to_string();
    let provider = if provider.is_empty() {
        "local".to_string()
    } else {
        provider
    };
    let target = if provider == "local" || provider == "local_command" {
        let is_whisper = legacy_model
            .as_str()
            .is_some_and(|m| LOCAL_WHISPER_MODELS.contains(&m));
        if is_whisper {
            Some("local".to_string())
        } else {
            None
        }
    } else {
        Some(provider)
    };
    let sec = section_mut(config, "stt");
    sec.remove("model");
    if let Some(target) = target {
        let already = sec
            .get(&target)
            .and_then(Value::as_object)
            .is_some_and(|m| m.contains_key("model"));
        if !already {
            let slot = sec.entry(target).or_insert_with(|| json!({}));
            if !slot.is_object() {
                *slot = json!({});
            }
            slot.as_object_mut()
                .expect("section normalized")
                .insert("model".into(), legacy_model);
        }
    }
    Ok(())
}

/// 15 → 16: `display.tool_progress_overrides` → `display.platforms.*.tool_progress`
/// (existing targets keep their value). Python leaves the legacy key in
/// place; faithful here.
fn step_to_16(config: &mut Value, _options: &MigrationOptions) -> Result<(), ConfigError> {
    let Some(overrides) = section_get(config, "display")
        .and_then(|d| d.get("tool_progress_overrides"))
        .and_then(Value::as_object)
        .cloned()
    else {
        return Ok(());
    };
    if overrides.is_empty() {
        return Ok(());
    }
    let display = section_mut(config, "display");
    let platforms = display
        .entry("platforms".to_string())
        .or_insert_with(|| json!({}));
    if !platforms.is_object() {
        *platforms = json!({});
    }
    let platforms = platforms.as_object_mut().expect("normalized");
    for (plat, mode) in overrides {
        let target = platforms.entry(plat).or_insert_with(|| json!({}));
        if !target.is_object() {
            *target = json!({});
        }
        let target = target.as_object_mut().expect("normalized");
        target.entry("tool_progress".to_string()).or_insert(mode);
    }
    Ok(())
}

/// 16 → 17: `compression.summary_*` → `auxiliary.compression.*`, without
/// overriding an explicit (non-"auto") aux value; empty/`auto` dropped.
fn step_to_17(config: &mut Value, _options: &MigrationOptions) -> Result<(), ConfigError> {
    if section_get(config, "compression").is_none() {
        return Ok(());
    }
    let mut legacy: Vec<(String, Value)> = Vec::new();
    {
        let comp = section_mut(config, "compression");
        for k in ["model", "provider", "base_url"] {
            if let Some(v) = comp.remove(&format!("summary_{k}")) {
                legacy.push((k.to_string(), v));
            }
        }
    }
    if legacy.is_empty() {
        return Ok(());
    }
    for (k, raw) in legacy {
        let val = match &raw {
            Value::String(s) => s.trim().to_string(),
            Value::Null => String::new(),
            other => other.to_string(),
        };
        if val.is_empty() || (k == "provider" && val == "auto") {
            continue;
        }
        let aux = section_mut(config, "auxiliary");
        let comp = aux
            .entry("compression".to_string())
            .or_insert_with(|| json!({}));
        if !comp.is_object() {
            *comp = json!({});
        }
        let comp = comp.as_object_mut().expect("normalized");
        let cur = comp.get(&k);
        let cur_empty = cur.is_none_or(|v| v.is_null() || v.as_str().is_some_and(|s| s.is_empty()));
        let cur_auto =
            k == "provider" && cur.is_some_and(|v| str_lower_trim(v).as_deref() == Some("auto"));
        if cur_empty || cur_auto {
            comp.insert(k, json!(val));
        }
    }
    Ok(())
}

/// 20 → 21: `plugins.enabled` opt-in; grandfather installed user plugins
/// (injected list) minus `plugins.disabled`. No-op when `enabled` present.
fn step_to_21(config: &mut Value, options: &MigrationOptions) -> Result<(), ConfigError> {
    if section_get(config, "plugins").is_some_and(|p| p.contains_key("enabled")) {
        return Ok(());
    }
    let disabled: Vec<String> = section_get(config, "plugins")
        .and_then(|p| p.get("disabled"))
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    let enabled: Vec<Value> = options
        .grandfathered_plugins
        .iter()
        .filter(|name| !disabled.iter().any(|d| d == *name))
        .map(|name| json!(name))
        .collect();
    section_mut(config, "plugins").insert("enabled".into(), Value::Array(enabled));
    Ok(())
}

/// 22 → 23: seed missing `curator` defaults (current-defaults subset;
/// `auxiliary.curator` seeding and the `logs/curator` mkdir effect are
/// deferred). The seeded stale/archive values are today's defaults, so
/// the later v44 stale rewrites no-op on them — same end state.
fn step_to_23(config: &mut Value, _options: &MigrationOptions) -> Result<(), ConfigError> {
    let defaults = json!({
        "enabled": true,
        "interval_hours": 168,
        "min_idle_hours": 2,
        "stale_after_days": 14,
        "archive_after_days": 30,
        "consolidate": false,
        "prune_builtins": false,
        "archive_ttl_days": 0,
        "backup": {"enabled": true, "keep": 2},
    });
    let sec = section_mut(config, "curator");
    for (k, v) in defaults.as_object().expect("static defaults") {
        sec.entry(k.clone()).or_insert_with(|| v.clone());
    }
    Ok(())
}

/// 24 → 25: `model_catalog.ttl_hours` stale 24 → 1.
fn step_to_25(config: &mut Value, _options: &MigrationOptions) -> Result<(), ConfigError> {
    rewrite_stale(
        config,
        "model_catalog",
        "ttl_hours",
        &json!(24),
        Some(json!(1)),
    );
    Ok(())
}

/// 28 → 29: `memory`/`skills` `write_mode` → boolean `write_approval`
/// (only `"approve"` gates).
fn step_to_29(config: &mut Value, _options: &MigrationOptions) -> Result<(), ConfigError> {
    for subsystem in ["memory", "skills"] {
        let Some(sec) = section_get(config, subsystem).cloned() else {
            continue;
        };
        let Some(old) = sec.get("write_mode").cloned() else {
            continue;
        };
        let approve = matches!(str_lower_trim(&old).as_deref(), Some("approve"));
        let sec = section_mut(config, subsystem);
        sec.remove("write_mode");
        sec.insert("write_approval".into(), json!(approve));
    }
    Ok(())
}

/// 30 → 31: `agent.verify_on_stop` missing/`"auto"` → false (creates the
/// section, per Python `create_section=True`).
fn step_to_31(config: &mut Value, _options: &MigrationOptions) -> Result<(), ConfigError> {
    let due = match section_get(config, "agent").and_then(|a| a.get("verify_on_stop")) {
        None => true,
        Some(v) => v.is_null() || str_lower_trim(v).as_deref() == Some("auto"),
    };
    if due {
        section_mut(config, "agent").insert("verify_on_stop".into(), json!(false));
    }
    Ok(())
}

/// 31 → 32: literal `agent.verify_on_stop: true` (the baked-in default)
/// → false.
fn step_to_32(config: &mut Value, _options: &MigrationOptions) -> Result<(), ConfigError> {
    rewrite_stale(
        config,
        "agent",
        "verify_on_stop",
        &json!(true),
        Some(json!(false)),
    );
    Ok(())
}

/// 32 → 33: fold `delegation.max_async_children` into
/// `max_concurrent_children` (max, when > 3), then drop it.
fn step_to_33(config: &mut Value, _options: &MigrationOptions) -> Result<(), ConfigError> {
    let Some(deleg) = section_get(config, "delegation").cloned() else {
        return Ok(());
    };
    let Some(old_async) = deleg.get("max_async_children").cloned() else {
        return Ok(());
    };
    let old_i = old_async.as_i64();
    let sec = section_mut(config, "delegation");
    sec.remove("max_async_children");
    if let Some(old_i) = old_i.filter(|v| *v > 3) {
        let cur = sec
            .get("max_concurrent_children")
            .and_then(Value::as_i64)
            .unwrap_or(3);
        if old_i > cur {
            sec.insert("max_concurrent_children".into(), json!(old_i));
        }
    }
    Ok(())
}

/// 33 → 34: one-time personality reset — `display.personality` → `""`
/// when it names a real personality. The `agent.system_prompt` scrub
/// needs the rendered-personality registry and is deferred.
fn step_to_34(config: &mut Value, _options: &MigrationOptions) -> Result<(), ConfigError> {
    let Some(old) = section_get(config, "display")
        .and_then(|d| d.get("personality"))
        .cloned()
    else {
        return Ok(());
    };
    let normalized = match &old {
        Value::String(s) => s.trim().to_lowercase(),
        Value::Null => String::new(),
        other => other.to_string(),
    };
    if !NEUTRAL_PERSONALITY_NAMES.contains(&normalized.as_str()) {
        section_mut(config, "display").insert("personality".into(), json!(""));
    }
    Ok(())
}

/// 34 → 35: `display.background_process_notifications: "all"` → `"concise"`.
fn step_to_35(config: &mut Value, _options: &MigrationOptions) -> Result<(), ConfigError> {
    let due = section_get(config, "display")
        .and_then(|d| d.get("background_process_notifications"))
        .is_some_and(|v| str_lower_trim(v).as_deref() == Some("all"));
    if due {
        section_mut(config, "display")
            .insert("background_process_notifications".into(), json!("concise"));
    }
    Ok(())
}

/// 35 → 36: `delegation.max_iterations` stale 50 → 250.
fn step_to_36(config: &mut Value, _options: &MigrationOptions) -> Result<(), ConfigError> {
    rewrite_stale(
        config,
        "delegation",
        "max_iterations",
        &json!(50),
        Some(json!(250)),
    );
    Ok(())
}

/// 36 → 37: `delegation.max_concurrent_children` stale 3 → 10.
fn step_to_37(config: &mut Value, _options: &MigrationOptions) -> Result<(), ConfigError> {
    rewrite_stale(
        config,
        "delegation",
        "max_concurrent_children",
        &json!(3),
        Some(json!(10)),
    );
    Ok(())
}

/// 37 → 38: drop legacy Relay plugin identities from `plugins.enabled`.
fn step_to_38(config: &mut Value, _options: &MigrationOptions) -> Result<(), ConfigError> {
    let Some(enabled) = section_get(config, "plugins")
        .and_then(|p| p.get("enabled"))
        .and_then(Value::as_array)
        .cloned()
    else {
        return Ok(());
    };
    let kept: Vec<Value> = enabled
        .into_iter()
        .filter(|v| {
            !v.as_str()
                .is_some_and(|s| LEGACY_RELAY_PLUGIN_KEYS.contains(&s))
        })
        .collect();
    section_mut(config, "plugins").insert("enabled".into(), Value::Array(kept));
    Ok(())
}

/// 38 → 39: strip retired `bfl` from saved toolset lists.
fn step_to_39(config: &mut Value, _options: &MigrationOptions) -> Result<(), ConfigError> {
    for section in ["platform_toolsets", "known_builtin_toolsets"] {
        let Some(map) = section_get(config, section).cloned() else {
            continue;
        };
        let mut changed = false;
        let mut new_map = Map::new();
        for (platform, toolsets) in map {
            match toolsets.as_array() {
                Some(list) if list.iter().any(|v| v.as_str() == Some("bfl")) => {
                    changed = true;
                    let kept: Vec<Value> = list
                        .iter()
                        .filter(|v| v.as_str() != Some("bfl"))
                        .cloned()
                        .collect();
                    new_map.insert(platform, Value::Array(kept));
                }
                _ => {
                    new_map.insert(platform, toolsets);
                }
            }
        }
        if changed {
            config
                .as_object_mut()
                .expect("mapping")
                .insert(section.into(), Value::Object(new_map));
        }
    }
    Ok(())
}

/// 39 → 40: `model_catalog.ttl_hours` stale 1 dropped (minutes key wins),
/// only when `ttl_minutes` is absent.
fn step_to_40(config: &mut Value, _options: &MigrationOptions) -> Result<(), ConfigError> {
    let guard =
        section_get(config, "model_catalog").is_some_and(|m| !m.contains_key("ttl_minutes"));
    if guard {
        rewrite_stale(config, "model_catalog", "ttl_hours", &json!(1), None);
    }
    Ok(())
}

/// 41 → 42: drop `cron.model_drift_guard` when present and non-null.
fn step_to_42(config: &mut Value, _options: &MigrationOptions) -> Result<(), ConfigError> {
    let due = section_get(config, "cron")
        .and_then(|c| c.get("model_drift_guard"))
        .is_some_and(|v| !v.is_null());
    if due {
        section_mut(config, "cron").remove("model_drift_guard");
    }
    Ok(())
}

/// 42 → 43: drop `gateway.multiplex_profile_allowlist`.
fn step_to_43(config: &mut Value, _options: &MigrationOptions) -> Result<(), ConfigError> {
    if section_get(config, "gateway").is_some_and(|g| g.contains_key("multiplex_profile_allowlist"))
    {
        section_mut(config, "gateway").remove("multiplex_profile_allowlist");
    }
    Ok(())
}

/// 43 → 44: curator stale rewrites (30→14 days, 90→30 days), one pass.
fn step_to_44(config: &mut Value, _options: &MigrationOptions) -> Result<(), ConfigError> {
    rewrite_stale(
        config,
        "curator",
        "stale_after_days",
        &json!(30),
        Some(json!(14)),
    );
    rewrite_stale(
        config,
        "curator",
        "archive_after_days",
        &json!(90),
        Some(json!(30)),
    );
    Ok(())
}

/// 45 → 46: MCP `disabled: true` → `enabled: false`, dropping `disabled`.
/// Falsy `disabled` rows are inert and untouched (Python parity).
fn step_to_46(config: &mut Value, _options: &MigrationOptions) -> Result<(), ConfigError> {
    let Some(servers) = section_get(config, "mcp_servers").cloned() else {
        return Ok(());
    };
    let sec = section_mut(config, "mcp_servers");
    for (name, entry) in servers {
        let Some(entry_map) = entry.as_object() else {
            continue;
        };
        let Some(disabled) = entry_map.get("disabled") else {
            continue;
        };
        if !parse_boolish(disabled, false) {
            continue;
        }
        if let Some(slot) = sec.get_mut(&name).and_then(Value::as_object_mut) {
            slot.remove("disabled");
            slot.insert("enabled".into(), json!(false));
        }
    }
    Ok(())
}

/// 46 → 47: drop `compression.threshold_tokens: 256000` (old default).
fn step_to_47(config: &mut Value, _options: &MigrationOptions) -> Result<(), ConfigError> {
    let due = section_get(config, "compression")
        .and_then(|c| c.get("threshold_tokens"))
        .is_some_and(|v| is_number(v, 256_000.0));
    if due {
        section_mut(config, "compression").remove("threshold_tokens");
    }
    Ok(())
}

/// 47 → 48: drop legacy-default sandbox images (keys follow new default).
fn step_to_48(config: &mut Value, _options: &MigrationOptions) -> Result<(), ConfigError> {
    for legacy in LEGACY_SANDBOX_IMAGES {
        for key in ["docker_image", "modal_image", "daytona_image"] {
            rewrite_stale(config, "terminal", key, &json!(legacy), None);
        }
        rewrite_stale(
            config,
            "terminal",
            "singularity_image",
            &json!(format!("docker://{legacy}")),
            None,
        );
    }
    Ok(())
}

/// 48 → 49 (document half): drop seeded `terminal.vercel_runtime: node24`.
/// Python also queues the `.env` mirror clearing as an effect — deferred.
fn step_to_49(config: &mut Value, _options: &MigrationOptions) -> Result<(), ConfigError> {
    rewrite_stale(config, "terminal", "vercel_runtime", &json!("node24"), None);
    Ok(())
}

/// 49 → 50: drop retired `security.tirith_*` keys.
fn step_to_50(config: &mut Value, _options: &MigrationOptions) -> Result<(), ConfigError> {
    if section_get(config, "security").is_none() {
        return Ok(());
    }
    let sec = section_mut(config, "security");
    for key in RETIRED_TIRITH_KEYS {
        sec.remove(*key);
    }
    Ok(())
}

/// 50 → 51: drop `cron.bot_chat_delivery_timeout_seconds`.
fn step_to_51(config: &mut Value, _options: &MigrationOptions) -> Result<(), ConfigError> {
    if section_get(config, "cron")
        .is_some_and(|c| c.contains_key("bot_chat_delivery_timeout_seconds"))
    {
        section_mut(config, "cron").remove("bot_chat_delivery_timeout_seconds");
    }
    Ok(())
}

/// 51 → 52 (document half): drop `browser.backend` and
/// `browser.extension_control`. The AGENT_BROWSER_* `.env` move and the
/// left-core camofox recording are effects — deferred.
fn step_to_52(config: &mut Value, _options: &MigrationOptions) -> Result<(), ConfigError> {
    if section_get(config, "browser").is_none() {
        return Ok(());
    }
    let sec = section_mut(config, "browser");
    sec.remove("backend");
    sec.remove("extension_control");
    Ok(())
}

/// 52 → 53: `agent.clarify_timeout` stale 3600 → 90.
fn step_to_53(config: &mut Value, _options: &MigrationOptions) -> Result<(), ConfigError> {
    rewrite_stale(
        config,
        "agent",
        "clarify_timeout",
        &json!(3600),
        Some(json!(90)),
    );
    Ok(())
}

/// 53 → 54: drop template-seeded `prompt_caching.cache_ttl: "5m"` — only
/// with the file-byte proof ([`MigrationOptions::template_seeded_cache_ttl`]);
/// a bare `"5m"` may be a user pin and is kept.
fn step_to_54(config: &mut Value, options: &MigrationOptions) -> Result<(), ConfigError> {
    if !options.template_seeded_cache_ttl {
        return Ok(());
    }
    rewrite_stale(config, "prompt_caching", "cache_ttl", &json!("5m"), None);
    Ok(())
}

/// 55 → 56: retired MoA Codex advisor `gpt-5.5` → `gpt-6.1-sol` in
/// `moa.presets.*.reference_models` (list/mapping shapes) and the legacy
/// flat `moa.reference_models`. JSON-string shapes are deferred.
fn step_to_56(config: &mut Value, _options: &MigrationOptions) -> Result<(), ConfigError> {
    fn fix_refs(preset: &mut Map<String, Value>) {
        let Some(refs) = preset.get_mut("reference_models") else {
            return;
        };
        let slots: Vec<&mut Value> = match refs {
            Value::Array(items) => items.iter_mut().collect(),
            Value::Object(_) => vec![refs],
            _ => return,
        };
        for slot in slots {
            let Some(slot_map) = slot.as_object_mut() else {
                continue;
            };
            let provider = slot_map
                .get("provider")
                .and_then(Value::as_str)
                .unwrap_or("");
            let model = slot_map.get("model").and_then(Value::as_str).unwrap_or("");
            if provider == "openai-codex" && model == "gpt-5.5" {
                slot_map.insert("model".into(), json!("gpt-6.1-sol"));
            }
        }
    }
    let Some(moa) = section_get(config, "moa").cloned() else {
        return Ok(());
    };
    let sec = section_mut(config, "moa");
    if let Some(presets) = sec.get_mut("presets").and_then(Value::as_object_mut) {
        for preset in presets.values_mut() {
            if let Some(preset_map) = preset.as_object_mut() {
                fix_refs(preset_map);
            }
        }
    }
    if moa.contains_key("reference_models") {
        fix_refs(sec);
    }
    Ok(())
}

/// 56 → 57: drop stale `delegation.max_iterations: 250` (now unlimited).
fn step_to_57(config: &mut Value, _options: &MigrationOptions) -> Result<(), ConfigError> {
    let due = section_get(config, "delegation")
        .and_then(|d| d.get("max_iterations"))
        .is_some_and(|v| is_number(v, 250.0));
    if due {
        section_mut(config, "delegation").remove("max_iterations");
    }
    Ok(())
}

/// 57 → 58: existing homes without a chosen engine keep chained voice.
/// Fresh installs get auto from defaults; migration must never start metered
/// speech-to-speech merely because an already configured key becomes eligible.
fn step_to_58(config: &mut Value, _options: &MigrationOptions) -> Result<(), ConfigError> {
    let selected = match section_get(config, "voice").and_then(|voice| voice.get("voice_chat_mode"))
    {
        None | Some(Value::Null) => false,
        Some(Value::String(mode)) => !mode.trim().is_empty(),
        Some(Value::Bool(value)) => *value,
        Some(Value::Number(value)) => value.as_f64().is_some_and(|value| value != 0.0),
        Some(Value::Array(value)) => !value.is_empty(),
        Some(Value::Object(value)) => !value.is_empty(),
    };
    if !selected {
        section_mut(config, "voice").insert("voice_chat_mode".into(), json!("chained"));
    }
    Ok(())
}

/// Drop only the exact stale model in an existing nested map. Missing/scalar
/// sections are untouched, and sibling auth, voice and persona settings survive.
fn remove_saved_live_default(config: &mut Value, expected: &str) {
    let Some(live) = config
        .get_mut("voice")
        .and_then(Value::as_object_mut)
        .and_then(|voice| voice.get_mut("gpt_live"))
        .and_then(Value::as_object_mut)
    else {
        return;
    };
    if live.get("model").and_then(Value::as_str) == Some(expected) {
        live.remove("model");
    }
}

/// 58 → 59: deprecated GPT-Live default becomes per-credential selection.
fn step_to_59(config: &mut Value, _options: &MigrationOptions) -> Result<(), ConfigError> {
    remove_saved_live_default(config, "gpt-live-1");
    Ok(())
}

/// 59 → 60: old automatic LSP defaults become opt-in with manual downloads.
fn step_to_60(config: &mut Value, _options: &MigrationOptions) -> Result<(), ConfigError> {
    // Python's True == 1 comparison includes numeric representations of the
    // previous true default; strings such as "true" remain user-owned values.
    let enabled = section_get(config, "lsp")
        .and_then(|lsp| lsp.get("enabled"))
        .is_some_and(|value| value == &Value::Bool(true) || is_number(value, 1.0));
    if enabled {
        section_mut(config, "lsp").insert("enabled".into(), json!(false));
    }
    rewrite_stale(
        config,
        "lsp",
        "install_strategy",
        &json!("auto"),
        Some(json!("manual")),
    );
    Ok(())
}

/// 60 → 61: saved full-config GPT-Live 1.1 default follows its credential.
fn step_to_61(config: &mut Value, _options: &MigrationOptions) -> Result<(), ConfigError> {
    remove_saved_live_default(config, "gpt-live-1.1");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn run(doc: Value) -> MigrationReport {
        let steps = default_migration_steps(&MigrationOptions::default());
        run_migrations(&doc, &steps, &MigrationOptions::default()).unwrap()
    }

    #[test]
    fn stale_chain_from_v15_to_current() {
        let doc = json!({
            "_config_version": 15,
            "compression": {"summary_model": "m1", "summary_provider": "auto", "summary_base_url": "https://x"},
            "display": {"tool_progress_overrides": {"cli": "brief"}, "background_process_notifications": "ALL"},
            "memory": {"write_mode": "Approve"},
            "delegation": {"max_async_children": 7, "max_iterations": 50},
            "security": {"tirith_enabled": true, "keep": 1},
            "terminal": {"docker_image": "nikolaik/python-nodejs:python3.11-nodejs20", "modal_image": "custom:1"},
            "curator": {"stale_after_days": 30, "archive_after_days": 90},
            "agent": {"clarify_timeout": 3600},
        });
        let report = run(doc);
        let out = &report.document;
        assert_eq!(report.to_version, 61);
        assert_eq!(out["_config_version"], json!(61));
        // v17 move; auto provider dropped
        assert_eq!(out["auxiliary"]["compression"]["model"], json!("m1"));
        assert_eq!(
            out["auxiliary"]["compression"]["base_url"],
            json!("https://x")
        );
        assert!(out["auxiliary"]["compression"].get("provider").is_none());
        assert!(out["compression"].get("summary_model").is_none());
        // v16 + v35
        assert_eq!(
            out["display"]["platforms"]["cli"]["tool_progress"],
            json!("brief")
        );
        assert_eq!(
            out["display"]["background_process_notifications"],
            json!("concise")
        );
        // v29
        assert_eq!(out["memory"]["write_approval"], json!(true));
        assert!(out["memory"].get("write_mode").is_none());
        // v33 fold, v36 raise then v57 drop
        assert_eq!(out["delegation"]["max_concurrent_children"], json!(7)); // v33 fold; v37 only rewrites literal 3
        assert!(out["delegation"].get("max_iterations").is_none());
        assert!(out["delegation"].get("max_async_children").is_none());
        // v31 created verify_on_stop=false
        assert_eq!(out["agent"]["verify_on_stop"], json!(false));
        assert_eq!(out["agent"]["clarify_timeout"], json!(90));
        // v44, v48, v50
        assert_eq!(out["curator"]["stale_after_days"], json!(14));
        assert_eq!(out["curator"]["archive_after_days"], json!(30));
        assert!(out["terminal"].get("docker_image").is_none());
        assert_eq!(out["terminal"]["modal_image"], json!("custom:1"));
        assert!(out["security"].get("tirith_enabled").is_none());
        assert_eq!(out["security"]["keep"], json!(1));
        // v21 created plugins.enabled (no installed plugins injected)
        assert_eq!(out["plugins"]["enabled"], json!([]));
    }

    #[test]
    fn future_version_errors_and_input_untouched_by_runner() {
        let doc = json!({"_config_version": 62, "a": 1});
        let steps = default_migration_steps(&MigrationOptions::default());
        let err = run_migrations(&doc, &steps, &MigrationOptions::default()).unwrap_err();
        assert!(matches!(
            err,
            ConfigError::UnsupportedVersion { found: 62, .. }
        ));
        assert_eq!(doc["a"], json!(1));
    }

    #[test]
    fn unversioned_runs_only_legacy_steps() {
        let doc = json!({
            "security": {"tirith_path": "/x"},
            "agent": {"clarify_timeout": 3600},
        });
        let report = run(doc);
        assert_eq!(report.to_version, 61);
        assert!(report.document["security"].get("tirith_path").is_none());
        assert_eq!(report.document["agent"]["clarify_timeout"], json!(3600));
    }

    #[test]
    fn stamp_independent_steps_run_at_current() {
        let doc = json!({
            "_config_version": 61,
            "mcp_servers": {"bad": {"disabled": true, "command": "x"}},
        });
        let report = run(doc);
        assert_eq!(
            report.document["mcp_servers"]["bad"]["enabled"],
            json!(false)
        );
        assert!(
            report.document["mcp_servers"]["bad"]
                .get("disabled")
                .is_none()
        );
        assert!(report.applied_steps.contains(&46));
    }

    struct FailStep(u32);
    impl ConfigMigration for FailStep {
        fn source_version(&self) -> u32 {
            self.0 - 1
        }
        fn target_version(&self) -> u32 {
            self.0
        }
        fn apply(&self, _config: &mut Value) -> Result<(), ConfigError> {
            Err(ConfigError::InvalidShape {
                message: "boom".into(),
            })
        }
    }

    struct EffectThenFailSteps;
    impl ConfigMigration for EffectThenFailSteps {
        fn source_version(&self) -> u32 {
            30
        }
        fn target_version(&self) -> u32 {
            31
        }
        fn apply(&self, config: &mut Value) -> Result<(), ConfigError> {
            config
                .as_object_mut()
                .expect("mapping")
                .insert("touched".into(), json!(true));
            Ok(())
        }
        fn apply_with_effects(
            &self,
            config: &mut Value,
            effects: &mut Vec<MigrationEffect>,
        ) -> Result<(), ConfigError> {
            self.apply(config)?;
            effects.push(Box::new(|| {
                std::fs::write(
                    std::env::temp_dir().join("hermes-effect-marker-should-not-exist"),
                    "x",
                )
                .map_err(|e| e.to_string())?;
                Ok(())
            }));
            Ok(())
        }
    }

    #[test]
    fn file_migration_failure_leaves_file_untouched() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("config.yaml");
        let original = "_config_version: 30\nagent:\n  clarify_timeout: 3600\n";
        std::fs::write(&path, original).unwrap();
        let steps: Vec<Box<dyn ConfigMigration>> = vec![Box::new(FailStep(31))];
        let err = migrate_config_file_with_steps(&path, &steps).unwrap_err();
        assert!(matches!(
            err,
            ConfigError::MigrationFailed { version: 31, .. }
        ));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), original);
        assert!(!dir.path().join("config.yaml.bak-v30").exists());
    }

    #[test]
    fn file_migration_effects_do_not_run_when_a_later_step_fails() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("config.yaml");
        let original = "_config_version: 30\n";
        std::fs::write(&path, original).unwrap();
        let marker = std::env::temp_dir().join("hermes-effect-marker-should-not-exist");
        let _ = std::fs::remove_file(&marker);
        let steps: Vec<Box<dyn ConfigMigration>> =
            vec![Box::new(EffectThenFailSteps), Box::new(FailStep(32))];
        let err = migrate_config_file_with_steps(&path, &steps).unwrap_err();
        assert!(matches!(err, ConfigError::MigrationFailed { .. }));
        assert!(!marker.exists(), "effect ran despite later failure");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), original);
    }

    /// Succeeding step whose effect records whether the backup
    /// already existed (with the original bytes) when it ran.
    struct EffectObservesBackupStep {
        observed: std::sync::Arc<std::sync::Mutex<Option<bool>>>,
        backup_path: PathBuf,
        expected_original: String,
    }

    impl ConfigMigration for EffectObservesBackupStep {
        fn source_version(&self) -> u32 {
            30
        }
        fn target_version(&self) -> u32 {
            31
        }
        fn apply(&self, config: &mut Value) -> Result<(), ConfigError> {
            config
                .as_object_mut()
                .expect("mapping")
                .insert("touched".into(), json!(true));
            Ok(())
        }
        fn apply_with_effects(
            &self,
            config: &mut Value,
            effects: &mut Vec<MigrationEffect>,
        ) -> Result<(), ConfigError> {
            self.apply(config)?;
            let observed = self.observed.clone();
            let backup_path = self.backup_path.clone();
            let expected = self.expected_original.clone();
            effects.push(Box::new(move || {
                let seen = std::fs::read_to_string(&backup_path)
                    .map(|text| text == expected)
                    .unwrap_or(false);
                *observed.lock().expect("observed lock") = Some(seen);
                Ok(())
            }));
            Ok(())
        }
    }

    #[test]
    fn file_migration_backs_up_before_effects_run() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("config.yaml");
        let original = "_config_version: 30\nkeep: 1\n";
        std::fs::write(&path, original).unwrap();
        let observed = std::sync::Arc::new(std::sync::Mutex::new(None));
        let steps: Vec<Box<dyn ConfigMigration>> = vec![Box::new(EffectObservesBackupStep {
            observed: observed.clone(),
            backup_path: dir.path().join("config.yaml.bak-v30"),
            expected_original: original.to_owned(),
        })];
        let outcome = migrate_config_file_with_steps(&path, &steps).unwrap();
        assert!(outcome.wrote);
        assert_eq!(
            *observed.lock().unwrap(),
            Some(true),
            "backup with original bytes must exist before effects run"
        );
        let doc =
            hermes_yaml::parse_yaml_to_value(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(doc["touched"], json!(true));
        assert_eq!(doc["keep"], json!(1));
    }

    #[test]
    fn migration_does_not_replace_existing_backup() {
        // D1 RED: a prior backup at the base name survives byte-identical;
        // the new backup lands on the first free numeric suffix, private.
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("config.yaml");
        let original = "_config_version: 30\nkeep: 1\n";
        std::fs::write(&path, original).unwrap();
        let base_backup = dir.path().join("config.yaml.bak-v30");
        std::fs::write(&base_backup, "prior backup bytes\n").unwrap();
        let outcome = migrate_config_file(&path).unwrap();
        assert!(outcome.wrote, "v30 fixture must migrate and write");
        assert_eq!(
            std::fs::read(&base_backup).unwrap(),
            b"prior backup bytes\n",
            "seeded backup must survive byte-identical"
        );
        let backup_path = outcome.backup_path.clone().expect("backup recorded");
        assert_ne!(
            backup_path, base_backup,
            "must not reuse the occupied base name"
        );
        assert_eq!(
            std::fs::read(&backup_path).unwrap(),
            original.as_bytes(),
            "new backup must hold the exact original bytes"
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = std::fs::metadata(&backup_path)
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600, "backup must be private");
        }
    }

    #[test]
    fn file_migration_refuses_while_write_lock_held() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("config.yaml");
        let original = "_config_version: 30\n";
        std::fs::write(&path, original).unwrap();
        let _held = crate::ConfigWriteLock::acquire(dir.path()).expect("hold lock");
        let err = migrate_config_file_with_steps(&path, &[]).unwrap_err();
        let text = err.to_string();
        assert!(text.contains("locked by another writer"), "{text}");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), original);
        drop(_held);
        // After release the same call proceeds (no steps due: no-op).
        let outcome = migrate_config_file_with_steps(&path, &[]).unwrap();
        assert!(!outcome.wrote);
    }

    #[test]
    fn file_migration_missing_file_creates_nothing() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("config.yaml");
        let outcome = migrate_config_file(&path).unwrap();
        assert!(!outcome.wrote);
        assert_eq!(outcome.to_version, CURRENT_CONFIG_VERSION);
        let entries: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(|e| e.ok())
            .collect();
        assert!(
            entries.is_empty(),
            "missing-file no-op created: {entries:?}"
        );
    }

    #[test]
    fn file_migration_recovers_before_loading_or_backing_up_config() {
        let dir = tempfile::TempDir::new().unwrap();
        let home = dir.path();
        let path = home.join("config.yaml");
        let prior = "_config_version: 49\nsecurity:\n  tirith_enabled: true\n  keep: 1\n";
        std::fs::write(&path, "_config_version: 9999\n").unwrap();
        std::fs::write(home.join("config.yaml.hermes-bak"), prior).unwrap();
        std::fs::write(home.join(".env"), b"UNCOMMITTED=yes\n").unwrap();
        std::fs::write(
            home.join("aux-pair-generation.json"),
            r#"{"generation":"fixture","env_existed":false,"config_existed":true,"state":"prepared"}"#,
        )
        .unwrap();

        let outcome = migrate_config_file(&path).expect("migrate the recovered config");
        assert!(outcome.wrote);
        assert_eq!(outcome.from_version, 49);
        assert_eq!(outcome.to_version, CURRENT_CONFIG_VERSION);
        assert_eq!(
            std::fs::read_to_string(outcome.backup_path.unwrap()).unwrap(),
            prior
        );
        assert!(!home.join(".env").exists());
        assert!(!ConfigWriteLock::recovery_pending(home).unwrap());
    }

    #[test]
    fn file_migration_with_steps_recovers_even_if_config_is_missing() {
        let dir = tempfile::TempDir::new().unwrap();
        let home = dir.path();
        let path = home.join("config.yaml");
        let prior = "_config_version: 30\n";
        std::fs::write(home.join("config.yaml.hermes-bak"), prior).unwrap();
        std::fs::write(
            home.join("aux-pair-generation.json"),
            r#"{"generation":"fixture","env_existed":false,"config_existed":true,"state":"prepared"}"#,
        )
        .unwrap();

        let outcome = migrate_config_file_with_steps(&path, &[]).expect("recover missing config");
        assert!(!outcome.wrote);
        assert_eq!(outcome.from_version, 30);
        assert_eq!(std::fs::read_to_string(path).unwrap(), prior);
        assert!(!ConfigWriteLock::recovery_pending(home).unwrap());
    }

    #[test]
    fn file_migration_commits_once_with_backup() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("config.yaml");
        let original = "_config_version: 49\nsecurity:\n  tirith_enabled: true\n  keep: 1\n";
        std::fs::write(&path, original).unwrap();
        let outcome = migrate_config_file(&path).unwrap();
        assert!(outcome.wrote);
        assert_eq!(outcome.from_version, 49);
        assert_eq!(outcome.to_version, 61);
        let backup = dir.path().join("config.yaml.bak-v49");
        assert_eq!(outcome.backup_path.as_deref(), Some(backup.as_path()));
        assert_eq!(std::fs::read_to_string(&backup).unwrap(), original);
        let doc =
            hermes_yaml::parse_yaml_to_value(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(doc["_config_version"], json!(61));
        assert!(doc["security"].get("tirith_enabled").is_none());
        assert_eq!(doc["security"]["keep"], json!(1));
        // Second pass is a no-op write.
        let again = migrate_config_file(&path).unwrap();
        assert!(!again.wrote);
    }

    #[test]
    fn file_migration_future_version_never_writes() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("config.yaml");
        let original = "_config_version: 99\na: 1\n";
        std::fs::write(&path, original).unwrap();
        let err = migrate_config_file(&path).unwrap_err();
        assert!(matches!(
            err,
            ConfigError::UnsupportedVersion { found: 99, .. }
        ));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), original);
    }

    #[test]
    fn template_seeded_cache_ttl_proof() {
        let seeded = "prompt_caching:\n  cache_ttl: \"5m\" # use \"1h\" for long sessions with pauses between turns\n";
        assert!(template_seeded_cache_ttl(seeded));
        let bare = "prompt_caching:\n  cache_ttl: \"5m\"\n";
        assert!(!template_seeded_cache_ttl(bare));
        let other_section = "agent:\n  cache_ttl: \"5m\" # use \"1h\" for long sessions with pauses between turns\n";
        assert!(!template_seeded_cache_ttl(other_section));
    }

    #[test]
    fn unversioned_custom_providers_migrates_v12() {
        let doc = json!({
            "custom_providers": [
                {"name": "My API", "base_url": "https://api.example.com", "model": "m", "api_key": "no-key"}
            ],
        });
        let report = run(doc);
        assert!(report.document.get("custom_providers").is_none());
        assert_eq!(
            report.document["providers"]["my-api"]["api"],
            json!("https://api.example.com")
        );
        assert_eq!(
            report.document["providers"]["my-api"]["default_model"],
            json!("m")
        );
        assert!(
            report.document["providers"]["my-api"]
                .get("api_key")
                .is_none()
        );
    }
}
