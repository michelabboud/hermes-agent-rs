//! Administrator-managed scope (plan 09 E1): read-only policy layers an
//! administrator ships beside the user profile.
//!
//! [`ManagedScope::load`] reads `<dir>/config.yaml` (YAML mapping) and
//! `<dir>/.env` (dotenv layer) independently. A missing file is an empty
//! layer in either mode; an unreadable or invalid file is an empty layer
//! in lenient mode and an error in strict mode. Diagnostics name the
//! source path only — never file bytes.
//!
//! [`ManagedScope::apply`] deep-merges the managed config over a supplied
//! effective user config. Managed `${VAR}` refs expand against the
//! provided process lookup alone (a user value can never shadow a managed
//! literal), a bare managed root `model` string promotes to
//! `model.default`, and a profile bare model string promotes when the
//! managed model is an object — so a managed `model.provider` keeps the
//! user's model. [`ManagedScope::locked_config_paths`] flattens the same
//! normalized document to dotted leaf paths (leaf arrays and empty
//! mappings count as locked); [`ManagedScope::ensure_config_edit`]
//! rejects raw-document edits touching those paths with the upstream
//! refusal text. The managed files are never written.

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use serde_json::{Map, Value, json};

use super::{ConfigError, deep_merge, expand_env_refs, parse_literal_dotenv};

/// Default managed-scope directory when no override is set.
const DEFAULT_MANAGED_DIR: &str = "/etc/hermes";

/// Resolve the managed-scope directory: a nonempty trimmed
/// `HERMES_MANAGED_DIR` launch-process override wins, else
/// `/etc/hermes`. A missing directory means no policy; the loader
/// below reads that as empty layers.
pub fn managed_dir(override_value: Option<&str>) -> PathBuf {
    match override_value.map(str::trim).filter(|s| !s.is_empty()) {
        Some(dir) => PathBuf::from(dir),
        None => PathBuf::from(DEFAULT_MANAGED_DIR),
    }
}

/// Administrator policy loaded from one directory: the raw managed
/// config mapping (unexpanded — expansion happens per [`apply`](Self::apply)
/// call against the caller's process lookup) plus the managed env layer.
#[derive(Debug, Clone)]
pub struct ManagedScope {
    dir: PathBuf,
    config: Value,
    env: HashMap<String, String>,
}

impl ManagedScope {
    /// Load the scope from `dir` (see the module docs for the
    /// lenient/strict failure rules).
    pub fn load(dir: &Path, strict: bool) -> Result<Self, ConfigError> {
        let config = load_managed_config_file(&dir.join("config.yaml"), strict)?;
        let env = load_managed_env_file(&dir.join(".env"), strict)?;
        Ok(Self {
            dir: dir.to_path_buf(),
            config,
            env,
        })
    }

    /// Load the scope discovered from the launch process environment
    /// (`HERMES_MANAGED_DIR` override else `/etc/hermes`).
    pub fn from_process(strict: bool) -> Result<Self, ConfigError> {
        let override_value = std::env::var("HERMES_MANAGED_DIR").ok();
        Self::load(&managed_dir(override_value.as_deref()), strict)
    }

    /// Deep-merge the managed config over the supplied effective user
    /// config (upstream `apply_managed_overlay`): expand managed refs
    /// with the process lookup alone, normalize the managed bare
    /// model string, promote a profile bare model string when the
    /// managed model is an object, then merge managed over user. An
    /// empty managed config returns the input unchanged.
    pub fn apply(&self, user: &Value, process: &dyn Fn(&str) -> Option<String>) -> Value {
        let normalized = self.normalized_config();
        if normalized.as_object().is_none_or(Map::is_empty) {
            return user.clone();
        }
        let expanded = expand_env_refs(&normalized, process);
        let mut user = user.clone();
        if expanded.get("model").is_some_and(Value::is_object)
            && let Some(map) = user.as_object_mut()
            && let Some(bare) = map.get("model").and_then(Value::as_str).map(str::to_owned)
        {
            map.insert("model".to_owned(), json!({ "default": bare }));
        }
        deep_merge(&user, &expanded)
    }

    /// Dotted leaf paths pinned by the managed config (e.g.
    /// `model.provider`). Nonempty mappings recurse; leaf arrays,
    /// empty mappings, and scalars all count as locked keys.
    pub fn locked_config_paths(&self) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        flatten_keys(&self.normalized_config(), "", &mut out);
        out
    }

    /// Whether an attempted dotted key touches a managed lock: the
    /// leaf itself, an ancestor a write would replace, or a descendant
    /// under a managed scalar/array. Direct set/unset attempts check
    /// this even when the raw diff would be empty.
    pub fn is_path_locked(&self, dotted_key: &str) -> bool {
        let locks = self.locked_config_paths();
        if locks.is_empty() {
            return false;
        }
        edit_touches_lock(&locks, &self.normalized_config(), dotted_key)
    }

    /// Reject a raw-document edit that touches a managed leaf: an edit
    /// to the leaf itself, to an ancestor the edit replaces, or to a
    /// descendant under a managed scalar/array. Sibling changes pass,
    /// as do descendants under a managed empty mapping (it pins
    /// nothing beneath it). Both sides normalize bare root model
    /// strings before the diff, so spelling alone never reads as an
    /// edit. A direct edit of a locked key rejects even when the
    /// submitted value equals the managed one — no value comparison
    /// shortcut. Never publishes an effective config.
    pub fn ensure_config_edit(&self, before: &Value, after: &Value) -> Result<(), ConfigError> {
        let locks = self.locked_config_paths();
        if locks.is_empty() {
            return Ok(());
        }
        let before = normalize_bare_model(before);
        let after = normalize_bare_model(after);
        let mut changed = BTreeSet::new();
        collect_changed_paths(&before, &after, String::new(), &mut changed);
        let managed = self.normalized_config();
        for path in &changed {
            if edit_touches_lock(&locks, &managed, path) {
                let key = if path.is_empty() {
                    locks.iter().next().cloned().unwrap_or_default()
                } else {
                    path.clone()
                };
                return Err(ConfigError::ManagedLocked {
                    key,
                    path: self.dir.join("config.yaml").display().to_string(),
                });
            }
        }
        Ok(())
    }

    /// The managed env layer (literal dotenv values).
    pub fn env(&self) -> &HashMap<String, String> {
        &self.env
    }

    /// The directory this scope loaded from.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// The managed config with a bare root `model` string promoted to
    /// `model.default` (upstream `promote_bare_models`, managed side).
    /// Runtime readers use this shape for override-presence checks.
    pub fn normalized_config(&self) -> Value {
        normalize_bare_model(&self.config)
    }
}

/// Promote a bare root `model` string to `model.default`, cloning.
/// Any other shape passes through untouched.
fn normalize_bare_model(value: &Value) -> Value {
    let mut owned = value.clone();
    if let Some(map) = owned.as_object_mut()
        && let Some(bare) = map.get("model").and_then(Value::as_str).map(str::to_owned)
    {
        map.insert("model".to_owned(), json!({ "default": bare }));
    }
    owned
}

/// Read one managed `config.yaml`: missing file and empty YAML read as
/// an empty mapping in either mode; unreadable, unparseable, or
/// non-mapping input is an empty layer when lenient and a generic
/// source-path error (never bytes) when strict.
fn load_managed_config_file(path: &Path, strict: bool) -> Result<Value, ConfigError> {
    let empty = || Value::Object(Map::new());
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(empty()),
        Err(e) => {
            if strict {
                return Err(ConfigError::Io {
                    path: path.display().to_string(),
                    message: e.to_string(),
                });
            }
            return Ok(empty());
        }
    };
    let stripped = text.strip_prefix('\u{feff}').unwrap_or(&text);
    if stripped.trim().is_empty() {
        return Ok(empty());
    }
    let value = match hermes_yaml::parse_yaml_to_value(stripped) {
        Ok(value) => value,
        Err(_) => {
            if strict {
                return Err(ConfigError::ManagedInvalid {
                    path: path.display().to_string(),
                    message: "file does not parse".to_owned(),
                });
            }
            return Ok(empty());
        }
    };
    match value {
        Value::Object(_) => Ok(value),
        Value::Null => Ok(empty()),
        _ => {
            if strict {
                return Err(ConfigError::ManagedInvalid {
                    path: path.display().to_string(),
                    message: "top level must be a mapping".to_owned(),
                });
            }
            Ok(empty())
        }
    }
}

/// Read one managed `.env`: missing reads as empty in either mode,
/// unreadable errors only when strict. Content parses with the
/// literal dotenv parser (malformed lines skip, `$` stays literal),
/// so credential bytes match the runtime credential snapshots.
fn load_managed_env_file(
    path: &Path,
    strict: bool,
) -> Result<HashMap<String, String>, ConfigError> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(HashMap::new()),
        Err(e) => {
            if strict {
                return Err(ConfigError::Io {
                    path: path.display().to_string(),
                    message: e.to_string(),
                });
            }
            return Ok(HashMap::new());
        }
    };
    Ok(parse_literal_dotenv(&text))
}

/// Collect dotted leaf paths (upstream `_flatten_keys`): nonempty
/// mappings recurse; every other value — scalars, arrays, empty
/// mappings — is a locked leaf.
fn flatten_keys(value: &Value, prefix: &str, out: &mut BTreeSet<String>) {
    let Some(map) = value.as_object() else {
        return;
    };
    for (key, child) in map {
        let dotted = if prefix.is_empty() {
            key.clone()
        } else {
            format!("{prefix}.{key}")
        };
        match child {
            Value::Object(inner) if !inner.is_empty() => flatten_keys(child, &dotted, out),
            _ => {
                out.insert(dotted);
            }
        }
    }
}

/// Collect the shallowest dotted paths where `before` and `after`
/// differ: mappings recurse per key (added/removed subtrees report at
/// their root); scalars, arrays, and type changes report wholesale.
fn collect_changed_paths(
    before: &Value,
    after: &Value,
    prefix: String,
    out: &mut BTreeSet<String>,
) {
    match (before, after) {
        (Value::Object(a), Value::Object(b)) => {
            let mut keys: BTreeSet<&String> = BTreeSet::new();
            keys.extend(a.keys());
            keys.extend(b.keys());
            for key in keys {
                let path = if prefix.is_empty() {
                    key.clone()
                } else {
                    format!("{prefix}.{key}")
                };
                match (a.get(key), b.get(key)) {
                    (Some(x), Some(y)) => collect_changed_paths(x, y, path, out),
                    _ => {
                        out.insert(path);
                    }
                }
            }
        }
        (a, b) if a == b => {}
        _ => {
            out.insert(prefix);
        }
    }
}

/// Whether `dotted` names a value strictly under `prefix`
/// (dot-boundary aware, so `model.x` never matches `model2`).
fn is_strict_prefix_of(prefix: &str, full: &str) -> bool {
    full.len() > prefix.len()
        && full.starts_with(prefix)
        && full.as_bytes().get(prefix.len()) == Some(&b'.')
}

/// Look one dotted path up in the normalized managed document.
fn value_at<'a>(managed: &'a Value, dotted: &str) -> Option<&'a Value> {
    let mut current = managed;
    if dotted.is_empty() {
        return Some(current);
    }
    for part in dotted.split('.') {
        current = current.as_object()?.get(part)?;
    }
    Some(current)
}

/// Whether a changed path touches a managed lock: the leaf itself, a
/// replaced ancestor of a leaf, or a descendant under a managed
/// scalar/array. Descendants under a managed empty mapping stay
/// editable — it pins nothing beneath it.
fn edit_touches_lock(locks: &BTreeSet<String>, managed: &Value, path: &str) -> bool {
    if path.is_empty() {
        return true;
    }
    if locks.contains(path) {
        return true;
    }
    if locks.iter().any(|leaf| is_strict_prefix_of(path, leaf)) {
        return true;
    }
    for leaf in locks {
        if is_strict_prefix_of(leaf, path)
            && !matches!(value_at(managed, leaf), Some(Value::Object(_)))
        {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn managed_scope_merge_and_lock() {
        // Managed model.provider plus a profile bare model: the merge
        // keeps both, and only sibling writes pass the edit guard.
        let dir = tempfile::TempDir::new().expect("tempdir");
        std::fs::write(
            dir.path().join("config.yaml"),
            "model:\n  provider: acme\nagent:\n  max_turns: 7\n",
        )
        .expect("seed");
        let scope = ManagedScope::load(dir.path(), false).expect("load");
        assert_eq!(scope.dir(), dir.path());
        let user = serde_json::json!({"model": "user-model", "other": 1});
        let merged = scope.apply(&user, &|_| None);
        assert_eq!(merged["model"]["provider"], serde_json::json!("acme"));
        assert_eq!(merged["model"]["default"], serde_json::json!("user-model"));
        assert_eq!(merged["agent"]["max_turns"], serde_json::json!(7));
        assert_eq!(merged["other"], serde_json::json!(1));
        let locks = scope.locked_config_paths();
        assert!(locks.contains("model.provider"), "{locks:?}");
        assert!(locks.contains("agent.max_turns"), "{locks:?}");
        assert!(!locks.contains("model.default"), "{locks:?}");

        // Direct edit of a locked leaf rejects with key and source path,
        // never input values.
        let before = serde_json::json!({"model": {"provider": "acme", "default": "u"}});
        let after = serde_json::json!({"model": {"provider": "evil", "default": "u"}});
        let err = scope
            .ensure_config_edit(&before, &after)
            .expect_err("locked leaf rejects");
        let text = err.to_string();
        assert!(text.contains("model.provider"), "{text}");
        assert!(text.contains("config.yaml"), "{text}");
        assert!(!text.contains("evil") && !text.contains("acme"), "{text}");

        // Same-value direct edit still rejects: no value shortcut.
        let before = serde_json::json!({"other": 1});
        let after = serde_json::json!({"other": 1, "model": {"provider": "acme"}});
        scope
            .ensure_config_edit(&before, &after)
            .expect_err("same-value add rejects");

        // Replaced ancestor rejects.
        let before = serde_json::json!({"model": {"provider": "acme"}});
        let after = serde_json::json!({"model": "bare"});
        scope
            .ensure_config_edit(&before, &after)
            .expect_err("ancestor replace rejects");

        // Sibling writes pass.
        let before = serde_json::json!({"model": {"provider": "acme", "default": "u"}, "other": 1});
        let after = serde_json::json!({"model": {"provider": "acme", "default": "v"}, "other": 2});
        scope
            .ensure_config_edit(&before, &after)
            .expect("siblings allowed");
    }

    #[test]
    fn managed_scope_env_and_strict_errors() {
        // BOM files load; managed refs expand via the process lookup
        // alone even when the user value conflicts.
        let dir = tempfile::TempDir::new().expect("tempdir");
        std::fs::write(dir.path().join("config.yaml"), "\u{feff}key: ${SHARED}\n").expect("seed");
        std::fs::write(dir.path().join(".env"), "\u{feff}MANAGED_TOKEN=sekrit\n")
            .expect("seed env");
        let scope = ManagedScope::load(dir.path(), false).expect("load");
        assert_eq!(
            scope.env().get("MANAGED_TOKEN").map(String::as_str),
            Some("sekrit")
        );
        let user = serde_json::json!({"SHARED": "user-value"});
        let merged = scope.apply(&user, &|name| {
            (name == "SHARED").then_some("proc-value".to_owned())
        });
        assert_eq!(merged["key"], serde_json::json!("proc-value"));

        // Invalid YAML mapping: fail-open without strict, source-path
        // error without input text within strict.
        let bad = tempfile::TempDir::new().expect("tempdir");
        std::fs::write(bad.path().join("config.yaml"), "- just\n- a\n- list\n").expect("seed");
        let open = ManagedScope::load(bad.path(), false).expect("non-strict loads");
        assert!(open.locked_config_paths().is_empty());
        let err = ManagedScope::load(bad.path(), true).expect_err("strict rejects");
        let text = err.to_string();
        assert!(text.contains("config.yaml"), "{text}");
        assert!(!text.contains("just"), "{text}");
    }

    #[test]
    fn managed_scope_path_lock_checks() {
        // E3 RED: direct set/unset attempts check the attempted dotted
        // path even when the raw diff would be empty. `is_path_locked`
        // is new.
        let dir = tempfile::TempDir::new().expect("tempdir");
        std::fs::write(
            dir.path().join("config.yaml"),
            "model:\n  provider: acme\npins: {}\nlist: [1]\n",
        )
        .expect("seed");
        let scope = ManagedScope::load(dir.path(), false).expect("load");
        assert!(scope.is_path_locked("model.provider"));
        assert!(scope.is_path_locked("model"));
        assert!(scope.is_path_locked("model.provider.region"));
        assert!(scope.is_path_locked("list.0"));
        assert!(!scope.is_path_locked("model.default"));
        assert!(!scope.is_path_locked("other"));
        // Descendants under a managed empty mapping stay editable.
        assert!(!scope.is_path_locked("pins.anything"));
        assert!(scope.is_path_locked("pins"));
    }

    #[test]
    fn managed_scope_dir_resolution() {
        assert_eq!(managed_dir(None), PathBuf::from("/etc/hermes"));
        assert_eq!(managed_dir(Some("  ")), PathBuf::from("/etc/hermes"));
        assert_eq!(managed_dir(Some("/x")), PathBuf::from("/x"));
        assert_eq!(managed_dir(Some("  /y  ")), PathBuf::from("/y"));
    }

    #[test]
    fn managed_scope_from_process_uses_override() {
        let dir = tempfile::TempDir::new().expect("tempdir");
        std::fs::write(dir.path().join("config.yaml"), "a: 1\n").expect("seed");
        let path = dir.path().to_string_lossy().into_owned();
        unsafe { std::env::set_var("HERMES_MANAGED_DIR", &path) };
        let scope = ManagedScope::from_process(false).expect("load");
        unsafe { std::env::remove_var("HERMES_MANAGED_DIR") };
        assert_eq!(scope.dir(), dir.path());
        assert!(scope.locked_config_paths().contains("a"));
    }
}
