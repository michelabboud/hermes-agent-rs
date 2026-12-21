//! File-backed [`ConfigStore`] (Wave 2-E).
//!
//! Layers (lowest precedence first): injected defaults < profile
//! `config.yaml` < optional local `config.yaml`. Files are re-read and
//! re-parsed on every [`layers`](ConfigStore::layers) call, so the trait's
//! content signature (see [`stamp`](FileConfigStore::stamp)) tracks edits;
//! wrap the store in [`crate::ConfigCache`] for signature reload with
//! last-good fallback — a corrupt edit keeps serving the last good value
//! and records the error there.
//!
//! Deviations from Python `FileBackend` / `load_config`, stated honestly:
//! - The signature is over file *contents* plus the env-ref snapshot
//!   (the trait default), not Python's `(mtime_ns, size, ino, ctime_ns)`
//!   stamp. [`FileStamp`] still exposes mtime+size+content-hash per file
//!   for cheap change probes; a same-content rewrite changes the stamp's
//!   mtime but not the authoritative signature.
//! - Comments are lost on any rewrite (the `hermes-yaml` adapter converts
//!   through `serde_json::Value`); migration writes back up `.bak-v<N>`
//!   first. Reading never rewrites.
//! - `${VAR}` expansion lookup order: injected dotenv map first (later
//!   dotenv files win), then the base lookup (process env by default).
//!   This mirrors Python's profile-`.env`-overlay-first scope reads.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::SystemTime;

use serde_json::Value;

use crate::{
    ConfigError, ConfigStore, EnvLookup, compute_signature, expand_env_refs, managed_scope,
    merge_layers, parse_dotenv_layer,
};

/// Per-file stamp: modification time (ns since epoch, 0 when unavailable),
/// byte length, and a content hash (std hasher, process-local).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct FileStamp {
    pub mtime_ns: u128,
    pub len: u64,
    pub hash: u64,
}

fn stamp_for(path: &Path) -> Option<FileStamp> {
    let meta = std::fs::metadata(path).ok()?;
    let bytes = std::fs::read(path).ok()?;
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    bytes.hash(&mut hasher);
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(SystemTime::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    Some(FileStamp {
        mtime_ns,
        len: meta.len(),
        hash: hasher.finish(),
    })
}

fn read_layer(path: &Path) -> Result<Value, ConfigError> {
    match std::fs::read_to_string(path) {
        Ok(text) => Ok(hermes_yaml::parse_yaml_to_value(&text)?),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Value::Null),
        Err(e) => Err(ConfigError::Io {
            path: path.display().to_string(),
            message: e.to_string(),
        }),
    }
}

/// Where a [`FileConfigStore`] looks for the administrator-managed
/// scope (plan 09 E2).
#[derive(Debug, Clone)]
enum ManagedDir {
    /// No managed scope, even when the process environment names one
    /// (fixtures and scope-less tests).
    Disabled,
    /// Discover from the launch process on every read
    /// (`HERMES_MANAGED_DIR` else `/etc/hermes`), so scope
    /// creation/removal refreshes without rebuilding the store.
    Auto,
    /// One fixed directory, re-read on every access.
    Fixed(PathBuf),
}

/// A [`ConfigStore`] over YAML files on disk (injected paths only — the
/// store never resolves a profile home itself; `hermes-home` owns that).
pub struct FileConfigStore {
    defaults: Value,
    profile_path: PathBuf,
    local_path: Option<PathBuf>,
    env: EnvLookup,
    managed: ManagedDir,
}

impl FileConfigStore {
    /// Defaults < profile file; env refs resolve via the process env.
    /// The managed scope auto-discovers from the process.
    pub fn new(defaults: Value, profile_path: impl Into<PathBuf>) -> Self {
        FileConfigStore {
            defaults,
            profile_path: profile_path.into(),
            local_path: None,
            env: Arc::new(|name: &str| std::env::var(name).ok()),
            managed: ManagedDir::Auto,
        }
    }

    /// Upstream `DEFAULT_CONFIG` < profile file; env refs resolve via
    /// the process env. Reading never rewrites the profile file.
    pub fn with_default_config(profile_path: impl Into<PathBuf>) -> Self {
        FileConfigStore::new(crate::default_config(), profile_path)
    }

    /// Defaults < profile file < local file; env refs resolve via the
    /// process env. The managed scope auto-discovers from the process.
    pub fn layered(
        defaults: Value,
        profile_path: impl Into<PathBuf>,
        local_path: impl Into<PathBuf>,
    ) -> Self {
        FileConfigStore {
            defaults,
            profile_path: profile_path.into(),
            local_path: Some(local_path.into()),
            env: Arc::new(|name: &str| std::env::var(name).ok()),
            managed: ManagedDir::Auto,
        }
    }

    /// Full constructor with an injected env lookup (tests, scoped
    /// resolution). The lookup receives names *after* any dotenv map
    /// installed via [`with_dotenv_files`](FileConfigStore::with_dotenv_files)
    /// missed.
    pub fn with_env_lookup(
        defaults: Value,
        profile_path: impl Into<PathBuf>,
        local_path: Option<PathBuf>,
        lookup: impl Fn(&str) -> Option<String> + Send + Sync + 'static,
    ) -> Self {
        FileConfigStore {
            defaults,
            profile_path: profile_path.into(),
            local_path,
            env: Arc::new(lookup),
            managed: ManagedDir::Auto,
        }
    }

    /// Pin the administrator-managed scope directory explicitly, or
    /// pass `None` to disable auto scope for a fixture. The default
    /// constructors auto-discover from the launch process.
    pub fn with_managed_dir(self, dir: Option<PathBuf>) -> Self {
        FileConfigStore {
            managed: match dir {
                Some(dir) => ManagedDir::Fixed(dir),
                None => ManagedDir::Disabled,
            },
            ..self
        }
    }

    /// Load the managed scope for one read (strict: a malformed admin
    /// file errors so the cache keeps its last good view instead of
    /// silently dropping policy). `None` when disabled.
    fn load_scope(&self) -> Result<Option<managed_scope::ManagedScope>, ConfigError> {
        match &self.managed {
            ManagedDir::Disabled => Ok(None),
            ManagedDir::Fixed(dir) => Ok(Some(managed_scope::ManagedScope::load(dir, true)?)),
            ManagedDir::Auto => Ok(Some(managed_scope::ManagedScope::from_process(true)?)),
        }
    }

    /// Layer dotenv files over the base lookup: each file is parsed with
    /// [`parse_dotenv_layer`] (later files win); a missing file is an
    /// empty layer, other read errors fail. Returns a new store sharing
    /// the same YAML paths; the base lookup becomes the fallback.
    pub fn with_dotenv_files(self, paths: &[PathBuf]) -> Result<FileConfigStore, ConfigError> {
        let mut map: HashMap<String, String> = HashMap::new();
        for path in paths {
            match std::fs::read_to_string(path) {
                Ok(text) => {
                    for (k, v) in parse_dotenv_layer(&text)? {
                        map.insert(k, v);
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => {
                    return Err(ConfigError::Io {
                        path: path.display().to_string(),
                        message: e.to_string(),
                    });
                }
            }
        }
        let base = Arc::clone(&self.env);
        let env: EnvLookup =
            Arc::new(move |name: &str| map.get(name).cloned().or_else(|| base(name)));
        Ok(FileConfigStore {
            defaults: self.defaults,
            profile_path: self.profile_path,
            local_path: self.local_path,
            env,
            managed: self.managed,
        })
    }

    pub fn profile_path(&self) -> &Path {
        &self.profile_path
    }

    pub fn local_path(&self) -> Option<&Path> {
        self.local_path.as_deref()
    }

    /// Stamps for the profile (and local, when set) files; a missing file
    /// stamps as `None`. Cheap change probe — see the module docs for why
    /// the authoritative reload signature is content-based.
    pub fn stamp(&self) -> Vec<Option<FileStamp>> {
        let mut out = vec![stamp_for(&self.profile_path)];
        if let Some(local) = &self.local_path {
            out.push(stamp_for(local));
        }
        out
    }
}

impl ConfigStore for FileConfigStore {
    fn layers(&self) -> Result<Vec<Value>, ConfigError> {
        let mut layers = vec![self.defaults.clone(), read_layer(&self.profile_path)?];
        if let Some(local) = &self.local_path {
            layers.push(read_layer(local)?);
        }
        Ok(layers)
    }

    fn env_lookup(&self) -> EnvLookup {
        Arc::clone(&self.env)
    }

    /// Regular layers merged and expanded with the store lookup, then
    /// the managed scope overlaid — its YAML expanding against the
    /// launch process lookup alone, never the profile layers.
    fn load_merged(&self) -> Result<Value, ConfigError> {
        let layers = self.layers()?;
        let merged = merge_layers(&layers)?;
        let lookup = self.env_lookup();
        let expanded = expand_env_refs(&merged, &*lookup);
        let Some(scope) = self.load_scope()? else {
            return Ok(expanded);
        };
        let process = |name: &str| std::env::var(name).ok();
        Ok(scope.apply(&expanded, &process))
    }

    /// Base content signature plus the effective managed contents
    /// (managed overlay applied to an empty base, so both managed
    /// files and the referenced process env land in the hash).
    /// Directory presence re-reads every call, so scope
    /// creation/removal invalidates.
    fn signature(&self) -> Result<crate::ConfigSignature, ConfigError> {
        let layers = self.layers()?;
        let lookup = self.env_lookup();
        let base = compute_signature(&layers, &*lookup)?;
        let Some(scope) = self.load_scope()? else {
            return Ok(base);
        };
        let process = |name: &str| std::env::var(name).ok();
        let effective = scope.apply(&Value::Null, &process);
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        serde_json::to_string(&effective)
            .unwrap_or_default()
            .hash(&mut hasher);
        let mut env_pairs: Vec<(&String, &String)> = scope.env().iter().collect();
        env_pairs.sort();
        env_pairs.hash(&mut hasher);
        Ok(base.combine(hasher.finish()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ConfigCache;
    use serde_json::json;

    #[test]
    fn layered_files_merge_defaults_profile_local() {
        let dir = tempfile::TempDir::new().unwrap();
        let profile = dir.path().join("config.yaml");
        let local = dir.path().join("config.local.yaml");
        std::fs::write(&profile, "model: profile-model\nagent:\n  max_turns: 10\n").unwrap();
        std::fs::write(&local, "agent:\n  timeout: 5\n").unwrap();
        let store = FileConfigStore::layered(
            json!({"model": "", "agent": {"max_turns": null, "timeout": 1800}}),
            profile,
            local,
        )
        .with_managed_dir(None);
        let merged = store.load_merged().unwrap();
        assert_eq!(merged["model"], json!("profile-model"));
        assert_eq!(merged["agent"]["max_turns"], json!(10));
        assert_eq!(merged["agent"]["timeout"], json!(5));
        assert_eq!(store.stamp().len(), 2);
        assert!(store.stamp()[0].is_some());
    }

    #[test]
    fn missing_files_are_empty_layers() {
        let dir = tempfile::TempDir::new().unwrap();
        let store = FileConfigStore::new(json!({"a": 1}), dir.path().join("nope.yaml"))
            .with_managed_dir(None);
        assert_eq!(store.load_merged().unwrap()["a"], json!(1));
        assert!(store.stamp()[0].is_none());
    }

    #[test]
    fn reload_tracks_edits_and_last_good_survives_corruption() {
        let dir = tempfile::TempDir::new().unwrap();
        let profile = dir.path().join("config.yaml");
        std::fs::write(&profile, "model: one\n").unwrap();
        let cache =
            ConfigCache::new(FileConfigStore::new(json!({}), &profile).with_managed_dir(None));
        assert_eq!(cache.get().unwrap()["model"], json!("one"));
        assert!(!cache.reload().unwrap().changed);

        std::fs::write(&profile, "model: two\n").unwrap();
        assert!(cache.reload().unwrap().changed);
        assert_eq!(cache.get().unwrap()["model"], json!("two"));

        // Corrupt edit: reload errors, get() serves last-good, error noted.
        std::fs::write(&profile, "model: [unclosed\n").unwrap();
        assert!(cache.reload().is_err());
        assert_eq!(cache.get().unwrap()["model"], json!("two"));
        assert!(cache.last_error().is_some());

        // Fix: reload succeeds and clears the error.
        std::fs::write(&profile, "model: three\n").unwrap();
        assert!(cache.reload().unwrap().changed);
        assert_eq!(cache.get().unwrap()["model"], json!("three"));
        assert!(cache.last_error().is_none());
    }

    #[test]
    fn dotenv_layer_feeds_expansion_before_base_lookup() {
        let dir = tempfile::TempDir::new().unwrap();
        let profile = dir.path().join("config.yaml");
        let dotenv = dir.path().join(".env");
        std::fs::write(&profile, "token: \"${HERMES_FILE_TEST_KEY}\"\n").unwrap();
        std::fs::write(&dotenv, "HERMES_FILE_TEST_KEY=file-value\n").unwrap();
        let store =
            FileConfigStore::with_env_lookup(json!({}), &profile, None, |name: &str| match name {
                "HERMES_FILE_TEST_KEY" => Some("process-value".to_string()),
                _ => None,
            })
            .with_dotenv_files(&[dotenv])
            .unwrap()
            .with_managed_dir(None);
        assert_eq!(store.load_merged().unwrap()["token"], json!("file-value"));
    }

    #[test]
    fn non_mapping_profile_file_is_an_error() {
        let dir = tempfile::TempDir::new().unwrap();
        let profile = dir.path().join("config.yaml");
        std::fs::write(&profile, "- just\n- a\n- list\n").unwrap();
        let store = FileConfigStore::new(json!({}), &profile).with_managed_dir(None);
        assert!(matches!(
            store.load_merged(),
            Err(ConfigError::NonMappingLayer { layer: 1, .. })
        ));
    }

    #[test]
    fn managed_scope_file_reload() {
        // E2 RED: a changed admin file invalidates the cached effective
        // config (admin wins, sibling remains) without rewriting the
        // user file. `with_managed_dir` is new.
        let dir = tempfile::TempDir::new().unwrap();
        let profile = dir.path().join("config.yaml");
        std::fs::write(&profile, "model:\n  default: user-model\nsibling: 1\n").unwrap();
        let user_bytes_before = std::fs::read(&profile).unwrap();
        let managed = dir.path().join("managed");
        std::fs::create_dir(&managed).unwrap();
        std::fs::write(
            managed.join("config.yaml"),
            "model:\n  provider: admin-one\n",
        )
        .unwrap();
        let store =
            FileConfigStore::new(json!({}), &profile).with_managed_dir(Some(managed.clone()));
        let cache = ConfigCache::new(store);
        let first = cache.get().unwrap();
        assert_eq!(first["model"]["provider"], json!("admin-one"));
        assert_eq!(first["model"]["default"], json!("user-model"));
        assert_eq!(first["sibling"], json!(1));

        std::fs::write(
            managed.join("config.yaml"),
            "model:\n  provider: admin-two\n",
        )
        .unwrap();
        let second = cache.get().unwrap();
        assert_eq!(
            second["model"]["provider"],
            json!("admin-two"),
            "changed admin file must invalidate"
        );
        assert_eq!(second["model"]["default"], json!("user-model"));
        assert_eq!(
            std::fs::read(&profile).unwrap(),
            user_bytes_before,
            "reload must not rewrite the user file"
        );
    }
}
