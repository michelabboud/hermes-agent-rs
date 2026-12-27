//! Layered configuration store (Wave 0 trait surface).
//!
//! Ports the core semantics of Python `hermes_cli/config.py` that Wave 0
//! needs, behind a [`ConfigStore`] trait:
//!
//! - **Deep merge** of layered values, lowest precedence first
//!   (defaults < profile < local < ...), mirroring `_deep_merge`:
//!   dict-over-dict recurses so overriding one leaf keeps sibling
//!   defaults, and a `null` over a dict section is ignored (an empty
//!   `terminal:` section must not wipe the defaults).
//! - **`${VAR}` / `${env:VAR}` expansion** in string values only (keys
//!   untouched); unresolved references stay literal, as in Python.
//! - **Signature-based reload**: a signature covers every layer's
//!   contents plus the resolved values of the env refs the merged config
//!   uses, so an env rotation invalidates even when no layer changed
//!   (Python's env-ref snapshot cache key).
//! - **Last-good fallback**: [`ConfigCache`] keeps the last successfully
//!   merged+expanded value; a failed reload keeps serving it and reports
//!   the error instead of silently dropping user overrides.
//! - **Migration ladder (Wave 2-E)**: [`migrations::run_migrations`] applies
//!   ordered [`ConfigMigration`] steps to a clone, effects queued and run only
//!   after every step succeeds, and [`migrations::migrate_config_file`] writes
//!   back once (atomic tempfile rewrite + `.bak-v<N>` backup). See the
//!   `migrations` module for the honest v12..61 coverage subset.
//!
//! [`InMemoryConfigStore`] is the Wave 0 implementation: layers live in
//! memory. [`file_backend::FileConfigStore`] (Wave 2-E) loads layered YAML
//! files behind the same trait; wrap it in [`ConfigCache`] for signature
//! reload with last-good fallback.
//!
//! The `.env` helper ([`parse_dotenv_layer`]) uses `dotenvy` primitives
//! only and feeds [`FileConfigStore`]'s lookup layering (dotenv map
//! first, base lookup fallback). Python uses a custom ordered parser
//! because `dotenvy` semantics differ from `python-dotenv`; that ordered
//! parser remains future work, so treat this helper's parsing as
//! provisional.

use std::collections::{BTreeMap, HashMap};
use std::hash::{Hash, Hasher};
use std::sync::{Arc, RwLock};

use serde_json::{Map, Value};

mod aux_pair;
pub mod file_backend;
pub mod managed_scope;
pub mod migrations;
pub mod write_lock;

pub use aux_pair::{AUX_MANIFEST_NAME, AUX_MANIFEST_TEMP};
pub use file_backend::FileConfigStore;
pub use hermes_yaml::YamlError;
pub use migrations::{
    MigrateFileOutcome, MigrationEffect, MigrationOptions, MigrationReport,
    default_migration_steps, migrate_config_file, run_migrations,
};
pub use write_lock::{
    ConfigWriteLock, atomic_write_config_file, atomic_write_preserving_mode,
    atomic_write_with_mode, config_mode_for_write, config_write_lock_path,
};

/// Current config schema stamp (pinned Python `_config_version: 61`).
pub const CURRENT_CONFIG_VERSION: u32 = 61;
/// Oldest stamp the migration ladder can start from (Python floor: 12).
pub const MIN_SUPPORTED_CONFIG_VERSION: u32 = 12;

/// Errors from config loading, merging, expansion and migration checks.
#[derive(Debug, thiserror::Error)]
pub enum ConfigError {
    #[error("YAML error: {0}")]
    Yaml(#[from] YamlError),

    #[error("invalid config shape: {message}")]
    InvalidShape { message: String },

    #[error("config layer {layer} must be a mapping or null, got {found}")]
    NonMappingLayer { layer: usize, found: &'static str },

    #[error("no layer at index {index} (store has {len} layers)")]
    LayerOutOfRange { index: usize, len: usize },

    #[error("config version {found} is unsupported (supported range {min}..={current})")]
    UnsupportedVersion { found: u32, min: u32, current: u32 },

    #[error("config migration from version {found} to {current} is not implemented in Wave 0")]
    MigrationNotImplemented { found: u32, current: u32 },

    #[error("config migration to version {version} failed: {message}")]
    MigrationFailed { version: u32, message: String },

    #[error("I/O error on {path}: {message}")]
    Io { path: String, message: String },

    #[error("dotenv parse error on line {line}: {message}")]
    Dotenv { line: usize, message: String },

    /// A managed-scope file failed to load in strict mode. The message
    /// names the source path and the failure kind only — never bytes.
    #[error("managed file {path} is invalid: {message}")]
    ManagedInvalid { path: String, message: String },

    /// A config edit touches an administrator-managed key.
    #[error(
        "Cannot change '{key}': it is managed by your administrator ({path}) and cannot be changed."
    )]
    ManagedLocked { key: String, path: String },
}

fn kind_name(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "bool",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "mapping",
    }
}

/// Deep-merge `overlay` over `base`, returning a new value.
///
/// Dict-over-dict recurses; `null` over a dict section is ignored;
/// anything else replaces. Neither input is mutated.
pub fn deep_merge(base: &Value, overlay: &Value) -> Value {
    match (base, overlay) {
        (Value::Object(base_map), Value::Object(overlay_map)) => {
            let mut result = base_map.clone();
            for (key, value) in overlay_map {
                match (result.get(key), value) {
                    (Some(Value::Object(_)), Value::Object(_)) => {
                        let merged = deep_merge(&result[key].clone(), value);
                        result.insert(key.clone(), merged);
                    }
                    (Some(Value::Object(_)), Value::Null) => {
                        // Empty section (`terminal:`) must not wipe defaults.
                    }
                    _ => {
                        result.insert(key.clone(), value.clone());
                    }
                }
            }
            Value::Object(result)
        }
        _ => overlay.clone(),
    }
}

/// Upstream `DEFAULT_CONFIG` (Python `hermes_cli/config_defaults.py`),
/// embedded verbatim as JSON. `load_config()` deep-merges these defaults
/// under the file values on every read; nothing is materialised to disk.
const DEFAULT_CONFIG_JSON: &str = include_str!("default_config.json");

/// The upstream `DEFAULT_CONFIG` defaults as a JSON value (each call
/// returns a clone of the parsed static; callers may mutate freely).
pub fn default_config() -> Value {
    use std::sync::OnceLock;
    static DEFAULTS: OnceLock<Value> = OnceLock::new();
    DEFAULTS
        .get_or_init(|| {
            serde_json::from_str(DEFAULT_CONFIG_JSON)
                .expect("embedded default_config.json is valid JSON")
        })
        .clone()
}

/// Deep-merge upstream [`default_config`] under `file`: file values win,
/// missing keys keep their upstream defaults, and a `null` file section
/// does not wipe a defaults section (see [`deep_merge`]).
pub fn merge_with_defaults_under(file: &Value) -> Value {
    deep_merge(&default_config(), file)
}

/// Merge layers lowest-precedence first. Every layer must be a mapping
/// or `null` (treated as empty); anything else is an error mirroring
/// Python's "top-level YAML must be a mapping" failure.
/// An empty layer list merges to `{}`.
pub fn merge_layers(layers: &[Value]) -> Result<Value, ConfigError> {
    let mut merged = Value::Object(Map::new());
    for (index, layer) in layers.iter().enumerate() {
        match layer {
            Value::Object(_) => merged = deep_merge(&merged, layer),
            Value::Null => {}
            other => {
                return Err(ConfigError::NonMappingLayer {
                    layer: index,
                    found: kind_name(other),
                });
            }
        }
    }
    Ok(merged)
}

// ---- ${VAR} expansion -------------------------------------------------

fn is_var_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_var_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Parse the inside of a `${...}` reference. Accepts `VAR` and
/// `env:VAR`; returns the variable name if well-formed.
fn parse_ref(inner: &str) -> Option<&str> {
    let name = inner.strip_prefix("env:").unwrap_or(inner);
    let bytes = name.as_bytes();
    if bytes.is_empty() || !is_var_start(bytes[0]) || !bytes[1..].iter().all(|&b| is_var_char(b)) {
        return None;
    }
    Some(name)
}

/// Expand `${VAR}` / `${env:VAR}` references in one string via `lookup`.
/// Unresolved or malformed references stay literal.
pub fn expand_env_in_str(input: &str, lookup: &dyn Fn(&str) -> Option<String>) -> String {
    let mut out = String::with_capacity(input.len());
    let bytes = input.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'$'
            && bytes.get(i + 1) == Some(&b'{')
            && let Some(close) = input[i + 2..].find('}')
        {
            {
                let inner = &input[i + 2..i + 2 + close];
                match parse_ref(inner) {
                    Some(name) => {
                        match lookup(name) {
                            Some(value) => out.push_str(&value),
                            None => out.push_str(&input[i..=i + 2 + close]),
                        }
                        i += 2 + close + 1;
                        continue;
                    }
                    None => {
                        out.push_str(&input[i..=i + 2 + close]);
                        i += 2 + close + 1;
                        continue;
                    }
                }
            }
        }
        // Push one full UTF-8 char to stay on char boundaries.
        let ch_len = utf8_len(bytes[i]);
        out.push_str(&input[i..i + ch_len]);
        i += ch_len;
    }
    out
}

fn utf8_len(first: u8) -> usize {
    if first < 0x80 {
        1
    } else if first >> 5 == 0b110 {
        2
    } else if first >> 4 == 0b1110 {
        3
    } else {
        4
    }
}

/// Recursively expand env refs in string *values* (keys untouched).
pub fn expand_env_refs(value: &Value, lookup: &dyn Fn(&str) -> Option<String>) -> Value {
    match value {
        Value::String(s) => Value::String(expand_env_in_str(s, lookup)),
        Value::Array(items) => {
            Value::Array(items.iter().map(|v| expand_env_refs(v, lookup)).collect())
        }
        Value::Object(map) => {
            let mut out = Map::with_capacity(map.len());
            for (k, v) in map {
                out.insert(k.clone(), expand_env_refs(v, lookup));
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

/// Collect every env ref name used in string values (for signatures).
pub fn collect_env_refs(value: &Value, into: &mut Vec<String>) {
    match value {
        Value::String(s) => collect_refs_in_str(s, into),
        Value::Array(items) => items.iter().for_each(|v| collect_env_refs(v, into)),
        Value::Object(map) => map.values().for_each(|v| collect_env_refs(v, into)),
        _ => {}
    }
}

fn collect_refs_in_str(s: &str, into: &mut Vec<String>) {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'$'
            && bytes.get(i + 1) == Some(&b'{')
            && let Some(close) = s[i + 2..].find('}')
        {
            {
                let inner = &s[i + 2..i + 2 + close];
                if let Some(name) = parse_ref(inner) {
                    into.push(name.to_string());
                }
                i += 2 + close + 1;
                continue;
            }
        }
        i += 1;
    }
}

/// Snapshot of what each referenced env var currently resolves to.
pub fn env_ref_snapshot(
    value: &Value,
    lookup: &dyn Fn(&str) -> Option<String>,
) -> BTreeMap<String, Option<String>> {
    let mut names = Vec::new();
    collect_env_refs(value, &mut names);
    names.sort();
    names.dedup();
    names
        .into_iter()
        .map(|n| {
            let v = lookup(&n);
            (n, v)
        })
        .collect()
}

// ---- signature ----------------------------------------------------------

/// Content signature over layers + env-ref snapshot. Equal signatures
/// mean a reload would produce the same expanded value; any layer edit
/// or referenced-env rotation changes it. The hash is process-local
/// (std hasher) — it is a reload detector, not a persisted fingerprint.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ConfigSignature {
    hash: u64,
    layer_count: usize,
}

impl ConfigSignature {
    pub fn layer_count(&self) -> usize {
        self.layer_count
    }

    /// Fold an extra input hash (managed-scope contents) into a copy.
    /// Same-crate backends only; the layer count stays the trait count
    /// because an overlay is not a regular layer.
    pub(crate) fn combine(&self, extra: u64) -> Self {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        self.hash(&mut hasher);
        extra.hash(&mut hasher);
        ConfigSignature {
            hash: hasher.finish(),
            layer_count: self.layer_count,
        }
    }
}

/// Compute the signature for raw (unexpanded) merged layers.
pub fn compute_signature(
    layers: &[Value],
    lookup: &dyn Fn(&str) -> Option<String>,
) -> Result<ConfigSignature, ConfigError> {
    let merged = merge_layers(layers)?;
    let snapshot = env_ref_snapshot(&merged, lookup);
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    layers.len().hash(&mut hasher);
    for layer in layers {
        // Canonical JSON: Value::Object is a BTreeMap, so this is stable.
        serde_json::to_string(layer)
            .unwrap_or_default()
            .hash(&mut hasher);
    }
    snapshot.hash(&mut hasher);
    Ok(ConfigSignature {
        hash: hasher.finish(),
        layer_count: layers.len(),
    })
}

// ---- store trait --------------------------------------------------------

/// A layered config source. Implementations supply raw layers (lowest
/// precedence first); merging, expansion and signature rules live here
/// so every backend behaves identically.
/// Shared env lookup for `${...}` expansion.
pub type EnvLookup = Arc<dyn Fn(&str) -> Option<String> + Send + Sync>;

pub trait ConfigStore: Send + Sync {
    /// Raw layers, lowest precedence first (defaults < profile < local).
    fn layers(&self) -> Result<Vec<Value>, ConfigError>;

    /// Env lookup used for `${...}` expansion. Default: process env.
    fn env_lookup(&self) -> EnvLookup {
        Arc::new(|name: &str| std::env::var(name).ok())
    }

    /// Fresh merge + expansion. Does not touch any last-good cache.
    fn load_merged(&self) -> Result<Value, ConfigError> {
        let layers = self.layers()?;
        let merged = merge_layers(&layers)?;
        let lookup = self.env_lookup();
        Ok(expand_env_refs(&merged, &*lookup))
    }

    /// Signature over current layers + env snapshot.
    fn signature(&self) -> Result<ConfigSignature, ConfigError> {
        let layers = self.layers()?;
        let lookup = self.env_lookup();
        compute_signature(&layers, &*lookup)
    }

    fn layer_count(&self) -> usize {
        self.layers().map(|l| l.len()).unwrap_or(0)
    }
}

/// In-memory [`ConfigStore`] for tests and Wave 0 consumers.
/// Layers can be swapped at runtime; the signature tracks the change.
pub struct InMemoryConfigStore {
    inner: RwLock<InMemoryInner>,
}

struct InMemoryInner {
    layers: Vec<Value>,
    env: EnvLookup,
}

impl InMemoryConfigStore {
    /// Layers lowest-precedence first; env refs resolve via process env.
    pub fn new(layers: Vec<Value>) -> Self {
        InMemoryConfigStore {
            inner: RwLock::new(InMemoryInner {
                layers,
                env: Arc::new(|name: &str| std::env::var(name).ok()),
            }),
        }
    }

    /// Layers with an injected env lookup (tests, scoped resolution).
    pub fn with_env_lookup(
        layers: Vec<Value>,
        lookup: impl Fn(&str) -> Option<String> + Send + Sync + 'static,
    ) -> Self {
        InMemoryConfigStore {
            inner: RwLock::new(InMemoryInner {
                layers,
                env: Arc::new(lookup),
            }),
        }
    }

    /// Convenience: defaults < profile < local.
    pub fn layered(defaults: Value, profile: Value, local: Value) -> Self {
        InMemoryConfigStore::new(vec![defaults, profile, local])
    }

    pub fn set_layers(&self, layers: Vec<Value>) {
        self.inner
            .write()
            .expect("config store lock poisoned")
            .layers = layers;
    }

    pub fn set_layer(&self, index: usize, value: Value) -> Result<(), ConfigError> {
        let mut inner = self.inner.write().expect("config store lock poisoned");
        match inner.layers.get_mut(index) {
            Some(slot) => {
                *slot = value;
                Ok(())
            }
            None => Err(ConfigError::LayerOutOfRange {
                index,
                len: inner.layers.len(),
            }),
        }
    }

    pub fn push_layer(&self, value: Value) {
        self.inner
            .write()
            .expect("config store lock poisoned")
            .layers
            .push(value);
    }
}

impl ConfigStore for InMemoryConfigStore {
    fn layers(&self) -> Result<Vec<Value>, ConfigError> {
        Ok(self
            .inner
            .read()
            .expect("config store lock poisoned")
            .layers
            .clone())
    }

    fn env_lookup(&self) -> EnvLookup {
        Arc::clone(&self.inner.read().expect("config store lock poisoned").env)
    }
}

// ---- last-good cache ------------------------------------------------------

/// Outcome of a successful [`ConfigCache::reload`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReloadOutcome {
    /// True when the signature changed and the value was reloaded.
    pub changed: bool,
}

/// Signature cache with last-good fallback over any [`ConfigStore`].
///
/// - [`get`](ConfigCache::get) returns the cached value while the
///   signature is unchanged; on a failed reload it returns the last-good
///   value and records the error (see [`last_error`](ConfigCache::last_error)).
///   With no last-good yet, the error propagates.
/// - [`reload`](ConfigCache::reload) returns `Err` on failure but keeps
///   the previous value; callers that prefer serve-stale use `get`.
pub struct ConfigCache<S: ConfigStore> {
    store: S,
    state: RwLock<CacheState>,
}

struct CacheState {
    last_good: Option<(Value, ConfigSignature)>,
    last_error: Option<String>,
}

impl<S: ConfigStore> ConfigCache<S> {
    pub fn new(store: S) -> Self {
        ConfigCache {
            store,
            state: RwLock::new(CacheState {
                last_good: None,
                last_error: None,
            }),
        }
    }

    pub fn store(&self) -> &S {
        &self.store
    }

    pub fn into_store(self) -> S {
        self.store
    }

    /// The last successfully loaded (expanded) value, if any.
    pub fn current(&self) -> Option<Value> {
        self.state
            .read()
            .expect("config cache lock poisoned")
            .last_good
            .as_ref()
            .map(|(v, _)| v.clone())
    }

    /// Message of the most recent failed load/reload, if any. Cleared by
    /// the next successful reload that changes the value.
    pub fn last_error(&self) -> Option<String> {
        self.state
            .read()
            .expect("config cache lock poisoned")
            .last_error
            .clone()
    }

    /// Serve the config: cached while the signature matches, freshly
    /// loaded after a change, last-good (with the error recorded) when
    /// the reload fails. Errors only propagate before the first success.
    pub fn get(&self) -> Result<Value, ConfigError> {
        let sig = match self.store.signature() {
            Ok(sig) => sig,
            Err(err) => {
                let mut state = self.state.write().expect("config cache lock poisoned");
                state.last_error = Some(err.to_string());
                return match &state.last_good {
                    Some((value, _)) => Ok(value.clone()),
                    None => Err(err),
                };
            }
        };
        {
            let state = self.state.read().expect("config cache lock poisoned");
            if let Some((value, cached_sig)) = &state.last_good
                && *cached_sig == sig
            {
                return Ok(value.clone());
            }
        }
        match self.store.load_merged() {
            Ok(value) => {
                let mut state = self.state.write().expect("config cache lock poisoned");
                state.last_good = Some((value.clone(), sig));
                state.last_error = None;
                Ok(value)
            }
            Err(err) => {
                let mut state = self.state.write().expect("config cache lock poisoned");
                state.last_error = Some(err.to_string());
                match &state.last_good {
                    Some((value, _)) => Ok(value.clone()),
                    None => Err(err),
                }
            }
        }
    }

    /// Reload iff the signature changed. `Ok(changed=false)` means the
    /// cached value is still current. On failure returns `Err` and
    /// keeps the previous value untouched.
    pub fn reload(&self) -> Result<ReloadOutcome, ConfigError> {
        let sig = match self.store.signature() {
            Ok(sig) => sig,
            Err(err) => {
                let mut state = self.state.write().expect("config cache lock poisoned");
                state.last_error = Some(err.to_string());
                return Err(err);
            }
        };
        {
            let state = self.state.read().expect("config cache lock poisoned");
            if let Some((_, cached_sig)) = &state.last_good
                && *cached_sig == sig
            {
                return Ok(ReloadOutcome { changed: false });
            }
        }
        match self.store.load_merged() {
            Ok(value) => {
                let mut state = self.state.write().expect("config cache lock poisoned");
                state.last_good = Some((value, sig));
                state.last_error = None;
                Ok(ReloadOutcome { changed: true })
            }
            Err(err) => {
                let mut state = self.state.write().expect("config cache lock poisoned");
                state.last_error = Some(err.to_string());
                Err(err)
            }
        }
    }
}

// ---- migration stub -------------------------------------------------------

/// Read the `_config_version` stamp. A missing stamp reads as `0`
/// (unversioned); a non-integer stamp is an error.
pub fn read_config_version(value: &Value) -> Result<u32, ConfigError> {
    match value.get("_config_version") {
        None | Some(Value::Null) => Ok(0),
        Some(Value::Number(n)) => match n.as_u64() {
            Some(v) if v <= u32::MAX as u64 => Ok(v as u32),
            _ => Err(ConfigError::InvalidShape {
                message: format!("_config_version must be a non-negative integer, got {n}"),
            }),
        },
        Some(other) => Err(ConfigError::InvalidShape {
            message: format!(
                "_config_version must be an integer, got {}",
                kind_name(other)
            ),
        }),
    }
}

/// Migration gate (Wave 2-E). The returned stamp is migratable:
/// - `MIN_SUPPORTED_CONFIG_VERSION..=CURRENT`: run the ladder.
/// - `0` (unversioned: stamp missing or null — Wave 0 reads both as `0`):
///   legacy-key steps only, then stamped current. Deviation from Python:
///   an explicit `_config_version: 0` is floor-refused there; here it reads
///   as unversioned, as in Wave 0.
/// - Below the floor (non-zero) or above `CURRENT`: unsupported — callers
///   must not write the file back.
pub fn check_migration_supported(value: &Value) -> Result<u32, ConfigError> {
    let found = read_config_version(value)?;
    if found > CURRENT_CONFIG_VERSION || (found != 0 && found < MIN_SUPPORTED_CONFIG_VERSION) {
        return Err(ConfigError::UnsupportedVersion {
            found,
            min: MIN_SUPPORTED_CONFIG_VERSION,
            current: CURRENT_CONFIG_VERSION,
        });
    }
    Ok(found)
}

/// One step of the config migration ladder. Steps transform a private
/// clone; the runner ([`migrations::run_migrations`]) only keeps a step's
/// changes when it returns `Ok`, and queues its effects via
/// [`apply_with_effects`](ConfigMigration::apply_with_effects) for the
/// caller to run after every step has succeeded (effects-before-commit).
pub trait ConfigMigration: Send + Sync {
    fn source_version(&self) -> u32;
    fn target_version(&self) -> u32;
    fn apply(&self, config: &mut Value) -> Result<(), ConfigError>;

    /// Apply, optionally queueing deferred effects (file/env side effects
    /// the caller runs once, in order, after all steps succeed). The
    /// default delegates to [`apply`](ConfigMigration::apply).
    fn apply_with_effects(
        &self,
        config: &mut Value,
        _effects: &mut Vec<migrations::MigrationEffect>,
    ) -> Result<(), ConfigError> {
        self.apply(config)
    }
}

// ---- dotenv layer -----------------------------------------------------------

/// Parse `.env` text into a literal map (moved from
/// `hermes-agent`'s profile parser so managed credential bytes stay
/// byte-identical too): a leading BOM is stripped, blank and `#`
/// comment lines are skipped, an `export ` prefix is accepted, keys
/// are trimmed, and duplicate keys are last-wins within the file. A
/// malformed line (no `=`, invalid key, unterminated quote, unknown
/// escape, or trailing junk after an unquoted value) is skipped on
/// its own — the rest of the file still parses.
///
/// This deliberately does NOT use `dotenvy` (the parser behind
/// [`parse_dotenv_layer`]): `dotenvy` substitutes `$VAR`/`${VAR}`
/// references from the live process environment before falling back
/// to earlier lines in the same file, so in the multi-profile daemon
/// one profile's `.env` value could be silently rewritten from
/// another profile's ambient env. Here `$` is an ordinary character
/// everywhere — single-quoted, double-quoted, and unquoted values
/// all stay literal. Quote and escape handling otherwise mirrors
/// `dotenvy`'s value grammar: single quotes are fully literal,
/// double quotes process `\\`, `\'`, `\"`, `\$`, `\ ` and `\n`
/// escapes, and an unquoted value ends at the first whitespace (only
/// a trailing `#` comment may follow). Values are single-line; a
/// quote left open at end of line makes that line malformed.
pub fn parse_literal_dotenv(text: &str) -> HashMap<String, String> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut out = HashMap::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut rest = line;
        if let Some(after_export) = rest.strip_prefix("export")
            && after_export.starts_with(|c: char| c.is_whitespace())
        {
            rest = after_export.trim_start();
        }
        let Some((key, raw_value)) = rest.split_once('=') else {
            continue;
        };
        let key = key.trim();
        let valid_key = !key.is_empty()
            && key
                .chars()
                .all(|c| c.is_alphanumeric() || matches!(c, '_' | '.' | '-'));
        if !valid_key {
            continue;
        }
        if let Some(value) = parse_literal_dotenv_value(raw_value.trim_start()) {
            out.insert(key.to_owned(), value);
        }
    }
    out
}

/// One `.env` value under the grammar in [`parse_literal_dotenv`]
/// (`raw` already left-trimmed; leading whitespace before a quote
/// is not part of the value). `None` marks the line malformed.
fn parse_literal_dotenv_value(raw: &str) -> Option<String> {
    let mut strong_quote = false;
    let mut weak_quote = false;
    let mut escaped = false;
    let mut expecting_end = false;
    let mut output = String::new();
    for c in raw.chars() {
        if expecting_end {
            if c == ' ' || c == '\t' {
                continue;
            } else if c == '#' {
                break;
            } else {
                return None;
            }
        } else if escaped {
            match c {
                '\\' | '\'' | '"' | '$' | ' ' => output.push(c),
                'n' => output.push('\n'),
                _ => return None,
            }
            escaped = false;
        } else if strong_quote {
            if c == '\'' {
                strong_quote = false;
            } else {
                output.push(c);
            }
        } else if weak_quote {
            if c == '"' {
                weak_quote = false;
            } else if c == '\\' {
                escaped = true;
            } else {
                output.push(c);
            }
        } else if c == '\'' {
            strong_quote = true;
        } else if c == '"' {
            weak_quote = true;
        } else if c == '\\' {
            escaped = true;
        } else if c == ' ' || c == '\t' {
            expecting_end = true;
        } else {
            output.push(c);
        }
    }
    if strong_quote || weak_quote || escaped {
        None
    } else {
        Some(output)
    }
}

/// Parse `.env` text into an ordered map via `dotenvy` primitives.
/// A leading BOM is stripped first. Later duplicates win (Wave 0
/// simplification; Python's ordered custom parser is Wave 2-E).
pub fn parse_dotenv_layer(text: &str) -> Result<HashMap<String, String>, ConfigError> {
    let stripped = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut out = HashMap::new();
    for (index, item) in dotenvy::from_read_iter(stripped.as_bytes()).enumerate() {
        match item {
            Ok((key, value)) => {
                out.insert(key, value);
            }
            Err(e) => {
                return Err(ConfigError::Dotenv {
                    line: index + 1,
                    message: e.to_string(),
                });
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn lookup_from(map: HashMap<String, String>) -> impl Fn(&str) -> Option<String> {
        move |name: &str| map.get(name).cloned()
    }

    #[test]
    fn deep_merge_recurses_and_keeps_siblings() {
        let base = json!({"agent": {"max_turns": null, "timeout": 1800}, "model": ""});
        let over = json!({"agent": {"max_turns": 150}});
        let merged = deep_merge(&base, &over);
        assert_eq!(merged["agent"]["max_turns"], json!(150));
        assert_eq!(merged["agent"]["timeout"], json!(1800));
        assert_eq!(merged["model"], json!(""));
        // Inputs untouched.
        assert_eq!(base["agent"]["max_turns"], Value::Null);
    }

    #[test]
    fn null_over_section_is_ignored_but_null_leaf_replaces() {
        // Python #58277: `terminal:` (null) must not wipe the section.
        let base = json!({"terminal": {"backend": "local"}, "model": "x"});
        let over = json!({"terminal": null, "model": null});
        let merged = deep_merge(&base, &over);
        assert_eq!(merged["terminal"]["backend"], json!("local"));
        assert_eq!(merged["model"], Value::Null);
    }

    #[test]
    fn non_dict_overlay_replaces_dict() {
        let merged = deep_merge(&json!({"a": {"b": 1}}), &json!({"a": [1, 2]}));
        assert_eq!(merged["a"], json!([1, 2]));
    }

    #[test]
    fn layered_defaults_profile_local_precedence() {
        let defaults = json!({"agent": {"max_turns": null, "timeout": 1800}, "model": "def"});
        let profile = json!({"agent": {"max_turns": 100}});
        let local = json!({"model": "local-model"});
        let store = InMemoryConfigStore::layered(defaults, profile, local);
        let merged = store.load_merged().unwrap();
        assert_eq!(merged["agent"]["max_turns"], json!(100));
        assert_eq!(merged["agent"]["timeout"], json!(1800));
        assert_eq!(merged["model"], json!("local-model"));
    }

    #[test]
    fn non_mapping_layer_is_error() {
        let store = InMemoryConfigStore::new(vec![json!({"a": 1}), json!([1, 2])]);
        match store.load_merged() {
            Err(ConfigError::NonMappingLayer {
                layer: 1,
                found: "array",
            }) => {}
            other => panic!("expected NonMappingLayer, got {other:?}"),
        }
        // Null layer is an empty layer, not an error.
        let store = InMemoryConfigStore::new(vec![Value::Null, json!({"a": 1})]);
        assert_eq!(store.load_merged().unwrap()["a"], json!(1));
    }

    #[test]
    fn expansion_resolves_var_and_env_prefix() {
        let lookup = lookup_from(HashMap::from([
            ("MY_KEY".into(), "secret-value".into()),
            ("HOST".into(), "example.com".into()),
        ]));
        assert_eq!(expand_env_in_str("k=${MY_KEY}", &lookup), "k=secret-value");
        assert_eq!(expand_env_in_str("${env:HOST}", &lookup), "example.com");
        assert_eq!(
            expand_env_in_str("${MY_KEY}:${HOST}", &lookup),
            "secret-value:example.com"
        );
    }

    #[test]
    fn expansion_leaves_unresolved_and_malformed_literal() {
        let lookup = lookup_from(HashMap::new());
        assert_eq!(expand_env_in_str("${MISSING}", &lookup), "${MISSING}");
        assert_eq!(
            expand_env_in_str("${env:MISSING}", &lookup),
            "${env:MISSING}"
        );
        assert_eq!(expand_env_in_str("${}", &lookup), "${}");
        assert_eq!(expand_env_in_str("${1BAD}", &lookup), "${1BAD}");
        assert_eq!(expand_env_in_str("${UNCLOSED", &lookup), "${UNCLOSED");
        assert_eq!(expand_env_in_str("$VAR", &lookup), "$VAR");
        assert_eq!(expand_env_in_str("cost is $5", &lookup), "cost is $5");
    }

    #[test]
    fn expansion_touches_values_not_keys() {
        let lookup = lookup_from(HashMap::from([("K".into(), "v".into())]));
        let v = json!({"${K}": "${K}", "list": ["${K}", 42, true]});
        let out = expand_env_refs(&v, &lookup);
        assert_eq!(out["${K}"], json!("v"));
        assert_eq!(out["list"], json!(["v", 42, true]));
    }

    #[test]
    fn unicode_values_expand_without_panic() {
        let lookup = lookup_from(HashMap::from([("K".into(), "✓".into())]));
        assert_eq!(
            expand_env_in_str("héllo ${K} wörld", &lookup),
            "héllo ✓ wörld"
        );
    }

    #[test]
    fn signature_changes_on_layer_edit_and_env_rotation() {
        let env = Arc::new(RwLock::new(HashMap::from([(
            "K".to_string(),
            "one".to_string(),
        )])));
        let lookup = {
            let env = Arc::clone(&env);
            move |name: &str| env.read().unwrap().get(name).cloned()
        };
        let store = InMemoryConfigStore::with_env_lookup(vec![json!({"a": "${K}"})], lookup);
        let sig1 = store.signature().unwrap();
        assert_eq!(store.signature().unwrap(), sig1);
        // Env rotation alone must move the signature.
        env.write().unwrap().insert("K".into(), "two".into());
        let sig2 = store.signature().unwrap();
        assert_ne!(sig1, sig2);
        assert_eq!(sig2.layer_count(), 1);
        // Layer edit moves it too.
        store.set_layer(0, json!({"a": "static"})).unwrap();
        assert_ne!(store.signature().unwrap(), sig2);
    }

    #[test]
    fn cache_reload_reports_changed_then_unchanged() {
        let store = InMemoryConfigStore::new(vec![json!({"a": 1})]);
        let cache = ConfigCache::new(store);
        assert!(cache.current().is_none());
        let first = cache.reload().unwrap();
        assert!(first.changed);
        let second = cache.reload().unwrap();
        assert!(!second.changed);
        assert_eq!(cache.current().unwrap()["a"], json!(1));
        cache.store().set_layer(0, json!({"a": 2})).unwrap();
        assert!(cache.reload().unwrap().changed);
        assert_eq!(cache.get().unwrap()["a"], json!(2));
    }

    #[test]
    fn failed_reload_keeps_last_good_and_reports() {
        let store = InMemoryConfigStore::new(vec![json!({"a": 1})]);
        let cache = ConfigCache::new(store);
        cache.get().unwrap();
        // Break the store: non-mapping layer.
        cache.store().set_layer(0, json!([1, 2, 3])).unwrap();
        let err = cache.reload().unwrap_err();
        assert!(matches!(err, ConfigError::NonMappingLayer { .. }));
        // Previous value survives; error is observable.
        assert_eq!(cache.current().unwrap()["a"], json!(1));
        assert!(cache.last_error().unwrap().contains("mapping"));
        // get() serves stale last-good instead of erroring.
        assert_eq!(cache.get().unwrap()["a"], json!(1));
        // Fix the layer: reload succeeds and clears the error.
        cache.store().set_layer(0, json!({"a": 9})).unwrap();
        assert!(cache.reload().unwrap().changed);
        assert_eq!(cache.current().unwrap()["a"], json!(9));
        assert!(cache.last_error().is_none());
    }

    #[test]
    fn first_load_failure_propagates_without_last_good() {
        // A store whose layers cannot merge: signature fails first.
        let failing = InMemoryConfigStore::new(vec![json!("scalar")]);
        let cache = ConfigCache::new(failing);
        assert!(cache.get().is_err());
        assert!(cache.current().is_none());
    }

    #[test]
    fn set_layer_out_of_range_errors() {
        let store = InMemoryConfigStore::new(vec![json!({})]);
        assert!(matches!(
            store.set_layer(5, json!({})),
            Err(ConfigError::LayerOutOfRange { index: 5, len: 1 })
        ));
    }

    #[test]
    fn version_reading_and_migration_gate() {
        assert_eq!(read_config_version(&json!({})).unwrap(), 0);
        assert_eq!(
            read_config_version(&json!({"_config_version": 57})).unwrap(),
            57
        );
        assert!(matches!(
            read_config_version(&json!({"_config_version": "57"})),
            Err(ConfigError::InvalidShape { .. })
        ));
        assert!(matches!(
            read_config_version(&json!({"_config_version": -1})),
            Err(ConfigError::InvalidShape { .. })
        ));
        assert_eq!(
            check_migration_supported(&json!({"_config_version": 57})).unwrap(),
            57
        );
        assert!(matches!(
            check_migration_supported(&json!({"_config_version": 11})),
            Err(ConfigError::UnsupportedVersion { found: 11, .. })
        ));
        assert!(matches!(
            check_migration_supported(&json!({"_config_version": 62})),
            Err(ConfigError::UnsupportedVersion { found: 62, .. })
        ));
        // Wave 2-E: in-range stamps and unversioned docs are migratable.
        assert_eq!(
            check_migration_supported(&json!({"_config_version": 30})).unwrap(),
            30
        );
        assert_eq!(check_migration_supported(&json!({})).unwrap(), 0);
    }

    #[test]
    fn bom_yaml_fixture_merges_like_plain() {
        let plain =
            hermes_yaml::parse_yaml_to_value("model: m\nagent:\n  max_turns: 10\n").unwrap();
        let bom = hermes_yaml::parse_yaml_to_value("\u{feff}model: m\nagent:\n  max_turns: 10\n")
            .unwrap();
        assert_eq!(plain, bom);
        let store = InMemoryConfigStore::new(vec![plain, bom]);
        assert_eq!(
            store.load_merged().unwrap()["agent"]["max_turns"],
            json!(10)
        );
    }

    #[test]
    fn long_values_survive_merge_expand_emit_unclipped() {
        // Clipping fixture: >4000-char value, no truncation anywhere.
        let long = "y".repeat(4500);
        let layer = json!({"blob": long, "ref": "${K}"});
        let lookup = lookup_from(HashMap::from([("K".into(), "v".into())]));
        let store =
            InMemoryConfigStore::with_env_lookup(vec![json!({"blob": "short"}), layer], lookup);
        let merged = store.load_merged().unwrap();
        assert_eq!(merged["blob"].as_str().unwrap().len(), 4500);
        assert_eq!(merged["ref"], json!("v"));
        let text = hermes_yaml::emit_yaml(&merged).unwrap();
        let back = hermes_yaml::parse_yaml_to_value(&text).unwrap();
        assert_eq!(back, merged);
    }

    #[test]
    fn dotenv_layer_parses_and_strips_bom() {
        let parsed = parse_dotenv_layer("A=1\nB=two\n# comment\nC=\"quoted val\"\n").unwrap();
        assert_eq!(parsed.get("A").unwrap(), "1");
        assert_eq!(parsed.get("B").unwrap(), "two");
        assert_eq!(parsed.get("C").unwrap(), "quoted val");
        let bom = parse_dotenv_layer("\u{feff}A=1\n").unwrap();
        assert_eq!(bom.get("A").unwrap(), "1");
    }

    #[test]
    fn tempdir_round_trip_yaml_file_via_store() {
        // Throwaway own-dir file only; never a Python/profile home.
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("config.yaml");
        let text = "model: from-file\nlimits:\n  max_turns: 7\n";
        std::fs::write(&path, text).unwrap();
        let raw = std::fs::read_to_string(&path).unwrap();
        let layer = hermes_yaml::parse_yaml_to_value(&raw).unwrap();
        let store =
            InMemoryConfigStore::new(vec![json!({"model": "", "limits": {"timeout": 3}}), layer]);
        let merged = store.load_merged().unwrap();
        assert_eq!(merged["model"], json!("from-file"));
        assert_eq!(merged["limits"]["max_turns"], json!(7));
        assert_eq!(merged["limits"]["timeout"], json!(3));
    }

    #[test]
    fn yaml_parse_failure_surfaces_as_config_error() {
        let err = hermes_yaml::parse_yaml_to_value("a: [unclosed\n").unwrap_err();
        let cfg_err: ConfigError = err.into();
        assert!(matches!(cfg_err, ConfigError::Yaml(YamlError::Parse(_))));
    }

    #[test]
    fn concurrent_reads_are_consistent() {
        let store = Arc::new(InMemoryConfigStore::new(vec![json!({"a": 1})]));
        let counter = Arc::new(AtomicUsize::new(0));
        let mut handles = Vec::new();
        for _ in 0..4 {
            let store = Arc::clone(&store);
            let counter = Arc::clone(&counter);
            handles.push(std::thread::spawn(move || {
                for _ in 0..50 {
                    assert_eq!(store.load_merged().unwrap()["a"], json!(1));
                    counter.fetch_add(1, Ordering::SeqCst);
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(counter.load(Ordering::SeqCst), 200);
    }

    #[test]
    fn default_config_matches_upstream_shape() {
        let d = default_config();
        assert_eq!(d["model"], json!(""));
        assert_eq!(d["terminal"]["backend"], json!("local"));
        assert_eq!(d["database"]["journal_mode"], json!("wal"));
        assert_eq!(d["_config_version"], json!(61));
        assert!(d.as_object().unwrap().len() >= 100);
    }

    #[test]
    fn merge_with_defaults_under_file_wins_and_sections_survive_null() {
        let merged = merge_with_defaults_under(&json!({
            "terminal": {"backend": "docker"},
            "database": {"journal_mode": "delete"},
            "agent": null,
        }));
        assert_eq!(merged["terminal"]["backend"], json!("docker"));
        assert_eq!(merged["database"]["journal_mode"], json!("delete"));
        // Sibling defaults survive a partial override.
        assert_eq!(
            merged["terminal"]["cwd"],
            default_config()["terminal"]["cwd"]
        );
        // A null section never wipes the defaults section.
        assert_eq!(merged["agent"], default_config()["agent"]);
        // Untouched defaults are present.
        assert_eq!(merged["model"], json!(""));
    }

    #[test]
    fn file_store_with_default_config_merges_without_rewriting() {
        let dir = tempfile::tempdir().unwrap();
        let profile = dir.path().join("config.yaml");
        let original = "terminal:\n  backend: docker\n";
        std::fs::write(&profile, original).unwrap();
        let store = FileConfigStore::with_default_config(&profile);
        let merged = store.load_merged().unwrap();
        assert_eq!(merged["terminal"]["backend"], json!("docker"));
        assert_eq!(merged["database"]["journal_mode"], json!("wal"));
        // Read boundary only: file contents unchanged.
        assert_eq!(std::fs::read_to_string(&profile).unwrap(), original);
    }
}
