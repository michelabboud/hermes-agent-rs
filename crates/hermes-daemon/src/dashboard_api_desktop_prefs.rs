//! Machine-level UI preferences HTTP contract (`GET`/`PATCH /api/ui-preferences`).
//!
//! Mirrors upstream Python (`hermes_cli/ui_preferences.py`,
//! `hermes_cli/web_routers/ui_preferences.py`) and Electron
//! (`apps/desktop/electron/ui-preferences.ts`,
//! `apps/shared/src/ui-preferences-merge.ts`).
//!
//! One JSON document (`ui-preferences.json`) sits at the machine root
//! (`root_of(&state)`), never per profile, so `?profile=` is ignored by design.
//! Writers coordinate through the shared `<store>.lock` directory lock whose
//! `owner` file holds `<pid>-<16-hex>` and replace the document atomically via
//! a sibling temp file + sync + rename (mode `0600`).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, Weak};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::dashboard_api::{DashboardState, bad, root_of, server_err};

/// Store filename beside the machine's root Hermes home.
pub const STORE_NAME: &str = "ui-preferences.json";
/// Accepted Desktop/Webapp preference key prefixes.
pub const KEY_PREFIXES: &[&str] = &["hermes.desktop.", "hermes-desktop-", "hermes-onboarding-"];
/// Maximum preference key length in Unicode scalar values (Python `len()`).
pub const MAX_KEY_CHARS: usize = 256;
/// Maximum single preference value length in Unicode scalar values (256 Ki).
pub const MAX_VALUE_CHARS: usize = 256 * 1024;
/// Maximum number of stored keys.
pub const MAX_KEYS: usize = 512;
/// Maximum total stored characters across all keys and values (2 Mi).
pub const MAX_TOTAL_CHARS: usize = 2 * 1024 * 1024;
/// Maximum time to wait for `<store>.lock`.
pub const LOCK_WAIT: Duration = Duration::from_secs(3);
/// Age after which `<store>.lock` is considered stale.
pub const LOCK_STALE: Duration = Duration::from_secs(10);
/// Poll interval while waiting on `<store>.lock`.
pub const LOCK_POLL: Duration = Duration::from_millis(20);

const STORE_VERSION: i64 = 1;

/// Snapshot returned by `GET` and `PATCH /api/ui-preferences`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PreferencesSnapshot {
    pub exists: bool,
    pub revision: i64,
    pub values: BTreeMap<String, String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub generation: Option<String>,
}

impl PreferencesSnapshot {
    fn missing() -> Self {
        Self {
            exists: false,
            revision: 0,
            values: BTreeMap::new(),
            generation: None,
        }
    }
}

/// Request body accepted by `PATCH /api/ui-preferences`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(default)]
pub struct PreferencesPatch {
    pub values: BTreeMap<String, Option<String>>,
    pub bases: BTreeMap<String, Option<String>>,
    pub seed: bool,
}

/// Typed failure for preference validation, lock contention, or I/O.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PreferencesError {
    #[error("{0}")]
    Invalid(String),
    #[error("{0}")]
    Busy(String),
    #[error("{0}")]
    Io(String),
}

fn error_response(err: PreferencesError) -> Response {
    match err {
        PreferencesError::Invalid(detail) => bad(detail),
        PreferencesError::Busy(detail) => (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(json!({ "detail": detail, "error": "api_error" })),
        )
            .into_response(),
        PreferencesError::Io(detail) => server_err(detail),
    }
}

/// Resolve the machine-level `ui-preferences.json` path.
///
/// Mirrors Python `store_path()` and Electron `uiPreferencesRoot()`: if given
/// `<root>/profiles/<name>`, ascends to `<root>`, then canonicalizes through
/// symlinks (falling back to an absolute path when the root does not exist yet).
pub fn store_path(root: &Path) -> PathBuf {
    let base = match (root.parent(), root.parent().and_then(Path::file_name)) {
        (Some(parent), Some(name)) if name.eq_ignore_ascii_case("profiles") => {
            parent.parent().unwrap_or(root)
        }
        _ => root,
    };
    let resolved = std::fs::canonicalize(base)
        .unwrap_or_else(|_| std::path::absolute(base).unwrap_or_else(|_| base.to_path_buf()));
    resolved.join(STORE_NAME)
}

fn now_unix_ms() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0)
}

fn random_hex_8() -> Result<String, PreferencesError> {
    use ring::rand::{SecureRandom, SystemRandom};
    let mut bytes = [0u8; 8];
    SystemRandom::new()
        .fill(&mut bytes)
        .map_err(|_| PreferencesError::Io("system CSPRNG unavailable".to_owned()))?;
    Ok(bytes.iter().fold(String::with_capacity(16), |mut out, b| {
        use std::fmt::Write;
        let _ = write!(out, "{b:02x}");
        out
    }))
}

fn sanitize_values(raw: Option<&Value>) -> BTreeMap<String, String> {
    let Some(Value::Object(map)) = raw else {
        return BTreeMap::new();
    };
    map.iter()
        .filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_owned())))
        .collect()
}

fn read_store(path: &Path) -> Result<(PreferencesSnapshot, bool), PreferencesError> {
    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(err) if err.kind() == ErrorKind::NotFound => {
            return Ok((PreferencesSnapshot::missing(), false));
        }
        Err(err) => {
            return Err(PreferencesError::Busy(format!(
                "preferences store is unreadable: {err}"
            )));
        }
    };
    let Ok(text) = std::str::from_utf8(&bytes) else {
        return Ok((PreferencesSnapshot::missing(), true));
    };
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let Ok(Value::Object(doc)) = serde_json::from_str::<Value>(text) else {
        return Ok((PreferencesSnapshot::missing(), true));
    };
    let revision = doc.get("revision").and_then(Value::as_i64).unwrap_or(0);
    let generation = doc
        .get("generation")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    let values = sanitize_values(doc.get("values"));
    Ok((
        PreferencesSnapshot {
            exists: true,
            revision,
            values,
            generation: Some(generation),
        },
        false,
    ))
}

/// Read the machine preferences snapshot from `path`.
pub fn read_preferences(path: &Path) -> Result<PreferencesSnapshot, PreferencesError> {
    read_store(path).map(|(snapshot, _)| snapshot)
}

fn validate_key(key: &str) -> Result<(), PreferencesError> {
    if !KEY_PREFIXES.iter().any(|prefix| key.starts_with(prefix))
        || key.chars().count() > MAX_KEY_CHARS
    {
        return Err(PreferencesError::Invalid(format!(
            "unsupported preference key: {key:?}"
        )));
    }
    Ok(())
}

fn validate_map(changes: &BTreeMap<String, Option<String>>) -> Result<(), PreferencesError> {
    for (key, value) in changes {
        validate_key(key)?;
        if let Some(text) = value
            && text.chars().count() > MAX_VALUE_CHARS
        {
            return Err(PreferencesError::Invalid(format!(
                "unsupported value for {key}"
            )));
        }
    }
    Ok(())
}

fn parse_value_map(
    raw: &Value,
    label: &str,
) -> Result<BTreeMap<String, Option<String>>, PreferencesError> {
    let Some(map) = raw.as_object() else {
        return Err(PreferencesError::Invalid(format!(
            "{label} must be an object"
        )));
    };
    let mut out = BTreeMap::new();
    for (key, value) in map {
        validate_key(key)?;
        let parsed = match value {
            Value::Null => None,
            Value::String(text) if text.chars().count() <= MAX_VALUE_CHARS => Some(text.clone()),
            _ => {
                return Err(PreferencesError::Invalid(format!(
                    "unsupported value for {key}"
                )));
            }
        };
        out.insert(key.clone(), parsed);
    }
    Ok(out)
}

fn parse_patch(body: &Value) -> Result<PreferencesPatch, PreferencesError> {
    let Some(obj) = body.as_object() else {
        return Err(PreferencesError::Invalid(
            "preferences patch must be a JSON object".to_owned(),
        ));
    };
    let values = match obj.get("values") {
        None => BTreeMap::new(),
        Some(raw) => parse_value_map(raw, "values")?,
    };
    let bases = match obj.get("bases") {
        None => BTreeMap::new(),
        Some(raw) => parse_value_map(raw, "bases")?,
    };
    let seed = match obj.get("seed") {
        None => false,
        Some(Value::Bool(flag)) => *flag,
        Some(_) => {
            return Err(PreferencesError::Invalid(
                "seed must be a boolean".to_owned(),
            ));
        }
    };
    Ok(PreferencesPatch {
        values,
        bases,
        seed,
    })
}

// ---- three-way JSON rebase ---------------------------------------------------

enum JsonSide {
    Absent,
    Unmergeable,
    Array(Vec<Value>),
    Object(Map<String, Value>),
}

impl JsonSide {
    fn is_array(&self) -> bool {
        matches!(self, Self::Array(_))
    }
}

fn parse_json_container(raw: Option<&str>) -> JsonSide {
    let Some(raw) = raw else {
        return JsonSide::Absent;
    };
    match serde_json::from_str::<Value>(raw) {
        Ok(Value::Array(items)) => JsonSide::Array(items),
        Ok(Value::Object(map)) => JsonSide::Object(map),
        _ => JsonSide::Unmergeable,
    }
}

fn canonical_json(value: &Value) -> String {
    serde_json::to_string(value).unwrap_or_default()
}

fn same_json(left: &Value, right: &Value) -> bool {
    canonical_json(left) == canonical_json(right)
}

fn reordered(
    keys: &[String],
    key_set: &HashSet<&str>,
    base_keys: &[String],
    base_set: &HashSet<&str>,
) -> bool {
    let kept_in_side = keys.iter().filter(|k| base_set.contains(k.as_str()));
    let kept_in_base = base_keys.iter().filter(|k| key_set.contains(k.as_str()));
    !kept_in_side.eq(kept_in_base)
}

fn rebase_list(base: &[Value], theirs: &[Value], mine: &[Value]) -> Vec<Value> {
    let base_keys: Vec<String> = base.iter().map(canonical_json).collect();
    let theirs_keys: Vec<String> = theirs.iter().map(canonical_json).collect();
    let mine_keys: Vec<String> = mine.iter().map(canonical_json).collect();
    let base_set: HashSet<&str> = base_keys.iter().map(String::as_str).collect();
    let theirs_set: HashSet<&str> = theirs_keys.iter().map(String::as_str).collect();
    let mine_set: HashSet<&str> = mine_keys.iter().map(String::as_str).collect();

    let (first, first_keys, second, second_keys) =
        if reordered(&theirs_keys, &theirs_set, &base_keys, &base_set)
            && !reordered(&mine_keys, &mine_set, &base_keys, &base_set)
        {
            (theirs, &theirs_keys, mine, &mine_keys)
        } else {
            (mine, &mine_keys, theirs, &theirs_keys)
        };

    let removed: HashSet<&str> = base_set
        .iter()
        .copied()
        .filter(|k| !theirs_set.contains(k) || !mine_set.contains(k))
        .collect();
    let mut merged = Vec::new();
    let mut merged_set = HashSet::new();
    for (item, key) in first.iter().zip(first_keys.iter()) {
        if !removed.contains(key.as_str()) {
            merged.push(item.clone());
            merged_set.insert(key.as_str());
        }
    }
    for (item, key) in second.iter().zip(second_keys.iter()) {
        if !merged_set.contains(key.as_str()) && !base_set.contains(key.as_str()) {
            merged.push(item.clone());
        }
    }
    merged
}

fn rebase_record(
    base: &Map<String, Value>,
    theirs: &Map<String, Value>,
    mine: &Map<String, Value>,
) -> Map<String, Value> {
    let mut result = theirs.clone();
    let mut seen = HashSet::new();
    for name in base.keys().chain(mine.keys()) {
        if !seen.insert(name.as_str()) {
            continue;
        }
        let changed = match (base.get(name), mine.get(name)) {
            (None, None) => false,
            (Some(b), Some(m)) => !same_json(b, m),
            _ => true,
        };
        if changed {
            if let Some(value) = mine.get(name) {
                result.insert(name.clone(), value.clone());
            } else {
                result.remove(name);
            }
        }
    }
    result
}

fn rebase_write(base: Option<&str>, theirs: Option<&str>, mine: Option<&str>) -> Option<String> {
    if theirs == base {
        return mine.map(str::to_owned);
    }
    let sides = [
        parse_json_container(base),
        parse_json_container(theirs),
        parse_json_container(mine),
    ];
    let Some(shape) = sides.iter().find(|s| !matches!(s, JsonSide::Absent)) else {
        return mine.map(str::to_owned);
    };
    let shape_is_array = shape.is_array();
    if matches!(shape, JsonSide::Unmergeable)
        || sides.iter().any(|s| {
            matches!(s, JsonSide::Unmergeable)
                || (!matches!(s, JsonSide::Absent) && s.is_array() != shape_is_array)
        })
    {
        return mine.map(str::to_owned);
    }
    let [b, t, m] = sides;
    let rebased = if shape_is_array {
        let b_list = match b {
            JsonSide::Array(v) => v,
            _ => Vec::new(),
        };
        let t_list = match t {
            JsonSide::Array(v) => v,
            _ => Vec::new(),
        };
        let m_list = match m {
            JsonSide::Array(v) => v,
            _ => Vec::new(),
        };
        Value::Array(rebase_list(&b_list, &t_list, &m_list))
    } else {
        let b_obj = match b {
            JsonSide::Object(m) => m,
            _ => Map::new(),
        };
        let t_obj = match t {
            JsonSide::Object(m) => m,
            _ => Map::new(),
        };
        let m_obj = match m {
            JsonSide::Object(m) => m,
            _ => Map::new(),
        };
        Value::Object(rebase_record(&b_obj, &t_obj, &m_obj))
    };
    let is_empty = match &rebased {
        Value::Array(items) => items.is_empty(),
        Value::Object(map) => map.is_empty(),
        _ => false,
    };
    if mine.is_none() && is_empty {
        return None;
    }
    Some(canonical_json(&rebased))
}

/// Merge `changes` into `current`, matching Python `hermes_cli/ui_preferences.py::_merge`.
pub fn merge_preferences(
    current: &BTreeMap<String, String>,
    changes: &BTreeMap<String, Option<String>>,
    seed: bool,
    bases: Option<&BTreeMap<String, Option<String>>>,
) -> Result<BTreeMap<String, String>, PreferencesError> {
    let mut values = current.clone();
    for (key, value) in changes {
        if seed {
            // A client's first contact: fill what the store lacks, never overwrite or delete.
            if let Some(text) = value {
                values.entry(key.clone()).or_insert_with(|| text.clone());
            }
            continue;
        }
        let Some(text) = value else {
            values.remove(key);
            continue;
        };
        let next_value = if let Some(base_map) = bases
            && let Some(base_val) = base_map.get(key)
        {
            rebase_write(
                base_val.as_deref(),
                values.get(key).map(String::as_str),
                Some(text.as_str()),
            )
        } else {
            Some(text.clone())
        };
        match next_value {
            None => {
                values.remove(key);
            }
            Some(next) => {
                if next.chars().count() > MAX_VALUE_CHARS {
                    return Err(PreferencesError::Invalid(format!(
                        "unsupported value for {key}"
                    )));
                }
                values.insert(key.clone(), next);
            }
        }
    }
    Ok(values)
}

// ---- cross-process directory lock --------------------------------------------

fn lock_dir_for(path: &Path) -> PathBuf {
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(STORE_NAME);
    path.with_file_name(format!("{file_name}.lock"))
}

fn owner_file(lock_dir: &Path) -> PathBuf {
    lock_dir.join("owner")
}

#[derive(Debug, PartialEq, Eq)]
enum OwnerRead {
    Present(String),
    Missing,
    Unreadable,
}

fn read_owner(lock_dir: &Path) -> OwnerRead {
    match std::fs::read_to_string(owner_file(lock_dir)) {
        Ok(raw) => OwnerRead::Present(raw.strip_prefix('\u{feff}').unwrap_or(&raw).to_owned()),
        Err(err) if err.kind() == ErrorKind::NotFound => OwnerRead::Missing,
        Err(_) => OwnerRead::Unreadable,
    }
}

fn owns(lock_dir: &Path, token: &str) -> bool {
    matches!(read_owner(lock_dir), OwnerRead::Present(current) if current == token)
}

fn is_lock_stale(lock_dir: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(lock_dir) else {
        return false;
    };
    if !meta.is_dir() {
        return false;
    }
    let Ok(modified) = meta.modified() else {
        return false;
    };
    SystemTime::now()
        .duration_since(modified)
        .is_ok_and(|age| age > LOCK_STALE)
}

fn break_if_stale(lock_dir: &Path) {
    if !is_lock_stale(lock_dir) {
        return;
    }
    match read_owner(lock_dir) {
        OwnerRead::Unreadable => {
            // Ambiguous ownership: refuse to break a lock whose owner cannot be verified.
        }
        OwnerRead::Missing => {
            if is_lock_stale(lock_dir) && read_owner(lock_dir) == OwnerRead::Missing {
                let _ = std::fs::remove_dir(lock_dir);
            }
        }
        OwnerRead::Present(expected) => {
            if is_lock_stale(lock_dir) && owns(lock_dir, &expected) {
                let _ = std::fs::remove_file(owner_file(lock_dir));
                let _ = std::fs::remove_dir(lock_dir);
            }
        }
    }
}

fn release_lock(lock_dir: &Path, token: &str) {
    if !owns(lock_dir, token) {
        return;
    }
    let _ = std::fs::remove_file(owner_file(lock_dir));
    let _ = std::fs::remove_dir(lock_dir);
}

fn store_thread_lock(path: &Path) -> Arc<Mutex<()>> {
    static LOCKS: OnceLock<Mutex<HashMap<PathBuf, Weak<Mutex<()>>>>> = OnceLock::new();
    let map = LOCKS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = map.lock().unwrap_or_else(PoisonError::into_inner);
    guard.retain(|_, weak| weak.strong_count() > 0);
    if let Some(existing) = guard.get(path).and_then(Weak::upgrade) {
        return existing;
    }
    let lock = Arc::new(Mutex::new(()));
    guard.insert(path.to_path_buf(), Arc::downgrade(&lock));
    lock
}

fn with_store_lock<T>(
    path: &Path,
    run: impl FnOnce(&dyn Fn() -> bool) -> Result<T, PreferencesError>,
) -> Result<T, PreferencesError> {
    let lock_dir = lock_dir_for(path);
    let token = format!("{}-{}", std::process::id(), random_hex_8()?);
    let deadline = Instant::now() + LOCK_WAIT;
    let thread_lock = store_thread_lock(path);
    let _thread_guard = thread_lock.lock().unwrap_or_else(PoisonError::into_inner);
    loop {
        match std::fs::create_dir(&lock_dir) {
            Ok(()) => break,
            Err(err) if err.kind() == ErrorKind::AlreadyExists => {
                break_if_stale(&lock_dir);
                if Instant::now() > deadline {
                    return Err(PreferencesError::Busy(
                        "preferences store is busy".to_owned(),
                    ));
                }
                std::thread::sleep(LOCK_POLL);
            }
            Err(err) => {
                return Err(PreferencesError::Io(format!(
                    "failed to acquire preferences lock: {err}"
                )));
            }
        }
    }
    let owner_path = owner_file(&lock_dir);
    if let Err(err) = std::fs::write(&owner_path, token.as_bytes()) {
        // Only this process just created `lock_dir`; clean up so a failed owner write does not
        // wedge later writers for LOCK_STALE.
        let _ = std::fs::remove_file(&owner_path);
        let _ = std::fs::remove_dir(&lock_dir);
        return Err(PreferencesError::Io(format!(
            "failed to write preferences lock owner: {err}"
        )));
    }
    let result = run(&|| owns(&lock_dir, &token));
    release_lock(&lock_dir, &token);
    result
}

// ---- atomic file replacement -------------------------------------------------

fn atomic_write_private(path: &Path, body: &[u8]) -> Result<(), PreferencesError> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(STORE_NAME);
    let pid = std::process::id();
    let ts = now_unix_ms();
    let mut attempt = 0u32;
    let (temp_path, mut file) = loop {
        let suffix = random_hex_8()?;
        let candidate = parent.join(format!(".{file_name}.{pid}.{ts}.{suffix}.tmp"));
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        match opts.open(&candidate) {
            Ok(file) => break (candidate, file),
            Err(err) if err.kind() == ErrorKind::AlreadyExists && attempt < 8 => {
                attempt += 1;
            }
            Err(err) => {
                return Err(PreferencesError::Io(format!(
                    "failed to create temp preferences file: {err}"
                )));
            }
        }
    };
    if let Err(err) = file.write_all(body).and_then(|()| file.sync_all()) {
        drop(file);
        let _ = std::fs::remove_file(&temp_path);
        return Err(PreferencesError::Io(format!(
            "failed to write temp preferences file: {err}"
        )));
    }
    drop(file);
    if let Err(err) = std::fs::rename(&temp_path, path) {
        let _ = std::fs::remove_file(&temp_path);
        return Err(PreferencesError::Io(format!(
            "failed to replace preferences store: {err}"
        )));
    }
    #[cfg(unix)]
    {
        // Best-effort parent directory sync after successful rename.
        let _ = std::fs::File::open(parent).and_then(|dir| dir.sync_all());
    }
    Ok(())
}

fn total_chars(values: &BTreeMap<String, String>) -> usize {
    values.iter().fold(0usize, |acc, (k, v)| {
        acc.saturating_add(k.chars().count())
            .saturating_add(v.chars().count())
    })
}

/// Validate, lock, merge, and atomically write preferences at `path`.
pub fn write_preferences(
    path: &Path,
    changes: &BTreeMap<String, Option<String>>,
    seed: bool,
    bases: Option<&BTreeMap<String, Option<String>>>,
) -> Result<PreferencesSnapshot, PreferencesError> {
    validate_map(changes)?;
    if let Some(base_map) = bases {
        validate_map(base_map)?;
    }
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent).map_err(|err| {
        PreferencesError::Io(format!("failed to create preferences directory: {err}"))
    })?;
    with_store_lock(path, |still_ours| {
        let (current, corrupt) = read_store(path)?;
        let values = merge_preferences(&current.values, changes, seed, bases)?;
        if values.len() > MAX_KEYS || total_chars(&values) > MAX_TOTAL_CHARS {
            return Err(PreferencesError::Invalid(
                "preferences store is full".to_owned(),
            ));
        }
        if values == current.values && (current.exists || values.is_empty()) {
            return Ok(current);
        }
        let revision = current.revision.saturating_add(1);
        let generation = match current.generation {
            Some(existing) if !existing.is_empty() => existing,
            _ => random_hex_8()?,
        };
        if !still_ours() {
            // Held past the stale limit and broken by another writer: replacing the file now
            // could drop the keys that writer merged meanwhile.
            return Err(PreferencesError::Busy(
                "preferences store lock was taken over".to_owned(),
            ));
        }
        if corrupt {
            let file_name = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(STORE_NAME);
            let backup = path.with_file_name(format!("{file_name}.corrupt-{}", now_unix_ms()));
            std::fs::copy(path, backup).map_err(|err| {
                PreferencesError::Io(format!(
                    "failed to back up corrupt preferences store: {err}"
                ))
            })?;
        }
        let doc = json!({
            "version": STORE_VERSION,
            "generation": generation,
            "revision": revision,
            "values": values,
        });
        let mut encoded = serde_json::to_vec_pretty(&doc).map_err(|err| {
            PreferencesError::Io(format!("failed to encode preferences store: {err}"))
        })?;
        encoded.push(b'\n');
        atomic_write_private(path, &encoded)?;
        Ok(PreferencesSnapshot {
            exists: true,
            revision,
            values,
            generation: Some(generation),
        })
    })
}

// ---- HTTP handlers -----------------------------------------------------------

/// `GET /api/ui-preferences` — machine-level snapshot (ignores `?profile=`).
pub async fn get_ui_preferences(State(state): State<DashboardState>) -> Response {
    let path = store_path(&root_of(&state));
    match tokio::task::spawn_blocking(move || read_preferences(&path)).await {
        Ok(Ok(snapshot)) => Json(snapshot).into_response(),
        Ok(Err(err)) => error_response(err),
        Err(err) => server_err(format!("preferences read task failed: {err}")),
    }
}

/// `PATCH /api/ui-preferences` — validate and merge into the machine-level store.
pub async fn patch_ui_preferences(
    State(state): State<DashboardState>,
    Json(body): Json<Value>,
) -> Response {
    let patch = match parse_patch(&body) {
        Ok(patch) => patch,
        Err(err) => return error_response(err),
    };
    let path = store_path(&root_of(&state));
    match tokio::task::spawn_blocking(move || {
        let bases = (!patch.bases.is_empty()).then_some(&patch.bases);
        write_preferences(&path, &patch.values, patch.seed, bases)
    })
    .await
    {
        Ok(Ok(snapshot)) => Json(snapshot).into_response(),
        Ok(Err(err)) => error_response(err),
        Err(err) => server_err(format!("preferences write task failed: {err}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::RuntimeState;

    fn test_state(home: &Path) -> DashboardState {
        Arc::new(RuntimeState::new(4242, home.to_path_buf()))
    }

    async fn resp_json(resp: Response) -> (StatusCode, Value) {
        let status = resp.status();
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .expect("response body bytes");
        let value = serde_json::from_slice::<Value>(&bytes).expect("response json");
        (status, value)
    }

    async fn serve_dashboard(state: DashboardState) -> (String, tokio::task::JoinHandle<()>) {
        let app = crate::http::dashboard_router(state);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind ephemeral");
        let addr = listener.local_addr().expect("local addr");
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (format!("http://{addr}"), handle)
    }

    fn map_of(pairs: &[(&str, Option<&str>)]) -> BTreeMap<String, Option<String>> {
        pairs
            .iter()
            .map(|(k, v)| ((*k).to_owned(), v.map(str::to_owned)))
            .collect()
    }

    #[test]
    fn preferences_seed_preserves_existing_value() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = store_path(dir.path());

        // Seeding an absent store with no non-null values creates nothing.
        let empty = write_preferences(&path, &map_of(&[("hermes.desktop.skip", None)]), true, None)
            .expect("empty seed");
        assert_eq!(empty, PreferencesSnapshot::missing());
        assert!(!path.exists());

        // Seed initial value, then seed again with overlapping and new keys.
        let first = write_preferences(
            &path,
            &map_of(&[("hermes.desktop.existing", Some("keep"))]),
            false,
            None,
        )
        .expect("initial write");
        assert!(first.exists);
        assert_eq!(first.revision, 1);
        let gen1 = first.generation.clone().expect("generation");
        assert_eq!(gen1.len(), 16);

        let seeded = write_preferences(
            &path,
            &map_of(&[
                ("hermes.desktop.existing", Some("overwrite")),
                ("hermes.desktop.added", Some("new")),
                ("hermes.desktop.null_key", None),
            ]),
            true,
            None,
        )
        .expect("seed write");
        assert_eq!(seeded.revision, 2);
        assert_eq!(seeded.generation.as_deref(), Some(gen1.as_str()));
        assert_eq!(
            seeded
                .values
                .get("hermes.desktop.existing")
                .map(String::as_str),
            Some("keep")
        );
        assert_eq!(
            seeded
                .values
                .get("hermes.desktop.added")
                .map(String::as_str),
            Some("new")
        );
        assert!(!seeded.values.contains_key("hermes.desktop.null_key"));

        // Repeating the same seed is a no-op and does not bump revision.
        let noop = write_preferences(
            &path,
            &map_of(&[
                ("hermes.desktop.existing", Some("other")),
                ("hermes.desktop.added", Some("other2")),
            ]),
            true,
            None,
        )
        .expect("noop seed");
        assert_eq!(noop, seeded);
    }

    #[test]
    fn preferences_null_delete_and_three_way_rebase() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = store_path(dir.path());

        let initial = write_preferences(
            &path,
            &map_of(&[
                ("hermes.desktop.remove", Some("bye")),
                ("hermes.desktop.models", Some(r#"["a","b","c"]"#)),
                ("hermes.desktop.flags", Some(r#"{"x":1,"y":2,"peer":true}"#)),
                ("hermes-desktop-order", Some(r#"["b","a"]"#)),
                ("hermes-onboarding-mode", Some("peer-scalar")),
            ]),
            false,
            None,
        )
        .expect("seed store");
        assert_eq!(initial.revision, 1);

        let changes = map_of(&[
            ("hermes.desktop.remove", None),
            ("hermes.desktop.models", Some(r#"["b","d"]"#)),
            ("hermes.desktop.flags", Some(r#"{"y":99,"mine":true}"#)),
            ("hermes-desktop-order", Some(r#"["a","b","c"]"#)),
            ("hermes-onboarding-mode", Some("mine-scalar")),
        ]);
        let bases = map_of(&[
            ("hermes.desktop.models", Some(r#"["a","b"]"#)),
            ("hermes.desktop.flags", Some(r#"{"x":1,"y":2}"#)),
            ("hermes-desktop-order", Some(r#"["a","b"]"#)),
            ("hermes-onboarding-mode", Some("old-scalar")),
        ]);

        let updated = write_preferences(&path, &changes, false, Some(&bases)).expect("rebase");
        assert_eq!(updated.revision, 2);
        assert!(!updated.values.contains_key("hermes.desktop.remove"));
        assert_eq!(
            updated
                .values
                .get("hermes.desktop.models")
                .map(String::as_str),
            Some(r#"["b","d","c"]"#)
        );
        let flags: Value =
            serde_json::from_str(updated.values.get("hermes.desktop.flags").expect("flags"))
                .expect("flags json");
        assert_eq!(flags, json!({ "y": 99, "peer": true, "mine": true }));
        // Only theirs reordered ["a","b"] -> ["b","a"], so their order wins with "c" appended.
        assert_eq!(
            updated
                .values
                .get("hermes-desktop-order")
                .map(String::as_str),
            Some(r#"["b","a","c"]"#)
        );
        // Scalars fall back to mine.
        assert_eq!(
            updated
                .values
                .get("hermes-onboarding-mode")
                .map(String::as_str),
            Some("mine-scalar")
        );

        // Type mismatch (array vs object) falls back to mine.
        let mismatch = write_preferences(
            &path,
            &map_of(&[("hermes.desktop.models", Some(r#"{"k":1}"#))]),
            false,
            Some(&map_of(&[("hermes.desktop.models", Some(r#"["b"]"#))])),
        )
        .expect("type mismatch");
        assert_eq!(
            mismatch
                .values
                .get("hermes.desktop.models")
                .map(String::as_str),
            Some(r#"{"k":1}"#)
        );
    }

    #[tokio::test]
    async fn preferences_busy_does_not_replace_store() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = store_path(dir.path());
        write_preferences(
            &path,
            &map_of(&[("hermes.desktop.keep", Some("original"))]),
            false,
            None,
        )
        .expect("seed store");
        let before = std::fs::read(&path).expect("read before");

        let lock_dir = lock_dir_for(&path);
        std::fs::create_dir(&lock_dir).expect("create lock dir");
        std::fs::write(owner_file(&lock_dir), b"99999-0123456789abcdef").expect("write owner");

        let state = test_state(dir.path());
        let (status, body) = resp_json(
            patch_ui_preferences(
                State(state),
                Json(json!({
                    "values": { "hermes.desktop.keep": "clobbered" }
                })),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(body["detail"], "preferences store is busy");
        assert_eq!(std::fs::read(&path).expect("read after"), before);
        assert!(lock_dir.exists(), "foreign lock must remain intact");
        assert_eq!(
            std::fs::read_to_string(owner_file(&lock_dir)).expect("owner"),
            "99999-0123456789abcdef"
        );
    }

    #[tokio::test]
    async fn preferences_rejects_bad_prefix_and_invalid_values() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        let cases = [
            json!({ "values": { "other.key": "v" } }),
            json!({ "values": { "": "v" } }),
            json!({ "values": { "hermes.desktop.ok": 123 } }),
            json!({ "bases": { "bad.prefix": "v" } }),
            json!({ "bases": { "hermes.desktop.ok": false } }),
            json!({ "values": [] }),
            json!({ "bases": null }),
            json!({ "seed": "yes" }),
            json!([]),
        ];
        for body in cases {
            let (status, resp) =
                resp_json(patch_ui_preferences(State(state.clone()), Json(body.clone())).await)
                    .await;
            assert_eq!(status, StatusCode::BAD_REQUEST, "body: {body}");
            assert_eq!(resp["error"], "api_error", "body: {body}");
        }
        assert!(!store_path(dir.path()).exists());
    }

    #[tokio::test]
    async fn preferences_rejects_oversize_key_value_count_and_total() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());

        // Oversize key (> 256 chars).
        let long_key = format!("hermes.desktop.{}", "k".repeat(MAX_KEY_CHARS));
        let mut long_key_map = Map::new();
        long_key_map.insert(long_key, Value::String("ok".to_owned()));
        let (status, _) = resp_json(
            patch_ui_preferences(
                State(state.clone()),
                Json(json!({ "values": long_key_map })),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);

        // Oversize value (> 256 Ki chars).
        let long_val = "v".repeat(MAX_VALUE_CHARS + 1);
        let (status, _) = resp_json(
            patch_ui_preferences(
                State(state.clone()),
                Json(json!({ "values": { "hermes.desktop.big": long_val } })),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);

        // Oversize key count (> 512 keys).
        let mut too_many = Map::new();
        for i in 0..=MAX_KEYS {
            too_many.insert(
                format!("hermes.desktop.k{i}"),
                Value::String("x".to_owned()),
            );
        }
        let (status, body) = resp_json(
            patch_ui_preferences(State(state.clone()), Json(json!({ "values": too_many }))).await,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["detail"], "preferences store is full");

        // Oversize total chars (> 2 Mi chars across 9 valid 256 Ki values).
        let max_val = "v".repeat(MAX_VALUE_CHARS);
        let mut too_large = Map::new();
        for i in 0..9 {
            too_large.insert(
                format!("hermes.desktop.chunk{i}"),
                Value::String(max_val.clone()),
            );
        }
        let (status, body) = resp_json(
            patch_ui_preferences(State(state), Json(json!({ "values": too_large }))).await,
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert_eq!(body["detail"], "preferences store is full");
        assert!(!store_path(dir.path()).exists());
    }

    #[tokio::test]
    async fn preferences_bom_corrupt_backup_and_unreadable_503() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = store_path(dir.path());
        let state = test_state(dir.path());

        // Leading UTF-8 BOM is stripped like Python utf-8-sig.
        let doc = r#"{"version":1,"generation":"gen-bom","revision":7,"values":{"hermes.desktop.theme":"dark","hermes.desktop.bad":123}}"#;
        std::fs::write(&path, format!("\u{feff}{doc}")).expect("write bom store");
        let (status, body) = resp_json(get_ui_preferences(State(state.clone())).await).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            body,
            json!({
                "exists": true,
                "revision": 7,
                "values": { "hermes.desktop.theme": "dark" },
                "generation": "gen-bom",
            })
        );

        // Corrupt JSON reads as absent; next non-empty write backs it up verbatim.
        let corrupt_bytes = b"{not valid json";
        std::fs::write(&path, corrupt_bytes).expect("write corrupt");
        let (status, body) = resp_json(get_ui_preferences(State(state.clone())).await).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(
            body,
            json!({ "exists": false, "revision": 0, "values": {} })
        );

        let (status, body) = resp_json(
            patch_ui_preferences(
                State(state),
                Json(json!({ "values": { "hermes.desktop.fresh": "1" } })),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["exists"], true);
        assert_eq!(body["revision"], 1);
        assert_eq!(body["values"], json!({ "hermes.desktop.fresh": "1" }));
        let backups: Vec<PathBuf> = std::fs::read_dir(dir.path())
            .expect("read dir")
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("ui-preferences.json.corrupt-"))
            })
            .collect();
        assert_eq!(backups.len(), 1);
        assert_eq!(
            std::fs::read(&backups[0]).expect("backup"),
            corrupt_bytes.as_slice()
        );

        // Non-ENOENT read failure (directory at store path) returns 503 on GET and PATCH.
        let bad_dir = tempfile::tempdir().expect("bad tempdir");
        std::fs::create_dir(store_path(bad_dir.path())).expect("dir at store path");
        let bad_state = test_state(bad_dir.path());
        let (status, body) = resp_json(get_ui_preferences(State(bad_state.clone())).await).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert!(
            body["detail"]
                .as_str()
                .is_some_and(|d| d.starts_with("preferences store is unreadable:"))
        );
        let (status, body) = resp_json(
            patch_ui_preferences(
                State(bad_state),
                Json(json!({ "values": { "hermes.desktop.x": "1" } })),
            )
            .await,
        )
        .await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert!(
            body["detail"]
                .as_str()
                .is_some_and(|d| d.starts_with("preferences store is unreadable:"))
        );
    }

    #[cfg(unix)]
    #[test]
    fn preferences_breaks_stale_lock_with_verified_owner() {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;

        let dir = tempfile::tempdir().expect("tempdir");
        let path = store_path(dir.path());
        let lock_dir = lock_dir_for(&path);
        std::fs::create_dir(&lock_dir).expect("create lock dir");
        std::fs::write(owner_file(&lock_dir), b"12345-deadbeefdeadbeef").expect("write owner");

        let stale_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("now")
            .as_secs()
            .saturating_sub(30) as libc::time_t;
        let times = [
            libc::timespec {
                tv_sec: stale_secs,
                tv_nsec: 0,
            },
            libc::timespec {
                tv_sec: stale_secs,
                tv_nsec: 0,
            },
        ];
        let c_path = CString::new(lock_dir.as_os_str().as_bytes()).expect("c path");
        // SAFETY: valid NUL-terminated path and two-element timespec array.
        let rc = unsafe { libc::utimensat(libc::AT_FDCWD, c_path.as_ptr(), times.as_ptr(), 0) };
        assert_eq!(rc, 0, "backdate lock dir");

        let snap = write_preferences(
            &path,
            &map_of(&[("hermes.desktop.recovered", Some("yes"))]),
            false,
            None,
        )
        .expect("recover from stale lock");
        assert_eq!(snap.revision, 1);
        assert_eq!(
            snap.values
                .get("hermes.desktop.recovered")
                .map(String::as_str),
            Some("yes")
        );
        assert!(!lock_dir.exists(), "lock dir should be released");
    }

    #[tokio::test]
    async fn preferences_http_round_trip_ignores_profile_and_preserves_guard() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        let token = state.dashboard_session_token().to_owned();
        let (base, handle) = serve_dashboard(state).await;
        let client = reqwest::Client::new();

        // Absent store GET.
        let absent: Value = client
            .get(format!("{base}/api/ui-preferences"))
            .send()
            .await
            .expect("get absent")
            .error_for_status()
            .expect("get status")
            .json()
            .await
            .expect("get json");
        assert_eq!(
            absent,
            json!({ "exists": false, "revision": 0, "values": {} })
        );

        // Mutating PATCH without token is refused by the existing dashboard write guard.
        let unauth = client
            .patch(format!("{base}/api/ui-preferences"))
            .json(&json!({ "values": { "hermes.desktop.x": "1" } }))
            .send()
            .await
            .expect("unauth patch");
        assert_eq!(unauth.status(), reqwest::StatusCode::UNAUTHORIZED);

        // PATCH with ?profile=work still writes to the machine root only.
        let patched: Value = client
            .patch(format!("{base}/api/ui-preferences?profile=work"))
            .bearer_auth(&token)
            .json(&json!({
                "values": { "hermes.desktop.x": "value", "hermes-desktop-flag": "on" }
            }))
            .send()
            .await
            .expect("patch ok")
            .error_for_status()
            .expect("patch status")
            .json()
            .await
            .expect("patch json");
        assert_eq!(patched["exists"], true);
        assert_eq!(patched["revision"], 1);
        assert_eq!(
            patched["values"],
            json!({ "hermes-desktop-flag": "on", "hermes.desktop.x": "value" })
        );
        let generation = patched["generation"].as_str().expect("generation");
        assert!(!generation.is_empty());
        assert!(store_path(dir.path()).exists());
        assert!(
            !dir.path()
                .join("profiles")
                .join("work")
                .join(STORE_NAME)
                .exists()
        );

        // GET with another ?profile= reads the exact same machine document.
        let got: Value = client
            .get(format!("{base}/api/ui-preferences?profile=other"))
            .send()
            .await
            .expect("get other profile")
            .error_for_status()
            .expect("get status")
            .json()
            .await
            .expect("get json");
        assert_eq!(got, patched);

        // Null deletes and preserves generation while bumping revision.
        let deleted: Value = client
            .patch(format!("{base}/api/ui-preferences"))
            .bearer_auth(&token)
            .json(&json!({ "values": { "hermes.desktop.x": null } }))
            .send()
            .await
            .expect("delete patch")
            .error_for_status()
            .expect("delete status")
            .json()
            .await
            .expect("delete json");
        assert_eq!(deleted["revision"], 2);
        assert_eq!(deleted["generation"], generation);
        assert_eq!(deleted["values"], json!({ "hermes-desktop-flag": "on" }));

        // No-op PATCH keeps revision unchanged.
        let noop: Value = client
            .patch(format!("{base}/api/ui-preferences"))
            .bearer_auth(&token)
            .json(&json!({ "values": { "hermes-desktop-flag": "on" } }))
            .send()
            .await
            .expect("noop patch")
            .error_for_status()
            .expect("noop status")
            .json()
            .await
            .expect("noop json");
        assert_eq!(noop, deleted);

        // Removed wildcard stub leaves subpaths returning 404.
        let extra = client
            .get(format!("{base}/api/ui-preferences/extra"))
            .send()
            .await
            .expect("get extra");
        assert_eq!(extra.status(), reqwest::StatusCode::NOT_FOUND);

        handle.abort();
    }
}
