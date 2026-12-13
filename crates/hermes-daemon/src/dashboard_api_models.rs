//! Extended model + credentials dashboard APIs (package P6).
//!
//! Mirrors the Python routers' response shapes:
//! - `GET/PUT /api/model/auxiliary` — config `auxiliary` section
//!   (Python GET in `web_routers/models.py`; PUT accepts the slot
//!   assignments the SPA otherwise sends via `/api/model/set`).
//! - `GET/PUT /api/model/moa` — config `moa` section, normalized
//!   with the same rules as `hermes_cli/moa_config.py`.
//! - `GET /api/model/recommended-default` — registry-derived default
//!   (empty honestly when no profile carries one).
//! - `GET /api/local-models` — confined scan of the profile's own
//!   `<home>/models` directory.
//! - `/api/providers/custom-endpoints*` — config `providers` entries
//!   (the v12 shape `_write_custom_endpoint` writes in
//!   `web_routers/config_env.py`), with legacy `custom_providers`
//!   list rows read, promoted on activate, and removed on delete.
//!   API keys live in the profile's own `.env` behind `key_env`.
//! - `POST /api/providers/validate` + custom-endpoint validate —
//!   presence checks and bounded `GET {base_url}/models` probes that
//!   never echo keys.
//! - `GET /api/credentials[/pool]` — masked listing over the
//!   profile's own `credentials.db` via `hermes-secrets`.
//!
//! Own-profile files only (`config.yaml`, `.env`, `credentials.db`);
//! missing credentials store reads as empty lists and is never
//! created by a GET.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use axum::Json;
use axum::extract::{Path as AxPath, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::{Map, Value, json};

use crate::dashboard_api::{DashboardState, parse_query, profile_home};

type ApiResult<T> = Result<T, Response>;

fn err(status: StatusCode, detail: impl Into<String>) -> Response {
    (
        status,
        Json(json!({ "detail": detail.into(), "error": "api_error" })),
    )
        .into_response()
}

fn bad(detail: impl Into<String>) -> Response {
    err(StatusCode::BAD_REQUEST, detail)
}

fn not_found(detail: impl Into<String>) -> Response {
    err(StatusCode::NOT_FOUND, detail)
}

fn server_err(detail: impl Into<String>) -> Response {
    err(StatusCode::INTERNAL_SERVER_ERROR, detail)
}

// ---- local config.yaml / .env helpers (profile's own files) ----------------

fn config_path_of(home: &Path) -> PathBuf {
    home.join("config.yaml")
}

fn env_path_of(home: &Path) -> PathBuf {
    home.join(".env")
}

fn read_config_file(home: &Path) -> ApiResult<Value> {
    let path = config_path_of(home);
    match std::fs::read_to_string(&path) {
        Ok(text) if !text.trim().is_empty() => hermes_yaml::parse_yaml_to_value(&text)
            .map_err(|e| server_err(format!("config.yaml parse: {e}"))),
        Ok(_) => Ok(Value::Object(Map::new())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Value::Object(Map::new())),
        Err(e) => Err(server_err(format!("config.yaml read: {e}"))),
    }
}

fn write_config_file_locked(home: &Path, value: &Value) -> ApiResult<()> {
    let yaml_text =
        hermes_yaml::emit_yaml(value).map_err(|e| server_err(format!("config.yaml emit: {e}")))?;
    hermes_config::atomic_write_config_file(&config_path_of(home), yaml_text.as_bytes())
        .map_err(|e| server_err(e.to_string()))
}

fn read_env_file(home: &Path) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    let Ok(text) = std::fs::read_to_string(env_path_of(home)) else {
        return out;
    };
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        let key = key.trim().trim_start_matches("export ").trim();
        if key.is_empty() {
            continue;
        }
        let mut value = value.trim().to_owned();
        if value.len() >= 2
            && ((value.starts_with('"') && value.ends_with('"'))
                || (value.starts_with('\'') && value.ends_with('\'')))
        {
            value = value[1..value.len() - 1].to_owned();
        }
        out.insert(key.to_owned(), value);
    }
    out
}

/// `.env` write for callers already holding the config write lock
/// across their read–modify–write (the lock is not re-entrant).
fn write_env_file_locked(home: &Path, values: &BTreeMap<String, String>) -> ApiResult<()> {
    let mut text = String::new();
    for (key, value) in values {
        text.push_str(&format!("{key}={value}\n"));
    }
    hermes_config::atomic_write_preserving_mode(&env_path_of(home), text.as_bytes(), 0o600)
        .map_err(|e| server_err(e.to_string()))
}

/// `.env` set for callers already holding the config write lock.
fn env_set_locked(home: &Path, key: &str, value: &str) -> ApiResult<()> {
    let mut values = read_env_file(home);
    values.insert(key.to_owned(), value.to_owned());
    write_env_file_locked(home, &values)
}

/// `.env` remove for callers already holding the config write lock.
fn env_remove_locked(home: &Path, key: &str) -> ApiResult<()> {
    let mut values = read_env_file(home);
    values.remove(key);
    write_env_file_locked(home, &values)
}

// ---- aux pair publish (.env + config.yaml together) -------------------------
//
// The config write flock covers the whole transaction. A durable staging
// manifest precedes creation of any backups, and a durable prepared manifest
// precedes replacement of either destination. Recovery can discard interrupted
// staging, or restore both prior files from a prepared generation. Committed
// and rolled-back generations can lose any subset of their artifacts safely.
// Aux readers use the same flock, but readers outside this protocol can see
// a pair between renames.

fn aux_staged_name(file_name: &str) -> String {
    format!("{file_name}.hermes-staged")
}

fn aux_backup_name(file_name: &str) -> String {
    format!("{file_name}.hermes-bak")
}

fn aux_rollback_name(file_name: &str) -> String {
    format!("{file_name}.hermes-rollback")
}

pub(crate) const AUX_MANIFEST_NAME: &str = "aux-pair-generation.json";
pub(crate) const AUX_MANIFEST_TEMP: &str = ".aux-pair-generation.json.tmp";
const AUX_PAIR_NAMES: [&str; 2] = [".env", "config.yaml"];

fn remove_aux_artifact(path: &Path) -> std::io::Result<()> {
    match std::fs::remove_file(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        result => result,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AuxPhase {
    Staging,
    Prepared,
    Committed,
    RolledBack,
}

struct AuxGeneration {
    generation: String,
    env_existed: bool,
    config_existed: bool,
    phase: AuxPhase,
}

fn aux_generation_id() -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("{nanos}-{}", std::process::id())
}

fn write_aux_manifest(home: &Path, generation: &AuxGeneration) -> std::io::Result<()> {
    let text = json!({
        "generation": generation.generation,
        "env_existed": generation.env_existed,
        "config_existed": generation.config_existed,
        "state": match generation.phase {
            AuxPhase::Staging => "staging",
            AuxPhase::Prepared => "prepared",
            AuxPhase::Committed => "committed",
            AuxPhase::RolledBack => "rolled_back",
        },
    })
    .to_string();
    let temp = home.join(AUX_MANIFEST_TEMP);
    // Only the flock owner uses this fixed staging name. Any existing
    // file came from a failed attempt and has never been authoritative.
    remove_aux_artifact(&temp)?;
    stage_aux_file(&temp, text.as_bytes(), 0o600)?;
    std::fs::rename(&temp, home.join(AUX_MANIFEST_NAME))?;
    sync_aux_dir(home)
}

/// `None` when no manifest exists. A present-but-invalid manifest
/// is an error: recovery must fail closed, never guess.
fn read_aux_manifest(home: &Path) -> Result<Option<AuxGeneration>, String> {
    let path = home.join(AUX_MANIFEST_NAME);
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("read generation manifest: {e}")),
    };
    let value: Value =
        serde_json::from_str(&text).map_err(|e| format!("parse generation manifest: {e}"))?;
    let generation = value
        .get("generation")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| "generation manifest missing generation id".to_owned())?;
    let env_existed = value
        .get("env_existed")
        .and_then(Value::as_bool)
        .ok_or_else(|| "generation manifest missing env_existed".to_owned())?;
    let config_existed = value
        .get("config_existed")
        .and_then(Value::as_bool)
        .ok_or_else(|| "generation manifest missing config_existed".to_owned())?;
    let phase = match value.get("state").and_then(Value::as_str) {
        Some("staging") => AuxPhase::Staging,
        Some("prepared") => AuxPhase::Prepared,
        Some("committed") => AuxPhase::Committed,
        Some("rolled_back") => AuxPhase::RolledBack,
        _ => return Err("generation manifest has unknown state".to_owned()),
    };
    Ok(Some(AuxGeneration {
        generation,
        env_existed,
        config_existed,
        phase,
    }))
}

fn aux_recovery_err(detail: String) -> Response {
    server_err(format!(
        "auxiliary publish recovery failed (artifacts retained): {detail}"
    ))
}

/// Restore one prior destination from its backup, verified:
/// backup bytes are staged to a rollback sibling, renamed over
/// the destination, and the destination is re-read and compared.
/// The caller (`cleanup_aux_artifacts`) drops the backups only
/// after the full pair rollback succeeds, keeping recovery
/// retryable if the second file fails after the first restores.
/// Errors are IO failures only (no file contents).
fn restore_aux_backup(home: &Path, name: &str) -> Result<(), String> {
    let dest = home.join(name);
    let backup = home.join(aux_backup_name(name));
    let rollback = home.join(aux_rollback_name(name));
    let bytes = std::fs::read(&backup).map_err(|e| format!("read backup for {name}: {e}"))?;
    let default_mode = if name == ".env" { 0o600 } else { 0o644 };
    let mode = aux_target_mode(&backup, default_mode);
    remove_aux_artifact(&rollback)
        .map_err(|e| format!("clear rollback staging for {name}: {e}"))?;
    stage_aux_file(&rollback, &bytes, mode)
        .map_err(|e| format!("stage rollback for {name}: {e}"))?;
    std::fs::rename(&rollback, &dest).map_err(|e| format!("rollback rename for {name}: {e}"))?;
    let landed = std::fs::read(&dest).map_err(|e| format!("verify rollback for {name}: {e}"))?;
    if landed != bytes {
        return Err(format!("rollback verification mismatch for {name}"));
    }
    Ok(())
}

/// Roll both destinations back to the recorded prior state:
/// backup contents where the file existed, deletion where it
/// did not. `existed` is `[env_existed, config_existed]`.
fn rollback_aux_pair(home: &Path, generation: &mut AuxGeneration) -> Result<(), String> {
    let existed = [generation.env_existed, generation.config_existed];
    for (name, existed) in AUX_PAIR_NAMES.into_iter().zip(existed) {
        if existed {
            restore_aux_backup(home, name)?;
        } else {
            remove_aux_artifact(&home.join(name))
                .map_err(|e| format!("remove newly-created {name}: {e}"))?;
        }
    }
    sync_aux_dir(home).map_err(|e| format!("sync restored pair: {e}"))?;
    // Record a state that no longer needs backups before removing any of them.
    // A crash midway through cleanup must not leave a prepared manifest.
    generation.phase = AuxPhase::RolledBack;
    write_aux_manifest(home, generation).map_err(|e| format!("record restored pair: {e}"))
}

fn aux_artifact_names() -> impl Iterator<Item = String> {
    AUX_PAIR_NAMES
        .into_iter()
        .flat_map(|name| {
            [
                aux_staged_name(name),
                aux_backup_name(name),
                aux_rollback_name(name),
            ]
        })
        .chain([AUX_MANIFEST_TEMP.to_owned(), AUX_MANIFEST_NAME.to_owned()])
}

fn aux_artifact_exists(path: &Path) -> std::io::Result<bool> {
    match std::fs::symlink_metadata(path) {
        Ok(_) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e),
    }
}

fn any_aux_artifacts(home: &Path) -> std::io::Result<bool> {
    for name in aux_artifact_names() {
        if aux_artifact_exists(&home.join(name))? {
            return Ok(true);
        }
    }
    Ok(false)
}

fn cleanup_aux_artifacts(home: &Path) -> std::io::Result<()> {
    // In a no-manifest legacy generation, remove all staged files before
    // the backups so another crash cannot make a backup authoritative again.
    for name in AUX_PAIR_NAMES {
        remove_aux_artifact(&home.join(aux_staged_name(name)))?;
    }
    sync_aux_dir(home)?;
    for name in AUX_PAIR_NAMES {
        remove_aux_artifact(&home.join(aux_backup_name(name)))?;
        remove_aux_artifact(&home.join(aux_rollback_name(name)))?;
    }
    remove_aux_artifact(&home.join(AUX_MANIFEST_TEMP))?;
    sync_aux_dir(home)?;
    remove_aux_artifact(&home.join(AUX_MANIFEST_NAME))?;
    sync_aux_dir(home)
}

/// Recover an interrupted publish under the exclusive config flock.
fn recover_aux_pair_artifacts(home: &Path) -> ApiResult<()> {
    if !any_aux_artifacts(home).map_err(|e| aux_recovery_err(e.to_string()))? {
        return Ok(());
    }
    match read_aux_manifest(home).map_err(aux_recovery_err)? {
        Some(mut generation) if generation.phase == AuxPhase::Prepared => {
            rollback_aux_pair(home, &mut generation).map_err(aux_recovery_err)?;
        }
        Some(_) => {
            // Sync a visible terminal manifest before relying on it. The
            // process that installed it may have died before its own fsync.
            sync_aux_dir(home).map_err(|e| aux_recovery_err(e.to_string()))?;
        }
        None => {
            // Legacy publication consumed the env staging file first.
            // If that staging file still exists, no switch started and
            // even a partially copied backup must be discarded. With only
            // config still staged, config is untouched and just env can
            // need restoration. Legacy generations did not record absence.
            let artifact_exists = |name: String| {
                aux_artifact_exists(&home.join(name)).map_err(|e| aux_recovery_err(e.to_string()))
            };
            if artifact_exists(aux_staged_name("config.yaml"))?
                && !artifact_exists(aux_staged_name(".env"))?
                && artifact_exists(aux_backup_name(".env"))?
            {
                restore_aux_backup(home, ".env").map_err(aux_recovery_err)?;
                sync_aux_dir(home).map_err(|e| aux_recovery_err(e.to_string()))?;
            }
        }
    }
    cleanup_aux_artifacts(home).map_err(|e| aux_recovery_err(format!("clean generation: {e}")))
}

/// Dashboard writers must recover before reading the files they will modify.
pub(crate) fn lock_profile_config(home: &Path) -> ApiResult<hermes_config::ConfigWriteLock> {
    let lock =
        hermes_config::ConfigWriteLock::acquire(home).map_err(|e| server_err(e.to_string()))?;
    recover_aux_pair_artifacts(home)?;
    Ok(lock)
}

/// Unix mode for a staged pair file: the destination's existing
/// mode when it exists, else `new_file_mode` (`.env` 0600,
/// config 0644 — the same choices the single-file writers make).
fn aux_target_mode(dest: &Path, new_file_mode: u32) -> u32 {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        match std::fs::metadata(dest) {
            Ok(meta) => meta.permissions().mode() & 0o777,
            Err(_) => new_file_mode,
        }
    }
    #[cfg(not(unix))]
    {
        let _ = dest;
        new_file_mode
    }
}

fn stage_aux_file(path: &Path, bytes: &[u8], mode: u32) -> std::io::Result<()> {
    use std::io::Write as _;
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.mode(mode);
    }
    #[cfg(not(unix))]
    let _ = mode;
    let mut file = options.open(path)?;
    file.write_all(bytes)?;
    file.sync_all()
}

#[cfg(unix)]
fn sync_aux_dir(home: &Path) -> std::io::Result<()> {
    std::fs::File::open(home)?.sync_all()
}

#[cfg(not(unix))]
fn sync_aux_dir(_home: &Path) -> std::io::Result<()> {
    // ConfigWriteLock already refuses config writes on this platform.
    Ok(())
}

/// Publish `.env` + `config.yaml` as a pair (see the block comment
/// above). Callers hold the config write flock.
fn publish_aux_pair(home: &Path, env_bytes: &[u8], config_bytes: &[u8]) -> ApiResult<()> {
    publish_aux_pair_inner(home, env_bytes, config_bytes, false)
}

/// [`publish_aux_pair`] with a fault seam for tests:
/// `fail_second_rename` makes the second rename fail after the
/// first succeeded — exactly the mid-publish window the restore
/// path exists for. Error details name the IO failure only; file
/// contents (including any secret) are never included.
fn publish_aux_pair_inner(
    home: &Path,
    env_bytes: &[u8],
    config_bytes: &[u8],
    fail_second_rename: bool,
) -> ApiResult<()> {
    recover_aux_pair_artifacts(home)?;
    let result = (|| -> std::io::Result<()> {
        let mut generation = AuxGeneration {
            generation: aux_generation_id(),
            env_existed: false,
            config_existed: false,
            phase: AuxPhase::Staging,
        };
        write_aux_manifest(home, &generation)?;

        let mut existed = [false; 2];
        for (index, ((name, bytes), default_mode)) in AUX_PAIR_NAMES
            .into_iter()
            .zip([env_bytes, config_bytes])
            .zip([0o600, 0o644])
            .enumerate()
        {
            let dest = home.join(name);
            let mode = aux_target_mode(&dest, default_mode);
            stage_aux_file(&home.join(aux_staged_name(name)), bytes, mode)?;
            match std::fs::read(&dest) {
                Ok(old) => {
                    stage_aux_file(&home.join(aux_backup_name(name)), &old, mode)?;
                    existed[index] = true;
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(e),
            }
        }
        generation.env_existed = existed[0];
        generation.config_existed = existed[1];
        generation.phase = AuxPhase::Prepared;
        write_aux_manifest(home, &generation)?;

        for (index, name) in AUX_PAIR_NAMES.into_iter().enumerate() {
            if fail_second_rename && index == 1 {
                return Err(std::io::Error::other(
                    "injected fault: second rename failed",
                ));
            }
            std::fs::rename(home.join(aux_staged_name(name)), home.join(name))?;
        }
        sync_aux_dir(home)?;
        generation.phase = AuxPhase::Committed;
        write_aux_manifest(home, &generation)?;
        cleanup_aux_artifacts(home)
    })();
    if let Err(cause) = result {
        // The durable manifest determines whether recovery can keep the
        // new files, discard staging, or must restore the previous pair.
        recover_aux_pair_artifacts(home)?;
        return Err(server_err(format!("auxiliary publish failed: {cause}")));
    }
    Ok(())
}

fn str_of(value: &Value, key: &str) -> String {
    value
        .get(key)
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_owned()
}

fn body_profile(body: &Value, query_profile: Option<String>) -> Option<String> {
    body.get("profile")
        .and_then(Value::as_str)
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .or(query_profile)
}

fn is_local_host(base_url: &str, provider: &str) -> bool {
    let p = provider.trim().to_ascii_lowercase();
    if [
        "llamacpp",
        "llama.cpp",
        "llama-cpp",
        "ollama",
        "ollama-local",
    ]
    .contains(&p.as_str())
    {
        return true;
    }
    let after = base_url
        .trim()
        .split("://")
        .nth(1)
        .unwrap_or(base_url.trim());
    let host = after
        .split('/')
        .next()
        .unwrap_or("")
        .rsplit('@')
        .next()
        .unwrap_or("")
        .split(':')
        .next()
        .unwrap_or("")
        .trim_start_matches('[')
        .trim_end_matches(']')
        .to_ascii_lowercase();
    host == "localhost"
        || host == "::1"
        || host.starts_with("127.")
        || host.starts_with("10.")
        || host.starts_with("192.168.")
        || host.ends_with(".local")
        || (host.starts_with("172.")
            && host
                .split('.')
                .nth(1)
                .and_then(|s| s.parse::<u32>().ok())
                .is_some_and(|n| (16..=31).contains(&n)))
}

// ---- auxiliary --------------------------------------------------------------

/// Built-in auxiliary slots, deterministic UI order (`_AUX_TASK_SLOTS`).
const AUX_TASK_SLOTS: &[&str] = &[
    "vision",
    "compression",
    "approval",
    "mcp",
    "title_generation",
    "review",
    "voice_chat",
    "triage_specifier",
    "kanban_decomposer",
    "profile_describer",
    "curator",
];

const REASONING_EFFORTS: &[&str] = &[
    "none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra",
];

fn main_model_fields(config: &Value) -> (String, String) {
    match config.get("model") {
        Some(Value::String(s)) => (s.clone(), String::new()),
        Some(Value::Object(map)) => {
            let model = map
                .get("default")
                .or_else(|| map.get("model"))
                .or_else(|| map.get("name"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            let provider = map
                .get("provider")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            (model, provider)
        }
        _ => (String::new(), String::new()),
    }
}

fn auxiliary_response(config: &Value) -> Value {
    let aux_cfg = config.get("auxiliary").cloned().unwrap_or(Value::Null);
    let aux_map = if aux_cfg.is_object() {
        aux_cfg
    } else {
        json!({})
    };
    let mut slots: Vec<String> = AUX_TASK_SLOTS.iter().map(|s| (*s).to_owned()).collect();
    if let Some(map) = aux_map.as_object() {
        for key in map.keys() {
            if !slots.contains(key) {
                slots.push(key.clone());
            }
        }
    }
    let row = |slot: &str| -> Value {
        let slot_cfg = aux_map.get(slot).cloned().unwrap_or(Value::Null);
        let get = |k: &str| -> String {
            slot_cfg
                .get(k)
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned()
        };
        let base_url = get("base_url");
        let provider_raw = get("provider");
        let provider = if provider_raw.is_empty() {
            "auto".to_owned()
        } else {
            provider_raw
        };
        let effort = get("reasoning_effort");
        json!({
            "task": slot,
            "provider": provider,
            "model": get("model"),
            "base_url": base_url,
            "reasoning_effort": if effort.is_empty() { Value::Null } else { json!(effort) },
            "local_endpoint": is_local_host(&base_url, &provider),
        })
    };
    let tasks: Vec<Value> = slots.iter().map(|s| row(s)).collect();
    let (model, provider) = main_model_fields(config);
    json!({
        "tasks": tasks,
        "main": { "provider": provider, "model": model },
    })
}

#[cfg(unix)]
fn read_config_with_shared_lock(file: &std::fs::File) -> ApiResult<()> {
    use std::fs::TryLockError;
    // Match the config writer's wait budget.
    let started = std::time::Instant::now();
    loop {
        match file.try_lock_shared() {
            Ok(()) => return Ok(()),
            Err(TryLockError::WouldBlock) if started.elapsed() < Duration::from_secs(2) => {
                std::thread::sleep(Duration::from_millis(50));
            }
            Err(TryLockError::Error(e)) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => {
                return Err(server_err(format!(
                    "could not lock auxiliary config for reading: {e}"
                )));
            }
        }
    }
}

fn open_config_read_lock(path: &Path) -> ApiResult<Option<std::fs::File>> {
    match std::fs::File::open(path) {
        Ok(file) => Ok(Some(file)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(server_err(format!("could not open config lock: {e}"))),
    }
}

fn read_aux_config(home: &Path) -> ApiResult<Value> {
    let lock_path = hermes_config::config_write_lock_path(home);
    let lock = match open_config_read_lock(&lock_path)? {
        Some(lock) => Some(lock),
        None => {
            // The first writer creates a persistent lock file. Check
            // again after the optimistic read to detect a concurrent
            // first write, including one already finished or rolled back.
            let config = read_config_file(home);
            match open_config_read_lock(&lock_path)? {
                None if !any_aux_artifacts(home)
                    .map_err(|e| aux_recovery_err(e.to_string()))? =>
                {
                    return config;
                }
                lock => lock,
            }
        }
    };
    if let Some(lock) = lock {
        #[cfg(unix)]
        read_config_with_shared_lock(&lock)?;
        if !any_aux_artifacts(home).map_err(|e| aux_recovery_err(e.to_string()))? {
            return read_config_file(home);
        }
        drop(lock);
    }
    // Take the exclusive lock only if the pair needs recovery.
    let _lock = lock_profile_config(home)?;
    read_config_file(home)
}

pub async fn get_auxiliary(State(state): State<DashboardState>, uri: axum::http::Uri) -> Response {
    let query = parse_query(uri.query().unwrap_or(""));
    let home = match profile_home(&state, query.profile.as_deref()) {
        Ok(h) => h,
        Err(e) => return e,
    };
    match tokio::task::spawn_blocking(move || read_aux_config(&home)).await {
        Ok(Ok(cfg)) => Json(auxiliary_response(&cfg)).into_response(),
        Ok(Err(e)) => e,
        Err(e) => server_err(format!("auxiliary config read task failed: {e}")),
    }
}

fn aux_known_slots(config: &Value) -> BTreeSet<String> {
    let mut known: BTreeSet<String> = AUX_TASK_SLOTS.iter().map(|s| (*s).to_owned()).collect();
    if let Some(map) = config.get("auxiliary").and_then(Value::as_object) {
        known.extend(map.keys().cloned());
    }
    known
}

/// Validate one slot assignment without writing anything. The
/// batch handler runs this over every entry before applying any, so
/// a rejected later entry leaves no earlier entry's `.env` write
/// (or config change) behind. Checks mirror `apply_aux_entry`.
fn validate_aux_entry(entry: &Value, known: &BTreeSet<String>) -> ApiResult<()> {
    let task = str_of(entry, "task");
    if task.is_empty() {
        return Err(bad("missing auxiliary task"));
    }
    if !known.contains(&task) {
        return Err(bad(format!("unknown auxiliary task: {task}")));
    }
    if str_of(entry, "provider").is_empty() {
        return Err(bad("provider required for auxiliary"));
    }
    if let Some(effort_value) = entry.get("reasoning_effort") {
        match effort_value {
            Value::Null => {}
            Value::String(s) if s.trim().is_empty() => {}
            Value::String(s) => {
                let lowered = s.trim().to_ascii_lowercase();
                if !REASONING_EFFORTS.contains(&lowered.as_str()) {
                    return Err(bad(format!(
                        "reasoning_effort must be one of: {}",
                        REASONING_EFFORTS.join(", ")
                    )));
                }
            }
            _ => return Err(bad("reasoning_effort must be a string or null")),
        }
    }
    if let Some(key_value) = entry.get("api_key")
        && key_value.as_str().is_none()
    {
        return Err(bad("api_key must be a string"));
    }
    Ok(())
}

/// Apply one slot assignment onto `aux` (mutable `auxiliary` object).
/// `entry` fields: task, provider, model, base_url, reasoning_effort?, api_key?
/// A non-empty `api_key` is only *staged* into `pending_env`; the
/// caller publishes `.env` and `config.yaml` together
/// ([`publish_aux_pair`]) after the whole batch applies, so a
/// failure mid-batch or mid-publish never leaves the switched
/// credential live under the old config (or vice versa).
fn apply_aux_entry(
    aux: &mut Map<String, Value>,
    entry: &Value,
    known: &BTreeSet<String>,
    pending_env: &mut BTreeMap<String, String>,
) -> ApiResult<()> {
    let task = str_of(entry, "task");
    if task.is_empty() {
        return Err(bad("missing auxiliary task"));
    }
    if !known.contains(&task) {
        return Err(bad(format!("unknown auxiliary task: {task}")));
    }
    let provider = str_of(entry, "provider");
    if provider.is_empty() {
        return Err(bad("provider required for auxiliary"));
    }
    let model = str_of(entry, "model");
    let base_url = str_of(entry, "base_url");
    let mut slot = aux
        .get(&task)
        .cloned()
        .filter(|v| v.is_object())
        .unwrap_or_else(|| json!({}));
    let slot_obj = slot.as_object_mut().expect("object slot");
    let prev_provider = slot_obj
        .get("provider")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    slot_obj.insert("provider".into(), json!(provider));
    slot_obj.insert("model".into(), json!(model));
    if !base_url.is_empty() {
        slot_obj.insert("base_url".into(), json!(base_url));
    } else if provider.to_ascii_lowercase() != prev_provider
        && !provider.eq_ignore_ascii_case("custom")
    {
        slot_obj.remove("base_url");
    }
    if let Some(effort_value) = entry.get("reasoning_effort") {
        match effort_value {
            Value::Null => {
                slot_obj.remove("reasoning_effort");
            }
            Value::String(s) if s.trim().is_empty() => {
                slot_obj.remove("reasoning_effort");
            }
            Value::String(s) => {
                let lowered = s.trim().to_ascii_lowercase();
                if !REASONING_EFFORTS.contains(&lowered.as_str()) {
                    return Err(bad(format!(
                        "reasoning_effort must be one of: {}",
                        REASONING_EFFORTS.join(", ")
                    )));
                }
                slot_obj.insert("reasoning_effort".into(), json!(lowered));
            }
            _ => return Err(bad("reasoning_effort must be a string or null")),
        }
    }
    if let Some(key_value) = entry.get("api_key") {
        match key_value.as_str() {
            Some(key) if !key.trim().is_empty() => {
                let env_name = format!(
                    "HERMES_AUX_{}_API_KEY",
                    task.to_ascii_uppercase().replace(
                        |c: char| !c.is_ascii_uppercase() && !c.is_ascii_digit(),
                        "_"
                    )
                );
                pending_env.insert(env_name.clone(), key.trim().to_owned());
                slot_obj.insert("api_key".into(), json!(format!("${{{env_name}}}")));
            }
            Some(_) => {
                slot_obj.remove("api_key");
            }
            None => return Err(bad("api_key must be a string")),
        }
    }
    aux.insert(task, slot);
    Ok(())
}

pub async fn put_auxiliary(
    State(state): State<DashboardState>,
    uri: axum::http::Uri,
    Json(body): Json<Value>,
) -> Response {
    let query = parse_query(uri.query().unwrap_or(""));
    let profile = body_profile(&body, query.profile.clone());
    let home = match profile_home(&state, profile.as_deref()) {
        Ok(h) => h,
        Err(e) => return e,
    };
    // Hold the shared config flock across re-read, merge, and
    // write so a concurrent writer's edits merge, not clobber.
    // (`apply_aux_entry` only stages `.env` updates in memory; the
    // pair publish at the end writes both files under this same
    // lock — the flock is not re-entrant.)
    let _lock = match lock_profile_config(&home) {
        Ok(lock) => lock,
        Err(e) => return e,
    };
    let mut config = match read_config_file(&home) {
        Ok(c) => c,
        Err(e) => return e,
    };
    if !config.is_object() {
        config = json!({});
    }
    let known = aux_known_slots(&config);
    let mut aux: Map<String, Value> = config
        .get("auxiliary")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();

    // Reset-all shape: {"reset": true} (single-entry form mirrors the
    // Python task="__reset__" convention of /api/model/set).
    let reset_all = body.get("reset").and_then(Value::as_bool) == Some(true)
        || str_of(&body, "task") == "__reset__";
    if reset_all && body.get("tasks").is_none() {
        for slot in &known {
            let mut slot_cfg = aux
                .get(slot)
                .cloned()
                .filter(|v| v.is_object())
                .unwrap_or_else(|| json!({}));
            let obj = slot_cfg.as_object_mut().expect("object slot");
            obj.insert("provider".into(), json!("auto"));
            obj.insert("model".into(), json!(""));
            obj.remove("reasoning_effort");
            obj.remove("base_url");
            obj.remove("api_key");
            obj.remove("key_env");
            aux.insert(slot.clone(), slot_cfg);
        }
        if let Some(obj) = config.as_object_mut() {
            obj.insert("auxiliary".into(), Value::Object(aux));
        }
        if let Err(e) = write_config_file_locked(&home, &config) {
            return e;
        }
        let mut out = auxiliary_response(&config);
        if let Some(obj) = out.as_object_mut() {
            obj.insert("ok".into(), json!(true));
            obj.insert("reset".into(), json!(true));
        }
        return Json(out).into_response();
    }

    // Collect entries from the accepted shapes.
    let mut entries: Vec<Value> = Vec::new();
    if let Some(tasks) = body.get("tasks").and_then(Value::as_array) {
        entries = tasks.clone();
    } else if let Some(map) = body.get("auxiliary").and_then(Value::as_object) {
        for (slot, cfg) in map {
            let mut e = cfg.clone();
            if let Some(obj) = e.as_object_mut() {
                obj.entry("task").or_insert_with(|| json!(slot));
            }
            entries.push(e);
        }
    } else if body.get("task").is_some() || body.get("provider").is_some() {
        entries.push(body.clone());
    } else if let Some(map) = body.as_object() {
        // Direct slot map: {slot: {provider, model, ...}, ...}
        let looks_like_slots = !map.is_empty() && map.values().all(|v| v.is_object());
        if !looks_like_slots {
            return bad(
                "auxiliary body must be {tasks:[...]}, {auxiliary:{...}}, {task,provider,...}, or a slot map",
            );
        }
        for (slot, cfg) in map {
            if slot == "profile" {
                continue;
            }
            let mut e = cfg.clone();
            if let Some(obj) = e.as_object_mut() {
                obj.entry("task").or_insert_with(|| json!(slot));
            }
            entries.push(e);
        }
    } else {
        return bad("auxiliary body must be a JSON object");
    }
    if entries.is_empty() {
        return bad("no auxiliary assignments supplied");
    }
    // Validate the whole batch before any write (M8):
    // `apply_aux_entry` stages `api_key` into memory, so applying
    // entries one by one writes nothing; the pair publish below
    // runs only once every entry applied cleanly. The config
    // flock above stays held across validation and application.
    for entry in &entries {
        if !entry.is_object() {
            return bad("auxiliary assignment must be an object");
        }
        if str_of(entry, "task") == "__reset__" {
            continue;
        }
        if let Err(e) = validate_aux_entry(entry, &known) {
            return e;
        }
    }
    let mut pending_env: BTreeMap<String, String> = BTreeMap::new();
    for entry in &entries {
        if !entry.is_object() {
            return bad("auxiliary assignment must be an object");
        }
        if str_of(entry, "task") == "__reset__" {
            for slot in &known {
                let mut slot_cfg = aux
                    .get(slot)
                    .cloned()
                    .filter(|v| v.is_object())
                    .unwrap_or_else(|| json!({}));
                let obj = slot_cfg.as_object_mut().expect("object slot");
                obj.insert("provider".into(), json!("auto"));
                obj.insert("model".into(), json!(""));
                obj.remove("reasoning_effort");
                obj.remove("base_url");
                obj.remove("api_key");
                obj.remove("key_env");
                aux.insert(slot.clone(), slot_cfg);
            }
            continue;
        }
        if let Err(e) = apply_aux_entry(&mut aux, entry, &known, &mut pending_env) {
            return e;
        }
    }
    if let Some(obj) = config.as_object_mut() {
        obj.insert("auxiliary".into(), Value::Object(aux));
    }
    if pending_env.is_empty() {
        if let Err(e) = write_config_file_locked(&home, &config) {
            return e;
        }
    } else {
        // Pair publish: `.env` and `config.yaml` stage together
        // and rename together under the flock; a failure between
        // the renames restores both files from backups (see
        // `publish_aux_pair_inner`).
        let mut env_values = read_env_file(&home);
        env_values.extend(pending_env);
        let mut env_text = String::new();
        for (key, value) in &env_values {
            env_text.push_str(&format!("{key}={value}\n"));
        }
        let yaml_text = match hermes_yaml::emit_yaml(&config) {
            Ok(text) => text,
            Err(e) => return server_err(format!("config.yaml emit: {e}")),
        };
        if let Err(e) = publish_aux_pair(&home, env_text.as_bytes(), yaml_text.as_bytes()) {
            return e;
        }
    }
    let mut out = auxiliary_response(&config);
    if let Some(obj) = out.as_object_mut() {
        obj.insert("ok".into(), json!(true));
    }
    Json(out).into_response()
}

// ---- MoA (port of hermes_cli/moa_config.py normalization) ---------------------

const MOA_DEFAULT_PRESET: &str = "default";
const MOA_FLAT_KEYS: &[&str] = &[
    "reference_models",
    "aggregator",
    "reference_temperature",
    "aggregator_temperature",
    "reference_timeout",
    "degraded_reference_policy",
    "fanout",
    "enabled",
];

fn moa_default_refs() -> Value {
    json!([
        { "provider": "openai-codex", "model": "gpt-6.1-sol", "enabled": true },
        { "provider": "openrouter", "model": "deepseek/deepseek-v4-pro", "enabled": true },
    ])
}

fn moa_default_aggregator() -> Value {
    json!({ "provider": "openrouter", "model": "anthropic/claude-opus-4.8" })
}

fn coerce_bool(value: Option<&Value>, default: bool) -> bool {
    match value {
        None | Some(Value::Null) => default,
        Some(Value::Bool(b)) => *b,
        Some(Value::String(s)) => match s.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => true,
            "0" | "false" | "no" | "off" => false,
            _ => default,
        },
        Some(other) => !other.is_null(),
    }
}

fn coerce_f64(value: Option<&Value>, positive: bool) -> Option<f64> {
    let n = match value {
        None | Some(Value::Null) => return None,
        Some(Value::Bool(_)) => return None,
        Some(Value::Number(n)) => n.as_f64()?,
        Some(Value::String(s)) => {
            let t = s.trim();
            if t.is_empty() {
                return None;
            }
            t.parse::<f64>().ok()?
        }
        Some(_) => return None,
    };
    if !n.is_finite() || (positive && n <= 0.0) {
        return None;
    }
    Some(n)
}

fn clean_reasoning_effort(value: Option<&Value>) -> Option<String> {
    let s = value?.as_str()?.trim().to_ascii_lowercase();
    if REASONING_EFFORTS.contains(&s.as_str()) {
        Some(s)
    } else {
        None
    }
}

/// Problem mirror of Python `_slot_problem`; `None` = complete slot.
fn moa_slot_problem(slot: Option<&Value>) -> Option<String> {
    let Some(Value::Object(map)) = slot else {
        return Some("must be an object with 'provider' and 'model'".into());
    };
    let provider = map
        .get("provider")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    let model = map
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    if provider.is_empty() && model.is_empty() {
        return Some("provider and model are required".into());
    }
    if provider.is_empty() {
        return Some("provider is required".into());
    }
    if model.is_empty() {
        return Some(format!(
            "model is required (provider '{provider}' has no model selected)"
        ));
    }
    if provider.eq_ignore_ascii_case("moa") {
        return Some(
            "the Mixture of Agents provider cannot be used inside a preset (recursive MoA)".into(),
        );
    }
    None
}

fn clean_moa_slot(slot: &Value, include_enabled: bool) -> Option<Value> {
    if moa_slot_problem(Some(slot)).is_some() {
        return None;
    }
    let provider = str_of(slot, "provider");
    let model = str_of(slot, "model");
    let mut out = Map::new();
    out.insert("provider".into(), json!(provider));
    out.insert("model".into(), json!(model));
    if let Some(effort) = clean_reasoning_effort(slot.get("reasoning_effort")) {
        out.insert("reasoning_effort".into(), json!(effort));
    }
    if include_enabled {
        out.insert(
            "enabled".into(),
            json!(coerce_bool(slot.get("enabled"), true)),
        );
    }
    Some(Value::Object(out))
}

fn moa_reference_slots(raw_refs: Option<&Value>) -> Vec<Value> {
    match raw_refs {
        Some(Value::String(s)) => match serde_json::from_str::<Value>(s) {
            Ok(Value::Array(items)) => items,
            Ok(single) => vec![single],
            Err(_) => Vec::new(),
        },
        Some(Value::Array(items)) => items.clone(),
        Some(Value::Object(_)) => vec![raw_refs.cloned().unwrap()],
        _ => Vec::new(),
    }
}

fn coerce_fanout(value: Option<&Value>) -> String {
    let resolve_n = |n: Option<&Value>| -> String {
        let count = coerce_f64(n, false)
            .filter(|f| f.fract() == 0.0)
            .map(|f| f as i64)
            .unwrap_or(0);
        if count >= 2 {
            format!("every_n:{count}")
        } else if count == 1 {
            "per_iteration".into()
        } else {
            "user_turn".into()
        }
    };
    match value {
        Some(Value::Object(map)) => {
            let mode = map
                .get("mode")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            if mode == "every_n" {
                resolve_n(map.get("n"))
            } else {
                coerce_fanout(Some(&json!(mode)))
            }
        }
        Some(Value::String(s)) => {
            let mode = s.trim().to_ascii_lowercase();
            if mode == "per_iteration" || mode == "user_turn" {
                return mode;
            }
            if let Some(rest) = mode.strip_prefix("every_n") {
                let rest = rest.trim().strip_prefix(':').map(str::trim).unwrap_or("");
                let count: i64 = rest.parse().unwrap_or(0);
                if count >= 2 {
                    return format!("every_n:{count}");
                } else if count == 1 {
                    return "per_iteration".into();
                }
                return "user_turn".into();
            }
            "user_turn".into()
        }
        _ => "user_turn".into(),
    }
}

fn coerce_privacy_filter(value: Option<&Value>) -> String {
    match value {
        Some(Value::Bool(true)) => "full".into(),
        Some(Value::String(s)) => {
            let mode = s.trim().to_ascii_lowercase();
            if mode == "display" || mode == "full" {
                mode
            } else if ["true", "on", "yes", "1"].contains(&mode.as_str()) {
                "full".into()
            } else {
                String::new()
            }
        }
        _ => String::new(),
    }
}

fn normalize_moa_preset(raw: &Value) -> Value {
    let empty = json!({});
    let raw = if raw.is_object() { raw } else { &empty };
    let refs: Vec<Value> = moa_reference_slots(raw.get("reference_models"))
        .iter()
        .filter_map(|s| clean_moa_slot(s, true))
        .collect();
    let refs = if refs.is_empty() {
        moa_default_refs()
    } else {
        Value::Array(refs)
    };
    let aggregator = raw
        .get("aggregator")
        .and_then(|a| clean_moa_slot(a, false))
        .unwrap_or_else(moa_default_aggregator);
    let policy = str_of(raw, "degraded_reference_policy").to_ascii_lowercase();
    json!({
        "enabled": coerce_bool(raw.get("enabled"), true),
        "reference_models": refs,
        "aggregator": aggregator,
        "reference_temperature": coerce_f64(raw.get("reference_temperature"), false),
        "aggregator_temperature": coerce_f64(raw.get("aggregator_temperature"), false),
        "reference_timeout": coerce_f64(raw.get("reference_timeout"), true),
        "degraded_reference_policy": if policy == "silent" { "silent" } else { "loud" },
        "fanout": coerce_fanout(raw.get("fanout")),
    })
}

/// Port of `normalize_moa_config`: named presets + flattened default view.
fn normalize_moa_config(raw: &Value) -> Value {
    let empty = json!({});
    let raw = if raw.is_object() { raw } else { &empty };
    let mut presets = Map::new();
    if let Some(map) = raw.get("presets").and_then(Value::as_object) {
        for (name, preset) in map {
            let clean_name = name.trim();
            if !clean_name.is_empty() {
                presets.insert(clean_name.to_owned(), normalize_moa_preset(preset));
            }
        }
    }
    if presets.is_empty() {
        presets.insert(MOA_DEFAULT_PRESET.to_owned(), normalize_moa_preset(raw));
    }
    let requested_default = str_of(raw, "default_preset");
    let default_name = if presets.contains_key(&requested_default) && !requested_default.is_empty()
    {
        requested_default
    } else {
        presets
            .keys()
            .next()
            .cloned()
            .unwrap_or_else(|| MOA_DEFAULT_PRESET.into())
    };
    let requested_active = str_of(raw, "active_preset");
    let active_name = if presets.contains_key(&requested_active) && !requested_active.is_empty() {
        requested_active
    } else {
        String::new()
    };
    let default_preset = presets
        .get(&default_name)
        .cloned()
        .unwrap_or_else(|| normalize_moa_preset(raw));
    let mut out = Map::new();
    out.insert("default_preset".into(), json!(default_name));
    out.insert("active_preset".into(), json!(active_name));
    out.insert("presets".into(), Value::Object(presets));
    if let Some(flat) = default_preset.as_object() {
        for key in MOA_FLAT_KEYS {
            if let Some(v) = flat.get(*key) {
                out.insert((*key).into(), v.clone());
            }
        }
    }
    out.insert(
        "privacy_filter".into(),
        json!(coerce_privacy_filter(raw.get("privacy_filter"))),
    );
    Value::Object(out)
}

/// Port of `validate_moa_payload` (reject-don't-repair at write time).
fn validate_moa_payload(raw: &Value) -> Vec<String> {
    if !raw.is_object() {
        return vec!["MoA config must be an object".into()];
    }
    let mut presets_map: Map<String, Value> = Map::new();
    match raw.get("presets") {
        Some(Value::Object(map)) if !map.is_empty() => presets_map = map.clone(),
        _ => {
            presets_map.insert(MOA_DEFAULT_PRESET.into(), raw.clone());
        }
    }
    let mut problems = Vec::new();
    for (name, preset) in &presets_map {
        let label = if name.trim().is_empty() {
            "(unnamed)".to_owned()
        } else {
            name.clone()
        };
        if !preset.is_object() {
            problems.push(format!("preset '{label}': must be an object"));
            continue;
        }
        let refs = moa_reference_slots(preset.get("reference_models"));
        let issues: Vec<Option<String>> = refs.iter().map(|s| moa_slot_problem(Some(s))).collect();
        for (i, issue) in issues.iter().enumerate() {
            if let Some(issue) = issue {
                problems.push(format!("preset '{label}' reference {}: {issue}", i + 1));
            }
        }
        if refs.is_empty() || issues.iter().all(|i| i.is_some()) {
            problems.push(format!(
                "preset '{label}': needs at least one complete reference model"
            ));
        }
        if let Some(issue) = moa_slot_problem(preset.get("aggregator")) {
            problems.push(format!("preset '{label}' aggregator: {issue}"));
        }
    }
    problems
}

fn moa_slot_dict(slot: &Value) -> Value {
    let mut out = Map::new();
    if let Some(map) = slot.as_object() {
        for (k, v) in map {
            if !v.is_null() {
                out.insert(k.clone(), v.clone());
            }
        }
    }
    // Include the declared fields with defaults so a round-trip keeps shape.
    out.entry("provider").or_insert_with(|| json!(""));
    out.entry("model").or_insert_with(|| json!(""));
    out.entry("enabled").or_insert_with(|| json!(true));
    Value::Object(out)
}

fn moa_preset_dict(preset: &Value) -> Value {
    let refs: Vec<Value> = preset
        .get("reference_models")
        .and_then(Value::as_array)
        .map(|items| items.iter().map(moa_slot_dict).collect())
        .unwrap_or_default();
    let aggregator = preset
        .get("aggregator")
        .map(moa_slot_dict)
        .unwrap_or_else(|| json!({ "provider": "", "model": "", "enabled": true }));
    let num_or_null =
        |v: Option<&Value>| -> Value { coerce_f64(v, false).map_or(Value::Null, |n| json!(n)) };
    json!({
        "reference_models": refs,
        "aggregator": aggregator,
        "reference_temperature": num_or_null(preset.get("reference_temperature")),
        "aggregator_temperature": num_or_null(preset.get("aggregator_temperature")),
        "reference_timeout": num_or_null(preset.get("reference_timeout")),
        "degraded_reference_policy": preset.get("degraded_reference_policy").cloned().unwrap_or_else(|| json!("loud")),
        "fanout": preset.get("fanout").cloned().unwrap_or(Value::Null),
        "enabled": coerce_bool(preset.get("enabled"), true),
    })
}

pub async fn get_moa(State(state): State<DashboardState>, uri: axum::http::Uri) -> Response {
    let query = parse_query(uri.query().unwrap_or(""));
    let home = match profile_home(&state, query.profile.as_deref()) {
        Ok(h) => h,
        Err(e) => return e,
    };
    let config = match read_config_file(&home) {
        Ok(c) => c,
        Err(e) => return e,
    };
    let raw = config.get("moa").cloned().unwrap_or_else(|| json!({}));
    Json(normalize_moa_config(&raw)).into_response()
}

pub async fn put_moa(
    State(state): State<DashboardState>,
    uri: axum::http::Uri,
    Json(body): Json<Value>,
) -> Response {
    if !body.is_object() {
        return bad("MoA body must be a JSON object");
    }
    // reference_timeout must be finite-positive when present (Pydantic guard).
    if let Some(v) = body.get("reference_timeout")
        && !v.is_null()
        && coerce_f64(Some(v), true).is_none()
    {
        return err(
            StatusCode::UNPROCESSABLE_ENTITY,
            "reference_timeout must be a finite positive number",
        );
    }
    let query = parse_query(uri.query().unwrap_or(""));
    let profile = body_profile(&body, query.profile.clone());
    let home = match profile_home(&state, profile.as_deref()) {
        Ok(h) => h,
        Err(e) => return e,
    };
    // Hold the shared config flock across re-read, merge, and
    // write so a concurrent writer's edits merge, not clobber.
    let _lock = match lock_profile_config(&home) {
        Ok(lock) => lock,
        Err(e) => return e,
    };
    let mut config = match read_config_file(&home) {
        Ok(c) => c,
        Err(e) => return e,
    };
    if !config.is_object() {
        config = json!({});
    }
    let existing_moa = config.get("moa").cloned().unwrap_or(Value::Null);

    let has_presets = body
        .get("presets")
        .and_then(Value::as_object)
        .is_some_and(|m| !m.is_empty());
    let mut raw: Value = if has_presets {
        let presets_obj = body
            .get("presets")
            .and_then(Value::as_object)
            .expect("presets");
        let mut presets = Map::new();
        for (name, preset) in presets_obj {
            presets.insert(name.clone(), moa_preset_dict(preset));
        }
        json!({
            "default_preset": str_of(&body, "default_preset"),
            "active_preset": str_of(&body, "active_preset"),
            "presets": Value::Object(presets),
            "reference_timeout": body.get("reference_timeout").cloned().unwrap_or(Value::Null),
            "degraded_reference_policy": body.get("degraded_reference_policy").cloned().unwrap_or_else(|| json!("loud")),
        })
    } else {
        // Legacy flat payload: the top level is the default preset.
        moa_preset_dict(&body)
    };
    if let Some(existing) = existing_moa.as_object()
        && let Some(pf) = existing.get("privacy_filter")
        && let Some(obj) = raw.as_object_mut()
    {
        obj.insert("privacy_filter".into(), pf.clone());
    }

    let problems = validate_moa_payload(&raw);
    if !problems.is_empty() {
        return err(
            StatusCode::UNPROCESSABLE_ENTITY,
            format!("Invalid MoA config: {}", problems.join("; ")),
        );
    }

    let mut normalized = normalize_moa_config(&raw);
    if !has_presets && existing_moa.is_object() {
        // Keep the existing default preset name + valid active selection.
        let existing_presets = existing_moa
            .get("presets")
            .and_then(Value::as_object)
            .cloned();
        let existing_default = str_of(&existing_moa, "default_preset");
        let existing_active = str_of(&existing_moa, "active_preset");
        if let Some(existing_presets) = existing_presets {
            if !existing_default.is_empty() && existing_presets.contains_key(&existing_default) {
                let synthesized = str_of(&normalized, "default_preset");
                if synthesized != existing_default
                    && let Some(map) = normalized.get_mut("presets").and_then(Value::as_object_mut)
                    && map.contains_key(&synthesized)
                {
                    let preset = map.remove(&synthesized).unwrap_or(Value::Null);
                    map.insert(existing_default.clone(), preset);
                    if let Some(obj) = normalized.as_object_mut() {
                        obj.insert("default_preset".into(), json!(existing_default.clone()));
                    }
                }
            }
            if !existing_active.is_empty() && existing_presets.contains_key(&existing_active) {
                let still_there = normalized
                    .get("presets")
                    .and_then(Value::as_object)
                    .is_some_and(|m| m.contains_key(&existing_active));
                if still_there && let Some(obj) = normalized.as_object_mut() {
                    obj.insert("active_preset".into(), json!(existing_active));
                }
            }
        }
    }

    if let Some(obj) = config.as_object_mut() {
        obj.insert("moa".into(), normalized.clone());
    }
    if let Err(e) = write_config_file_locked(&home, &config) {
        return e;
    }
    let mut out = normalized;
    if let Some(obj) = out.as_object_mut() {
        obj.insert("ok".into(), json!(true));
    }
    Json(out).into_response()
}

// ---- recommended-default -------------------------------------------------------

fn is_frontier_model(id: &str) -> bool {
    let lowered = id.to_ascii_lowercase();
    lowered.contains("opus") || lowered.contains("fable")
}

fn registry_default_model(profile: &hermes_providers::ProviderProfile) -> String {
    // default_model-ish fields via serde extraction, then auxiliaries, then
    // the curated fallback list with the silent-default policy (prefer a
    // non-frontier model; frontier-only lists fall back to the first entry).
    let serialized = serde_json::to_value(profile).unwrap_or(Value::Null);
    for key in ["default_model", "default", "model"] {
        if let Some(s) = serialized.get(key).and_then(Value::as_str)
            && !s.trim().is_empty()
        {
            return s.trim().to_owned();
        }
    }
    if !profile.default_aux_model.trim().is_empty() {
        return profile.default_aux_model.trim().to_owned();
    }
    if let Some(first) = profile
        .fallback_models
        .iter()
        .find(|m| !m.trim().is_empty() && !is_frontier_model(m))
    {
        return first.trim().to_owned();
    }
    profile
        .fallback_models
        .first()
        .map(|m| m.trim().to_owned())
        .unwrap_or_default()
}

fn slugify(raw: &str) -> String {
    let mut out = String::new();
    let mut last_dash = false;
    for c in raw.trim().chars() {
        if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
            out.push(c.to_ascii_lowercase());
            last_dash = c == '-';
        } else if !last_dash && !out.is_empty() {
            out.push('-');
            last_dash = true;
        }
    }
    let slug = out.trim_matches(['-', '_']).to_owned();
    if slug.is_empty() {
        "custom".to_owned()
    } else {
        slug
    }
}

pub async fn get_recommended_default(
    State(state): State<DashboardState>,
    uri: axum::http::Uri,
) -> Response {
    let query = parse_query(uri.query().unwrap_or(""));
    let raw_query = uri.query().unwrap_or("");
    let provider_param = raw_query
        .split('&')
        .filter_map(|pair| pair.split_once('='))
        .find(|(k, _)| *k == "provider")
        .map(|(_, v)| {
            v.replace('+', " ")
                .replace("%3A", ":")
                .replace("%3a", ":")
                .replace("%2F", "/")
                .replace("%2f", "/")
        })
        .unwrap_or_default();
    let slug = provider_param.trim().to_ascii_lowercase();
    let home = match profile_home(&state, query.profile.as_deref()) {
        Ok(h) => h,
        Err(e) => return e,
    };
    let config = read_config_file(&home).unwrap_or_else(|_| json!({}));

    // Registry profiles first.
    let registry = hermes_providers::ProviderRegistry::new();
    let mut model = String::new();
    if !slug.is_empty()
        && let Some(profile) = registry.resolve_provider(&slug)
    {
        model = registry_default_model(&profile);
    }
    // Custom endpoints configured for this profile carry their own default.
    if model.is_empty()
        && !slug.is_empty()
        && let Some(map) = config.get("providers").and_then(Value::as_object)
    {
        for (key, entry) in map {
            if key.eq_ignore_ascii_case(&slug) || slugify(&str_of(entry, "name")) == slug {
                let candidate = str_of(entry, "model");
                let candidate = if candidate.is_empty() {
                    str_of(entry, "default_model")
                } else {
                    candidate
                };
                if !candidate.is_empty() {
                    model = candidate;
                }
                break;
            }
        }
    }
    if model.is_empty()
        && !slug.is_empty()
        && let Some(items) = config.get("custom_providers").and_then(Value::as_array)
    {
        for entry in items {
            if slugify(&str_of(entry, "name")) == slug {
                let candidate = str_of(entry, "model");
                if !candidate.is_empty() {
                    model = candidate;
                }
                break;
            }
        }
    }
    Json(json!({
        "provider": slug,
        "model": model,
        "free_tier": Value::Null,
    }))
    .into_response()
}

// ---- local models (confined scan of <home>/models) ---------------------------

fn local_model_id(file_name: &str) -> String {
    let stem = Path::new(file_name)
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    // Strip a split-part suffix (-00001-of-00002), mirroring _model_id_for.
    let bytes = stem.as_bytes();
    if stem.len() > 17 {
        let suffix = &stem[stem.len() - 17..];
        let shape_ok = suffix.starts_with('-')
            && suffix
                .get(6..11)
                .is_some_and(|s| s.bytes().all(|b| b.is_ascii_digit()))
            && suffix.get(11..15) == Some("-of-")
            && suffix
                .get(15..)
                .is_some_and(|s| s.bytes().all(|b| b.is_ascii_digit()));
        if shape_ok {
            return stem[..stem.len() - 17].to_owned();
        }
        let _ = bytes;
    }
    stem
}

pub async fn list_local_models(
    State(state): State<DashboardState>,
    uri: axum::http::Uri,
) -> Response {
    let query = parse_query(uri.query().unwrap_or(""));
    let home = match profile_home(&state, query.profile.as_deref()) {
        Ok(h) => h,
        Err(e) => return e,
    };
    let dir = home.join("models");
    let empty =
        Json(json!({ "models": [], "models_dir": dir.display().to_string() })).into_response();
    let canonical_dir = match dir.canonicalize() {
        Ok(c) if c.is_dir() => c,
        _ => return empty,
    };
    let entries = match std::fs::read_dir(&canonical_dir) {
        Ok(e) => e,
        Err(_) => return empty,
    };
    // Group split parts under one model id; size sums the parts present.
    let mut grouped: BTreeMap<String, (String, PathBuf, u64)> = BTreeMap::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(ext) = path.extension().and_then(|s| s.to_str()) else {
            continue;
        };
        if !["gguf", "safetensors", "bin"].contains(&ext.to_ascii_lowercase().as_str()) {
            continue;
        }
        let Ok(meta) = entry.metadata() else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        // Confined: canonical target must stay inside the models dir.
        let Ok(canonical) = path.canonicalize() else {
            continue;
        };
        if !canonical.starts_with(&canonical_dir) {
            continue;
        }
        let file_name = path
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default();
        let id = local_model_id(&file_name);
        if id.is_empty() {
            continue;
        }
        let slot = grouped
            .entry(id.clone())
            .or_insert_with(|| (file_name.clone(), path.clone(), 0));
        slot.2 = slot.2.saturating_add(meta.len());
        let _ = id;
    }
    let models: Vec<Value> = grouped
        .into_iter()
        .map(|(id, (name, path, size))| {
            json!({
                "id": id,
                "name": name,
                "size": size,
                "size_bytes": size,
                "path": path.display().to_string(),
            })
        })
        .collect();
    Json(json!({
        "models": models,
        "models_dir": dir.display().to_string(),
    }))
    .into_response()
}

// ---- custom endpoints ---------------------------------------------------------

const DESKTOP_API_MODES: &[&str] = &["chat_completions", "codex_responses", "anthropic_messages"];

fn endpoint_api_mode(entry: &Value) -> String {
    let raw = str_of(entry, "api_mode");
    let raw = if raw.is_empty() {
        str_of(entry, "transport")
    } else {
        raw
    };
    let mode = raw.to_ascii_lowercase();
    if DESKTOP_API_MODES.contains(&mode.as_str()) {
        mode
    } else {
        String::new()
    }
}

fn endpoint_models(entry: &Value) -> Vec<String> {
    let mut models: Vec<String> = Vec::new();
    match entry.get("models") {
        Some(Value::Object(map)) => {
            for k in map.keys() {
                if !k.trim().is_empty() {
                    models.push(k.trim().to_owned());
                }
            }
        }
        Some(Value::Array(items)) => {
            for item in items {
                if let Some(s) = item.as_str()
                    && !s.trim().is_empty()
                {
                    models.push(s.trim().to_owned());
                }
            }
        }
        _ => {}
    }
    let default_model = {
        let m = str_of(entry, "model");
        if m.is_empty() {
            str_of(entry, "default_model")
        } else {
            m
        }
    };
    if !default_model.is_empty() {
        models.insert(0, default_model);
    }
    let mut seen = BTreeSet::new();
    models.retain(|m| seen.insert(m.clone()));
    models
}

fn endpoint_key_display(entry: &Value) -> (bool, Option<String>) {
    let plaintext = str_of(entry, "api_key");
    if !plaintext.is_empty() {
        return (true, Some(hermes_security::mask_token(&plaintext)));
    }
    let key_env = str_of(entry, "key_env");
    if !key_env.is_empty() {
        return (true, Some(format!("${{{key_env}}}")));
    }
    (false, None)
}

fn coerce_provider_id(raw: &str) -> String {
    let trimmed = raw.trim();
    let stripped = trimmed
        .strip_prefix("custom:")
        .or_else(|| trimmed.strip_prefix("Custom:"))
        .unwrap_or(trimmed);
    stripped.trim().to_ascii_lowercase()
}

fn model_names_provider(config: &Value, provider_key: &str, entry: Option<&Value>) -> bool {
    let model_cfg = config.get("model").cloned().unwrap_or(Value::Null);
    let current = str_of(&model_cfg, "provider").to_ascii_lowercase();
    let current = current
        .strip_prefix("custom:")
        .unwrap_or(&current)
        .to_owned();
    if current == coerce_provider_id(provider_key) {
        return true;
    }
    if let Some(entry) = entry {
        let name = str_of(entry, "name");
        if !name.is_empty() && current == coerce_provider_id(&name) {
            return true;
        }
    }
    false
}

fn endpoint_context_length(entry: &Value, model: &str) -> Value {
    if let Some(n) = entry.get("context_length").and_then(Value::as_u64)
        && n > 0
    {
        return json!(n);
    }
    if !model.is_empty()
        && let Some(n) = entry
            .get("models")
            .and_then(|m| m.get(model))
            .and_then(|m| m.get("context_length"))
            .and_then(Value::as_u64)
        && n > 0
    {
        return json!(n);
    }
    Value::Null
}

fn endpoint_row(
    config: &Value,
    endpoint_id: &str,
    name: &str,
    base_url: &str,
    entry: &Value,
    source: &str,
) -> Value {
    let models = endpoint_models(entry);
    let model = {
        let m = str_of(entry, "model");
        if !m.is_empty() {
            m
        } else {
            let d = str_of(entry, "default_model");
            if !d.is_empty() {
                d
            } else {
                models.first().cloned().unwrap_or_default()
            }
        }
    };
    let (has_api_key, api_key_preview) = endpoint_key_display(entry);
    let discover = entry
        .get("discover_models")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    json!({
        "id": endpoint_id,
        "name": if name.is_empty() { endpoint_id.to_owned() } else { name.to_owned() },
        "base_url": base_url,
        "model": model,
        "models": models,
        "api_mode": endpoint_api_mode(entry),
        "context_length": endpoint_context_length(entry, &str_of(entry, "model")),
        "discover_models": discover,
        "has_api_key": has_api_key,
        "api_key_preview": api_key_preview,
        "is_current": model_names_provider(config, endpoint_id, Some(entry)),
        "source": source,
    })
}

fn entry_base_url(entry: &Value) -> String {
    for key in ["base_url", "url", "api"] {
        let v = str_of(entry, key);
        if !v.is_empty() {
            return v;
        }
    }
    String::new()
}

fn custom_endpoint_response(config: &Value) -> Value {
    let (current_model, current_provider) = main_model_fields(config);
    let model_cfg = config.get("model").cloned().unwrap_or(Value::Null);
    let current_base_url = str_of(&model_cfg, "base_url");
    let mut endpoints: Vec<Value> = Vec::new();
    let mut seen_ids: BTreeSet<String> = BTreeSet::new();
    let mut seen_slugs: BTreeSet<String> = BTreeSet::new();

    if let Some(providers) = config.get("providers").and_then(Value::as_object) {
        for (provider_id, entry) in providers {
            if !entry.is_object() {
                continue;
            }
            let base_url = entry_base_url(entry);
            if base_url.is_empty() {
                continue;
            }
            let name = str_of(entry, "name");
            seen_ids.insert(provider_id.clone());
            seen_slugs.insert(slugify(provider_id));
            seen_slugs.insert(slugify(&name));
            endpoints.push(endpoint_row(
                config,
                provider_id,
                &name,
                &base_url,
                entry,
                "providers",
            ));
        }
    }

    let is_bare_custom =
        current_provider.eq_ignore_ascii_case("custom") && !current_base_url.is_empty();
    if let Some(legacy) = config.get("custom_providers").and_then(Value::as_array) {
        for entry in legacy {
            if !entry.is_object() {
                continue;
            }
            // Rows promoted into `providers` carry provider_key; skip those.
            if !str_of(entry, "provider_key").is_empty() {
                continue;
            }
            let name = str_of(entry, "name");
            let base_url = entry_base_url(entry);
            if name.is_empty() || base_url.is_empty() {
                continue;
            }
            let endpoint_id = slugify(&name);
            if seen_ids.contains(&endpoint_id) || seen_slugs.contains(&endpoint_id) {
                continue;
            }
            seen_ids.insert(endpoint_id.clone());
            let mut row = endpoint_row(
                config,
                &endpoint_id,
                &name,
                &base_url,
                entry,
                "custom_providers",
            );
            if is_bare_custom
                && base_url.trim_end_matches('/') == current_base_url.trim_end_matches('/')
                && let Some(obj) = row.as_object_mut()
            {
                obj.insert("is_current".into(), json!(true));
            }
            endpoints.push(row);
        }
    }

    let any_current = endpoints
        .iter()
        .any(|e| e.get("is_current").and_then(Value::as_bool) == Some(true));
    if is_bare_custom && !any_current && !seen_ids.contains("custom") {
        let bare_entry = json!({
            "model": current_model,
            "base_url": current_base_url,
        });
        endpoints.insert(
            0,
            endpoint_row(
                config,
                "custom",
                "Custom",
                &current_base_url,
                &bare_entry,
                "direct-config",
            ),
        );
    }

    json!({
        "endpoints": endpoints,
        "current": {
            "provider": current_provider,
            "model": current_model,
            "base_url": current_base_url,
        },
    })
}

/// Resolve `(stored_key, entry)` from a `providers` map by exact key, then
/// slug/name match (Python `_resolve_custom_endpoint_entry` + name fallback).
fn resolve_provider_entry<'a>(
    providers: &'a Map<String, Value>,
    query: &str,
) -> Option<(String, &'a Value)> {
    if let Some(entry) = providers.get(query) {
        return Some((query.to_owned(), entry));
    }
    let slug = slugify(query);
    if let Some(entry) = providers.get(&slug) {
        return Some((slug, entry));
    }
    for (key, entry) in providers {
        if slugify(key) == slug || slugify(&str_of(entry, "name")) == slug {
            return Some((key.clone(), entry));
        }
    }
    None
}

fn pop_legacy_custom_provider(config: &mut Value, slug: &str) -> Option<Value> {
    let list = config.get_mut("custom_providers")?.as_array_mut()?;
    let idx = list
        .iter()
        .position(|e| slugify(&str_of(e, "name")) == slug)?;
    Some(list.remove(idx))
}

fn custom_endpoint_key_env(entry: &Value, endpoint_id: &str) -> String {
    let current = str_of(entry, "key_env");
    if current.starts_with("HERMES_CUSTOM_") || current.starts_with("HERMES_PROVIDER_") {
        return current;
    }
    let slug = endpoint_id
        .to_ascii_uppercase()
        .chars()
        .map(|c| {
            if c.is_ascii_uppercase() || c.is_ascii_digit() {
                c
            } else {
                '_'
            }
        })
        .collect::<String>()
        .trim_matches('_')
        .to_owned();
    if slug.is_empty() {
        "HERMES_CUSTOM_API_KEY".into()
    } else {
        format!("HERMES_CUSTOM_{slug}_API_KEY")
    }
}

fn is_env_ref(value: &str) -> bool {
    let t = value.trim();
    t.starts_with("${") && t.ends_with('}') && t.len() > 3
}

fn is_redacted_preview(value: &str) -> bool {
    let t = value.trim();
    t == "***"
        || t.starts_with("[REDACTED")
        || (t.contains("...") && t.len() <= 24 && !t.contains(' '))
}

fn url_origin(url: &str) -> String {
    let trimmed = url.trim().trim_end_matches('/');
    let Some((scheme, rest)) = trimmed.split_once("://") else {
        return trimmed.to_ascii_lowercase();
    };
    let host_port = rest.split('/').next().unwrap_or("");
    let host_port = host_port.rsplit('@').next().unwrap_or(host_port);
    format!(
        "{}://{}",
        scheme.to_ascii_lowercase(),
        host_port.to_ascii_lowercase()
    )
}

fn url_has_scheme_host(url: &str) -> bool {
    let Some((scheme, rest)) = url.trim().split_once("://") else {
        return false;
    };
    !scheme.is_empty() && !rest.split('/').next().unwrap_or("").is_empty()
}

pub async fn list_custom_endpoints(
    State(state): State<DashboardState>,
    uri: axum::http::Uri,
) -> Response {
    let query = parse_query(uri.query().unwrap_or(""));
    let home = match profile_home(&state, query.profile.as_deref()) {
        Ok(h) => h,
        Err(e) => return e,
    };
    match read_config_file(&home) {
        Ok(cfg) => Json(custom_endpoint_response(&cfg)).into_response(),
        Err(e) => e,
    }
}

pub async fn upsert_custom_endpoint(
    State(state): State<DashboardState>,
    uri: axum::http::Uri,
    Json(body): Json<Value>,
) -> Response {
    if !body.is_object() {
        return bad("custom endpoint body must be a JSON object");
    }
    let query = parse_query(uri.query().unwrap_or(""));
    let profile = body_profile(&body, query.profile.clone());
    let home = match profile_home(&state, profile.as_deref()) {
        Ok(h) => h,
        Err(e) => return e,
    };
    let name = str_of(&body, "name");
    let base_url = str_of(&body, "base_url").trim_end_matches('/').to_owned();
    let model_in = str_of(&body, "model");
    if name.is_empty() {
        return bad("name required");
    }
    if base_url.is_empty() || !url_has_scheme_host(&base_url) {
        return bad("base_url must include scheme and host");
    }
    if model_in.is_empty() {
        return bad("model required");
    }
    let id_query = {
        let i = str_of(&body, "id");
        if i.is_empty() { name.clone() } else { i }
    };

    // Hold the shared config flock across re-read, merge, `.env`
    // key writes (locked variants; the flock is not re-entrant),
    // and the config write.
    let _lock = match lock_profile_config(&home) {
        Ok(lock) => lock,
        Err(e) => return e,
    };
    let mut config = match read_config_file(&home) {
        Ok(c) => c,
        Err(e) => return e,
    };
    if !config.is_object() {
        config = json!({});
    }

    // Resolve existing providers entry, else promote a legacy row.
    let providers_snapshot: Map<String, Value> = config
        .get("providers")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let resolved = resolve_provider_entry(&providers_snapshot, &id_query);
    let (stored_key, existing): (Option<String>, Value) = match &resolved {
        Some((key, entry)) => (Some(key.clone()), (*entry).clone()),
        None => (None, json!({})),
    };
    let mut existing_entry = existing.clone();
    let mut promoted_legacy = false;
    if resolved.is_none() {
        let slug = slugify(&id_query);
        // Peek (without removing yet): a legacy row converts into providers.
        let legacy_peek = config
            .get("custom_providers")
            .and_then(Value::as_array)
            .and_then(|list| {
                list.iter()
                    .find(|e| slugify(&str_of(e, "name")) == slug)
                    .cloned()
            });
        if let Some(legacy) = legacy_peek {
            existing_entry = legacy;
            promoted_legacy = true;
        }
    }
    let endpoint_id = match &stored_key {
        Some(k) => coerce_provider_id(k),
        None => slugify(&id_query),
    };
    if promoted_legacy {
        let slug = slugify(&id_query);
        let _ = pop_legacy_custom_provider(&mut config, &slug);
    }

    // Origin-move credential guard (mirrors _drop_credentials_on_origin_move
    // for config-stored fields; pool rows have no Rust analogue here).
    let old_url = entry_base_url(&existing_entry);
    let submitted_key_present = body.get("api_key").is_some();
    if !old_url.is_empty() && url_origin(&old_url) != url_origin(&base_url) {
        let has_stored = [
            "api_key",
            "key_env",
            "api_key_env",
            "key_cmd",
            "extra_headers",
        ]
        .iter()
        .any(|f| {
            existing_entry.get(*f).is_some_and(|v| !v.is_null())
                && !str_of(&existing_entry, f).is_empty()
        });
        if has_stored && !submitted_key_present {
            return bad(format!(
                "The saved API key is for {old_url}, not {base_url}. Enter the API key for the new address to save this change."
            ));
        }
    }

    // Merge onto the existing entry (preserve hand-written keys).
    let mut entry = if existing_entry.is_object() {
        existing_entry.clone()
    } else {
        json!({})
    };
    {
        let obj = entry.as_object_mut().expect("entry object");
        for stale in ["api", "url", "baseUrl"] {
            obj.remove(stale);
        }
    }
    let discover = body
        .get("discover_models")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let mut model = model_in.clone();
    {
        let obj = entry.as_object_mut().expect("entry object");
        obj.insert("name".into(), json!(name));
        obj.insert("base_url".into(), json!(base_url));
        obj.insert("model".into(), json!(model.clone()));
        obj.insert("discover_models".into(), json!(discover));
    }
    // api_mode: null/absent keeps hand-written; "" clears; value pins.
    if body.get("api_mode").is_some() && !body.get("api_mode").unwrap().is_null() {
        let mode = str_of(&body, "api_mode");
        let obj = entry.as_object_mut().expect("entry object");
        obj.remove("transport");
        if mode.is_empty() {
            obj.remove("api_mode");
        } else if DESKTOP_API_MODES.contains(&mode.as_str()) {
            obj.insert("api_mode".into(), json!(mode));
        } else {
            return bad(
                "api_mode must be chat_completions, codex_responses, or anthropic_messages",
            );
        }
    }

    // Models map merge (+ discovered details, canonical-alias handling).
    let mut models_map: Map<String, Value> = entry
        .get("models")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let mut details: BTreeMap<String, Value> = BTreeMap::new();
    if let Some(items) = body.get("model_details").and_then(Value::as_array) {
        for item in items {
            let did = str_of(item, "id");
            if !did.is_empty() {
                details.insert(did, item.clone());
            }
        }
    }
    let mut candidates: Vec<String> = Vec::new();
    if let Some(items) = body.get("models").and_then(Value::as_array) {
        for item in items {
            if let Some(s) = item.as_str() {
                candidates.push(s.to_owned());
            }
        }
    }
    candidates.extend(details.keys().cloned());
    candidates.push(model.clone());
    for candidate in candidates {
        let model_id = candidate.trim().to_owned();
        if model_id.is_empty() {
            continue;
        }
        let mut row = models_map
            .get(&model_id)
            .cloned()
            .filter(|v| v.is_object())
            .unwrap_or_else(|| json!({}));
        if let Some(detail) = details.get(&model_id)
            && let Some(obj) = row.as_object_mut()
        {
            for field in ["canonical_model", "reasoning_effort"] {
                let v = str_of(detail, field);
                if !v.is_empty() {
                    obj.insert(field.into(), json!(v));
                }
            }
        }
        models_map.insert(model_id, row);
    }
    // Reasoning alias: persist canonical model + reasoning_overrides pin.
    if let Some(detail) = details.get(&model) {
        let canonical = str_of(detail, "canonical_model");
        if !canonical.is_empty() && canonical != model {
            let effort = str_of(detail, "reasoning_effort").to_ascii_lowercase();
            if REASONING_EFFORTS.contains(&effort.as_str()) && effort != "none" {
                let mut agent_cfg = config
                    .get("agent")
                    .cloned()
                    .filter(|v| v.is_object())
                    .unwrap_or_else(|| json!({}));
                let mut overrides = agent_cfg
                    .get("reasoning_overrides")
                    .and_then(Value::as_object)
                    .cloned()
                    .unwrap_or_default();
                overrides.insert(canonical.clone(), json!(effort));
                if let Some(obj) = agent_cfg.as_object_mut() {
                    obj.insert("reasoning_overrides".into(), Value::Object(overrides));
                }
                if let Some(obj) = config.as_object_mut() {
                    obj.insert("agent".into(), agent_cfg);
                }
            }
            model = canonical;
            entry
                .as_object_mut()
                .expect("entry object")
                .insert("model".into(), json!(model.clone()));
            models_map.entry(model.clone()).or_insert_with(|| json!({}));
        }
    }
    entry
        .as_object_mut()
        .expect("entry object")
        .insert("models".into(), Value::Object(models_map));

    // context_length present-null/<=0 clears both levels; >0 pins both.
    if body.get("context_length").is_some() {
        let ctx = body.get("context_length").and_then(Value::as_u64);
        let obj = entry.as_object_mut().expect("entry object");
        match ctx {
            Some(n) if n > 0 => {
                obj.insert("context_length".into(), json!(n));
            }
            _ => {
                obj.remove("context_length");
            }
        }
        if let Some(models) = entry.get_mut("models").and_then(Value::as_object_mut)
            && let Some(row) = models.get_mut(&model).and_then(Value::as_object_mut)
        {
            match ctx {
                Some(n) if n > 0 => {
                    row.insert("context_length".into(), json!(n));
                }
                _ => {
                    row.remove("context_length");
                }
            }
        }
    }

    // Key handling: value -> .env + key_env; "" -> clear; absent -> keep
    // (migrating any plaintext api_key into .env, as Python does).
    let env_var = custom_endpoint_key_env(&existing_entry, &endpoint_id);
    match body.get("api_key") {
        Some(Value::String(key)) if !key.trim().is_empty() => {
            let key = key.trim();
            if is_env_ref(key) || is_redacted_preview(key) {
                return bad("redacted credential preview cannot be saved; enter the real API key");
            }
            if let Err(e) = env_set_locked(&home, &env_var, key) {
                return e;
            }
            let obj = entry.as_object_mut().expect("entry object");
            obj.insert("key_env".into(), json!(env_var.clone()));
            obj.remove("api_key");
        }
        Some(Value::String(_)) => {
            if let Err(e) = env_remove_locked(&home, &env_var) {
                return e;
            }
            let obj = entry.as_object_mut().expect("entry object");
            obj.remove("key_env");
            obj.remove("api_key");
        }
        Some(_) => return bad("api_key must be a string or null"),
        None => {
            let plaintext = str_of(&existing_entry, "api_key");
            if !plaintext.is_empty() && !is_env_ref(&plaintext) {
                if let Err(e) = env_set_locked(&home, &env_var, &plaintext) {
                    return e;
                }
                let obj = entry.as_object_mut().expect("entry object");
                obj.insert("key_env".into(), json!(env_var.clone()));
                obj.remove("api_key");
            }
        }
    }

    {
        let config_obj = config.as_object_mut().expect("config object");
        let providers = config_obj.entry("providers").or_insert_with(|| json!({}));
        let Some(providers) = providers.as_object_mut() else {
            return server_err("config providers section is not an object");
        };
        if let Some(stored) = &stored_key {
            providers.remove(stored);
        }
        providers.insert(endpoint_id.clone(), entry.clone());
    }

    if body.get("make_default").and_then(Value::as_bool) == Some(true) {
        apply_main_model_for_endpoint(&mut config, &endpoint_id, &model, &base_url, &entry);
    }

    if let Err(e) = write_config_file_locked(&home, &config) {
        return e;
    }
    let mut out = custom_endpoint_response(&config);
    if let Some(obj) = out.as_object_mut() {
        obj.insert("ok".into(), json!(true));
        obj.insert("id".into(), json!(endpoint_id));
    }
    Json(out).into_response()
}

fn apply_main_model_for_endpoint(
    config: &mut Value,
    provider_key: &str,
    model: &str,
    base_url: &str,
    entry: &Value,
) {
    let mut model_cfg = config
        .get("model")
        .cloned()
        .filter(|v| v.is_object())
        .unwrap_or_else(|| json!({}));
    {
        let obj = model_cfg.as_object_mut().expect("model object");
        obj.insert("provider".into(), json!(provider_key));
        obj.insert("default".into(), json!(model));
        obj.remove("name");
        obj.insert("base_url".into(), json!(base_url));
        let key_env = str_of(entry, "key_env");
        if !key_env.is_empty() {
            obj.insert("key_env".into(), json!(key_env));
            obj.remove("api_key");
        } else {
            let api_key = str_of(entry, "api_key");
            if !api_key.is_empty() {
                obj.insert("api_key".into(), json!(api_key));
            }
        }
    }
    if let Some(obj) = config.as_object_mut() {
        obj.insert("model".into(), model_cfg);
    }
}

pub async fn activate_custom_endpoint(
    State(state): State<DashboardState>,
    uri: axum::http::Uri,
    AxPath(endpoint_id): AxPath<String>,
) -> Response {
    let query = parse_query(uri.query().unwrap_or(""));
    let home = match profile_home(&state, query.profile.as_deref()) {
        Ok(h) => h,
        Err(e) => return e,
    };
    // Hold the shared config flock across re-read and write.
    let _lock = match lock_profile_config(&home) {
        Ok(lock) => lock,
        Err(e) => return e,
    };
    let mut config = match read_config_file(&home) {
        Ok(c) => c,
        Err(e) => return e,
    };
    if !config.is_object() {
        config = json!({});
    }
    let providers_snapshot: Map<String, Value> = config
        .get("providers")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let (provider_key, entry) = match resolve_provider_entry(&providers_snapshot, &endpoint_id) {
        Some((stored, entry)) => (coerce_provider_id(&stored), entry.clone()),
        None => {
            // Legacy row: promote into providers (v12 shape), then activate.
            let slug = slugify(&endpoint_id);
            let Some(legacy) = pop_legacy_custom_provider(&mut config, &slug) else {
                return not_found("custom endpoint not found");
            };
            if !legacy.is_object() {
                return not_found("custom endpoint not found");
            }
            let promoted = legacy.clone();
            if let Some(obj) = config.as_object_mut() {
                let providers = obj.entry("providers").or_insert_with(|| json!({}));
                if let Some(providers) = providers.as_object_mut() {
                    providers.insert(slug.clone(), promoted.clone());
                }
            }
            (slug, legacy)
        }
    };
    let models = endpoint_models(&entry);
    let model = {
        let m = str_of(&entry, "model");
        if !m.is_empty() {
            m
        } else {
            let d = str_of(&entry, "default_model");
            if !d.is_empty() {
                d
            } else {
                models.first().cloned().unwrap_or_default()
            }
        }
    };
    let base_url = entry_base_url(&entry);
    if model.is_empty() || base_url.is_empty() {
        return bad("custom endpoint is incomplete");
    }
    apply_main_model_for_endpoint(&mut config, &provider_key, &model, &base_url, &entry);
    if let Err(e) = write_config_file_locked(&home, &config) {
        return e;
    }
    Json(json!({ "ok": true, "provider": provider_key, "model": model })).into_response()
}

fn env_var_still_referenced(config: &Value, env_var: &str) -> bool {
    if env_var.is_empty() {
        return false;
    }
    let needle_ref = format!("${{{env_var}}}");
    fn walk(value: &Value, needle: &str, env_var: &str) -> bool {
        match value {
            Value::Object(map) => map.iter().any(|(k, v)| {
                (k == "key_env" && v.as_str() == Some(env_var)) || walk(v, needle, env_var)
            }),
            Value::Array(items) => items.iter().any(|v| walk(v, needle, env_var)),
            Value::String(s) => s == needle,
            _ => false,
        }
    }
    walk(config, &needle_ref, env_var)
}

pub async fn delete_custom_endpoint(
    State(state): State<DashboardState>,
    uri: axum::http::Uri,
    AxPath(endpoint_id): AxPath<String>,
) -> Response {
    let query = parse_query(uri.query().unwrap_or(""));
    let home = match profile_home(&state, query.profile.as_deref()) {
        Ok(h) => h,
        Err(e) => return e,
    };
    // Hold the shared config flock across re-read, the `.env`
    // key removal (locked variant), and the config write.
    let _lock = match lock_profile_config(&home) {
        Ok(lock) => lock,
        Err(e) => return e,
    };
    let mut config = match read_config_file(&home) {
        Ok(c) => c,
        Err(e) => return e,
    };
    if !config.is_object() {
        config = json!({});
    }
    let providers_snapshot: Map<String, Value> = config
        .get("providers")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let (provider_key, entry) = match resolve_provider_entry(&providers_snapshot, &endpoint_id) {
        Some((stored, entry)) => {
            let entry = entry.clone();
            if let Some(providers) = config.get_mut("providers").and_then(Value::as_object_mut) {
                providers.remove(&stored);
            }
            (coerce_provider_id(&stored), entry)
        }
        None => {
            let slug = slugify(&endpoint_id);
            match pop_legacy_custom_provider(&mut config, &slug) {
                Some(entry) => (slug, entry),
                None => return not_found("custom endpoint not found"),
            }
        }
    };

    // Detach the main model mirror when it names the deleted provider.
    if model_names_provider(&config, &provider_key, Some(&entry))
        && let Some(model_cfg) = config.get_mut("model").and_then(Value::as_object_mut)
    {
        for field in ["provider", "base_url", "api_key", "key_env"] {
            model_cfg.remove(field);
        }
    }

    // Remove the endpoint's .env key when nothing else references it.
    let env_var = {
        let from_entry = str_of(&entry, "key_env");
        if from_entry.is_empty() {
            custom_endpoint_key_env(&entry, &provider_key)
        } else {
            from_entry
        }
    };
    if !env_var_still_referenced(&config, &env_var)
        && let Err(e) = env_remove_locked(&home, &env_var)
    {
        return e;
    }

    if let Err(e) = write_config_file_locked(&home, &config) {
        return e;
    }
    let mut out = custom_endpoint_response(&config);
    if let Some(obj) = out.as_object_mut() {
        obj.insert("ok".into(), json!(true));
    }
    Json(out).into_response()
}

// ---- validate probes ------------------------------------------------------------

const PROBE_TIMEOUT: Duration = Duration::from_secs(5);

struct ProbeOutcome {
    status: Option<u16>,
    latency_ms: u64,
    reachable: bool,
    models: Vec<String>,
    model_details: Vec<Value>,
}

/// GET `{base}/models` once, 5s timeout. Never carries or echoes a key
/// beyond the outbound Authorization header.
async fn probe_models(base_url: &str, bearer: Option<&str>) -> ProbeOutcome {
    let started = Instant::now();
    let base = base_url.trim().trim_end_matches('/');
    let url = format!("{base}/models");
    let mut builder = reqwest::Client::builder().timeout(PROBE_TIMEOUT);
    if is_local_host(base, "") {
        builder = builder.no_proxy();
    }
    let client = match builder.build() {
        Ok(c) => c,
        Err(_) => {
            return ProbeOutcome {
                status: None,
                latency_ms: started.elapsed().as_millis() as u64,
                reachable: false,
                models: Vec::new(),
                model_details: Vec::new(),
            };
        }
    };
    let mut request = client.get(&url).header("Accept", "application/json");
    if let Some(key) = bearer {
        let key = key.trim();
        if !key.is_empty() {
            request = request.header(reqwest::header::AUTHORIZATION, format!("Bearer {key}"));
        }
    }
    let response = match request.send().await {
        Ok(r) => r,
        Err(_) => {
            return ProbeOutcome {
                status: None,
                latency_ms: started.elapsed().as_millis() as u64,
                reachable: false,
                models: Vec::new(),
                model_details: Vec::new(),
            };
        }
    };
    let status = response.status().as_u16();
    let latency_ms = started.elapsed().as_millis() as u64;
    let mut models: Vec<String> = Vec::new();
    let mut model_details: Vec<Value> = Vec::new();
    if response.status().is_success()
        && let Ok(payload) = response.json::<Value>().await
    {
        let items: Vec<Value> = match &payload {
            Value::Object(map) => map
                .get("data")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default(),
            Value::Array(items) => items.clone(),
            _ => Vec::new(),
        };
        for item in &items {
            match item {
                Value::String(s) => {
                    models.push(s.clone());
                    model_details.push(json!({ "id": s }));
                }
                Value::Object(_) => {
                    let id = str_of(item, "id");
                    if !id.is_empty() {
                        models.push(id.clone());
                        let mut detail = Map::new();
                        detail.insert("id".into(), json!(id));
                        model_details.push(Value::Object(detail));
                    }
                }
                _ => {}
            }
        }
    }
    ProbeOutcome {
        status: Some(status),
        latency_ms,
        reachable: true,
        models,
        model_details,
    }
}

pub async fn validate_custom_endpoint(Json(body): Json<Value>) -> Response {
    if !body.is_object() {
        return bad("validate body must be a JSON object");
    }
    let base_url = str_of(&body, "base_url");
    if base_url.is_empty() {
        return Json(json!({
            "ok": false,
            "reachable": true,
            "message": "Enter an endpoint URL first.",
            "models": [],
            "model_details": [],
            "status": Value::Null,
            "latency_ms": 0,
        }))
        .into_response();
    }
    let bearer = body
        .get("api_key")
        .and_then(Value::as_str)
        .map(|s| s.trim().to_owned());
    let outcome = probe_models(&base_url, bearer.as_deref()).await;
    let base_trimmed = base_url.trim().trim_end_matches('/');
    let (ok, message) = if !outcome.reachable {
        (false, format!("Could not reach {base_trimmed}/models."))
    } else {
        match outcome.status {
            Some(401) | Some(403) => (false, "The endpoint rejected the API key.".into()),
            Some(s) if (200..300).contains(&s) => {
                if outcome.models.is_empty() {
                    (
                        false,
                        format!("Connected to {base_trimmed}/models, but it advertised no models."),
                    )
                } else {
                    (true, String::new())
                }
            }
            Some(s) => (false, format!("Endpoint returned HTTP {s}.")),
            None => (false, format!("Could not reach {base_trimmed}/models.")),
        }
    };
    Json(json!({
        "ok": ok,
        "reachable": outcome.reachable,
        "message": message,
        "models": outcome.models,
        "model_details": outcome.model_details,
        "status": outcome.status,
        "latency_ms": outcome.latency_ms,
    }))
    .into_response()
}

/// Provider slug -> primary env var (dashboard Keys catalog mirror).
const PROVIDER_ENV_VARS: &[(&str, &str)] = &[
    ("openai", "OPENAI_API_KEY"),
    ("anthropic", "ANTHROPIC_API_KEY"),
    ("openrouter", "OPENROUTER_API_KEY"),
    ("nous", "NOUS_API_KEY"),
    ("google", "GOOGLE_API_KEY"),
    ("gemini", "GEMINI_API_KEY"),
    ("groq", "GROQ_API_KEY"),
    ("xai", "XAI_API_KEY"),
    ("deepseek", "DEEPSEEK_API_KEY"),
    ("mistral", "MISTRAL_API_KEY"),
];

pub async fn validate_provider(
    State(state): State<DashboardState>,
    uri: axum::http::Uri,
    Json(body): Json<Value>,
) -> Response {
    if !body.is_object() {
        return bad("validate body must be a JSON object");
    }
    let query = parse_query(uri.query().unwrap_or(""));
    let profile = body_profile(&body, query.profile.clone());
    let home = match profile_home(&state, profile.as_deref()) {
        Ok(h) => h,
        Err(e) => return e,
    };
    let mut key = str_of(&body, "key");
    if key.is_empty() {
        let provider = str_of(&body, "provider").to_ascii_lowercase();
        key = PROVIDER_ENV_VARS
            .iter()
            .find(|(slug, _)| *slug == provider)
            .map(|(_, env)| (*env).to_owned())
            .unwrap_or_default();
    }
    if key.is_empty() {
        return bad("missing key or provider");
    }
    let supplied = str_of(&body, "value");
    let base_url = str_of(&body, "base_url");
    let stored = read_env_file(&home);
    let effective = if !supplied.is_empty() {
        supplied.clone()
    } else if key == "OPENAI_BASE_URL" {
        String::new()
    } else {
        stored
            .get(&key)
            .cloned()
            .or_else(|| std::env::var(&key).ok())
            .unwrap_or_default()
    };

    // OPENAI_BASE_URL carries the endpoint itself as the value.
    let probe_base = if key == "OPENAI_BASE_URL" && !supplied.is_empty() {
        supplied.clone()
    } else {
        base_url.clone()
    };
    if !probe_base.is_empty() {
        let bearer = {
            let api_key = str_of(&body, "api_key");
            if !api_key.is_empty() {
                Some(api_key)
            } else if key == "OPENAI_BASE_URL" {
                None
            } else {
                Some(effective.clone())
            }
        };
        let outcome = probe_models(&probe_base, bearer.as_deref()).await;
        let ok = outcome.reachable && outcome.status.is_some_and(|s| (200..300).contains(&s));
        let message = if !outcome.reachable {
            "Could not reach the endpoint to verify the key.".to_owned()
        } else if matches!(outcome.status, Some(401) | Some(403)) {
            "That API key was rejected. Double-check it and try again.".to_owned()
        } else if ok {
            String::new()
        } else {
            format!(
                "Endpoint returned HTTP {}.",
                outcome.status.map(|s| s.to_string()).unwrap_or_default()
            )
        };
        return Json(json!({
            "ok": ok,
            "reachable": outcome.reachable,
            "message": message,
            "status": outcome.status,
            "latency_ms": outcome.latency_ms,
            "models": outcome.models,
            "model_details": outcome.model_details,
            "present": !effective.is_empty() || key == "OPENAI_BASE_URL",
            "key": key,
        }))
        .into_response();
    }

    if effective.is_empty() {
        return Json(json!({
            "ok": false,
            "reachable": true,
            "message": "Enter a value first.",
            "status": Value::Null,
            "latency_ms": Value::Null,
            "present": false,
            "key": key,
        }))
        .into_response();
    }
    // Presence confirmed; no live probe without a base_url (per package spec).
    Json(json!({
        "ok": true,
        "reachable": false,
        "message": "",
        "status": Value::Null,
        "latency_ms": Value::Null,
        "present": true,
        "key": key,
    }))
    .into_response()
}

// ---- credentials (own credentials.db via hermes-secrets) ------------------------

fn credential_provider_for(key: &str) -> String {
    let first = key.split('_').next().unwrap_or(key);
    if first.is_empty() {
        key.to_ascii_lowercase()
    } else {
        first.to_ascii_lowercase()
    }
}

/// Masked credential rows; missing store = empty (never created by a read).
fn credential_rows(home: &Path) -> ApiResult<Vec<(String, String)>> {
    use hermes_secrets::ExposeSecret as _;
    let db = home.join("credentials.db");
    if !db.exists() {
        return Ok(Vec::new());
    }
    let store = hermes_secrets::CredentialsStore::open(&db)
        .map_err(|e| server_err(format!("open own credentials.db: {e}")))?;
    let keys = store
        .list_keys()
        .map_err(|e| server_err(format!("list credentials: {e}")))?;
    let mut rows = Vec::new();
    for key in keys {
        let preview = match store.get(&key) {
            Ok(Some(secret)) => hermes_security::mask_token(secret.expose_secret()),
            Ok(None) => "***".to_owned(),
            Err(_) => "***".to_owned(),
        };
        rows.push((key, preview));
    }
    Ok(rows)
}

fn credentials_pool_value(rows: &[(String, String)]) -> Value {
    let mut grouped: BTreeMap<String, Vec<&(String, String)>> = BTreeMap::new();
    for row in rows {
        grouped
            .entry(credential_provider_for(&row.0))
            .or_default()
            .push(row);
    }
    let providers: Vec<Value> = grouped
        .into_iter()
        .map(|(provider, entries)| {
            let entries: Vec<Value> = entries
                .iter()
                .enumerate()
                .map(|(i, (key, preview))| {
                    json!({
                        "index": i + 1,
                        "id": key,
                        "label": key,
                        "auth_type": "api_key",
                        "source": "credentials-db",
                        "priority": 0,
                        "last_status": Value::Null,
                        "request_count": 0,
                        "token_preview": preview,
                        "preview": preview,
                        "key": key,
                        "name": key,
                        "has_refresh": false,
                    })
                })
                .collect();
            json!({ "provider": provider, "entries": entries })
        })
        .collect();
    json!({ "providers": providers })
}

pub async fn list_credentials(
    State(state): State<DashboardState>,
    uri: axum::http::Uri,
) -> Response {
    let query = parse_query(uri.query().unwrap_or(""));
    let home = match profile_home(&state, query.profile.as_deref()) {
        Ok(h) => h,
        Err(e) => return e,
    };
    let rows = match credential_rows(&home) {
        Ok(r) => r,
        Err(e) => return e,
    };
    let credentials: Vec<Value> = rows
        .iter()
        .map(|(key, preview)| {
            json!({
                "key": key,
                "name": key,
                "provider": credential_provider_for(key),
                "preview": preview,
                "token_preview": preview,
                "masked": true,
            })
        })
        .collect();
    Json(json!({
        "credentials": credentials,
        "providers": credentials_pool_value(&rows)["providers"],
        "count": rows.len(),
    }))
    .into_response()
}

pub async fn list_credentials_pool(
    State(state): State<DashboardState>,
    uri: axum::http::Uri,
) -> Response {
    let query = parse_query(uri.query().unwrap_or(""));
    let home = match profile_home(&state, query.profile.as_deref()) {
        Ok(h) => h,
        Err(e) => return e,
    };
    let rows = match credential_rows(&home) {
        Ok(r) => r,
        Err(e) => return e,
    };
    Json(credentials_pool_value(&rows)).into_response()
}

/// `DELETE /api/credentials/pool/{provider}/{index}` — upstream
/// `remove_credential_pool_entry`: remove exactly one entry by
/// its 1-based list index (same ordering as
/// [`list_credentials_pool`]: keys sorted, grouped by provider).
/// Out-of-range indexes are a 404 and change nothing. The
/// upstream sticky source-suppression registry has no Rust
/// counterpart: entries here live only in the profile's own
/// `credentials.db`, so deleting the row is the whole removal.
pub async fn delete_credentials_pool_entry(
    State(state): State<DashboardState>,
    uri: axum::http::Uri,
    AxPath((provider, index)): AxPath<(String, String)>,
) -> Response {
    let provider = provider.trim().to_lowercase();
    let index: i64 = match index.trim().parse() {
        Ok(v) => v,
        Err(_) => return not_found("No pool entry at that index"),
    };
    let query = parse_query(uri.query().unwrap_or(""));
    let home = match profile_home(&state, query.profile.as_deref()) {
        Ok(h) => h,
        Err(e) => return e,
    };
    let rows = match credential_rows(&home) {
        Ok(r) => r,
        Err(e) => return e,
    };
    let group: Vec<&(String, String)> = rows
        .iter()
        .filter(|row| credential_provider_for(&row.0) == provider)
        .collect();
    if index < 1 || index as usize > group.len() {
        return not_found("No pool entry at that index");
    }
    let key = group[(index - 1) as usize].0.clone();
    let db = home.join("credentials.db");
    let store = match hermes_secrets::CredentialsStore::open(&db) {
        Ok(s) => s,
        Err(e) => return server_err(format!("open own credentials.db: {e}")),
    };
    match store.delete(&key) {
        Ok(true) => {}
        Ok(false) => return not_found("No pool entry at that index"),
        Err(e) => return server_err(format!("delete credential pool entry: {e}")),
    }
    drop(store);
    let remaining = match credential_rows(&home) {
        Ok(rows) => rows
            .iter()
            .filter(|row| credential_provider_for(&row.0) == provider)
            .count(),
        Err(e) => return e,
    };
    Json(json!({
        "ok": true, "provider": provider, "count": remaining,
        "cleaned": [], "hints": [],
    }))
    .into_response()
}

// ---- route registration ---------------------------------------------------------

pub fn routes() -> axum::Router<crate::dashboard_api::DashboardState> {
    use axum::routing::{delete, get, post};
    axum::Router::new()
        .route(
            "/api/model/auxiliary",
            get(get_auxiliary).put(put_auxiliary),
        )
        .route("/api/model/moa", get(get_moa).put(put_moa))
        .route(
            "/api/model/recommended-default",
            get(get_recommended_default),
        )
        .route("/api/local-models", get(list_local_models))
        .route(
            "/api/providers/custom-endpoints",
            get(list_custom_endpoints).post(upsert_custom_endpoint),
        )
        .route(
            "/api/providers/custom-endpoints/validate",
            post(validate_custom_endpoint),
        )
        .route(
            "/api/providers/custom-endpoints/{endpoint_id}/activate",
            post(activate_custom_endpoint),
        )
        .route(
            "/api/providers/custom-endpoints/{endpoint_id}",
            delete(delete_custom_endpoint),
        )
        .route("/api/providers/validate", post(validate_provider))
        .route("/api/credentials", get(list_credentials))
        .route("/api/credentials/pool", get(list_credentials_pool))
        .route(
            "/api/credentials/pool/{provider}/{index}",
            delete(delete_credentials_pool_entry),
        )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::RuntimeState;
    use std::sync::Arc;

    fn test_state(home: &Path) -> DashboardState {
        Arc::new(RuntimeState::new(4242, home.to_path_buf()))
    }

    async fn body_json(resp: Response) -> Value {
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .expect("body bytes");
        serde_json::from_slice(&bytes).expect("json body")
    }

    fn uri(path: &str) -> axum::http::Uri {
        path.parse().expect("uri")
    }

    fn find_task<'a>(tasks: &'a [Value], task: &str) -> &'a Value {
        tasks
            .iter()
            .find(|t| t.get("task").and_then(Value::as_str) == Some(task))
            .unwrap_or_else(|| panic!("task {task} present"))
    }

    #[tokio::test]
    async fn aux_get_put_roundtrip_and_validation() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("config.yaml"),
            "model:\n  provider: openai\n  default: gpt-x\nauxiliary:\n  vision:\n    provider: anthropic\n    model: claude-x\n",
        )
        .expect("seed config");
        let state = test_state(dir.path());
        let got =
            body_json(get_auxiliary(State(state.clone()), uri("/api/model/auxiliary")).await).await;
        let tasks = got["tasks"].as_array().expect("tasks");
        assert_eq!(find_task(tasks, "vision")["provider"], "anthropic");
        assert_eq!(find_task(tasks, "compression")["provider"], "auto");
        assert_eq!(got["main"]["provider"], "openai");
        assert_eq!(got["main"]["model"], "gpt-x");

        let put = body_json(
            put_auxiliary(
                State(state.clone()),
                uri("/api/model/auxiliary"),
                Json(json!({ "tasks": [
                    { "task": "vision", "provider": "google", "model": "gemini-x" },
                    { "task": "mcp", "provider": "auto", "model": "", "base_url": "http://127.0.0.1" },
                ] })),
            )
            .await,
        )
        .await;
        assert_eq!(put["ok"], true);
        let got2 =
            body_json(get_auxiliary(State(state.clone()), uri("/api/model/auxiliary")).await).await;
        let tasks2 = got2["tasks"].as_array().expect("tasks");
        assert_eq!(find_task(tasks2, "vision")["model"], "gemini-x");
        assert_eq!(find_task(tasks2, "mcp")["local_endpoint"], true);
        let on_disk = std::fs::read_to_string(dir.path().join("config.yaml")).expect("config");
        assert!(on_disk.contains("gemini-x"), "config persisted: {on_disk}");

        // Unknown slot and missing provider are 400s, never panics.
        let bad_resp = put_auxiliary(
            State(state.clone()),
            uri("/api/model/auxiliary"),
            Json(json!({ "tasks": [{ "task": "nope", "provider": "x", "model": "y" }] })),
        )
        .await;
        assert_eq!(bad_resp.status(), StatusCode::BAD_REQUEST);
        let bad2 = put_auxiliary(
            State(state.clone()),
            uri("/api/model/auxiliary"),
            Json(json!([])),
        )
        .await;
        assert_eq!(bad2.status(), StatusCode::BAD_REQUEST);
    }

    /// Regression (M3): `put_auxiliary` holds the config flock
    /// across re-read and write; an entry carrying `api_key` must
    /// still complete (the `.env` update is staged in memory and
    /// published with the config under the same flock — the flock
    /// is not re-entrant) and persist both the config env
    /// reference and the `.env` value.
    #[tokio::test]
    async fn aux_put_with_api_key_writes_env_under_lock() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        let put = body_json(
            put_auxiliary(
                State(state.clone()),
                uri("/api/model/auxiliary"),
                Json(json!({ "tasks": [
                    { "task": "vision", "provider": "anthropic", "model": "claude-x", "api_key": "aux-secret-key-1" },
                ] })),
            )
            .await,
        )
        .await;
        assert_eq!(put["ok"], true, "put with api_key: {put}");
        let on_disk = std::fs::read_to_string(dir.path().join("config.yaml")).expect("config");
        assert!(
            on_disk.contains("${HERMES_AUX_VISION_API_KEY}"),
            "config carries env reference: {on_disk}"
        );
        let env_text = std::fs::read_to_string(dir.path().join(".env")).expect(".env");
        assert!(
            env_text.contains("HERMES_AUX_VISION_API_KEY=aux-secret-key-1"),
            ".env carries the key: {env_text}"
        );
    }

    /// Regression (M8): a partially invalid auxiliary batch writes
    /// nothing. The first entry carries an `api_key` (staged in
    /// memory on apply); when a later entry is rejected the whole
    /// batch must leave `.env` and `config.yaml` byte-identical.
    #[tokio::test]
    async fn aux_put_invalid_batch_writes_nothing() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join("config.yaml"),
            "model:\n  provider: openai\n  default: gpt-x\n",
        )
        .expect("seed config");
        std::fs::write(dir.path().join(".env"), "EXISTING=keep-me\n").expect("seed env");
        let env_before = std::fs::read(dir.path().join(".env")).expect(".env before");
        let config_before = std::fs::read(dir.path().join("config.yaml")).expect("config before");
        let state = test_state(dir.path());
        let first = json!({
            "task": "vision", "provider": "anthropic", "model": "claude-x",
            "api_key": "batch-test-key-must-not-persist",
        });
        // Unknown task second: allowlist rejection of the batch.
        let resp = put_auxiliary(
            State(state.clone()),
            uri("/api/model/auxiliary"),
            Json(json!({ "tasks": [
                first.clone(),
                { "task": "nope", "provider": "x", "model": "y" },
            ] })),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let _ = body_json(resp).await;
        assert!(
            std::fs::read(dir.path().join(".env")).expect(".env after") == env_before,
            ".env must be unchanged after a rejected batch"
        );
        assert!(
            std::fs::read(dir.path().join("config.yaml")).expect("config after") == config_before,
            "config must be unchanged after a rejected batch"
        );
        // Invalid reasoning_effort second: value rejection of the batch.
        let resp = put_auxiliary(
            State(state.clone()),
            uri("/api/model/auxiliary"),
            Json(json!({ "tasks": [
                first,
                { "task": "mcp", "provider": "auto", "model": "", "reasoning_effort": "bogus" },
            ] })),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
        let _ = body_json(resp).await;
        assert!(
            std::fs::read(dir.path().join(".env")).expect(".env after 2") == env_before,
            ".env must be unchanged after a rejected batch"
        );
        assert!(
            std::fs::read(dir.path().join("config.yaml")).expect("config after 2") == config_before,
            "config must be unchanged after a rejected batch"
        );
    }

    /// Pair publish (G): a failure between the two renames (fault
    /// seam) restores BOTH files byte-identical, leaves no staged
    /// or backup artifacts, and the error body never carries
    /// either secret value.
    #[tokio::test]
    async fn aux_pair_publish_failure_restores_both_files() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let env_before: &[u8] = b"HERMES_AUX_VISION_API_KEY=old-test-key-value\nEXISTING=keep-me\n";
        let config_before: &[u8] = b"auxiliary:\n  vision:\n    provider: anthropic\n";
        std::fs::write(home.join(".env"), env_before).expect("seed env");
        std::fs::write(home.join("config.yaml"), config_before).expect("seed config");
        let new_secret = "pair-publish-new-secret-value";
        let new_env = format!("HERMES_AUX_VISION_API_KEY={new_secret}\nEXISTING=keep-me\n");
        let err = publish_aux_pair_inner(
            home,
            new_env.as_bytes(),
            b"auxiliary:\n  vision:\n    provider: google\n",
            true,
        )
        .expect_err("injected second-rename fault must fail the publish");
        let bytes = axum::body::to_bytes(err.into_body(), usize::MAX)
            .await
            .expect("error body bytes");
        let text = String::from_utf8_lossy(&bytes);
        assert!(
            !text.contains(new_secret),
            "error must never echo the new secret"
        );
        assert!(
            !text.contains("old-test-key-value"),
            "error must never echo the existing secret"
        );
        assert_eq!(
            std::fs::read(home.join(".env")).expect(".env after"),
            env_before,
            ".env restored byte-identical"
        );
        assert_eq!(
            std::fs::read(home.join("config.yaml")).expect("config after"),
            config_before,
            "config.yaml restored byte-identical"
        );
        for artifact in [
            ".env.hermes-staged",
            ".env.hermes-bak",
            "config.yaml.hermes-staged",
            "config.yaml.hermes-bak",
            ".env.hermes-rollback",
            "config.yaml.hermes-rollback",
            "aux-pair-generation.json",
        ] {
            assert!(
                !home.join(artifact).exists(),
                "no leftover publish artifact: {artifact}"
            );
        }
    }

    /// Pair-publish recovery (G): artifacts from a publish that
    /// died mid-renames (new `.env` landed, config staged never
    /// renamed, both backups present) are rolled back to the
    /// backups at the start of the next publish, which then
    /// succeeds cleanly.
    #[tokio::test]
    async fn aux_pair_publish_recovers_incomplete_previous_publish() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let env_before: &[u8] = b"HERMES_AUX_VISION_API_KEY=old-test-key-value\n";
        let config_before: &[u8] = b"auxiliary:\n  vision:\n    provider: anthropic\n";
        // Half-switched state: `.env` already renamed, config not.
        std::fs::write(
            home.join(".env"),
            b"HERMES_AUX_VISION_API_KEY=half-switched\n",
        )
        .expect("half-switched env");
        std::fs::write(home.join("config.yaml"), config_before).expect("seed config");
        std::fs::write(home.join(".env.hermes-bak"), env_before).expect("env backup");
        std::fs::write(home.join("config.yaml.hermes-bak"), config_before).expect("config backup");
        std::fs::write(home.join("config.yaml.hermes-staged"), b"partial-stage")
            .expect("config staged");
        let new_env: &[u8] = b"HERMES_AUX_VISION_API_KEY=recovered-test-key\n";
        let new_config: &[u8] = b"auxiliary:\n  vision:\n    provider: google\n";
        publish_aux_pair_inner(home, new_env, new_config, false)
            .expect("next publish recovers then succeeds");
        assert_eq!(
            std::fs::read(home.join(".env")).expect(".env after"),
            new_env,
            "recovery publish lands the new .env"
        );
        assert_eq!(
            std::fs::read(home.join("config.yaml")).expect("config after"),
            new_config,
            "recovery publish lands the new config"
        );
        for artifact in [
            ".env.hermes-staged",
            ".env.hermes-bak",
            "config.yaml.hermes-staged",
            "config.yaml.hermes-bak",
            ".env.hermes-rollback",
            "config.yaml.hermes-rollback",
            "aux-pair-generation.json",
        ] {
            assert!(
                !home.join(artifact).exists(),
                "no leftover publish artifact: {artifact}"
            );
        }
    }

    fn assert_no_aux_artifacts(home: &Path) {
        for artifact in [
            ".env.hermes-staged",
            ".env.hermes-bak",
            ".env.hermes-rollback",
            "config.yaml.hermes-staged",
            "config.yaml.hermes-bak",
            "config.yaml.hermes-rollback",
            "aux-pair-generation.json",
        ] {
            assert!(
                !home.join(artifact).exists(),
                "no leftover publish artifact: {artifact}"
            );
        }
    }

    fn seed_prepared_manifest(home: &Path, env_existed: bool, config_existed: bool) {
        write_aux_manifest(
            home,
            &AuxGeneration {
                generation: "test-generation".to_owned(),
                env_existed,
                config_existed,
                phase: AuxPhase::Prepared,
            },
        )
        .expect("seed manifest");
    }

    /// Generation recovery (H7): every crash-state combination
    /// rolls back to the exact prior pair, including recorded
    /// absence. Legacy no-manifest shapes keep their semantics:
    /// the remaining config stage identifies a partially published env,
    /// while staged-only and backup-only leave destinations authoritative.
    #[test]
    fn aux_recovery_crash_state_combinations() {
        let env_prior: &[u8] = b"HERMES_AUX_VISION_API_KEY=prior-key\n";
        let config_prior: &[u8] = b"auxiliary:\n  vision:\n    provider: anthropic\n";
        let env_new: &[u8] = b"HERMES_AUX_VISION_API_KEY=half-switched-key\n";
        let config_new: &[u8] = b"auxiliary:\n  vision:\n    provider: google\n";

        // Staged-only: crash before backups/manifest; the renames
        // never started, so destinations stay byte-identical.
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        std::fs::write(home.join(".env"), env_prior).expect("seed env");
        std::fs::write(home.join("config.yaml"), config_prior).expect("seed config");
        std::fs::write(home.join(".env.hermes-staged"), env_new).expect("staged env");
        std::fs::write(home.join("config.yaml.hermes-staged"), config_new).expect("staged config");
        recover_aux_pair_artifacts(home).expect("staged-only recovery");
        assert_eq!(std::fs::read(home.join(".env")).expect("env"), env_prior);
        assert_eq!(
            std::fs::read(home.join("config.yaml")).expect("config"),
            config_prior
        );
        assert_no_aux_artifacts(home);

        // Backup-only, legacy (no manifest): crash after backups,
        // before any rename; destinations are still the prior pair.
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        std::fs::write(home.join(".env"), env_prior).expect("seed env");
        std::fs::write(home.join("config.yaml"), config_prior).expect("seed config");
        std::fs::write(home.join(".env.hermes-bak"), env_prior).expect("env backup");
        std::fs::write(home.join("config.yaml.hermes-bak"), config_prior).expect("config backup");
        recover_aux_pair_artifacts(home).expect("backup-only recovery");
        assert_eq!(std::fs::read(home.join(".env")).expect("env"), env_prior);
        assert_eq!(
            std::fs::read(home.join("config.yaml")).expect("config"),
            config_prior
        );
        assert_no_aux_artifacts(home);

        // Both artifacts, legacy (no manifest): `.env` renamed,
        // config staged; restore env and leave config authoritative.
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        std::fs::write(home.join(".env"), env_new).expect("half-switched env");
        std::fs::write(home.join("config.yaml"), config_prior).expect("seed config");
        std::fs::write(home.join(".env.hermes-bak"), env_prior).expect("env backup");
        std::fs::write(home.join("config.yaml.hermes-bak"), config_prior).expect("config backup");
        std::fs::write(home.join("config.yaml.hermes-staged"), config_new).expect("staged config");
        recover_aux_pair_artifacts(home).expect("legacy both recovery");
        assert_eq!(std::fs::read(home.join(".env")).expect("env"), env_prior);
        assert_eq!(
            std::fs::read(home.join("config.yaml")).expect("config"),
            config_prior
        );
        assert_no_aux_artifacts(home);

        // Prepared manifest, both renames landed, crash before
        // commit: the new pair is on disk but uncommitted, so
        // recovery restores the prior pair from backups.
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        std::fs::write(home.join(".env"), env_new).expect("new env");
        std::fs::write(home.join("config.yaml"), config_new).expect("new config");
        std::fs::write(home.join(".env.hermes-bak"), env_prior).expect("env backup");
        std::fs::write(home.join("config.yaml.hermes-bak"), config_prior).expect("config backup");
        seed_prepared_manifest(home, true, true);
        recover_aux_pair_artifacts(home).expect("prepared recovery");
        assert_eq!(std::fs::read(home.join(".env")).expect("env"), env_prior);
        assert_eq!(
            std::fs::read(home.join("config.yaml")).expect("config"),
            config_prior
        );
        assert_no_aux_artifacts(home);

        // Prepared manifest with `.env` previously absent: the
        // half-published `.env` is deleted, prior config restored.
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        std::fs::write(home.join(".env"), env_new).expect("new env");
        std::fs::write(home.join("config.yaml"), config_prior).expect("seed config");
        std::fs::write(home.join("config.yaml.hermes-bak"), config_prior).expect("config backup");
        std::fs::write(home.join("config.yaml.hermes-staged"), config_new).expect("staged config");
        seed_prepared_manifest(home, false, true);
        recover_aux_pair_artifacts(home).expect("prepared-absent recovery");
        assert!(
            !home.join(".env").exists(),
            "previously-absent .env removed by rollback"
        );
        assert_eq!(
            std::fs::read(home.join("config.yaml")).expect("config"),
            config_prior
        );
        assert_no_aux_artifacts(home);

        // Committed manifest: the new pair stands; leftover
        // backups are cleanup debris.
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        std::fs::write(home.join(".env"), env_new).expect("new env");
        std::fs::write(home.join("config.yaml"), config_new).expect("new config");
        std::fs::write(home.join(".env.hermes-bak"), env_prior).expect("env backup");
        std::fs::write(home.join("config.yaml.hermes-bak"), config_prior).expect("config backup");
        write_aux_manifest(
            home,
            &AuxGeneration {
                generation: "test-generation".to_owned(),
                env_existed: true,
                config_existed: true,
                phase: AuxPhase::Committed,
            },
        )
        .expect("seed committed manifest");
        recover_aux_pair_artifacts(home).expect("committed recovery");
        assert_eq!(std::fs::read(home.join(".env")).expect("env"), env_new);
        assert_eq!(
            std::fs::read(home.join("config.yaml")).expect("config"),
            config_new
        );
        assert_no_aux_artifacts(home);
    }

    /// Generation recovery (H7): a rollback rename that cannot
    /// land (destination replaced by a non-empty directory) fails
    /// closed — named error, every artifact retained for a later
    /// retry, and no secret in the error body.
    #[tokio::test]
    async fn aux_recovery_failed_rollback_retains_artifacts() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        std::fs::write(
            home.join(".env.hermes-bak"),
            b"HERMES_AUX_VISION_API_KEY=backup-secret-value\n",
        )
        .expect("env backup");
        std::fs::write(
            home.join("config.yaml.hermes-bak"),
            b"auxiliary:\n  vision:\n    provider: anthropic\n",
        )
        .expect("config backup");
        std::fs::write(
            home.join(".env.hermes-staged"),
            b"HERMES_AUX_VISION_API_KEY=staged-secret-value\n",
        )
        .expect("staged env");
        std::fs::write(
            home.join("config.yaml"),
            b"auxiliary:\n  vision:\n    provider: google\n",
        )
        .expect("seed config");
        // Fault: `.env` destination is now a non-empty directory,
        // so the rollback rename onto it must fail.
        std::fs::create_dir(home.join(".env")).expect("env dest dir");
        std::fs::write(home.join(".env").join("blocker"), b"x").expect("blocker file");
        seed_prepared_manifest(home, true, true);
        let err = recover_aux_pair_artifacts(home)
            .expect_err("blocked rollback rename must fail recovery");
        let bytes = axum::body::to_bytes(err.into_body(), usize::MAX)
            .await
            .expect("error body bytes");
        let text = String::from_utf8_lossy(&bytes);
        assert!(
            text.contains("auxiliary publish recovery failed (artifacts retained)"),
            "named recovery error: {text}"
        );
        assert!(
            !text.contains("backup-secret-value"),
            "error must never echo the backup secret"
        );
        assert!(
            !text.contains("staged-secret-value"),
            "error must never echo the staged secret"
        );
        for artifact in [
            ".env.hermes-bak",
            "config.yaml.hermes-bak",
            ".env.hermes-staged",
            "aux-pair-generation.json",
        ] {
            assert!(
                home.join(artifact).exists(),
                "artifact retained after failed rollback: {artifact}"
            );
        }
    }

    #[tokio::test]
    async fn aux_recovery_second_file_rollback_failure_remains_retryable() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        std::fs::write(
            home.join(".env.hermes-bak"),
            b"HERMES_AUX_VISION_API_KEY=prior-env\n",
        )
        .expect("env backup");
        std::fs::write(
            home.join("config.yaml.hermes-bak"),
            b"auxiliary:\n  vision:\n    provider: anthropic\n",
        )
        .expect("config backup");
        std::fs::write(home.join(".env"), b"HERMES_AUX_VISION_API_KEY=staged-env\n")
            .expect("new env");
        // Fault: `config.yaml` (second file) is blocked by a non-empty directory
        // after `.env` (first file) succeeds.
        std::fs::create_dir(home.join("config.yaml")).expect("config blocker dir");
        std::fs::write(home.join("config.yaml").join("blocker"), b"x").expect("blocker");
        seed_prepared_manifest(home, true, true);
        assert!(
            recover_aux_pair_artifacts(home).is_err(),
            "second file failure must fail closed"
        );
        assert!(
            home.join(".env.hermes-bak").exists(),
            "first backup must survive when second file fails"
        );
        // Clear the blocker and retry recovery: both files restore and clean up.
        std::fs::remove_dir_all(home.join("config.yaml")).expect("clear blocker");
        recover_aux_pair_artifacts(home).expect("retry recovery succeeds");
        assert_eq!(
            std::fs::read(home.join(".env")).expect("env"),
            b"HERMES_AUX_VISION_API_KEY=prior-env\n"
        );
        assert_eq!(
            std::fs::read(home.join("config.yaml")).expect("config"),
            b"auxiliary:\n  vision:\n    provider: anthropic\n"
        );
        assert_no_aux_artifacts(home);
    }

    #[tokio::test]
    async fn get_auxiliary_nonexistent_profile_does_not_create_directory() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        let resp = get_auxiliary(
            State(state),
            uri("/api/model/auxiliary?profile=ghost_profile"),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(
            !dir.path().join("profiles").join("ghost_profile").exists(),
            "GET must not create absent profile directories"
        );
    }

    #[tokio::test]
    async fn clean_auxiliary_reads_leave_the_config_and_lock_unchanged() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let state = test_state(home);
        std::fs::write(home.join("config.yaml"), "auxiliary: {}\n").unwrap();
        let lock_path = hermes_config::config_write_lock_path(home);
        let response = get_auxiliary(State(state.clone()), uri("/api/model/auxiliary")).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert!(!lock_path.exists());

        std::fs::write(&lock_path, b"42").unwrap();
        let response = get_auxiliary(State(state), uri("/api/model/auxiliary")).await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(std::fs::read(&lock_path).unwrap(), b"42");
        assert_eq!(
            std::fs::read(home.join("config.yaml")).unwrap(),
            b"auxiliary: {}\n"
        );
    }

    #[test]
    fn aux_interrupted_staging_ignores_incomplete_backups() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let env_before = b"UNRELATED_SETTING=value\n";
        let config_before = b"auxiliary: {}\n";
        std::fs::write(home.join(".env"), env_before).unwrap();
        std::fs::write(home.join("config.yaml"), config_before).unwrap();
        write_aux_manifest(
            home,
            &AuxGeneration {
                generation: "staging-crash".into(),
                env_existed: false,
                config_existed: false,
                phase: AuxPhase::Staging,
            },
        )
        .unwrap();
        std::fs::write(home.join(".env.hermes-bak"), b"partial").unwrap();
        std::fs::write(home.join("config.yaml.hermes-staged"), b"next").unwrap();

        recover_aux_pair_artifacts(home).expect("discard incomplete staging");
        assert_eq!(std::fs::read(home.join(".env")).unwrap(), env_before);
        assert_eq!(
            std::fs::read(home.join("config.yaml")).unwrap(),
            config_before
        );
        assert_no_aux_artifacts(home);
    }

    #[test]
    fn legacy_aux_recovery_keeps_destinations_when_neither_rename_started() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        std::fs::write(home.join(".env"), b"PREVIOUS_SETTING=yes\n").unwrap();
        std::fs::write(home.join("config.yaml"), b"auxiliary: {}\n").unwrap();
        std::fs::write(home.join(".env.hermes-staged"), b"NEXT_SETTING=yes\n").unwrap();
        std::fs::write(
            home.join("config.yaml.hermes-staged"),
            b"auxiliary: {vision: {}}\n",
        )
        .unwrap();
        // Older writers could crash while copying the first backup.
        std::fs::write(home.join(".env.hermes-bak"), b"PREV").unwrap();

        recover_aux_pair_artifacts(home).expect("discard unstarted legacy generation");
        assert_eq!(
            std::fs::read(home.join(".env")).unwrap(),
            b"PREVIOUS_SETTING=yes\n"
        );
        assert_eq!(
            std::fs::read(home.join("config.yaml")).unwrap(),
            b"auxiliary: {}\n"
        );
        assert_no_aux_artifacts(home);
    }

    #[test]
    fn aux_failed_manifest_replacement_preserves_prepared_generation() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        seed_prepared_manifest(home, true, false);
        let authoritative = std::fs::read(home.join(AUX_MANIFEST_NAME)).unwrap();
        std::fs::create_dir(home.join(AUX_MANIFEST_TEMP)).unwrap();
        let mut generation = read_aux_manifest(home).unwrap().unwrap();
        generation.phase = AuxPhase::Committed;

        assert!(write_aux_manifest(home, &generation).is_err());
        assert_eq!(
            std::fs::read(home.join(AUX_MANIFEST_NAME)).unwrap(),
            authoritative
        );
        assert!(read_aux_manifest(home).unwrap().unwrap().phase == AuxPhase::Prepared);
    }

    #[test]
    fn aux_crash_during_rollback_cleanup_does_not_need_removed_backup() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let original = b"PRESERVED_SETTING=yes\n";
        std::fs::write(home.join(".env.hermes-bak"), original).unwrap();
        std::fs::write(home.join(".env"), b"SWITCHED_SETTING=yes\n").unwrap();
        std::fs::write(home.join("config.yaml"), b"auxiliary: {}\n").unwrap();
        seed_prepared_manifest(home, true, false);
        let mut interrupted = read_aux_manifest(home).unwrap().unwrap();
        rollback_aux_pair(home, &mut interrupted).unwrap();

        // A crash can leave the first backup gone and the manifest intact.
        std::fs::rename(
            home.join(".env.hermes-bak"),
            home.join("removed-during-cleanup"),
        )
        .unwrap();
        recover_aux_pair_artifacts(home).expect("finish cleanup without the dropped backup");
        assert_eq!(std::fs::read(home.join(".env")).unwrap(), original);
        assert!(!home.join("config.yaml").exists());
        assert_no_aux_artifacts(home);
    }

    #[test]
    #[cfg(unix)]
    fn aux_retry_recreates_env_rollback_file_with_private_permissions() {
        use std::os::unix::fs::PermissionsExt as _;
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let backup = home.join(".env.hermes-bak");
        std::fs::write(&backup, b"PRESERVED_SETTING=yes\n").unwrap();
        std::fs::set_permissions(&backup, std::fs::Permissions::from_mode(0o600)).unwrap();
        let leftover = home.join(".env.hermes-rollback");
        std::fs::write(&leftover, b"unrelated stale staging bytes").unwrap();
        std::fs::set_permissions(&leftover, std::fs::Permissions::from_mode(0o644)).unwrap();
        seed_prepared_manifest(home, true, false);

        recover_aux_pair_artifacts(home).unwrap();
        let env = home.join(".env");
        assert_eq!(std::fs::read(&env).unwrap(), b"PRESERVED_SETTING=yes\n");
        assert_eq!(
            std::fs::metadata(env).unwrap().permissions().mode() & 0o777,
            0o600
        );
    }

    #[tokio::test]
    async fn dashboard_config_edits_survive_prior_auxiliary_crash() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let state = test_state(home);
        std::fs::write(home.join("config.yaml"), "model: {default: uncommitted}\n").unwrap();
        std::fs::write(
            home.join("config.yaml.hermes-bak"),
            "model: {default: prior}\n",
        )
        .unwrap();
        seed_prepared_manifest(home, false, true);
        let response = crate::dashboard_api::put_config(
            State(state.clone()),
            uri("/api/config"),
            Json(json!({ "memory": { "enabled": false } })),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            get_auxiliary(State(state), uri("/api/model/auxiliary"))
                .await
                .status(),
            StatusCode::OK
        );
        let config = read_config_file(home).unwrap();
        assert_eq!(config["model"]["default"], "prior");
        assert_eq!(config["memory"]["enabled"], false);
        assert_no_aux_artifacts(home);
    }

    #[tokio::test]
    async fn model_writers_recover_before_updating_moa_and_custom_endpoint() {
        for update_moa in [true, false] {
            let dir = tempfile::tempdir().unwrap();
            let home = dir.path();
            let state = test_state(home);
            std::fs::write(home.join("config.yaml"), "model: {default: uncommitted}\n").unwrap();
            std::fs::write(
                home.join("config.yaml.hermes-bak"),
                "model: {default: prior}\n",
            )
            .unwrap();
            seed_prepared_manifest(home, false, true);
            let response = if update_moa {
                put_moa(
                    State(state.clone()),
                    uri("/api/model/moa"),
                    Json(json!({
                        "enabled": true,
                        "reference_models": [{"provider": "openai", "model": "reference"}],
                        "aggregator": {"provider": "anthropic", "model": "aggregate"},
                    })),
                )
                .await
            } else {
                upsert_custom_endpoint(
                    State(state.clone()), uri("/api/providers/custom-endpoints"),
                    Json(json!({"name": "fixture", "base_url": "http://127.0.0.1/v1", "model": "local"})),
                ).await
            };
            assert_eq!(response.status(), StatusCode::OK);
            let config = read_config_file(home).unwrap();
            assert_eq!(config["model"]["default"], "prior");
            if update_moa {
                assert_eq!(config["moa"]["enabled"], true);
            } else {
                assert_eq!(
                    config["providers"]["fixture"]["base_url"],
                    "http://127.0.0.1/v1"
                );
            }
            assert_no_aux_artifacts(home);
        }
    }

    /// Generation recovery (H7): a normal publish lands both
    /// files and leaves no artifacts behind — the committed
    /// manifest is cleaned up with the backups.
    #[test]
    fn aux_normal_publish_leaves_no_artifacts() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        std::fs::write(home.join(".env"), b"EXISTING=keep-me\n").expect("seed env");
        std::fs::write(home.join("config.yaml"), b"auxiliary: {}\n").expect("seed config");
        publish_aux_pair_inner(
            home,
            b"HERMES_AUX_VISION_API_KEY=published-secret\nEXISTING=keep-me\n",
            b"auxiliary:\n  vision:\n    provider: google\n",
            false,
        )
        .expect("publish succeeds");
        assert_eq!(
            std::fs::read(home.join(".env")).expect("env"),
            b"HERMES_AUX_VISION_API_KEY=published-secret\nEXISTING=keep-me\n"
        );
        assert_eq!(
            std::fs::read(home.join("config.yaml")).expect("config"),
            b"auxiliary:\n  vision:\n    provider: google\n"
        );
        assert_no_aux_artifacts(home);
    }

    /// Generation recovery (H7): `get_auxiliary` recovers under
    /// the config flock before reading, so a reader after a
    /// crashed publish serves the restored prior pair, not the
    /// half-switched one.
    #[tokio::test]
    async fn aux_get_recovers_prepared_generation_before_reading() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        // Both renames landed but the publish never committed:
        // on-disk config says google, backups say anthropic.
        std::fs::write(
            home.join(".env"),
            b"HERMES_AUX_VISION_API_KEY=uncommitted-secret\n",
        )
        .expect("new env");
        std::fs::write(
            home.join("config.yaml"),
            b"auxiliary:\n  vision:\n    provider: google\n    model: gemini-x\n",
        )
        .expect("new config");
        std::fs::write(
            home.join(".env.hermes-bak"),
            b"HERMES_AUX_VISION_API_KEY=prior-secret\n",
        )
        .expect("env backup");
        std::fs::write(
            home.join("config.yaml.hermes-bak"),
            b"auxiliary:\n  vision:\n    provider: anthropic\n    model: claude-x\n",
        )
        .expect("config backup");
        seed_prepared_manifest(home, true, true);
        let state = test_state(home);
        let got = body_json(get_auxiliary(State(state), uri("/api/model/auxiliary")).await).await;
        let tasks = got["tasks"].as_array().expect("tasks");
        assert_eq!(
            find_task(tasks, "vision")["provider"],
            "anthropic",
            "reader observes the recovered prior config: {got}"
        );
        assert_eq!(
            std::fs::read(home.join(".env")).expect("env"),
            b"HERMES_AUX_VISION_API_KEY=prior-secret\n",
            ".env rolled back on disk"
        );
        assert_no_aux_artifacts(home);
    }

    /// Generation recovery (H7): `put_auxiliary` recovers at
    /// handler start under the flock, so even a no-key put (which
    /// never reaches the pair publish) applies onto the restored
    /// prior pair — including deleting a `.env` the crashed
    /// publish created over prior absence.
    #[tokio::test]
    async fn aux_put_recovers_at_start_without_api_key() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        std::fs::write(
            home.join(".env"),
            b"HERMES_AUX_VISION_API_KEY=uncommitted-secret\n",
        )
        .expect("new env");
        std::fs::write(
            home.join("config.yaml"),
            b"auxiliary:\n  vision:\n    provider: google\n    model: gemini-x\n",
        )
        .expect("new config");
        std::fs::write(
            home.join("config.yaml.hermes-bak"),
            b"auxiliary:\n  vision:\n    provider: anthropic\n    model: claude-x\n",
        )
        .expect("config backup");
        seed_prepared_manifest(home, false, true);
        let state = test_state(home);
        let put = body_json(
            put_auxiliary(
                State(state),
                uri("/api/model/auxiliary"),
                Json(json!({ "tasks": [
                    { "task": "vision", "provider": "openrouter", "model": "m2" },
                ] })),
            )
            .await,
        )
        .await;
        assert_eq!(put["ok"], true, "put after recovery: {put}");
        let on_disk = std::fs::read_to_string(home.join("config.yaml")).expect("config");
        assert!(
            on_disk.contains("openrouter"),
            "put applied onto recovered config: {on_disk}"
        );
        assert!(
            !on_disk.contains("gemini-x"),
            "uncommitted config rolled back, not merged: {on_disk}"
        );
        assert!(
            !home.join(".env").exists(),
            "previously-absent .env removed by put-start recovery"
        );
        assert_no_aux_artifacts(home);
    }

    /// Regression (B6-1/M3 residual): `upsert_custom_endpoint`
    /// acquires the config flock BEFORE re-reading config (its
    /// `.env` key write goes through the locked variant), so while
    /// an external holder owns the flock the handler must block —
    /// never read-then-clobber — and completes once released.
    /// Multi-threaded runtime: the flock wait blocks a worker
    /// thread, which would deadlock a current-thread test.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn custom_endpoint_upsert_blocks_on_config_flock_until_released() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        let lock = hermes_config::ConfigWriteLock::acquire(dir.path()).expect("hold flock in test");
        let task_state = state.clone();
        let home = dir.path().to_path_buf();
        let mut task = tokio::spawn(async move {
            upsert_custom_endpoint(
                State(task_state),
                uri("/api/providers/custom-endpoints"),
                Json(json!({
                    "name": "My Host",
                    "base_url": "http://127.0.0.1/v1",
                    "model": "host-model",
                    "api_key": "holder-test-secret-1",
                })),
            )
            .await
        });
        tokio::time::sleep(Duration::from_millis(250)).await;
        assert!(
            !task.is_finished(),
            "upsert must wait on the config flock, not read-then-clobber"
        );
        drop(lock);
        let resp = tokio::time::timeout(Duration::from_secs(10), &mut task)
            .await
            .expect("upsert completes after release")
            .expect("task panicked");
        assert_eq!(resp.status(), StatusCode::OK);
        let env_text = std::fs::read_to_string(home.join(".env")).expect(".env");
        assert!(
            env_text.contains("holder-test-secret-1"),
            ".env key written under held flock: {env_text}"
        );
        let config_text = std::fs::read_to_string(home.join("config.yaml")).expect("config");
        assert!(
            config_text.contains("my-host"),
            "endpoint persisted after release: {config_text}"
        );
    }

    #[tokio::test]
    async fn moa_defaults_put_roundtrip_and_invalid_rejected() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        let got = body_json(get_moa(State(state.clone()), uri("/api/model/moa")).await).await;
        assert_eq!(got["default_preset"], "default");
        assert_eq!(
            got["presets"]["default"]["aggregator"]["model"],
            "anthropic/claude-opus-4.8"
        );
        assert_eq!(got["reference_models"][0]["model"], "gpt-6.1-sol");

        let put_body = json!({
            "default_preset": "default",
            "active_preset": "",
            "presets": {
                "default": {
                    "reference_models": [{ "provider": "openai", "model": "gpt-a" }],
                    "aggregator": { "provider": "anthropic", "model": "claude-b" },
                    "reference_temperature": 0.5,
                    "aggregator_temperature": null,
                    "reference_timeout": null,
                    "degraded_reference_policy": "loud",
                    "fanout": "user_turn",
                    "enabled": true
                }
            }
        });
        let put =
            body_json(put_moa(State(state.clone()), uri("/api/model/moa"), Json(put_body)).await)
                .await;
        assert_eq!(put["ok"], true);
        assert_eq!(
            put["presets"]["default"]["reference_models"][0]["model"],
            "gpt-a"
        );
        let got2 = body_json(get_moa(State(state.clone()), uri("/api/model/moa")).await).await;
        assert_eq!(got2["reference_models"][0]["model"], "gpt-a");
        assert_eq!(got2["reference_temperature"], 0.5);

        // Incomplete slot: 422 and config untouched.
        let invalid = json!({
            "presets": {
                "default": {
                    "reference_models": [{ "provider": "openai", "model": "" }],
                    "aggregator": { "provider": "anthropic", "model": "claude-b" }
                }
            }
        });
        let bad_resp = put_moa(State(state.clone()), uri("/api/model/moa"), Json(invalid)).await;
        assert_eq!(bad_resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let got3 = body_json(get_moa(State(state.clone()), uri("/api/model/moa")).await).await;
        assert_eq!(got3["reference_models"][0]["model"], "gpt-a");

        // Malformed (non-object) body never panics.
        let bad2 = put_moa(
            State(state.clone()),
            uri("/api/model/moa"),
            Json(json!("x")),
        )
        .await;
        assert_eq!(bad2.status(), StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn recommended_default_empty_then_custom_endpoint() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        let got = body_json(
            get_recommended_default(
                State(state.clone()),
                uri("/api/model/recommended-default?provider=openai"),
            )
            .await,
        )
        .await;
        assert_eq!(got["provider"], "openai");
        assert_eq!(got["model"], "");
        assert_eq!(got["free_tier"], Value::Null);
        let nous = body_json(
            get_recommended_default(
                State(state.clone()),
                uri("/api/model/recommended-default?provider=nous"),
            )
            .await,
        )
        .await;
        assert_eq!(nous["provider"], "nous");
        assert_eq!(nous["free_tier"], Value::Null);

        let _created = body_json(
            upsert_custom_endpoint(
                State(state.clone()),
                uri("/api/providers/custom-endpoints"),
                Json(json!({
                    "name": "Local One",
                    "base_url": "http://127.0.0.1/v1",
                    "model": "llama-x",
                })),
            )
            .await,
        )
        .await;
        let rec = body_json(
            get_recommended_default(
                State(state.clone()),
                uri("/api/model/recommended-default?provider=local-one"),
            )
            .await,
        )
        .await;
        assert_eq!(rec["model"], "llama-x");
    }

    #[tokio::test]
    async fn local_models_scan_confined_and_missing_dir() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        let got =
            body_json(list_local_models(State(state.clone()), uri("/api/local-models")).await)
                .await;
        assert_eq!(got["models"].as_array().expect("models").len(), 0);

        let models_dir = dir.path().join("models");
        std::fs::create_dir_all(models_dir.join("sub")).expect("mkdirs");
        std::fs::write(models_dir.join("a.gguf"), b"12345").expect("write a");
        std::fs::write(models_dir.join("b.safetensors"), b"123").expect("write b");
        std::fs::write(models_dir.join("notes.txt"), b"ignore me").expect("write notes");
        std::fs::write(models_dir.join("sub").join("c.gguf"), b"nested").expect("write c");
        let got2 =
            body_json(list_local_models(State(state.clone()), uri("/api/local-models")).await)
                .await;
        let models = got2["models"].as_array().expect("models");
        assert_eq!(models.len(), 2, "models: {models:?}");
        assert_eq!(models[0]["id"], "a");
        assert_eq!(models[0]["size"], 5);
        assert_eq!(models[1]["id"], "b");
        assert_eq!(models[1]["size"], 3);
        assert!(
            models[0]["path"]
                .as_str()
                .expect("path")
                .ends_with("a.gguf")
        );
    }

    #[tokio::test]
    async fn custom_endpoints_crud_activate_delete() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        let secret = "sk-live-1234567890abcdefXYZ";
        let created = body_json(
            upsert_custom_endpoint(
                State(state.clone()),
                uri("/api/providers/custom-endpoints"),
                Json(json!({
                    "name": "My Host",
                    "base_url": "http://127.0.0.1/v1",
                    "model": "host-model",
                    "api_key": secret,
                })),
            )
            .await,
        )
        .await;
        assert_eq!(created["ok"], true);
        let id = created["id"].as_str().expect("id").to_owned();
        assert_eq!(id, "my-host");
        let endpoints = created["endpoints"].as_array().expect("endpoints");
        assert_eq!(endpoints.len(), 1);
        assert_eq!(endpoints[0]["has_api_key"], true);
        assert!(
            !created.to_string().contains(secret),
            "response must never echo the key: {created}"
        );
        let config_text = std::fs::read_to_string(dir.path().join("config.yaml")).expect("config");
        assert!(
            !config_text.contains(secret),
            "key never lands in config.yaml"
        );
        let env_text = std::fs::read_to_string(dir.path().join(".env")).expect(".env");
        assert!(
            env_text.contains(secret),
            ".env holds the key behind key_env"
        );

        let listed = body_json(
            list_custom_endpoints(State(state.clone()), uri("/api/providers/custom-endpoints"))
                .await,
        )
        .await;
        assert_eq!(listed["endpoints"].as_array().expect("endpoints").len(), 1);

        let activated = body_json(
            activate_custom_endpoint(
                State(state.clone()),
                uri("/api/providers/custom-endpoints/my-host/activate"),
                AxPath(id.clone()),
            )
            .await,
        )
        .await;
        assert_eq!(activated["ok"], true);
        assert_eq!(activated["provider"], "my-host");
        assert_eq!(activated["model"], "host-model");
        let listed2 = body_json(
            list_custom_endpoints(State(state.clone()), uri("/api/providers/custom-endpoints"))
                .await,
        )
        .await;
        assert_eq!(listed2["current"]["provider"], "my-host");
        assert_eq!(listed2["endpoints"][0]["is_current"], true);

        let deleted = body_json(
            delete_custom_endpoint(
                State(state.clone()),
                uri("/api/providers/custom-endpoints/my-host"),
                AxPath(id.clone()),
            )
            .await,
        )
        .await;
        assert_eq!(deleted["ok"], true);
        assert_eq!(deleted["endpoints"].as_array().expect("endpoints").len(), 0);
        assert_eq!(deleted["current"]["provider"], "");

        // Validation: missing name/base_url/model and unknown delete are errors, not panics.
        let bad_name = upsert_custom_endpoint(
            State(state.clone()),
            uri("/api/providers/custom-endpoints"),
            Json(json!({ "base_url": "http://127.0.0.1/v1", "model": "m" })),
        )
        .await;
        assert_eq!(bad_name.status(), StatusCode::BAD_REQUEST);
        let missing = delete_custom_endpoint(
            State(state.clone()),
            uri("/api/providers/custom-endpoints/ghost"),
            AxPath("ghost".into()),
        )
        .await;
        assert_eq!(missing.status(), StatusCode::NOT_FOUND);
    }

    async fn spawn_models_stub() -> (String, tokio::task::JoinHandle<()>) {
        let app = axum::Router::new().route(
            "/models",
            axum::routing::get(|| async {
                Json(json!({ "data": [{ "id": "m1" }, { "id": "m2" }] }))
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind stub");
        let addr = listener.local_addr().expect("addr");
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (format!("http://{addr}"), handle)
    }

    fn closed_port_base() -> String {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind probe");
        let addr = listener.local_addr().expect("addr");
        drop(listener);
        format!("http://{addr}")
    }

    #[tokio::test]
    async fn custom_validate_against_stub_and_unreachable() {
        let (base, handle) = spawn_models_stub().await;
        let secret = "probe-secret-value-abcdef123456";
        let resp = body_json(
            validate_custom_endpoint(Json(json!({
                "base_url": base,
                "api_key": secret,
                "model": "m1",
            })))
            .await,
        )
        .await;
        assert_eq!(resp["ok"], true, "resp: {resp}");
        assert_eq!(resp["status"], 200);
        assert!(resp["latency_ms"].is_number());
        assert_eq!(resp["models"], json!(["m1", "m2"]));
        assert!(
            !resp.to_string().contains(secret),
            "validate must never echo keys: {resp}"
        );
        handle.abort();

        let empty = body_json(validate_custom_endpoint(Json(json!({}))).await).await;
        assert_eq!(empty["ok"], false);
        assert_eq!(empty["reachable"], true);
        assert_eq!(empty["status"], Value::Null);

        let down = body_json(
            validate_custom_endpoint(Json(json!({ "base_url": closed_port_base() }))).await,
        )
        .await;
        assert_eq!(down["ok"], false);
        assert_eq!(down["reachable"], false);
        assert_eq!(down["status"], Value::Null);
    }

    #[tokio::test]
    async fn providers_validate_presence_and_probe() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            dir.path().join(".env"),
            "OPENAI_API_KEY=sk-stored-secret-value-123456789\n",
        )
        .expect("seed env");
        let state = test_state(dir.path());

        // Stored presence, no network.
        let present = body_json(
            validate_provider(
                State(state.clone()),
                uri("/api/providers/validate"),
                Json(json!({ "key": "OPENAI_API_KEY" })),
            )
            .await,
        )
        .await;
        assert_eq!(present["ok"], true, "present: {present}");
        assert_eq!(present["present"], true);
        assert_eq!(present["reachable"], false);
        assert!(
            !present.to_string().contains("sk-stored-secret-value"),
            "must never echo stored value: {present}"
        );

        // Provider slug derives the env key.
        let by_provider = body_json(
            validate_provider(
                State(state.clone()),
                uri("/api/providers/validate"),
                Json(json!({ "provider": "openai" })),
            )
            .await,
        )
        .await;
        assert_eq!(by_provider["ok"], true);

        // Absent key (process env may not have it either in the test env).
        // (invented name: absent from .env and the process environment)
        let absent = body_json(
            validate_provider(
                State(state.clone()),
                uri("/api/providers/validate"),
                Json(json!({ "key": "HERMES_TEST_ABSENT_KEY_XYZ" })),
            )
            .await,
        )
        .await;
        assert_eq!(absent["ok"], false);
        assert_eq!(absent["present"], false);

        // Missing key+provider is a 400, malformed body never panics.
        let bad = validate_provider(
            State(state.clone()),
            uri("/api/providers/validate"),
            Json(json!({})),
        )
        .await;
        assert_eq!(bad.status(), StatusCode::BAD_REQUEST);

        // Live probe only with base_url (stub server).
        let (base, handle) = spawn_models_stub().await;
        let secret = "probe-secret-value-abcdef123456";
        let probed = body_json(
            validate_provider(
                State(state.clone()),
                uri("/api/providers/validate"),
                Json(json!({
                    "key": "OPENAI_API_KEY",
                    "value": secret,
                    "base_url": base,
                })),
            )
            .await,
        )
        .await;
        assert_eq!(probed["ok"], true, "probed: {probed}");
        assert_eq!(probed["status"], 200);
        assert!(
            !probed.to_string().contains(secret),
            "probe response must never echo keys: {probed}"
        );
        handle.abort();
    }

    #[tokio::test]
    async fn credentials_masked_listing_and_missing_store() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        // Missing store: empty lists, and the GET must not create the file.
        let pool = body_json(
            list_credentials_pool(State(state.clone()), uri("/api/credentials/pool")).await,
        )
        .await;
        assert_eq!(pool["providers"].as_array().expect("providers").len(), 0);
        assert!(
            !dir.path().join("credentials.db").exists(),
            "missing store stays missing on read"
        );

        // Seed via the secrets crate API (own temp store only).
        let store = hermes_secrets::CredentialsStore::open(dir.path().join("credentials.db"))
            .expect("open store");
        store
            .put(
                "OPENAI_API_KEY",
                &secrecy::SecretString::new(
                    "sk-live-1234567890abcdefXYZ".to_string().into_boxed_str(),
                ),
            )
            .expect("put");
        store
            .put(
                "ANTHROPIC_API_KEY",
                &secrecy::SecretString::new(
                    "anthropic-secret-value-987654321"
                        .to_string()
                        .into_boxed_str(),
                ),
            )
            .expect("put 2");
        drop(store);

        let creds =
            body_json(list_credentials(State(state.clone()), uri("/api/credentials")).await).await;
        let rendered = creds.to_string();
        assert!(
            !rendered.contains("sk-live-1234567890abcdefXYZ"),
            "raw leaked: {rendered}"
        );
        assert!(
            !rendered.contains("anthropic-secret-value"),
            "raw leaked: {rendered}"
        );
        assert_eq!(creds["count"], 2);
        let rows = creds["credentials"].as_array().expect("credentials");
        assert_eq!(rows.len(), 2);
        assert!(rows.iter().all(|r| r["token_preview"].is_string()));

        let pool2 = body_json(
            list_credentials_pool(State(state.clone()), uri("/api/credentials/pool")).await,
        )
        .await;
        let providers = pool2["providers"].as_array().expect("providers");
        assert_eq!(providers.len(), 2);
        assert_eq!(providers[0]["provider"], "anthropic");
        assert_eq!(providers[0]["entries"][0]["index"], 1);
        assert_eq!(providers[1]["provider"], "openai");
    }

    #[tokio::test]
    async fn credentials_pool_delete_by_index_real() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        let store = hermes_secrets::CredentialsStore::open(dir.path().join("credentials.db"))
            .expect("open store");
        for (key, value) in [
            ("OPENAI_API_KEY", "openai-key-one-value"),
            ("OPENAI_EXTRA_KEY", "openai-key-two-value"),
            ("ANTHROPIC_API_KEY", "anthropic-key-value"),
        ] {
            store
                .put(
                    key,
                    &secrecy::SecretString::new(value.to_string().into_boxed_str()),
                )
                .expect("put");
        }
        drop(store);
        // Out-of-range index: 404 and nothing changes.
        let resp = delete_credentials_pool_entry(
            State(state.clone()),
            uri("/api/credentials/pool/openai/5"),
            AxPath(("openai".to_owned(), "5".to_owned())),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
        let body = body_json(resp).await;
        assert_eq!(body["detail"], "No pool entry at that index");
        // Index 2 of provider openai removes exactly OPENAI_EXTRA_KEY
        // (list order: OPENAI_API_KEY, OPENAI_EXTRA_KEY).
        let resp = delete_credentials_pool_entry(
            State(state.clone()),
            uri("/api/credentials/pool/openai/2"),
            AxPath(("OPENAI".to_owned(), "2".to_owned())),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        let body = body_json(resp).await;
        assert_eq!(body["ok"], true, "{body}");
        assert_eq!(body["provider"], "openai");
        assert_eq!(body["count"], 1);
        assert!(
            !body.to_string().contains("openai-key-two"),
            "response must never echo secrets: {body}"
        );
        let pool = body_json(
            list_credentials_pool(State(state.clone()), uri("/api/credentials/pool")).await,
        )
        .await;
        let rendered = pool.to_string();
        assert!(!rendered.contains("OPENAI_EXTRA_KEY"), "{rendered}");
        assert!(rendered.contains("OPENAI_API_KEY"), "{rendered}");
        assert!(rendered.contains("ANTHROPIC_API_KEY"), "{rendered}");
        // Deleting the anthropic entry leaves count 0 for it.
        let resp = delete_credentials_pool_entry(
            State(state.clone()),
            uri("/api/credentials/pool/anthropic/1"),
            AxPath(("anthropic".to_owned(), "1".to_owned())),
        )
        .await;
        assert_eq!(resp.status(), StatusCode::OK);
        assert_eq!(body_json(resp).await["count"], 0);
    }

    #[tokio::test]
    async fn routes_smoke_over_http() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = test_state(dir.path());
        let app = routes().with_state(state);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind app");
        let addr = listener.local_addr().expect("addr");
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let client = reqwest::Client::new();
        let moa: Value = client
            .get(format!("http://{addr}/api/model/moa"))
            .send()
            .await
            .expect("moa request")
            .error_for_status()
            .expect("moa status")
            .json()
            .await
            .expect("moa json");
        assert!(moa["presets"].is_object());
        let aux: Value = client
            .get(format!("http://{addr}/api/model/auxiliary"))
            .send()
            .await
            .expect("aux request")
            .error_for_status()
            .expect("aux status")
            .json()
            .await
            .expect("aux json");
        assert!(aux["tasks"].is_array());
        let pool: Value = client
            .get(format!("http://{addr}/api/credentials/pool"))
            .send()
            .await
            .expect("pool request")
            .error_for_status()
            .expect("pool status")
            .json()
            .await
            .expect("pool json");
        assert_eq!(pool["providers"].as_array().expect("providers").len(), 0);
        handle.abort();
    }
}
