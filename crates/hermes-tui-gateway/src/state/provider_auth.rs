//! Profile-bound OAuth health RPCs and requester-scoped change delivery.
//!
//! Mirrors pinned Python `tui_gateway/methods_provider_auth.py` and its
//! `contracts/provider_auth.py`. Backends capture one profile's authority;
//! configure AppState's profile before attaching the backend. This module
//! reads no credentials, environment, files or process-global profile state.
//!
//! Only successful status/refresh callers subscribe. Every backend row must
//! match the captured profile and declared metadata wire shape. Invalid rows
//! and backend error strings never reach peers. Socket requests and periodic
//! snapshots run on blocking workers; one monitor belongs to the shared
//! backend state and stops when its last subscriber disconnects. Complete
//! snapshots omit absent credentials; clean absent tombstones report each
//! disappearance once without replaying a previous failure's reason/detail.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use serde_json::{Map, Value, json};

use super::{AppState, PeerId, RpcError, RpcResult};

const AUTH_HEALTH_ERROR: i64 = 5410;
const AUTH_POLL_INTERVAL: Duration = Duration::from_secs(2);
const HEALTH_FIELDS: &[&str] = &[
    "provider",
    "provider_label",
    "status",
    "cli_command",
    "checked_at",
    "reason",
    "detail",
    "profile",
];

/// Backend authority captured for exactly one profile. Results contain only
/// ProviderAuthChangedPayload metadata, never credentials. Implementations
/// bind the profile explicitly and perform their own safe credential refresh.
pub trait ProviderAuthBackend: Send + Sync {
    fn snapshot(&self) -> Result<Vec<Value>, String>;
    fn refresh(&self, provider: &str) -> Result<Value, String>;
}

#[derive(Default)]
struct MonitorState {
    subscribers: HashSet<PeerId>,
    rows: HashMap<String, Value>,
    initialized: bool,
    running: bool,
    generation: u64,
}

pub(super) struct ProviderAuthRuntime {
    backend: Arc<dyn ProviderAuthBackend>,
    profile: String,
    // Serializes blocking status, poll and refresh operations so an older
    // snapshot cannot publish after a newer successful refresh.
    operation: Mutex<()>,
    state: Mutex<MonitorState>,
}

impl ProviderAuthRuntime {
    fn lock(&self) -> MutexGuard<'_, MonitorState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

fn auth_error() -> RpcError {
    RpcError::new(
        AUTH_HEALTH_ERROR,
        "provider authentication health unavailable",
    )
}

fn validate_health(row: Value, profile: &str, expected_provider: Option<&str>) -> RpcResult<Value> {
    let object = row.as_object().ok_or_else(auth_error)?;
    if object
        .keys()
        .any(|field| !HEALTH_FIELDS.contains(&field.as_str()))
    {
        return Err(auth_error());
    }
    let provider = object
        .get("provider")
        .and_then(Value::as_str)
        .ok_or_else(auth_error)?;
    if provider.is_empty()
        || provider.trim() != provider
        || provider.to_ascii_lowercase() != provider
        || expected_provider.is_some_and(|expected| provider != expected)
    {
        return Err(auth_error());
    }
    for field in ["provider_label", "cli_command"] {
        if object.get(field).and_then(Value::as_str).is_none() {
            return Err(auth_error());
        }
    }
    if !matches!(
        object.get("status").and_then(Value::as_str),
        Some("healthy" | "stale" | "absent")
    ) || !object
        .get("checked_at")
        .and_then(Value::as_f64)
        .is_some_and(|time| time.is_finite())
    {
        return Err(auth_error());
    }
    for field in ["reason", "detail"] {
        if object
            .get(field)
            .is_some_and(|value| !value.is_null() && !value.is_string())
        {
            return Err(auth_error());
        }
    }
    let same_profile = match object.get("profile") {
        None | Some(Value::Null) => profile == "default",
        Some(Value::String(name)) => name == profile,
        _ => false,
    };
    if !same_profile {
        return Err(auth_error());
    }
    Ok(row)
}

fn validate_snapshot(rows: Vec<Value>, profile: &str) -> RpcResult<Vec<Value>> {
    let mut seen = HashSet::new();
    let mut validated = Vec::with_capacity(rows.len());
    for row in rows {
        let row = validate_health(row, profile, None)?;
        let provider = row["provider"].as_str().ok_or_else(auth_error)?.to_owned();
        if !seen.insert(provider) {
            return Err(auth_error());
        }
        validated.push(row);
    }
    Ok(validated)
}

fn semantic_health(row: &Value) -> Value {
    let mut row = row.clone();
    if let Some(object) = row.as_object_mut() {
        object.remove("checked_at");
        // Optional nulls and absent optional fields have the same wire meaning.
        for field in ["reason", "detail", "profile"] {
            if object.get(field).is_some_and(Value::is_null) {
                object.remove(field);
            }
        }
        if object.get("profile").and_then(Value::as_str) == Some("default") {
            object.remove("profile");
        }
    }
    row
}

impl AppState {
    /// Attach one profile's backend during gateway construction. Set the
    /// profile first; later differently scoped clones cannot borrow it.
    pub fn with_provider_auth_backend(mut self, backend: Arc<dyn ProviderAuthBackend>) -> Self {
        self.provider_auth = Some(Arc::new(ProviderAuthRuntime {
            backend,
            profile: self.profile.as_deref().unwrap_or("default").to_owned(),
            operation: Mutex::new(()),
            state: Mutex::new(MonitorState::default()),
        }));
        self
    }

    fn authorize_provider_auth(
        &self,
        caller: Option<PeerId>,
        requested: Option<&Value>,
    ) -> RpcResult<Arc<ProviderAuthRuntime>> {
        self.check_profile(requested)?;
        if let Some(peer) = caller {
            let peers = self.lock();
            match peers.peers.get(&peer) {
                Some(entry) if entry.provider_auth_allowed => {}
                Some(_) => {
                    return Err(RpcError::new(
                        4009,
                        "provider auth requires a trusted local client",
                    ));
                }
                None => return Err(RpcError::new(4009, "caller is not registered")),
            }
        }
        let runtime = self.provider_auth.as_ref().ok_or_else(auth_error)?;
        if runtime.profile != self.profile.as_deref().unwrap_or("default") {
            return Err(auth_error());
        }
        Ok(Arc::clone(runtime))
    }

    pub(crate) fn provider_auth_status(
        &self,
        caller: Option<PeerId>,
        params: &Map<String, Value>,
    ) -> RpcResult<Value> {
        let runtime = self.authorize_provider_auth(caller, params.get("profile"))?;
        let _operation = runtime.operation.lock().map_err(|_| auth_error())?;
        let rows = runtime.backend.snapshot().map_err(|_| auth_error())?;
        let rows = validate_snapshot(rows, &runtime.profile)?;
        self.publish_provider_auth(&runtime, caller, &rows, true, false)?;
        Ok(json!({"providers": rows}))
    }

    pub(crate) fn provider_auth_refresh(
        &self,
        caller: Option<PeerId>,
        params: &Map<String, Value>,
    ) -> RpcResult<Value> {
        let runtime = self.authorize_provider_auth(caller, params.get("profile"))?;
        let provider = params
            .get("provider")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|name| !name.is_empty())
            .ok_or_else(|| RpcError::new(4002, "provider is required"))?
            .to_ascii_lowercase();
        let _operation = runtime.operation.lock().map_err(|_| auth_error())?;
        let row = runtime
            .backend
            .refresh(&provider)
            .map_err(|_| auth_error())?;
        let row = validate_health(row, &runtime.profile, Some(&provider))?;
        self.publish_provider_auth(&runtime, caller, std::slice::from_ref(&row), false, true)?;
        Ok(json!({"health": row}))
    }

    fn publish_provider_auth(
        &self,
        runtime: &ProviderAuthRuntime,
        caller: Option<PeerId>,
        rows: &[Value],
        complete: bool,
        emit_initial: bool,
    ) -> RpcResult<()> {
        // Hold the live-peer check through subscription and delivery. A slow
        // request that finishes after disconnect cannot revive its subscriber.
        let peers = self.lock();
        if caller.is_some_and(|peer| !peers.peers.contains_key(&peer)) {
            return Err(RpcError::new(4009, "caller is not registered"));
        }
        let mut monitor = runtime.lock();
        if let Some(peer) = caller {
            monitor.subscribers.insert(peer);
        }
        let mut changed = Vec::new();
        for row in rows {
            let provider = row["provider"].as_str().ok_or_else(auth_error)?;
            let semantic = semantic_health(row);
            let differs = match monitor.rows.get(provider) {
                Some(previous) => *previous != semantic,
                None => monitor.initialized || emit_initial,
            };
            if differs {
                changed.push(row.clone());
            }
            monitor.rows.insert(provider.to_owned(), semantic);
        }
        if complete {
            // Keep absent tombstones in the semantic cache. Removing them
            // would make every later omission (or explicit absent refresh)
            // look new and repeatedly notify the same disappearance.
            let disappeared: Vec<Value> = monitor.rows.iter()
                .filter(|(provider, previous)| previous["status"] != "absent"
                    && !rows.iter().any(|row| row["provider"] == provider.as_str()))
                .map(|(provider, previous)| json!({
                    "provider": provider,
                    "provider_label": previous["provider_label"],
                    "status": "absent",
                    "cli_command": previous["cli_command"],
                    "checked_at": super::now_epoch_seconds(),
                    "profile": if runtime.profile == "default" { Value::Null } else { json!(runtime.profile) },
                    "reason": null,
                    "detail": null,
                })).collect();
            for row in disappeared {
                let provider = row["provider"].as_str().ok_or_else(auth_error)?;
                monitor
                    .rows
                    .insert(provider.to_owned(), semantic_health(&row));
                changed.push(row);
            }
        }
        monitor.initialized = true;
        monitor
            .subscribers
            .retain(|peer| peers.peers.contains_key(peer));
        for row in changed {
            let frame = json!({"jsonrpc":"2.0", "method":"event", "params":{
                "type":"provider.auth.changed", "session_id":"", "payload": row,
            }})
            .to_string();
            monitor.subscribers.retain(|peer| {
                peers
                    .peers
                    .get(peer)
                    .is_some_and(|entry| entry.try_send(frame.clone()))
            });
        }
        Ok(())
    }

    pub(crate) fn forget_provider_auth_peer(&self, peer: PeerId) {
        if let Some(runtime) = &self.provider_auth {
            runtime.lock().subscribers.remove(&peer);
        }
    }

    fn poll_provider_auth(&self) -> RpcResult<()> {
        let runtime = self.authorize_provider_auth(None, None)?;
        let _operation = runtime.operation.lock().map_err(|_| auth_error())?;
        if runtime.lock().subscribers.is_empty() {
            return Ok(());
        }
        let rows = runtime.backend.snapshot().map_err(|_| auth_error())?;
        let rows = validate_snapshot(rows, &runtime.profile)?;
        self.publish_provider_auth(&runtime, None, &rows, true, false)
    }

    /// Called from the socket's async task after its blocking dispatcher
    /// finishes. In-process synchronous dispatch never starts a runtime.
    pub(crate) fn start_provider_auth_monitor(&self) {
        let Some(runtime) = self.provider_auth.as_ref() else {
            return;
        };
        let generation = {
            let mut monitor = runtime.lock();
            if monitor.subscribers.is_empty() || monitor.running {
                return;
            }
            monitor.running = true;
            monitor.generation = monitor.generation.wrapping_add(1);
            monitor.generation
        };
        let state = self.clone();
        let guard = MonitorGuard {
            runtime: Arc::clone(runtime),
            generation,
        };
        tokio::spawn(async move {
            loop {
                tokio::time::sleep(AUTH_POLL_INTERVAL).await;
                {
                    let mut monitor = guard.runtime.lock();
                    if monitor.subscribers.is_empty() {
                        monitor.running = false;
                        break;
                    }
                }
                let worker = state.clone();
                match tokio::task::spawn_blocking(move || worker.poll_provider_auth()).await {
                    Ok(Ok(())) => {}
                    Ok(Err(_)) | Err(_) => {
                        // No backend error string or invalid row reaches peers.
                        eprintln!("provider auth health poll failed; no event was emitted");
                    }
                }
            }
        });
    }
}

struct MonitorGuard {
    runtime: Arc<ProviderAuthRuntime>,
    generation: u64,
}
impl Drop for MonitorGuard {
    fn drop(&mut self) {
        let mut monitor = self.runtime.lock();
        if monitor.generation == self.generation {
            monitor.running = false;
        }
    }
}
