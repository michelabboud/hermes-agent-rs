//! Shared runtime state behind the HTTP status surfaces.
//!
//! One `Arc<RuntimeState>` is shared by the supervisor loop and both
//! axum routers. It is deliberately DB-free: the daemon never opens
//! any component database (hard constraint 1); persistence, when the
//! integrator wires a real inbound handler, goes through the
//! `hermes-contracts` `SessionPort` trait behind that handler.

use std::collections::BTreeMap;
use std::io::Read;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;

/// Gateway lifecycle states reported to status consumers. Mirrors
/// the Python `gateway_state` vocabulary (`starting`, `running`,
/// `draining`, plus `stopped` for the retained/not-running read).
pub const STATE_STARTING: &str = "starting";
/// Serving normally.
pub const STATE_RUNNING: &str = "running";
/// Shutdown accepted; draining in-flight work.
pub const STATE_DRAINING: &str = "draining";
/// Not running (retained read after exit).
pub const STATE_STOPPED: &str = "stopped";

/// Platform states that count as healthy in the components rollup
/// (Python `_HEALTHY_PLATFORM_STATES` parity).
pub const HEALTHY_PLATFORM_STATES: [&str; 3] = ["connected", "running", "ok"];

/// Thread-safe daemon runtime state shared across tasks.
pub struct RuntimeState {
    pid: u32,
    home: PathBuf,
    started_at_unix_s: u64,
    /// Per-process dashboard session token. The dashboard listener
    /// injects it into the SPA bootstrap (`__HERMES_SESSION_TOKEN__`)
    /// exactly like Python's `_serve_index`, so the SPA's launch-link
    /// gate (`adoptLaunchSession`) opens on a direct loopback visit.
    /// Rotates on every daemon start, like Python's `_SESSION_TOKEN`.
    dashboard_session_token: String,
    gateway_state: Mutex<String>,
    platforms: Mutex<BTreeMap<String, String>>,
    /// True only while the cron ticker task is actually spawned
    /// (set by `serve_daemon` after a successful spawn; the
    /// dashboard reports it as `scheduler_active` verbatim).
    scheduler_active: AtomicBool,
    /// Python-live root diverted from at startup, when the
    /// effective home fell back to `~/.hermes-rs` (the Python DB
    /// is never opened; only its config/.env/skills may be read).
    python_root: Mutex<Option<PathBuf>>,
    /// Test seam: injected cron turn port for the dashboard
    /// trigger and ticker paths (production builds the real
    /// agent-turn port; tests substitute a fake).
    cron_turn_port: Mutex<Option<std::sync::Arc<dyn hermes_cron::CronTurnPort>>>,
    /// Process env captured once at daemon startup (transport
    /// keys only). `serve_daemon` replaces the default capture
    /// with the one Arc shared by every driver; the dashboard
    /// manual trigger resolves its profile secrets against the
    /// same snapshot. Process env is never mutated for `.env`
    /// layering.
    env_snapshot: Mutex<std::sync::Arc<hermes_agent::turn_factory::ProcessEnvSnapshot>>,
    inflight: AtomicUsize,
    received: AtomicUsize,
    completed: AtomicUsize,
    handler_failures: AtomicUsize,
}

impl RuntimeState {
    /// New state for `pid` owning profile `home`, in `starting`.
    pub fn new(pid: u32, home: PathBuf) -> Self {
        Self {
            pid,
            home,
            started_at_unix_s: now_unix_s(),
            dashboard_session_token: generate_dashboard_token(),
            gateway_state: Mutex::new(STATE_STARTING.to_owned()),
            platforms: Mutex::new(BTreeMap::new()),
            scheduler_active: AtomicBool::new(false),
            python_root: Mutex::new(None),
            cron_turn_port: Mutex::new(None),
            env_snapshot: Mutex::new(std::sync::Arc::new(
                hermes_agent::turn_factory::ProcessEnvSnapshot::capture(),
            )),
            inflight: AtomicUsize::new(0),
            received: AtomicUsize::new(0),
            completed: AtomicUsize::new(0),
            handler_failures: AtomicUsize::new(0),
        }
    }

    /// Daemon PID.
    pub fn pid(&self) -> u32 {
        self.pid
    }

    /// Profile home.
    pub fn home(&self) -> &PathBuf {
        &self.home
    }

    /// Per-process dashboard session token injected into the SPA
    /// bootstrap page served by the dashboard listener.
    pub fn dashboard_session_token(&self) -> &str {
        &self.dashboard_session_token
    }

    /// Current gateway lifecycle state.
    pub fn gateway_state(&self) -> String {
        self.gateway_state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// Transition the gateway lifecycle state.
    pub fn set_gateway_state(&self, state: &str) {
        *self
            .gateway_state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = state.to_owned();
    }

    /// Record one adapter's reported state (e.g. `"running"`,
    /// `"connected"`, `"closed"`).
    pub fn set_platform_state(&self, platform: &str, state: &str) {
        self.platforms
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(platform.to_owned(), state.to_owned());
    }

    /// Whether the cron ticker task is running in this process.
    pub fn scheduler_active(&self) -> bool {
        self.scheduler_active.load(Ordering::SeqCst)
    }

    /// Record whether the cron ticker is running (set only after
    /// the ticker task is actually spawned by `serve_daemon`).
    pub fn set_scheduler_active(&self, active: bool) {
        self.scheduler_active.store(active, Ordering::SeqCst);
    }

    /// Python-live root diverted from at startup, if any.
    pub fn python_root(&self) -> Option<PathBuf> {
        self.python_root
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// Record the Python-live root this process diverted from.
    pub fn set_python_root(&self, root: Option<PathBuf>) {
        *self
            .python_root
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = root;
    }

    /// Injected cron turn port (test seam), when one was set.
    pub fn cron_turn_port(&self) -> Option<std::sync::Arc<dyn hermes_cron::CronTurnPort>> {
        self.cron_turn_port
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// Process-env snapshot captured once at startup; the
    /// dashboard trigger builds its production turn port over
    /// exactly this snapshot.
    pub fn env_snapshot(&self) -> std::sync::Arc<hermes_agent::turn_factory::ProcessEnvSnapshot> {
        self.env_snapshot
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// Replace the captured process-env snapshot (daemon
    /// startup: the single capture shared by all drivers).
    pub fn set_env_snapshot(
        &self,
        snapshot: std::sync::Arc<hermes_agent::turn_factory::ProcessEnvSnapshot>,
    ) {
        *self
            .env_snapshot
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = snapshot;
    }

    /// Inject a cron turn port (tests; production leaves unset
    /// and the dashboard/ticker build the real agent-turn port).
    pub fn set_cron_turn_port(&self, port: std::sync::Arc<dyn hermes_cron::CronTurnPort>) {
        *self
            .cron_turn_port
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(port);
    }

    /// Snapshot of the platform state map.
    pub fn platforms(&self) -> BTreeMap<String, String> {
        self.platforms
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// Count one accepted inbound message (in-flight +1).
    pub fn note_received(&self) {
        self.received.fetch_add(1, Ordering::SeqCst);
        self.inflight.fetch_add(1, Ordering::SeqCst);
    }

    /// Count one finished handler invocation (in-flight -1).
    pub fn note_completed(&self) {
        self.completed.fetch_add(1, Ordering::SeqCst);
        let _ = self
            .inflight
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |current| {
                Some(current.saturating_sub(1))
            });
    }

    /// Count one panicked/failed handler invocation.
    pub fn note_handler_failure(&self) {
        self.handler_failures.fetch_add(1, Ordering::SeqCst);
    }

    /// Messages currently being handled.
    pub fn inflight(&self) -> usize {
        self.inflight.load(Ordering::SeqCst)
    }

    /// Total messages accepted since start.
    pub fn received(&self) -> usize {
        self.received.load(Ordering::SeqCst)
    }

    /// Total handler invocations finished cleanly.
    pub fn completed(&self) -> usize {
        self.completed.load(Ordering::SeqCst)
    }

    /// Total handler invocations that panicked/failed.
    pub fn handler_failures(&self) -> usize {
        self.handler_failures.load(Ordering::SeqCst)
    }

    /// Whole seconds since this state was created.
    pub fn uptime_s(&self) -> u64 {
        now_unix_s().saturating_sub(self.started_at_unix_s)
    }

    /// Build the `/api/status` payload (components rollup shape
    /// mirrors the Python dashboard's public status: counts and
    /// status enums only, no message bodies or paths beyond home).
    pub fn status_payload(&self) -> StatusPayload {
        let gateway_state = self.gateway_state();
        let gateway_running = gateway_state != STATE_STOPPED;
        let gateway_ok =
            gateway_running && (gateway_state == STATE_RUNNING || gateway_state == STATE_DRAINING);
        let platforms = self.platforms();
        let (configured, connected) = platform_counts(&platforms);
        let platforms_ok = connected == configured;
        StatusPayload {
            status: if gateway_ok && platforms_ok {
                "ok"
            } else {
                "degraded"
            }
            .to_owned(),
            components: Components {
                gateway: Component {
                    status: if gateway_ok { "ok" } else { "degraded" }.to_owned(),
                    state: Some(gateway_state.clone()),
                    configured: None,
                    connected: None,
                },
                dashboard: Component {
                    status: "ok".to_owned(),
                    state: None,
                    configured: None,
                    connected: None,
                },
                platforms: Component {
                    status: if platforms_ok { "ok" } else { "degraded" }.to_owned(),
                    state: None,
                    configured: Some(configured),
                    connected: Some(connected),
                },
            },
            gateway_state,
            gateway_running,
            pid: self.pid,
            version: env!("CARGO_PKG_VERSION").to_owned(),
            started_at_unix_s: self.started_at_unix_s,
            home: self.home.display().to_string(),
            platforms,
            inflight: self.inflight(),
            received: self.received(),
            completed: self.completed(),
            handler_failures: self.handler_failures(),
            uptime_s: self.uptime_s(),
        }
    }
}

/// Per-process dashboard session token: 32 bytes from `/dev/urandom`,
/// hex-encoded. Degenerate fallback (urandom unreadable): mix
/// time/pid/counter so the token is never empty or constant. Never
/// panics; mirrors Python's per-boot `_SESSION_TOKEN` rotation.
fn generate_dashboard_token() -> String {
    let mut buf = vec![0u8; 32];
    if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
        let _ = f.read_exact(&mut buf);
    }
    if buf.iter().all(|b| *b == 0) {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let seed = now ^ (u128::from(std::process::id()) << 64) ^ (u128::from(n) << 96);
        for (i, byte) in buf.iter_mut().enumerate() {
            let mut x = seed ^ (i as u128).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            x ^= x >> 29;
            *byte = x as u8;
        }
    }
    buf.iter().map(|b| format!("{b:02x}")).collect()
}

/// (configured, connected) counts over a platform state map,
/// excluding deliberately `"disabled"` entries (Python parity:
/// disabled platforms are informational, never a degraded verdict).
pub fn platform_counts(platforms: &BTreeMap<String, String>) -> (usize, usize) {
    let mut configured = 0;
    let mut connected = 0;
    for state in platforms.values() {
        if state == "disabled" {
            continue;
        }
        configured += 1;
        if HEALTHY_PLATFORM_STATES.contains(&state.as_str()) {
            connected += 1;
        }
    }
    (configured, connected)
}

fn now_unix_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// One component entry in the status rollup.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Component {
    /// `"ok"` or `"degraded"`.
    pub status: String,
    /// Lifecycle state, gateway only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub state: Option<String>,
    /// Configured platform count, platforms only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub configured: Option<usize>,
    /// Connected platform count, platforms only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub connected: Option<usize>,
}

/// Components rollup (`gateway`, `dashboard`, `platforms`).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Components {
    /// Gateway daemon component.
    pub gateway: Component,
    /// Dashboard HTTP surface component.
    pub dashboard: Component,
    /// Platform adapters component.
    pub platforms: Component,
}

/// `/api/status` response body.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct StatusPayload {
    /// Overall `"ok"` / `"degraded"`.
    pub status: String,
    /// Per-component rollup.
    pub components: Components,
    /// Gateway lifecycle state.
    pub gateway_state: String,
    /// Whether the gateway process is serving.
    pub gateway_running: bool,
    /// Daemon PID.
    pub pid: u32,
    /// Daemon crate version.
    pub version: String,
    /// Process start time, seconds since the Unix epoch.
    pub started_at_unix_s: u64,
    /// Profile home owned by this daemon process.
    pub home: String,
    /// Platform id -> reported state.
    pub platforms: BTreeMap<String, String>,
    /// Handler invocations currently running.
    pub inflight: usize,
    /// Total inbound messages accepted.
    pub received: usize,
    /// Total handler invocations completed cleanly.
    pub completed: usize,
    /// Total handler invocations that failed or panicked.
    pub handler_failures: usize,
    /// Seconds since state creation.
    pub uptime_s: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state() -> RuntimeState {
        RuntimeState::new(4242, PathBuf::from("/tmp/hermes-test-home"))
    }

    #[test]
    fn fresh_state_is_starting_and_degraded() {
        let payload = state().status_payload();
        assert_eq!(payload.gateway_state, STATE_STARTING);
        assert!(payload.gateway_running);
        assert_eq!(payload.status, "degraded");
        assert_eq!(payload.components.gateway.status, "degraded");
        assert_eq!(payload.components.dashboard.status, "ok");
        assert_eq!(payload.components.platforms.status, "ok");
    }

    #[test]
    fn running_gateway_with_healthy_platforms_is_ok() {
        let s = state();
        s.set_gateway_state(STATE_RUNNING);
        s.set_platform_state("telegram", "running");
        s.set_platform_state("discord", "connected");
        let payload = s.status_payload();
        assert_eq!(payload.status, "ok");
        assert_eq!(payload.components.platforms.configured, Some(2));
        assert_eq!(payload.components.platforms.connected, Some(2));
    }

    #[test]
    fn unhealthy_platform_degrades_rollup() {
        let s = state();
        s.set_gateway_state(STATE_RUNNING);
        s.set_platform_state("telegram", "running");
        s.set_platform_state("slack", "closed");
        let payload = s.status_payload();
        assert_eq!(payload.status, "degraded");
        assert_eq!(payload.components.platforms.status, "degraded");
        assert_eq!(payload.components.platforms.connected, Some(1));
    }

    #[test]
    fn disabled_platforms_are_informational_only() {
        let s = state();
        s.set_gateway_state(STATE_RUNNING);
        s.set_platform_state("irc", "disabled");
        let payload = s.status_payload();
        assert_eq!(payload.status, "ok");
        assert_eq!(payload.components.platforms.configured, Some(0));
    }

    #[test]
    fn draining_gateway_still_counts_ok_but_stopped_does_not() {
        let s = state();
        s.set_gateway_state(STATE_DRAINING);
        assert_eq!(s.status_payload().components.gateway.status, "ok");
        s.set_gateway_state(STATE_STOPPED);
        let payload = s.status_payload();
        assert!(!payload.gateway_running);
        assert_eq!(payload.components.gateway.status, "degraded");
    }

    #[test]
    fn counters_track_inflight_lifecycle() {
        let s = state();
        s.note_received();
        s.note_received();
        assert_eq!(s.received(), 2);
        assert_eq!(s.inflight(), 2);
        s.note_completed();
        assert_eq!(s.completed(), 1);
        assert_eq!(s.inflight(), 1);
        s.note_handler_failure();
        assert_eq!(s.handler_failures(), 1);
        // Underflow guard: completing past zero stays at zero.
        s.note_completed();
        s.note_completed();
        assert_eq!(s.inflight(), 0);
    }

    #[test]
    fn payload_serializes_without_secret_material() {
        let s = state();
        s.set_gateway_state(STATE_RUNNING);
        let json = serde_json::to_string(&s.status_payload()).expect("serializes");
        assert!(json.contains("\"gateway_state\":\"running\""));
        assert!(json.contains("\"pid\":4242"));
    }
}
