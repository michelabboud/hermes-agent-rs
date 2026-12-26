//! Shared runtime state behind the HTTP status surfaces.
//!
//! One `Arc<RuntimeState>` is shared by the supervisor loop and both
//! axum routers. It is deliberately DB-free: the daemon never opens
//! any component database (hard constraint 1); persistence, when the
//! integrator wires a real inbound handler, goes through the
//! `hermes-contracts` `SessionPort` trait behind that handler.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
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

/// Environment variable holding the optional desktop operator bearer
/// token (at least 32 random bytes encoded as base64url).
pub const DESKTOP_OPERATOR_TOKEN_ENV: &str = "HERMES_DESKTOP_OPERATOR_TOKEN";
/// Environment variable holding the optional 32-byte shared HMAC key
/// for minting internal desktop bridge tickets (64 ASCII hex digits).
pub const DESKTOP_BRIDGE_KEY_ENV: &str = "HERMES_DESKTOP_BRIDGE_KEY";

/// Validated desktop operator bearer token and internal bridge HMAC
/// key loaded from the daemon environment (or injected by tests).
/// Neither secret is ever formatted in `Debug`, HTML, cookies, status,
/// or logs.
#[derive(Clone, Default)]
pub struct DesktopCredentials {
    operator_token: Option<String>,
    bridge_key: Option<Vec<u8>>,
}

impl std::fmt::Debug for DesktopCredentials {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DesktopCredentials")
            .field("operator_token_set", &self.operator_token.is_some())
            .field("bridge_key_set", &self.bridge_key.is_some())
            .finish()
    }
}

impl DesktopCredentials {
    /// Validate optional operator bearer token (base64url, >= 32
    /// decoded bytes) and optional bridge HMAC key (64 ASCII hex
    /// digits = 32 bytes). Rejects malformed values and rejects an
    /// operator token matching the bridge key (either raw hex string
    /// case-insensitively or decoded bytes).
    pub fn parse(
        operator_token: Option<&str>,
        bridge_key_hex: Option<&str>,
    ) -> Result<Self, &'static str> {
        let (operator_token, token_bytes) = match operator_token {
            Some(raw) => {
                let decoded = decode_desktop_operator_token(raw)?;
                (Some(raw.to_owned()), Some(decoded))
            }
            None => (None, None),
        };
        let bridge_key = match bridge_key_hex {
            Some(raw) => Some(parse_desktop_bridge_key_hex(raw)?),
            None => None,
        };
        if let (Some(tok_raw), Some(tok_bytes), Some(key_bytes)) = (
            operator_token.as_deref(),
            token_bytes.as_deref(),
            bridge_key.as_deref(),
        ) {
            if bytes_eq(tok_bytes, key_bytes) {
                return Err(
                    "HERMES_DESKTOP_OPERATOR_TOKEN must differ from HERMES_DESKTOP_BRIDGE_KEY",
                );
            }
            let key_hex_lower = hex_encode_lower(key_bytes);
            let tok_lower = tok_raw.to_ascii_lowercase();
            if token_eq(&tok_lower, &key_hex_lower) {
                return Err(
                    "HERMES_DESKTOP_OPERATOR_TOKEN must differ from HERMES_DESKTOP_BRIDGE_KEY",
                );
            }
        }
        Ok(Self {
            operator_token,
            bridge_key,
        })
    }

    /// Read and validate [`DESKTOP_OPERATOR_TOKEN_ENV`] and
    /// [`DESKTOP_BRIDGE_KEY_ENV`] from the process environment.
    /// Absent variables yield `None`; any present malformed value
    /// (including empty or non-UTF-8) returns a static error that
    /// never echoes the secret.
    pub fn from_env() -> Result<Self, &'static str> {
        let op_raw = match std::env::var_os(DESKTOP_OPERATOR_TOKEN_ENV) {
            Some(raw) => Some(
                raw.into_string()
                    .map_err(|_| "HERMES_DESKTOP_OPERATOR_TOKEN must be valid UTF-8")?,
            ),
            None => None,
        };
        let key_raw = match std::env::var_os(DESKTOP_BRIDGE_KEY_ENV) {
            Some(raw) => Some(
                raw.into_string()
                    .map_err(|_| "HERMES_DESKTOP_BRIDGE_KEY must be valid UTF-8")?,
            ),
            None => None,
        };
        Self::parse(op_raw.as_deref(), key_raw.as_deref())
    }
}

/// Thread-safe daemon runtime state shared across tasks.
pub struct RuntimeState {
    pid: u32,
    home: PathBuf,
    started_at_unix_s: u64,
    /// Dashboard session token, persisted profile-scoped at
    /// `dashboard-token` under the daemon home (mode 0600) so a
    /// restart keeps authorizing the same browser/CLI clients; the
    /// dashboard listener injects it into the SPA bootstrap
    /// (`__HERMES_SESSION_TOKEN__`) exactly like Python's
    /// `_serve_index`, sets it as an HttpOnly `SameSite=Strict`
    /// cookie, and the HTTP layer requires it (cookie or bearer
    /// header) on every mutating `/api/*` route. When the token
    /// file cannot be read or written (unwritable home in tests),
    /// construction falls back to a fresh per-process token —
    /// still random, never empty or constant. Threat model note:
    /// any local process can fetch the loopback index page and
    /// read the embedded token, so the token stops cross-origin
    /// browser requests (DNS-rebinding/CSRF), not local processes;
    /// the Host-header check is the rebinding defense.
    dashboard_session_token: String,
    gateway_state: Mutex<String>,
    /// Flat platform -> state map for this daemon's own (default)
    /// profile; kept for compatibility with existing readers.
    platforms: Mutex<BTreeMap<String, String>>,
    /// Per-profile platform bindings: canonical home key -> the
    /// bare platform id -> reported state. The home key is an
    /// internal registry key only and is never serialized; every
    /// public surface keys platforms by bare id and counts across
    /// bindings. The daemon's own home is mirrored here as well
    /// (via `set_platform_state`), so this map is the single
    /// source for cross-binding counts.
    platforms_by_home: Mutex<BTreeMap<String, BTreeMap<String, String>>>,
    /// Homes this daemon explicitly serves (registered at boot /
    /// profile registration), keyed like `platforms_by_home`.
    /// Servedness must never be inferred from binding
    /// non-emptiness: a served profile with zero recorded
    /// bindings still reports the shared daemon PID.
    served_homes: Mutex<std::collections::HashSet<String>>,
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
    /// Per-profile cron delivery registries, keyed like
    /// `platforms_by_home` (canonical home). The dashboard trigger
    /// attaches only the registry stored for the job's own home;
    /// a profile with none stored stays unconfigured and never
    /// borrows another profile's registry.
    cron_deliveries: Mutex<BTreeMap<String, std::sync::Arc<hermes_cron::CronDeliveryRegistry>>>,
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
    /// Inbound events refused at admission (source mismatch, handler
    /// refusal, acceptance panic, backpressure or shutdown); each was
    /// settled negatively so the platform can redeliver it.
    rejected: AtomicUsize,
    /// The subset of `rejected` refused for work capacity alone.
    backpressured: AtomicUsize,
    /// Per-session in-flight turn registry: profile-home key ->
    /// session id -> live turn count. Session bulk-delete fences
    /// only sessions registered here (plus its DB activity
    /// predicate); the global `inflight` counter alone never
    /// fences a delete, so one running handler cannot block
    /// deletes in unrelated sessions or profiles.
    inflight_sessions: Mutex<BTreeMap<String, BTreeMap<String, usize>>>,
    /// Bounded nudge queue into the running production kanban driver
    /// (K26e), installed only when `serve_daemon` starts that driver.
    /// Absent in dashboard-only state and whenever unattended drivers
    /// were refused at startup; the driver closes its end at shutdown.
    kanban_nudges: Mutex<Option<tokio::sync::mpsc::Sender<crate::kanban_driver::DispatchNudge>>>,
    /// Dashboard login sessions. Off until startup installs the
    /// configured ledger explicitly.
    // Wired by D3+; exercised by tests until then.
    #[allow(dead_code)]
    dashboard_auth: crate::dashboard_auth::DashboardAuth,
    /// Optional desktop operator bearer token (separate from the
    /// dashboard session token; never embedded in HTML, cookies,
    /// status, or logs).
    desktop_operator_token: Option<String>,
    /// Optional 32-byte shared HMAC key used to mint single-use
    /// `X-Hermes-Desktop-Bridge` tickets for verified desktop upgrades.
    desktop_bridge_key: Option<Vec<u8>>,
}

impl RuntimeState {
    /// New state for `pid` owning profile `home`, in `starting`.
    /// Desktop credentials default to unset so tests remain hermetic;
    /// production boot uses [`Self::from_env`] or
    /// [`Self::with_desktop_credentials`].
    pub fn new(pid: u32, home: PathBuf) -> Self {
        let dashboard_session_token = load_or_create_dashboard_token(&home);
        Self {
            pid,
            home,
            started_at_unix_s: now_unix_s(),
            dashboard_session_token,
            gateway_state: Mutex::new(STATE_STARTING.to_owned()),
            platforms: Mutex::new(BTreeMap::new()),
            platforms_by_home: Mutex::new(BTreeMap::new()),
            served_homes: Mutex::new(std::collections::HashSet::new()),
            scheduler_active: AtomicBool::new(false),
            python_root: Mutex::new(None),
            cron_turn_port: Mutex::new(None),
            cron_deliveries: Mutex::new(BTreeMap::new()),
            env_snapshot: Mutex::new(std::sync::Arc::new(
                hermes_agent::turn_factory::ProcessEnvSnapshot::capture(),
            )),
            inflight: AtomicUsize::new(0),
            received: AtomicUsize::new(0),
            completed: AtomicUsize::new(0),
            handler_failures: AtomicUsize::new(0),
            rejected: AtomicUsize::new(0),
            backpressured: AtomicUsize::new(0),
            inflight_sessions: Mutex::new(BTreeMap::new()),
            kanban_nudges: Mutex::new(None),
            dashboard_auth: crate::dashboard_auth::DashboardAuth::disabled(),
            desktop_operator_token: None,
            desktop_bridge_key: None,
        }
    }

    /// Construct runtime state and load validated desktop credentials
    /// from [`DESKTOP_OPERATOR_TOKEN_ENV`] and
    /// [`DESKTOP_BRIDGE_KEY_ENV`].
    pub fn from_env(pid: u32, home: PathBuf) -> Result<Self, &'static str> {
        let creds = DesktopCredentials::from_env()?;
        Ok(Self::new(pid, home).with_desktop_credentials(creds))
    }

    /// Install validated desktop operator and bridge credentials.
    pub fn with_desktop_credentials(mut self, creds: DesktopCredentials) -> Self {
        self.desktop_operator_token = creds.operator_token;
        self.desktop_bridge_key = creds.bridge_key;
        self
    }

    /// Explicit startup installation of the configured dashboard
    /// session ledger, replacing the off state from [`Self::new`].
    // Wired by D3+; exercised by tests until then.
    #[allow(dead_code)]
    pub(crate) fn with_dashboard_auth(
        mut self,
        auth: crate::dashboard_auth::DashboardAuth,
    ) -> Self {
        self.dashboard_auth = auth;
        self
    }

    /// The dashboard session ledger.
    // Wired by D3+; exercised by tests until then.
    #[allow(dead_code)]
    pub(crate) fn dashboard_auth(&self) -> &crate::dashboard_auth::DashboardAuth {
        &self.dashboard_auth
    }

    /// Register the running kanban driver's nudge queue. Called by
    /// `serve::spawn_kanban_driver` once the production driver task
    /// is spawned, never when unattended drivers were refused.
    pub(crate) fn install_kanban_nudge_sender(
        &self,
        sender: tokio::sync::mpsc::Sender<crate::kanban_driver::DispatchNudge>,
    ) {
        *self
            .kanban_nudges
            .lock()
            .unwrap_or_else(|poison| poison.into_inner()) = Some(sender);
    }

    /// The running kanban driver's nudge queue, for the dashboard's
    /// dispatch route (K26d); `None` when no driver was started
    /// (dashboard-only state, unattended drivers refused, or not yet
    /// registered) or the driver has shut down and closed the queue.
    ///
    /// Caller contract (see `kanban_driver::dispatch_via_driver`,
    /// which implements it): `try_send` only, never a waiting send —
    /// a full queue is 409 `kanban dispatcher busy`; an absent or
    /// closed sender is 503 `kanban dispatcher unavailable`. Await
    /// the driver's actual answer for a real tick; a request canceled
    /// before the driver picks it up is skipped by the driver, and one
    /// canceled after pickup still runs to its booking.
    #[cfg_attr(
        not(test),
        allow(
            dead_code,
            reason = "the dashboard dispatch route (K26d) is its caller"
        )
    )]
    pub(crate) fn kanban_nudge_sender(
        &self,
    ) -> Option<tokio::sync::mpsc::Sender<crate::kanban_driver::DispatchNudge>> {
        self.kanban_nudges
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .as_ref()
            .filter(|sender| !sender.is_closed())
            .cloned()
    }

    /// Daemon PID.
    pub fn pid(&self) -> u32 {
        self.pid
    }

    /// Profile home.
    pub fn home(&self) -> &PathBuf {
        &self.home
    }

    /// Dashboard session token injected into the SPA bootstrap
    /// page and enforced by the dashboard HTTP layer on mutating
    /// `/api/*` routes.
    pub fn dashboard_session_token(&self) -> &str {
        &self.dashboard_session_token
    }

    /// Constant-time equality for token comparison at the HTTP
    /// boundary (lengths are not secret; bytes are compared
    /// without early exit).
    pub fn dashboard_token_matches(&self, candidate: &str) -> bool {
        token_eq(&self.dashboard_session_token, candidate)
    }

    /// Constant-time equality against the configured desktop operator
    /// bearer token; always `false` when unset.
    pub fn desktop_operator_token_matches(&self, candidate: &str) -> bool {
        self.desktop_operator_token
            .as_deref()
            .is_some_and(|expected| token_eq(expected, candidate))
    }

    /// Configured 32-byte shared HMAC key for internal desktop bridge
    /// tickets, or `None` when unset.
    pub fn desktop_bridge_key(&self) -> Option<&[u8]> {
        self.desktop_bridge_key.as_deref()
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
    /// `"connected"`, `"closed"`) for this daemon's own profile.
    pub fn set_platform_state(&self, platform: &str, state: &str) {
        self.platforms
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(platform.to_owned(), state.to_owned());
        self.set_home_platform_key(&inflight_home_key(&self.home), platform, state);
    }

    /// Record one adapter's reported state for the profile owning
    /// `home`. The binding is stored under an internal qualified
    /// key (canonical home + bare platform id); the home path
    /// never appears in any public key. For this daemon's own
    /// home the flat compatibility map is updated instead, so
    /// `set_platform_state` and `platforms()` keep their meaning.
    pub fn set_profile_platform(&self, home: &std::path::Path, platform: &str, state: &str) {
        if self.is_own_home(home) {
            self.set_platform_state(platform, state);
            return;
        }
        // Recording a binding happens only on this daemon's own
        // adapter lifecycle, so the home is served by definition.
        self.mark_served_profile(home);
        self.set_home_platform_key(&inflight_home_key(home), platform, state);
    }

    /// Record that this daemon serves the profile owning `home`
    /// (boot/profile registration), independent of any platform
    /// bindings recorded yet. The own home is always served.
    pub fn mark_served_profile(&self, home: &std::path::Path) {
        self.served_homes
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(inflight_home_key(home));
    }

    /// Whether this daemon serves the profile owning `home`:
    /// its own home, an explicitly registered served home, never
    /// inferred from platform bindings.
    pub fn is_served_profile(&self, home: &std::path::Path) -> bool {
        self.is_own_home(home)
            || self
                .served_homes
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .contains(&inflight_home_key(home))
    }

    fn set_home_platform_key(&self, home_key: &str, platform: &str, state: &str) {
        self.platforms_by_home
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .entry(home_key.to_owned())
            .or_default()
            .insert(platform.to_owned(), state.to_owned());
    }

    /// Whether `home` is this daemon's own profile home (canonical
    /// comparison, so `..` and symlink spellings agree).
    fn is_own_home(&self, home: &std::path::Path) -> bool {
        inflight_home_key(home) == inflight_home_key(&self.home)
    }

    /// Platform states recorded for the single profile owning
    /// `home`, keyed by bare platform id. A profile with no
    /// recorded bindings reads empty: it never borrows another
    /// profile's runtime state.
    pub fn profile_platforms(&self, home: &std::path::Path) -> BTreeMap<String, String> {
        if self.is_own_home(home) {
            return self.platforms();
        }
        self.platforms_by_home
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(&inflight_home_key(home))
            .cloned()
            .unwrap_or_default()
    }

    /// (configured, connected) counts across every profile binding
    /// this daemon serves. `"disabled"` bindings count as neither
    /// (see [`platform_counts`]); a configured adapter counts as
    /// connected only once its recorded state is healthy (set
    /// after the adapter actually started).
    pub fn all_platform_counts(&self) -> (usize, usize) {
        let by_home = self
            .platforms_by_home
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut configured = 0;
        let mut connected = 0;
        for per_home in by_home.values() {
            for state in per_home.values() {
                if state == "disabled" {
                    continue;
                }
                configured += 1;
                if HEALTHY_PLATFORM_STATES.contains(&state.as_str()) {
                    connected += 1;
                }
            }
        }
        (configured, connected)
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

    /// Store the cron delivery registry for the profile owning
    /// `home`, under its canonical home key. Boot supplies the
    /// same Arc the ticker uses for that profile.
    pub fn set_deliveries(
        &self,
        home: &std::path::Path,
        registry: std::sync::Arc<hermes_cron::CronDeliveryRegistry>,
    ) {
        self.cron_deliveries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(inflight_home_key(home), registry);
    }

    /// The cron delivery registry stored for the profile owning
    /// `home`, when one was set. A profile with no stored
    /// registry reads `None`; it never borrows another profile's.
    pub fn deliveries(
        &self,
        home: &std::path::Path,
    ) -> Option<std::sync::Arc<hermes_cron::CronDeliveryRegistry>> {
        self.cron_deliveries
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(&inflight_home_key(home))
            .cloned()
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
        self.release_inflight();
    }

    /// Count one event refused at admission (in-flight -1, never a
    /// completion): it was settled negatively and may be redelivered.
    pub fn note_rejected(&self) {
        self.rejected.fetch_add(1, Ordering::SeqCst);
        self.release_inflight();
    }

    /// Count one event refused because work capacity was full: a
    /// retryable rejection (also counted by [`Self::rejected`]).
    pub fn note_backpressure(&self) {
        self.backpressured.fetch_add(1, Ordering::SeqCst);
        self.note_rejected();
    }

    /// Saturating in-flight decrement shared by every terminal outcome.
    fn release_inflight(&self) {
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

    /// Total events refused at admission, backpressure included.
    pub fn rejected(&self) -> usize {
        self.rejected.load(Ordering::SeqCst)
    }

    /// Total events refused for work capacity (retryable).
    pub fn backpressured(&self) -> usize {
        self.backpressured.load(Ordering::SeqCst)
    }

    /// Register one in-flight turn for (`home`, `session_id`).
    /// Counts nest: two concurrent turns on one session need two
    /// unregistrations. Empty session ids are ignored (no turn can
    /// be fenced by an id bulk-delete can never carry).
    pub fn register_inflight_session(&self, home: &std::path::Path, session_id: &str) {
        if session_id.is_empty() {
            return;
        }
        self.register_inflight_session_key(&inflight_home_key(home), session_id);
    }

    /// Drop one in-flight turn registration for (`home`,
    /// `session_id`). Unregistering a session that was never
    /// registered is a no-op.
    pub fn unregister_inflight_session(&self, home: &std::path::Path, session_id: &str) {
        if session_id.is_empty() {
            return;
        }
        self.unregister_inflight_session_key(&inflight_home_key(home), session_id);
    }

    fn register_inflight_session_key(&self, home_key: &str, session_id: &str) {
        let mut sessions = self
            .inflight_sessions
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *sessions
            .entry(home_key.to_owned())
            .or_default()
            .entry(session_id.to_owned())
            .or_insert(0) += 1;
    }

    fn unregister_inflight_session_key(&self, home_key: &str, session_id: &str) {
        let mut sessions = self
            .inflight_sessions
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(per_home) = sessions.get_mut(home_key) {
            if let Some(count) = per_home.get_mut(session_id) {
                *count = count.saturating_sub(1);
                if *count == 0 {
                    per_home.remove(session_id);
                }
            }
            if per_home.is_empty() {
                sessions.remove(home_key);
            }
        }
    }

    /// Whether (`home`, `session_id`) has a registered in-flight turn.
    pub fn has_inflight_session(&self, home: &std::path::Path, session_id: &str) -> bool {
        let sessions = self
            .inflight_sessions
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        sessions
            .get(&inflight_home_key(home))
            .is_some_and(|per_home| per_home.contains_key(session_id))
    }

    /// Session ids with a registered in-flight turn under `home`.
    pub fn inflight_session_ids_for(&self, home: &std::path::Path) -> BTreeSet<String> {
        let sessions = self
            .inflight_sessions
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        sessions
            .get(&inflight_home_key(home))
            .map(|per_home| per_home.keys().cloned().collect())
            .unwrap_or_default()
    }

    /// Exclude registry changes while deciding and committing a deletion.
    /// Call only after acquiring the database write transaction. Registration
    /// never performs database work while holding this mutex.
    pub(crate) fn with_inflight_sessions_for<T>(
        &self,
        home: &std::path::Path,
        f: impl FnOnce(&dyn Fn(&str) -> bool) -> T,
    ) -> T {
        let home_key = inflight_home_key(home);
        let sessions = self
            .inflight_sessions
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let per_home = sessions.get(&home_key);
        f(&|id| per_home.is_some_and(|entries| entries.contains_key(id)))
    }

    /// RAII in-flight turn registration: the returned guard
    /// unregisters on drop (including task cancellation), unlike a
    /// manual register/unregister pair. Prefer this at turn sites.
    pub fn track_inflight_session(
        self: &Arc<Self>,
        home: &std::path::Path,
        session_id: &str,
    ) -> InflightSessionGuard {
        let home_key = inflight_home_key(home);
        if !session_id.is_empty() {
            self.register_inflight_session_key(&home_key, session_id);
        }
        InflightSessionGuard {
            state: Arc::clone(self),
            home_key,
            session_id: session_id.to_owned(),
        }
    }

    /// Whole seconds since this state was created.
    pub fn uptime_s(&self) -> u64 {
        now_unix_s().saturating_sub(self.started_at_unix_s)
    }

    /// What a chat of the profile owning `home` may be told about this
    /// daemon. Unlike [`Self::status_payload`] it names no path and no
    /// process id, and its platforms are this profile's alone.
    pub fn profile_view(&self, home: &std::path::Path) -> ProfileView {
        let platforms = self.profile_platforms(home);
        let (configured, connected) = platform_counts(&platforms);
        ProfileView {
            version: hermes_update::selfupdate::workspace_version(),
            gateway_state: self.gateway_state(),
            uptime_s: self.uptime_s(),
            platforms,
            configured,
            connected,
        }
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
        // Public rollup counts span every served profile binding;
        // the `platforms` field keeps the flat default-profile map
        // for compatibility (bare platform ids only).
        let (configured, connected) = self.all_platform_counts();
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
            version: hermes_update::selfupdate::workspace_version(),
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

/// RAII registration for one in-flight turn bound to a session
/// (see [`RuntimeState::track_inflight_session`]). Drop
/// unregisters, including when the owning task is cancelled.
pub struct InflightSessionGuard {
    state: Arc<RuntimeState>,
    home_key: String,
    session_id: String,
}

impl Drop for InflightSessionGuard {
    fn drop(&mut self) {
        if !self.session_id.is_empty() {
            self.state
                .unregister_inflight_session_key(&self.home_key, &self.session_id);
        }
    }
}

/// Registry key for a profile home: canonical form when the home
/// exists (so registration and fence lookups agree across `..`,
/// symlink and `/tmp` spellings), lexical form otherwise.
fn inflight_home_key(home: &std::path::Path) -> String {
    match home.canonicalize() {
        Ok(canonical) => canonical.display().to_string(),
        Err(_) => home.display().to_string(),
    }
}

/// Token file name under the profile home (next to `gateway.pid`).
pub const DASHBOARD_TOKEN_FILENAME: &str = "dashboard-token";

/// Load the persisted dashboard token from `<home>/dashboard-token`,
/// or generate and persist a new one there (mode 0600 on Unix).
/// Any IO failure (missing/unwritable home, racing writers) falls
/// back to a generated per-process token so construction never
/// panics and the token is never empty or constant; callers that
/// need persistence get it whenever the home is writable (the
/// production daemon home always is, under the PID lock).
fn load_or_create_dashboard_token(home: &std::path::Path) -> String {
    let path = home.join(DASHBOARD_TOKEN_FILENAME);
    if let Ok(existing) = std::fs::read_to_string(&path) {
        let existing = existing.trim();
        if !existing.is_empty() && !existing.chars().any(char::is_whitespace) {
            // Tighten a pre-existing looser file too (best
            // effort; failing to chmod never blocks the load).
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt as _;
                let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600));
            }
            return existing.to_owned();
        }
    }
    let token = generate_dashboard_token();
    persist_dashboard_token(&path, &token);
    token
}

/// Best-effort 0600 write of the dashboard token. Failures are
/// silent by design: the caller keeps the generated in-memory
/// token, which still authorizes this process correctly.
fn persist_dashboard_token(path: &std::path::Path, token: &str) {
    use std::io::Write as _;
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.mode(0o600);
    }
    let Ok(mut file) = options.open(path) else {
        return;
    };
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        // Tighten a pre-existing looser file too (create-mode only
        // applies on creation).
        let _ = file.set_permissions(std::fs::Permissions::from_mode(0o600));
    }
    let _ = file.write_all(token.as_bytes());
    let _ = file.write_all(b"\n");
}

/// Constant-time byte-slice equality (no early exit on mismatch).
pub(crate) fn bytes_eq(expected: &[u8], candidate: &[u8]) -> bool {
    // Full-length fold: narrowing the length XOR to one byte
    // would let length differences that are multiples of 256
    // cancel out of the comparison.
    let mut diff: usize = expected.len() ^ candidate.len();
    for i in 0..expected.len().max(candidate.len()) {
        let x = expected.get(i).copied().unwrap_or(0);
        let y = candidate.get(i).copied().unwrap_or(0);
        diff |= usize::from(x ^ y);
    }
    diff == 0
}

/// Constant-time string equality (no early exit on byte mismatch).
pub(crate) fn token_eq(expected: &str, candidate: &str) -> bool {
    bytes_eq(expected.as_bytes(), candidate.as_bytes())
}

/// Validate a desktop operator token as base64url (unpadded or
/// canonically padded) decoding to at least 32 bytes. Rejects empty,
/// whitespace-containing, non-base64url, and short values with static
/// errors that never echo the input.
pub fn parse_desktop_operator_token(raw: &str) -> Result<String, &'static str> {
    let _ = decode_desktop_operator_token(raw)?;
    Ok(raw.to_owned())
}

fn decode_desktop_operator_token(raw: &str) -> Result<Vec<u8>, &'static str> {
    use base64::Engine as _;
    if raw.is_empty() {
        return Err("HERMES_DESKTOP_OPERATOR_TOKEN must not be empty");
    }
    if raw.chars().any(char::is_whitespace) {
        return Err("HERMES_DESKTOP_OPERATOR_TOKEN must not contain whitespace");
    }
    if !raw
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'='))
    {
        return Err("HERMES_DESKTOP_OPERATOR_TOKEN must be valid base64url");
    }
    let decoded = if raw.contains('=') {
        base64::engine::general_purpose::URL_SAFE.decode(raw)
    } else {
        base64::engine::general_purpose::URL_SAFE_NO_PAD.decode(raw)
    }
    .map_err(|_| "HERMES_DESKTOP_OPERATOR_TOKEN must be valid base64url")?;
    if decoded.len() < 32 {
        return Err("HERMES_DESKTOP_OPERATOR_TOKEN must decode to at least 32 bytes");
    }
    Ok(decoded)
}

/// Decode a desktop bridge HMAC key from exactly 64 ASCII hex digits
/// (32 bytes). Error strings are static and never echo the input.
pub fn parse_desktop_bridge_key_hex(raw: &str) -> Result<Vec<u8>, &'static str> {
    let bytes = raw.as_bytes();
    if bytes.len() != 64 {
        return Err("HERMES_DESKTOP_BRIDGE_KEY must be exactly 64 hex digits");
    }
    let mut out = Vec::with_capacity(32);
    for pair in bytes.as_chunks::<2>().0 {
        let hi = hex_nibble(pair[0])
            .ok_or("HERMES_DESKTOP_BRIDGE_KEY must contain only ASCII hex digits")?;
        let lo = hex_nibble(pair[1])
            .ok_or("HERMES_DESKTOP_BRIDGE_KEY must contain only ASCII hex digits")?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

fn hex_encode_lower(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Per-process fallback dashboard token: 32 bytes from `/dev/urandom`,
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

/// One profile's share of the daemon's state, safe to show in its chats
/// (see [`RuntimeState::profile_view`]).
#[derive(Debug, Clone, PartialEq)]
pub struct ProfileView {
    /// Release version.
    pub version: String,
    /// Gateway lifecycle state.
    pub gateway_state: String,
    /// Seconds since state creation.
    pub uptime_s: u64,
    /// The profile's platforms: id -> reported state.
    pub platforms: BTreeMap<String, String>,
    /// Its platforms that are not disabled.
    pub configured: usize,
    /// Those of them that are healthy.
    pub connected: usize,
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
    /// Release version.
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
    fn dashboard_auth_installs_explicitly_over_off() {
        use crate::dashboard_auth::{Channel, DashboardAuth};

        let off = state();
        assert!(
            off.dashboard_auth()
                .verify("anything", Channel::Browser)
                .is_none(),
            "off ledger verifies nothing"
        );
        let installed = state().with_dashboard_auth(DashboardAuth::disabled());
        assert!(
            installed
                .dashboard_auth()
                .verify("anything", Channel::Browser)
                .is_none()
        );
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
    fn status_profiles() {
        let dir = tempfile::tempdir().expect("tempdir");
        let work = dir.path().join("profiles").join("work");
        std::fs::create_dir_all(&work).expect("work home");
        let s = RuntimeState::new(4242, dir.path().to_path_buf());
        s.set_gateway_state(STATE_RUNNING);
        s.set_platform_state("telegram", "running");
        s.set_profile_platform(&work, "telegram", "closed");

        // Each profile reads back only its own binding.
        assert_eq!(
            s.profile_platforms(dir.path()),
            BTreeMap::from([("telegram".to_owned(), "running".to_owned())])
        );
        assert_eq!(
            s.profile_platforms(&work),
            BTreeMap::from([("telegram".to_owned(), "closed".to_owned())])
        );
        // An untouched profile never borrows another profile's state.
        let other = dir.path().join("profiles").join("other");
        assert!(s.profile_platforms(&other).is_empty());

        // Rollup counts across bindings: configured 2, connected 1.
        let payload = s.status_payload();
        assert_eq!(payload.components.platforms.configured, Some(2));
        assert_eq!(payload.components.platforms.connected, Some(1));
        assert_eq!(payload.components.platforms.status, "degraded");
        assert_eq!(payload.status, "degraded");

        // The flat compatibility map holds only the default binding,
        // keyed by the bare platform id (no home path in any key).
        assert_eq!(
            payload.platforms,
            BTreeMap::from([("telegram".to_owned(), "running".to_owned())])
        );
        for key in payload.platforms.keys() {
            assert!(!key.contains('/'), "platform key is a bare id: {key}");
            assert!(
                !key.contains(&dir.path().display().to_string()),
                "platform key leaks a home path: {key}"
            );
        }

        // Disabled counts as neither configured nor connected, in
        // any profile.
        s.set_profile_platform(&work, "irc", "disabled");
        let payload = s.status_payload();
        assert_eq!(payload.components.platforms.configured, Some(2));
        assert_eq!(payload.components.platforms.connected, Some(1));

        // What a chat is shown covers its own profile only.
        let view = s.profile_view(&work);
        assert_eq!((view.configured, view.connected), (1, 0));
        assert_eq!(view.platforms, s.profile_platforms(&work));
        assert_eq!(view.version, payload.version);
        assert!(!format!("{view:?}").contains(&dir.path().display().to_string()));

        // A failed boot row (closed) stays a configured row; it is
        // never converted to disabled.
        s.set_profile_platform(&work, "slack", "closed");
        assert_eq!(s.profile_platforms(&work)["slack"], "closed");
        let payload = s.status_payload();
        assert_eq!(payload.components.platforms.configured, Some(3));
        assert_eq!(payload.components.platforms.connected, Some(1));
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
    fn rejected_admissions_release_inflight_without_completing() {
        let s = state();
        s.note_received();
        s.note_received();
        s.note_received();
        s.note_rejected();
        assert_eq!(s.rejected(), 1);
        assert_eq!(s.inflight(), 2);
        assert_eq!(s.completed(), 0, "a rejection is not a completion");
        s.note_backpressure();
        assert_eq!(s.backpressured(), 1);
        assert_eq!(s.rejected(), 2, "backpressure is a retryable rejection");
        assert_eq!(s.inflight(), 1);
        s.note_completed();
        // Underflow guard: rejecting past zero stays at zero.
        s.note_rejected();
        assert_eq!(s.inflight(), 0);
        assert_eq!(s.received(), 3);
    }

    #[test]
    fn payload_serializes_without_secret_material() {
        let s = state();
        s.set_gateway_state(STATE_RUNNING);
        let json = serde_json::to_string(&s.status_payload()).expect("serializes");
        assert!(json.contains("\"gateway_state\":\"running\""));
        assert!(json.contains("\"pid\":4242"));
    }

    #[test]
    fn dashboard_token_persists_profile_scoped_and_reloads() {
        let dir = tempfile::tempdir().expect("tempdir");
        let first = RuntimeState::new(1, dir.path().to_path_buf());
        let token = first.dashboard_session_token().to_owned();
        assert!(!token.is_empty());
        let path = dir.path().join(DASHBOARD_TOKEN_FILENAME);
        let on_disk = std::fs::read_to_string(&path).expect("token persisted");
        assert_eq!(on_disk.trim(), token);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = std::fs::metadata(&path)
                .expect("metadata")
                .permissions()
                .mode();
            assert_eq!(mode & 0o777, 0o600, "token file is owner-only");
        }
        // A second state over the same home loads the same token.
        let second = RuntimeState::new(2, dir.path().to_path_buf());
        assert_eq!(second.dashboard_session_token(), token);
        assert!(second.dashboard_token_matches(&token));
        assert!(!second.dashboard_token_matches("wrong-token"));
        assert!(!second.dashboard_token_matches(""));
        assert!(token_eq("abc", "abc"));
        assert!(!token_eq("abc", "abd"));
        assert!(!token_eq("abc", "abcd"));
    }

    #[test]
    fn inflight_session_registry_is_per_home_and_session() {
        let dir_a = tempfile::tempdir().expect("tempdir a");
        let dir_b = tempfile::tempdir().expect("tempdir b");
        let s = RuntimeState::new(1, dir_a.path().to_path_buf());
        s.register_inflight_session(dir_a.path(), "sess-1");
        assert!(s.has_inflight_session(dir_a.path(), "sess-1"));
        assert!(!s.has_inflight_session(dir_a.path(), "sess-2"));
        assert!(
            !s.has_inflight_session(dir_b.path(), "sess-1"),
            "same session id in another profile is unaffected"
        );
        assert_eq!(
            s.inflight_session_ids_for(dir_a.path()),
            BTreeSet::from(["sess-1".to_owned()])
        );
        // Counts nest: one unregister of two registrations still fences.
        s.register_inflight_session(dir_a.path(), "sess-1");
        s.unregister_inflight_session(dir_a.path(), "sess-1");
        assert!(s.has_inflight_session(dir_a.path(), "sess-1"));
        s.unregister_inflight_session(dir_a.path(), "sess-1");
        assert!(!s.has_inflight_session(dir_a.path(), "sess-1"));
        // Unregistering a never-registered session is a no-op, and an
        // empty id registers nothing.
        s.unregister_inflight_session(dir_a.path(), "never-registered");
        s.register_inflight_session(dir_a.path(), "");
        assert_eq!(s.inflight_session_ids_for(dir_a.path()), BTreeSet::new());
    }

    #[test]
    fn inflight_session_guard_unregisters_on_drop() {
        let dir = tempfile::tempdir().expect("tempdir");
        let s = Arc::new(RuntimeState::new(1, dir.path().to_path_buf()));
        {
            let _guard = s.track_inflight_session(dir.path(), "sess-9");
            assert!(s.has_inflight_session(dir.path(), "sess-9"));
        }
        assert!(!s.has_inflight_session(dir.path(), "sess-9"));
    }

    #[test]
    fn dashboard_token_falls_back_when_home_unwritable() {
        // Home under a regular file: token persistence fails, the
        // generated per-process token still works and never panics.
        let dir = tempfile::tempdir().expect("tempdir");
        let blocker = dir.path().join("blocker");
        std::fs::write(&blocker, b"x").expect("blocker file");
        let home = blocker.join("home");
        let s = RuntimeState::new(1, home);
        assert_eq!(s.dashboard_session_token().len(), 64);
        assert!(s.dashboard_token_matches(s.dashboard_session_token()));
    }

    #[test]
    fn desktop_credentials_reject_malformed_and_equal_values() {
        use base64::Engine as _;

        let absent = DesktopCredentials::parse(None, None).expect("absent allowed");
        let s = state().with_desktop_credentials(absent);
        assert!(!s.desktop_operator_token_matches(""));
        assert!(s.desktop_bridge_key().is_none());

        let op_unpadded = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0x55u8; 32]);
        let op_padded = base64::engine::general_purpose::URL_SAFE.encode([0x55u8; 32]);
        let key_hex = "42".repeat(32);
        let key_hex_upper = "4A".repeat(32);
        assert_eq!(
            parse_desktop_operator_token(&op_unpadded),
            Ok(op_unpadded.clone())
        );
        assert_eq!(
            parse_desktop_operator_token(&op_padded),
            Ok(op_padded.clone())
        );

        let creds = DesktopCredentials::parse(Some(&op_unpadded), Some(&key_hex)).expect("valid");
        let debug = format!("{creds:?}");
        assert!(!debug.contains(&op_unpadded));
        assert!(!debug.contains(&key_hex));
        let s = state().with_desktop_credentials(creds);
        assert!(s.desktop_operator_token_matches(&op_unpadded));
        assert!(!s.desktop_operator_token_matches(&op_padded));
        assert!(!s.desktop_operator_token_matches(&key_hex));
        assert_eq!(s.desktop_bridge_key(), Some([0x42u8; 32].as_slice()));

        // Short, empty, whitespace, and non-base64url tokens fail without echoing input.
        let short_tok = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0x11u8; 31]);
        let padded_tok = format!(" {op_unpadded}");
        let bad_char_tok = format!("{}+", &op_unpadded[..42]);
        for bad in [
            "",
            short_tok.as_str(),
            padded_tok.as_str(),
            bad_char_tok.as_str(),
            "a=b=c",
        ] {
            let err = DesktopCredentials::parse(Some(bad), None).expect_err("bad token rejected");
            if !bad.is_empty() {
                assert!(!err.contains(bad), "error must not echo token: {err}");
            }
        }

        // Malformed bridge keys fail without echoing input.
        let bad_hex = "zz".repeat(32);
        let short_hex = "42".repeat(31);
        for bad_key in ["", "abcd", bad_hex.as_str(), short_hex.as_str()] {
            let err = DesktopCredentials::parse(None, Some(bad_key)).expect_err("bad key rejected");
            if !bad_key.is_empty() {
                assert!(!err.contains(bad_key), "error must not echo key: {err}");
            }
        }

        // Operator token equal to bridge key (decoded bytes or raw hex) is rejected.
        let same_bytes_tok = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0x42u8; 32]);
        assert!(DesktopCredentials::parse(Some(&same_bytes_tok), Some(&key_hex)).is_err());
        assert!(DesktopCredentials::parse(Some(&key_hex), Some(&key_hex)).is_err());
        assert!(
            DesktopCredentials::parse(
                Some(&key_hex_upper.to_ascii_lowercase()),
                Some(&key_hex_upper)
            )
            .is_err()
        );
    }
}
