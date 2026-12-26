//! Desktop turn adapters for the TUI gateway (plan `10-desktop`, D07b).
//!
//! The gateway hands an authenticated desktop window's turn a
//! [`DesktopTurnIo`]: its only route to the window that owns the
//! session. This module adapts that route to the agent:
//!
//! - [`GatewayApprovalPrompt`] asks the owning window to approve a
//!   screen action (`approval` renderer request) and fails closed:
//!   a decline, an unknown or unoffered choice, a timeout, a
//!   disconnect or a superseded turn are all a denial.
//! - [`GatewayTurnObserver`] publishes the turn's real text fragments
//!   and tool start/completion events, never tool arguments, typed
//!   text or screenshot bodies.
//! - [`DesktopHosts`] keeps one host per profile/seat/session across
//!   turns (screen grants live there) and expires it when the window
//!   disconnects, is replaced, or the session closes.
//! - [`GatewayDesktopRunner`] runs the desktop turn on the gateway's
//!   long-lived runtime through `turn_factory::run_desktop_turn`.
//!
//! Seats: only an explicitly enabled native seat in this process's
//! local graphical session is verified. A managed Bot Desktop seat
//! (any sandboxed terminal backend) is withheld: this process cannot
//! verify its lease epoch and display placement, and the host display
//! is never used in its place.

use hermes_agent::turn_factory::{DesktopTurn, DesktopTurnSetup, ProfileSecrets};
use hermes_security::{ApprovalChoice, ApprovalDecision, ApprovalPrompt, ApprovalRequest};
use hermes_tools::HermesToolRegistry;
use hermes_tui_gateway::state::DesktopTurnIo;
use serde_json::{Map, Value, json};
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

/// How long a screen action waits for the window's confirmation.
/// Capped here independently of the terminal approval timeout: a
/// profile's generic approval setting never lengthens a screen ask.
pub const DESKTOP_APPROVAL_TIMEOUT: Duration = Duration::from_secs(60);

/// Choices offered on a desktop approval card. `always` is never
/// offered: a permanent screen grant across users or seats is
/// refused (`allow_permanent: false`).
const APPROVAL_CHOICES: [&str; 3] = ["once", "session", "deny"];

/// Cap, in characters, on the command and description shown on a
/// desktop approval card.
pub const APPROVAL_TEXT_MAX_CHARS: usize = 2_000;

/// Cap, in characters, on a published tool completion summary.
const TOOL_SUMMARY_MAX_CHARS: usize = 400;

/// Tools whose results are screen captures or whose arguments carry
/// typed text: their completion events never carry a summary.
const SCREEN_TOOLS: &[&str] = &["computer_use"];

/// Base64 runs at least this long in a tool preview are treated as
/// binary bodies (screenshots, files) and replaced.
const BINARY_RUN_MIN_CHARS: usize = 256;

/// Seat id of the local graphical session.
pub const NATIVE_SEAT_ID: &str = "native";
/// Lease epoch of the native seat. The local screen has no lease
/// protocol (its human approves every action on it), so its epoch
/// never changes.
pub const NATIVE_SEAT_EPOCH: u64 = 0;

fn cap_chars(text: &str, max: usize) -> String {
    text.chars().take(max).collect()
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// The bound a desktop approval waits, never above
/// [`DESKTOP_APPROVAL_TIMEOUT`].
pub fn capped_timeout(requested: Duration) -> Duration {
    requested.min(DESKTOP_APPROVAL_TIMEOUT)
}

/// The `approval` renderer request for one approval: the redacted
/// command, the reasons as the description, the smart-denied flag,
/// the request id and the offered choices. The trusted `session_id`
/// is added by the gateway, never by this payload.
pub fn approval_payload(request: &ApprovalRequest, request_id: &str) -> Value {
    json!({
        "command": cap_chars(&request.command, APPROVAL_TEXT_MAX_CHARS),
        "description": cap_chars(&request.reasons.join("; "), APPROVAL_TEXT_MAX_CHARS),
        "smart_denied": request.smart_denied,
        "request_id": request_id,
        "allow_permanent": false,
        "choices": APPROVAL_CHOICES,
    })
}

/// The window's answer as a choice. Only the offered words grant;
/// a smart-denied request is one-shot, so `session` narrows to
/// `once`. `deny` carries its optional reason, trimmed and capped.
/// Every other field (typed values included) is ignored, and every
/// other shape is a plain denial.
pub fn parse_approval_answer(result: &Value, smart_denied: bool) -> ApprovalChoice {
    let Some(answer) = result.as_object() else {
        return ApprovalChoice::Deny(None);
    };
    match answer.get("choice").and_then(Value::as_str) {
        Some("once") => ApprovalChoice::Once,
        Some("session") if smart_denied => ApprovalChoice::Once,
        Some("session") => ApprovalChoice::Session,
        Some("deny") => ApprovalChoice::Deny(hermes_security::normalize_deny_reason(
            answer
                .get("reason")
                .and_then(Value::as_str)
                .map(str::to_owned),
        )),
        _ => ApprovalChoice::Deny(None),
    }
}

/// [`ApprovalPrompt`] answered by the desktop window that owns the
/// turn's session, through its `approval` renderer request.
pub struct GatewayApprovalPrompt {
    io: DesktopTurnIo,
    timeout: Duration,
    next_request: AtomicU64,
}

impl GatewayApprovalPrompt {
    pub fn new(io: DesktopTurnIo) -> Self {
        Self::with_timeout(io, DESKTOP_APPROVAL_TIMEOUT)
    }

    /// Prompt waiting at most `timeout`, capped at
    /// [`DESKTOP_APPROVAL_TIMEOUT`].
    pub fn with_timeout(io: DesktopTurnIo, timeout: Duration) -> Self {
        Self {
            io,
            timeout: capped_timeout(timeout),
            next_request: AtomicU64::new(0),
        }
    }
}

#[async_trait::async_trait]
impl ApprovalPrompt for GatewayApprovalPrompt {
    fn is_interactive(&self) -> bool {
        true
    }

    async fn ask(&self, request: &ApprovalRequest) -> ApprovalDecision {
        match self.ask_choice(request).await {
            ApprovalChoice::Once | ApprovalChoice::Session | ApprovalChoice::Always => {
                ApprovalDecision::Allow
            }
            ApprovalChoice::Deny(_) => ApprovalDecision::Deny,
        }
    }

    async fn ask_choice(&self, request: &ApprovalRequest) -> ApprovalChoice {
        let sequence = self.next_request.fetch_add(1, Ordering::Relaxed) + 1;
        let request_id = format!("{}-approval-{sequence}", self.io.admission_id());
        let params = approval_payload(request, &request_id);
        match self.io.ask("approval", params, self.timeout).await {
            Ok(answer) => parse_approval_answer(&answer, request.smart_denied),
            // Declined, withdrawn, undeliverable or expired: deny.
            Err(_) => ApprovalChoice::Deny(None),
        }
    }
}

/// Replace inline media (`data:<mime>;base64,...`) and long base64
/// runs in a tool preview, so a screenshot body never reaches the
/// window's event stream or the replay ring.
fn strip_binary(preview: &str) -> String {
    let chars: Vec<char> = preview.chars().collect();
    let mut out = String::with_capacity(preview.len());
    let mut i = 0;
    let is_b64 = |c: char| c.is_ascii_alphanumeric() || matches!(c, '+' | '/' | '=' | '-' | '_');
    while i < chars.len() {
        if chars[i..].starts_with(&['d', 'a', 't', 'a', ':']) {
            let end = chars[i..]
                .iter()
                .position(|c| c.is_whitespace() || matches!(c, '"' | '\'' | ')' | ']' | '}'))
                .map_or(chars.len(), |offset| i + offset);
            let token: String = chars[i..end].iter().collect();
            if token.contains(";base64,") {
                out.push_str("[inline media]");
                i = end;
                continue;
            }
        }
        if is_b64(chars[i]) {
            let end = chars[i..]
                .iter()
                .position(|c| !is_b64(*c))
                .map_or(chars.len(), |offset| i + offset);
            if end - i >= BINARY_RUN_MIN_CHARS {
                out.push_str("[binary data]");
            } else {
                out.extend(&chars[i..end]);
            }
            i = end;
            continue;
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

/// Turn observer publishing a desktop turn's live events through its
/// [`DesktopTurnIo`]: real text fragments as `message.delta`, and
/// `tool.start` / `tool.complete` with a per-turn `tool_id`, the tool
/// `name`, `error`, and a redacted `summary`. Tool arguments are never
/// published (they can hold typed text), and screen tools publish no
/// summary at all. The gateway adds the turn's `admission_id` and stops
/// accepting events once that admission ends.
pub struct GatewayTurnObserver {
    io: DesktopTurnIo,
    next_tool: AtomicU64,
    /// Started calls awaiting completion, oldest first.
    pending: Mutex<VecDeque<(String, String)>>,
}

impl GatewayTurnObserver {
    pub fn new(io: DesktopTurnIo) -> Self {
        Self {
            io,
            next_tool: AtomicU64::new(0),
            pending: Mutex::new(VecDeque::new()),
        }
    }

    fn mint_tool_id(&self) -> String {
        format!(
            "tool-{}",
            self.next_tool.fetch_add(1, Ordering::Relaxed) + 1
        )
    }
}

impl hermes_agent::TurnObserver for GatewayTurnObserver {
    fn on_text_delta(&self, fragment: &str) {
        if !fragment.is_empty() {
            // `false` means the turn's admission ended (cancel, a
            // newer turn, close): nothing more may be published.
            self.io.emit("message.delta", json!({"text": fragment}));
        }
    }

    fn on_tool_call_start(&self, name: &str) {
        let tool_id = self.mint_tool_id();
        lock(&self.pending).push_back((name.to_owned(), tool_id.clone()));
        self.io
            .emit("tool.start", json!({"tool_id": tool_id, "name": name}));
    }

    fn on_tool_call_args(&self, _name: &str, _fragment: &str) {
        // Arguments can carry typed text; they are never published.
    }

    fn on_tool_result(&self, name: &str, is_error: bool, preview: &str) {
        let tool_id = {
            let mut pending = lock(&self.pending);
            match pending
                .iter()
                .position(|(pending_name, _)| pending_name == name)
            {
                Some(index) => pending.remove(index).map(|(_, id)| id),
                None => None,
            }
        }
        .unwrap_or_else(|| self.mint_tool_id());
        let mut payload = Map::new();
        payload.insert("tool_id".to_owned(), json!(tool_id));
        payload.insert("name".to_owned(), json!(name));
        payload.insert("error".to_owned(), json!(is_error));
        if SCREEN_TOOLS.contains(&name) {
            payload.insert("redacted".to_owned(), json!(true));
        } else {
            let summary = cap_chars(strip_binary(preview).trim(), TOOL_SUMMARY_MAX_CHARS);
            payload.insert("summary".to_owned(), json!(summary));
        }
        self.io.emit("tool.complete", Value::Object(payload));
    }
}

/// A seat this process verified it may drive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedSeat {
    id: &'static str,
}

impl VerifiedSeat {
    fn native() -> Self {
        Self { id: NATIVE_SEAT_ID }
    }

    pub fn id(&self) -> &str {
        self.id
    }
}

/// Verify the seat computer use would drive for this profile, or say
/// why it is withheld. `config` is the profile `config.yaml` as JSON
/// and `malformed` its read failure flag; `env` reads this process's
/// environment. Only an explicitly enabled (`computer_use.enabled:
/// true`) native seat in the local graphical session is verified. A
/// non-local terminal backend means a managed Bot Desktop seat, which
/// is withheld because this process cannot verify its lease epoch and
/// placement — and the host display is never used in its place.
pub fn verify_seat(
    config: &Value,
    malformed: bool,
    env: &impl Fn(&str) -> Option<String>,
) -> Result<VerifiedSeat, String> {
    if malformed {
        return Err(
            "the profile config.yaml could not be read as a mapping; computer use stays off until it parses"
                .to_owned(),
        );
    }
    if config["computer_use"]["enabled"].as_bool() != Some(true) {
        return Err(
            "computer_use.enabled is not true for this profile; screen control is off by default"
                .to_owned(),
        );
    }
    let backend = config["terminal"]["backend"]
        .as_str()
        .map(|b| b.trim().to_lowercase())
        .unwrap_or_default();
    if !backend.is_empty() && backend != "local" {
        return Err(format!(
            "terminal.backend is '{}', so the agent's screen belongs in a managed Bot Desktop; \
             this process cannot verify that seat's lease epoch and display placement, and the \
             host display is never used in its place",
            cap_chars(&backend, 64)
        ));
    }
    let set = |key: &str| env(key).is_some_and(|value| !value.trim().is_empty());
    if ["SSH_CONNECTION", "SSH_CLIENT", "SSH_TTY"]
        .iter()
        .any(|key| set(key))
    {
        return Err(
            "this gateway runs inside a remote (SSH) session; a native seat needs the local graphical session"
                .to_owned(),
        );
    }
    if !cfg!(any(target_os = "macos", target_os = "windows")) {
        let local_x = env("DISPLAY").is_some_and(|display| {
            let display = display.trim();
            display.starts_with(':') || display.starts_with("unix:")
        });
        if !local_x && !set("WAYLAND_DISPLAY") {
            return Err(
                "no local graphical display is set (DISPLAY on a local socket, or WAYLAND_DISPLAY)"
                    .to_owned(),
            );
        }
    }
    Ok(VerifiedSeat::native())
}

/// One desktop host: a profile, a seat (or why it is withheld) and a
/// session. Screen grants of scope `session` and the session-owned
/// [`hermes_tools::ProcessRegistry`] live here and survive across the
/// session's turns until the host expires.
pub struct DesktopSessionHost {
    profile_home: PathBuf,
    profile: String,
    session_id: String,
    seat: Result<VerifiedSeat, String>,
    grants: Mutex<HashSet<String>>,
    processes: Arc<hermes_tools::ProcessRegistry>,
    expired: AtomicBool,
}

#[allow(
    dead_code,
    reason = "computer use (plan task D04) reads the seat, lease epoch and grants through this host"
)]
impl DesktopSessionHost {
    pub fn profile_home(&self) -> &Path {
        &self.profile_home
    }

    pub fn profile(&self) -> &str {
        &self.profile
    }

    pub fn session_id(&self) -> &str {
        &self.session_id
    }

    /// The verified seat's id; `None` when the seat is withheld.
    pub fn seat_id(&self) -> Option<&str> {
        self.seat.as_ref().ok().map(VerifiedSeat::id)
    }

    /// The seat computer use may drive, or why it is withheld.
    pub fn computer_use_readiness(&self) -> Result<&VerifiedSeat, &str> {
        self.seat.as_ref().map_err(String::as_str)
    }

    /// The seat's lease epoch. A withheld seat has none.
    pub fn agent_lease_epoch(&self) -> Result<u64, String> {
        match &self.seat {
            Ok(seat) if seat.id == NATIVE_SEAT_ID => Ok(NATIVE_SEAT_EPOCH),
            Ok(seat) => Err(format!("seat '{}' has no verified lease", seat.id)),
            Err(reason) => Err(reason.clone()),
        }
    }

    pub fn is_expired(&self) -> bool {
        self.expired.load(Ordering::Acquire)
    }

    /// Record a `session` grant for one approval scope. Ignored on a
    /// withheld seat or an expired host.
    pub fn grant_session_scope(&self, scope: &str) {
        if self.seat.is_ok() && !self.is_expired() {
            lock(&self.grants).insert(scope.to_owned());
        }
    }

    pub fn session_scope_granted(&self, scope: &str) -> bool {
        !self.is_expired() && lock(&self.grants).contains(scope)
    }

    /// The session-owned process registry whose tracked background
    /// processes outlive individual desktop turns.
    pub fn process_registry(&self) -> Arc<hermes_tools::ProcessRegistry> {
        self.processes.clone()
    }

    /// Attach the owning window's `agent.terminal.output` sink backed
    /// by `io`. If `io.emit` returns `false` (turn ended, owner left,
    /// or bounded queue full), the registry detaches this sink without
    /// stalling pipe drains. Ignored once the host has expired.
    pub fn attach_output_sink(&self, io: DesktopTurnIo) {
        if self.is_expired() {
            self.processes.clear_output_sink();
            return;
        }
        self.processes
            .set_output_sink(Some(Arc::new(move |process_id: &str, chunk: &str| {
                io.emit(
                    "agent.terminal.output",
                    json!({
                        "process_id": process_id,
                        "chunk": chunk,
                    }),
                )
            })));
        // Close the race with a concurrent `expire`: either `expire`
        // cleared after our install, or its `expired` store is visible
        // here via the sink mutex edge and we clear it ourselves.
        if self.is_expired() {
            self.processes.clear_output_sink();
        }
    }

    /// Release the live output sink without killing tracked processes.
    pub fn clear_output_sink(&self) {
        self.processes.clear_output_sink();
    }

    /// Whether exact `process_id` has an open terminal view owned by
    /// this live session.
    pub fn owns_open_view(&self, process_id: &str) -> bool {
        !self.is_expired() && self.processes.is_view_open(process_id)
    }

    /// Close the terminal view for exact `process_id`, suppressing
    /// future output events while leaving the process, pipes, and log
    /// polling intact.
    pub fn close_view(&self, process_id: &str) -> bool {
        self.processes.close_view(process_id)
    }

    fn expire(&self) {
        self.expired.store(true, Ordering::Release);
        lock(&self.grants).clear();
        self.processes.clear_output_sink();
    }
}

/// Every live desktop host of this gateway's profile, one per session
/// and seat.
pub struct DesktopHosts {
    profile_home: PathBuf,
    profile: String,
    hosts: Mutex<HashMap<String, Arc<DesktopSessionHost>>>,
}

impl DesktopHosts {
    pub fn new(profile_home: PathBuf, profile: &str) -> Self {
        Self {
            profile_home,
            profile: profile.to_owned(),
            hosts: Mutex::new(HashMap::new()),
        }
    }

    /// The session's host for `seat`. The same seat reuses the live
    /// host (and its grants); a different seat replaces it, dropping
    /// the old seat's grants.
    pub fn host_for(
        &self,
        session_id: &str,
        seat: Result<VerifiedSeat, String>,
    ) -> Arc<DesktopSessionHost> {
        let mut hosts = lock(&self.hosts);
        if let Some(host) = hosts.get(session_id)
            && host.seat == seat
        {
            return host.clone();
        }
        if let Err(reason) = &seat {
            eprintln!("hermes-agent tui-gateway: computer use withheld for this session: {reason}");
        }
        let host = Arc::new(DesktopSessionHost {
            profile_home: self.profile_home.clone(),
            profile: self.profile.clone(),
            session_id: session_id.to_owned(),
            seat,
            grants: Mutex::new(HashSet::new()),
            processes: Arc::new(hermes_tools::ProcessRegistry::new()),
            expired: AtomicBool::new(false),
        });
        if let Some(previous) = hosts.insert(session_id.to_owned(), host.clone()) {
            previous.expire();
        }
        host
    }

    /// Expire the session's host: its window disconnected or was
    /// replaced, or the session closed. A turn still holding it sees
    /// no grants and is refused at its next install.
    pub fn expire(&self, session_id: &str) {
        if let Some(host) = lock(&self.hosts).remove(session_id) {
            host.expire();
        }
    }
}

/// The per-turn [`DesktopTurnSetup`] for one desktop window.
pub struct GatewayDesktopSetup {
    io: DesktopTurnIo,
    observer: Arc<GatewayTurnObserver>,
    host: Arc<DesktopSessionHost>,
}

impl GatewayDesktopSetup {
    pub fn new(io: DesktopTurnIo, host: Arc<DesktopSessionHost>) -> Self {
        Self {
            observer: Arc::new(GatewayTurnObserver::new(io.clone())),
            io,
            host,
        }
    }
}

struct GatewayDesktopUi {
    io: DesktopTurnIo,
    host: Arc<DesktopSessionHost>,
}

#[async_trait::async_trait]
impl hermes_tools::desktop_ui::DesktopUi for GatewayDesktopUi {
    fn emit(&self, event: &str, payload: Value) -> bool {
        self.io.emit(event, payload)
    }

    async fn ask(&self, method: &str, payload: Value, timeout: Duration) -> Result<Value, String> {
        self.io
            .ask(method, payload, timeout)
            .await
            .map_err(|error| error.message)
    }

    fn owns_terminal(&self, process_id: &str) -> bool {
        self.host.owns_open_view(process_id)
    }
}

struct GatewayComputerUseHost {
    host: Arc<DesktopSessionHost>,
    seat_id: String,
    prompt: GatewayApprovalPrompt,
}

#[async_trait::async_trait]
impl hermes_tools::computer_use::ComputerUseHost for GatewayComputerUseHost {
    fn profile_home(&self) -> &Path {
        self.host.profile_home()
    }

    fn session_id(&self) -> &str {
        self.host.session_id()
    }

    fn seat_id(&self) -> &str {
        &self.seat_id
    }

    fn agent_lease_epoch(&self) -> Result<u64, String> {
        self.host.agent_lease_epoch()
    }

    fn prompt(&self) -> &dyn ApprovalPrompt {
        &self.prompt
    }
}

struct GatewayReactionWriter {
    profile_home: PathBuf,
    session_id: String,
}

#[async_trait::async_trait]
impl hermes_tools::desktop_ui::DesktopReactionWriter for GatewayReactionWriter {
    async fn set_reaction(
        &self,
        row_id: Option<i64>,
        messages_back: u64,
        emoji: &str,
    ) -> Result<Option<hermes_tools::desktop_ui::ReactionWriteResult>, String> {
        let home = self.profile_home.clone();
        let session_id = self.session_id.clone();
        let emoji = emoji.to_owned();
        tokio::task::spawn_blocking(move || {
            let holder =
                hermes_store::StoreHolder::open_own_db(&home).map_err(|e| e.to_string())?;
            let sid = hermes_contracts::SessionId::new(session_id);
            let outcome = holder
                .set_desktop_agent_reaction(&sid, row_id, messages_back, &emoji)
                .map_err(|e| e.to_string())?;
            Ok(outcome.map(|(row_id, role, reactions)| {
                hermes_tools::desktop_ui::ReactionWriteResult {
                    row_id,
                    role,
                    reactions,
                }
            }))
        })
        .await
        .map_err(|e| format!("reaction write task failed: {e}"))?
    }
}

impl DesktopTurnSetup for GatewayDesktopSetup {
    /// Install this turn's desktop tools (base UI, preview, appearance,
    /// opt-in reactions, and computer use on verified seats only) and
    /// attach the session's terminal output sink. A host that expired
    /// before the turn started refuses it.
    fn install(&self, registry: &HermesToolRegistry) -> Result<(), String> {
        if self.host.is_expired() {
            self.host.clear_output_sink();
            return Err(
                "the desktop window that owned this session is gone; the turn was not started"
                    .to_owned(),
            );
        }
        self.host.attach_output_sink(self.io.clone());

        let config = hermes_agent::policy::read_profile_config(self.host.profile_home()).value;
        let ui: Arc<dyn hermes_tools::desktop_ui::DesktopUi> = Arc::new(GatewayDesktopUi {
            io: self.io.clone(),
            host: self.host.clone(),
        });
        registry
            .register_desktop_ui_base(ui.clone(), &config)
            .map_err(|e| format!("register desktop_ui_base failed: {e}"))?;
        registry
            .register_desktop_preview(ui.clone(), None)
            .map_err(|e| format!("register desktop_preview failed: {e}"))?;
        registry
            .register_desktop_appearance(ui.clone(), &config)
            .map_err(|e| format!("register desktop_appearance failed: {e}"))?;
        let reaction_writer: Arc<dyn hermes_tools::desktop_ui::DesktopReactionWriter> =
            Arc::new(GatewayReactionWriter {
                profile_home: self.host.profile_home().to_path_buf(),
                session_id: self.host.session_id().to_owned(),
            });
        registry
            .register_desktop_reaction(ui, reaction_writer, &config)
            .map_err(|e| format!("register desktop_reaction failed: {e}"))?;
        if let Ok(seat) = self.host.computer_use_readiness() {
            let cua_host: Arc<dyn hermes_tools::computer_use::ComputerUseHost> =
                Arc::new(GatewayComputerUseHost {
                    host: self.host.clone(),
                    seat_id: seat.id().to_owned(),
                    prompt: GatewayApprovalPrompt::new(self.io.clone()),
                });
            let cua_config = hermes_tools::computer_use::CuaConfig::from_config(&config);
            registry
                .register_computer_use(cua_host, cua_config)
                .map_err(|e| format!("register computer_use failed: {e}"))?;
        }
        Ok(())
    }

    fn observer(&self) -> Arc<dyn hermes_agent::TurnObserver> {
        self.observer.clone()
    }

    fn process_registry(&self) -> Option<Arc<hermes_tools::ProcessRegistry>> {
        (!self.host.is_expired()).then(|| self.host.process_registry())
    }
}

/// Shared cancellation tokens of the gateway's live turns, by session.
pub type TurnTokens = Arc<Mutex<HashMap<String, hermes_agent::CancellationToken>>>;

/// Runs desktop turns for the TUI gateway's profile on the gateway's
/// long-lived runtime, so anything a turn registers (pipe readers,
/// drivers) can outlive it, with the same profile, model resolution,
/// store and cancellation as the gateway's plain turns.
pub struct GatewayDesktopRunner {
    pub runtime: tokio::runtime::Handle,
    pub home: PathBuf,
    pub profile: String,
    pub python_root: Option<PathBuf>,
    pub secrets: Arc<ProfileSecrets>,
    pub skills: Vec<PathBuf>,
    pub hosts: Arc<DesktopHosts>,
    pub tokens: TurnTokens,
}

impl GatewayDesktopRunner {
    /// Run one desktop turn to its final text. Blocks the calling
    /// (gateway dispatch) thread until the turn ends; the turn itself
    /// runs on [`Self::runtime`].
    pub fn run(&self, io: DesktopTurnIo, session_id: &str, prompt: &str) -> Result<String, String> {
        let config = hermes_agent::policy::read_profile_config(&self.home);
        let seat = verify_seat(&config.value, config.malformed, &|key: &str| {
            std::env::var(key).ok()
        });
        let host = self.hosts.host_for(session_id, seat);
        let token = hermes_agent::CancellationToken::new();
        lock(&self.tokens).insert(session_id.to_owned(), token.clone());

        let setup: Arc<dyn DesktopTurnSetup> = Arc::new(GatewayDesktopSetup::new(io, host));
        let home = self.home.clone();
        let profile = self.profile.clone();
        let python_root = self.python_root.clone();
        let secrets = self.secrets.clone();
        let skills = self.skills.clone();
        let session = session_id.to_owned();
        let text = prompt.to_owned();
        let turn = self.runtime.spawn(async move {
            hermes_agent::turn_factory::run_desktop_turn(DesktopTurn {
                home: &home,
                profile: &profile,
                python_root: python_root.as_deref(),
                secrets: &secrets,
                skills: &skills,
                session: &session,
                prompt: &text,
                cancel: token,
                setup,
            })
            .await?
            .require_completed_text()
        });
        let (done, finished) = std::sync::mpsc::sync_channel(1);
        self.runtime.spawn(async move {
            let outcome = match turn.await {
                Ok(outcome) => outcome,
                Err(error) if error.is_panic() => Err("desktop turn task panicked".to_owned()),
                Err(_) => Err("desktop turn task was cancelled".to_owned()),
            };
            // The receiver only goes away with this call's thread.
            let _ = done.send(outcome);
        });
        let wait = || {
            finished
                .recv()
                .unwrap_or_else(|_| Err("desktop turn ended without an outcome".to_owned()))
        };
        // Let the runtime move other tasks off this worker while the
        // dispatch thread waits (multi-thread runtimes only).
        let in_multi_thread = tokio::runtime::Handle::try_current().is_ok_and(|handle| {
            handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread
        });
        let outcome = if in_multi_thread {
            tokio::task::block_in_place(wait)
        } else {
            wait()
        };
        lock(&self.tokens).remove(session_id);
        outcome
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hermes_security::{ApprovalChoice, ApprovalPrompt, ApprovalRequest, RiskClass};
    use hermes_tui_gateway::state::{DesktopReply, DesktopSettle, PeerKind};
    use hermes_tui_gateway::{AppState, ClosureResponder};
    use serde_json::{Value, json};
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    fn screen_request() -> ApprovalRequest {
        ApprovalRequest {
            command: "click the Send button".to_owned(),
            risk: RiskClass::Dangerous,
            reasons: vec!["cua:click:background".to_owned()],
            smart_denied: false,
        }
    }

    fn frame_id(frame: &Value) -> String {
        frame["id"].as_str().expect("request id").to_owned()
    }

    #[test]
    fn desktop_adapter_denies_without_owner_reply() {
        let decisions: Arc<Mutex<Vec<ApprovalChoice>>> = Arc::new(Mutex::new(Vec::new()));
        let log = decisions.clone();
        // The fake turn asks three times through the real adapter.
        let responder = ClosureResponder::new(|_, _| Err("plain path must not run".to_owned()))
            .with_desktop(move |io, _session, _prompt| {
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .map_err(|e| e.to_string())?;
                let prompt = GatewayApprovalPrompt::with_timeout(io, Duration::from_secs(20));
                assert!(prompt.is_interactive());
                for _ in 0..3 {
                    let choice = runtime.block_on(prompt.ask_choice(&screen_request()));
                    log.lock().unwrap().push(choice);
                }
                Ok("turn finished".to_owned())
            });
        let state = AppState::new(Arc::new(responder));
        let session = state
            .create_session(None, None, None, None, None, Vec::new())
            .session_id;
        let (owner, mut frames) = state.register_peer_as(PeerKind::DesktopOperator);
        state
            .record_client_capabilities(owner, Some(&json!(true)), None)
            .unwrap();
        state.attach_session_owner(&session, owner);
        let (stranger, _stranger_frames) = state.register_peer_as(PeerKind::DesktopOperator);

        let window_state = state.clone();
        let window_session = session.clone();
        let window = std::thread::spawn(move || {
            // 1. The request carries the projected approval contract.
            let first: Value = serde_json::from_str(&frames.blocking_recv().unwrap()).unwrap();
            assert_eq!(first["method"], "approval");
            let params = &first["params"];
            assert_eq!(params["session_id"], window_session.as_str());
            assert_eq!(params["command"], "click the Send button");
            assert_eq!(params["description"], "cua:click:background");
            assert_eq!(params["smart_denied"], false);
            assert_eq!(params["allow_permanent"], false);
            assert_eq!(params["choices"], json!(["once", "session", "deny"]));
            assert!(
                params["request_id"]
                    .as_str()
                    .is_some_and(|id| !id.is_empty())
            );
            // Another window's grant changes nothing; the owner declines.
            assert_eq!(
                window_state.settle_desktop(
                    Some(stranger),
                    &frame_id(&first),
                    None,
                    DesktopReply::Result(json!({"choice": "once"})),
                ),
                DesktopSettle::Refused
            );
            assert_eq!(
                window_state.settle_desktop(
                    Some(owner),
                    &frame_id(&first),
                    None,
                    DesktopReply::Error {
                        code: 4003,
                        message: "declined".to_owned()
                    },
                ),
                DesktopSettle::Declined
            );
            // 2. The owner approves once; a duplicate answer is inert.
            let second: Value = serde_json::from_str(&frames.blocking_recv().unwrap()).unwrap();
            assert_ne!(frame_id(&second), frame_id(&first), "fresh request id");
            assert_eq!(
                window_state.settle_desktop(
                    Some(owner),
                    &frame_id(&second),
                    None,
                    DesktopReply::Result(json!({"choice": "once"})),
                ),
                DesktopSettle::Accepted
            );
            assert_eq!(
                window_state.settle_desktop(
                    Some(owner),
                    &frame_id(&second),
                    None,
                    DesktopReply::Result(json!({"choice": "session"})),
                ),
                DesktopSettle::NotDesktop
            );
            // 3. The window disconnects with the request open.
            let _third: Value = serde_json::from_str(&frames.blocking_recv().unwrap()).unwrap();
            window_state.unregister_peer(owner);
        });

        let started = Instant::now();
        let outcome = state.submit_prompt(&session, "drive the screen").unwrap();
        window.join().expect("window thread");
        assert_eq!(outcome.assistant_text, "turn finished");
        assert_eq!(
            *decisions.lock().unwrap(),
            vec![
                ApprovalChoice::Deny(None),
                ApprovalChoice::Once,
                ApprovalChoice::Deny(None)
            ],
            "declined denies, once grants once, disconnect denies"
        );
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "disconnect denies promptly, not at the deadline"
        );
    }

    #[test]
    fn desktop_adapter_answer_parsing_fails_closed() {
        let parse =
            |result: Value, smart_denied: bool| parse_approval_answer(&result, smart_denied);
        assert_eq!(
            parse(json!({"choice": "once"}), false),
            ApprovalChoice::Once
        );
        assert_eq!(
            parse(json!({"choice": "session"}), false),
            ApprovalChoice::Session
        );
        // Smart-denied asks are one-shot: a session answer narrows.
        assert_eq!(
            parse(json!({"choice": "session"}), true),
            ApprovalChoice::Once
        );
        // Never offered, so never granted.
        for word in ["always", "allow_always", "allow_once", "ONCE", "", "yes"] {
            assert_eq!(
                parse(json!({"choice": word}), false),
                ApprovalChoice::Deny(None),
                "{word:?}"
            );
        }
        assert_eq!(
            parse(json!({"choice": 1}), false),
            ApprovalChoice::Deny(None)
        );
        assert_eq!(parse(json!({}), false), ApprovalChoice::Deny(None));
        assert_eq!(parse(json!("once"), false), ApprovalChoice::Deny(None));
        let long = "x".repeat(1_000);
        let ApprovalChoice::Deny(Some(reason)) = parse(
            json!({"choice": "deny", "reason": format!("  {long}  ")}),
            false,
        ) else {
            panic!("deny with reason");
        };
        assert_eq!(
            reason.chars().count(),
            hermes_security::DENY_REASON_MAX_CHARS
        );
        assert_eq!(
            parse(json!({"choice": "deny", "reason": "   "}), false),
            ApprovalChoice::Deny(None)
        );
        // A grant ignores any typed value riding along.
        assert_eq!(
            parse(
                json!({"choice": "once", "value": "typed secret", "all": false}),
                false
            ),
            ApprovalChoice::Once
        );
    }

    #[test]
    fn desktop_adapter_caps_its_screen_timeout_and_text() {
        let payload = approval_payload(
            &ApprovalRequest {
                command: "a".repeat(APPROVAL_TEXT_MAX_CHARS * 2),
                risk: RiskClass::Dangerous,
                reasons: vec!["b".repeat(APPROVAL_TEXT_MAX_CHARS), "c".to_owned()],
                smart_denied: true,
            },
            "req-1",
        );
        assert_eq!(
            payload["command"].as_str().unwrap().chars().count(),
            APPROVAL_TEXT_MAX_CHARS
        );
        assert_eq!(
            payload["description"].as_str().unwrap().chars().count(),
            APPROVAL_TEXT_MAX_CHARS
        );
        assert_eq!(payload["smart_denied"], true);
        assert!(payload.get("session_id").is_none(), "the server sets it");
        assert_eq!(
            capped_timeout(Duration::from_secs(600)),
            DESKTOP_APPROVAL_TIMEOUT
        );
        assert_eq!(
            capped_timeout(Duration::from_secs(5)),
            Duration::from_secs(5)
        );
    }

    #[test]
    fn desktop_adapter_publishes_real_fragments_and_redacted_tool_events() {
        let responder =
            ClosureResponder::new(|_, _| Ok(String::new())).with_desktop(move |io, _, _| {
                let observer = GatewayTurnObserver::new(io);
                use hermes_agent::TurnObserver;
                observer.on_text_delta("Hel");
                observer.on_text_delta("");
                observer.on_text_delta("lo");
                observer.on_tool_call_start("computer_use");
                observer.on_tool_call_args(
                    "computer_use",
                    "{\"action\":\"type\",\"text\":\"hunter2\"}",
                );
                observer.on_tool_result_full(
                    "computer_use",
                    false,
                    "typed hunter2; data:image/png;base64,AAAA",
                    "{\"image\":\"data:image/png;base64,AAAA\"}",
                    &json!({"action": "type", "text": "hunter2"}),
                );
                observer.on_tool_call_start("web_search");
                let screenshot = format!("result data:image/png;base64,{}", "Q".repeat(4_000));
                observer.on_tool_result("web_search", true, &screenshot);
                Ok("Hello".to_owned())
            });
        let state = AppState::new(Arc::new(responder));
        let session = state
            .create_session(None, None, None, None, None, Vec::new())
            .session_id;
        let (owner, _frames) = state.register_peer_as(PeerKind::DesktopOperator);
        state.attach_session_owner(&session, owner);
        let outcome = state.submit_prompt(&session, "hi").unwrap();

        let events = state.events_since(&session, 0).unwrap().events;
        let of = |kind: &str| -> Vec<Value> {
            events
                .iter()
                .filter(|e| e["type"] == kind)
                .map(|e| e["payload"].clone())
                .collect()
        };
        let deltas = of("message.delta");
        assert_eq!(
            deltas.iter().map(|d| d["text"].clone()).collect::<Vec<_>>(),
            vec![json!("Hel"), json!("lo")],
            "real fragments only, no empty or whole-text delta"
        );
        let starts = of("tool.start");
        let completes = of("tool.complete");
        assert_eq!(starts.len(), 2);
        assert_eq!(completes.len(), 2);
        for event in starts.iter().chain(completes.iter()) {
            assert_eq!(event["admission_id"], outcome.admission_id.as_str());
        }
        assert_eq!(starts[0]["name"], "computer_use");
        assert_eq!(completes[0]["tool_id"], starts[0]["tool_id"]);
        assert_eq!(completes[1]["tool_id"], starts[1]["tool_id"]);
        assert_ne!(starts[0]["tool_id"], starts[1]["tool_id"]);
        assert_eq!(completes[1]["error"], true);
        let all = serde_json::to_string(&events).unwrap();
        assert!(!all.contains("hunter2"), "typed content leaked: {all}");
        assert!(!all.contains("base64,AAAA"), "screenshot body leaked");
        assert!(!all.contains(&"Q".repeat(64)), "image body leaked");
        assert!(
            completes[1]["summary"]
                .as_str()
                .is_some_and(|s| s.starts_with("result")),
            "{completes:?}"
        );
        assert_eq!(of("message.complete")[0]["text"], "Hello");
    }

    fn env_of(vars: &'static [(&'static str, &'static str)]) -> impl Fn(&str) -> Option<String> {
        move |key| {
            vars.iter()
                .find(|(name, _)| *name == key)
                .map(|(_, value)| (*value).to_owned())
        }
    }

    #[test]
    fn desktop_adapter_seat_requires_opt_in_and_a_local_display() {
        let enabled = json!({"computer_use": {"enabled": true}});
        let display = env_of(&[("DISPLAY", ":0")]);
        let off = verify_seat(&json!({}), false, &display).expect_err("off by default");
        assert!(off.contains("computer_use.enabled"), "{off}");
        let malformed = verify_seat(&enabled, true, &display).expect_err("malformed");
        assert!(malformed.contains("config.yaml"), "{malformed}");
        let truthy = json!({"computer_use": {"enabled": "true"}});
        assert!(
            verify_seat(&truthy, false, &display).is_err(),
            "only a boolean opts in"
        );

        // A sandboxed terminal means a managed Bot Desktop seat: no
        // verified lease here, and never the host display instead.
        let sandboxed =
            json!({"computer_use": {"enabled": true}, "terminal": {"backend": "docker"}});
        let managed = verify_seat(&sandboxed, false, &display).expect_err("managed");
        assert!(managed.contains("Bot Desktop"), "{managed}");

        let ssh = env_of(&[("DISPLAY", "localhost:10.0"), ("SSH_CONNECTION", "1 2 3 4")]);
        assert!(
            verify_seat(&enabled, false, &ssh).is_err(),
            "remote session"
        );

        if cfg!(any(target_os = "macos", target_os = "windows")) {
            assert!(verify_seat(&enabled, false, &env_of(&[])).is_ok());
        } else {
            assert!(
                verify_seat(&enabled, false, &env_of(&[])).is_err(),
                "no display"
            );
            let wayland = env_of(&[("WAYLAND_DISPLAY", "wayland-0")]);
            let seat = verify_seat(&enabled, false, &wayland).expect("local wayland");
            assert_eq!(seat.id(), NATIVE_SEAT_ID);
            let local =
                json!({"computer_use": {"enabled": true}, "terminal": {"backend": " Local "}});
            assert!(verify_seat(&local, false, &display).is_ok());
        }
    }

    #[test]
    fn desktop_adapter_host_keeps_grants_across_turns_until_it_expires() {
        let hosts = DesktopHosts::new(std::path::PathBuf::from("/profile"), "default");
        let seat = Ok(VerifiedSeat::native());
        let first = hosts.host_for("s1", seat.clone());
        first.grant_session_scope("cua:click:background");
        let second = hosts.host_for("s1", seat.clone());
        assert!(
            Arc::ptr_eq(&first, &second),
            "one host per profile/seat/session"
        );
        assert!(second.session_scope_granted("cua:click:background"));
        assert!(!second.session_scope_granted("cua:click:foreground"));
        assert!(
            !hosts
                .host_for("s2", seat.clone())
                .session_scope_granted("cua:click:background")
        );

        // A different seat for the same session is a different host.
        let withheld = hosts.host_for("s1", Err("seat withheld".to_owned()));
        assert!(!withheld.session_scope_granted("cua:click:background"));
        assert_eq!(
            withheld.computer_use_readiness().unwrap_err(),
            "seat withheld"
        );
        assert!(withheld.agent_lease_epoch().is_err());
        withheld.grant_session_scope("cua:click:background");
        assert!(
            !withheld.session_scope_granted("cua:click:background"),
            "no grants on a seat that cannot act"
        );

        let again = hosts.host_for("s2", seat.clone());
        again.grant_session_scope("cua:type:background");
        hosts.expire("s2");
        assert!(
            !hosts
                .host_for("s2", seat)
                .session_scope_granted("cua:type:background")
        );
        assert_eq!(again.profile(), "default");
        assert_eq!(again.session_id(), "s2");
        assert_eq!(again.seat_id(), Some(NATIVE_SEAT_ID));
        assert_eq!(again.agent_lease_epoch(), Ok(NATIVE_SEAT_EPOCH));
    }

    #[cfg(unix)]
    #[test]
    fn desktop_adapter_host_streams_terminal_output_and_clears_on_expire() {
        let hosts = Arc::new(DesktopHosts::new(
            std::path::PathBuf::from("/profile"),
            "default",
        ));
        let host = hosts.host_for("s1", Ok(VerifiedSeat::native()));
        let host_for_turn = host.clone();
        let captured_setup: Arc<Mutex<Option<Arc<GatewayDesktopSetup>>>> =
            Arc::new(Mutex::new(None));
        let setup_slot = captured_setup.clone();
        let proc_id_slot: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let proc_id_for_turn = proc_id_slot.clone();

        let responder =
            ClosureResponder::new(|_, _| Ok(String::new())).with_desktop(move |io, _, _| {
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .map_err(|e| e.to_string())?;
                let setup = Arc::new(GatewayDesktopSetup::new(io, host_for_turn.clone()));
                setup.install(&HermesToolRegistry::new())?;
                let procs = setup.process_registry().expect("live process registry");
                assert!(Arc::ptr_eq(&procs, &host_for_turn.process_registry()));
                let session = runtime.block_on(procs.start(
                    "printf 'hello-term'",
                    &std::env::temp_dir(),
                    "/bin/sh",
                    "-c",
                ))?;
                assert!(host_for_turn.owns_open_view(&session.id));
                let waited = runtime.block_on(procs.wait(&session.id, Some(5)));
                assert_eq!(waited["status"], "exited", "{waited}");
                *proc_id_for_turn.lock().unwrap() = Some(session.id.clone());
                *setup_slot.lock().unwrap() = Some(setup);
                Ok("done".to_owned())
            });

        let state = AppState::new(Arc::new(responder));
        let session = state
            .create_session(None, None, None, None, None, Vec::new())
            .session_id;
        let (owner, mut owner_frames) = state.register_peer_as(PeerKind::DesktopOperator);
        state.attach_session_owner(&session, owner);
        let (_stranger, mut stranger_frames) = state.register_peer_as(PeerKind::DesktopOperator);

        let outcome = state.submit_prompt(&session, "run command").unwrap();
        assert_eq!(outcome.assistant_text, "done");
        let proc_id = proc_id_slot.lock().unwrap().clone().expect("proc id");

        let mut output_chunks = String::new();
        let mut saw_output = false;
        while let Ok(raw) = owner_frames.try_recv() {
            let frame: Value = serde_json::from_str(&raw).unwrap();
            if frame["params"]["type"] == "agent.terminal.output" {
                saw_output = true;
                assert_eq!(frame["params"]["session_id"], session.as_str());
                assert_eq!(frame["params"]["payload"]["process_id"], proc_id.as_str());
                output_chunks.push_str(
                    frame["params"]["payload"]["chunk"]
                        .as_str()
                        .expect("chunk string"),
                );
            }
        }
        assert!(saw_output, "owner received agent.terminal.output event");
        assert!(
            output_chunks.contains("hello-term"),
            "unexpected output chunks: {output_chunks:?}"
        );
        assert!(
            stranger_frames.try_recv().is_err(),
            "stranger must not receive terminal output"
        );

        assert!(host.close_view(&proc_id));
        assert!(!host.owns_open_view(&proc_id));

        hosts.expire("s1");
        assert!(host.is_expired());
        let setup = captured_setup.lock().unwrap().clone().expect("setup");
        assert!(setup.process_registry().is_none());
        assert!(setup.install(&HermesToolRegistry::new()).is_err());
    }
}
