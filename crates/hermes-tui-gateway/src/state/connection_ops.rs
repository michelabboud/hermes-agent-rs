//! Interactive backend-owned connection operations (plan 08 C3b).
//!
//! Mirrors upstream `tools/connectors/operation.py`,
//! `tools/connectors/contract.py`, `tools/connectors/run.py`,
//! `tools/connectors/display.py`, and
//! `tui_gateway/methods_connectors.py`.
//!
//! Security invariants:
//! - At most one live operation per session, keyed by a cryptographic
//!   UUID v4 `op_id` with a monotonic write counter `seq`.
//! - `connection.request` and `connection.update` are sent directly to
//!   the owning [`PeerKind::DesktopOperator`] connection only — never
//!   stamped into the session replay ring and never broadcast.
//! - Connect URLs never appear in [`AppState::connection_op_result`]
//!   when `with_urls` is `false`, and are cleared when an operation
//!   settles or is cancelled.
//! - Submitted `env` credentials live only in memory inside
//!   [`RedactedEnv`] (no `Serialize`, key-names-only `Debug`) until
//!   consumed once by the approved installer or dropped on
//!   settle/cancel/close.
//! - `connection.respond`, `connectors.operation.status`, and
//!   `connectors.operation.wake` bind `owner` strictly to the
//!   authenticated owning peer and served profile.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use tokio::sync::{Notify, watch};

use super::{AppState, Inner, PeerId, PeerKind, RpcError, RpcResult, now_epoch_seconds};

/// Connect/reconnect link lifetime (`operation.OPERATION_DEADLINE_SECONDS`).
pub const OPERATION_DEADLINE_SECONDS: f64 = 600.0;
/// Desktop connector directory card deadline (`manage_connections` `display`).
pub const DISPLAY_DEADLINE_SECONDS: f64 = 300.0;
/// Account poll cadence (`managed.WATCH_TICK_SECONDS`).
pub const WATCH_TICK_SECONDS: f64 = 1.0;

const MIN_READ_SECONDS: f64 = 1.0;
const MAX_READ_SECONDS: f64 = 10.0;
const MAX_TARGETS_PER_OP: usize = 64;
const MAX_DETAIL_CHARS: usize = 1024;
const MAX_ENV_ENTRIES: usize = 64;
const MAX_ENV_VALUE_BYTES: usize = 16 * 1024;

const CONNECTION_REQUEST_EVENT: &str = "connection.request";
const CONNECTION_UPDATE_EVENT: &str = "connection.update";

/// Target kind (`tools/connectors/contract.py::KINDS`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TargetKind {
    Connector,
    Mcp,
    Plugin,
    Skill,
}

impl TargetKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Connector => "connector",
            Self::Mcp => "mcp",
            Self::Plugin => "plugin",
            Self::Skill => "skill",
        }
    }
}

/// Target action (`tui_gateway/contracts/connectors_operation.py`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TargetAction {
    Authorize,
    Connect,
    Enable,
    Install,
    Reconnect,
}

impl TargetAction {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Authorize => "authorize",
            Self::Connect => "connect",
            Self::Enable => "enable",
            Self::Install => "install",
            Self::Reconnect => "reconnect",
        }
    }
}

/// Target state (`tools/connectors/contract.py::TargetState`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TargetState {
    Pending,
    Initiated,
    Connected,
    Skipped,
    Failed,
    Expired,
    NotConnected,
}

impl TargetState {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Initiated => "initiated",
            Self::Connected => "connected",
            Self::Skipped => "skipped",
            Self::Failed => "failed",
            Self::Expired => "expired",
            Self::NotConnected => "not_connected",
        }
    }
}

/// Transition actor (`tools/connectors/contract.py::Actor`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Actor {
    User,
    BackendWatcher,
    Clock,
}

impl Actor {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::User => "user",
            Self::BackendWatcher => "backend_watcher",
            Self::Clock => "clock",
        }
    }
}

/// Operation settlement reason (`tools/connectors/contract.py::SettleReason`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SettleReason {
    AllResolved,
    Continue,
    Deadline,
    Interrupt,
}

impl SettleReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::AllResolved => "all_resolved",
            Self::Continue => "continue",
            Self::Deadline => "deadline",
            Self::Interrupt => "interrupt",
        }
    }
}

/// Per-target status submitted by the card (`ConnectionAnswerStatus`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnswerStatus {
    Approved,
    Skipped,
}

/// Whether an operation manages targets or the browsable desktop directory card.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConnectionOpKind {
    Operation,
    Display,
}

/// Upstream transition authorization table (`tools/connectors/contract.py`).
pub fn allowed_transition(kind: TargetKind, from: TargetState, to: TargetState) -> Option<Actor> {
    use Actor::{BackendWatcher, Clock, User};
    use TargetKind::{Connector, Mcp, Plugin, Skill};
    use TargetState::{Connected, Expired, Failed, Initiated, Pending, Skipped};
    match (kind, from, to) {
        (Connector, Pending, Initiated) | (Connector, Pending, Failed) => Some(BackendWatcher),
        (Connector, Pending, Skipped) => Some(User),
        (Connector, Initiated, Connected) | (Connector, Initiated, Failed) => Some(BackendWatcher),
        (Connector, Initiated, Expired) => Some(Clock),
        (Connector, Initiated, Skipped) => Some(User),
        (Connector, Failed | Expired, Initiated | Skipped) => Some(User),
        (Mcp | Plugin | Skill, Pending, Initiated | Failed) => Some(BackendWatcher),
        (Mcp | Plugin | Skill, Pending, Skipped) => Some(User),
        (Mcp | Plugin | Skill, Initiated, Connected | Failed) => Some(BackendWatcher),
        (Mcp | Plugin | Skill, Initiated, Skipped) => Some(User),
        (Mcp | Plugin | Skill, Failed, Initiated | Skipped) => Some(User),
        _ => None,
    }
}

/// Whether `state` satisfies the user's card row (`contract.py::resolves`).
pub fn target_resolves(kind: TargetKind, state: TargetState) -> bool {
    match kind {
        TargetKind::Connector | TargetKind::Mcp => {
            matches!(state, TargetState::Connected | TargetState::Skipped)
        }
        TargetKind::Plugin | TargetKind::Skill => matches!(
            state,
            TargetState::Connected | TargetState::Skipped | TargetState::Failed
        ),
    }
}

/// In-memory credential map submitted by the card for an approved install.
///
/// Deliberately omits `Serialize` and `Clone`; its [`fmt::Debug`] impl prints
/// only sorted key names so values never reach logs, events, or replay rings.
pub struct RedactedEnv(BTreeMap<String, String>);

impl RedactedEnv {
    pub fn new(values: BTreeMap<String, String>) -> Self {
        Self(values)
    }

    pub fn keys(&self) -> Vec<&str> {
        self.0.keys().map(String::as_str).collect()
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Consume the credential values inside the approved installer.
    pub fn into_inner(self) -> BTreeMap<String, String> {
        self.0
    }
}

impl fmt::Debug for RedactedEnv {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RedactedEnv")
            .field("keys", &self.keys())
            .finish()
    }
}

/// Approved target handed once to the host installer when the card approves
/// a pending or failed MCP/plugin/skill target.
#[derive(Debug)]
pub struct ApprovedTarget {
    pub name: String,
    pub detail: Option<String>,
    pub env: Option<RedactedEnv>,
}

/// One target row inside a [`ConnectionOp`] (`operation.Target`).
///
/// Custom [`fmt::Debug`] redacts `connect_url` and `connection_id`.
pub struct ConnectionTarget {
    pub name: String,
    pub kind: TargetKind,
    pub action: TargetAction,
    pub state: TargetState,
    pub detail: String,
    pub instructions: String,
    pub connect_url: Option<String>,
    pub connection_id: Option<String>,
    pub attempt: Option<String>,
    pub next_read_at: f64,
    pub required_env: Vec<Value>,
    pub extra: Map<String, Value>,
    pub phase: Option<String>,
    pub alias: Option<String>,
    pub repair_id: Option<String>,
    pub launch: Option<Value>,
}

impl ConnectionTarget {
    pub fn new(name: impl Into<String>, kind: TargetKind, action: TargetAction) -> Self {
        Self {
            name: name.into().trim().to_lowercase(),
            kind,
            action,
            state: TargetState::Pending,
            detail: String::new(),
            instructions: String::new(),
            connect_url: None,
            connection_id: None,
            attempt: None,
            next_read_at: 0.0,
            required_env: Vec::new(),
            extra: Map::new(),
            phase: None,
            alias: None,
            repair_id: None,
            launch: None,
        }
    }

    pub fn resolved(&self) -> bool {
        target_resolves(self.kind, self.state)
    }

    fn is_live(&self) -> bool {
        matches!(self.state, TargetState::Pending | TargetState::Initiated)
    }

    /// Snapshot for the owning card transport (or bounded status RPC).
    pub fn snapshot(&self, with_url: bool) -> Value {
        let mut out = Map::new();
        out.insert("name".to_owned(), json!(self.name));
        out.insert("kind".to_owned(), json!(self.kind.as_str()));
        out.insert("action".to_owned(), json!(self.action.as_str()));
        out.insert("state".to_owned(), json!(self.state.as_str()));
        out.insert("resolved".to_owned(), json!(self.resolved()));
        if let Some(alias) = self.alias.as_deref().filter(|s| !s.is_empty()) {
            out.insert("alias".to_owned(), json!(alias));
        }
        if self.state == TargetState::Initiated
            && let Some(phase) = self.phase.as_deref().filter(|s| !s.is_empty())
        {
            out.insert("phase".to_owned(), json!(phase));
        }
        if !self.detail.is_empty() {
            out.insert("detail".to_owned(), json!(self.detail));
        }
        if !self.instructions.is_empty() {
            out.insert("instructions".to_owned(), json!(self.instructions));
        }
        if with_url && let Some(url) = &self.connect_url {
            out.insert("connect_url".to_owned(), json!(url));
        }
        if let Some(connection_id) = &self.connection_id {
            out.insert("connection_id".to_owned(), json!(connection_id));
        }
        if let Some(attempt) = &self.attempt {
            out.insert("attempt".to_owned(), json!(attempt));
        }
        if !self.required_env.is_empty() {
            out.insert(
                "required_env".to_owned(),
                Value::Array(self.required_env.clone()),
            );
        }
        if let Some(launch) = &self.launch {
            out.insert("launch".to_owned(), launch.clone());
        }
        for (key, value) in &self.extra {
            out.insert(key.clone(), value.clone());
        }
        Value::Object(out)
    }
}

impl fmt::Debug for ConnectionTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ConnectionTarget")
            .field("name", &self.name)
            .field("kind", &self.kind)
            .field("action", &self.action)
            .field("state", &self.state)
            .field("detail", &self.detail)
            .field(
                "connect_url",
                &self.connect_url.as_ref().map(|_| "<redacted>"),
            )
            .field(
                "connection_id",
                &self.connection_id.as_ref().map(|_| "<redacted>"),
            )
            .field("alias", &self.alias)
            .field("phase", &self.phase)
            .finish()
    }
}

/// Optional field updates applied during a legal target transition.
#[derive(Default)]
pub struct TargetUpdate {
    pub detail: Option<String>,
    pub connect_url: Option<String>,
    pub connection_id: Option<String>,
    pub attempt: Option<String>,
    pub extra: Option<Map<String, Value>>,
}

/// Field updates applied when refreshing a target without changing state.
#[derive(Default)]
pub struct TargetRefresh {
    pub connect_url: Option<String>,
    pub detail: String,
    pub actor: Option<Actor>,
    pub phase: Option<String>,
}

/// Returned handle for the host driving an open [`ConnectionOp`].
#[derive(Clone)]
pub struct ConnectionOpHandle {
    pub op_id: String,
    pub session_id: String,
    pub deadline_at: f64,
    pub timeout_seconds: f64,
    wake: Arc<Notify>,
    settled_rx: watch::Receiver<bool>,
}

/// Result of awaiting one watch tick on an open [`ConnectionOp`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaitOutcome {
    Tick,
    Woken,
    Settled(SettleReason),
}

/// One session-owned connection operation.
pub struct ConnectionOp {
    pub op_id: String,
    pub session_id: String,
    pub owner: PeerId,
    pub profile: Option<String>,
    pub kind: ConnectionOpKind,
    pub tool_call_id: Option<String>,
    pub targets: Vec<ConnectionTarget>,
    pub suggested: Vec<String>,
    pub said: Option<String>,
    pub seq: u64,
    pub created_at: f64,
    pub deadline_at: f64,
    pub timeout_seconds: f64,
    pub settled_at: Option<f64>,
    pub settled_by: Option<SettleReason>,
    settled_snapshot: Option<Value>,
    approved_queue: Vec<ApprovedTarget>,
    wake: Arc<Notify>,
    settled_tx: watch::Sender<bool>,
    settled_rx: watch::Receiver<bool>,
}

impl ConnectionOp {
    fn new(
        session_id: String,
        owner: PeerId,
        profile: Option<String>,
        kind: ConnectionOpKind,
        targets: Vec<ConnectionTarget>,
        suggested: Vec<String>,
        tool_call_id: Option<String>,
    ) -> Self {
        let now = now_epoch_seconds();
        let timeout_seconds = match kind {
            ConnectionOpKind::Operation => OPERATION_DEADLINE_SECONDS,
            ConnectionOpKind::Display => DISPLAY_DEADLINE_SECONDS,
        };
        let (settled_tx, settled_rx) = watch::channel(false);
        Self {
            op_id: uuid::Uuid::new_v4().simple().to_string(),
            session_id,
            owner,
            profile,
            kind,
            tool_call_id,
            targets,
            suggested,
            said: None,
            seq: 0,
            created_at: now,
            deadline_at: now + timeout_seconds,
            timeout_seconds,
            settled_at: None,
            settled_by: None,
            settled_snapshot: None,
            approved_queue: Vec::new(),
            wake: Arc::new(Notify::new()),
            settled_tx,
            settled_rx,
        }
    }

    fn handle(&self) -> ConnectionOpHandle {
        ConnectionOpHandle {
            op_id: self.op_id.clone(),
            session_id: self.session_id.clone(),
            deadline_at: self.deadline_at,
            timeout_seconds: self.timeout_seconds,
            wake: self.wake.clone(),
            settled_rx: self.settled_rx.clone(),
        }
    }

    fn is_settled(&self) -> bool {
        self.settled_at.is_some()
    }

    fn all_resolved(&self) -> bool {
        !self.targets.is_empty() && self.targets.iter().all(ConnectionTarget::resolved)
    }

    fn target_index(&self, name: &str) -> Option<usize> {
        self.targets.iter().position(|t| t.name == name)
    }

    fn bump_snapshot(&mut self, with_urls: bool) -> Value {
        if self.settled_snapshot.is_none() {
            self.seq += 1;
        }
        self.snapshot(with_urls)
    }

    fn snapshot_live(&self, with_urls: bool) -> Value {
        json!({
            "op_id": self.op_id,
            "seq": self.seq,
            "deadline_at": self.deadline_at,
            "settled": self.is_settled(),
            "settled_at": self.settled_at,
            "settled_by": self.settled_by.map(SettleReason::as_str),
            "targets": self
                .targets
                .iter()
                .map(|target| target.snapshot(with_urls))
                .collect::<Vec<_>>(),
        })
    }

    fn snapshot(&self, with_urls: bool) -> Value {
        if let Some(frozen) = &self.settled_snapshot {
            let mut copy = frozen.clone();
            if !with_urls
                && let Some(targets) = copy.get_mut("targets").and_then(Value::as_array_mut)
            {
                for target in targets {
                    if let Value::Object(map) = target {
                        map.remove("connect_url");
                    }
                }
            }
            return copy;
        }
        self.snapshot_live(with_urls)
    }

    /// Model-facing tool transcript payload (`operation.ConnectionOperation.result`).
    /// Strips `connection_id`, `resolved`, `launch`, and (when settled)
    /// `instructions`; strips `connect_url` when `with_urls` is `false`.
    fn result(&self, with_urls: bool) -> Value {
        let mut out = self.snapshot(with_urls);
        let settled = out.get("settled_at").is_some_and(|v| !v.is_null());
        if let Some(targets) = out.get_mut("targets").and_then(Value::as_array_mut) {
            for target in targets {
                if let Value::Object(map) = target {
                    map.remove("connection_id");
                    map.remove("resolved");
                    map.remove("launch");
                    if settled {
                        map.remove("instructions");
                    }
                    if !with_urls {
                        map.remove("connect_url");
                    }
                }
            }
        }
        out
    }

    /// Payload for the `connection.request` event sent to the owning card peer.
    fn request_payload(&self) -> Value {
        let mut payload = json!({
            "op_id": self.op_id,
            "seq": self.seq,
            "deadline_at": self.deadline_at,
            "timeout_seconds": self.timeout_seconds,
            "targets": self
                .targets
                .iter()
                .map(|target| target.snapshot(true))
                .collect::<Vec<_>>(),
        });
        if let Value::Object(map) = &mut payload {
            if let Some(tool_call_id) = &self.tool_call_id {
                map.insert("tool_call_id".to_owned(), json!(tool_call_id));
            }
            if self.kind == ConnectionOpKind::Display {
                map.insert("display".to_owned(), json!({"suggested": self.suggested}));
            }
        }
        payload
    }

    /// Compare-and-set settlement: clears secret-bearing links and queued
    /// credentials, freezes the snapshot, and wakes all waiters.
    pub(crate) fn settle(&mut self, reason: SettleReason, now: f64) -> Option<Value> {
        if self.settled_at.is_some() {
            return None;
        }
        self.settled_at = Some(now);
        self.settled_by = Some(reason);
        for target in &mut self.targets {
            if !target.resolved() {
                target.state = TargetState::NotConnected;
            }
            target.connect_url = None;
        }
        self.approved_queue.clear();
        self.seq += 1;
        let frozen = self.snapshot_live(false);
        self.settled_snapshot = Some(frozen.clone());
        let _ = self.settled_tx.send(true);
        self.wake.notify_waiters();
        Some(frozen)
    }

    fn wake_now(&mut self) {
        self.wake.notify_one();
    }

    fn remaining_seconds(&self, now: f64) -> f64 {
        (self.deadline_at - now).max(0.0)
    }
}

fn truncate_detail(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.chars().count() <= MAX_DETAIL_CHARS {
        trimmed.to_owned()
    } else {
        trimmed.chars().take(MAX_DETAIL_CHARS).collect()
    }
}

fn event_frame(event_type: &str, session_id: &str, payload: Value) -> String {
    json!({
        "jsonrpc": "2.0",
        "method": "event",
        "params": {
            "type": event_type,
            "session_id": session_id,
            "payload": payload,
        },
    })
    .to_string()
}

fn emit_to_owner_only(inner: &Inner, op_owner: PeerId, session_id: &str, frame: String) -> bool {
    if inner.owners.get(session_id) != Some(&op_owner) {
        return false;
    }
    inner
        .peers
        .get(&op_owner)
        .is_some_and(|peer| peer.kind == PeerKind::DesktopOperator && peer.try_send(frame))
}

fn build_update_payload(session_id: &str, snapshot: Value, change: Option<Value>) -> Value {
    let mut payload = snapshot;
    if let Value::Object(map) = &mut payload {
        if let Some(Value::Object(change_map)) = change {
            for (k, v) in change_map {
                map.insert(k, v);
            }
        }
        map.insert(
            "owner".to_owned(),
            json!({"type": "session", "session_id": session_id}),
        );
    }
    payload
}

fn not_owner_err(message: &str) -> RpcError {
    RpcError::with_data(4009, message, json!({"reason": "not_owner"}))
}

fn invalid_answer_err(message: &str) -> RpcError {
    RpcError::with_data(4002, message, json!({"reason": "invalid_answer"}))
}

fn unknown_op_err() -> RpcError {
    RpcError::with_data(
        4004,
        "No open operation with that op_id.",
        json!({"reason": "unknown_operation"}),
    )
}

fn parse_session_owner(params: &Map<String, Value>) -> RpcResult<String> {
    let Some(owner) = params.get("owner").and_then(Value::as_object) else {
        return Err(RpcError::with_data(
            4000,
            "invalid params: owner must be an object",
            json!({"reason": "invalid_params"}),
        ));
    };
    let Some(owner_type) = owner.get("type").and_then(Value::as_str) else {
        return Err(RpcError::with_data(
            4000,
            "invalid params: owner.type must be a string",
            json!({"reason": "invalid_params"}),
        ));
    };
    match owner_type {
        "session" => {
            for key in owner.keys() {
                if key != "type" && key != "session_id" {
                    return Err(RpcError::with_data(
                        4000,
                        format!("invalid params: unexpected owner key {key}"),
                        json!({"reason": "invalid_params"}),
                    ));
                }
            }
            let Some(sid) = owner
                .get("session_id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            else {
                return Err(RpcError::with_data(
                    4000,
                    "invalid params: owner.session_id must be a non-empty string",
                    json!({"reason": "invalid_params"}),
                ));
            };
            Ok(sid.to_owned())
        }
        "account" => Err(not_owner_err(
            "account-owned connection operations are not served on this session transport",
        )),
        _ => Err(RpcError::with_data(
            4000,
            "invalid params: unknown owner.type",
            json!({"reason": "invalid_params"}),
        )),
    }
}

fn parse_op_id(params: &Map<String, Value>) -> RpcResult<String> {
    match params.get("op_id").and_then(Value::as_str) {
        Some(op_id) if !op_id.is_empty() => Ok(op_id.to_owned()),
        _ => Err(RpcError::with_data(
            4000,
            "invalid params: op_id must be a non-empty string",
            json!({"reason": "invalid_params"}),
        )),
    }
}

struct ParsedAnswerTarget {
    name: String,
    status: AnswerStatus,
    detail: Option<String>,
    env: Option<RedactedEnv>,
}

struct ParsedAnswer {
    targets: Vec<ParsedAnswerTarget>,
    settled_by: Option<SettleReason>,
    said: Option<String>,
}

fn parse_answer(raw: Option<&Value>) -> RpcResult<ParsedAnswer> {
    let Some(obj) = raw.and_then(Value::as_object) else {
        return Err(invalid_answer_err("Connection answer is invalid."));
    };
    for key in obj.keys() {
        if !matches!(key.as_str(), "targets" | "settled_by" | "said") {
            return Err(invalid_answer_err("Connection answer is invalid."));
        }
    }
    let settled_by = match obj.get("settled_by") {
        None | Some(Value::Null) => None,
        Some(Value::String(text)) if text == "continue" => Some(SettleReason::Continue),
        Some(_) => return Err(invalid_answer_err("Connection answer is invalid.")),
    };
    let said = match obj.get("said") {
        None | Some(Value::Null) => None,
        Some(Value::String(text)) => {
            let trimmed = text.trim();
            (!trimmed.is_empty()).then(|| truncate_detail(trimmed))
        }
        Some(_) => return Err(invalid_answer_err("Connection answer is invalid.")),
    };
    let mut targets = Vec::new();
    match obj.get("targets") {
        None | Some(Value::Null) => {}
        Some(Value::Array(items)) => {
            if items.len() > MAX_TARGETS_PER_OP {
                return Err(invalid_answer_err("Connection answer is invalid."));
            }
            for item in items {
                let Some(entry) = item.as_object() else {
                    return Err(invalid_answer_err("Connection answer is invalid."));
                };
                for key in entry.keys() {
                    if !matches!(key.as_str(), "name" | "status" | "detail" | "env") {
                        return Err(invalid_answer_err("Connection answer is invalid."));
                    }
                }
                let Some(name) = entry
                    .get("name")
                    .and_then(Value::as_str)
                    .map(|s| s.trim().to_lowercase())
                    .filter(|s| !s.is_empty())
                else {
                    return Err(invalid_answer_err("Connection answer is invalid."));
                };
                let status = match entry.get("status").and_then(Value::as_str) {
                    Some("approved") => AnswerStatus::Approved,
                    Some("skipped") => AnswerStatus::Skipped,
                    _ => return Err(invalid_answer_err("Connection answer is invalid.")),
                };
                let detail = match entry.get("detail") {
                    None | Some(Value::Null) => None,
                    Some(Value::String(text)) => Some(truncate_detail(text)),
                    Some(_) => return Err(invalid_answer_err("Connection answer is invalid.")),
                };
                let env = match entry.get("env") {
                    None | Some(Value::Null) => None,
                    Some(Value::Object(map)) => {
                        if map.len() > MAX_ENV_ENTRIES {
                            return Err(invalid_answer_err("Connection answer is invalid."));
                        }
                        let mut parsed = BTreeMap::new();
                        for (key, value) in map {
                            if key.is_empty() {
                                return Err(invalid_answer_err("Connection answer is invalid."));
                            }
                            let Some(text) = value.as_str() else {
                                return Err(invalid_answer_err("Connection answer is invalid."));
                            };
                            if text.len() > MAX_ENV_VALUE_BYTES {
                                return Err(invalid_answer_err("Connection answer is invalid."));
                            }
                            parsed.insert(key.clone(), text.to_owned());
                        }
                        (!parsed.is_empty()).then(|| RedactedEnv::new(parsed))
                    }
                    Some(_) => return Err(invalid_answer_err("Connection answer is invalid.")),
                };
                targets.push(ParsedAnswerTarget {
                    name,
                    status,
                    detail,
                    env,
                });
            }
        }
        Some(_) => return Err(invalid_answer_err("Connection answer is invalid.")),
    }
    Ok(ParsedAnswer {
        targets,
        settled_by,
        said,
    })
}

/// Verify caller identity, session ownership, served profile, and op_id.
/// Returns the session_id and op_id key inside `inner.connection_ops`.
fn authorize_op<'a>(
    inner: &'a mut Inner,
    caller: Option<PeerId>,
    served_profile: Option<&str>,
    params: &Map<String, Value>,
) -> RpcResult<(&'a mut ConnectionOp, String)> {
    let session_id = parse_session_owner(params)?;
    let op_id = parse_op_id(params)?;
    let Some(peer) = caller else {
        return Err(not_owner_err(
            "connection operation requires authenticated owner",
        ));
    };
    let owner_matches = inner.owners.get(&session_id) == Some(&peer);
    let peer_is_desktop = inner
        .peers
        .get(&peer)
        .is_some_and(|entry| entry.kind == PeerKind::DesktopOperator);
    if !owner_matches || !peer_is_desktop {
        return Err(not_owner_err("not owner of connection operation"));
    }
    let Some(op) = inner.connection_ops.get_mut(&session_id) else {
        return Err(unknown_op_err());
    };
    if op.owner != peer || op.profile.as_deref() != served_profile {
        return Err(not_owner_err("not owner of connection operation"));
    }
    if op.op_id != op_id {
        return Err(unknown_op_err());
    }
    Ok((op, session_id))
}

/// Cancel and optionally remove a session's open connection operation.
/// Called from `state.rs` on session close, cancel/stop, owner disconnect,
/// or session ownership transfer.
pub(super) fn cancel_session_op_locked(
    inner: &mut Inner,
    session_id: &str,
    remove: bool,
    emit_update: bool,
) {
    let now = now_epoch_seconds();
    let frame = {
        let Some(op) = inner.connection_ops.get_mut(session_id) else {
            return;
        };
        let settled = op.settle(SettleReason::Interrupt, now);
        settled.map(|snapshot| {
            let owner = op.owner;
            let payload = build_update_payload(session_id, snapshot, None);
            (
                owner,
                event_frame(CONNECTION_UPDATE_EVENT, session_id, payload),
            )
        })
    };
    if remove {
        inner.connection_ops.remove(session_id);
    }
    if emit_update && let Some((owner, text)) = frame {
        emit_to_owner_only(inner, owner, session_id, text);
    }
}

/// Cancel every live connection operation owned by `peer` (on disconnect).
pub(super) fn cancel_peer_ops_locked(inner: &mut Inner, peer: PeerId) {
    let now = now_epoch_seconds();
    for op in inner.connection_ops.values_mut() {
        if op.owner == peer {
            op.settle(SettleReason::Interrupt, now);
        }
    }
}

impl AppState {
    fn open_op_inner(
        &self,
        session_id: &str,
        kind: ConnectionOpKind,
        targets: Vec<ConnectionTarget>,
        suggested: Vec<String>,
        tool_call_id: Option<String>,
    ) -> RpcResult<ConnectionOpHandle> {
        if targets.len() > MAX_TARGETS_PER_OP {
            return Err(RpcError::new(4000, "too many connection targets"));
        }
        let mut inner = self.lock();
        if !inner.sessions.contains_key(session_id) {
            return Err(RpcError::session_not_found());
        }
        let Some(owner) = inner.owners.get(session_id).copied() else {
            return Err(not_owner_err("session has no desktop owner"));
        };
        let is_desktop = inner
            .peers
            .get(&owner)
            .is_some_and(|peer| peer.kind == PeerKind::DesktopOperator);
        if !is_desktop {
            return Err(not_owner_err(
                "interactive connection card requires desktop operator owner",
            ));
        }
        if let Some(existing) = inner.connection_ops.get(session_id)
            && !existing.is_settled()
        {
            return Err(RpcError::with_data(
                4009,
                format!(
                    "a connection operation is already open in this session ({})",
                    existing.op_id
                ),
                json!({"reason": "operation_already_open", "op_id": existing.op_id}),
            ));
        }
        let op = ConnectionOp::new(
            session_id.to_owned(),
            owner,
            self.profile.clone(),
            kind,
            targets,
            suggested,
            tool_call_id,
        );
        let handle = op.handle();
        inner.connection_ops.insert(session_id.to_owned(), op);
        Ok(handle)
    }

    /// Open a connect/reconnect/enable/authorize/install operation for `session_id`.
    /// Only one live operation may be open per session at a time.
    pub fn open_connection_op(
        &self,
        session_id: &str,
        targets: Vec<ConnectionTarget>,
        tool_call_id: Option<String>,
    ) -> RpcResult<ConnectionOpHandle> {
        self.open_op_inner(
            session_id,
            ConnectionOpKind::Operation,
            targets,
            Vec::new(),
            tool_call_id,
        )
    }

    /// Open a 300-second browsable desktop directory (`display`) operation.
    pub fn open_display_op(
        &self,
        session_id: &str,
        suggested: Vec<String>,
        tool_call_id: Option<String>,
    ) -> RpcResult<ConnectionOpHandle> {
        self.open_op_inner(
            session_id,
            ConnectionOpKind::Display,
            Vec::new(),
            suggested,
            tool_call_id,
        )
    }

    /// Emit `connection.request` (including `connect_url` for the card UI)
    /// directly to the owning desktop peer only. Never enters the replay ring.
    pub fn emit_connection_request(&self, session_id: &str, op_id: &str) -> bool {
        let inner = self.lock();
        let Some(op) = inner
            .connection_ops
            .get(session_id)
            .filter(|op| op.op_id == op_id && !op.is_settled())
        else {
            return false;
        };
        let frame = event_frame(CONNECTION_REQUEST_EVENT, session_id, op.request_payload());
        emit_to_owner_only(&inner, op.owner, session_id, frame)
    }

    /// Transition one target according to [`allowed_transition`].
    /// Returns `Ok(false)` when already settled or already in `to`.
    /// Emits `connection.update` only to the owning desktop peer (never replay).
    pub fn transition_connection_target(
        &self,
        session_id: &str,
        op_id: &str,
        target_name: &str,
        to: TargetState,
        actor: Actor,
        update: TargetUpdate,
    ) -> RpcResult<bool> {
        let normalized = target_name.trim().to_lowercase();
        let mut inner = self.lock();
        let Some(op) = inner
            .connection_ops
            .get_mut(session_id)
            .filter(|op| op.op_id == op_id)
        else {
            return Err(unknown_op_err());
        };
        if op.is_settled() {
            return Ok(false);
        }
        let Some(idx) = op.target_index(&normalized) else {
            return Err(RpcError::with_data(
                4004,
                format!("unknown target '{normalized}'"),
                json!({"reason": "unknown_target"}),
            ));
        };
        let from = op.targets[idx].state;
        if from == to {
            return Ok(false);
        }
        if allowed_transition(op.targets[idx].kind, from, to) != Some(actor) {
            return Err(invalid_answer_err(&format!(
                "{} {}: {} -> {} by {} is not allowed",
                op.targets[idx].kind.as_str(),
                normalized,
                from.as_str(),
                to.as_str(),
                actor.as_str()
            )));
        }
        let detail = {
            let target = &mut op.targets[idx];
            target.state = to;
            if let Some(text) = update.detail {
                target.detail = truncate_detail(&text);
            }
            if let Some(url) = update.connect_url {
                target.connect_url = Some(url);
            } else if matches!(
                to,
                TargetState::Connected | TargetState::Skipped | TargetState::NotConnected
            ) {
                target.connect_url = None;
            }
            if let Some(connection_id) = update.connection_id {
                target.connection_id = Some(connection_id);
            }
            if let Some(attempt) = update.attempt {
                target.attempt = Some(attempt);
            }
            if let Some(extra) = update.extra {
                target.extra = extra;
            }
            target.detail.clone()
        };
        let change = json!({
            "target": normalized,
            "from": from.as_str(),
            "to": to.as_str(),
            "actor": actor.as_str(),
            "detail": detail,
        });
        let snapshot = op.bump_snapshot(true);
        let owner = op.owner;
        op.wake_now();
        let payload = build_update_payload(session_id, snapshot, Some(change));
        let frame = event_frame(CONNECTION_UPDATE_EVENT, session_id, payload);
        emit_to_owner_only(&inner, owner, session_id, frame);
        Ok(true)
    }

    /// Update a target's link, detail, and phase without changing state.
    pub fn refresh_connection_target(
        &self,
        session_id: &str,
        op_id: &str,
        target_name: &str,
        refresh: TargetRefresh,
    ) -> RpcResult<()> {
        let normalized = target_name.trim().to_lowercase();
        let mut inner = self.lock();
        let Some(op) = inner
            .connection_ops
            .get_mut(session_id)
            .filter(|op| op.op_id == op_id)
        else {
            return Err(unknown_op_err());
        };
        if op.is_settled() {
            return Ok(());
        }
        let Some(idx) = op.target_index(&normalized) else {
            return Err(RpcError::with_data(
                4004,
                format!("unknown target '{normalized}'"),
                json!({"reason": "unknown_target"}),
            ));
        };
        let detail = truncate_detail(&refresh.detail);
        let actor = refresh.actor.unwrap_or(Actor::User);
        let state = {
            let target = &mut op.targets[idx];
            target.connect_url = refresh.connect_url;
            target.detail = detail.clone();
            target.phase = refresh.phase;
            target.state
        };
        let change = json!({
            "target": normalized,
            "from": state.as_str(),
            "to": state.as_str(),
            "actor": actor.as_str(),
            "detail": detail,
        });
        let snapshot = op.bump_snapshot(true);
        let owner = op.owner;
        op.wake_now();
        let payload = build_update_payload(session_id, snapshot, Some(change));
        let frame = event_frame(CONNECTION_UPDATE_EVENT, session_id, payload);
        emit_to_owner_only(&inner, owner, session_id, frame);
        Ok(())
    }

    /// Park every live target after a 429 `Retry-After` response.
    pub fn park_connection_targets(
        &self,
        session_id: &str,
        op_id: &str,
        retry_after_secs: f64,
    ) -> RpcResult<()> {
        let now = now_epoch_seconds();
        let mut inner = self.lock();
        let Some(op) = inner
            .connection_ops
            .get_mut(session_id)
            .filter(|op| op.op_id == op_id)
        else {
            return Err(unknown_op_err());
        };
        if op.is_settled() {
            return Ok(());
        }
        let wait = retry_after_secs
            .max(MIN_READ_SECONDS)
            .min(op.remaining_seconds(now));
        let until = now + wait;
        for target in &mut op.targets {
            if target.is_live() {
                target.next_read_at = until;
            }
        }
        Ok(())
    }

    /// Bounded read timeout clamped to `[1.0, 10.0]` seconds and the remaining
    /// operation deadline (`managed._MIN_READ_SECONDS` / `_MAX_READ_SECONDS`).
    pub fn connection_read_timeout(&self, session_id: &str, op_id: &str) -> Option<Duration> {
        let now = now_epoch_seconds();
        let inner = self.lock();
        let op = inner
            .connection_ops
            .get(session_id)
            .filter(|op| op.op_id == op_id && !op.is_settled())?;
        let secs = op
            .remaining_seconds(now)
            .clamp(MIN_READ_SECONDS, MAX_READ_SECONDS);
        Some(Duration::from_secs_f64(secs))
    }

    /// Compare-and-set settlement. Returns `true` only for the first caller.
    pub fn settle_connection_op(
        &self,
        session_id: &str,
        op_id: &str,
        reason: SettleReason,
    ) -> bool {
        let now = now_epoch_seconds();
        let mut inner = self.lock();
        let frame = {
            let Some(op) = inner
                .connection_ops
                .get_mut(session_id)
                .filter(|op| op.op_id == op_id)
            else {
                return false;
            };
            op.settle(reason, now).map(|snapshot| {
                let owner = op.owner;
                let payload = build_update_payload(session_id, snapshot, None);
                (
                    owner,
                    event_frame(CONNECTION_UPDATE_EVENT, session_id, payload),
                )
            })
        };
        if let Some((owner, text)) = frame {
            emit_to_owner_only(&inner, owner, session_id, text);
            true
        } else {
            false
        }
    }

    /// Settle with `SettleReason::AllResolved` if every target is resolved.
    pub fn settle_connection_op_if_all_resolved(&self, session_id: &str, op_id: &str) -> bool {
        let should_settle = self
            .lock()
            .connection_ops
            .get(session_id)
            .is_some_and(|op| op.op_id == op_id && !op.is_settled() && op.all_resolved());
        should_settle && self.settle_connection_op(session_id, op_id, SettleReason::AllResolved)
    }

    /// Model-facing result payload; pass `with_urls = false` on interactive turns
    /// so connect URLs and credentials never enter the tool transcript.
    pub fn connection_op_result(
        &self,
        session_id: &str,
        op_id: &str,
        with_urls: bool,
    ) -> Option<Value> {
        self.lock()
            .connection_ops
            .get(session_id)
            .filter(|op| op.op_id == op_id)
            .map(|op| op.result(with_urls))
    }

    /// Bounded card/status snapshot for the owning desktop peer.
    pub fn connection_op_snapshot(
        &self,
        session_id: &str,
        op_id: &str,
        with_urls: bool,
    ) -> Option<Value> {
        self.lock()
            .connection_ops
            .get(session_id)
            .filter(|op| op.op_id == op_id)
            .map(|op| op.snapshot(with_urls))
    }

    /// Composer text entered on a `display` card, if any.
    pub fn connection_op_said(&self, session_id: &str, op_id: &str) -> Option<String> {
        self.lock()
            .connection_ops
            .get(session_id)
            .filter(|op| op.op_id == op_id)
            .and_then(|op| op.said.clone())
    }

    /// Drain newly approved targets (and their in-memory credentials) once
    /// for delivery to the approved host installer.
    pub fn take_connection_approved(&self, session_id: &str, op_id: &str) -> Vec<ApprovedTarget> {
        let mut inner = self.lock();
        let Some(op) = inner
            .connection_ops
            .get_mut(session_id)
            .filter(|op| op.op_id == op_id)
        else {
            return Vec::new();
        };
        std::mem::take(&mut op.approved_queue)
    }

    /// Close and drop a connection operation, cancelling any remaining waiters.
    pub fn close_connection_op(&self, session_id: &str, op_id: &str) {
        let mut inner = self.lock();
        let matches = inner
            .connection_ops
            .get(session_id)
            .is_some_and(|op| op.op_id == op_id);
        if matches {
            cancel_session_op_locked(&mut inner, session_id, true, false);
        }
    }

    /// Wait up to `tick` (bounded by the operation deadline) for a wake signal
    /// or settlement/cancellation. Never holds the state lock across `.await`.
    pub async fn wait_connection_op_tick(
        &self,
        session_id: &str,
        op_id: &str,
        tick: Duration,
    ) -> WaitOutcome {
        let (handle, initial_settled, initial_reason, initial_remaining) = {
            let now = now_epoch_seconds();
            let inner = self.lock();
            let Some(op) = inner
                .connection_ops
                .get(session_id)
                .filter(|op| op.op_id == op_id)
            else {
                return WaitOutcome::Settled(SettleReason::Interrupt);
            };
            (
                op.handle(),
                op.is_settled(),
                op.settled_by,
                op.remaining_seconds(now),
            )
        };
        if initial_settled {
            return WaitOutcome::Settled(initial_reason.unwrap_or(SettleReason::Interrupt));
        }
        if initial_remaining <= 0.0 {
            self.settle_connection_op(session_id, op_id, SettleReason::Deadline);
            return WaitOutcome::Settled(SettleReason::Deadline);
        }
        let sleep_for = tick.min(Duration::from_secs_f64(initial_remaining));
        let mut settled_rx = handle.settled_rx;
        let outcome = tokio::select! {
            _ = tokio::time::sleep(sleep_for) => WaitOutcome::Tick,
            _ = handle.wake.notified() => WaitOutcome::Woken,
            _ = settled_rx.changed() => WaitOutcome::Tick,
        };
        let (settled, reason, remaining) = {
            let now = now_epoch_seconds();
            let inner = self.lock();
            match inner
                .connection_ops
                .get(session_id)
                .filter(|op| op.op_id == op_id)
            {
                Some(op) => (op.is_settled(), op.settled_by, op.remaining_seconds(now)),
                None => (true, Some(SettleReason::Interrupt), 0.0),
            }
        };
        if settled {
            return WaitOutcome::Settled(reason.unwrap_or(SettleReason::Interrupt));
        }
        if remaining <= 0.0 {
            self.settle_connection_op(session_id, op_id, SettleReason::Deadline);
            return WaitOutcome::Settled(SettleReason::Deadline);
        }
        outcome
    }

    #[cfg(test)]
    pub(crate) fn set_connection_op_deadline_for_test(
        &self,
        session_id: &str,
        op_id: &str,
        deadline_at: f64,
    ) {
        if let Some(op) = self
            .lock()
            .connection_ops
            .get_mut(session_id)
            .filter(|op| op.op_id == op_id)
        {
            op.deadline_at = deadline_at;
        }
    }

    /// RPC handler for `connection.respond`.
    pub(crate) fn respond_connection_op(
        &self,
        caller: Option<PeerId>,
        params: &Map<String, Value>,
    ) -> RpcResult<Value> {
        let now = now_epoch_seconds();
        let mut pending_frames: Vec<(PeerId, String, String)> = Vec::new();
        let mut settled_now = false;
        let mut inner = self.lock();
        {
            let (op, session_id) =
                authorize_op(&mut inner, caller, self.profile.as_deref(), params)?;
            let answer = parse_answer(params.get("result"))?;
            if op.is_settled() {
                // Replayed reply after settlement: leave frozen state untouched,
                // never mint, retry, install, or store credentials again.
                return Ok(json!({"status": "ok", "settled": false}));
            }
            if op.kind == ConnectionOpKind::Display {
                if !answer.targets.is_empty() {
                    return Err(invalid_answer_err("Display card accepts no targets."));
                }
                if let Some(said) = answer.said {
                    op.said = Some(said);
                }
                if op.said.is_some() || answer.settled_by == Some(SettleReason::Continue) {
                    if let Some(snapshot) = op.settle(SettleReason::Continue, now) {
                        settled_now = true;
                        let payload = build_update_payload(&session_id, snapshot, None);
                        pending_frames.push((
                            op.owner,
                            session_id.clone(),
                            event_frame(CONNECTION_UPDATE_EVENT, &session_id, payload),
                        ));
                    }
                } else {
                    op.wake_now();
                }
            } else {
                // Validate every target name before mutating any row.
                for entry in &answer.targets {
                    if op.target_index(&entry.name).is_none() {
                        return Err(invalid_answer_err("Connection answer is invalid."));
                    }
                }
                let mut changed = false;
                for entry in answer.targets {
                    let Some(idx) = op.target_index(&entry.name) else {
                        continue;
                    };
                    match entry.status {
                        AnswerStatus::Skipped => {
                            let from = op.targets[idx].state;
                            // Replayed skip or already resolved row: ignore cleanly.
                            if matches!(
                                from,
                                TargetState::Skipped
                                    | TargetState::Connected
                                    | TargetState::NotConnected
                            ) {
                                continue;
                            }
                            if allowed_transition(op.targets[idx].kind, from, TargetState::Skipped)
                                != Some(Actor::User)
                            {
                                continue;
                            }
                            let detail = {
                                let target = &mut op.targets[idx];
                                target.state = TargetState::Skipped;
                                target.connect_url = None;
                                if let Some(text) = entry.detail {
                                    target.detail = text;
                                }
                                target.detail.clone()
                            };
                            op.approved_queue.retain(|item| item.name != entry.name);
                            let change = json!({
                                "target": entry.name,
                                "from": from.as_str(),
                                "to": TargetState::Skipped.as_str(),
                                "actor": Actor::User.as_str(),
                                "detail": detail,
                            });
                            let snapshot = op.bump_snapshot(true);
                            let payload = build_update_payload(&session_id, snapshot, Some(change));
                            pending_frames.push((
                                op.owner,
                                session_id.clone(),
                                event_frame(CONNECTION_UPDATE_EVENT, &session_id, payload),
                            ));
                            changed = true;
                        }
                        AnswerStatus::Approved => {
                            let kind = op.targets[idx].kind;
                            let from = op.targets[idx].state;
                            // Connector rows cannot be moved or minted by card approval;
                            // skipped/initiated/connected/expired rows ignore replayed approval.
                            let actor = match (kind, from) {
                                (
                                    TargetKind::Mcp | TargetKind::Plugin | TargetKind::Skill,
                                    TargetState::Pending,
                                ) => Actor::BackendWatcher,
                                (
                                    TargetKind::Mcp | TargetKind::Plugin | TargetKind::Skill,
                                    TargetState::Failed,
                                ) => Actor::User,
                                _ => continue,
                            };
                            if allowed_transition(kind, from, TargetState::Initiated) != Some(actor)
                            {
                                continue;
                            }
                            let detail = {
                                let target = &mut op.targets[idx];
                                target.state = TargetState::Initiated;
                                if let Some(text) = &entry.detail {
                                    target.detail = text.clone();
                                }
                                target.detail.clone()
                            };
                            op.approved_queue.push(ApprovedTarget {
                                name: entry.name.clone(),
                                detail: entry.detail,
                                env: entry.env,
                            });
                            let change = json!({
                                "target": entry.name,
                                "from": from.as_str(),
                                "to": TargetState::Initiated.as_str(),
                                "actor": actor.as_str(),
                                "detail": detail,
                            });
                            let snapshot = op.bump_snapshot(true);
                            let payload = build_update_payload(&session_id, snapshot, Some(change));
                            pending_frames.push((
                                op.owner,
                                session_id.clone(),
                                event_frame(CONNECTION_UPDATE_EVENT, &session_id, payload),
                            ));
                            changed = true;
                        }
                    }
                }
                let reason = if op.all_resolved() {
                    Some(SettleReason::AllResolved)
                } else if answer.settled_by == Some(SettleReason::Continue) {
                    Some(SettleReason::Continue)
                } else {
                    None
                };
                if let Some(reason) = reason {
                    if let Some(snapshot) = op.settle(reason, now) {
                        settled_now = true;
                        let payload = build_update_payload(&session_id, snapshot, None);
                        pending_frames.push((
                            op.owner,
                            session_id.clone(),
                            event_frame(CONNECTION_UPDATE_EVENT, &session_id, payload),
                        ));
                    }
                } else if changed {
                    op.wake_now();
                }
            }
        }
        for (owner, session_id, frame) in pending_frames {
            emit_to_owner_only(&inner, owner, &session_id, frame);
        }
        Ok(json!({"status": "ok", "settled": settled_now}))
    }

    /// RPC handler for `connectors.operation.status`.
    pub(crate) fn connection_op_status(
        &self,
        caller: Option<PeerId>,
        params: &Map<String, Value>,
    ) -> RpcResult<Value> {
        let mut inner = self.lock();
        let (op, _) = authorize_op(&mut inner, caller, self.profile.as_deref(), params)?;
        Ok(op.snapshot(!op.is_settled()))
    }

    /// RPC handler for `connectors.operation.wake`.
    pub(crate) fn wake_connection_op(
        &self,
        caller: Option<PeerId>,
        params: &Map<String, Value>,
    ) -> RpcResult<Value> {
        let mut inner = self.lock();
        let (op, _) = authorize_op(&mut inner, caller, self.profile.as_deref(), params)?;
        if !op.is_settled() {
            op.wake_now();
        }
        Ok(json!({"status": "ok"}))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dispatch::dispatch_value_from;
    use tokio::sync::mpsc;

    fn session_with_desktop_owner(state: &AppState) -> (String, PeerId, mpsc::Receiver<String>) {
        let session = state.create_session(None, None, None, None, None, Vec::new());
        let (peer, frames) = state.register_peer_as(PeerKind::DesktopOperator);
        state.attach_session_owner(&session.session_id, peer);
        (session.session_id, peer, frames)
    }

    fn drain_frames(rx: &mut mpsc::Receiver<String>) -> Vec<Value> {
        let mut out = Vec::new();
        while let Ok(text) = rx.try_recv() {
            out.push(serde_json::from_str::<Value>(&text).unwrap());
        }
        out
    }

    #[test]
    fn connector_card_does_not_disclose_urls_to_tool_transcript() {
        let state = AppState::with_echo().with_profile("alpha");
        let (sid, owner, mut owner_frames) = session_with_desktop_owner(&state);
        let (_other, mut other_frames) = state.register_peer_as(PeerKind::DesktopOperator);

        let targets = vec![
            ConnectionTarget::new("gmail", TargetKind::Connector, TargetAction::Connect),
            ConnectionTarget::new("linear", TargetKind::Mcp, TargetAction::Enable),
        ];
        let handle = state
            .open_connection_op(&sid, targets, Some("call-1".to_owned()))
            .unwrap();
        let secret_url = "https://connect.example.test/authorize?nonce=secret-url-token";
        let secret_conn_id = "conn-vendor-private-42";
        assert!(
            state
                .transition_connection_target(
                    &sid,
                    &handle.op_id,
                    "gmail",
                    TargetState::Initiated,
                    Actor::BackendWatcher,
                    TargetUpdate {
                        connect_url: Some(secret_url.to_owned()),
                        connection_id: Some(secret_conn_id.to_owned()),
                        ..TargetUpdate::default()
                    },
                )
                .unwrap()
        );
        assert!(state.emit_connection_request(&sid, &handle.op_id));

        // Card transport receives the link; other peers receive nothing.
        let card_events = drain_frames(&mut owner_frames);
        assert!(
            card_events
                .iter()
                .any(|f| f["params"]["type"] == "connection.request"
                    && f.to_string().contains(secret_url)),
            "owning card must receive connection.request with link: {card_events:?}"
        );
        assert!(
            card_events
                .iter()
                .any(|f| f["params"]["type"] == "connection.update"
                    && f.to_string().contains(secret_url)),
            "owning card must receive connection.update with link: {card_events:?}"
        );
        assert!(drain_frames(&mut other_frames).is_empty());

        // Debug output never exposes connect_url or connection_id.
        let mut target_dbg =
            ConnectionTarget::new("gmail", TargetKind::Connector, TargetAction::Connect);
        target_dbg.connect_url = Some(secret_url.to_owned());
        target_dbg.connection_id = Some(secret_conn_id.to_owned());
        let dbg_text = format!("{target_dbg:?}");
        assert!(!dbg_text.contains(secret_url));
        assert!(!dbg_text.contains(secret_conn_id));

        // Unsettled transcript never carries connect_url or connection_id.
        let open_transcript = state
            .connection_op_result(&sid, &handle.op_id, false)
            .unwrap();
        let open_rendered = open_transcript.to_string();
        assert!(!open_rendered.contains(secret_url), "{open_rendered}");
        assert!(!open_rendered.contains("connect_url"), "{open_rendered}");
        assert!(!open_rendered.contains(secret_conn_id), "{open_rendered}");
        assert!(!open_rendered.contains("connection_id"), "{open_rendered}");

        // Replay ring never contains connection events or secret URLs.
        let replay = state.events_since(&sid, 0).unwrap();
        for ev in &replay.events {
            let text = ev.to_string();
            assert!(!text.contains(secret_url), "{text}");
            assert!(!text.contains(secret_conn_id), "{text}");
            assert_ne!(ev["type"], json!("connection.request"));
            assert_ne!(ev["type"], json!("connection.update"));
        }

        // Submitted env credentials never leak into events, status, transcript, or Debug.
        let secret_env_val = "ephemeral-secret-credential-value";
        let reply = dispatch_value_from(
            &state,
            Some(owner),
            &json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "connection.respond",
                "params": {
                    "owner": {"type": "session", "session_id": sid},
                    "op_id": handle.op_id,
                    "profile": "alpha",
                    "result": {
                        "targets": [{
                            "name": "linear",
                            "status": "approved",
                            "env": {"API_KEY": secret_env_val},
                        }]
                    }
                }
            }),
        )
        .unwrap();
        assert_eq!(reply["result"], json!({"status": "ok", "settled": false}));
        let after_env_frames = drain_frames(&mut owner_frames);
        for frame in &after_env_frames {
            assert!(!frame.to_string().contains(secret_env_val), "{frame}");
        }
        let status = dispatch_value_from(
            &state,
            Some(owner),
            &json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "connectors.operation.status",
                "params": {
                    "owner": {"type": "session", "session_id": sid},
                    "op_id": handle.op_id,
                    "profile": "alpha",
                }
            }),
        )
        .unwrap();
        assert!(!status.to_string().contains(secret_env_val));
        let approved = state.take_connection_approved(&sid, &handle.op_id);
        assert_eq!(approved.len(), 1);
        assert!(!format!("{approved:?}").contains(secret_env_val));
        assert!(format!("{approved:?}").contains("API_KEY"));
        let env_map = approved
            .into_iter()
            .next()
            .unwrap()
            .env
            .unwrap()
            .into_inner();
        assert_eq!(
            env_map.get("API_KEY").map(String::as_str),
            Some(secret_env_val)
        );

        // After settling, the tool transcript shows only settled target states and no URLs.
        assert!(
            state
                .transition_connection_target(
                    &sid,
                    &handle.op_id,
                    "gmail",
                    TargetState::Connected,
                    Actor::BackendWatcher,
                    TargetUpdate::default(),
                )
                .unwrap()
        );
        assert!(state.settle_connection_op(&sid, &handle.op_id, SettleReason::Continue));
        let settled = state
            .connection_op_result(&sid, &handle.op_id, false)
            .unwrap();
        let settled_text = settled.to_string();
        assert!(!settled_text.contains(secret_url), "{settled_text}");
        assert!(!settled_text.contains("connect_url"), "{settled_text}");
        assert!(!settled_text.contains(secret_conn_id), "{settled_text}");
        assert!(!settled_text.contains(secret_env_val), "{settled_text}");
        assert_eq!(settled["targets"][0]["state"], json!("connected"));
        assert_eq!(settled["targets"][1]["state"], json!("not_connected"));
        assert!(state.events_since(&sid, 0).unwrap().events.is_empty());
    }

    #[test]
    fn connector_card_wrong_owner_refused() {
        let state = AppState::with_echo().with_profile("alpha");
        let (sid, owner, _owner_frames) = session_with_desktop_owner(&state);
        let (second_desktop, _second_frames) = state.register_peer_as(PeerKind::DesktopOperator);
        let (legacy_peer, _legacy_frames) = state.register_peer_as(PeerKind::Legacy);

        let handle = state
            .open_connection_op(
                &sid,
                vec![ConnectionTarget::new(
                    "gmail",
                    TargetKind::Connector,
                    TargetAction::Connect,
                )],
                None,
            )
            .unwrap();

        let calls = [
            (
                "connection.respond",
                json!({
                    "owner": {"type": "session", "session_id": sid},
                    "op_id": handle.op_id,
                    "result": {"targets": [{"name": "gmail", "status": "skipped"}]},
                }),
            ),
            (
                "connectors.operation.status",
                json!({
                    "owner": {"type": "session", "session_id": sid},
                    "op_id": handle.op_id,
                }),
            ),
            (
                "connectors.operation.wake",
                json!({
                    "owner": {"type": "session", "session_id": sid},
                    "op_id": handle.op_id,
                }),
            ),
        ];

        for (method, params) in &calls {
            for wrong_caller in [Some(second_desktop), Some(legacy_peer), None] {
                let reply = dispatch_value_from(
                    &state,
                    wrong_caller,
                    &json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}),
                )
                .unwrap();
                assert_eq!(
                    reply["error"]["code"],
                    json!(4009),
                    "{method} must refuse caller {wrong_caller:?}: {reply}"
                );
            }

            // Wrong profile param refused.
            let mut wrong_profile = params.clone();
            wrong_profile["profile"] = json!("beta");
            let reply = dispatch_value_from(
                &state,
                Some(owner),
                &json!({"jsonrpc": "2.0", "id": 2, "method": method, "params": wrong_profile}),
            )
            .unwrap();
            assert_eq!(reply["error"]["code"], json!(-32602), "{method}: {reply}");

            // Account owner cannot touch a session operation.
            let mut account_owner = params.clone();
            account_owner["owner"] = json!({"type": "account"});
            let reply = dispatch_value_from(
                &state,
                Some(owner),
                &json!({"jsonrpc": "2.0", "id": 3, "method": method, "params": account_owner}),
            )
            .unwrap();
            assert_eq!(reply["error"]["code"], json!(4009), "{method}: {reply}");

            // Wrong op_id refused for the owning peer.
            let mut wrong_op = params.clone();
            wrong_op["op_id"] = json!("wrong-op-id");
            let reply = dispatch_value_from(
                &state,
                Some(owner),
                &json!({"jsonrpc": "2.0", "id": 4, "method": method, "params": wrong_op}),
            )
            .unwrap();
            assert_eq!(reply["error"]["code"], json!(4004), "{method}: {reply}");
        }

        // Owning peer on the served profile succeeds and sees the untouched target.
        let ok_status = dispatch_value_from(
            &state,
            Some(owner),
            &json!({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "connectors.operation.status",
                "params": {
                    "owner": {"type": "session", "session_id": sid},
                    "op_id": handle.op_id,
                    "profile": "alpha",
                }
            }),
        )
        .unwrap();
        assert_eq!(ok_status["result"]["targets"][0]["state"], json!("pending"));
    }

    #[tokio::test]
    async fn connector_card_resolves_once_on_continue_or_timeout() {
        // Case 1: duplicate/replayed replies do not retry skipped targets,
        // repeat installs, mint links, or re-settle after Continue.
        let state = AppState::with_echo();
        let (sid, owner, mut owner_frames) = session_with_desktop_owner(&state);
        let handle = state
            .open_connection_op(
                &sid,
                vec![
                    ConnectionTarget::new("gmail", TargetKind::Connector, TargetAction::Connect),
                    ConnectionTarget::new("linear", TargetKind::Mcp, TargetAction::Enable),
                ],
                None,
            )
            .unwrap();
        state
            .transition_connection_target(
                &sid,
                &handle.op_id,
                "gmail",
                TargetState::Initiated,
                Actor::BackendWatcher,
                TargetUpdate {
                    connect_url: Some("https://connect.example.test/gmail".to_owned()),
                    ..TargetUpdate::default()
                },
            )
            .unwrap();
        let _ = drain_frames(&mut owner_frames);

        // Card approval on a connector never mints or moves state.
        let approve_conn = dispatch_value_from(
            &state,
            Some(owner),
            &json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "connection.respond",
                "params": {
                    "owner": {"type": "session", "session_id": sid},
                    "op_id": handle.op_id,
                    "result": {"targets": [{"name": "gmail", "status": "approved"}]}
                }
            }),
        )
        .unwrap();
        assert_eq!(
            approve_conn["result"],
            json!({"status": "ok", "settled": false})
        );
        assert!(drain_frames(&mut owner_frames).is_empty());

        // First approval on pending MCP moves it to initiated and queues once.
        let approve_mcp = dispatch_value_from(
            &state,
            Some(owner),
            &json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "connection.respond",
                "params": {
                    "owner": {"type": "session", "session_id": sid},
                    "op_id": handle.op_id,
                    "result": {
                        "targets": [{
                            "name": "linear",
                            "status": "approved",
                            "env": {"TOKEN": "once-only"}
                        }]
                    }
                }
            }),
        )
        .unwrap();
        assert_eq!(
            approve_mcp["result"],
            json!({"status": "ok", "settled": false})
        );
        assert_eq!(state.take_connection_approved(&sid, &handle.op_id).len(), 1);
        assert!(
            state
                .take_connection_approved(&sid, &handle.op_id)
                .is_empty()
        );

        // Replayed approval on already-initiated MCP does not repeat install.
        let replay_mcp = dispatch_value_from(
            &state,
            Some(owner),
            &json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "connection.respond",
                "params": {
                    "owner": {"type": "session", "session_id": sid},
                    "op_id": handle.op_id,
                    "result": {"targets": [{"name": "linear", "status": "approved"}]}
                }
            }),
        )
        .unwrap();
        assert_eq!(
            replay_mcp["result"],
            json!({"status": "ok", "settled": false})
        );
        assert!(
            state
                .take_connection_approved(&sid, &handle.op_id)
                .is_empty()
        );

        // Skipping gmail while the op is open cannot be undone by a later approval.
        let skip_gmail = dispatch_value_from(
            &state,
            Some(owner),
            &json!({
                "jsonrpc": "2.0",
                "id": 31,
                "method": "connection.respond",
                "params": {
                    "owner": {"type": "session", "session_id": sid},
                    "op_id": handle.op_id,
                    "result": {"targets": [{"name": "gmail", "status": "skipped"}]}
                }
            }),
        )
        .unwrap();
        assert_eq!(
            skip_gmail["result"],
            json!({"status": "ok", "settled": false})
        );
        let _ = drain_frames(&mut owner_frames);
        let retry_skipped = dispatch_value_from(
            &state,
            Some(owner),
            &json!({
                "jsonrpc": "2.0",
                "id": 32,
                "method": "connection.respond",
                "params": {
                    "owner": {"type": "session", "session_id": sid},
                    "op_id": handle.op_id,
                    "result": {"targets": [{"name": "gmail", "status": "approved"}]}
                }
            }),
        )
        .unwrap();
        assert_eq!(
            retry_skipped["result"],
            json!({"status": "ok", "settled": false})
        );
        assert!(drain_frames(&mut owner_frames).is_empty());

        // Wake RPC notifies the open operation waiter promptly.
        let wake_reply = dispatch_value_from(
            &state,
            Some(owner),
            &json!({
                "jsonrpc": "2.0",
                "id": 33,
                "method": "connectors.operation.wake",
                "params": {
                    "owner": {"type": "session", "session_id": sid},
                    "op_id": handle.op_id
                }
            }),
        )
        .unwrap();
        assert_eq!(wake_reply["result"], json!({"status": "ok"}));
        let woken = state
            .wait_connection_op_tick(&sid, &handle.op_id, Duration::from_secs(5))
            .await;
        assert_eq!(woken, WaitOutcome::Woken);

        // Settle via Continue; first reply settles once.
        let settle_reply = dispatch_value_from(
            &state,
            Some(owner),
            &json!({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "connection.respond",
                "params": {
                    "owner": {"type": "session", "session_id": sid},
                    "op_id": handle.op_id,
                    "result": {
                        "targets": [{"name": "gmail", "status": "skipped"}],
                        "settled_by": "continue"
                    }
                }
            }),
        )
        .unwrap();
        assert_eq!(
            settle_reply["result"],
            json!({"status": "ok", "settled": true})
        );
        let seq_after_settle = state
            .connection_op_snapshot(&sid, &handle.op_id, false)
            .unwrap()["seq"]
            .as_u64()
            .unwrap();
        let _ = drain_frames(&mut owner_frames);

        // Replayed reply after settlement returns settled: false and changes nothing.
        let replay_after = dispatch_value_from(
            &state,
            Some(owner),
            &json!({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "connection.respond",
                "params": {
                    "owner": {"type": "session", "session_id": sid},
                    "op_id": handle.op_id,
                    "result": {
                        "targets": [{"name": "gmail", "status": "approved"}],
                        "settled_by": "continue"
                    }
                }
            }),
        )
        .unwrap();
        assert_eq!(
            replay_after["result"],
            json!({"status": "ok", "settled": false})
        );
        assert!(drain_frames(&mut owner_frames).is_empty());
        let snap = state
            .connection_op_snapshot(&sid, &handle.op_id, false)
            .unwrap();
        assert_eq!(snap["seq"], json!(seq_after_settle));
        assert_eq!(snap["targets"][0]["state"], json!("skipped"));
        assert_eq!(snap["targets"][1]["state"], json!("not_connected"));
        assert!(snap["targets"][0].get("connect_url").is_none());

        // Case 2: deadline timeout settles cleanly and ignores later replies.
        let handle_timeout = state
            .open_connection_op(
                &sid,
                vec![ConnectionTarget::new(
                    "notion",
                    TargetKind::Connector,
                    TargetAction::Connect,
                )],
                None,
            )
            .unwrap();
        state.set_connection_op_deadline_for_test(
            &sid,
            &handle_timeout.op_id,
            now_epoch_seconds() - 1.0,
        );
        let outcome = state
            .wait_connection_op_tick(&sid, &handle_timeout.op_id, Duration::from_secs(5))
            .await;
        assert_eq!(outcome, WaitOutcome::Settled(SettleReason::Deadline));
        let timed_out_snap = state
            .connection_op_snapshot(&sid, &handle_timeout.op_id, false)
            .unwrap();
        assert_eq!(timed_out_snap["settled_by"], json!("deadline"));
        assert_eq!(
            timed_out_snap["targets"][0]["state"],
            json!("not_connected")
        );
        let late = dispatch_value_from(
            &state,
            Some(owner),
            &json!({
                "jsonrpc": "2.0",
                "id": 6,
                "method": "connection.respond",
                "params": {
                    "owner": {"type": "session", "session_id": sid},
                    "op_id": handle_timeout.op_id,
                    "result": {
                        "targets": [{"name": "notion", "status": "skipped"}],
                        "settled_by": "continue"
                    }
                }
            }),
        )
        .unwrap();
        assert_eq!(late["result"], json!({"status": "ok", "settled": false}));

        // Case 3: disconnect cancels outstanding waiters immediately.
        let handle_cancel = state
            .open_connection_op(
                &sid,
                vec![ConnectionTarget::new(
                    "slack",
                    TargetKind::Connector,
                    TargetAction::Connect,
                )],
                None,
            )
            .unwrap();
        let waiter_state = state.clone();
        let waiter_sid = sid.clone();
        let waiter_op = handle_cancel.op_id.clone();
        let waiter = tokio::spawn(async move {
            waiter_state
                .wait_connection_op_tick(&waiter_sid, &waiter_op, Duration::from_secs(10))
                .await
        });
        tokio::task::yield_now().await;
        state.unregister_peer(owner);
        let cancel_outcome = tokio::time::timeout(Duration::from_secs(2), waiter)
            .await
            .expect("waiter must exit promptly on disconnect")
            .unwrap();
        assert_eq!(
            cancel_outcome,
            WaitOutcome::Settled(SettleReason::Interrupt)
        );
    }
}
