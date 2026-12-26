//! Buzz adapter (Nostr-based communities via the external `buzz` CLI).
//!
//! The `buzz` binary stays an external process: sends shell out to
//! `buzz messages send --channel <id> --content -` with the message on
//! stdin and an optional `--reply-to`, exactly like Python. The CLI
//! invocation sits behind [`BuzzCliTransport`] so tests inject a fake.
//! Inbound normalisation covers the Python dispatch kinds (9 chat,
//! 45001 forum post, 45003 forum comment): self-echoes and other kinds
//! are dropped; the signed-event verification Python relies on the
//! relay/CLI for is out of scope here (see unresolved).

use crate::common::{Inbox, json_str_nonempty, malformed, now_unix_secs, resolve_setting};
use async_trait::async_trait;
use hermes_gateway::messaging::{Event, Kind, Route};
use hermes_gateway::{AdapterError, InboundMessage, OutboundMessage, PlatformAdapter, ReceiptId};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Platform id for this adapter.
pub const PLATFORM: &str = "buzz";

/// Chat message kind.
pub const CHAT_KIND: i64 = 9;

/// Event kinds dispatched to the agent (Python `_DISPATCH_KINDS`).
pub const DISPATCH_KINDS: &[i64] = &[9, 45001, 45003];

/// Default batch size passed to `buzz messages get --limit`.
pub const POLL_BATCH_LIMIT: usize = 50;

/// Maximum number of seen event ids retained per channel cursor.
pub const MAX_SEEN_IDS: usize = 500;

/// Capacity of the async event queue fed by the poll worker.
const EVENT_QUEUE_CAPACITY: usize = 1000;

/// Callback invoked whenever a settled contiguous cursor prefix must be persisted.
pub type CursorPersistFn = Arc<dyn Fn(&str) -> Result<(), String> + Send + Sync>;

/// Returns `true` iff `s` is exactly 64 ASCII hexadecimal characters.
pub fn is_hex64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Persisted cursor entry for one Buzz channel.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct ChannelCursor {
    /// Inclusive timestamp passed to `buzz messages get --since`.
    pub last_ts: i64,
    /// Recently processed lowercase event ids (capped at [`MAX_SEEN_IDS`]).
    #[serde(default)]
    pub seen: Vec<String>,
}

/// Per-channel cursor store (`{"<channel>":{"last_ts":101,"seen":["<id>"]}}`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct BuzzCursorStore {
    channels: BTreeMap<String, ChannelCursor>,
}

impl BuzzCursorStore {
    /// Deserialize from the persisted JSON map format.
    pub fn from_json(raw: &str) -> Result<Self, String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Ok(Self::default());
        }
        let mut channels = serde_json::from_str::<BTreeMap<String, ChannelCursor>>(trimmed)
            .map_err(|_| "invalid buzz cursor JSON".to_owned())?;
        for cursor in channels.values_mut() {
            let mut normalized = Vec::with_capacity(cursor.seen.len().min(MAX_SEEN_IDS));
            for id in cursor.seen.drain(..) {
                let id_lower = id.trim().to_ascii_lowercase();
                if id_lower.is_empty() || normalized.iter().any(|existing| existing == &id_lower) {
                    continue;
                }
                normalized.push(id_lower);
            }
            if normalized.len() > MAX_SEEN_IDS {
                let excess = normalized.len() - MAX_SEEN_IDS;
                normalized.drain(0..excess);
            }
            cursor.seen = normalized;
        }
        Ok(Self { channels })
    }

    /// Serialize to the persisted JSON map format.
    pub fn to_json(&self) -> Result<String, String> {
        serde_json::to_string(&self.channels)
            .map_err(|_| "failed to serialize buzz cursors".to_owned())
    }

    /// Cursor for `channel_id`, if this channel has been seeded.
    pub fn get(&self, channel_id: &str) -> Option<&ChannelCursor> {
        self.channels.get(channel_id)
    }

    /// Whether `channel_id` has already been seeded.
    pub fn has_channel(&self, channel_id: &str) -> bool {
        self.channels.contains_key(channel_id)
    }

    /// Mark `channel_id` as seeded without advancing past any message.
    pub fn ensure_channel(&mut self, channel_id: &str) {
        self.channels.entry(channel_id.to_owned()).or_default();
    }

    /// Whether `(created_at, event_id)` is already covered by the channel cursor.
    pub fn is_seen(&self, channel_id: &str, created_at: i64, event_id: &str) -> bool {
        let Some(cursor) = self.channels.get(channel_id) else {
            return false;
        };
        if created_at < cursor.last_ts {
            return true;
        }
        let id_lower = event_id.to_ascii_lowercase();
        cursor.seen.iter().any(|seen| seen == &id_lower)
    }

    /// Record `(created_at, event_id)` as durably processed for `channel_id`.
    pub fn record(&mut self, channel_id: &str, created_at: i64, event_id: &str) {
        let entry = self.channels.entry(channel_id.to_owned()).or_default();
        if created_at > entry.last_ts {
            entry.last_ts = created_at;
        }
        let id_lower = event_id.to_ascii_lowercase();
        if !id_lower.is_empty() && !entry.seen.iter().any(|seen| seen == &id_lower) {
            entry.seen.push(id_lower);
            if entry.seen.len() > MAX_SEEN_IDS {
                let excess = entry.seen.len() - MAX_SEEN_IDS;
                entry.seen.drain(0..excess);
            }
        }
    }
}

/// Polling, addressing, and cursor options for [`BuzzAdapter`].
#[derive(Clone)]
pub struct BuzzPollOptions {
    /// Channel ids to poll; empty polls all joined channels from `channels list`.
    pub channels: Vec<String>,
    /// Delay between poll cycles (clamped to at least 1 second).
    pub poll_interval: Duration,
    /// Require mention or native `p`-tag addressing in non-DM channels.
    pub require_mention: bool,
    /// Optional case-insensitive mention strings checked on message content.
    pub mention_patterns: Vec<String>,
    /// Optional nonsecret self pubkey (64-hex); mismatches against `users get` are rejected.
    pub self_pubkey: Option<String>,
    /// Restored cursor state loaded from disk before polling begins.
    pub initial_cursors: BuzzCursorStore,
    /// Persistence callback invoked whenever a contiguous cursor prefix settles.
    pub persist_cursors: Option<CursorPersistFn>,
}

impl Default for BuzzPollOptions {
    fn default() -> Self {
        Self {
            channels: Vec::new(),
            poll_interval: Duration::from_secs(4),
            require_mention: true,
            mention_patterns: Vec::new(),
            self_pubkey: None,
            initial_cursors: BuzzCursorStore::default(),
            persist_cursors: None,
        }
    }
}

struct EventQueue {
    state: Mutex<EventQueueState>,
    capacity: usize,
    changed: tokio::sync::Notify,
}

struct EventQueueState {
    queue: VecDeque<Event>,
    closed: bool,
}

impl EventQueue {
    fn new(capacity: usize) -> Self {
        Self {
            state: Mutex::new(EventQueueState {
                queue: VecDeque::new(),
                closed: false,
            }),
            capacity: capacity.max(1),
            changed: tokio::sync::Notify::new(),
        }
    }

    fn push(&self, event: Event) -> bool {
        {
            let mut state = self.state.lock().expect("event queue lock");
            if state.closed {
                return false;
            }
            while state.queue.len() >= self.capacity {
                state.queue.pop_front();
            }
            state.queue.push_back(event);
        }
        self.changed.notify_one();
        true
    }

    async fn next(&self) -> Option<Event> {
        loop {
            let notified = self.changed.notified();
            tokio::pin!(notified);
            let _ = notified.as_mut().enable();
            {
                let mut state = self.state.lock().expect("event queue lock");
                if let Some(event) = state.queue.pop_front() {
                    return Some(event);
                }
                if state.closed {
                    return None;
                }
            }
            notified.await;
        }
    }

    fn close(&self) {
        {
            let mut state = self.state.lock().expect("event queue lock");
            state.closed = true;
        }
        self.changed.notify_waiters();
    }

    fn clear(&self) {
        self.state.lock().expect("event queue lock").queue.clear();
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PendingOutcome {
    Awaiting,
    Ignored,
    Accepted,
    Rejected,
}

struct PendingEntry {
    event_id: String,
    created_at: i64,
    outcome: PendingOutcome,
}

struct CursorState {
    store: BuzzCursorStore,
    pending: HashMap<String, VecDeque<PendingEntry>>,
    version: u64,
    persisted_version: u64,
}

impl CursorState {
    fn new(store: BuzzCursorStore) -> Self {
        Self {
            store,
            pending: HashMap::new(),
            version: 0,
            persisted_version: 0,
        }
    }

    fn is_tracked(&self, channel_id: &str, created_at: i64, event_id: &str) -> bool {
        if self.store.is_seen(channel_id, created_at, event_id) {
            return true;
        }
        let id_lower = event_id.to_ascii_lowercase();
        self.pending
            .get(channel_id)
            .is_some_and(|queue| queue.iter().any(|entry| entry.event_id == id_lower))
    }

    fn push_pending(
        &mut self,
        channel_id: &str,
        created_at: i64,
        event_id: &str,
        outcome: PendingOutcome,
    ) {
        self.pending
            .entry(channel_id.to_owned())
            .or_default()
            .push_back(PendingEntry {
                event_id: event_id.to_ascii_lowercase(),
                created_at,
                outcome,
            });
    }

    fn mark_settled(&mut self, event_id: &str, accepted: bool) {
        let id_lower = event_id.to_ascii_lowercase();
        let next_outcome = if accepted {
            PendingOutcome::Accepted
        } else {
            PendingOutcome::Rejected
        };
        for queue in self.pending.values_mut() {
            if let Some(entry) = queue.iter_mut().find(|entry| entry.event_id == id_lower) {
                entry.outcome = next_outcome;
                break;
            }
        }
    }

    fn flush_prefixes(&mut self) -> Option<(u64, String)> {
        for (channel_id, queue) in &mut self.pending {
            while let Some(front) = queue.front()
                && matches!(
                    front.outcome,
                    PendingOutcome::Ignored | PendingOutcome::Accepted
                )
            {
                if let Some(entry) = queue.pop_front() {
                    self.store
                        .record(channel_id, entry.created_at, &entry.event_id);
                    self.version += 1;
                }
            }
        }
        self.pending.retain(|_, queue| !queue.is_empty());
        if self.version == self.persisted_version {
            return None;
        }
        self.store.to_json().ok().map(|json| (self.version, json))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct DiscoveredChannel {
    id: String,
    is_dm: bool,
}

fn parse_self_pubkey(stdout: &str) -> Result<String, &'static str> {
    let data =
        serde_json::from_str::<Value>(stdout.trim()).map_err(|_| "invalid users get JSON")?;
    let candidate = data
        .get("pubkey")
        .or_else(|| data.get("public_key"))
        .or_else(|| data.get("user").and_then(|u| u.get("pubkey")))
        .or_else(|| data.get("data").and_then(|d| d.get("pubkey")))
        .and_then(Value::as_str)
        .map(str::trim)
        .ok_or("missing pubkey in users get response")?;
    if !is_hex64(candidate) {
        return Err("invalid 64-hex pubkey in users get response");
    }
    Ok(candidate.to_ascii_lowercase())
}

fn parse_channels_list(stdout: &str) -> Result<Vec<DiscoveredChannel>, &'static str> {
    let data =
        serde_json::from_str::<Value>(stdout.trim()).map_err(|_| "invalid channels list JSON")?;
    let items = if let Some(arr) = data.as_array() {
        arr
    } else if let Some(arr) = data
        .get("channels")
        .or_else(|| data.get("items"))
        .or_else(|| data.get("data"))
        .and_then(Value::as_array)
    {
        arr
    } else {
        return Err("invalid channels list shape");
    };
    let mut out = Vec::new();
    for item in items {
        let Some(obj) = item.as_object() else {
            continue;
        };
        let Some(id) = obj
            .get("id")
            .or_else(|| obj.get("channel_id"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };
        let is_dm = obj.get("is_dm").and_then(Value::as_bool) == Some(true)
            || obj.get("dm").and_then(Value::as_bool) == Some(true)
            || obj
                .get("type")
                .or_else(|| obj.get("kind"))
                .or_else(|| obj.get("channel_type"))
                .and_then(Value::as_str)
                .is_some_and(|t| {
                    matches!(
                        t.trim().to_ascii_lowercase().as_str(),
                        "dm" | "direct" | "direct_message"
                    )
                });
        if !out.iter().any(|ch: &DiscoveredChannel| ch.id == id) {
            out.push(DiscoveredChannel {
                id: id.to_owned(),
                is_dm,
            });
        }
    }
    Ok(out)
}

fn parse_messages_list(stdout: &str) -> Result<Vec<Value>, &'static str> {
    let data =
        serde_json::from_str::<Value>(stdout.trim()).map_err(|_| "invalid messages get JSON")?;
    if let Some(arr) = data.as_array() {
        return Ok(arr.clone());
    }
    if let Some(arr) = data
        .get("messages")
        .or_else(|| data.get("events"))
        .or_else(|| data.get("data"))
        .and_then(Value::as_array)
    {
        return Ok(arr.clone());
    }
    Err("invalid messages get shape")
}

fn is_reaction_only(event: &Value) -> bool {
    event.get("is_reaction").and_then(Value::as_bool) == Some(true)
        || event.get("reaction_only").and_then(Value::as_bool) == Some(true)
        || event
            .get("role")
            .and_then(Value::as_str)
            .is_some_and(|r| r.trim().eq_ignore_ascii_case("reaction_only"))
}

fn is_addressed(event: &Value, bot_pubkey: &str, mention_patterns: &[String]) -> bool {
    if let Some(tags) = event.get("tags").and_then(Value::as_array) {
        for tag in tags {
            if let Some(parts) = tag.as_array()
                && parts.first().and_then(Value::as_str) == Some("p")
                && parts
                    .get(1)
                    .and_then(Value::as_str)
                    .is_some_and(|pk| pk.trim().eq_ignore_ascii_case(bot_pubkey))
            {
                return true;
            }
        }
    }
    if let Some(content) = event.get("content").and_then(Value::as_str) {
        let lower = content.to_ascii_lowercase();
        if lower.contains(&bot_pubkey.to_ascii_lowercase()) {
            return true;
        }
        for pattern in mention_patterns {
            let trimmed = pattern.trim();
            if !trimmed.is_empty() && lower.contains(&trimmed.to_ascii_lowercase()) {
                return true;
            }
        }
    }
    false
}

struct StrictCliEvent {
    id: String,
    pubkey: String,
    kind: i64,
    created_at: i64,
    content: String,
    raw: Value,
}

fn parse_strict_cli_event(raw: Value) -> Option<StrictCliEvent> {
    if !raw.is_object() {
        return None;
    }
    let id = raw.get("id").and_then(Value::as_str).map(str::trim)?;
    let pubkey = raw.get("pubkey").and_then(Value::as_str).map(str::trim)?;
    if !is_hex64(id) || !is_hex64(pubkey) {
        return None;
    }
    let created_at = raw.get("created_at").and_then(Value::as_i64).unwrap_or(0);
    if created_at < 0 {
        return None;
    }
    let kind = raw.get("kind").and_then(Value::as_i64).unwrap_or(0);
    let content = raw
        .get("content")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    Some(StrictCliEvent {
        id: id.to_ascii_lowercase(),
        pubkey: pubkey.to_ascii_lowercase(),
        kind,
        created_at,
        content,
        raw,
    })
}

/// Output of one CLI invocation.
#[derive(Debug, Clone, PartialEq)]
pub struct CliOutput {
    /// Process exit code.
    pub code: i32,
    /// Captured stdout.
    pub stdout: String,
    /// Captured stderr.
    pub stderr: String,
}

/// External buzz CLI seam: runs the binary with args and stdin text.
#[async_trait]
pub trait BuzzCliTransport: Send + Sync {
    /// Run the CLI once. `Err` means the process could not be spawned.
    async fn run(&self, args: &[String], stdin: &str) -> Result<CliOutput, String>;
}

/// Scoped-transport deadline covering stdin write, both output
/// drains and the final wait (plan P03-15a).
const SCOPED_DEADLINE: Duration = Duration::from_secs(30);

/// Per-stream output cap for the scoped transport (1 MiB).
const MAX_SCOPED_OUTPUT_BYTES: usize = 1024 * 1024;

const ERR_BUZZ_SPAWN: &str = "buzz CLI spawn failed";
const ERR_BUZZ_TIMEOUT: &str = "buzz CLI timed out";
const ERR_BUZZ_OUTPUT_LIMIT: &str = "buzz CLI output exceeded 1 MiB limit";
const ERR_BUZZ_FAILED: &str = "buzz CLI failed";

/// Credentials and endpoint handed to a scoped child through its
/// environment only (Python `_resolve_private_key`/`_resolve_auth_tag`
/// values, resolved by the caller).
struct ScopedBuzzEnv {
    relay: String,
    key: String,
    auth_tag: Option<String>,
}

/// Production transport spawning the real `buzz` binary from
/// `BUZZ_CLI_PATH` (or `buzz` on PATH).
pub struct CommandBuzzTransport {
    binary: String,
    scope: Option<ScopedBuzzEnv>,
    deadline: Duration,
}

impl CommandBuzzTransport {
    /// Legacy transport using the given binary path.
    ///
    /// The child inherits the full parent environment and output is
    /// unbounded, matching the pre-scoped behaviour for old callers.
    /// This constructor must not be used by the gateway to carry
    /// credentials: use [`CommandBuzzTransport::scoped`], which is
    /// the only gateway constructor.
    pub fn new(binary: impl Into<String>) -> Self {
        Self {
            binary: binary.into(),
            scope: None,
            deadline: SCOPED_DEADLINE,
        }
    }

    /// Scoped gateway transport (plan P03-15a).
    ///
    /// The child is spawned directly (never through a shell) with
    /// `env_clear`, plus `PATH` only when `binary` is a PATH-based
    /// name (an absolute or relative path needs no `PATH`; prefer an
    /// absolute configured executable for nonstandard installs), plus
    /// `BUZZ_RELAY_URL`, `BUZZ_PRIVATE_KEY` and, when present,
    /// `BUZZ_AUTH_TAG`. Plaintext is supplied through piped stdin.
    /// Output on each stream is capped at 1 MiB, the whole exchange
    /// has a 30 s deadline, and errors are fixed strings that never
    /// include stdout, stderr, the key, or argv content.
    pub fn scoped(binary: String, relay: String, key: String, auth_tag: Option<String>) -> Self {
        Self {
            binary,
            scope: Some(ScopedBuzzEnv {
                relay,
                key,
                auth_tag,
            }),
            deadline: SCOPED_DEADLINE,
        }
    }

    /// Whether this transport carries the scoped gateway environment.
    pub fn is_scoped(&self) -> bool {
        self.scope.is_some()
    }

    /// Legacy transport resolving `BUZZ_CLI_PATH`/`buzz` like Python
    /// (`_configured_cli_path`). Ambient environment only; see
    /// [`CommandBuzzTransport::new`].
    pub fn from_env() -> Self {
        Self::new(resolve_setting(None, "BUZZ_CLI_PATH", "buzz"))
    }
}

impl Default for CommandBuzzTransport {
    fn default() -> Self {
        Self::from_env()
    }
}

/// A binary with no path separator is looked up on `PATH`.
fn is_path_based(binary: &str) -> bool {
    !binary.contains('/') && !binary.contains('\\')
}

enum DrainError {
    Limited,
    Io,
}

async fn drain_bounded<R>(mut reader: R) -> Result<Vec<u8>, DrainError>
where
    R: tokio::io::AsyncRead + Unpin,
{
    use tokio::io::AsyncReadExt;
    let mut out = Vec::new();
    let mut buf = [0_u8; 8192];
    loop {
        let n = reader.read(&mut buf).await.map_err(|_| DrainError::Io)?;
        if n == 0 {
            return Ok(out);
        }
        if out.len() + n > MAX_SCOPED_OUTPUT_BYTES {
            return Err(DrainError::Limited);
        }
        out.extend_from_slice(&buf[..n]);
    }
}

async fn write_scoped_stdin(
    mut stdin: tokio::process::ChildStdin,
    bytes: Vec<u8>,
) -> Result<(), ()> {
    use tokio::io::AsyncWriteExt;
    stdin.write_all(&bytes).await.map_err(|_| ())?;
    let _ = stdin.shutdown().await;
    Ok(())
}

async fn kill_and_reap(child: &mut tokio::process::Child) {
    let _ = child.kill().await;
    let _ = child.wait().await;
}

#[async_trait]
impl BuzzCliTransport for CommandBuzzTransport {
    async fn run(&self, args: &[String], stdin: &str) -> Result<CliOutput, String> {
        match &self.scope {
            Some(scope) => self.run_scoped(scope, args, stdin).await,
            None => self.run_legacy(args, stdin).await,
        }
    }
}

impl CommandBuzzTransport {
    async fn run_legacy(&self, args: &[String], stdin: &str) -> Result<CliOutput, String> {
        use tokio::io::AsyncWriteExt;
        let mut child = tokio::process::Command::new(&self.binary)
            .args(args)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .map_err(|e| format!("failed to spawn {}: {e}", self.binary))?;
        if let Some(mut sin) = child.stdin.take() {
            let _ = sin.write_all(stdin.as_bytes()).await;
        }
        let output = child
            .wait_with_output()
            .await
            .map_err(|e| format!("buzz CLI failed: {e}"))?;
        Ok(CliOutput {
            code: output.status.code().unwrap_or(-1),
            stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        })
    }

    async fn run_scoped(
        &self,
        scope: &ScopedBuzzEnv,
        args: &[String],
        stdin: &str,
    ) -> Result<CliOutput, String> {
        let mut command = tokio::process::Command::new(&self.binary);
        command
            .args(args)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true)
            .env_clear();
        if is_path_based(&self.binary)
            && let Some(path) = std::env::var_os("PATH")
        {
            command.env("PATH", path);
        }
        command
            .env("BUZZ_RELAY_URL", &scope.relay)
            .env("BUZZ_PRIVATE_KEY", &scope.key);
        if let Some(auth_tag) = &scope.auth_tag {
            command.env("BUZZ_AUTH_TAG", auth_tag);
        }
        let mut child = command.spawn().map_err(|_| ERR_BUZZ_SPAWN.to_owned())?;
        let (Some(child_stdin), Some(child_stdout), Some(child_stderr)) =
            (child.stdin.take(), child.stdout.take(), child.stderr.take())
        else {
            kill_and_reap(&mut child).await;
            return Err(ERR_BUZZ_FAILED.to_owned());
        };
        let mut write_task =
            tokio::spawn(write_scoped_stdin(child_stdin, stdin.as_bytes().to_vec()));
        let mut stdout_task = tokio::spawn(drain_bounded(child_stdout));
        let mut stderr_task = tokio::spawn(drain_bounded(child_stderr));

        enum RunFail {
            Limited,
            Failed,
        }

        let collect = async {
            let mut write_done = false;
            let mut stdout_result: Option<Result<Vec<u8>, DrainError>> = None;
            let mut stderr_result: Option<Result<Vec<u8>, DrainError>> = None;
            loop {
                if write_done && stdout_result.is_some() && stderr_result.is_some() {
                    break;
                }
                tokio::select! {
                    biased;
                    r = &mut write_task, if !write_done => {
                        write_done = true;
                        // A broken stdin pipe (child exited early) is
                        // judged by the exit status and drained output,
                        // matching the legacy write-and-ignore behaviour.
                        let _ = r;
                    }
                    r = &mut stdout_task, if stdout_result.is_none() => {
                        let result = match r {
                            Ok(result) => result,
                            Err(_) => Err(DrainError::Io),
                        };
                        if matches!(result, Err(DrainError::Limited)) {
                            return Err(RunFail::Limited);
                        }
                        stdout_result = Some(result);
                    }
                    r = &mut stderr_task, if stderr_result.is_none() => {
                        let result = match r {
                            Ok(result) => result,
                            Err(_) => Err(DrainError::Io),
                        };
                        if matches!(result, Err(DrainError::Limited)) {
                            return Err(RunFail::Limited);
                        }
                        stderr_result = Some(result);
                    }
                }
            }
            let stdout = stdout_result
                .expect("loop exit requires stdout result")
                .map_err(|_| RunFail::Failed)?;
            let stderr = stderr_result
                .expect("loop exit requires stderr result")
                .map_err(|_| RunFail::Failed)?;
            let status = child.wait().await.map_err(|_| RunFail::Failed)?;
            Ok::<(Vec<u8>, Vec<u8>, std::process::ExitStatus), RunFail>((stdout, stderr, status))
        };

        let deadline = tokio::time::Instant::now() + self.deadline;
        let outcome = tokio::time::timeout_at(deadline, collect).await;
        // On every non-success path the tasks are stopped and the
        // owned child is killed and reaped before returning. On the
        // success path all tasks have completed and the child was
        // waited on inside `collect`.
        match outcome {
            Ok(Ok((stdout, stderr, status))) => {
                if !status.success() {
                    return Err(ERR_BUZZ_FAILED.to_owned());
                }
                Ok(CliOutput {
                    code: status.code().unwrap_or(-1),
                    stdout: String::from_utf8_lossy(&stdout).into_owned(),
                    stderr: String::from_utf8_lossy(&stderr).into_owned(),
                })
            }
            Ok(Err(RunFail::Limited)) => {
                write_task.abort();
                stdout_task.abort();
                stderr_task.abort();
                kill_and_reap(&mut child).await;
                Err(ERR_BUZZ_OUTPUT_LIMIT.to_owned())
            }
            Ok(Err(RunFail::Failed)) => {
                write_task.abort();
                stdout_task.abort();
                stderr_task.abort();
                kill_and_reap(&mut child).await;
                Err(ERR_BUZZ_FAILED.to_owned())
            }
            Err(_) => {
                write_task.abort();
                stdout_task.abort();
                stderr_task.abort();
                kill_and_reap(&mut child).await;
                Err(ERR_BUZZ_TIMEOUT.to_owned())
            }
        }
    }
}

/// Test double recording invocations and answering canned output.
pub struct FakeBuzzTransport {
    calls: Mutex<Vec<(Vec<String>, String)>>,
    output: CliOutput,
    spawn_error: Option<String>,
}

impl FakeBuzzTransport {
    /// Fake returning `output` for every invocation.
    pub fn new(output: CliOutput) -> Self {
        Self {
            calls: Mutex::new(Vec::new()),
            output,
            spawn_error: None,
        }
    }

    /// Fake that fails to spawn, like a missing binary.
    pub fn failing(message: &str) -> Self {
        Self {
            calls: Mutex::new(Vec::new()),
            output: CliOutput {
                code: -1,
                stdout: String::new(),
                stderr: String::new(),
            },
            spawn_error: Some(message.to_owned()),
        }
    }

    /// Every invocation as `(args, stdin)`, in order.
    pub fn calls(&self) -> Vec<(Vec<String>, String)> {
        self.calls.lock().expect("lock").clone()
    }
}

#[async_trait]
impl BuzzCliTransport for FakeBuzzTransport {
    async fn run(&self, args: &[String], stdin: &str) -> Result<CliOutput, String> {
        self.calls
            .lock()
            .expect("lock")
            .push((args.to_vec(), stdin.to_owned()));
        match &self.spawn_error {
            Some(m) => Err(m.clone()),
            None => Ok(self.output.clone()),
        }
    }
}

/// Buzz adapter configuration.
#[derive(Debug, Clone)]
pub struct BuzzConfig {
    /// CLI path override (`BUZZ_CLI_PATH`); `None` means `buzz` on PATH.
    pub cli_path: Option<String>,
    /// Our own pubkey (echo suppression of inbound events).
    pub self_pubkey: Option<String>,
    /// Reply anchoring: `"thread"` (default-ish Python resolution),
    /// `"off"` disables `--reply-to`. Python resolves the anchor from
    /// metadata; here `OutboundMessage.reply_to` is the anchor.
    pub reply_to_mode: String,
}

impl Default for BuzzConfig {
    fn default() -> Self {
        Self {
            cli_path: None,
            self_pubkey: None,
            reply_to_mode: "thread".to_owned(),
        }
    }
}

impl BuzzConfig {
    /// Resolve from explicit values and environment variables.
    pub fn from_env() -> Self {
        Self {
            cli_path: Some(resolve_setting(None, "BUZZ_CLI_PATH", "")),
            self_pubkey: Some(resolve_setting(None, "BUZZ_SELF_PUBKEY", "")),
            reply_to_mode: "thread".to_owned(),
        }
    }
}

/// Build `messages send` CLI args (Python `send` + `_reply_args`):
/// `["messages","send","--channel",chat,"--content","-"]` plus
/// `["--reply-to", anchor]` unless mode is `off` or no anchor.
pub fn build_send_args(
    chat_id: &str,
    reply_anchor: Option<&str>,
    reply_to_mode: &str,
) -> Vec<String> {
    let mut args = vec![
        "messages".to_owned(),
        "send".to_owned(),
        "--channel".to_owned(),
        chat_id.to_owned(),
        "--content".to_owned(),
        "-".to_owned(),
    ];
    if reply_to_mode != "off"
        && let Some(anchor) = reply_anchor.filter(|s| !s.trim().is_empty())
    {
        args.push("--reply-to".to_owned());
        args.push(anchor.to_owned());
    }
    args
}

/// Validate a `buzz messages send` stdout receipt (Python
/// `_parse_send_receipt`): JSON object with `accepted: true` and a
/// non-blank string `event_id`. Returns the event id or an error detail.
pub fn parse_send_receipt(stdout: &str) -> Result<String, String> {
    let data: Value =
        serde_json::from_str(stdout.trim()).map_err(|_| "invalid CLI response".to_owned())?;
    if !data.is_object() {
        return Err("invalid CLI response".to_owned());
    }
    if data.get("accepted").and_then(Value::as_bool) == Some(false) {
        let detail = data
            .get("message")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("message was not accepted");
        return Err(truncate_detail(detail));
    }
    let event_id = data.get("event_id").and_then(Value::as_str).map(str::trim);
    if data.get("accepted").and_then(Value::as_bool) != Some(true)
        || event_id.is_none_or(|s| s.is_empty())
    {
        return Err("invalid CLI response".to_owned());
    }
    Ok(event_id.expect("checked").to_owned())
}

/// Bound a CLI/provider detail string (Python `_bounded_cli_message`
/// keeps a short excerpt; 500 chars here).
fn truncate_detail(detail: &str) -> String {
    detail.chars().take(500).collect()
}

/// Normalise one Buzz/Nostr event for `channel_id` (Python
/// `_handle_event` dispatch subset).
///
/// Returns `Ok(None)` for non-dispatch kinds, missing ids/content,
/// self-echoes (when `self_pubkey` known), and blank content;
/// `Err(Malformed)` only for non-object payloads.
pub fn parse_event(
    channel_id: &str,
    event: &Value,
    self_pubkey: Option<&str>,
) -> Result<Option<InboundMessage>, AdapterError> {
    if !event.is_object() {
        return Err(malformed(PLATFORM, "buzz event is not an object"));
    }
    let kind = event.get("kind").and_then(Value::as_i64).unwrap_or(0);
    if !DISPATCH_KINDS.contains(&kind) {
        return Ok(None);
    }
    let event_id = json_str_nonempty(event, "id");
    let pubkey = json_str_nonempty(event, "pubkey").map(|s| s.to_ascii_lowercase());
    let content = event.get("content").and_then(Value::as_str);
    let (Some(event_id), Some(pubkey), Some(content)) = (event_id, pubkey, content) else {
        return Ok(None);
    };
    if content.trim().is_empty() {
        return Ok(None);
    }
    if let Some(me) = self_pubkey
        && !me.is_empty()
        && pubkey == me.to_ascii_lowercase()
    {
        return Ok(None);
    }
    let created_at = event.get("created_at").and_then(Value::as_i64).unwrap_or(0);
    let timestamp = if created_at > 0 {
        created_at as f64
    } else {
        now_unix_secs()
    };
    Ok(Some(InboundMessage {
        platform: PLATFORM.to_owned(),
        chat_id: channel_id.to_owned(),
        user_id: pubkey,
        text: content.to_owned(),
        message_id: Some(event_id),
        timestamp,
    }))
}

/// Buzz adapter implementing the frozen F3a contract over the CLI seam.
pub struct BuzzAdapter {
    cli: Arc<dyn BuzzCliTransport>,
    config: BuzzConfig,
    poll_options: BuzzPollOptions,
    inbox: Arc<Inbox>,
    events: Arc<EventQueue>,
    cursors: Mutex<CursorState>,
    dm_channels: Mutex<HashMap<String, bool>>,
    stop: tokio::sync::Notify,
    closed: AtomicBool,
}

impl BuzzAdapter {
    /// Adapter over the given CLI transport and config.
    pub fn new(cli: Arc<dyn BuzzCliTransport>, config: BuzzConfig) -> Self {
        Self {
            cli,
            config,
            poll_options: BuzzPollOptions::default(),
            inbox: Arc::new(Inbox::default()),
            events: Arc::new(EventQueue::new(EVENT_QUEUE_CAPACITY)),
            cursors: Mutex::new(CursorState::new(BuzzCursorStore::default())),
            dm_channels: Mutex::new(HashMap::new()),
            stop: tokio::sync::Notify::new(),
            closed: AtomicBool::new(false),
        }
    }

    /// Install polling, mention-gating, self-pubkey verification, and cursor
    /// persistence options while keeping [`BuzzConfig`] struct-literal callers intact.
    pub fn with_poll_options(mut self, mut options: BuzzPollOptions) -> Self {
        if options.poll_interval < Duration::from_secs(1) {
            options.poll_interval = Duration::from_secs(1);
        }
        let initial = options.initial_cursors.clone();
        self.cursors = Mutex::new(CursorState::new(initial));
        self.poll_options = options;
        self
    }

    /// Shared inbox handle.
    pub fn inbox(&self) -> Arc<Inbox> {
        self.inbox.clone()
    }

    /// Snapshot of the current in-memory cursor store.
    pub fn cursor_snapshot(&self) -> BuzzCursorStore {
        self.cursors.lock().expect("cursor lock").store.clone()
    }

    /// Normalise one event for `channel_id` and queue it when dispatchable.
    pub fn ingest_event(
        &self,
        channel_id: &str,
        event: &Value,
    ) -> Result<Option<InboundMessage>, AdapterError> {
        let self_pk = self
            .poll_options
            .self_pubkey
            .as_deref()
            .or(self.config.self_pubkey.as_deref());
        let parsed = parse_event(channel_id, event, self_pk)?;
        if let Some(msg) = &parsed {
            self.inbox.push(msg.clone());
            let is_dm = self
                .dm_channels
                .lock()
                .expect("dm_channels lock")
                .get(channel_id)
                .copied()
                .unwrap_or(false);
            let mut ev = Event::legacy(msg.clone());
            ev.route.kind = if is_dm { Kind::Dm } else { Kind::Group };
            self.events.push(ev);
        }
        Ok(parsed)
    }

    fn close_queues(&self) {
        self.closed.store(true, Ordering::Relaxed);
        self.stop.notify_waiters();
        self.events.close();
        self.inbox.close();
    }

    fn persist_snapshot(&self, snapshot: Option<(u64, String)>) {
        let Some((version, json)) = snapshot else {
            return;
        };
        if let Some(persist) = &self.poll_options.persist_cursors {
            match persist(&json) {
                Ok(()) => {
                    let mut state = self.cursors.lock().expect("cursor lock");
                    if version > state.persisted_version {
                        state.persisted_version = version;
                    }
                }
                Err(err) => {
                    eprintln!("hermes-agent gateway: buzz: cursor persist failed: {err}");
                }
            }
        } else {
            let mut state = self.cursors.lock().expect("cursor lock");
            if version > state.persisted_version {
                state.persisted_version = version;
            }
        }
    }

    /// Long-running CLI poll worker: verifies bot pubkey via `users get`,
    /// discovers channels via `channels list`, seeds unseen channels without
    /// delivery, polls incremental batches ordered by `(created_at, id)`, and
    /// persists cursors only for the contiguous settled/ignored prefix.
    pub async fn run_poll_loop(self: &Arc<Self>) {
        let bot_pubkey = match self.fetch_and_verify_self_pubkey().await {
            Ok(pk) => pk,
            Err(err) => {
                eprintln!("hermes-agent gateway: buzz: {err}");
                self.close_queues();
                return;
            }
        };
        let channels = match self.discover_channels().await {
            Ok(channels) => channels,
            Err(err) => {
                eprintln!("hermes-agent gateway: buzz: {err}");
                self.close_queues();
                return;
            }
        };
        {
            let mut dm_map = self.dm_channels.lock().expect("dm_channels lock");
            dm_map.clear();
            for ch in &channels {
                dm_map.insert(ch.id.clone(), ch.is_dm);
            }
        }
        let interval = self.poll_options.poll_interval.max(Duration::from_secs(1));
        while !self.closed.load(Ordering::Relaxed) {
            for ch in &channels {
                if self.closed.load(Ordering::Relaxed) {
                    return;
                }
                let is_seeded = self
                    .cursors
                    .lock()
                    .expect("cursor lock")
                    .store
                    .has_channel(&ch.id);
                if let Err(err) = self
                    .poll_channel(&ch.id, ch.is_dm, &bot_pubkey, !is_seeded)
                    .await
                {
                    eprintln!("hermes-agent gateway: buzz: channel poll error: {err}");
                }
            }
            let notified = self.stop.notified();
            tokio::pin!(notified);
            let _ = notified.as_mut().enable();
            if self.closed.load(Ordering::Relaxed) {
                return;
            }
            tokio::select! {
                _ = tokio::time::sleep(interval) => {}
                _ = notified => {
                    return;
                }
            }
        }
    }

    async fn fetch_and_verify_self_pubkey(&self) -> Result<String, &'static str> {
        let args = vec!["users".to_owned(), "get".to_owned()];
        let output = self
            .cli
            .run(&args, "")
            .await
            .map_err(|_| "users get invocation failed")?;
        if output.code != 0 {
            return Err("users get exited non-zero");
        }
        let discovered = parse_self_pubkey(&output.stdout)?;
        let configured = self
            .poll_options
            .self_pubkey
            .as_deref()
            .or(self.config.self_pubkey.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty());
        if let Some(expected) = configured {
            if !is_hex64(expected) {
                return Err("configured self_pubkey is not valid 64-hex");
            }
            if discovered != expected.to_ascii_lowercase() {
                return Err("users get pubkey does not match configured self_pubkey");
            }
        }
        Ok(discovered)
    }

    async fn discover_channels(&self) -> Result<Vec<DiscoveredChannel>, &'static str> {
        let args = vec!["channels".to_owned(), "list".to_owned()];
        let output = self
            .cli
            .run(&args, "")
            .await
            .map_err(|_| "channels list invocation failed")?;
        if output.code != 0 {
            return Err("channels list exited non-zero");
        }
        let discovered = parse_channels_list(&output.stdout)?;
        if self.poll_options.channels.is_empty() {
            return Ok(discovered);
        }
        Ok(discovered
            .into_iter()
            .filter(|ch| self.poll_options.channels.iter().any(|f| f == &ch.id))
            .collect())
    }

    async fn poll_channel(
        &self,
        channel_id: &str,
        is_dm: bool,
        bot_pubkey: &str,
        seed_mode: bool,
    ) -> Result<(), &'static str> {
        let mut args = vec![
            "messages".to_owned(),
            "get".to_owned(),
            "--channel".to_owned(),
            channel_id.to_owned(),
            "--limit".to_owned(),
            POLL_BATCH_LIMIT.to_string(),
        ];
        if !seed_mode {
            let since_ts = self
                .cursors
                .lock()
                .expect("cursor lock")
                .store
                .get(channel_id)
                .map(|c| c.last_ts)
                .unwrap_or(0);
            args.push("--since".to_owned());
            args.push(since_ts.to_string());
        }
        let output = self
            .cli
            .run(&args, "")
            .await
            .map_err(|_| "messages get invocation failed")?;
        if output.code != 0 {
            return Err("messages get exited non-zero");
        }
        let raw_events = parse_messages_list(&output.stdout)?;
        let saturated = raw_events.len() >= POLL_BATCH_LIMIT;
        if saturated && !seed_mode {
            eprintln!(
                "hermes-agent gateway: buzz: channel {channel_id} returned full batch ({} >= {POLL_BATCH_LIMIT}); preserving cursor",
                raw_events.len()
            );
            return Ok(());
        }

        let mut events: Vec<StrictCliEvent> = raw_events
            .into_iter()
            .filter_map(parse_strict_cli_event)
            .collect();
        events.sort_by(|a, b| (a.created_at, a.id.as_str()).cmp(&(b.created_at, b.id.as_str())));

        if seed_mode {
            if saturated {
                eprintln!(
                    "hermes-agent gateway: buzz: channel {channel_id} seed reached full batch ({POLL_BATCH_LIMIT})"
                );
            }
            let snapshot = {
                let mut state = self.cursors.lock().expect("cursor lock");
                state.store.ensure_channel(channel_id);
                for ev in &events {
                    state.store.record(channel_id, ev.created_at, &ev.id);
                }
                state.version += 1;
                state.store.to_json().ok().map(|json| (state.version, json))
            };
            self.persist_snapshot(snapshot);
            return Ok(());
        }

        let mut to_enqueue: Vec<Event> = Vec::new();
        let json = {
            let mut state = self.cursors.lock().expect("cursor lock");
            for ev in events {
                if state.is_tracked(channel_id, ev.created_at, &ev.id) {
                    continue;
                }
                let ignore = !DISPATCH_KINDS.contains(&ev.kind)
                    || ev.pubkey == bot_pubkey
                    || ev.content.trim().is_empty()
                    || is_reaction_only(&ev.raw)
                    || (!is_dm
                        && self.poll_options.require_mention
                        && !is_addressed(&ev.raw, bot_pubkey, &self.poll_options.mention_patterns));
                if ignore {
                    state.push_pending(channel_id, ev.created_at, &ev.id, PendingOutcome::Ignored);
                    continue;
                }
                let timestamp = if ev.created_at > 0 {
                    ev.created_at as f64
                } else {
                    now_unix_secs()
                };
                let msg = InboundMessage {
                    platform: PLATFORM.to_owned(),
                    chat_id: channel_id.to_owned(),
                    user_id: ev.pubkey,
                    text: ev.content,
                    message_id: Some(ev.id.clone()),
                    timestamp,
                };
                let route = Route {
                    chat: channel_id.to_owned(),
                    kind: if is_dm { Kind::Dm } else { Kind::Group },
                    thread: None,
                    scope: None,
                };
                state.push_pending(channel_id, ev.created_at, &ev.id, PendingOutcome::Awaiting);
                to_enqueue.push(Event {
                    msg,
                    route,
                    event_id: ev.id,
                    files: Vec::new(),
                    addressed: true,
                    callback: None,
                    bot: false,
                });
            }
            state.flush_prefixes()
        };

        for event in to_enqueue {
            self.events.push(event);
        }
        self.persist_snapshot(json);
        Ok(())
    }
}

#[async_trait]
impl PlatformAdapter for BuzzAdapter {
    fn platform(&self) -> &str {
        PLATFORM
    }

    async fn send(&self, msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
        if self.closed.load(Ordering::Relaxed) {
            return Err(AdapterError::Unavailable(
                "buzz adapter shut down".to_owned(),
            ));
        }
        if msg.text.is_empty() {
            return Err(crate::common::platform_error(PLATFORM, "Empty message"));
        }
        let args = build_send_args(
            &msg.chat_id,
            msg.reply_to.as_deref(),
            &self.config.reply_to_mode,
        );
        let output = self
            .cli
            .run(&args, &msg.text)
            .await
            .map_err(|e| crate::common::platform_error(PLATFORM, e))?;
        if output.code != 0 {
            let detail = if output.stderr.trim().is_empty() {
                format!("buzz CLI exited with code {}", output.code)
            } else {
                truncate_detail(output.stderr.trim())
            };
            return Err(crate::common::platform_error(PLATFORM, detail));
        }
        parse_send_receipt(&output.stdout).map_err(|d| crate::common::platform_error(PLATFORM, d))
    }

    async fn next_inbound(&self) -> Option<InboundMessage> {
        self.inbox.pop()
    }

    async fn next_event(&self) -> Option<Event> {
        while let Some(event) = self.events.next().await {
            if !event.msg.timestamp.is_finite() {
                continue;
            }
            return Some(event);
        }
        None
    }

    async fn settled(&self, event_id: &str, accepted: bool) {
        let json = {
            let mut state = self.cursors.lock().expect("cursor lock");
            state.mark_settled(event_id, accepted);
            state.flush_prefixes()
        };
        self.persist_snapshot(json);
    }

    async fn quiesce(&self) -> Result<(), AdapterError> {
        self.close_queues();
        Ok(())
    }

    async fn shutdown(&self) {
        self.close_queues();
        self.events.clear();
        self.inbox.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ok_fake(event_id: &str) -> Arc<FakeBuzzTransport> {
        Arc::new(FakeBuzzTransport::new(CliOutput {
            code: 0,
            stdout: format!(r#"{{"accepted": true, "event_id": "{event_id}"}}"#),
            stderr: String::new(),
        }))
    }

    fn outbound(text: &str) -> OutboundMessage {
        OutboundMessage {
            chat_id: "chan-1".to_owned(),
            text: text.to_owned(),
            reply_to: None,
        }
    }

    #[tokio::test]
    async fn send_invokes_cli_with_content_on_stdin_and_returns_event_id() {
        let fake = ok_fake("evt-123");
        let adapter = BuzzAdapter::new(fake.clone(), BuzzConfig::default());
        let receipt = adapter
            .send(&outbound("hello buzz"))
            .await
            .expect("send ok");
        assert_eq!(receipt, "evt-123");
        let calls = fake.calls();
        assert_eq!(calls.len(), 1);
        assert_eq!(
            calls[0].0,
            vec!["messages", "send", "--channel", "chan-1", "--content", "-"]
        );
        assert_eq!(calls[0].1, "hello buzz");
    }

    #[tokio::test]
    async fn reply_anchor_and_mode_off() {
        let fake = ok_fake("evt-2");
        let adapter = BuzzAdapter::new(fake.clone(), BuzzConfig::default());
        let msg = OutboundMessage {
            chat_id: "chan-1".to_owned(),
            text: "threaded".to_owned(),
            reply_to: Some("root-evt".to_owned()),
        };
        adapter.send(&msg).await.expect("ok");
        assert_eq!(
            fake.calls()[0].0,
            vec![
                "messages",
                "send",
                "--channel",
                "chan-1",
                "--content",
                "-",
                "--reply-to",
                "root-evt"
            ]
        );

        let fake2 = ok_fake("evt-3");
        let config = BuzzConfig {
            reply_to_mode: "off".to_owned(),
            ..Default::default()
        };
        let adapter2 = BuzzAdapter::new(fake2.clone(), config);
        adapter2.send(&msg).await.expect("ok");
        assert!(!fake2.calls()[0].0.iter().any(|a| a == "--reply-to"));
    }

    #[tokio::test]
    async fn cli_failure_receipt_failure_and_spawn_failure_map_to_errors() {
        // Non-zero exit: stderr becomes the detail.
        let fake = Arc::new(FakeBuzzTransport::new(CliOutput {
            code: 2,
            stdout: String::new(),
            stderr: "channel not found".to_owned(),
        }));
        let adapter = BuzzAdapter::new(fake, BuzzConfig::default());
        let err = adapter.send(&outbound("x")).await.expect_err("exit 2");
        assert!(
            matches!(err, AdapterError::Platform { .. })
                && err.to_string().contains("channel not found")
        );

        // Exit 0 but rejected receipt.
        let fake2 = Arc::new(FakeBuzzTransport::new(CliOutput {
            code: 0,
            stdout: r#"{"accepted": false, "message": "not a member"}"#.to_owned(),
            stderr: String::new(),
        }));
        let adapter2 = BuzzAdapter::new(fake2, BuzzConfig::default());
        let err = adapter2.send(&outbound("x")).await.expect_err("rejected");
        assert!(err.to_string().contains("not a member"));

        // Spawn failure.
        let fake3 = Arc::new(FakeBuzzTransport::failing(
            "No such file or directory (os error 2)",
        ));
        let adapter3 = BuzzAdapter::new(fake3, BuzzConfig::default());
        let err = adapter3.send(&outbound("x")).await.expect_err("spawn");
        assert!(matches!(err, AdapterError::Platform { .. }));

        // Empty message never reaches the CLI.
        let fake4 = ok_fake("evt-x");
        let adapter4 = BuzzAdapter::new(fake4.clone(), BuzzConfig::default());
        assert!(adapter4.send(&outbound("")).await.is_err());
        assert_eq!(fake4.calls().len(), 0);
    }

    #[test]
    fn receipt_parsing_cases() {
        assert_eq!(
            parse_send_receipt(r#"{"accepted":true,"event_id":" e1 "}"#).expect("ok"),
            "e1"
        );
        assert_eq!(
            parse_send_receipt("not json").expect_err("bad"),
            "invalid CLI response"
        );
        assert_eq!(
            parse_send_receipt(r#"{"accepted":false}"#).expect_err("rej"),
            "message was not accepted"
        );
        assert_eq!(
            parse_send_receipt(r#"{"accepted":true}"#).expect_err("no id"),
            "invalid CLI response"
        );
        assert_eq!(
            parse_send_receipt(r#"{"event_id":"x"}"#).expect_err("no accepted"),
            "invalid CLI response"
        );
        assert_eq!(
            parse_send_receipt(r#"["array"]"#).expect_err("arr"),
            "invalid CLI response"
        );
    }

    #[test]
    fn parse_event_dispatch_kinds_and_filters() {
        let event = serde_json::json!({
            "id": "ev1", "kind": 9, "pubkey": "ABCDEF0123", "content": "hello channel",
            "created_at": 1767000000_i64
        });
        let msg = parse_event("chan-1", &event, Some("someoneelse"))
            .expect("ok")
            .expect("dispatchable");
        assert_eq!(msg.platform, "buzz");
        assert_eq!(msg.chat_id, "chan-1");
        assert_eq!(msg.user_id, "abcdef0123", "pubkey lowercased like Python");
        assert_eq!(msg.text, "hello channel");
        assert_eq!(msg.message_id.as_deref(), Some("ev1"));
        assert_eq!(msg.timestamp, 1767000000.0);

        for kind in [45001_i64, 45003] {
            let forum = serde_json::json!({"id":"e","kind":kind,"pubkey":"pk","content":"post"});
            assert!(
                parse_event("c", &forum, None).expect("ok").is_some(),
                "kind {kind} dispatches"
            );
        }
        // Housekeeping kinds never dispatch.
        for kind in [0_i64, 1, 22242, 44100, 46010] {
            let hk = serde_json::json!({"id":"e","kind":kind,"pubkey":"pk","content":"x"});
            assert!(
                parse_event("c", &hk, None).expect("ok").is_none(),
                "kind {kind} dropped"
            );
        }
        // Self-echo dropped (case-insensitive pubkey compare).
        let own = serde_json::json!({"id":"e","kind":9,"pubkey":"MEKEY","content":"echo"});
        assert!(parse_event("c", &own, Some("mekey")).expect("ok").is_none());
        // Blank content / missing fields dropped, non-object malformed.
        let blank = serde_json::json!({"id":"e","kind":9,"pubkey":"pk","content":"  "});
        assert!(parse_event("c", &blank, None).expect("ok").is_none());
        let missing = serde_json::json!({"kind":9,"content":"x"});
        assert!(parse_event("c", &missing, None).expect("ok").is_none());
        assert!(matches!(
            parse_event("c", &json_str_value(), None),
            Err(AdapterError::Malformed { .. })
        ));
    }

    fn json_str_value() -> Value {
        Value::String("nope".to_owned())
    }

    const FIXTURE_SCRIPT: &str = r#"#!/bin/sh
mode="$1"
case "$mode" in
  env)
    text=""
    line=""
    while IFS= read -r line || [ -n "$line" ]; do text="$text$line"; line=""; done
    printf '{"accepted":true,"event_id":"evt-env","relay":"%s","key":"%s","tag":"%s","path":"%s","home":"%s","marker":"%s","stdin":"%s"}\n' "$BUZZ_RELAY_URL" "$BUZZ_PRIVATE_KEY" "$BUZZ_AUTH_TAG" "$PATH" "$HOME" "$SOME_PARENT_SECRET_MARKER" "$text"
    ;;
  big-stdout|big-stderr)
    s="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    while [ "${#s}" -lt 2097152 ]; do s="$s$s"; done
    if [ "$mode" = "big-stdout" ]; then printf %s "$s"; else printf %s "$s" >&2; fi
    ;;
  fail)
    printf %s "fixture-stderr-secret" >&2
    exit 3
    ;;
  sleep)
    printf %s "$$" > "$2"
    exec /bin/sleep 60
    ;;
esac
"#;

    fn write_buzz_fixture() -> (std::path::PathBuf, std::path::PathBuf) {
        use std::os::unix::fs::PermissionsExt;
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("time")
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "hermes-buzz-fixture-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("fixture dir");
        let script = dir.join("buzz-fixture");
        std::fs::write(&script, FIXTURE_SCRIPT).expect("fixture script");
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755))
            .expect("fixture chmod");
        (dir, script)
    }

    #[tokio::test]
    async fn buzz_child_env_and_output_are_bounded() {
        let (dir, script) = write_buzz_fixture();
        let binary = script.to_string_lossy().into_owned();
        let relay = "wss://relay.example.invalid".to_owned();
        let key = "dummy-scoped-key".to_owned();
        // SAFETY: this test owns the marker var; no other test reads it.
        unsafe { std::env::set_var("SOME_PARENT_SECRET_MARKER", "marker-should-not-leak") };

        // Selected env and stdin text arrive; unrelated parent env
        // (marker, HOME) and PATH (absolute binary) do not.
        let transport = CommandBuzzTransport::scoped(
            binary.clone(),
            relay.clone(),
            key.clone(),
            Some("dummy-tag".to_owned()),
        );
        assert!(transport.is_scoped());
        let out = transport
            .run(&["env".to_owned()], "hello buzz")
            .await
            .expect("env fixture runs");
        assert_eq!(out.code, 0, "fixture stdout: {}", out.stdout);
        assert!(
            out.stdout
                .contains(r#""relay":"wss://relay.example.invalid""#),
            "got: {}",
            out.stdout
        );
        assert!(
            out.stdout.contains(r#""key":"dummy-scoped-key""#),
            "got: {}",
            out.stdout
        );
        assert!(
            out.stdout.contains(r#""tag":"dummy-tag""#),
            "got: {}",
            out.stdout
        );
        assert!(
            out.stdout.contains(r#""stdin":"hello buzz""#),
            "got: {}",
            out.stdout
        );
        assert!(
            out.stdout.contains(r#""marker":"""#),
            "marker leaked: {}",
            out.stdout
        );
        assert!(!out.stdout.contains("marker-should-not-leak"));
        assert!(
            out.stdout.contains(r#""home":"""#),
            "HOME leaked: {}",
            out.stdout
        );
        // A shell fixture gains the interpreter's default PATH when
        // none is passed, so assert the parent PATH itself is absent.
        let parent_path = std::env::var("PATH").unwrap_or_default();
        if !parent_path.is_empty() {
            assert!(
                !out.stdout.contains(&parent_path),
                "parent PATH leaked: {}",
                out.stdout
            );
        }
        assert_eq!(parse_send_receipt(&out.stdout).expect("receipt"), "evt-env");

        // Optional auth tag stays absent when not configured.
        let no_tag = CommandBuzzTransport::scoped(binary.clone(), relay.clone(), key.clone(), None);
        let out = no_tag
            .run(&["env".to_owned()], "hello buzz")
            .await
            .expect("env fixture without tag runs");
        assert!(out.stdout.contains(r#""tag":"""#), "got: {}", out.stdout);

        // A PATH-based binary name gets the parent PATH forwarded.
        let original_path = std::env::var_os("PATH");
        let mut path_value = dir.as_os_str().to_owned();
        if let Some(orig) = &original_path {
            path_value.push(":");
            path_value.push(orig);
        }
        // SAFETY: PATH is restored below before this test returns.
        unsafe { std::env::set_var("PATH", &path_value) };
        let path_transport = CommandBuzzTransport::scoped(
            "buzz-fixture".to_owned(),
            relay.clone(),
            key.clone(),
            None,
        );
        let path_out = path_transport.run(&["env".to_owned()], "hello buzz").await;
        // SAFETY: same owned PATH restore as above.
        unsafe {
            match &original_path {
                Some(orig) => std::env::set_var("PATH", orig),
                None => std::env::remove_var("PATH"),
            }
        }
        let path_out = path_out.expect("PATH-based fixture runs");
        assert_eq!(path_out.code, 0, "fixture stdout: {}", path_out.stdout);
        assert!(
            path_out
                .stdout
                .contains(&dir.to_string_lossy().into_owned()),
            "forwarded PATH missing fixture dir: {}",
            path_out.stdout
        );

        // Over-1MiB output on either stream is a fixed redacted refusal.
        for mode in ["big-stdout", "big-stderr"] {
            let err = transport
                .run(&[mode.to_owned()], "x")
                .await
                .expect_err("over-1MiB output must be refused");
            assert_eq!(err, ERR_BUZZ_OUTPUT_LIMIT, "mode {mode}");
            assert!(!err.contains(&key), "mode {mode} leaked key: {err}");
            assert!(!err.contains('a'));
        }

        // Non-zero exit never surfaces stderr or the key.
        let err = transport
            .run(&["fail".to_owned()], "x")
            .await
            .expect_err("failing fixture must error");
        assert_eq!(err, ERR_BUZZ_FAILED);
        assert!(!err.contains("fixture-stderr-secret"));
        assert!(!err.contains(&key));

        // Spawn failure is a fixed redacted refusal.
        let missing = CommandBuzzTransport::scoped(
            "/nonexistent/buzz-fixture-missing".to_owned(),
            relay.clone(),
            key.clone(),
            None,
        );
        let err = missing
            .run(&["env".to_owned()], "x")
            .await
            .expect_err("missing binary must error");
        assert_eq!(err, ERR_BUZZ_SPAWN);
        assert!(!err.contains("/nonexistent"));

        // Timed-out child is killed and reaped.
        let pid_file = dir.join("sleep.pid");
        let mut sleeper =
            CommandBuzzTransport::scoped(binary.clone(), relay.clone(), key.clone(), None);
        sleeper.deadline = Duration::from_millis(300);
        let err = sleeper
            .run(
                &["sleep".to_owned(), pid_file.to_string_lossy().into_owned()],
                "x",
            )
            .await
            .expect_err("sleeping fixture must time out");
        assert_eq!(err, ERR_BUZZ_TIMEOUT);
        assert!(!err.contains(&key));
        let pid_text = std::fs::read_to_string(&pid_file).expect("fixture wrote pid");
        let pid: u32 = pid_text.trim().parse().expect("fixture pid");
        let reaped = tokio::time::timeout(Duration::from_secs(3), async {
            while std::path::Path::new(&format!("/proc/{pid}")).exists() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await;
        assert!(reaped.is_ok(), "timed-out child {pid} was not reaped");

        let _ = std::fs::remove_dir_all(&dir);
        // SAFETY: same owned marker var as above.
        unsafe { std::env::remove_var("SOME_PARENT_SECRET_MARKER") };
    }

    #[tokio::test]
    async fn ingest_queues_and_shutdown_blocks_send() {
        let fake = ok_fake("evt-9");
        let config = BuzzConfig {
            self_pubkey: Some("ours".to_owned()),
            ..Default::default()
        };
        let adapter = BuzzAdapter::new(fake, config);
        let event = serde_json::json!({"id":"e9","kind":9,"pubkey":"peer","content":"queued","created_at":5});
        let queued = adapter
            .ingest_event("chan-1", &event)
            .expect("ok")
            .expect("queued");
        assert_eq!(queued.text, "queued");
        assert_eq!(
            adapter.next_inbound().await.expect("inbound").text,
            "queued"
        );
        adapter.shutdown().await;
        assert!(matches!(
            adapter.send(&outbound("late")).await,
            Err(AdapterError::Unavailable(_))
        ));
    }

    #[test]
    fn is_hex64_and_cursor_store_cap_and_roundtrip() {
        let valid = "0123456789abcdef".repeat(4);
        let valid_upper = valid.to_ascii_uppercase();
        assert!(is_hex64(&valid));
        assert!(is_hex64(&valid_upper));
        assert!(!is_hex64("short"));
        assert!(!is_hex64(&"g".repeat(64)));
        assert!(!is_hex64(&"a".repeat(63)));
        assert!(!is_hex64(&"a".repeat(65)));

        let mut store = BuzzCursorStore::default();
        for i in 0..(MAX_SEEN_IDS + 20) {
            let id = format!("{i:064x}");
            store.record("chan-1", 101, &id);
        }
        let cursor = store.get("chan-1").expect("cursor");
        assert_eq!(cursor.last_ts, 101);
        assert_eq!(cursor.seen.len(), MAX_SEEN_IDS);
        assert!(!cursor.seen.contains(&format!("{:064x}", 0)));
        assert!(cursor.seen.contains(&format!("{:064x}", MAX_SEEN_IDS + 19)));

        let json = store.to_json().expect("serialize");
        let parsed_val = serde_json::from_str::<Value>(&json).expect("valid json");
        assert_eq!(parsed_val["chan-1"]["last_ts"], 101);
        assert_eq!(
            parsed_val["chan-1"]["seen"]
                .as_array()
                .expect("seen array")
                .len(),
            MAX_SEEN_IDS
        );
        let restored = BuzzCursorStore::from_json(&json).expect("roundtrip");
        assert_eq!(restored, store);
        assert!(restored.is_seen("chan-1", 100, "other"));
        assert!(restored.is_seen("chan-1", 101, &format!("{:064x}", MAX_SEEN_IDS + 19)));
        assert!(!restored.is_seen("chan-1", 101, &format!("{:064x}", 9999)));
    }

    #[test]
    fn contiguous_prefix_settlement_waits_for_head() {
        let mut state = CursorState::new(BuzzCursorStore::default());
        let id1 = "1".repeat(64);
        let id2 = "2".repeat(64);
        let id3 = "3".repeat(64);
        state.push_pending("chan-1", 101, &id1, PendingOutcome::Awaiting);
        state.push_pending("chan-1", 101, &id2, PendingOutcome::Ignored);
        state.push_pending("chan-1", 101, &id3, PendingOutcome::Awaiting);

        // Ignored entry behind awaiting head cannot advance cursor.
        assert!(state.flush_prefixes().is_none());
        assert!(state.store.get("chan-1").is_none());

        // Out-of-order settle of id3 still waits for id1.
        state.mark_settled(&id3, true);
        assert!(state.flush_prefixes().is_none());
        assert!(state.store.get("chan-1").is_none());

        // Settling id1 advances contiguous prefix through id1, id2, and id3.
        state.mark_settled(&id1, true);
        let (_ver, json) = state.flush_prefixes().expect("prefix flushed");
        let parsed = BuzzCursorStore::from_json(&json).expect("valid json");
        let cursor = parsed.get("chan-1").expect("cursor");
        assert_eq!(cursor.last_ts, 101);
        assert_eq!(cursor.seen, vec![id1, id2, id3]);
    }
}
