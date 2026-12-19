//! S6 rehydrate missed Slack thread context.
//!
//! After a restart or reconnect the in-memory [`ThreadWatermarks`]
//! start empty, so the first live reply in a thread would arrive
//! without the messages posted while the bot was away. This module
//! closes that gap for already-admitted thread replies only:
//!
//! - On Slack auth success the adapter loads the profile checkpoint
//!   from Interfaces (`<profile home>/gateway/slack-<team>.json`):
//!   `{"version":1,"team":"T1","marks":[["C1","1.000001","2.000001"]]}`.
//!   A foreign-team or wrong-version file restores nothing, symlinks
//!   are rejected, and restored roots re-arm bot-touched wakeup.
//! - On the first live inbound reply per thread root per successful
//!   connection generation, the adapter calls `conversations.replies`
//!   with `oldest=<watermark>`, `latest=<incoming ts>`,
//!   `inclusive=false`, `limit=15`. Results are filtered to the exact
//!   open interval and sorted by numeric `ts`. Older messages become
//!   quoted background capped at 8 KiB under
//!   `[Earlier Slack thread context]` with the current text verbatim
//!   at the end — never separate events, never new commands.
//! - When the thread is unavailable via `conversations.replies`, the
//!   adapter falls back to `conversations.history` with the exact
//!   root `ts` (`latest=<root>`, `inclusive=true`, `limit=1`), cached
//!   per root for 60 s (cap 2,500). `missing_scope` keeps least
//!   privilege: the current turn flows through intact with a fixed
//!   diagnostic. A failed fetch never advances the persisted
//!   watermark past the currently settled message.
//! - The checkpoint is rewritten (same-directory temp, `0600`,
//!   rename) only after durable settlement of an addressed thread
//!   event, capped at 5,000 marks carrying ids only — never bodies.

use std::collections::{HashMap, VecDeque};
use std::fs::OpenOptions;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::transport::{SlackTransport, TransportError};
use crate::watermark::parse_slack_ts;

/// Checkpoint schema version accepted by [`load_checkpoint_marks`].
pub const CHECKPOINT_VERSION: u32 = 1;
/// Upper bound on thread watermarks retained in one checkpoint file.
pub const MAX_MARKS: usize = 5_000;
/// `conversations.replies` / `conversations.history` page size: one
/// attempt per thread per connection generation, no pagination.
pub const REPLIES_LIMIT: u64 = 15;
/// Cap on the rendered `[Earlier Slack thread context]` block.
pub const CONTEXT_MAX_BYTES: usize = 8 * 1024;
/// Cap on cached thread-root lookups.
pub const ROOT_CACHE_CAP: usize = 2_500;
/// How long a cached thread-root lookup stays fresh.
pub const ROOT_CACHE_TTL: Duration = Duration::from_secs(60);
/// Header opening the quoted-background block.
pub const CONTEXT_HEADER: &str = "[Earlier Slack thread context]";
/// Fixed diagnostic when `conversations.replies` reports
/// `missing_scope`: the adapter keeps least privilege (no user-token
/// retry, no escalation) and the current message flows intact.
pub const MISSING_SCOPE_DIAGNOSTIC: &str =
    "slack thread rehydrate skipped: missing_scope; kept least privilege, current message intact";

/// Load durable thread watermarks for `team`: sorted
/// `(channel, thread root, ts)` triples. A missing, unreadable,
/// unparseable, wrong-version, or foreign-team file — and any path
/// that is a symlink — restores nothing. Rows with empty channel or
/// root, or with an unparseable `ts`, are skipped.
pub fn load_checkpoint_marks(path: &Path, team: &str) -> Vec<(String, String, String)> {
    let kind = match std::fs::symlink_metadata(path) {
        Ok(meta) => meta.file_type(),
        Err(_) => return Vec::new(),
    };
    if kind.is_symlink() {
        return Vec::new();
    }
    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(_) => return Vec::new(),
    };
    let value: Value = match serde_json::from_slice(&bytes) {
        Ok(value) => value,
        Err(_) => return Vec::new(),
    };
    let object = match value.as_object() {
        Some(object) => object,
        None => return Vec::new(),
    };
    if object.get("version").and_then(Value::as_u64) != Some(CHECKPOINT_VERSION as u64) {
        return Vec::new();
    }
    if object.get("team").and_then(Value::as_str) != Some(team) {
        return Vec::new();
    }
    let mut marks = Vec::new();
    if let Some(rows) = object.get("marks").and_then(Value::as_array) {
        for row in rows {
            let triple: Option<(&str, &str, &str)> = match row.as_array().map(Vec::as_slice) {
                Some([c, r, t]) => Some((
                    c.as_str().unwrap_or(""),
                    r.as_str().unwrap_or(""),
                    t.as_str().unwrap_or(""),
                )),
                _ => None,
            };
            let (channel, root, ts) = match triple {
                Some(triple) => triple,
                None => continue,
            };
            if channel.is_empty() || root.is_empty() || parse_slack_ts(ts).is_none() {
                continue;
            }
            marks.push((channel.to_owned(), root.to_owned(), ts.to_owned()));
        }
    }
    marks.sort();
    marks.truncate(MAX_MARKS);
    marks
}

/// Persist `(channel, thread root, ts)` marks for `team`. Marks are
/// sorted, capped at [`MAX_MARKS`], and carry ids only — never message
/// bodies. The write is atomic (same-directory temp created `O_EXCL`
/// at `0600` on Unix, fsync, rename); on any failure the temp is
/// removed and the previous file is untouched.
pub fn save_checkpoint_marks(
    path: &Path,
    team: &str,
    marks: &[(String, String, String)],
) -> std::io::Result<()> {
    let mut sorted: Vec<(String, String, String)> = marks
        .iter()
        .filter(|(channel, root, ts)| {
            !channel.is_empty() && !root.is_empty() && parse_slack_ts(ts).is_some()
        })
        .cloned()
        .collect();
    sorted.sort();
    sorted.truncate(MAX_MARKS);
    let rows: Vec<Value> = sorted
        .iter()
        .map(|(channel, root, ts)| json!([channel, root, ts]))
        .collect();
    let value = json!({
        "version": CHECKPOINT_VERSION,
        "team": team,
        "marks": rows,
    });
    let bytes = serde_json::to_vec(&value)
        .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidData, error))?;
    atomic_write_0600(path, &bytes)
}

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Same-directory atomic replacement with restrictive permissions,
/// mirroring the config writer's shape with std-only code: unique
/// temp (`O_EXCL` at `0600` on Unix), fsync, rename. On any failure
/// the temp is removed and the previous file is untouched.
fn atomic_write_0600(path: &Path, data: &[u8]) -> std::io::Result<()> {
    use std::io::Write as _;

    let file_name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "checkpoint has no file name",
            )
        })?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let (temp, mut file) = loop {
        let counter = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let mut candidate = path.to_path_buf();
        candidate.set_file_name(format!("{file_name}.tmp-{}-{counter}", std::process::id()));
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            options.mode(0o600);
        }
        match options.open(&candidate) {
            Ok(file) => break (candidate, file),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error),
        }
    };
    let result = (|| -> std::io::Result<()> {
        file.write_all(data)?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&temp, path)
    })();
    if let Err(error) = result {
        let _ = std::fs::remove_file(&temp);
        return Err(error);
    }
    Ok(())
}

/// A missed message keyed by its parsed numeric `ts`.
type Stamped<'a> = ((i64, i64), &'a (String, String));

/// Messages strictly between the watermark and the incoming `ts`,
/// sorted by numeric `ts`. `(message ts, text)` pairs with an
/// unparseable `ts` or empty text never qualify; an unparseable
/// incoming `ts` cannot bound the interval, so nothing qualifies. An
/// unparseable (or absent) watermark leaves the lower bound open.
pub fn select_missed_context(
    messages: &[(String, String)],
    watermark_ts: Option<&str>,
    incoming_ts: &str,
) -> Vec<(String, String)> {
    let Some(incoming) = parse_slack_ts(incoming_ts) else {
        return Vec::new();
    };
    let lower = watermark_ts.and_then(parse_slack_ts);
    let mut missed: Vec<Stamped<'_>> = messages
        .iter()
        .filter_map(|pair| {
            if pair.1.is_empty() {
                return None;
            }
            let ts = parse_slack_ts(&pair.0)?;
            if ts >= incoming {
                return None;
            }
            if lower.is_some_and(|low| ts <= low) {
                return None;
            }
            Some((ts, pair))
        })
        .collect();
    missed.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.0.cmp(&b.1.0)));
    missed.into_iter().map(|(_, pair)| pair.clone()).collect()
}

/// Render missed messages as quoted background with the current text
/// verbatim at the end. Empty input returns the current text
/// unchanged. Otherwise the block (header plus quoted lines,
/// oldest first) is capped at [`CONTEXT_MAX_BYTES`]; lines that do
/// not fit are dropped, and a first line larger than the whole budget
/// is truncated at a char boundary so some context always survives.
pub fn render_context_block(missed: &[(String, String)], current_text: &str) -> String {
    if missed.is_empty() {
        return current_text.to_owned();
    }
    let mut block = String::from(CONTEXT_HEADER);
    for (ts, text) in missed {
        let mut line = format!("\n> [{ts}] {text}");
        let room = CONTEXT_MAX_BYTES.saturating_sub(block.len());
        if line.len() > room {
            if block.len() == CONTEXT_HEADER.len() {
                line.truncate(char_boundary_at_or_below(&line, room));
                block.push_str(&line);
            }
            break;
        }
        block.push_str(&line);
    }
    block.push_str("\n\n");
    block.push_str(current_text);
    block
}

/// Largest byte index `<= max` that is a char boundary in `s`.
fn char_boundary_at_or_below(s: &str, max: usize) -> usize {
    let mut end = max.min(s.len());
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    end
}

/// Bounded TTL cache of thread-root lookups (`conversations.history`
/// fallback): `(channel, root)` to the root message text. Caps at
/// [`ROOT_CACHE_CAP`] entries (oldest evicted first); entries older
/// than [`ROOT_CACHE_TTL`] read as misses.
#[derive(Debug, Default)]
pub struct RootLookupCache {
    entries: HashMap<(String, String), (Instant, String)>,
    order: VecDeque<(String, String)>,
}

impl RootLookupCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Cached root text, or `None` on a miss or a stale entry (stale
    /// entries are pruned on read).
    pub fn get(&mut self, channel: &str, root: &str) -> Option<String> {
        self.get_at(channel, root, Instant::now())
    }

    fn get_at(&mut self, channel: &str, root: &str, now: Instant) -> Option<String> {
        let key = (channel.to_owned(), root.to_owned());
        match self.entries.get(&key) {
            Some((at, text)) if now.duration_since(*at) < ROOT_CACHE_TTL => Some(text.clone()),
            Some(_) => {
                self.entries.remove(&key);
                self.order.retain(|known| known != &key);
                None
            }
            None => None,
        }
    }

    /// Remember one root lookup, evicting oldest entries past the cap.
    pub fn insert(&mut self, channel: &str, root: &str, text: String) {
        let key = (channel.to_owned(), root.to_owned());
        if self.entries.contains_key(&key) {
            self.order.retain(|known| known != &key);
        }
        self.order.push_back(key.clone());
        self.entries.insert(key, (Instant::now(), text));
        while self.entries.len() > ROOT_CACHE_CAP {
            match self.order.pop_front() {
                Some(old) => {
                    self.entries.remove(&old);
                }
                None => break,
            }
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// What one rehydration attempt produced. The adapter replaces the
/// admitted event's text with [`HydrateOutcome::text`] (one event —
/// missed messages never become separate events) and records
/// [`HydrateOutcome::diagnostic`] when present.
pub struct HydrateOutcome {
    /// Current text verbatim, or context block plus current text.
    pub text: String,
    /// Whether quoted background was added.
    pub hydrated: bool,
    /// Fixed diagnostic (today only [`MISSING_SCOPE_DIAGNOSTIC`]).
    pub diagnostic: Option<&'static str>,
}

/// Enrich one admitted thread reply with missed context. Reads the
/// watermark first (the caller passes the pre-admission value),
/// fetches at most one `conversations.replies` page, and falls back
/// to one cached `conversations.history` root lookup when the thread
/// is unavailable via replies. Never advances any watermark itself;
/// persistence stays with the settlement path.
pub async fn hydrate_thread_text(
    transport: &dyn SlackTransport,
    root_cache: &Mutex<RootLookupCache>,
    channel: &str,
    root: &str,
    watermark_ts: Option<&str>,
    incoming_ts: &str,
    current_text: &str,
) -> HydrateOutcome {
    let unchanged = || HydrateOutcome {
        text: current_text.to_owned(),
        hydrated: false,
        diagnostic: None,
    };
    if channel.is_empty() || root.is_empty() || parse_slack_ts(incoming_ts).is_none() {
        return unchanged();
    }
    let mut payload = json!({
        "channel": channel,
        "ts": root,
        "latest": incoming_ts,
        "inclusive": false,
        "limit": REPLIES_LIMIT,
    });
    if let Some(watermark) = watermark_ts
        && parse_slack_ts(watermark).is_some()
    {
        payload["oldest"] = json!(watermark);
    }
    match transport.api_call("conversations.replies", &payload).await {
        Ok(body) => {
            let messages = reply_messages(&body);
            let missed = select_missed_context(&messages, watermark_ts, incoming_ts);
            if missed.is_empty() {
                return unchanged();
            }
            HydrateOutcome {
                text: render_context_block(&missed, current_text),
                hydrated: true,
                diagnostic: None,
            }
        }
        Err(TransportError::Api(code)) if code == "missing_scope" => HydrateOutcome {
            text: current_text.to_owned(),
            hydrated: false,
            diagnostic: Some(MISSING_SCOPE_DIAGNOSTIC),
        },
        Err(_) => {
            // The thread is unavailable via replies: fall back to one
            // cached `conversations.history` lookup of the exact root.
            match history_root_text(transport, root_cache, channel, root).await {
                Some(root_text) => {
                    let missed = select_missed_context(
                        &[(root.to_owned(), root_text)],
                        watermark_ts,
                        incoming_ts,
                    );
                    if missed.is_empty() {
                        return unchanged();
                    }
                    HydrateOutcome {
                        text: render_context_block(&missed, current_text),
                        hydrated: true,
                        diagnostic: None,
                    }
                }
                None => unchanged(),
            }
        }
    }
}

/// `(ts, text)` pairs from a `conversations.replies` (or
/// `conversations.history`) body. Rows without a string `ts` are
/// dropped; text defaults to empty (filtered later as non-context).
fn reply_messages(body: &Value) -> Vec<(String, String)> {
    body.get("messages")
        .and_then(Value::as_array)
        .map(|messages| {
            messages
                .iter()
                .filter_map(|message| {
                    let ts = message.get("ts")?.as_str().filter(|ts| !ts.is_empty())?;
                    let text = message.get("text").and_then(Value::as_str).unwrap_or("");
                    Some((ts.to_owned(), text.to_owned()))
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Root message text via `conversations.history` with the exact root
/// `ts` (`latest=<root>`, `inclusive=true`, `limit=1`), served from
/// the 60 s root cache when fresh. `None` when the lookup fails or
/// the returned message is not exactly the root.
async fn history_root_text(
    transport: &dyn SlackTransport,
    root_cache: &Mutex<RootLookupCache>,
    channel: &str,
    root: &str,
) -> Option<String> {
    if let Some(cached) = root_cache
        .lock()
        .expect("root cache lock")
        .get(channel, root)
    {
        return Some(cached);
    }
    let body = transport
        .api_call(
            "conversations.history",
            &json!({
                "channel": channel,
                "latest": root,
                "inclusive": true,
                "limit": 1,
            }),
        )
        .await
        .ok()?;
    let message = body.get("messages").and_then(Value::as_array)?.first()?;
    if message.get("ts").and_then(Value::as_str) != Some(root) {
        return None;
    }
    let text = message.get("text").and_then(Value::as_str).unwrap_or("");
    if text.is_empty() {
        return None;
    }
    root_cache
        .lock()
        .expect("root cache lock")
        .insert(channel, root, text.to_owned());
    Some(text.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport::FakeTransport;
    use crate::watermark::ThreadWatermarks;
    use std::sync::Arc;

    /// Unique scratch file under the process temp dir (no new
    /// dependencies: std only).
    fn scratch_path(tag: &str) -> std::path::PathBuf {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "hermes-slack-rehydrate-{}-{}-{n}.json",
            std::process::id(),
            tag
        ))
    }

    fn write_scratch(path: &Path, body: &str) {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).expect("scratch dir");
        }
        std::fs::write(path, body).expect("scratch write");
    }

    #[tokio::test]
    async fn restarted_thread_uses_only_missed_context() {
        // Restart from a checkpoint: the settled watermark for
        // (C1, root 1.000001) is 2.000001.
        let path = scratch_path("restarted");
        write_scratch(
            &path,
            r#"{"version":1,"team":"T1","marks":[["C1","1.000001","2.000001"]]}"#,
        );
        let watermarks = ThreadWatermarks::new();
        let restored = watermarks.restore(&load_checkpoint_marks(&path, "T1"));
        assert_eq!(restored, 1);
        let _ = std::fs::remove_file(&path);

        // The thread gained 3.000001 while the bot was away; 1.000001
        // predates the watermark and 4.000001 is the live message.
        let fake = Arc::new(FakeTransport::new());
        fake.queue_api_result(Ok(json!({
            "ok": true,
            "messages": [
                {"type": "message", "user": "U1", "text": "old root", "ts": "1.000001"},
                {"type": "message", "user": "U1", "text": "missed middle", "ts": "3.000001"},
                {"type": "message", "user": "U1", "text": "current", "ts": "4.000001"},
            ],
        })));
        let root_cache = Mutex::new(RootLookupCache::new());
        let watermark = watermarks.watermark("C1", "1.000001");
        let outcome = hydrate_thread_text(
            fake.as_ref() as &dyn SlackTransport,
            &root_cache,
            "C1",
            "1.000001",
            watermark.as_deref(),
            "4.000001",
            "current",
        )
        .await;

        // One enriched event: only the missed message is quoted, and
        // the live text closes the message verbatim.
        assert!(outcome.hydrated);
        assert!(outcome.text.contains("missed middle"));
        assert!(!outcome.text.contains("old root"));
        assert!(outcome.text.ends_with("current"));
        assert!(outcome.text.starts_with(CONTEXT_HEADER));
        assert!(outcome.diagnostic.is_none());

        // The wire call pins the S6 contract exactly.
        let calls = fake.api_calls();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "conversations.replies");
        assert_eq!(
            calls[0].1.get("channel").and_then(Value::as_str),
            Some("C1")
        );
        assert_eq!(
            calls[0].1.get("ts").and_then(Value::as_str),
            Some("1.000001")
        );
        assert_eq!(
            calls[0].1.get("oldest").and_then(Value::as_str),
            Some("2.000001")
        );
        assert_eq!(
            calls[0].1.get("latest").and_then(Value::as_str),
            Some("4.000001")
        );
        assert_eq!(
            calls[0].1.get("inclusive").and_then(Value::as_bool),
            Some(false)
        );
        assert_eq!(
            calls[0].1.get("limit").and_then(Value::as_u64),
            Some(REPLIES_LIMIT)
        );
    }

    #[tokio::test]
    async fn missing_scope_keeps_current_turn_with_fixed_diagnostic() {
        // Without the history scope the adapter keeps least privilege
        // (no user-token retry, no escalation): the admitted turn flows
        // through verbatim with one fixed diagnostic.
        let fake = Arc::new(FakeTransport::new());
        fake.queue_api_result(Err(TransportError::Api("missing_scope".to_owned())));
        let root_cache = Mutex::new(RootLookupCache::new());
        let outcome = hydrate_thread_text(
            fake.as_ref() as &dyn SlackTransport,
            &root_cache,
            "C1",
            "1.000001",
            Some("2.000001"),
            "4.000001",
            "current",
        )
        .await;
        assert!(!outcome.hydrated);
        assert_eq!(outcome.text, "current");
        assert_eq!(outcome.diagnostic, Some(MISSING_SCOPE_DIAGNOSTIC));
        // No fallback lookup: least privilege means no second call.
        assert_eq!(fake.api_calls().len(), 1);
    }

    #[tokio::test]
    async fn history_fallback_covers_root_unavailable_via_replies() {
        // The thread is unavailable via replies (e.g. the root predates
        // retention), but the exact root is fetchable via history and
        // newer than the watermark: it becomes the quoted background.
        let fake = Arc::new(FakeTransport::new());
        fake.queue_api_result(Err(TransportError::Api("thread_not_found".to_owned())));
        fake.queue_api_result(Ok(json!({
            "ok": true,
            "messages": [
                {"type": "message", "user": "U1", "text": "root opener", "ts": "1.000001"},
            ],
        })));
        fake.queue_api_result(Err(TransportError::Api("thread_not_found".to_owned())));
        let root_cache = Mutex::new(RootLookupCache::new());
        let outcome = hydrate_thread_text(
            fake.as_ref() as &dyn SlackTransport,
            &root_cache,
            "C1",
            "1.000001",
            None,
            "4.000001",
            "current",
        )
        .await;
        assert!(outcome.hydrated);
        assert!(outcome.text.contains("root opener"));
        assert!(outcome.text.ends_with("current"));
        let calls = fake.api_calls();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[1].0, "conversations.history");
        assert_eq!(
            calls[1].1.get("latest").and_then(Value::as_str),
            Some("1.000001")
        );
        // A second attempt retries replies but serves the root from
        // cache: three calls total, no second history fetch.
        let outcome = hydrate_thread_text(
            fake.as_ref() as &dyn SlackTransport,
            &root_cache,
            "C1",
            "1.000001",
            None,
            "5.000001",
            "later",
        )
        .await;
        assert!(outcome.hydrated);
        assert!(outcome.text.contains("root opener"));
        let calls = fake.api_calls();
        assert_eq!(calls.len(), 3);
        assert!(
            calls
                .iter()
                .filter(|call| call.0 == "conversations.history")
                .count()
                == 1
        );
    }

    #[test]
    fn checkpoint_roundtrip_is_sorted_capped_and_id_only() {
        let path = scratch_path("roundtrip");
        let marks = vec![
            (
                "C2".to_owned(),
                "1.000001".to_owned(),
                "1.000002".to_owned(),
            ),
            (
                "C1".to_owned(),
                "9.000001".to_owned(),
                "9.000005".to_owned(),
            ),
            (
                "C1".to_owned(),
                "1.000001".to_owned(),
                "2.000001".to_owned(),
            ),
        ];
        save_checkpoint_marks(&path, "T1", &marks).expect("save ok");
        let loaded = load_checkpoint_marks(&path, "T1");
        assert_eq!(loaded.len(), 3);
        assert!(loaded.windows(2).all(|pair| pair[0] <= pair[1]));
        assert_eq!(
            loaded[0],
            (
                "C1".to_owned(),
                "1.000001".to_owned(),
                "2.000001".to_owned()
            )
        );
        // Bodies never persist: the file carries only version, team,
        // and mark triples.
        let raw = std::fs::read_to_string(&path).expect("read back");
        assert!(!raw.contains("missed middle"));
        let value: Value = serde_json::from_str(&raw).expect("valid json");
        assert_eq!(value.get("version").and_then(Value::as_u64), Some(1));
        assert_eq!(value.get("team").and_then(Value::as_str), Some("T1"));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = std::fs::metadata(&path)
                .expect("metadata")
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600);
        }
        let _ = std::fs::remove_file(&path);
    }

    #[cfg(unix)]
    #[test]
    fn checkpoint_rejects_symlinks() {
        let target = scratch_path("symlink-target");
        write_scratch(
            &target,
            r#"{"version":1,"team":"T1","marks":[["C1","1.000001","2.000001"]]}"#,
        );
        let link = scratch_path("symlink-link");
        let _ = std::fs::remove_file(&link);
        std::os::unix::fs::symlink(&target, &link).expect("symlink");
        assert!(load_checkpoint_marks(&link, "T1").is_empty());
        let _ = std::fs::remove_file(&link);
        let _ = std::fs::remove_file(&target);
    }

    #[test]
    fn root_cache_evicts_oldest_past_cap() {
        let mut cache = RootLookupCache::new();
        for n in 0..(ROOT_CACHE_CAP + 10) {
            cache.insert("C1", &format!("{n}.000001"), format!("text {n}"));
        }
        assert_eq!(cache.len(), ROOT_CACHE_CAP);
        assert!(cache.get("C1", "0.000001").is_none());
        assert_eq!(cache.get("C1", "10.000001").as_deref(), Some("text 10"));
    }

    #[test]
    fn watermark_requires_team_match() {
        // A T2 checkpoint must restore nothing onto a T1 adapter.
        let path = scratch_path("team");
        write_scratch(
            &path,
            r#"{"version":1,"team":"T2","marks":[["C1","1.000001","2.000001"]]}"#,
        );
        let marks = load_checkpoint_marks(&path, "T1");
        assert!(marks.is_empty());
        let watermarks = ThreadWatermarks::new();
        assert_eq!(watermarks.restore(&marks), 0);
        assert!(watermarks.watermark("C1", "1.000001").is_none());
        let _ = std::fs::remove_file(&path);

        // A wrong-version checkpoint restores nothing either.
        let bad_version = scratch_path("version");
        write_scratch(
            &bad_version,
            r#"{"version":2,"team":"T1","marks":[["C1","1.000001","2.000001"]]}"#,
        );
        assert!(load_checkpoint_marks(&bad_version, "T1").is_empty());
        let _ = std::fs::remove_file(&bad_version);
    }
}
