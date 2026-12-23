//! D7 missed-message recovery: bounded backfill after reconnects.
//!
//! Discord never replays gateway traffic lost while the bot is down,
//! so after a cold READY (or a fresh identify on a new connection) the
//! live task runs one bounded scanner job: it pages recent channel
//! history over REST, admits each message through D1's normalizer with
//! the same routing gates as live dispatch, and offers the survivors
//! in snowflake order. Core dedup covers every accepted replay, which
//! replaces upstream's three independent re-dispatch attempts.
//!
//! Progress lives in the JSON checkpoint from the Interfaces section
//! (`<profile home>/gateway/discord-<account>.json`):
//! `{"version":1,"account":"42","cursors":{"channel":"message"},
//! "threads":["thread"]}`. Only message ids are stored, never bodies.
//! Writes use the same-directory temp file plus rename shape as the
//! config writer (0600 on Unix) with std-only code. A checkpoint from
//! another account — or behind a symlink — yields no cursor at all.
//!
//! Cursor rule: only an unbroken settled prefix advances a channel's
//! cursor. An unsettled gap stops it, and the next scan resumes after
//! the last settled id, never skipping. A failed checkpoint write
//! keeps the previous file (the rename never lands), so the next scan
//! replays from the old cursor and dedup absorbs the duplicates.

use std::collections::{HashMap, HashSet};
use std::fs::OpenOptions;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{Value, json};

use crate::adapter::parse_rfc3339_to_epoch;
use crate::pacing::BucketPacer;
use crate::transport::{RestTransport, request_paced};

/// Checkpoint schema version accepted by [`load_checkpoint`].
pub const CHECKPOINT_VERSION: u32 = 1;
/// Upper bound on channel cursors retained in one checkpoint file.
pub const MAX_CHANNEL_CURSORS: usize = 1000;
/// Default lookback for scans without a cursor, in seconds.
pub const DEFAULT_WINDOW_SECONDS: u64 = 21600;
/// Minimum lookback: narrower windows miss real outages.
pub const MIN_WINDOW_SECONDS: u64 = 60;
/// Default candidate cap per scan.
pub const DEFAULT_PAGE_LIMIT: u16 = 100;
/// Candidate cap floor.
pub const MIN_PAGE_LIMIT: u16 = 1;
/// Candidate cap ceiling.
pub const MAX_PAGE_LIMIT: u16 = 500;
/// Maximum messages fetched per history request.
pub const PAGE_SIZE: u16 = 100;
/// Default dispatch cap per scan.
pub const DEFAULT_MAX_DISPATCHES: u16 = 10;
/// Dispatch cap floor.
pub const MIN_MAX_DISPATCHES: u16 = 1;
/// Dispatch cap ceiling.
pub const MAX_MAX_DISPATCHES: u16 = 100;
/// Unix file mode for new checkpoint files.
pub const CHECKPOINT_MODE: u32 = 0o600;

/// Discord ids are non-empty ASCII digit strings.
pub fn is_numeric_id(raw: &str) -> bool {
    !raw.is_empty() && raw.bytes().all(|b| b.is_ascii_digit())
}

/// Clamp the scan lookback to the Interfaces bound (floor only, like
/// the Python reader: wider windows stay as configured).
pub fn clamp_window_seconds(value: u64) -> u64 {
    value.max(MIN_WINDOW_SECONDS)
}

/// Clamp the candidate cap to 1..=500.
pub fn clamp_limit(value: u16) -> u16 {
    value.clamp(MIN_PAGE_LIMIT, MAX_PAGE_LIMIT)
}

/// Clamp the dispatch cap to 1..=100.
pub fn clamp_max_dispatches(value: u16) -> u16 {
    value.clamp(MIN_MAX_DISPATCHES, MAX_MAX_DISPATCHES)
}

/// Sort message ids ascending by snowflake value; unparseable ids
/// sort lexically after nothing in particular but deterministically.
pub fn sort_snowflake_ids(ids: &mut [String]) {
    ids.sort_by(|a, b| match (a.parse::<u64>(), b.parse::<u64>()) {
        (Ok(x), Ok(y)) => x.cmp(&y).then_with(|| a.cmp(b)),
        _ => a.cmp(b),
    });
}

/// Cursor after settlement: the last id of the unbroken settled
/// prefix over `ordered_ids` (ascending). An unsettled gap stops the
/// cursor there, so a restart replays from the last settled id and
/// never skips. With no settled id the previous cursor is kept.
pub fn advance_cursor(
    previous: Option<&str>,
    ordered_ids: &[String],
    settled: &[bool],
) -> Option<String> {
    let mut cursor = previous.map(str::to_owned);
    for (id, done) in ordered_ids.iter().zip(settled.iter()) {
        if *done {
            cursor = Some(id.clone());
        } else {
            break;
        }
    }
    cursor
}

/// Durable D7 progress: per-channel cursors plus known thread ids.
/// No message bodies are ever stored here.
#[derive(Debug, Default, Clone)]
pub struct CheckpointData {
    pub cursors: HashMap<String, String>,
    pub threads: Vec<String>,
}

/// Load durable progress for `account_id`. Missing, unreadable,
/// unparseable, versioned, or foreign-account files — and any path
/// that is a symlink — yield empty progress, never a cursor.
pub fn load_checkpoint(path: &Path, account_id: &str) -> CheckpointData {
    let empty = CheckpointData::default();
    let kind = match std::fs::symlink_metadata(path) {
        Ok(meta) => meta.file_type(),
        Err(_) => return empty,
    };
    if kind.is_symlink() {
        return empty;
    }
    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(_) => return empty,
    };
    let value: Value = match serde_json::from_slice(&bytes) {
        Ok(value) => value,
        Err(_) => return empty,
    };
    let object = match value.as_object() {
        Some(object) => object,
        None => return empty,
    };
    if object.get("version").and_then(Value::as_u64) != Some(CHECKPOINT_VERSION as u64) {
        return empty;
    }
    if object.get("account").and_then(Value::as_str) != Some(account_id) {
        return empty;
    }
    let mut data = CheckpointData::default();
    if let Some(cursors) = object.get("cursors").and_then(Value::as_object) {
        let mut keys: Vec<&String> = cursors.keys().collect();
        keys.sort();
        for key in keys.into_iter().take(MAX_CHANNEL_CURSORS) {
            if let Some(id) = cursors.get(key).and_then(Value::as_str)
                && is_numeric_id(key)
                && is_numeric_id(id)
            {
                data.cursors.insert(key.clone(), id.to_owned());
            }
        }
    }
    if let Some(threads) = object.get("threads").and_then(Value::as_array) {
        for thread in threads {
            if let Some(id) = thread.as_str()
                && is_numeric_id(id)
                && !data.threads.iter().any(|known| known == id)
            {
                data.threads.push(id.to_owned());
            }
        }
    }
    data
}

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Same-directory atomic replacement with restrictive permissions,
/// mirroring the config writer's shape with std-only code: unique
/// temp (`O_EXCL` at 0600 on Unix), fsync, rename. On any failure the
/// temp is removed and the previous file is untouched.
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
            options.mode(CHECKPOINT_MODE);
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

/// Persist cursors and known threads for `account_id`. Cursors are
/// capped at [`MAX_CHANNEL_CURSORS`] (sorted, first wins); threads
/// keep numeric ids deduplicated. Bodies are never written: ids only.
pub fn save_checkpoint(
    path: &Path,
    account_id: &str,
    cursors: &HashMap<String, String>,
    threads: &[String],
) -> std::io::Result<()> {
    let mut keys: Vec<&String> = cursors
        .iter()
        .filter(|(channel, id)| is_numeric_id(channel) && is_numeric_id(id))
        .map(|(channel, _)| channel)
        .collect();
    keys.sort();
    let mut cursor_map = serde_json::Map::with_capacity(keys.len().min(MAX_CHANNEL_CURSORS));
    for key in keys.into_iter().take(MAX_CHANNEL_CURSORS) {
        if let Some(id) = cursors.get(key) {
            cursor_map.insert(key.clone(), Value::String(id.clone()));
        }
    }
    let mut seen = HashSet::new();
    let mut thread_list = Vec::new();
    for thread in threads {
        if is_numeric_id(thread) && seen.insert(thread.clone()) {
            thread_list.push(Value::String(thread.clone()));
        }
    }
    let value = json!({
        "version": CHECKPOINT_VERSION,
        "account": account_id,
        "cursors": Value::Object(cursor_map),
        "threads": Value::Array(thread_list),
    });
    let bytes = serde_json::to_vec(&value)
        .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidData, error))?;
    atomic_write_0600(path, &bytes)
}

/// Tuned D7 scan bounds for one account.
#[derive(Debug, Clone)]
pub struct RecoveryParams {
    pub enabled: bool,
    /// `None` means unset (scan the allowed/free union); `Some(vec![])`
    /// is an explicit empty that disables the scan.
    pub channels: Option<Vec<String>>,
    pub window_seconds: u64,
    pub limit: u16,
    pub max_dispatches: u16,
}

impl RecoveryParams {
    pub fn window_seconds_clamped(&self) -> u64 {
        clamp_window_seconds(self.window_seconds)
    }

    pub fn limit_clamped(&self) -> u16 {
        clamp_limit(self.limit)
    }

    pub fn max_dispatches_clamped(&self) -> u16 {
        clamp_max_dispatches(self.max_dispatches)
    }
}

/// Why a scan covers no channel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScanScopeError {
    /// A wildcard channel entry: listing every channel is a setup
    /// error, so the scan is skipped for this connection.
    Wildcard,
}

/// Channels one scan covers: `None` (unset) defaults to the union
/// of the configured numeric allowed/free channels; `Some([])`
/// (explicitly empty) disables the scan even when the union is
/// non-empty, matching upstream; `Some(list)` scans exactly the
/// numeric ids in the list. An empty result disables the scan (no
/// channels). A wildcard entry is a setup error.
pub fn resolve_scan_channels(
    configured: Option<&[String]>,
    allowed: &[String],
    free: &[String],
) -> Result<Vec<String>, ScanScopeError> {
    let mut out: Vec<String> = match configured {
        None => {
            let mut union = HashSet::new();
            for entry in allowed.iter().chain(free.iter()) {
                if is_numeric_id(entry) {
                    union.insert(entry.clone());
                }
            }
            union.into_iter().collect()
        }
        Some(list) => {
            if list.iter().any(|entry| entry == "*") {
                return Err(ScanScopeError::Wildcard);
            }
            list.iter()
                .filter(|entry| is_numeric_id(entry))
                .cloned()
                .collect()
        }
    };
    out.sort();
    out.dedup();
    Ok(out)
}

/// Whether `parent` admits scanning for a known thread: ignored
/// parents always lose; an empty allowlist admits every other parent.
pub fn parent_allowed(parent: &str, allowed: &[String], ignored: &[String]) -> bool {
    let listed = |list: &[String]| list.iter().any(|entry| entry == "*" || entry == parent);
    if listed(ignored) {
        return false;
    }
    if allowed.is_empty() {
        return true;
    }
    listed(allowed)
}

/// `GET channels/{id}/messages?limit=<n>&after=<cursor>`; without a
/// cursor the query carries only the limit.
pub fn history_path(channel_id: &str, per_request: u16, after: Option<&str>) -> String {
    match after {
        Some(cursor) => {
            format!("channels/{channel_id}/messages?limit={per_request}&after={cursor}")
        }
        None => format!("channels/{channel_id}/messages?limit={per_request}"),
    }
}

/// What one history fetch decided.
#[derive(Debug)]
pub enum PageFetch {
    /// 2xx with a parsed message array (possibly empty: exhausted).
    Messages(Vec<Value>),
    /// 403 (or another client error): skip the channel for this
    /// connection and leave its cursor untouched.
    Forbidden,
    /// Transport failure, 429 over budget, or 5xx: retry with the D2
    /// backoff, then give up the channel without touching its cursor.
    Transient,
}

/// Fetch one history page over the paced transport.
pub async fn fetch_history_page(
    transport: &dyn RestTransport,
    pacer: &Mutex<BucketPacer>,
    channel_id: &str,
    per_request: u16,
    after: Option<&str>,
) -> PageFetch {
    let path = history_path(channel_id, per_request, after);
    let outcome = match request_paced(transport, pacer, "GET", &path, &Value::Null).await {
        Ok(outcome) => outcome,
        Err(_) => return PageFetch::Transient,
    };
    if !(200..300).contains(&outcome.status) {
        if outcome.status == 429 || outcome.status >= 500 {
            return PageFetch::Transient;
        }
        return PageFetch::Forbidden;
    }
    match serde_json::from_slice::<Value>(&outcome.body) {
        Ok(Value::Array(items)) => PageFetch::Messages(items),
        _ => PageFetch::Transient,
    }
}

/// Keep messages with numeric ids, drop anything older than
/// `cutoff` when one is set (cold scans without a cursor), and sort
/// ascending by snowflake before offering.
pub fn select_offerable(messages: &[Value], cutoff: Option<f64>) -> Vec<(String, Value)> {
    let mut kept: Vec<(String, Value)> = Vec::new();
    for message in messages {
        let object = match message.as_object() {
            Some(object) => object,
            None => continue,
        };
        let id = match object.get("id").and_then(Value::as_str) {
            Some(id) if is_numeric_id(id) => id.to_owned(),
            _ => continue,
        };
        if let Some(since) = cutoff {
            let timestamp = object
                .get("timestamp")
                .and_then(Value::as_str)
                .and_then(parse_rfc3339_to_epoch);
            match timestamp {
                Some(moment) if moment >= since => {}
                _ => continue,
            }
        }
        kept.push((id, message.clone()));
    }
    kept.sort_by(|a, b| match (a.0.parse::<u64>(), b.0.parse::<u64>()) {
        (Ok(x), Ok(y)) => x.cmp(&y).then_with(|| a.0.cmp(&b.0)),
        _ => a.0.cmp(&b.0),
    });
    kept
}

/// Offered ids for one channel plus per-id settlement, in ascending
/// order. The persisted cursor is the unbroken settled prefix.
#[derive(Debug, Default, Clone)]
pub struct PendingPage {
    pub ids: Vec<String>,
    pub settled: Vec<bool>,
}

impl PendingPage {
    pub fn new(ids: Vec<String>) -> Self {
        let settled = vec![false; ids.len()];
        Self { ids, settled }
    }

    /// Record one settlement; true when the id belongs to this page.
    pub fn mark(&mut self, event_id: &str) -> bool {
        for (id, done) in self.ids.iter().zip(self.settled.iter_mut()) {
            if id == event_id {
                *done = true;
                return true;
            }
        }
        false
    }

    /// Extend with newly offered ids (deduplicated, order kept
    /// ascending); used when a later page offers more of the channel.
    pub fn extend(&mut self, more: Vec<String>) {
        for id in more {
            if !self.ids.iter().any(|known| known == &id) {
                self.ids.push(id);
                self.settled.push(false);
            }
        }
        let mut paired: Vec<(String, bool)> =
            self.ids.drain(..).zip(self.settled.drain(..)).collect();
        paired.sort_by(|a, b| match (a.0.parse::<u64>(), b.0.parse::<u64>()) {
            (Ok(x), Ok(y)) => x.cmp(&y).then_with(|| a.0.cmp(&b.0)),
            _ => a.0.cmp(&b.0),
        });
        for (id, done) in paired {
            self.ids.push(id);
            self.settled.push(done);
        }
    }

    /// Cursor over the unbroken settled prefix.
    pub fn cursor(&self, previous: Option<&str>) -> Option<String> {
        advance_cursor(previous, &self.ids, &self.settled)
    }

    /// True when every offered id settled.
    pub fn complete(&self) -> bool {
        self.settled.iter().all(|done| *done)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn checkpoint_dir(name: &str) -> std::path::PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|elapsed| elapsed.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "hermes-d7-{name}-{}-{nanos}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&dir).expect("temp dir");
        dir
    }

    #[test]
    fn recovery_cursor_stops_at_unsettled_gap() {
        let ids = vec!["101".to_owned(), "102".to_owned(), "103".to_owned()];
        let settled = vec![true, false, true];
        assert_eq!(
            advance_cursor(None, &ids, &settled),
            Some("101".to_owned()),
            "cursor must stop at the unsettled gap"
        );
        let dir = checkpoint_dir("gap");
        let path = dir.join("discord-42.json");
        let mut cursors = HashMap::new();
        cursors.insert("55".to_owned(), "101".to_owned());
        save_checkpoint(&path, "42", &cursors, &[]).expect("save");
        let loaded = load_checkpoint(&path, "42");
        assert_eq!(
            loaded.cursors.get("55").map(String::as_str),
            Some("101"),
            "restart queries after 101"
        );
    }

    #[test]
    fn recovery_refuses_foreign_checkpoint() {
        let dir = checkpoint_dir("foreign");
        let path = dir.join("discord-42.json");
        let mut cursors = HashMap::new();
        cursors.insert("55".to_owned(), "101".to_owned());
        save_checkpoint(&path, "42", &cursors, &["77".to_owned()]).expect("save");
        let loaded = load_checkpoint(&path, "99");
        assert!(
            loaded.cursors.is_empty(),
            "foreign account must yield no cursor"
        );
        assert!(
            loaded.threads.is_empty(),
            "foreign account must yield no progress"
        );
    }

    #[test]
    fn recovery_rejects_symlink_checkpoint() {
        let dir = checkpoint_dir("symlink");
        let real = dir.join("real.json");
        let mut cursors = HashMap::new();
        cursors.insert("55".to_owned(), "101".to_owned());
        save_checkpoint(&real, "42", &cursors, &[]).expect("save");
        let link = dir.join("discord-42.json");
        #[cfg(unix)]
        std::os::unix::fs::symlink(&real, &link).expect("symlink");
        #[cfg(unix)]
        {
            let loaded = load_checkpoint(&link, "42");
            assert!(loaded.cursors.is_empty(), "symlink must yield no cursor");
        }
    }

    #[test]
    fn recovery_scan_scope_defaults_and_wildcard() {
        let channels =
            resolve_scan_channels(None, &["11".to_owned()], &["22".to_owned(), "*".to_owned()])
                .expect("union");
        assert_eq!(channels, vec!["11".to_owned(), "22".to_owned()]);
        assert_eq!(
            resolve_scan_channels(Some(&["*".to_owned()]), &[], &[]),
            Err(ScanScopeError::Wildcard)
        );
        let explicit = resolve_scan_channels(Some(&["9".to_owned()]), &["11".to_owned()], &[])
            .expect("explicit");
        assert_eq!(explicit, vec!["9".to_owned()]);
    }

    #[test]
    fn recovery_explicit_empty_disables_despite_union() {
        let channels = resolve_scan_channels(Some(&[]), &["11".to_owned()], &["22".to_owned()])
            .expect("explicit empty resolves");
        assert!(
            channels.is_empty(),
            "explicit empty must disable, got {channels:?}"
        );
    }

    #[test]
    fn recovery_cursor_prefix_edges() {
        let ids = vec!["101".to_owned(), "102".to_owned()];
        assert_eq!(
            advance_cursor(Some("100"), &ids, &[true, true]),
            Some("102".to_owned())
        );
        assert_eq!(
            advance_cursor(Some("100"), &ids, &[false, true]),
            Some("100".to_owned())
        );
        assert_eq!(advance_cursor(None, &ids, &[false, false]), None);
    }

    #[test]
    fn recovery_bounds_match_interfaces() {
        assert_eq!(clamp_window_seconds(10), MIN_WINDOW_SECONDS);
        assert_eq!(
            clamp_window_seconds(DEFAULT_WINDOW_SECONDS),
            DEFAULT_WINDOW_SECONDS
        );
        assert_eq!(clamp_limit(0), MIN_PAGE_LIMIT);
        assert_eq!(clamp_limit(1000), MAX_PAGE_LIMIT);
        assert_eq!(clamp_max_dispatches(0), MIN_MAX_DISPATCHES);
        assert_eq!(clamp_max_dispatches(1000), MAX_MAX_DISPATCHES);
    }
}
