//! Checkpoint and catch-up replay for the Matrix sync loop (Plan 02 M5).
//!
//! A restart resumes from the last settled `next_batch` cursor stored at
//! `<profile home>/gateway/matrix-sync.json` as
//! `{"version":1,"user":"@bot:x","since":"s2","saved_at":1700000000}`.
//! Loading is confined with [`validate_state_path`](crate::store_path::validate_state_path):
//! an absent, expired, invalid or wrong-user checkpoint starts clean (no
//! trusted cursor). The catch-up window (`catch_up_window_seconds`,
//! default 0, clamped to 0–86400 s) bounds which offline events replay:
//! with 0, old events are skipped on process startup while the loop
//! still resumes from the last settled cursor on a live reconnect.
//! `next_batch` is persisted only after every admitted event in the
//! batch settles (policy drops count as settled); any offer failure or
//! negative settlement keeps the old cursor, and a failed write keeps
//! the previous token. Core dedup makes replay safe.

use crate::store_path::validate_state_path;
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Checkpoint schema version accepted by [`load_checkpoint`].
pub const CHECKPOINT_VERSION: u64 = 1;
/// Upper bound on the checkpoint file size; anything larger is invalid.
pub const CHECKPOINT_MAX_BYTES: usize = 8 * 1024;
/// Upper bound for `catch_up_window_seconds` (Python parity).
pub const MAX_CATCH_UP_WINDOW_SECONDS: u32 = 86_400;
/// Clock-skew grace on both window edges (Python parity: `saved_at - 5`,
/// `start - 5`).
pub const CATCH_UP_SKEW_MS: u64 = 5_000;
/// Newest events replayed per room (Python `cap`).
pub const MAX_EVENTS_PER_ROOM: usize = 20;
/// Newest events replayed overall (Python overall cap).
pub const MAX_EVENTS_TOTAL: usize = 100;
/// A checkpoint dated more than this far in the future is expired
/// (clock skew or a foreign file), never trusted.
pub const MAX_FUTURE_SKEW_SECS: f64 = 300.0;

/// Counter disambiguating temp files created by concurrent persists.
static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// A loaded, trusted checkpoint: the last settled cursor and when it
/// was saved (seconds since the Unix epoch, as stored).
#[derive(Debug, Clone, PartialEq)]
pub struct Checkpoint {
    /// The opaque `next_batch` cursor to resume from.
    pub since: String,
    /// `saved_at` from the file, in seconds since the Unix epoch.
    pub saved_at_secs: f64,
}

/// Why persisting a checkpoint failed. The previous file (if any) is
/// untouched: the write either atomically replaces it or fails.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum CheckpointError {
    /// The checkpoint path escapes the profile home (or is otherwise
    /// not a usable state path).
    #[error("checkpoint path is not inside the profile home")]
    OutsideProfileHome,
    /// The existing path is a symlink: never followed for
    /// credentials-adjacent state.
    #[error("checkpoint path is a symlink")]
    Symlink,
    /// The write itself failed; the previous token is kept.
    #[error("cannot persist checkpoint: {0}")]
    Io(String),
}

/// Clamp a raw `catch_up_window_seconds` value into `0..=86400`.
pub fn clamp_catch_up_window(seconds: u32) -> u32 {
    seconds.min(MAX_CATCH_UP_WINDOW_SECONDS)
}

/// Load and trust a checkpoint, or return `None` to start clean.
/// `None` covers every untrusted case: absent file, path outside the
/// profile home, symlink, oversized or unreadable file, invalid JSON,
/// wrong version, wrong user, empty cursor, or a non-positive or
/// far-future `saved_at` (expired).
pub fn load_checkpoint(
    path: &Path,
    profile_home: &Path,
    expected_user: &str,
) -> Option<Checkpoint> {
    let validated = validate_state_path(path, profile_home).ok()?;
    let metadata = std::fs::symlink_metadata(&validated).ok()?;
    if metadata.file_type().is_symlink() {
        return None;
    }
    if !metadata.is_file() || metadata.len() > CHECKPOINT_MAX_BYTES as u64 {
        return None;
    }
    let mut file = std::fs::File::open(&validated).ok()?;
    let mut body = Vec::new();
    {
        use std::io::Read;
        file.by_ref()
            .take((CHECKPOINT_MAX_BYTES + 1) as u64)
            .read_to_end(&mut body)
            .ok()?;
    }
    if body.len() > CHECKPOINT_MAX_BYTES {
        return None;
    }
    let parsed: Value = serde_json::from_slice(&body).ok()?;
    let obj = parsed.as_object()?;
    if obj.get("version").and_then(Value::as_u64) != Some(CHECKPOINT_VERSION) {
        return None;
    }
    // Python parity (`adapter_catch_up.load_since`): the stored user
    // must equal the current one exactly before the cursor is trusted.
    if obj.get("user").and_then(Value::as_str) != Some(expected_user) {
        return None;
    }
    let since = obj.get("since").and_then(Value::as_str)?;
    if since.is_empty() {
        return None;
    }
    let saved_at = obj.get("saved_at").and_then(Value::as_f64)?;
    if !saved_at.is_finite() || saved_at <= 0.0 {
        return None;
    }
    if saved_at > now_secs() + MAX_FUTURE_SKEW_SECS {
        return None;
    }
    Some(Checkpoint {
        since: since.to_owned(),
        saved_at_secs: saved_at,
    })
}

/// Blocking atomic persist used off the event loop via
/// [`persist_checkpoint`]: same-directory temp file created `O_EXCL`
/// with mode `0600` from birth on Unix, fsync, rename (mirrors the
/// `hermes-config` write-lock pattern with std-only I/O). The file
/// holds only the checkpoint JSON — never sync body bytes. Symlinks
/// are rejected before touching anything; on any failure the previous
/// file is untouched so the old token is kept.
pub fn save_checkpoint(
    path: &Path,
    profile_home: &Path,
    user: &str,
    since: &str,
    saved_at_secs: f64,
) -> Result<(), CheckpointError> {
    let validated =
        validate_state_path(path, profile_home).map_err(|_| CheckpointError::OutsideProfileHome)?;
    if std::fs::symlink_metadata(&validated)
        .map(|meta| meta.file_type().is_symlink())
        .unwrap_or(false)
    {
        return Err(CheckpointError::Symlink);
    }
    if since.is_empty() {
        return Err(CheckpointError::Io(
            "refusing to persist an empty cursor".to_owned(),
        ));
    }
    if !saved_at_secs.is_finite() || saved_at_secs <= 0.0 {
        return Err(CheckpointError::Io(
            "refusing to persist a non-positive saved_at".to_owned(),
        ));
    }
    let body = serde_json::json!({
        "version": CHECKPOINT_VERSION,
        "user": user,
        "since": since,
        "saved_at": saved_at_secs,
    });
    let data = serde_json::to_vec(&body).map_err(|e| CheckpointError::Io(e.to_string()))?;
    if data.len() > CHECKPOINT_MAX_BYTES {
        return Err(CheckpointError::Io(
            "checkpoint body exceeds 8 KiB".to_owned(),
        ));
    }
    let file_name = validated
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .ok_or_else(|| CheckpointError::Io("checkpoint path names no file".to_owned()))?;
    if let Some(parent) = validated.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .map_err(|e| CheckpointError::Io(format!("{}: {e}", parent.display())))?;
    }
    let (tmp, mut file) = loop {
        let counter = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let mut tmp = validated.to_path_buf();
        tmp.set_file_name(format!("{file_name}.tmp-{}-{counter}", std::process::id()));
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            options.mode(0o600);
        }
        match options.open(&tmp) {
            Ok(file) => break (tmp, file),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => {
                return Err(CheckpointError::Io(format!("{}: {e}", tmp.display())));
            }
        }
    };
    let write = (|| -> std::io::Result<()> {
        use std::io::Write;
        file.write_all(&data)?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&tmp, &validated)
    })();
    match write {
        Ok(()) => Ok(()),
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            Err(CheckpointError::Io(format!("{}: {e}", validated.display())))
        }
    }
}

/// Move [`save_checkpoint`] off the event loop: the blocking write
/// runs on a blocking thread, holding no lock across the await.
pub async fn persist_checkpoint(
    path: PathBuf,
    profile_home: PathBuf,
    user: String,
    since: String,
    saved_at_secs: f64,
) -> Result<(), CheckpointError> {
    tokio::task::spawn_blocking(move || {
        save_checkpoint(&path, &profile_home, &user, &since, saved_at_secs)
    })
    .await
    .map_err(|e| CheckpointError::Io(e.to_string()))?
}

/// Move [`load_checkpoint`] off the event loop.
pub async fn read_checkpoint(
    path: PathBuf,
    profile_home: PathBuf,
    expected_user: String,
) -> Option<Checkpoint> {
    tokio::task::spawn_blocking(move || load_checkpoint(&path, &profile_home, &expected_user))
        .await
        .ok()
        .flatten()
}

/// Eligible replay events selected from one resume sync body.
#[derive(Debug, Default)]
pub struct CatchUpSelection {
    /// `(room_id, event_ids)` with ids in timeline order (oldest
    /// first) for dispatch through M1 routing, per room. Rooms are
    /// ordered by room id for determinism.
    pub per_room: Vec<(String, Vec<String>)>,
    /// Every selected event id (exemption set).
    pub ids: HashSet<String>,
    /// Rooms whose timeline was `limited`: the server reports a gap
    /// that catch-up does not recover (local gap diagnostic).
    pub limited: Vec<String>,
    /// Whether any per-room or overall cap truncated the selection.
    pub overflow: bool,
}

/// Select old eligible events from a resume sync body (Python
/// `select_catch_up_ids`): time in
/// `[max(startup-window, saved_at-5), startup-5)`, sender not the bot,
/// rooms joined since save excluded, newest 20 per room and newest
/// 100 overall. Never synthesizes from unrelated history: only
/// events present in this body are selected.
pub fn select_catch_up(
    sync_body: &Value,
    startup_ms: u64,
    window_secs: u32,
    saved_at_secs: f64,
    user_id: &str,
) -> CatchUpSelection {
    let mut selection = CatchUpSelection::default();
    let window_ms = clamp_catch_up_window(window_secs) as u64 * 1000;
    let saved_ms = if saved_at_secs.is_finite() && saved_at_secs > 0.0 {
        (saved_at_secs * 1000.0) as u64
    } else {
        return selection;
    };
    let start_edge_ms = startup_ms.saturating_sub(CATCH_UP_SKEW_MS);
    let oldest_ms = startup_ms
        .saturating_sub(window_ms)
        .max(saved_ms.saturating_sub(CATCH_UP_SKEW_MS));
    let Some(join) = sync_body
        .get("rooms")
        .and_then(|rooms| rooms.get("join"))
        .and_then(Value::as_object)
    else {
        return selection;
    };
    // Newest-first candidates per room before the caps.
    let mut candidates: Vec<(String, Vec<(u64, String)>)> = Vec::with_capacity(join.len());
    for (room_id, room) in join {
        let timeline = room.get("timeline");
        if timeline
            .and_then(|t| t.get("limited"))
            .and_then(Value::as_bool)
            == Some(true)
        {
            selection.limited.push(room_id.clone());
        }
        let timeline_events: &[Value] = timeline
            .and_then(|t| t.get("events"))
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let state_events: &[Value] = room
            .get("state")
            .and_then(|s| s.get("events"))
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        // Rooms joined since the checkpoint were not visible when the
        // cursor was saved: their backlog never replays (Python
        // `_joined_since_checkpoint` over both event lists).
        if timeline_events
            .iter()
            .chain(state_events.iter())
            .any(|event| is_own_join_since(event, user_id, saved_ms))
        {
            continue;
        }
        let mut room_candidates = Vec::new();
        for event in timeline_events {
            let event_type = event.get("type").and_then(Value::as_str).unwrap_or("");
            if event_type != "m.room.message" && event_type != "m.room.encrypted" {
                continue;
            }
            let Some(event_id) = event
                .get("event_id")
                .and_then(Value::as_str)
                .filter(|id| !id.is_empty())
            else {
                continue;
            };
            // The saved_at guards cover clock skew: a host behind
            // skips more own-join rooms (above); a host ahead rejects
            // pre-checkpoint history at this per-event bound (Python
            // parity).
            if event
                .get("sender")
                .and_then(Value::as_str)
                .is_some_and(|sender| sender.trim().eq_ignore_ascii_case(user_id.trim()))
            {
                continue;
            }
            let ts_ms = event
                .get("origin_server_ts")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            if oldest_ms <= ts_ms && ts_ms < start_edge_ms {
                room_candidates.push((ts_ms, event_id.to_owned()));
            }
        }
        if room_candidates.len() > MAX_EVENTS_PER_ROOM {
            selection.overflow = true;
        }
        room_candidates.sort_by(|a, b| b.cmp(a));
        room_candidates.truncate(MAX_EVENTS_PER_ROOM);
        candidates.push((room_id.clone(), room_candidates));
    }
    let total: usize = candidates.iter().map(|(_, c)| c.len()).sum();
    if total > MAX_EVENTS_TOTAL {
        selection.overflow = true;
    }
    let mut flat: Vec<(u64, String, String)> = Vec::with_capacity(total);
    for (room_id, room_candidates) in &candidates {
        for (ts_ms, event_id) in room_candidates {
            flat.push((*ts_ms, event_id.clone(), room_id.clone()));
        }
    }
    flat.sort_by(|a, b| b.cmp(a));
    flat.truncate(MAX_EVENTS_TOTAL);
    let mut by_room: HashMap<&str, Vec<(u64, String)>> = HashMap::new();
    for (ts_ms, event_id, room_id) in &flat {
        selection.ids.insert(event_id.clone());
        by_room
            .entry(room_id.as_str())
            .or_default()
            .push((*ts_ms, event_id.clone()));
    }
    let mut rooms: Vec<&str> = by_room.keys().copied().collect();
    rooms.sort();
    for room_id in rooms {
        let mut events = by_room.remove(room_id).unwrap_or_default();
        // Dispatch order is timeline order (oldest first) per room.
        events.sort();
        selection.per_room.push((
            room_id.to_owned(),
            events.into_iter().map(|(_, id)| id).collect(),
        ));
    }
    selection.limited.sort();
    selection
}

/// Whether `event` shows the bot joining after the checkpoint was
/// saved (Python `_joined_since_checkpoint`).
fn is_own_join_since(event: &Value, user_id: &str, saved_ms: u64) -> bool {
    if event.get("type").and_then(Value::as_str) != Some("m.room.member") {
        return false;
    }
    if !event
        .get("state_key")
        .and_then(Value::as_str)
        .is_some_and(|key| key.trim().eq_ignore_ascii_case(user_id.trim()))
    {
        return false;
    }
    if event
        .get("content")
        .and_then(|content| content.get("membership"))
        .and_then(Value::as_str)
        != Some("join")
    {
        return false;
    }
    if event
        .get("unsigned")
        .and_then(|unsigned| unsigned.get("prev_content"))
        .and_then(|prev| prev.get("membership"))
        .and_then(Value::as_str)
        == Some("join")
    {
        return false;
    }
    let ts_ms = event
        .get("origin_server_ts")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    ts_ms.saturating_add(CATCH_UP_SKEW_MS) >= saved_ms
}

/// Settlement gate for one sync batch: the cursor advances to the
/// batch's `next_batch` only after every admitted event settles
/// positively. Policy drops count as settled (call [`settle`](Self::settle)
/// with `true`); an offer failure or a negative settlement keeps the
/// old cursor for retry.
#[derive(Debug)]
pub struct BatchGate {
    old_since: Option<String>,
    next_batch: Option<String>,
    expected: usize,
    settled_ok: usize,
    failed: bool,
}

impl BatchGate {
    /// A gate for a batch of `admitted` events moving the cursor from
    /// `old_since` to `next_batch`.
    pub fn new(old_since: Option<String>, next_batch: Option<String>, admitted: usize) -> Self {
        Self {
            old_since,
            next_batch,
            expected: admitted,
            settled_ok: 0,
            failed: false,
        }
    }

    /// The cursor this batch would replace (kept on any failure).
    pub fn old_since(&self) -> Option<&str> {
        self.old_since.as_deref()
    }

    /// Record one event's settlement: `true` settles (admitted or
    /// policy drop), `false` fails the batch (offer failure or
    /// negative result) so the old cursor is retried. Settles beyond
    /// `expected` still count toward completion.
    pub fn settle(&mut self, ok: bool) {
        self.settled_ok = self.settled_ok.saturating_add(1);
        if !ok {
            self.failed = true;
        }
    }

    /// Whether every admitted event has settled (positively or not).
    pub fn complete(&self) -> bool {
        self.settled_ok >= self.expected
    }

    /// The cursor to use next: `Some(next)` only when the batch is
    /// complete with no failure; `None` keeps the old cursor. Never
    /// blocks and holds no lock.
    pub fn advance_to(&self) -> Option<Option<String>> {
        if self.failed || !self.complete() {
            None
        } else {
            Some(self.next_batch.clone())
        }
    }
}

fn now_secs() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    const BOT: &str = "@bot:hs.example";

    fn profile() -> tempfile::TempDir {
        tempfile::tempdir().expect("temp profile home")
    }

    fn checkpoint_path(home: &Path) -> PathBuf {
        home.join("gateway").join("matrix-sync.json")
    }

    fn saved_at_now() -> f64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(1_700_000_000.0)
    }

    /// The checkpoint waits for every admitted event: a batch that
    /// settles true/false keeps the old file token, and only the
    /// true/true retry advances it to the new token.
    #[tokio::test]
    async fn sync_checkpoint_waits_for_every_event() {
        let home = profile();
        let path = checkpoint_path(home.path());
        let saved_at = saved_at_now();

        save_checkpoint(&path, home.path(), BOT, "s1", saved_at).expect("seed s1");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = std::fs::metadata(&path)
                .expect("seeded")
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600, "checkpoint must be owner-only");
        }
        assert_eq!(
            load_checkpoint(&path, home.path(), BOT).map(|c| c.since),
            Some("s1".to_owned())
        );

        // First attempt: one event settles, one does not.
        let mut gate = BatchGate::new(Some("s1".to_owned()), Some("s2".to_owned()), 2);
        gate.settle(true);
        gate.settle(false);
        assert!(gate.complete());
        assert_eq!(gate.advance_to(), None);
        // The file still carries the old token.
        assert_eq!(
            load_checkpoint(&path, home.path(), BOT).map(|c| c.since),
            Some("s1".to_owned())
        );

        // Retry of the same batch: every event settles.
        let mut retry = BatchGate::new(Some("s1".to_owned()), Some("s2".to_owned()), 2);
        retry.settle(true);
        retry.settle(true);
        assert_eq!(retry.advance_to(), Some(Some("s2".to_owned())));
        if let Some(next) = retry.advance_to().flatten() {
            persist_checkpoint(
                path.clone(),
                home.path().to_path_buf(),
                BOT.to_owned(),
                next,
                saved_at,
            )
            .await
            .expect("persist s2");
        }
        assert_eq!(
            load_checkpoint(&path, home.path(), BOT).map(|c| c.since),
            Some("s2".to_owned())
        );

        // Untrusted checkpoints all start clean.
        assert_eq!(
            load_checkpoint(&path, home.path(), "@other:hs.example"),
            None
        );
        std::fs::write(&path, b"not json").expect("corrupt");
        assert_eq!(load_checkpoint(&path, home.path(), BOT), None);
        save_checkpoint(&path, home.path(), BOT, "s3", saved_at + 3600.0).expect("future");
        assert_eq!(
            load_checkpoint(&path, home.path(), BOT),
            None,
            "a far-future saved_at is expired"
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let link = home.path().join("link.json");
            symlink(&path, &link).expect("symlink");
            assert_eq!(
                load_checkpoint(&link, home.path(), BOT),
                None,
                "symlinks are never trusted"
            );
            assert!(
                save_checkpoint(&link, home.path(), BOT, "s4", saved_at).is_err(),
                "symlinks are never followed on write"
            );
        }

        // The window clamps into 0..=86400.
        assert_eq!(clamp_catch_up_window(0), 0);
        assert_eq!(clamp_catch_up_window(3600), 3600);
        assert_eq!(clamp_catch_up_window(100_000), 86_400);
    }

    /// Offline replay caps and filters: 21 eligible events per room
    /// keep only the newest 20 per room and 100 overall, rooms joined
    /// since save are excluded, and dispatch follows timeline order
    /// per room through M1 routing.
    #[tokio::test]
    async fn offline_replay_caps_and_excludes_new_join() {
        use crate::adapter::MatrixAdapter;
        use crate::client::FakeMatrixClient;
        use crate::config::MatrixConfig;
        use hermes_gateway::PlatformAdapter;

        let now_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(1_700_000_000_000) as u64;
        let saved_ms = now_ms - 600_000;
        let saved_at = saved_ms as f64 / 1000.0;

        let mut cfg = MatrixConfig::new("https://hs.example.invalid").expect("config");
        cfg.own_user_id = Some(BOT.to_owned());
        // Default DM-only admission: joined_member_count 2 admits
        // without any mention gate, isolating the catch-up caps.
        let adapter = MatrixAdapter::new(cfg, FakeMatrixClient::new());

        // Six rooms x 21 eligible events, 20 s apart, all inside
        // [saved_at - 5, startup - 5). Room 0 reports a limited
        // timeline (gap the replay must surface, not recover).
        let mut by_id: HashMap<String, Value> = HashMap::new();
        let mut rooms = serde_json::Map::new();
        for room in 0..6 {
            let room_id = format!("!r{room}:hs.example");
            let mut events = Vec::new();
            for seq in 0..21 {
                let event_id = format!("$r{room}e{seq}:hs.example");
                let ts_ms = saved_ms - 4000 + seq as u64 * 20_000;
                let event = serde_json::json!({
                    "type": "m.room.message",
                    "event_id": event_id,
                    "sender": "@alice:example.org",
                    "origin_server_ts": ts_ms,
                    "content": {"msgtype": "m.text", "body": format!("hello {event_id}")},
                });
                by_id.insert(event_id, event.clone());
                events.push(event);
            }
            rooms.insert(
                room_id,
                serde_json::json!({
                    "state": {"events": []},
                    "summary": {"m.joined_member_count": 2},
                    "timeline": {
                        "events": events,
                        "limited": room == 0,
                    },
                }),
            );
        }
        // A room joined after the checkpoint was saved: its backlog
        // never replays even though its messages are in-window.
        let mut new_events = Vec::new();
        for seq in 0..5 {
            let event_id = format!("$newe{seq}:hs.example");
            let event = serde_json::json!({
                "type": "m.room.message",
                "event_id": event_id,
                "sender": "@alice:example.org",
                "origin_server_ts": saved_ms + 10_000 + seq as u64 * 1000,
                "content": {"msgtype": "m.text", "body": "fresh join"},
            });
            by_id.insert(event_id, event.clone());
            new_events.push(event);
        }
        new_events.push(serde_json::json!({
            "type": "m.room.member",
            "state_key": BOT,
            "sender": BOT,
            "origin_server_ts": saved_ms + 10_000,
            "content": {"membership": "join"},
            "unsigned": {"prev_content": {"membership": "invite"}},
        }));
        rooms.insert(
            "!new:hs.example".to_owned(),
            serde_json::json!({
                "state": {"events": []},
                "summary": {"m.joined_member_count": 2},
                "timeline": {"events": new_events, "limited": false},
            }),
        );
        let body = serde_json::json!({"rooms": {"join": rooms}});

        let selection = select_catch_up(&body, now_ms, 3600, saved_at, BOT);
        assert!(selection.overflow, "126 candidates must overflow the caps");
        assert_eq!(selection.ids.len(), 100, "newest 100 overall");
        assert_eq!(
            selection.limited,
            vec!["!r0:hs.example".to_owned()],
            "limited timelines surface a gap diagnostic"
        );
        assert!(
            !selection.ids.iter().any(|id| id.starts_with("$newe")),
            "rooms joined since save are excluded"
        );
        let per_room: HashMap<&str, &[String]> = selection
            .per_room
            .iter()
            .map(|(room, ids)| (room.as_str(), ids.as_slice()))
            .collect();
        assert_eq!(per_room.len(), 6);
        for room in 0..6 {
            let ids = per_room[format!("!r{room}:hs.example").as_str()];
            assert!(ids.len() <= 20, "newest 20 per room");
            assert!(
                !ids.iter().any(|id| *id == format!("$r{room}e0:hs.example")),
                "the oldest event per room is capped away"
            );
            // Timeline order per room: ascending origin_server_ts.
            let timestamps: Vec<u64> = ids
                .iter()
                .map(|id| {
                    by_id[id]
                        .get("origin_server_ts")
                        .and_then(Value::as_u64)
                        .unwrap_or(0)
                })
                .collect();
            let mut sorted = timestamps.clone();
            sorted.sort();
            assert_eq!(timestamps, sorted, "dispatch order is timeline order");
        }

        // Dispatch the selection in timeline order per room through
        // M1 routing; every selected event is admitted exactly once.
        let mut dispatched = Vec::new();
        for (room_id, ids) in &selection.per_room {
            for event_id in ids {
                let routed = adapter
                    .ingest_room_event(room_id, Some(2), &by_id[event_id])
                    .expect("ingest");
                let routed = routed.expect("DM text must be admitted");
                assert_eq!(&routed.event_id, event_id);
                dispatched.push(routed.event_id.clone());
            }
        }
        assert_eq!(dispatched.len(), 100);
        let mut drained = Vec::new();
        for _ in 0..100 {
            let event =
                tokio::time::timeout(std::time::Duration::from_secs(10), adapter.next_event())
                    .await
                    .expect("queued event arrives")
                    .expect("queue open");
            drained.push(event.event_id.clone());
        }
        assert_eq!(drained, dispatched, "queue order follows dispatch order");
    }
}
