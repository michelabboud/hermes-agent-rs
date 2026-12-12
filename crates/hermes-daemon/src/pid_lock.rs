//! Per-profile-home PID lock (`gateway.lock` + `gateway.pid`).
//!
//! Mirrors the Python gateway daemon's ownership files under the
//! profile home (`gateway/status.py`: `_get_pid_path`,
//! `_get_gateway_lock_path`, `_build_pid_record`,
//! `acquire_gateway_runtime_lock`):
//!
//! - `gateway.lock` is held with an exclusive non-blocking `flock`
//!   (via `fd-lock`). A second instance fails fast with
//!   [`DaemonError::AlreadyRunning`] instead of blocking.
//! - `gateway.pid` holds a JSON record `{pid, kind, start_time,
//!   hermes_home, argv}` used for diagnostics and stale detection.
//! - The lock file inode is NEVER unlinked (another contender may
//!   already have opened it; a fresh inode would split the lock).
//!   The PID file is removed on clean release only when it still
//!   names this process.
//!
//! Stale detection: the flock is authoritative (the OS releases it
//! when the holder dies, whatever the PID file says). The recorded
//! PID additionally gets a live check (`kill(pid, 0)` semantics plus
//! a start-time fingerprint guard against PID reuse, mirroring
//! Python's `_live_pid_from_record`) purely to enrich the refusal
//! error with `stale_suspected`.
//!
//! This module owns identity files inside the profile home only. It
//! never opens any database (hard constraint 1).

use std::fs::File;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use fd_lock::RwLock;
use serde::{Deserialize, Serialize};

use crate::error::{DaemonError, DaemonResult};

/// Lock file name inside the profile home (Python parity).
pub const LOCK_FILENAME: &str = "gateway.lock";
/// PID record file name inside the profile home (Python parity).
pub const PID_FILENAME: &str = "gateway.pid";
/// `kind` value recorded in the PID file (Python parity).
pub const GATEWAY_KIND: &str = "hermes-agent";

/// JSON record persisted in `gateway.pid` while the lock is held.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PidRecord {
    /// PID of the daemon process.
    pub pid: u32,
    /// Always `"hermes-agent"`.
    pub kind: String,
    /// Process start-time fingerprint (Linux `/proc` field 22;
    /// `null` where unavailable). Guards against PID reuse.
    pub start_time: Option<u64>,
    /// Canonical profile home string.
    pub hermes_home: String,
    /// Process argv at startup.
    pub argv: Vec<String>,
}

/// Builds a [`PidRecord`] for the current process.
pub fn current_pid_record(home: &Path) -> PidRecord {
    let pid = std::process::id();
    PidRecord {
        pid,
        kind: GATEWAY_KIND.to_owned(),
        start_time: process_start_time(pid),
        hermes_home: home.to_string_lossy().into_owned(),
        argv: std::env::args().collect(),
    }
}

/// True when `pid` names a live process. Uses `kill(pid, 0)`:
/// success or `EPERM` (exists, owned by someone else) means alive;
/// `ESRCH` means dead. PID 0 and negative-as-u32 wraparounds are dead.
pub fn pid_is_live(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    // SAFETY: kill(2) with signal 0 is a pure existence probe; it
    // sends nothing. pid fits in libc::pid_t for any realistic pid.
    let rc = unsafe { libc::kill(pid as libc::pid_t, 0) };
    let exists = rc == 0 || std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM);
    if !exists {
        return false;
    }
    // A zombie child still answers kill(pid, 0) but is finished:
    // dashboard-spawned actions would otherwise poll as running
    // forever. Linux: state Z/X in /proc/<pid>/stat means dead.
    #[cfg(target_os = "linux")]
    if let Ok(stat) = std::fs::read_to_string(format!("/proc/{pid}/stat"))
        && proc_state_is_dead(&stat)
    {
        return false;
    }
    true
}

/// True when a `/proc/<pid>/stat` line's state field (first token
/// after the parenthesised comm) is Zombie or Dead.
fn proc_state_is_dead(stat: &str) -> bool {
    let Some(close) = stat.rfind(')') else {
        return false;
    };
    matches!(
        stat[close + 1..].split_whitespace().next(),
        Some("Z" | "X" | "x")
    )
}

/// Start-time fingerprint for `pid` (PID-reuse guard). On Linux this
/// is field 22 of `/proc/<pid>/stat` (clock ticks since boot). On
/// other platforms returns `None`; callers treat unknown as
/// "cannot distinguish", never as proof of reuse.
pub fn process_start_time(pid: u32) -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
        // Field 2 (comm) is parenthesised and may contain spaces or
        // parens; fields after it start at state (field 3). The
        // start time is field 22 overall == index 19 after comm.
        let close = stat.rfind(')')?;
        let rest = stat.get(close + 2..)?;
        let fields: Vec<&str> = rest.split_whitespace().collect();
        // rest[0] is field 3 (state); field 22 is rest[19].
        fields.get(19)?.parse::<u64>().ok()
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = pid;
        None
    }
}

/// True when the record's PID is alive AND (when both fingerprints
/// are known) the start times still agree. Mirrors Python's
/// `_live_pid_from_record` / `_start_times_conflict`.
pub fn record_pid_is_live(record: &PidRecord) -> bool {
    if !pid_is_live(record.pid) {
        return false;
    }
    if let (Some(recorded), Some(current)) = (record.start_time, process_start_time(record.pid))
        && recorded != current
    {
        return false;
    }
    true
}

/// Reads and parses `gateway.pid` at `pid_path`. Returns `None` for
/// a missing, unreadable, or malformed file (legacy bare-integer
/// content is also accepted, mirroring Python's `bare_pid_ok`).
/// Never panics on garbage bytes.
pub fn read_pid_record(pid_path: &Path) -> Option<PidRecord> {
    let raw = std::fs::read_to_string(pid_path).ok()?;
    let trimmed = raw.trim().trim_start_matches('\u{feff}');
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(record) = serde_json::from_str::<PidRecord>(trimmed) {
        return Some(record);
    }
    // Legacy bare-integer PID file.
    let pid: u32 = trimmed.parse().ok()?;
    Some(PidRecord {
        pid,
        kind: GATEWAY_KIND.to_owned(),
        start_time: None,
        hermes_home: String::new(),
        argv: Vec::new(),
    })
}

/// Owning handle to a held PID lock. Dropping it releases the flock
/// (by closing the file) and removes `gateway.pid` when it still
/// names this process. The lock file itself is kept.
pub struct PidLock {
    home: PathBuf,
    lock_path: PathBuf,
    pid_path: PathBuf,
    record: PidRecord,
    // Keeps the lock fd open; the fd-lock write guard is forgotten
    // at acquisition so the flock lives exactly as long as this fd.
    // unix flock locks are per open-file-description: closing the fd
    // (drop) releases the lock. See acquire().
    _lock_file: RwLock<File>,
}

impl std::fmt::Debug for PidLock {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PidLock")
            .field("home", &self.home)
            .field("record", &self.record)
            .finish_non_exhaustive()
    }
}

impl PidLock {
    /// Acquire the lock for `home` and publish the PID record in
    /// one step. Prefer [`Self::acquire_locked`] +
    /// [`Self::publish_record`] when the record must only become
    /// visible after the listeners bind (daemon start path), so
    /// `gateway status` can never name a process that is not
    /// actually serving yet.
    pub fn acquire(home: &Path) -> DaemonResult<Self> {
        let lock = Self::acquire_locked(home)?;
        lock.publish_record()?;
        Ok(lock)
    }

    /// Acquire the flock for `home`, creating the directory and
    /// lock file when absent, WITHOUT publishing the PID record.
    /// Fails fast with [`DaemonError::AlreadyRunning`] when
    /// another instance holds the flock. A stale `gateway.pid`
    /// next to a free flock (dead holder) is left untouched
    /// until [`Self::publish_record`] overwrites it.
    pub fn acquire_locked(home: &Path) -> DaemonResult<Self> {
        std::fs::create_dir_all(home).map_err(|source| DaemonError::Io {
            path: home.to_path_buf(),
            source,
        })?;
        let lock_path = home.join(LOCK_FILENAME);
        let pid_path = home.join(PID_FILENAME);

        let file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&lock_path)
            .map_err(|source| DaemonError::Io {
                path: lock_path.clone(),
                source,
            })?;
        let mut lock = RwLock::new(file);
        match lock.try_write() {
            Ok(guard) => {
                // Hold the flock for the fd's lifetime: forgetting
                // the guard keeps the open-file-description locked
                // until PidLock drops and closes the fd. This avoids
                // a self-referential guard/lock pair.
                std::mem::forget(guard);
            }
            Err(source) if source.kind() == ErrorKind::WouldBlock => {
                let recorded = read_pid_record(&pid_path);
                let (pid, stale_suspected) = match &recorded {
                    Some(record) => (Some(record.pid), !record_pid_is_live(record)),
                    None => (None, false),
                };
                return Err(DaemonError::AlreadyRunning {
                    home: home.to_path_buf(),
                    pid,
                    lock_path,
                    stale_suspected,
                });
            }
            Err(source) => {
                return Err(DaemonError::Io {
                    path: lock_path,
                    source,
                });
            }
        }

        let record = current_pid_record(home);
        Ok(Self {
            home: home.to_path_buf(),
            lock_path,
            pid_path,
            record,
            _lock_file: lock,
        })
    }

    /// Publish this process's PID record to `gateway.pid`
    /// (atomic temp-file rename). The daemon start path calls
    /// this only after both listeners have bound, so the record
    /// is always a post-bind readiness signal.
    pub fn publish_record(&self) -> DaemonResult<()> {
        write_pid_record_atomic(&self.pid_path, &self.record)
    }

    /// Profile home this lock belongs to.
    pub fn home(&self) -> &Path {
        &self.home
    }

    /// Path of the held lock file.
    pub fn lock_path(&self) -> &Path {
        &self.lock_path
    }

    /// Path of the PID record file.
    pub fn pid_path(&self) -> &Path {
        &self.pid_path
    }

    /// Record written to `gateway.pid` for this process.
    pub fn record(&self) -> &PidRecord {
        &self.record
    }
}

impl Drop for PidLock {
    fn drop(&mut self) {
        // Remove the PID file only when it still names this process
        // (a newer instance may have overwritten it). The lock file
        // inode is deliberately kept (Python parity).
        if let Some(record) = read_pid_record(&self.pid_path)
            && record.pid == self.record.pid
        {
            let _ = std::fs::remove_file(&self.pid_path);
        }
    }
}

/// Write the PID record via a same-directory temp file + rename so
/// readers never observe a half-written record.
fn write_pid_record_atomic(pid_path: &Path, record: &PidRecord) -> DaemonResult<()> {
    let json = serde_json::to_string(record).expect("PidRecord always serializes");
    let tmp_path = pid_path.with_extension(format!("tmp.{}", record.pid));
    std::fs::write(&tmp_path, json.as_bytes()).map_err(|source| DaemonError::Io {
        path: tmp_path.clone(),
        source,
    })?;
    std::fs::rename(&tmp_path, pid_path).map_err(|source| DaemonError::Io {
        path: pid_path.to_path_buf(),
        source,
    })
}

/// Probe whether some process currently holds the lock for `home`
/// WITHOUT taking it: opens the lock file and tries a non-blocking
/// exclusive flock; a won probe is immediately released. Returns
/// `false` when the lock file does not exist yet. This is the
/// read-only counterpart used by status surfaces.
pub fn is_lock_active(home: &Path) -> bool {
    let lock_path = home.join(LOCK_FILENAME);
    let Ok(file) = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&lock_path)
    else {
        return false;
    };
    let mut lock = RwLock::new(file);
    match lock.try_write() {
        Ok(_guard) => false,
        Err(source) => source.kind() == ErrorKind::WouldBlock,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn acquire_writes_pid_record_and_holds_lock() {
        let dir = tempfile::tempdir().expect("tempdir");
        let lock = PidLock::acquire(dir.path()).expect("first acquire");
        assert!(lock.lock_path().exists());
        let record = read_pid_record(lock.pid_path()).expect("pid record readable");
        assert_eq!(record.pid, std::process::id());
        assert_eq!(record.kind, GATEWAY_KIND);
        assert!(is_lock_active(dir.path()));
    }

    #[test]
    fn acquire_locked_defers_pid_record_until_publish() {
        // The daemon start path holds the flock BEFORE binding
        // but must not publish gateway.pid until both listeners
        // are bound: status must never name a non-serving process.
        let dir = tempfile::tempdir().expect("tempdir");
        let lock = PidLock::acquire_locked(dir.path()).expect("locked acquire");
        assert!(lock.lock_path().exists());
        assert!(
            !lock.pid_path().exists(),
            "no pid record before publish_record"
        );
        assert!(is_lock_active(dir.path()), "flock is held pre-publish");
        lock.publish_record().expect("publish");
        let record = read_pid_record(lock.pid_path()).expect("pid record readable");
        assert_eq!(record.pid, std::process::id());
    }

    #[test]
    fn second_instance_fails_fast_with_clear_error() {
        let dir = tempfile::tempdir().expect("tempdir");
        let _first = PidLock::acquire(dir.path()).expect("first acquire");
        let err = PidLock::acquire(dir.path()).expect_err("second must refuse");
        match err {
            DaemonError::AlreadyRunning {
                pid,
                stale_suspected,
                ..
            } => {
                assert_eq!(pid, Some(std::process::id()));
                assert!(!stale_suspected, "holder is this live process");
            }
            other => panic!("expected AlreadyRunning, got {other:?}"),
        }
    }

    #[test]
    fn release_allows_reacquire_and_removes_pid_file() {
        let dir = tempfile::tempdir().expect("tempdir");
        let pid_path = dir.path().join(PID_FILENAME);
        {
            let _lock = PidLock::acquire(dir.path()).expect("first acquire");
            assert!(pid_path.exists());
        }
        assert!(!pid_path.exists(), "clean release removes pid file");
        // flock() locks live on the open file description: a child
        // process forked by a parallel test transiently inherits this
        // lock fd, so the probe can legitimately see the lock held for
        // a few milliseconds after our fd closes (until the child
        // execs/exits and its inherited dup drops). Poll briefly
        // instead of asserting instant release.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while is_lock_active(dir.path()) {
            assert!(
                std::time::Instant::now() < deadline,
                "flock still held 2s after release"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let _second = PidLock::acquire(dir.path()).expect("reacquire after release");
    }

    #[test]
    fn stale_pid_next_to_free_lock_is_reclaimed() {
        let dir = tempfile::tempdir().expect("tempdir");
        // Spawn a short-lived child, reap it, and record its (now
        // dead) pid as if a crashed daemon left it behind.
        let mut child = std::process::Command::new("true")
            .spawn()
            .expect("spawn true");
        let dead_pid = child.id();
        let _ = child.wait();
        assert!(!pid_is_live(dead_pid), "reaped child must read dead");

        let stale = PidRecord {
            pid: dead_pid,
            kind: GATEWAY_KIND.to_owned(),
            start_time: None,
            hermes_home: dir.path().to_string_lossy().into_owned(),
            argv: Vec::new(),
        };
        write_pid_record_atomic(&dir.path().join(PID_FILENAME), &stale).expect("seed stale");

        let lock = PidLock::acquire(dir.path()).expect("stale lock reclaimed");
        let record = read_pid_record(lock.pid_path()).expect("record rewritten");
        assert_eq!(record.pid, std::process::id());
    }

    #[test]
    fn contended_lock_with_dead_recorded_pid_flags_stale() {
        let dir = tempfile::tempdir().expect("tempdir");
        let _first = PidLock::acquire(dir.path()).expect("first acquire");
        // Simulate a wedged state: flock held, pid file names a dead pid.
        let mut child = std::process::Command::new("true")
            .spawn()
            .expect("spawn true");
        let dead_pid = child.id();
        let _ = child.wait();
        let bogus = PidRecord {
            pid: dead_pid,
            kind: GATEWAY_KIND.to_owned(),
            start_time: None,
            hermes_home: String::new(),
            argv: Vec::new(),
        };
        write_pid_record_atomic(&dir.path().join(PID_FILENAME), &bogus).expect("rewrite");

        let err = PidLock::acquire(dir.path()).expect_err("still refused: flock held");
        match err {
            DaemonError::AlreadyRunning {
                pid,
                stale_suspected,
                ..
            } => {
                assert_eq!(pid, Some(dead_pid));
                assert!(stale_suspected);
            }
            other => panic!("expected AlreadyRunning, got {other:?}"),
        }
    }

    #[test]
    fn malformed_pid_file_never_panics() {
        let dir = tempfile::tempdir().expect("tempdir");
        let pid_path = dir.path().join(PID_FILENAME);
        // Binary garbage, truncated JSON, bare junk: all read as None.
        let mut f = std::fs::File::create(&pid_path).expect("create");
        f.write_all(&[0xff, 0xfe, 0x00, 0x7b])
            .expect("write garbage");
        assert!(read_pid_record(&pid_path).is_none());
        std::fs::write(&pid_path, "{not json").expect("write junk");
        assert!(read_pid_record(&pid_path).is_none());
        // And acquisition still works (flock is authoritative).
        let lock = PidLock::acquire(dir.path()).expect("acquire over garbage pid");
        assert_eq!(
            read_pid_record(lock.pid_path()).expect("rewritten").pid,
            std::process::id()
        );
    }

    #[test]
    fn legacy_bare_pid_file_is_accepted() {
        let dir = tempfile::tempdir().expect("tempdir");
        let pid_path = dir.path().join(PID_FILENAME);
        std::fs::write(&pid_path, "4242\n").expect("write bare pid");
        let record = read_pid_record(&pid_path).expect("bare pid parses");
        assert_eq!(record.pid, 4242);
    }

    #[test]
    fn pid_zero_is_never_live() {
        assert!(!pid_is_live(0));
    }

    #[test]
    fn proc_state_dead_only_for_zombie_or_dead() {
        assert!(proc_state_is_dead("123 (hermes) Z 1 2 3"));
        assert!(proc_state_is_dead("123 (hermes) X 1 2 3"));
        assert!(!proc_state_is_dead("123 (hermes) S 1 2 3"));
        assert!(!proc_state_is_dead("123 (hermes) R 1 2 3"));
        // comm may contain parens/spaces; state follows the last ')'.
        assert!(proc_state_is_dead("123 (weird (name)) Z 1 2 3"));
        assert!(!proc_state_is_dead("no parens here"));
    }

    #[test]
    fn current_process_reads_live_with_start_time() {
        let pid = std::process::id();
        assert!(pid_is_live(pid));
        // On Linux the fingerprint exists and the record checks live.
        let record = current_pid_record(Path::new("/tmp"));
        assert!(record_pid_is_live(&record));
        #[cfg(target_os = "linux")]
        assert!(record.start_time.is_some());
    }
}
