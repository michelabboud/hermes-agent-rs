//! Update lock: `hermes-update.lock` (exclusive non-blocking flock
//! via `fd-lock`) + `hermes-update.pid` JSON holder record, living
//! in the caller-provided update directory.
//!
//! Port of the Python `update_lock.py` kernel-lock half (the marker
//! file half is [`crate::recovery`]): a second updater fails fast
//! with [`UpdateError::Locked`] carrying the recorded holder pid
//! and a stale suspicion flag (recorded pid dead, or start-time
//! fingerprint mismatch against PID reuse). The OS releases the
//! flock when the holder dies, so a crashed holder never wedges the
//! next run. The lock file inode is NEVER unlinked (a fresh inode
//! would split the lock between contenders).

use std::fs::File;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use fd_lock::RwLock;
use serde::{Deserialize, Serialize};

use crate::durable::{durable_write_str, now_unix_secs};
use crate::error::{UpdateError, UpdateResult};

/// Lock file name inside the update directory.
pub const LOCK_FILENAME: &str = "hermes-update.lock";
/// PID record file name inside the update directory.
pub const PID_FILENAME: &str = "hermes-update.pid";
/// `kind` value recorded in the PID file.
pub const UPDATE_KIND: &str = "hermes-update";

/// JSON record persisted in `hermes-update.pid` while held.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UpdatePidRecord {
    pub pid: u32,
    pub kind: String,
    /// Linux `/proc` start-time fingerprint; `null` elsewhere.
    pub start_time: Option<u64>,
    pub acquired_at_unix: u64,
}

/// True when `pid` names a live process (`kill(pid, 0)` semantics).
pub fn pid_is_live(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    #[cfg(unix)]
    {
        // SAFETY: signal 0 is a pure existence probe; sends nothing.
        let rc = unsafe { libc::kill(pid as libc::pid_t, 0) };
        if rc == 0 {
            return true;
        }
        std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
    }
    #[cfg(not(unix))]
    {
        pid == std::process::id()
    }
}

/// Start-time fingerprint for `pid` (PID-reuse guard).
pub fn process_start_time(pid: u32) -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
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

/// True when the record's pid is alive and fingerprints still agree.
pub fn record_pid_is_live(record: &UpdatePidRecord) -> bool {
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

/// Reads `hermes-update.pid` from `dir`. `None` for
/// missing/unreadable/malformed content (a legacy bare-integer pid
/// is accepted). Never panics.
pub fn read_pid_record(dir: &Path) -> Option<UpdatePidRecord> {
    let raw = std::fs::read_to_string(dir.join(PID_FILENAME)).ok()?;
    let trimmed = raw.trim().trim_start_matches('\u{feff}');
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(record) = serde_json::from_str::<UpdatePidRecord>(trimmed) {
        return Some(record);
    }
    let pid: u32 = trimmed.parse().ok()?;
    Some(UpdatePidRecord {
        pid,
        kind: UPDATE_KIND.to_owned(),
        start_time: None,
        acquired_at_unix: 0,
    })
}

fn current_pid_record() -> UpdatePidRecord {
    let pid = std::process::id();
    UpdatePidRecord {
        pid,
        kind: UPDATE_KIND.to_owned(),
        start_time: process_start_time(pid),
        acquired_at_unix: now_unix_secs(),
    }
}

/// Owning handle to the held update lock. Dropping releases the
/// flock (fd close) and removes the pid file when it still names
/// this process.
pub struct UpdateLock {
    dir: PathBuf,
    lock_path: PathBuf,
    record: UpdatePidRecord,
    // Keeps the lock fd open; the fd-lock write guard is forgotten
    // at acquisition so the flock lives exactly as long as this fd.
    _lock_file: RwLock<File>,
}

impl std::fmt::Debug for UpdateLock {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UpdateLock")
            .field("dir", &self.dir)
            .field("record", &self.record)
            .finish_non_exhaustive()
    }
}

impl UpdateLock {
    /// Acquire the update lock for `dir` (non-blocking). Contention
    /// is [`UpdateError::Locked`] with holder pid + stale flag.
    pub fn acquire(dir: &Path) -> UpdateResult<Self> {
        std::fs::create_dir_all(dir).map_err(|e| UpdateError::io(dir.to_path_buf(), e))?;
        let lock_path = dir.join(LOCK_FILENAME);
        let file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&lock_path)
            .map_err(|e| UpdateError::io(lock_path.clone(), e))?;
        let mut lock = RwLock::new(file);
        match lock.try_write() {
            Ok(guard) => std::mem::forget(guard),
            Err(source) if source.kind() == ErrorKind::WouldBlock => {
                let recorded = read_pid_record(dir);
                let (pid, stale_suspected) = match &recorded {
                    Some(record) => (Some(record.pid), !record_pid_is_live(record)),
                    None => (None, false),
                };
                return Err(UpdateError::Locked {
                    pid,
                    stale_suspected,
                    lock_path,
                });
            }
            Err(source) => return Err(UpdateError::io(lock_path, source)),
        }
        let record = current_pid_record();
        let json = serde_json::to_string(&record).map_err(|e| UpdateError::MalformedData {
            path: dir.join(PID_FILENAME),
            detail: format!("pid record serialize: {e}"),
        })?;
        durable_write_str(&dir.join(PID_FILENAME), &json)?;
        Ok(Self {
            dir: dir.to_path_buf(),
            lock_path,
            record,
            _lock_file: lock,
        })
    }

    /// Update directory this lock belongs to.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Lock file path.
    pub fn lock_path(&self) -> &Path {
        &self.lock_path
    }

    /// Record written to the pid file.
    pub fn record(&self) -> &UpdatePidRecord {
        &self.record
    }
}

impl Drop for UpdateLock {
    fn drop(&mut self) {
        if let Some(record) = read_pid_record(&self.dir)
            && record.pid == self.record.pid
        {
            let _ = std::fs::remove_file(self.dir.join(PID_FILENAME));
        }
    }
}

/// Snapshot of lock state without taking the lock (for reporting /
/// stale-lock diagnostics).
#[derive(Debug, Clone, PartialEq)]
pub struct LockProbe {
    pub active: bool,
    pub holder_pid: Option<u32>,
    pub holder_kind: Option<String>,
    pub acquired_at_unix: Option<u64>,
    pub stale_suspected: bool,
}

/// Probe the update lock for `dir` without acquiring it.
pub fn probe_lock(dir: &Path) -> LockProbe {
    let lock_path = dir.join(LOCK_FILENAME);
    let holder = read_pid_record(dir);
    let active = std::fs::OpenOptions::new()
        .create(false)
        .read(true)
        .write(true)
        .open(&lock_path)
        .map(|file| {
            let mut lock = RwLock::new(file);
            match lock.try_write() {
                Ok(_guard) => false,
                Err(source) => source.kind() == ErrorKind::WouldBlock,
            }
        })
        .unwrap_or(false);
    let stale_suspected = holder.as_ref().is_some_and(|r| !record_pid_is_live(r));
    LockProbe {
        active,
        holder_pid: holder.as_ref().map(|r| r.pid),
        holder_kind: holder.as_ref().map(|r| r.kind.clone()),
        acquired_at_unix: holder.as_ref().map(|r| r.acquired_at_unix),
        stale_suspected,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn acquire_writes_pid_record_and_holds_lock() {
        let dir = tempfile::tempdir().expect("tempdir");
        let lock = UpdateLock::acquire(dir.path()).expect("acquire");
        assert!(lock.lock_path().exists());
        let record = read_pid_record(dir.path()).expect("pid record");
        assert_eq!(record.pid, std::process::id());
        assert_eq!(record.kind, UPDATE_KIND);
        let probe = probe_lock(dir.path());
        assert!(probe.active);
        assert_eq!(probe.holder_pid, Some(std::process::id()));
        assert!(!probe.stale_suspected);
    }

    #[test]
    fn second_locker_fails_with_pid_and_not_stale() {
        let dir = tempfile::tempdir().expect("tempdir");
        let _first = UpdateLock::acquire(dir.path()).expect("first");
        let err = UpdateLock::acquire(dir.path()).expect_err("second must refuse");
        match err {
            UpdateError::Locked {
                pid,
                stale_suspected,
                ..
            } => {
                assert_eq!(pid, Some(std::process::id()));
                assert!(!stale_suspected, "holder is this live process");
            }
            other => panic!("expected Locked, got {other:?}"),
        }
    }

    #[test]
    fn release_allows_reacquire_and_removes_pid_file() {
        let dir = tempfile::tempdir().expect("tempdir");
        let pid_path = dir.path().join(PID_FILENAME);
        {
            let _lock = UpdateLock::acquire(dir.path()).expect("first");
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
        while probe_lock(dir.path()).active {
            assert!(
                std::time::Instant::now() < deadline,
                "lock still active 2s after release"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let _second = UpdateLock::acquire(dir.path()).expect("reacquire");
    }

    #[test]
    fn contended_lock_with_dead_recorded_pid_flags_stale() {
        let dir = tempfile::tempdir().expect("tempdir");
        let _first = UpdateLock::acquire(dir.path()).expect("first");
        let mut child = std::process::Command::new("true")
            .spawn()
            .expect("spawn true");
        let dead_pid = child.id();
        let _ = child.wait();
        assert!(!pid_is_live(dead_pid));
        let bogus = UpdatePidRecord {
            pid: dead_pid,
            kind: UPDATE_KIND.to_owned(),
            start_time: None,
            acquired_at_unix: 1,
        };
        let json = serde_json::to_string(&bogus).expect("ser");
        durable_write_str(&dir.path().join(PID_FILENAME), &json).expect("rewrite pid");
        let err = UpdateLock::acquire(dir.path()).expect_err("still refused: flock held");
        match err {
            UpdateError::Locked {
                pid,
                stale_suspected,
                ..
            } => {
                assert_eq!(pid, Some(dead_pid));
                assert!(stale_suspected);
            }
            other => panic!("expected Locked, got {other:?}"),
        }
        assert!(probe_lock(dir.path()).stale_suspected);
    }

    #[test]
    fn malformed_pid_file_never_panics_and_lock_still_acquires() {
        let dir = tempfile::tempdir().expect("tempdir");
        std::fs::write(dir.path().join(PID_FILENAME), [0xff, 0xfe, 0x00, 0x7b]).expect("garbage");
        assert!(read_pid_record(dir.path()).is_none());
        let lock = UpdateLock::acquire(dir.path()).expect("acquire over garbage");
        assert_eq!(
            read_pid_record(dir.path()).expect("rewritten").pid,
            std::process::id()
        );
        assert_eq!(lock.record().kind, UPDATE_KIND);
    }

    #[test]
    fn probe_on_never_locked_dir_reports_inactive() {
        let dir = tempfile::tempdir().expect("tempdir");
        let probe = probe_lock(dir.path());
        assert!(!probe.active);
        assert_eq!(probe.holder_pid, None);
        assert!(!probe.stale_suspected);
    }

    #[test]
    fn pid_zero_is_never_live() {
        assert!(!pid_is_live(0));
    }
}
