//! Per-pm-home file lock (`pm.lock` + `pm.pid`), serializing facts
//! and generation mutations. Port of the Python `lock_fd`/`lock_path`
//! contract (pm/filesystem.py) on the hermes-daemon fd-lock pattern:
//!
//! - `pm.lock` is held with an exclusive non-blocking flock via
//!   `fd-lock`; a second locker fails fast with [`PmError::Locked`].
//! - `pm.pid` holds a JSON record `{pid, kind, start_time,
//!   acquired_at_unix}` written durably at acquisition.
//! - The OS releases the flock when the holder dies (crash-safe);
//!   the recorded pid gets a liveness check (kill(pid,0) + Linux
//!   start-time fingerprint against PID reuse) purely to report
//!   `stale_suspected` on contention.
//! - The lock file inode is NEVER unlinked (a fresh inode would
//!   split the lock between contenders).

use std::fs::File;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use fd_lock::RwLock;
use serde::{Deserialize, Serialize};

use crate::durable::durable_write_str;
use crate::error::{PmError, PmResult};

/// Lock file name inside the pm home.
pub const LOCK_FILENAME: &str = "pm.lock";
/// PID record file name inside the pm home.
pub const PID_FILENAME: &str = "pm.pid";
/// `kind` value recorded in the PID file.
pub const PM_KIND: &str = "hermes-pm";

/// JSON record persisted in `pm.pid` while the lock is held.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PmPidRecord {
    /// Holder process id.
    pub pid: u32,
    /// Always `"hermes-pm"`.
    pub kind: String,
    /// Process start-time fingerprint (Linux `/proc` field 22;
    /// `null` where unavailable). Guards against PID reuse.
    pub start_time: Option<u64>,
    /// Unix seconds when the lock was acquired.
    pub acquired_at_unix: u64,
}

/// Seconds since the Unix epoch (0 before the epoch; never panics).
pub fn now_unix_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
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

/// True when the record's pid is alive and (where both fingerprints
/// are known) the start times still agree.
pub fn record_pid_is_live(record: &PmPidRecord) -> bool {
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

/// Reads `pm.pid`. Returns `None` for missing/unreadable/malformed
/// content (a legacy bare-integer pid is accepted). Never panics.
pub fn read_pid_record(pid_path: &Path) -> Option<PmPidRecord> {
    let raw = std::fs::read_to_string(pid_path).ok()?;
    let trimmed = raw.trim().trim_start_matches('\u{feff}');
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(record) = serde_json::from_str::<PmPidRecord>(trimmed) {
        return Some(record);
    }
    let pid: u32 = trimmed.parse().ok()?;
    Some(PmPidRecord {
        pid,
        kind: PM_KIND.to_owned(),
        start_time: None,
        acquired_at_unix: 0,
    })
}

/// Builds the pid record for the current process.
pub fn current_pid_record() -> PmPidRecord {
    let pid = std::process::id();
    PmPidRecord {
        pid,
        kind: PM_KIND.to_owned(),
        start_time: process_start_time(pid),
        acquired_at_unix: now_unix_secs(),
    }
}

/// Owning handle to the held pm lock. Dropping releases the flock
/// (fd close) and removes `pm.pid` when it still names this process.
pub struct PmLock {
    home: PathBuf,
    lock_path: PathBuf,
    pid_path: PathBuf,
    record: PmPidRecord,
    // Keeps the lock fd open; the fd-lock write guard is forgotten
    // at acquisition so the flock lives exactly as long as this fd.
    _lock_file: RwLock<File>,
}

impl std::fmt::Debug for PmLock {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PmLock")
            .field("home", &self.home)
            .field("record", &self.record)
            .finish_non_exhaustive()
    }
}

impl PmLock {
    /// Acquire the pm lock for `home` (non-blocking). Fails with
    /// [`PmError::Locked`] when another holder owns the flock. A
    /// stale `pm.pid` next to a free flock is overwritten.
    pub fn acquire(home: &Path) -> PmResult<Self> {
        std::fs::create_dir_all(home).map_err(|e| PmError::io(home.to_path_buf(), e))?;
        let lock_path = home.join(LOCK_FILENAME);
        let pid_path = home.join(PID_FILENAME);
        let file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&lock_path)
            .map_err(|e| PmError::io(lock_path.clone(), e))?;
        let mut lock = RwLock::new(file);
        match lock.try_write() {
            Ok(guard) => std::mem::forget(guard),
            Err(source) if source.kind() == ErrorKind::WouldBlock => {
                let recorded = read_pid_record(&pid_path);
                let (pid, stale_suspected) = match &recorded {
                    Some(record) => (Some(record.pid), !record_pid_is_live(record)),
                    None => (None, false),
                };
                return Err(PmError::Locked {
                    pid,
                    stale_suspected,
                    lock_path,
                });
            }
            Err(source) => return Err(PmError::io(lock_path, source)),
        }
        let record = current_pid_record();
        let json = serde_json::to_string(&record).map_err(|e| PmError::InvalidData {
            detail: format!("pid record serialize: {e}"),
        })?;
        durable_write_str(&pid_path, &json)?;
        Ok(Self {
            home: home.to_path_buf(),
            lock_path,
            pid_path,
            record,
            _lock_file: lock,
        })
    }

    /// Pm home this lock belongs to.
    pub fn home(&self) -> &Path {
        &self.home
    }

    /// Lock file path.
    pub fn lock_path(&self) -> &Path {
        &self.lock_path
    }

    /// Pid record path.
    pub fn pid_path(&self) -> &Path {
        &self.pid_path
    }

    /// Record written to `pm.pid`.
    pub fn record(&self) -> &PmPidRecord {
        &self.record
    }
}

impl Drop for PmLock {
    fn drop(&mut self) {
        if let Some(record) = read_pid_record(&self.pid_path)
            && record.pid == self.record.pid
        {
            let _ = std::fs::remove_file(&self.pid_path);
        }
    }
}

/// Probe whether the pm lock for `home` is currently held, without
/// taking it. `false` when no lock file exists yet.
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
        let lock = PmLock::acquire(dir.path()).expect("acquire");
        assert!(lock.lock_path().exists());
        let record = read_pid_record(lock.pid_path()).expect("pid record");
        assert_eq!(record.pid, std::process::id());
        assert_eq!(record.kind, PM_KIND);
        assert!(is_lock_active(dir.path()));
    }

    #[test]
    fn second_locker_fails_with_pid_and_not_stale() {
        let dir = tempfile::tempdir().expect("tempdir");
        let _first = PmLock::acquire(dir.path()).expect("first");
        let err = PmLock::acquire(dir.path()).expect_err("second must refuse");
        match err {
            PmError::Locked {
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
            let _lock = PmLock::acquire(dir.path()).expect("first");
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
                "lock still active 2s after release"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        let _second = PmLock::acquire(dir.path()).expect("reacquire");
    }

    #[test]
    fn contended_lock_with_dead_recorded_pid_flags_stale() {
        let dir = tempfile::tempdir().expect("tempdir");
        let _first = PmLock::acquire(dir.path()).expect("first");
        let mut child = std::process::Command::new("true")
            .spawn()
            .expect("spawn true");
        let dead_pid = child.id();
        let _ = child.wait();
        assert!(!pid_is_live(dead_pid));
        let bogus = PmPidRecord {
            pid: dead_pid,
            kind: PM_KIND.to_owned(),
            start_time: None,
            acquired_at_unix: 1,
        };
        let json = serde_json::to_string(&bogus).expect("ser");
        durable_write_str(&dir.path().join(PID_FILENAME), &json).expect("rewrite pid");
        let err = PmLock::acquire(dir.path()).expect_err("still refused: flock held");
        match err {
            PmError::Locked {
                pid,
                stale_suspected,
                ..
            } => {
                assert_eq!(pid, Some(dead_pid));
                assert!(stale_suspected);
            }
            other => panic!("expected Locked, got {other:?}"),
        }
    }

    #[test]
    fn malformed_pid_file_never_panics_and_lock_still_acquires() {
        let dir = tempfile::tempdir().expect("tempdir");
        let pid_path = dir.path().join(PID_FILENAME);
        let mut f = std::fs::File::create(&pid_path).expect("create");
        f.write_all(&[0xff, 0xfe, 0x00, 0x7b]).expect("garbage");
        assert!(read_pid_record(&pid_path).is_none());
        let lock = PmLock::acquire(dir.path()).expect("acquire over garbage");
        assert_eq!(
            read_pid_record(lock.pid_path()).expect("rewritten").pid,
            std::process::id()
        );
    }

    #[test]
    fn pid_zero_is_never_live() {
        assert!(!pid_is_live(0));
    }

    /// Helper body re-executed by the crash test in a child copy of
    /// this test binary. With `HERMES_PM_TEST_HOLD_LOCK` set it
    /// acquires the lock, signals readiness, and sleeps; without
    /// the env var it returns immediately (normal suite run).
    #[test]
    fn lock_holder_child_process() {
        let Ok(home) = std::env::var("HERMES_PM_TEST_HOLD_LOCK") else {
            return;
        };
        let home = PathBuf::from(home);
        let _lock = PmLock::acquire(&home).expect("child acquire");
        std::fs::write(home.join("child-ready"), "ready").expect("ready file");
        std::thread::sleep(std::time::Duration::from_secs(60));
    }

    #[test]
    fn holder_crash_releases_lock_for_next_locker() {
        let dir = tempfile::tempdir().expect("tempdir");
        let exe = std::env::current_exe().expect("current exe");
        let mut child = std::process::Command::new(exe)
            .args([
                "--exact",
                "lock::tests::lock_holder_child_process",
                "--nocapture",
            ])
            .env("HERMES_PM_TEST_HOLD_LOCK", dir.path())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("spawn holder child");
        let child_pid = child.id();
        // Poll for readiness (bounded).
        let ready = dir.path().join("child-ready");
        let mut waited_ms = 0u64;
        while !ready.exists() && waited_ms < 10_000 {
            std::thread::sleep(std::time::Duration::from_millis(25));
            waited_ms += 25;
        }
        assert!(ready.exists(), "holder child never became ready");
        let err = PmLock::acquire(dir.path()).expect_err("lock held by child");
        match err {
            PmError::Locked { pid, .. } => assert_eq!(pid, Some(child_pid)),
            other => panic!("expected Locked, got {other:?}"),
        }
        // Simulate a crash: SIGKILL with no cleanup path.
        child.kill().expect("kill child");
        let _ = child.wait();
        let _lock = PmLock::acquire(dir.path()).expect("lock free after holder crash");
    }
}
