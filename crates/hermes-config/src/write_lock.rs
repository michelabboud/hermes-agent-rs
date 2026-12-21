//! Owned config write lock and mode-from-birth atomic writes.
//!
//! [`ConfigWriteLock`] owns the lock `File` itself (no borrowed
//! guard): acquiring takes an exclusive kernel lock on
//! `<home>/config.yaml.lock`, polled until the patience budget expires.
//! Dropping it unlocks the file and closes the handle. The kernel
//! also releases it when the holder dies, so the persistent lock file
//! needs no stale-lock cleanup. The lock file is created `0600` on
//! Unix and stamped with the holder PID for best-effort diagnostics.
//!
//! Writers hold this lock across their whole
//! read–modify–write: acquire and recover a pending auxiliary pair,
//! read the profile files, patch, then publish.
//!
//! [`atomic_write_with_mode`] creates its same-directory temp
//! file `O_EXCL` (`create_new`) with the intended Unix mode
//! applied at creation (`OpenOptionsExt::mode`), never a
//! default-mode temp later chmodded — so a config temp is
//! never briefly world-readable. The temp name carries the
//! pid plus a process counter, so concurrent writers in
//! different processes (and threads) never share a temp path.

use std::fs::{File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::ConfigError;

/// How long a config writer polls for the lock before refusing
/// honestly. A live holder that finishes within the budget
/// simply serializes ahead of us; one that never finishes
/// surfaces as an error naming the lock, not a hang.
const LOCK_PATIENCE: Duration = Duration::from_secs(2);
/// Poll interval while waiting for the config lock.
const LOCK_POLL: Duration = Duration::from_millis(50);

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn io_err(path: &Path, e: &io::Error) -> ConfigError {
    ConfigError::Io {
        path: path.display().to_string(),
        message: e.to_string(),
    }
}

/// `<home>/config.yaml.lock`: the shared config write-lock file.
/// Created on first use, never unlinked by anyone.
pub fn config_write_lock_path(home: &Path) -> PathBuf {
    home.join("config.yaml.lock")
}

/// Exclusive config writer lock owning its lock file.
///
/// Dropping it unlocks and closes the file handle. The lock
/// file itself stays on disk (unlocked, harmless).
#[derive(Debug)]
pub struct ConfigWriteLock {
    file: File,
    path: PathBuf,
}

#[cfg(unix)]
fn lock_exclusive_nb(file: &File) -> io::Result<()> {
    use std::os::unix::io::AsRawFd as _;
    // SAFETY: `flock` on a valid owned fd; no aliasing concerns —
    // the lock state lives in the kernel keyed by this open file
    // description, and we hold the only fd for it.
    let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
    if rc == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

#[cfg(windows)]
fn lock_exclusive_nb(file: &File) -> io::Result<()> {
    file.try_lock().map_err(Into::into)
}

#[cfg(not(any(unix, windows)))]
fn lock_exclusive_nb(_file: &File) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "exclusive config write locks require Unix or Windows; refusing to write unlocked",
    ))
}

#[cfg(unix)]
fn unlock(file: &File) {
    use std::os::unix::io::AsRawFd as _;
    // SAFETY: valid owned fd (see `lock_exclusive_nb`).
    let _ = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_UN) };
}

#[cfg(windows)]
fn unlock(file: &File) {
    let _ = file.unlock();
}

#[cfg(not(any(unix, windows)))]
fn unlock(_file: &File) {}

fn read_holder_pid(lock_path: &Path) -> Option<String> {
    let text = std::fs::read_to_string(lock_path).ok()?;
    let pid = text.split_whitespace().next()?;
    pid.parse::<u32>().ok()?;
    Some(pid.to_owned())
}

impl ConfigWriteLock {
    /// Acquire the exclusive config write lock for `home`'s
    /// profile (creating `<home>` and the lock file as needed),
    /// waiting up to the patience budget for a live holder.
    /// Recover any interrupted auxiliary publish before returning
    /// the guard. Writers must take it before reading either
    /// `config.yaml` or `.env` and keep it through publication.
    pub fn acquire(home: &Path) -> Result<Self, ConfigError> {
        Self::acquire_with_timeout(home, LOCK_PATIENCE)
    }

    /// Acquire the same lock with a caller-selected contention budget.
    /// This blocks the calling thread while waiting.
    pub fn acquire_with_timeout(home: &Path, patience: Duration) -> Result<Self, ConfigError> {
        Self::acquire_with_patience(home, Some(patience))
    }

    /// Acquire the same lock waiting indefinitely for a live holder
    /// to release it. For rotations that must not be discarded by a
    /// timeout (a rotated grant is single-use; dropping the install
    /// revokes the family). Only WouldBlock and Interrupted retry at
    /// the usual cadence; every other I/O or recovery failure
    /// returns immediately, as in the bounded path. This blocks the
    /// calling thread while waiting.
    pub fn acquire_waiting_for_writer(home: &Path) -> Result<Self, ConfigError> {
        Self::acquire_with_patience(home, None)
    }

    fn acquire_with_patience(home: &Path, patience: Option<Duration>) -> Result<Self, ConfigError> {
        std::fs::create_dir_all(home).map_err(|e| io_err(home, &e))?;
        let path = config_write_lock_path(home);
        let mut options = OpenOptions::new();
        options.read(true).write(true).create(true).truncate(false);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            options.mode(0o600);
        }
        let file = options.open(&path).map_err(|e| io_err(&path, &e))?;
        let started = Instant::now();
        loop {
            match lock_exclusive_nb(&file) {
                Ok(()) => {
                    // Best-effort holder stamp for refusal messages.
                    let mut view = &file;
                    use std::io::Seek as _;
                    if view.seek(io::SeekFrom::Start(0)).is_ok() {
                        let _ = view.set_len(0);
                        let _ = write!(view, "{}", std::process::id());
                    }
                    let guard = Self { file, path };
                    super::aux_pair::recover_aux_pair_artifacts(home)?;
                    return Ok(guard);
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    if patience.is_some_and(|budget| started.elapsed() >= budget) {
                        let holder = read_holder_pid(&path)
                            .map(|pid| format!(" held by pid {pid}"))
                            .unwrap_or_default();
                        return Err(ConfigError::Io {
                            path: path.display().to_string(),
                            message: format!(
                                "config.yaml is locked by another writer{holder} ({}); \
                                 retry shortly. Nothing was changed.",
                                path.display()
                            ),
                        });
                    }
                    std::thread::sleep(LOCK_POLL);
                }
                Err(e)
                    if e.kind() == io::ErrorKind::Interrupted
                        && patience.is_none_or(|budget| started.elapsed() < budget) =>
                {
                    continue;
                }
                Err(e) => return Err(io_err(&path, &e)),
            }
        }
    }

    /// Whether the profile has artifacts that may need recovery.
    /// Readers can use this to avoid creating a lock file on a clean
    /// profile. Writers must acquire the lock regardless of this result.
    pub fn recovery_pending(home: &Path) -> Result<bool, ConfigError> {
        super::aux_pair::recovery_pending(home)
    }

    /// Publish both profile files as one recoverable generation under
    /// this guard. The bytes must come from reads made after acquisition.
    /// Consuming the guard ends the transaction even when publication
    /// fails, so a subsequent write must acquire and recover again.
    pub fn publish_aux_pair(self, env: &[u8], config: &[u8]) -> Result<(), ConfigError> {
        let home = self.path.parent().expect("config lock has a parent");
        super::aux_pair::publish_aux_pair(home, env, config, [None; 2], false)
    }

    /// Publish a recoverable pair with explicit Unix modes for the new files,
    /// including replacements. Rollback uses the previous files' modes.
    /// Consuming the guard ends the transaction even when publication
    /// fails, so a subsequent write must acquire and recover again.
    pub fn publish_aux_pair_with_modes(
        self,
        env: &[u8],
        config: &[u8],
        env_mode: u32,
        config_mode: u32,
    ) -> Result<(), ConfigError> {
        self.publish_aux_pair_while_locked(env, config, env_mode, config_mode)
    }

    /// Publish a recoverable pair with explicit Unix modes for the new files,
    /// including replacements, while retaining this guard. Rollback uses
    /// the previous files' modes. Unlike the consuming variants, the
    /// guard stays alive after publication so the caller can run further
    /// work (for example a multi-profile forced import) under the same
    /// lock and drop it only when the whole transaction is done.
    ///
    /// On failure, recovery can still be pending: publication attempts
    /// recovery internally, but if that fails the journal artifacts are
    /// retained. A caller must diagnose recovery (for example via
    /// [`Self::recover_aux_pair_while_locked`]) before another publication
    /// of this pair.
    pub fn publish_aux_pair_while_locked(
        &self,
        env: &[u8],
        config: &[u8],
        env_mode: u32,
        config_mode: u32,
    ) -> Result<(), ConfigError> {
        let home = self.path.parent().expect("config lock has a parent");
        super::aux_pair::publish_aux_pair(
            home,
            env,
            config,
            [Some(env_mode), Some(config_mode)],
            false,
        )
    }

    /// Recover any interrupted auxiliary publish for this profile while
    /// retaining this guard, without consuming it.
    ///
    /// On failure, recovery can still be pending and the journal
    /// artifacts are retained. A caller must diagnose recovery before
    /// another publication of this pair.
    pub fn recover_aux_pair_while_locked(&self) -> Result<(), ConfigError> {
        let home = self.path.parent().expect("config lock has a parent");
        super::aux_pair::recover_aux_pair_artifacts(home)
    }

    /// The lock file path this guard owns.
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for ConfigWriteLock {
    fn drop(&mut self) {
        unlock(&self.file);
    }
}

/// Unix mode for a config rewrite: the existing file's mode
/// when present (a rewrite must never widen a `0600` config),
/// `0600` for a brand-new file, `0644` on non-Unix (mode is
/// ignored there).
pub fn config_mode_for_write(path: &Path) -> u32 {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        match std::fs::metadata(path) {
            Ok(meta) => meta.permissions().mode() & 0o777,
            Err(_) => 0o600,
        }
    }
    #[cfg(not(unix))]
    {
        let _ = path;
        0o644
    }
}

/// Atomically replace `path` with `data`: same-directory temp
/// file created `O_EXCL` with `mode` from birth on Unix,
/// fsync, rename. On any failure the temp is removed and the
/// error names `path`; the previous file (if any) is untouched.
pub fn atomic_write_with_mode(path: &Path, data: &[u8], mode: u32) -> Result<(), ConfigError> {
    let file_name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .ok_or_else(|| ConfigError::Io {
            path: path.display().to_string(),
            message: "no file name".to_owned(),
        })?;
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| io_err(parent, &e))?;
    }
    // Unique temp per attempt (pid + counter): concurrent
    // processes/threads never collide, and `create_new` proves
    // we own the temp from birth at the intended mode.
    let (tmp, mut file) = loop {
        let counter = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let mut tmp = path.to_path_buf();
        tmp.set_file_name(format!("{file_name}.tmp-{}-{counter}", std::process::id()));
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            options.mode(mode);
        }
        #[cfg(not(unix))]
        let _ = mode;
        match options.open(&tmp) {
            Ok(file) => break (tmp, file),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(io_err(&tmp, &e)),
        }
    };
    let write = (|| -> io::Result<()> {
        file.write_all(data)?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&tmp, path)
    })();
    match write {
        Ok(()) => Ok(()),
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            Err(io_err(path, &e))
        }
    }
}

/// [`atomic_write_with_mode`] with the config mode rule
/// ([`config_mode_for_write`]): preserved mode, `0600` new.
pub fn atomic_write_config_file(path: &Path, data: &[u8]) -> Result<(), ConfigError> {
    let mode = config_mode_for_write(path);
    atomic_write_with_mode(path, data, mode)
}

/// [`atomic_write_with_mode`] preserving the target's existing
/// Unix mode, using `new_file_mode` only when the target does
/// not exist yet. (Generic counterpart of
/// [`atomic_write_config_file`] for non-config profile files.)
pub fn atomic_write_preserving_mode(
    path: &Path,
    data: &[u8],
    new_file_mode: u32,
) -> Result<(), ConfigError> {
    #[cfg(unix)]
    let mode = {
        use std::os::unix::fs::PermissionsExt as _;
        match std::fs::metadata(path) {
            Ok(meta) => meta.permissions().mode() & 0o777,
            Err(_) => new_file_mode,
        }
    };
    #[cfg(not(unix))]
    let mode = {
        let _ = path;
        new_file_mode
    };
    atomic_write_with_mode(path, data, mode)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn held_writer_lock_refuses_second_acquire_and_release_frees_it() {
        let dir = tempfile::tempdir().expect("tempdir");
        let first = ConfigWriteLock::acquire(dir.path()).expect("first lock");
        // A second handle in the same process still conflicts and
        // gets a bounded refusal while the first owns the lock.
        let started = Instant::now();
        let err = ConfigWriteLock::acquire(dir.path()).expect_err("second must refuse");
        let text = err.to_string();
        assert!(started.elapsed() >= LOCK_PATIENCE);
        assert!(text.contains("locked by another writer"), "{text}");
        assert!(text.contains("Nothing was changed."), "{text}");
        // A Windows byte-range lock can prevent reading the holder stamp.
        #[cfg(unix)]
        assert!(
            text.contains(&format!("held by pid {}", std::process::id())),
            "{text}"
        );
        drop(first);
        assert!(config_write_lock_path(dir.path()).exists());
        let _again = ConfigWriteLock::acquire(dir.path()).expect("reacquire after drop");
    }

    #[test]
    fn waiting_writer_acquires_after_the_holder_releases() {
        let dir = tempfile::tempdir().expect("tempdir");
        let held = ConfigWriteLock::acquire(dir.path()).expect("first lock");
        let (acquired_tx, acquired_rx) = std::sync::mpsc::channel();
        let home = dir.path().to_path_buf();
        let contender = std::thread::spawn(move || {
            acquired_tx
                .send(ConfigWriteLock::acquire(&home))
                .expect("report result");
        });
        assert!(matches!(
            acquired_rx.recv_timeout(LOCK_POLL * 3),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout)
        ));
        drop(held);
        let _acquired = acquired_rx
            .recv_timeout(LOCK_PATIENCE)
            .expect("waiting writer finished")
            .expect("waiting writer got the lock");
        contender.join().expect("contender thread");
    }

    #[test]
    fn stale_lock_file_without_holder_is_acquired_not_broken() {
        // A leftover lock file from a dead holder carries no
        // flock, so acquiring succeeds immediately — no age
        // check, no unlink, regardless of mtime.
        let dir = tempfile::tempdir().expect("tempdir");
        let lock_path = config_write_lock_path(dir.path());
        std::fs::write(&lock_path, "99999-dead").expect("seed stale lock");
        let stale = std::time::SystemTime::now() - Duration::from_secs(3600);
        let file = OpenOptions::new()
            .write(true)
            .open(&lock_path)
            .expect("open stale lock");
        file.set_times(std::fs::FileTimes::new().set_modified(stale))
            .expect("backdate");
        drop(file);
        let _lock = ConfigWriteLock::acquire(dir.path()).expect("stale file must not block");
        assert!(lock_path.exists(), "lock file is never unlinked");
    }

    #[cfg(unix)]
    #[test]
    fn atomic_config_write_preserves_mode_and_creates_0600() {
        use std::os::unix::fs::PermissionsExt as _;
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("config.yaml");
        let mode_of =
            |p: &Path| std::fs::metadata(p).expect("metadata").permissions().mode() & 0o777;
        atomic_write_config_file(&path, b"a: 1\n").expect("create");
        assert_eq!(mode_of(&path), 0o600, "new config must be 0600 from birth");
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o640))
            .expect("chmod 0640");
        atomic_write_config_file(&path, b"a: 2\n").expect("rewrite");
        assert_eq!(mode_of(&path), 0o640, "existing mode preserved");
        assert_eq!(std::fs::read_to_string(&path).expect("read"), "a: 2\n");
        // No temp left behind on success.
        let leftovers: Vec<_> = std::fs::read_dir(dir.path())
            .expect("list")
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp-"))
            .collect();
        assert!(leftovers.is_empty(), "temp leftovers: {leftovers:?}");
    }

    #[test]
    fn borrowed_pair_publish_keeps_config_lock() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let lock = ConfigWriteLock::acquire(home).expect("lock profile");
        let env: &[u8] = b"BORROWED_PAIR_VALUE=new\n";
        let config: &[u8] = b"model: borrowed\n";
        lock.publish_aux_pair_while_locked(env, config, 0o600, 0o644)
            .expect("publish while locked");
        assert_eq!(std::fs::read(home.join(".env")).expect("read env"), env);
        assert_eq!(
            std::fs::read(home.join("config.yaml")).expect("read config"),
            config
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode_of =
                |p: &Path| std::fs::metadata(p).expect("metadata").permissions().mode() & 0o777;
            assert_eq!(mode_of(&home.join(".env")), 0o600);
            assert_eq!(mode_of(&home.join("config.yaml")), 0o644);
        }
        // Recovery under the same guard must not release it either.
        lock.recover_aux_pair_while_locked()
            .expect("recover while locked");
        // Borrowed publication retains the guard (unlike the consuming
        // methods): a zero-patience acquire must fail until it drops.
        assert!(
            ConfigWriteLock::acquire_with_timeout(home, Duration::ZERO).is_err(),
            "borrowed publish must retain the config lock"
        );
        drop(lock);
        let _again = ConfigWriteLock::acquire_with_timeout(home, Duration::ZERO)
            .expect("acquire after guard drops");
    }
}
