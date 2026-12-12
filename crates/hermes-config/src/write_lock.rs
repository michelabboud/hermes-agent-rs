//! Owned-flock config write lock and mode-from-birth atomic writes.
//!
//! [`ConfigWriteLock`] owns the lock `File` itself (no borrowed
//! guard, no transmute): acquiring takes an exclusive `flock`
//! (`LOCK_EX|LOCK_NB`, polled until the patience budget expires)
//! on `<home>/config.yaml.lock`, and `Drop` issues `LOCK_UN`
//! before the fd closes. The kernel releases the lock when the
//! holder process dies, so a stale lock file left behind is
//! harmless — the file is never unlinked and there is no
//! stale-by-age breaking and no token check/unlink race. The
//! lock file is created `0600` on Unix and the holder PID is
//! stamped into it (best-effort) so a refusals can name it.
//!
//! Writers hold this lock across their whole
//! read-modify-write: acquire, re-read the config, patch, then
//! [`atomic_write_config_file`]. Readers never take the lock.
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

/// How long a config writer polls for the flock before refusing
/// honestly. A live holder that finishes within the budget
/// simply serializes ahead of us; one that never finishes
/// surfaces as an error naming the lock, not a hang.
const LOCK_PATIENCE: Duration = Duration::from_secs(2);
/// Poll interval while waiting for the config flock.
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
/// Dropping it unlocks (`LOCK_UN`) and closes the fd. The lock
/// file itself stays on disk (unlocked, harmless).
#[derive(Debug)]
pub struct ConfigWriteLock {
    file: File,
    path: PathBuf,
}

#[cfg(unix)]
fn flock_exclusive_nb(file: &File) -> io::Result<()> {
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

#[cfg(not(unix))]
fn flock_exclusive_nb(_file: &File) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "exclusive config write locks require Unix flock; refusing to write unlocked",
    ))
}

#[cfg(unix)]
fn flock_unlock(file: &File) {
    use std::os::unix::io::AsRawFd as _;
    // SAFETY: valid owned fd (see `flock_exclusive_nb`).
    let _ = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_UN) };
}

#[cfg(not(unix))]
fn flock_unlock(_file: &File) {}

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
    /// On refusal the error names the lock file and the holder
    /// PID when stamped, and states nothing was changed (the
    /// caller has not read or written anything yet).
    pub fn acquire(home: &Path) -> Result<Self, ConfigError> {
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
            match flock_exclusive_nb(&file) {
                Ok(()) => {
                    // Best-effort holder stamp for refusal messages.
                    let mut view = &file;
                    use std::io::Seek as _;
                    if view.seek(io::SeekFrom::Start(0)).is_ok() {
                        let _ = view.set_len(0);
                        let _ = write!(view, "{}", std::process::id());
                    }
                    return Ok(Self { file, path });
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    if started.elapsed() >= LOCK_PATIENCE {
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
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(io_err(&path, &e)),
            }
        }
    }

    /// The lock file path this guard flocked.
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for ConfigWriteLock {
    fn drop(&mut self) {
        flock_unlock(&self.file);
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
    fn held_flock_refuses_second_acquire_and_release_frees_it() {
        let dir = tempfile::tempdir().expect("tempdir");
        let _first = ConfigWriteLock::acquire(dir.path()).expect("first lock");
        // Same process, separate open file description: flock
        // still conflicts, so the second acquire must refuse
        // after the patience budget naming the lock holder.
        let err = ConfigWriteLock::acquire(dir.path()).expect_err("second must refuse");
        let text = err.to_string();
        assert!(text.contains("locked by another writer"), "{text}");
        assert!(text.contains("Nothing was changed."), "{text}");
        assert!(text.contains(&std::process::id().to_string()), "{text}");
        // Drop released the flock (file itself is never unlinked).
        drop(_first);
        assert!(config_write_lock_path(dir.path()).exists());
        let _again = ConfigWriteLock::acquire(dir.path()).expect("reacquire after drop");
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
}
