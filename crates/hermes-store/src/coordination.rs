//! Advisory locks for admission and lifetime access to one store.

use std::fs::{self, File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use rusqlite::{Connection, OpenFlags};

use crate::file_access::SqliteConnection;
#[cfg(target_os = "linux")]
use crate::file_access::{pin_path, pinned_data_path};
use crate::holder::{
    DbFileIdentity, guard_owned_db_path_bound, verify_opened_db_identity_bound, writer_lock_path,
};
use crate::{StoreError, StoreResult};

const ADMISSION_POLL: Duration = Duration::from_millis(20);
pub(crate) const OPEN_PATIENCE: Duration = Duration::from_secs(20);
const MAINTENANCE_PATIENCE: Duration = Duration::from_secs(1);
const READER_PATIENCE: Duration = Duration::from_secs(5);

#[derive(Debug)]
pub(crate) struct DbPath {
    requested: PathBuf,
    resolved: PathBuf,
    identity: Option<DbFileIdentity>,
    #[cfg(target_os = "linux")]
    _pin: Option<File>,
}

impl DbPath {
    pub(crate) fn capture(path: &Path) -> StoreResult<Self> {
        let (resolved, identity) = guard_owned_db_path_bound(path)?;
        #[cfg(target_os = "linux")]
        let pin = identity
            .map(|expected| checked_pin(&resolved, expected))
            .transpose()?;
        Ok(Self {
            requested: path.to_path_buf(),
            resolved,
            identity,
            #[cfg(target_os = "linux")]
            _pin: pin,
        })
    }

    pub(crate) fn path(&self) -> &Path {
        &self.resolved
    }

    pub(crate) fn exists(&self) -> bool {
        self.identity.is_some()
    }

    pub(crate) fn create_parent(&self) -> StoreResult<()> {
        if let Some(parent) = self.resolved.parent() {
            fs::create_dir_all(parent)?;
        }
        Ok(())
    }

    pub(crate) fn recheck(&self, allow_creation: bool) -> StoreResult<Self> {
        let current = Self::capture(&self.requested)?;
        if self.resolved != current.resolved
            || (self.identity != current.identity && !(allow_creation && self.identity.is_none()))
        {
            return Err(replaced(&self.requested));
        }
        Ok(current)
    }

    pub(crate) fn open(
        &self,
        flags: OpenFlags,
        timeout: Duration,
    ) -> StoreResult<(SqliteConnection, Self)> {
        self.recheck(false)?;
        let conn = SqliteConnection::open(
            &self.resolved,
            flags | OpenFlags::SQLITE_OPEN_NOFOLLOW | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )?;
        let current = self.recheck(flags.contains(OpenFlags::SQLITE_OPEN_CREATE))?;
        verify_opened_db_identity_bound(&conn, &self.resolved, current.identity.as_ref())?;
        conn.busy_timeout(timeout)?;
        Ok((conn, current))
    }

    pub(crate) fn writer_path(&self) -> PathBuf {
        writer_lock_path(self.path())
    }

    fn admission_path(&self) -> PathBuf {
        let mut name = self.writer_path().into_os_string();
        name.push(".admission");
        name.into()
    }
}

fn replaced(path: &Path) -> StoreError {
    StoreError::FileReplaced {
        path: path.to_path_buf(),
    }
}

pub(crate) fn in_use(db: &DbPath, detail: &'static str) -> StoreError {
    StoreError::StoreInUse {
        path: db.path().to_path_buf(),
        detail,
    }
}

#[cfg(target_os = "linux")]
fn checked_pin(path: &Path, expected: DbFileIdentity) -> StoreResult<File> {
    let pin = match pin_path(path) {
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Err(replaced(path)),
        result => result?,
    };
    if DbFileIdentity::single_regular_file(path, &pin.metadata()?)? != expected {
        return Err(replaced(path));
    }
    Ok(pin)
}

fn regular_file_identity(path: &Path) -> StoreResult<Option<DbFileIdentity>> {
    match fs::symlink_metadata(path) {
        Ok(metadata) => DbFileIdentity::single_regular_file(path, &metadata).map(Some),
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(err) => Err(err.into()),
    }
}

#[derive(Debug)]
pub(crate) struct LockFile {
    file: File,
    path: PathBuf,
    identity: DbFileIdentity,
}

#[derive(Clone, Copy)]
pub(crate) enum LockMode {
    Shared,
    Exclusive,
}

impl LockFile {
    fn open(path: &Path, create: bool) -> StoreResult<Option<Self>> {
        let mut options = OpenOptions::new();
        options.read(true).write(create);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            options
                .mode(0o600)
                .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
        }

        let expected = regular_file_identity(path)?;
        let file = match expected {
            Some(identity) => Self::open_existing(path, identity, create)?,
            None if !create => return Ok(None),
            None => match options.create_new(true).open(path) {
                Ok(file) => file,
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
                    let identity = regular_file_identity(path)?.ok_or_else(|| replaced(path))?;
                    Self::open_existing(path, identity, create)?
                }
                Err(err) => return Err(err.into()),
            },
        };
        let identity = DbFileIdentity::single_regular_file(path, &file.metadata()?)?;
        let lock = Self {
            file,
            path: path.to_path_buf(),
            identity,
        };
        lock.verify()?;
        Ok(Some(lock))
    }

    fn open_existing(path: &Path, expected: DbFileIdentity, writable: bool) -> StoreResult<File> {
        #[cfg(target_os = "linux")]
        let pin = checked_pin(path, expected)?;
        #[cfg(target_os = "linux")]
        let target = pinned_data_path(&pin);
        #[cfg(not(target_os = "linux"))]
        let target = path;

        let mut options = OpenOptions::new();
        options.read(true).write(writable);
        #[cfg(all(unix, not(target_os = "linux")))]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            options.custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
        }
        let file = options.open(target)?;
        if DbFileIdentity::single_regular_file(path, &file.metadata()?)? != expected {
            return Err(replaced(path));
        }
        Ok(file)
    }

    pub(crate) fn create(path: &Path) -> StoreResult<Self> {
        Self::open(path, true)?.ok_or_else(|| replaced(path))
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    pub(crate) fn verify(&self) -> StoreResult<()> {
        if regular_file_identity(&self.path)? != Some(self.identity) {
            return Err(replaced(&self.path));
        }
        Ok(())
    }

    pub(crate) fn identity(&self) -> DbFileIdentity {
        self.identity
    }

    pub(crate) fn try_acquire(&self, mode: LockMode) -> StoreResult<bool> {
        #[cfg(all(test, unix))]
        crate::shared_tests::pause_at("writer descriptor", &self.path);
        let locked = flock_nonblocking(&self.file, mode)?;
        self.verify()?;
        Ok(locked)
    }

    pub(crate) fn record_legacy_pid(&self) -> io::Result<()> {
        use std::io::Write as _;
        self.file.set_len(0)?;
        write!(&self.file, "{}", std::process::id())
    }
}

#[cfg(unix)]
impl Drop for LockFile {
    fn drop(&mut self) {
        use std::os::fd::AsRawFd as _;
        // A child mid-fork can still have a copy of this descriptor
        // until exec closes it. Unlock before we close our copy.
        // SAFETY: this descriptor belongs to self and is still open.
        let _ = unsafe { libc::flock(self.file.as_raw_fd(), libc::LOCK_UN) };
    }
}

#[cfg(unix)]
fn flock_nonblocking(file: &File, mode: LockMode) -> io::Result<bool> {
    use std::os::fd::AsRawFd as _;
    let operation = match mode {
        LockMode::Shared => libc::LOCK_SH,
        LockMode::Exclusive => libc::LOCK_EX,
    };
    // SAFETY: the file owns this descriptor until the flock is released by close.
    if unsafe { libc::flock(file.as_raw_fd(), operation | libc::LOCK_NB) } == 0 {
        return Ok(true);
    }
    let err = io::Error::last_os_error();
    match err.kind() {
        io::ErrorKind::WouldBlock => Ok(false),
        _ => Err(err),
    }
}

#[cfg(not(unix))]
fn flock_nonblocking(_file: &File, _mode: LockMode) -> io::Result<bool> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "session store locks require Unix flock",
    ))
}

pub(crate) fn admit(db: &DbPath, deadline: Instant) -> StoreResult<LockFile> {
    wait_for_gate(db, LockFile::create(&db.admission_path())?, deadline)
}

/// Pass admission and share the lifetime lock for a plain reader, without
/// creating lock files: a copy or a fresh store has none. A store that one
/// process holds alone can still be read, so that lock is optional.
pub(crate) fn admit_reader(db: &DbPath) -> StoreResult<ReaderAdmission> {
    let gate = LockFile::open(&db.admission_path(), false)?
        .map(|gate| wait_for_gate(db, gate, Instant::now() + READER_PATIENCE))
        .transpose()?;
    let shared = match LockFile::open(&db.writer_path(), false)? {
        Some(lock) if lock.try_acquire(LockMode::Shared)? => Some(lock),
        _ => None,
    };
    Ok(ReaderAdmission {
        _gate: gate,
        shared,
    })
}

pub(crate) struct ReaderAdmission {
    _gate: Option<LockFile>,
    pub(crate) shared: Option<LockFile>,
}

fn wait_for_gate(db: &DbPath, gate: LockFile, deadline: Instant) -> StoreResult<LockFile> {
    loop {
        if gate.try_acquire(LockMode::Exclusive)? {
            return Ok(gate);
        }
        #[cfg(all(test, unix))]
        crate::shared_tests::pause_at("admission busy", db.path());
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(in_use(db, "another open or setup is in progress"));
        }
        std::thread::sleep(left.min(ADMISSION_POLL));
    }
}

pub(crate) fn try_store_lock(
    db: &DbPath,
    mode: LockMode,
    conflict: &'static str,
    expected: Option<DbFileIdentity>,
) -> StoreResult<LockFile> {
    let lock = LockFile::create(&db.writer_path())?;
    if expected.is_some_and(|identity| lock.identity != identity) {
        return Err(replaced(&lock.path));
    }
    if !lock.try_acquire(mode)? {
        return Err(in_use(db, conflict));
    }
    Ok(lock)
}

/// Observed state of the store's lifetime lock.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StoreLockState {
    /// No holder was observed.
    Free,
    /// One or more shared holders were observed.
    Shared,
    /// An exclusive holder was observed.
    Exclusive,
}

/// Inspect the lifetime flock without opening SQLite or creating any files.
/// A result can change immediately when another process acquires or releases a lock.
pub fn probe_store_lock(path: &Path) -> StoreResult<StoreLockState> {
    let db = DbPath::capture(path)?;
    let state = match LockFile::open(&db.writer_path(), false)? {
        None => StoreLockState::Free,
        Some(lock) if lock.try_acquire(LockMode::Exclusive)? => StoreLockState::Free,
        Some(lock) if lock.try_acquire(LockMode::Shared)? => StoreLockState::Shared,
        Some(_) => StoreLockState::Exclusive,
    };
    db.recheck(false)?;
    Ok(state)
}

/// Exclusive access to the database family for maintenance and file replacement.
/// Hold this guard through the whole operation, including closing any SQLite connection.
#[derive(Debug)]
pub struct StoreMaintenanceGuard {
    db: DbPath,
    lock: LockFile,
    /// Keeps readers out too: they pass admission without the store lock.
    gate: LockFile,
}

impl StoreMaintenanceGuard {
    /// Acquire exclusive access or report that the store is in use. Waits only
    /// for an open that is passing through admission, never for a holder.
    /// The database itself is never opened or created by this call.
    pub fn try_acquire(path: &Path) -> StoreResult<Self> {
        let db = DbPath::capture(path)?;
        db.create_parent()?;
        let gate = admit(&db, Instant::now() + MAINTENANCE_PATIENCE)?;
        let lock = try_store_lock(
            &db,
            LockMode::Exclusive,
            "shared or exclusive access is active; maintenance needs exclusive access",
            None,
        )?;
        let db = db.recheck(false)?;
        gate.verify()?;
        Ok(Self { db, lock, gate })
    }

    /// Canonical store path for filesystem maintenance.
    pub fn path(&self) -> &Path {
        self.db.path()
    }

    /// Recheck the path identities just before operating on the database family.
    pub fn verify_identity(&self) -> StoreResult<()> {
        self.gate.verify()?;
        self.lock.verify()?;
        self.db.recheck(false)?;
        Ok(())
    }

    /// Open an existing database for whole-file SQL, such as VACUUM.
    /// The connection is closed before this call returns, including on error.
    pub fn with_connection<R>(
        &mut self,
        operation: impl FnOnce(&Connection) -> StoreResult<R>,
    ) -> StoreResult<R> {
        self.verify_identity()?;
        let (conn, _) = self
            .db
            .open(OpenFlags::SQLITE_OPEN_READ_WRITE, Duration::from_secs(1))?;
        self.verify_identity()?;
        let result = operation(&conn);
        conn.close()?;
        result
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn drop_releases_flock_even_if_a_fork_has_inherited_the_descriptor() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("state.db.writer.lock");
        let lock = LockFile::create(&path).unwrap();
        assert!(lock.try_acquire(LockMode::Shared).unwrap());
        let inherited = lock.file.try_clone().unwrap();
        drop(lock);
        let contender = LockFile::create(&path).unwrap();
        assert!(contender.try_acquire(LockMode::Exclusive).unwrap());
        drop(inherited);
    }

    #[test]
    fn maintenance_refuses_once_its_admission_gate_is_unlinked_or_replaced() {
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("state.db");
        let gate_path = dir.path().join("state.db.writer.lock.admission");

        let guard = StoreMaintenanceGuard::try_acquire(&path).unwrap();
        guard.verify_identity().unwrap();
        std::fs::remove_file(&gate_path).unwrap();
        assert!(
            matches!(
                guard.verify_identity(),
                Err(StoreError::FileReplaced { .. })
            ),
            "an unlinked gate no longer keeps other opens out"
        );
        drop(guard);

        let guard = StoreMaintenanceGuard::try_acquire(&path).unwrap();
        let replacement = dir.path().join("admission.new");
        std::fs::write(&replacement, b"").unwrap();
        std::fs::rename(&replacement, &gate_path).unwrap();
        assert!(
            matches!(
                guard.verify_identity(),
                Err(StoreError::FileReplaced { .. })
            ),
            "a replaced gate no longer keeps other opens out"
        );
    }
}
