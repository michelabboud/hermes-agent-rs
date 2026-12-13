//! Keep non-SQLite data descriptors away from SQLite's POSIX locks.

use std::fs::{self, File, Metadata, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom};
use std::ops::{Deref, DerefMut};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use rusqlite::{Connection, OpenFlags};

use crate::StoreResult;
use crate::holder::DbFileIdentity;

static ACCESSES: Mutex<Vec<(u64, Access)>> = Mutex::new(Vec::new());
static NEXT_ID: AtomicU64 = AtomicU64::new(0);

enum Access {
    Sqlite(PathBuf),
    Raw {
        identity: DbFileIdentity,
        #[cfg(target_os = "linux")]
        fd: std::os::fd::RawFd,
    },
}

#[derive(Debug)]
struct Reservation(u64);

impl Reservation {
    fn add(accesses: &mut Vec<(u64, Access)>, access: Access) -> Self {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        accesses.push((id, access));
        Self(id)
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        let mut accesses = ACCESSES
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        accesses.retain(|(id, _)| *id != self.0);
    }
}

fn occupied(path: &Path) -> io::Error {
    io::Error::new(
        io::ErrorKind::WouldBlock,
        format!(
            "{} is in use: raw file access and SQLite access must not overlap in this process",
            path.display()
        ),
    )
}

pub(crate) fn database_family(path: &Path) -> impl Iterator<Item = PathBuf> {
    ["", "-wal", "-shm", "-journal"].into_iter().map(|suffix| {
        let mut name = path.as_os_str().to_os_string();
        name.push(suffix);
        name.into()
    })
}

#[derive(Debug)]
pub(crate) struct SqliteConnection {
    conn: Connection,
    _reservation: Reservation,
}

impl SqliteConnection {
    pub(crate) fn open(path: &Path, flags: OpenFlags) -> StoreResult<Self> {
        let mut accesses = ACCESSES
            .lock()
            .map_err(|_| io::Error::other("file access registry poisoned"))?;
        for member in database_family(path) {
            match fs::symlink_metadata(&member) {
                Ok(meta) => {
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::MetadataExt as _;
                        // SQLite can unlink the previous WAL generation while
                        // another opener is sampling its sidecar metadata.
                        if member != path && meta.nlink() == 0 {
                            continue;
                        }
                    }
                    let identity = DbFileIdentity::single_regular_file(&member, &meta)?;
                    if cfg!(unix) && accesses.iter().any(|(_, access)| {
                        matches!(access, Access::Raw { identity: raw, .. } if *raw == identity)
                    }) {
                        return Err(occupied(&member).into());
                    }
                }
                Err(err) if err.kind() == io::ErrorKind::NotFound => {}
                Err(err) => return Err(err.into()),
            }
        }
        let reservation = Reservation::add(&mut accesses, Access::Sqlite(path.to_path_buf()));
        drop(accesses);
        let conn = Connection::open_with_flags(path, flags)?;
        Ok(Self {
            conn,
            _reservation: reservation,
        })
    }

    pub(crate) fn close(self) -> rusqlite::Result<()> {
        self.conn.close().map_err(|(_, err)| err)
    }
}

impl Deref for SqliteConnection {
    type Target = Connection;

    fn deref(&self) -> &Connection {
        &self.conn
    }
}

impl DerefMut for SqliteConnection {
    fn deref_mut(&mut self) -> &mut Connection {
        &mut self.conn
    }
}

/// A stream of a staged backup or other ordinary file. Its descriptor is
/// closed before it releases the in-process file reservation.
#[derive(Debug)]
pub struct BackupSource {
    file: File,
    _reservation: Reservation,
}

impl Deref for BackupSource {
    type Target = File;

    fn deref(&self) -> &File {
        &self.file
    }
}

impl Read for BackupSource {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.file.read(buf)
    }
}

impl Seek for BackupSource {
    fn seek(&mut self, from: SeekFrom) -> io::Result<u64> {
        self.file.seek(from)
    }
}

fn identity(path: &Path, meta: &Metadata) -> io::Result<DbFileIdentity> {
    DbFileIdentity::single_regular_file(path, meta)
        .map_err(|err| io::Error::new(io::ErrorKind::InvalidInput, err))
}

pub(crate) fn open_raw(path: &Path) -> io::Result<BackupSource> {
    #[cfg(target_os = "linux")]
    use std::os::fd::AsRawFd as _;

    let captured = identity(path, &fs::symlink_metadata(path)?)?;
    let absolute = path.canonicalize()?;

    #[cfg(target_os = "linux")]
    let (pin, data_path) = {
        let pin = pin_path(path)?;
        if identity(path, &pin.metadata()?)? != captured {
            return Err(io::Error::other(format!(
                "{} was replaced before opening",
                path.display()
            )));
        }
        let data_path = pinned_data_path(&pin);
        (pin, data_path)
    };

    let mut accesses = ACCESSES
        .lock()
        .map_err(|_| io::Error::other("file access registry poisoned"))?;
    for (_, access) in accesses.iter() {
        if let Access::Sqlite(database) = access {
            for member in database_family(database) {
                if member == absolute {
                    return Err(occupied(path));
                }
                #[cfg(unix)]
                match fs::symlink_metadata(&member) {
                    Ok(meta)
                        if meta.is_file() && DbFileIdentity::from_metadata(&meta) == captured =>
                    {
                        return Err(occupied(path));
                    }
                    Ok(_) => {}
                    Err(err) if err.kind() == io::ErrorKind::NotFound => {}
                    Err(err) => return Err(err),
                }
            }
        }
    }

    // Independent SQLite users, such as another crate's online store,
    // can also hold POSIX locks on descriptors outside this registry.
    #[cfg(target_os = "linux")]
    check_open_descriptors(path, captured, pin.as_raw_fd(), &accesses)?;

    let mut options = OpenOptions::new();
    options.read(true);
    #[cfg(target_os = "linux")]
    let file = options.open(data_path)?;
    #[cfg(all(unix, not(target_os = "linux")))]
    let file = {
        use std::os::unix::fs::OpenOptionsExt as _;
        options
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(path)?
    };
    #[cfg(windows)]
    let file = {
        use std::os::windows::fs::OpenOptionsExt as _;
        const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
        options
            .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
            .open(path)?
    };
    #[cfg(not(any(unix, windows)))]
    let file = options.open(path)?;

    if identity(path, &file.metadata()?)? != captured
        || identity(path, &fs::symlink_metadata(path)?)? != captured
    {
        return Err(io::Error::other(format!(
            "{} was replaced before opening",
            path.display()
        )));
    }
    let reservation = Reservation::add(
        &mut accesses,
        Access::Raw {
            identity: captured,
            #[cfg(target_os = "linux")]
            fd: file.as_raw_fd(),
        },
    );
    Ok(BackupSource {
        file,
        _reservation: reservation,
    })
}

/// Pin a directory entry without acquiring a POSIX lock-bearing descriptor.
#[cfg(target_os = "linux")]
pub(crate) fn pin_path(path: &Path) -> io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt as _;
    OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_PATH | libc::O_NOFOLLOW)
        .open(path)
}

#[cfg(target_os = "linux")]
pub(crate) fn pinned_data_path(pin: &File) -> PathBuf {
    use std::os::fd::AsRawFd as _;
    PathBuf::from(format!("/proc/self/fd/{}", pin.as_raw_fd()))
}

#[cfg(target_os = "linux")]
fn check_open_descriptors(
    path: &Path,
    captured: DbFileIdentity,
    pin: std::os::fd::RawFd,
    accesses: &[(u64, Access)],
) -> io::Result<()> {
    use std::os::unix::fs::MetadataExt as _;
    let sqlite_name = path.file_name().is_some_and(|name| {
        [".db", ".sqlite", ".sqlite3", "-wal", "-shm", "-journal"]
            .iter()
            .any(|suffix| name.as_encoded_bytes().ends_with(suffix.as_bytes()))
    });
    for entry in fs::read_dir("/proc/self/fd")? {
        let entry = entry?;
        let Ok(fd) = entry.file_name().to_string_lossy().parse::<i32>() else {
            continue;
        };
        if fd == pin
            || accesses
                .iter()
                .any(|(_, access)| matches!(access, Access::Raw { fd: raw, .. } if *raw == fd))
        {
            continue;
        }
        match fs::metadata(entry.path()) {
            Ok(meta)
                if meta.is_file() && meta.nlink() == 1 && identity(path, &meta)? == captured =>
            {
                if is_data_descriptor(fd)? && (sqlite_name || has_record_lock(fd)?) {
                    return Err(occupied(path));
                }
            }
            Ok(_) => {}
            Err(err) if err.kind() == io::ErrorKind::NotFound => {}
            Err(err) => return Err(err),
        }
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn is_data_descriptor(fd: std::os::fd::RawFd) -> io::Result<bool> {
    // SAFETY: querying status flags neither acquires nor releases a lock.
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
    if flags >= 0 {
        return Ok(flags & libc::O_PATH == 0);
    }
    let err = io::Error::last_os_error();
    if err.raw_os_error() == Some(libc::EBADF) {
        return Ok(false);
    }
    Err(err)
}

#[cfg(target_os = "linux")]
fn has_record_lock(fd: std::os::fd::RawFd) -> io::Result<bool> {
    let mut lock = libc::flock {
        l_type: libc::F_WRLCK as libc::c_short,
        l_whence: libc::SEEK_SET as libc::c_short,
        l_start: 0,
        l_len: 0,
        l_pid: 0,
    };
    // SAFETY: the kernel handles a concurrently closed descriptor. This
    // query neither takes a lock nor opens, duplicates, or closes a descriptor.
    if unsafe { libc::fcntl(fd, libc::F_OFD_GETLK, &mut lock) } == 0 {
        return Ok(lock.l_type != libc::F_UNLCK as libc::c_short);
    }
    let err = io::Error::last_os_error();
    if err.raw_os_error() == Some(libc::EBADF) {
        return Ok(false);
    }
    Err(err)
}
