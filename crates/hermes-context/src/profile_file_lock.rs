use std::fs::{File, OpenOptions, TryLockError};
use std::io;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

const PATIENCE: Duration = Duration::from_secs(2);
const POLL_INTERVAL: Duration = Duration::from_millis(50);

/// When restoring a snapshot, take any config or curator backup lock first.
/// Keep this lock through publication. Never take a second resource lock or
/// wait for a model while holding it.
/// The OS releases the lock when the file handle closes, including on process
/// death. The sidecar stays in place so all contenders lock the same inode.
#[derive(Debug)]
pub(crate) struct ProfileFileLock {
    _file: File,
}

pub(crate) fn lock_path(path: &Path) -> PathBuf {
    let mut lock = path.as_os_str().to_os_string();
    lock.push(".lock");
    PathBuf::from(lock)
}

impl ProfileFileLock {
    pub(crate) fn acquire(path: &Path) -> io::Result<Self> {
        let path = lock_path(path);
        Self::acquire_sidecar(&path).map_err(|error| {
            io::Error::new(
                error.kind(),
                format!("write lock {}: {error}", path.display()),
            )
        })
    }

    fn acquire_sidecar(path: &Path) -> io::Result<Self> {
        if let Some(parent) = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            std::fs::create_dir_all(parent)?;
        }
        let file = open_lock_file(path)?;
        let started = Instant::now();
        loop {
            let remaining = PATIENCE.saturating_sub(started.elapsed());
            match file.try_lock() {
                Ok(()) => return Ok(Self { _file: file }),
                Err(TryLockError::WouldBlock) if remaining.is_zero() => {
                    return Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        "another writer holds the lock; retry shortly",
                    ));
                }
                Err(TryLockError::WouldBlock) => std::thread::sleep(POLL_INTERVAL.min(remaining)),
                Err(TryLockError::Error(error))
                    if error.kind() == io::ErrorKind::Interrupted && !remaining.is_zero() => {}
                Err(TryLockError::Error(error)) => return Err(error),
            }
        }
    }
}

/// The staging file is complete and sits beside its destination.
pub(crate) fn publish_staged(staged: &Path, destination: &Path) -> io::Result<()> {
    let _lock = ProfileFileLock::acquire(destination)?;
    std::fs::rename(staged, destination)
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn open_lock_file(path: &Path) -> io::Result<File> {
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};

    // OpenOptionsExt takes the platform's open(2) flags.
    #[cfg(target_os = "linux")]
    const O_NOFOLLOW: i32 = if cfg!(any(
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "m68k",
        target_arch = "powerpc",
        target_arch = "powerpc64",
    )) {
        0x8000
    } else {
        0x20000
    };
    #[cfg(target_os = "linux")]
    const O_NONBLOCK: i32 = if cfg!(any(target_arch = "mips", target_arch = "mips64")) {
        0x80
    } else if cfg!(target_arch = "sparc64") {
        0x4000
    } else {
        0x800
    };
    #[cfg(target_os = "macos")]
    const O_NOFOLLOW: i32 = 0x100;
    #[cfg(target_os = "macos")]
    const O_NONBLOCK: i32 = 0x4;

    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .custom_flags(O_NOFOLLOW | O_NONBLOCK)
        .open(path)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() || metadata.nlink() != 1 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "expected a regular lock file with one link",
        ));
    }
    if metadata.mode() & 0o7777 != 0o600 {
        file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
    }
    Ok(file)
}

#[cfg(windows)]
fn open_lock_file(path: &Path) -> io::Result<File> {
    use std::os::windows::fs::{MetadataExt, OpenOptionsExt};

    const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;

    // The lock inherits the profile directory's access permissions.
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
        .open(path)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() || metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "expected a regular lock file",
        ));
    }
    Ok(file)
}

#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
fn open_lock_file(_path: &Path) -> io::Result<File> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "this platform does not support profile file locks",
    ))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Write};
    use std::process::{Child, ChildStdout, Command, ExitStatus, Stdio};

    const READY: &str = "profile file worker ready";
    const START: &str = "start";

    pub(crate) const TEST_PATH: &str = "HERMES_TEST_PROFILE_LOCK_PATH";
    pub(crate) const TEST_ACTION: &str = "HERMES_TEST_PROFILE_LOCK_ACTION";

    pub(crate) struct Worker {
        child: Child,
        output: BufReader<ChildStdout>,
    }

    impl Worker {
        pub(crate) fn spawn(test: &str, path: &Path, action: &str) -> Self {
            let mut child = Command::new(std::env::current_exe().unwrap())
                .args(["--exact", test, "--nocapture"])
                .env(TEST_PATH, path)
                .env(TEST_ACTION, action)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .expect("start profile file worker");
            let output = BufReader::new(child.stdout.take().unwrap());
            Self { child, output }
        }

        pub(crate) fn wait_ready(&mut self) {
            let mut line = String::new();
            loop {
                assert_ne!(
                    self.output.read_line(&mut line).unwrap(),
                    0,
                    "worker exited before barrier"
                );
                if line.trim().ends_with(READY) {
                    return;
                }
                line.clear();
            }
        }

        pub(crate) fn start(&mut self) {
            writeln!(self.child.stdin.take().unwrap(), "{START}").unwrap();
        }

        pub(crate) fn finish(mut self) -> ExitStatus {
            self.child.wait().unwrap()
        }

        pub(crate) fn stop(mut self) {
            self.child.kill().unwrap();
            assert!(!self.finish().success());
        }
    }

    pub(crate) fn wait_for_start() {
        println!("{READY}");
        std::io::stdout().flush().unwrap();
        let mut line = String::new();
        std::io::stdin().read_line(&mut line).unwrap();
        assert_eq!(line.trim(), START);
    }

    #[test]
    fn killed_writer_releases_the_same_lock_file() {
        if let Some(path) = std::env::var_os(TEST_PATH) {
            let _lock = ProfileFileLock::acquire(Path::new(&path)).unwrap();
            wait_for_start();
            return;
        }

        let dir = tempfile::tempdir().unwrap();
        let data = dir.path().join("data");
        let mut holder = Worker::spawn(
            "profile_file_lock::tests::killed_writer_releases_the_same_lock_file",
            &data,
            "hold",
        );
        holder.wait_ready();
        let lock = lock_path(&data);
        let error = ProfileFileLock::acquire(&data).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::TimedOut);
        assert!(error.to_string().contains(&lock.display().to_string()));
        assert!(lock.is_file());

        holder.stop();
        let _guard = ProfileFileLock::acquire(&data).unwrap();
        assert!(lock.is_file());
    }

    #[cfg(unix)]
    #[test]
    fn lock_is_private_and_refuses_link_targets() {
        use std::os::unix::fs::{PermissionsExt, symlink};

        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("unrelated");
        std::fs::write(&target, "unchanged").unwrap();
        std::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o644)).unwrap();
        let data = dir.path().join("data");
        let link = lock_path(&data);
        symlink(&target, &link).unwrap();
        assert!(ProfileFileLock::acquire(&data).is_err());
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "unchanged");
        assert_eq!(
            target.metadata().unwrap().permissions().mode() & 0o777,
            0o644
        );

        let second = dir.path().join("second");
        std::fs::hard_link(&target, lock_path(&second)).unwrap();
        assert!(ProfileFileLock::acquire(&second).is_err());

        let third = dir.path().join("third");
        let _lock = ProfileFileLock::acquire(&third).unwrap();
        assert_eq!(
            lock_path(&third).metadata().unwrap().permissions().mode() & 0o777,
            0o600
        );
    }
}
