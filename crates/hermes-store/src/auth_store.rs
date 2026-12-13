//! Read and preserve the profile auth store while its writer holds the
//! shared configuration lock.

use std::fs::{self, OpenOptions};
use std::io::{self, Read as _, Write as _};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::Value;

pub const CORRUPT_AUTH_STORE_NAME: &str = "auth.json.corrupt";
pub const CORRUPT_AUTH_STORE_TEMP_PREFIX: &str = "auth.json.corrupt.tmp-";

static PRESERVE_ATTEMPT: AtomicU64 = AtomicU64::new(0);

enum AuthStore {
    Missing,
    Valid(Value),
    Corrupt(Vec<u8>),
}

fn read(home: &Path) -> io::Result<AuthStore> {
    let path = home.join("auth.json");
    let mut file = match crate::portability::open_regular_file_no_follow(&path) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(AuthStore::Missing),
        Err(error) => return Err(error),
    };
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;
    match serde_json::from_slice::<Value>(&bytes) {
        Ok(value) if value.is_object() => Ok(AuthStore::Valid(value)),
        _ => Ok(AuthStore::Corrupt(bytes)),
    }
}

/// Read the store for updates that do not write new credentials.
/// The caller must hold the profile writer lock.
pub fn read_for_update(home: &Path) -> io::Result<Option<Value>> {
    match read(home)? {
        AuthStore::Missing => Ok(None),
        AuthStore::Valid(store) => Ok(Some(store)),
        AuthStore::Corrupt(_) => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "auth.json must contain a JSON object",
        )),
    }
}

fn verify_preserved_copy(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut existing = crate::portability::open_regular_file_no_follow(path)?;
    let meta = existing.metadata()?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        if meta.permissions().mode() & 0o777 != 0o600 {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "existing preserved copy must have mode 0600",
            ));
        }
    }
    if meta.len() == bytes.len() as u64 {
        let mut preserved = Vec::new();
        (&mut existing)
            .take((bytes.len() as u64).saturating_add(1))
            .read_to_end(&mut preserved)?;
        if preserved == bytes {
            #[cfg(unix)]
            existing.sync_all()?;
            return Ok(());
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "a different preserved copy already exists",
    ))
}

fn preserve_corrupt(home: &Path, path: &Path, bytes: &[u8]) -> io::Result<()> {
    let (staged, mut file) = loop {
        let attempt = PRESERVE_ATTEMPT.fetch_add(1, Ordering::Relaxed);
        let staged = home.join(format!(
            "{CORRUPT_AUTH_STORE_TEMP_PREFIX}{}-{attempt}",
            std::process::id()
        ));
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            options.mode(0o600);
        }
        match options.open(&staged) {
            Ok(file) => break (staged, file),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error),
        }
    };
    let result = (|| {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            file.set_permissions(fs::Permissions::from_mode(0o600))?;
        }
        file.write_all(bytes)?;
        file.sync_all()?;
        // An exclusive link publishes the complete copy without replacing
        // an earlier copy or following a symlink at the destination.
        match fs::hard_link(&staged, path) {
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
                verify_preserved_copy(path, bytes)
            }
            result => result,
        }
    })();
    drop(file);
    let cleanup = fs::remove_file(staged);
    result.and(cleanup)?;
    #[cfg(unix)]
    fs::File::open(home)?.sync_all()?;
    Ok(())
}

/// Read the store before saving new credentials. If decoding fails, durably
/// preserve the original bytes before returning an empty-store indication.
/// The caller must hold the profile writer lock through the subsequent save.
pub fn read_for_credential_save(home: &Path) -> io::Result<Option<Value>> {
    match read(home)? {
        AuthStore::Missing => Ok(None),
        AuthStore::Valid(store) => Ok(Some(store)),
        AuthStore::Corrupt(bytes) => {
            let path = home.join(CORRUPT_AUTH_STORE_NAME);
            preserve_corrupt(home, &path, &bytes).map_err(|error| {
                io::Error::new(
                    error.kind(),
                    format!(
                        "cannot preserve corrupt auth.json at {}: {error}",
                        path.display()
                    ),
                )
            })?;
            eprintln!(
                "warning: auth.json is invalid and its original bytes were preserved at {}",
                path.display()
            );
            Ok(None)
        }
    }
}
