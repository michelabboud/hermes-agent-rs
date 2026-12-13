//! Read and preserve the profile auth store while its writer holds the
//! shared configuration lock.

use std::fs::{self, OpenOptions};
use std::io::{self, Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::Value;

pub const CORRUPT_AUTH_STORE_NAME: &str = "auth.json.corrupt";
pub const CORRUPT_AUTH_STORE_PREFIX: &str = "auth.json.corrupt.";
pub const CORRUPT_AUTH_STORE_TEMP_PREFIX: &str = "auth.json.corrupt.tmp-";
const MAX_CORRUPT_AUTH_COPIES: usize = 8;

/// The original backup and the bounded set of numbered recovery copies.
pub fn corrupt_auth_store_names() -> impl Iterator<Item = String> {
    std::iter::once(CORRUPT_AUTH_STORE_NAME.to_owned()).chain(
        (1..MAX_CORRUPT_AUTH_COPIES).map(|slot| format!("{CORRUPT_AUTH_STORE_PREFIX}{slot}")),
    )
}

/// Temporary credential copies left by preservation or an interrupted import.
pub fn is_corrupt_auth_staging_name(name: &str) -> bool {
    name.starts_with(CORRUPT_AUTH_STORE_TEMP_PREFIX)
        || (name.starts_with(CORRUPT_AUTH_STORE_PREFIX) && name.ends_with(".import-tmp"))
}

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

fn preserved_copy_matches(path: &Path, bytes: &[u8]) -> io::Result<bool> {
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
            return Ok(true);
        }
    }
    Ok(false)
}

fn preserve_corrupt(home: &Path, bytes: &[u8]) -> io::Result<PathBuf> {
    let mut vacant = None;
    for name in corrupt_auth_store_names() {
        let path = home.join(name);
        match preserved_copy_matches(&path, bytes) {
            Ok(true) => {
                #[cfg(unix)]
                fs::File::open(home)?.sync_all()?;
                return Ok(path);
            }
            Ok(false) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                vacant.get_or_insert(path);
            }
            Err(error) => {
                return Err(io::Error::new(
                    error.kind(),
                    format!("cannot verify {}: {error}", path.display()),
                ));
            }
        }
    }
    let path = vacant.ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::AlreadyExists,
            format!("all {MAX_CORRUPT_AUTH_COPIES} corrupt auth backup slots are occupied"),
        )
    })?;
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
        fs::hard_link(&staged, &path)
    })();
    drop(file);
    let cleanup = fs::remove_file(staged);
    result.and(cleanup)?;
    #[cfg(unix)]
    fs::File::open(home)?.sync_all()?;
    Ok(path)
}

/// Read the store before saving new credentials. If decoding fails, durably
/// preserve the original bytes before returning an empty-store indication.
/// The caller must hold the profile writer lock through the subsequent save.
pub fn read_for_credential_save(home: &Path) -> io::Result<Option<Value>> {
    match read(home)? {
        AuthStore::Missing => Ok(None),
        AuthStore::Valid(store) => Ok(Some(store)),
        AuthStore::Corrupt(bytes) => {
            let path = preserve_corrupt(home, &bytes).map_err(|error| {
                io::Error::new(
                    error.kind(),
                    format!(
                        "cannot preserve corrupt auth.json in {}: {error}",
                        home.display()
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_bounded_copies_and_reuses_an_identical_copy_at_capacity() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let path = home.join("auth.json");
        let names: Vec<_> = corrupt_auth_store_names().collect();
        for (index, name) in names.iter().enumerate() {
            let bytes = [b'{', index as u8];
            fs::write(&path, bytes).expect("seed corrupt auth");
            assert!(read_for_credential_save(home).expect("preserve").is_none());
            assert_eq!(
                fs::read(home.join(name)).expect("read preserved copy"),
                bytes
            );
        }

        fs::write(&path, b"{one-too-many").expect("seed new corruption");
        let err = read_for_credential_save(home).expect_err("all slots occupied");
        assert!(
            err.to_string()
                .contains("all 8 corrupt auth backup slots are occupied")
        );
        assert_eq!(fs::read(&path).expect("original bytes"), b"{one-too-many");
        for (index, name) in names.iter().enumerate() {
            assert_eq!(
                fs::read(home.join(name)).expect("read preserved copy"),
                [b'{', index as u8]
            );
        }

        fs::write(&path, [b'{', 1]).expect("repeat a numbered corruption");
        assert!(
            read_for_credential_save(home)
                .expect("reuse at capacity")
                .is_none()
        );
        assert_eq!(
            fs::read_dir(home).expect("list copies").count(),
            names.len() + 1
        );
    }
}
