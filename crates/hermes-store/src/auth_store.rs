//! Read the profile auth store and preserve corrupt data under the shared
//! configuration write lock.

use std::fs::{self, OpenOptions};
use std::io::{self, Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::Value;

pub const CORRUPT_AUTH_STORE_NAME: &str = "auth.json.corrupt";
pub const CORRUPT_AUTH_STORE_PREFIX: &str = "auth.json.corrupt.";
pub const CORRUPT_AUTH_STORE_TEMP_PREFIX: &str = "auth.json.corrupt.tmp-";
const MAX_CORRUPT_AUTH_COPIES: usize = 8;
const AUTH_OBJECT_SECTIONS: &[&str] = &["providers", "credential_pool"];
// Codex saves can update pool entries when they are present as an array, but
// otherwise preserve the pool as it was, even if it is malformed.
const CODEX_OBJECT_SECTIONS: &[&str] = &["providers"];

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

fn read(home: &Path, object_sections: &[&str]) -> io::Result<AuthStore> {
    let path = home.join("auth.json");
    let mut file = match crate::portability::open_regular_file_no_follow(&path) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(AuthStore::Missing),
        Err(error) => return Err(error),
    };
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)?;
    match serde_json::from_slice::<Value>(&bytes) {
        Ok(Value::Object(mut store)) => {
            for &section in object_sections {
                match store.get(section) {
                    Some(Value::Null) => {
                        store.remove(section);
                    }
                    None | Some(Value::Object(_)) => {}
                    Some(_) => {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("auth.json section {section} must be a JSON object"),
                        ));
                    }
                }
            }
            Ok(AuthStore::Valid(Value::Object(store)))
        }
        _ => Ok(AuthStore::Corrupt(bytes)),
    }
}

/// Read the store for updates that do not write new credentials.
/// The caller must hold the profile writer lock.
pub fn read_for_update(home: &Path) -> io::Result<Option<Value>> {
    read_existing(home, AUTH_OBJECT_SECTIONS)
}

/// Read a Codex refresh candidate without modifying the store. Also used to
/// recheck the store under the profile writer lock before installing tokens.
pub fn read_for_codex_refresh(home: &Path) -> io::Result<Option<Value>> {
    read_existing(home, CODEX_OBJECT_SECTIONS)
}

/// Read the refresh token of a Codex provider state. If a login explicitly
/// has no nested refresh token, any top-level alias belongs to an older grant.
pub fn codex_refresh_token(state: &Value) -> Option<&str> {
    const FIELDS: &[&str] = &["refresh_token", "refreshToken"];
    let source = state
        .get("tokens")
        .filter(|tokens| FIELDS.iter().any(|field| tokens.get(*field).is_some()))
        .unwrap_or(state);
    FIELDS.iter().find_map(|field| {
        source
            .get(*field)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|token| !token.is_empty())
    })
}

fn read_existing(home: &Path, object_sections: &[&str]) -> io::Result<Option<Value>> {
    match read(home, object_sections)? {
        AuthStore::Missing => Ok(None),
        AuthStore::Valid(store) => Ok(Some(store)),
        AuthStore::Corrupt(_) => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "auth.json must contain a JSON object",
        )),
    }
}

#[cfg(unix)]
fn has_private_copy_mode(meta: &fs::Metadata) -> bool {
    use std::os::unix::fs::PermissionsExt as _;
    meta.permissions().mode() & 0o7777 == 0o600
}

fn preserved_copy_matches(path: &Path, bytes: &[u8]) -> io::Result<bool> {
    #[cfg(unix)]
    {
        let meta = fs::symlink_metadata(path)?;
        if meta.is_file() && !has_private_copy_mode(&meta) {
            // An occupied slot may be unreadable, so check before opening it.
            return Ok(false);
        }
    }
    let mut existing = crate::portability::open_regular_file_no_follow(path)?;
    let meta = existing.metadata()?;
    #[cfg(unix)]
    if !has_private_copy_mode(&meta) {
        return Ok(false);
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
/// Refuse malformed sections in an object, which may contain usable credentials.
/// The caller must hold the profile writer lock through the subsequent save.
pub fn read_for_credential_save(home: &Path) -> io::Result<Option<Value>> {
    read_for_save(home, AUTH_OBJECT_SECTIONS)
}

/// Read for a Codex credential save under the profile writer lock, preserving
/// undecodable stores the same way as other credential saves.
pub fn read_for_codex_save(home: &Path) -> io::Result<Option<Value>> {
    read_for_save(home, CODEX_OBJECT_SECTIONS)
}

fn read_for_save(home: &Path, object_sections: &[&str]) -> io::Result<Option<Value>> {
    match read(home, object_sections)? {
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
    fn auth_readers_treat_null_sections_as_absent() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let path = home.join("auth.json");
        for original in [
            serde_json::json!({"providers": null, "credential_pool": null, "version": 1}),
            serde_json::json!({"providers": null, "credential_pool": {"openai": []}, "version": 1}),
            serde_json::json!({"providers": {"openai": {}}, "credential_pool": null, "version": 1}),
        ] {
            let bytes = original.to_string();
            fs::write(&path, &bytes).expect("seed auth");
            for read in [read_for_update, read_for_credential_save] {
                let loaded = read(home).expect("read auth").expect("existing store");
                for section in ["providers", "credential_pool"] {
                    assert_eq!(
                        loaded.get(section),
                        original.get(section).filter(|v| !v.is_null())
                    );
                }
                assert_eq!(loaded["version"], 1);
            }
            assert_eq!(fs::read(&path).unwrap(), bytes.as_bytes());
            assert!(!home.join(CORRUPT_AUTH_STORE_NAME).exists());
        }
    }

    #[test]
    fn auth_writers_refuse_to_replace_malformed_sections() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let path = home.join("auth.json");
        for section in ["providers", "credential_pool"] {
            let original = format!(r#"{{"{section}": [{{"recoverable": true}}]}}"#);
            fs::write(&path, &original).expect("seed malformed section");

            for read in [read_for_update, read_for_credential_save] {
                let error = read(home).expect_err("refuse malformed auth section");
                assert_eq!(error.kind(), io::ErrorKind::InvalidData);
                assert!(error.to_string().contains(section));
                assert_eq!(fs::read(&path).unwrap(), original.as_bytes());
                assert!(!home.join(CORRUPT_AUTH_STORE_NAME).exists());
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn skips_numbered_copies_with_other_modes_even_when_bytes_match() {
        use std::os::unix::fs::PermissionsExt as _;
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let auth = home.join("auth.json");
        let first = home.join(CORRUPT_AUTH_STORE_NAME);
        let nonprivate = home.join("auth.json.corrupt.1");
        let unreadable = home.join("auth.json.corrupt.2");
        let next = home.join("auth.json.corrupt.3");
        let original = b"invalid auth fixture";
        let mode = |path: &Path| fs::metadata(path).unwrap().permissions().mode() & 0o7777;
        fs::write(&auth, b"earlier invalid auth fixture").unwrap();
        assert!(read_for_credential_save(home).unwrap().is_none());
        fs::write(&nonprivate, original).unwrap();
        fs::set_permissions(&nonprivate, fs::Permissions::from_mode(0o644)).unwrap();
        fs::write(&unreadable, original).unwrap();
        let mut before_chmod = fs::File::open(&unreadable).unwrap();
        fs::set_permissions(&unreadable, fs::Permissions::from_mode(0o000)).unwrap();
        fs::write(&auth, original).unwrap();

        assert!(read_for_credential_save(home).unwrap().is_none());

        assert_eq!(fs::read(&first).unwrap(), b"earlier invalid auth fixture");
        assert_eq!(fs::read(&nonprivate).unwrap(), original);
        assert_eq!(mode(&nonprivate), 0o644);
        let mut still_present = Vec::new();
        before_chmod.read_to_end(&mut still_present).unwrap();
        assert_eq!(still_present, original);
        assert_eq!(mode(&unreadable), 0o000);
        assert_eq!(fs::read(&next).unwrap(), original);
        assert_eq!(mode(&next), 0o600);
    }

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
