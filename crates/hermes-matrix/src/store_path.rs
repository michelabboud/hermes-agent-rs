//! Session-store path guard: pickle/store import-or-rebootstrap.
//!
//! Hard constraint 1 guard: the Matrix session store may only live inside
//! the caller's own profile home, and a path named `state.db` or
//! `credentials.db` (the Hermes gateway/secrets databases) is rejected
//! outright, whatever directory it is in. This crate never opens, migrates,
//! or deletes the file itself; it only validates the path and reports
//! whether an existing Rust-format (SQLite) store can be imported or the
//! caller must rebootstrap a fresh one. Python/mautrix pickle stores are
//! deliberately *not* imported — they are not vodozemac/SQLite format, so
//! they yield [`SessionStorePlan::Rebootstrap`], and the caller decides
//! what to do with the old file (this crate never deletes it).

use std::path::{Component, Path, PathBuf};

/// SQLite database magic header (`SQLite format 3\0`).
const SQLITE_MAGIC: &[u8] = b"SQLite format 3\0";
/// File names this crate will never treat as its own store (constraint 1).
const FORBIDDEN_FILE_NAMES: &[&str] = &["state.db", "credentials.db"];

/// Why a session-store path was rejected.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum StatePathError {
    /// The file name is `state.db` or `credentials.db`.
    #[error(
        "refusing forbidden database file name {0:?}: Matrix store paths must never name a shared Hermes database"
    )]
    ForbiddenFileName(String),
    /// The path escapes (or is not inside) the caller's profile home.
    #[error("session store path {path:?} is not inside profile home {home:?}")]
    OutsideProfileHome {
        /// The rejected store path.
        path: PathBuf,
        /// The profile home it must stay inside.
        home: PathBuf,
    },
    /// The path *is* the profile home (or otherwise names no file).
    #[error("session store path {0:?} does not name a file inside the profile home")]
    NotAFilePath(PathBuf),
    /// The existing path is a directory.
    #[error("session store path {0:?} is a directory")]
    IsDirectory(PathBuf),
    /// Reading the existing store header failed.
    #[error("cannot read session store {path:?}: {detail}")]
    Io {
        /// The path that failed to read.
        path: PathBuf,
        /// The underlying OS error, rendered as text.
        detail: String,
    },
}

/// What the caller should do with a validated session-store path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionStorePlan {
    /// An existing Rust/SQLite-format store is present: open/import it.
    Import(PathBuf),
    /// No usable store exists (missing, empty, or a foreign format such as
    /// a Python pickle): start fresh at this path. Nothing was deleted.
    Rebootstrap(PathBuf),
}

/// Validate that `path` is an acceptable Matrix session-store path inside
/// `profile_home`, and return the normalized absolute path.
///
/// Rules: file name must not be `state.db`/`credentials.db`
/// (case-insensitive); the normalized path must lie strictly inside the
/// normalized profile home. Relative store paths are resolved against the
/// profile home; `..` components are normalized lexically before the
/// containment check, so escapes are rejected rather than followed.
pub fn validate_state_path(path: &Path, profile_home: &Path) -> Result<PathBuf, StatePathError> {
    if let Some(name) = path.file_name().and_then(|n| n.to_str())
        && FORBIDDEN_FILE_NAMES
            .iter()
            .any(|f| f.eq_ignore_ascii_case(name))
    {
        return Err(StatePathError::ForbiddenFileName(name.to_owned()));
    }
    let home = absolutize(profile_home);
    let candidate = if path.is_absolute() {
        absolutize(path)
    } else {
        absolutize(&home.join(path))
    };
    if candidate == home {
        return Err(StatePathError::NotAFilePath(candidate));
    }
    if !candidate.starts_with(&home) {
        return Err(StatePathError::OutsideProfileHome {
            path: candidate,
            home,
        });
    }
    Ok(candidate)
}

/// Validate `path` (see [`validate_state_path`]) and decide import vs
/// rebootstrap by inspecting an existing file's header. A missing or empty
/// file, or a file that is not a SQLite store (e.g. a legacy mautrix
/// pickle-format store), plans a rebootstrap. This function never writes
/// or deletes anything.
pub fn resolve_session_store(
    path: &Path,
    profile_home: &Path,
) -> Result<SessionStorePlan, StatePathError> {
    let validated = validate_state_path(path, profile_home)?;
    if validated.is_dir() {
        return Err(StatePathError::IsDirectory(validated));
    }
    if !validated.exists() {
        return Ok(SessionStorePlan::Rebootstrap(validated));
    }
    use std::io::Read;
    let mut header = [0u8; 16];
    let mut file = std::fs::File::open(&validated).map_err(|e| StatePathError::Io {
        path: validated.clone(),
        detail: e.to_string(),
    })?;
    let read = file.read(&mut header[..]).map_err(|e| StatePathError::Io {
        path: validated.clone(),
        detail: e.to_string(),
    })?;
    if read == SQLITE_MAGIC.len() && &header[..] == SQLITE_MAGIC {
        Ok(SessionStorePlan::Import(validated))
    } else {
        Ok(SessionStorePlan::Rebootstrap(validated))
    }
}

/// Make a path absolute and normalize `.`/`..` lexically (no filesystem
/// access, no symlink resolution).
fn absolutize(path: &Path) -> PathBuf {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("/"))
            .join(path)
    };
    let mut out = PathBuf::new();
    for comp in absolute.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn accepts_paths_inside_profile_home() {
        let home = Path::new("/tmp/hermes-test-profile");
        let store = home.join("matrix").join("crypto.db");
        assert_eq!(validate_state_path(&store, home).unwrap(), store);
        // Relative paths resolve against the profile home.
        assert_eq!(
            validate_state_path(Path::new("matrix/crypto.db"), home).unwrap(),
            home.join("matrix").join("crypto.db")
        );
        // `.` and internal `..` that stay inside are normalized away.
        assert_eq!(
            validate_state_path(
                Path::new("/tmp/hermes-test-profile/matrix/../matrix/crypto.db"),
                home
            )
            .unwrap(),
            store
        );
    }

    #[test]
    fn rejects_forbidden_file_names_anywhere() {
        let home = Path::new("/tmp/hermes-test-profile");
        for name in [
            "state.db",
            "STATE.DB",
            "State.Db",
            "credentials.db",
            "CREDENTIALS.DB",
        ] {
            let p = home.join("matrix").join(name);
            assert!(
                matches!(
                    validate_state_path(&p, home),
                    Err(StatePathError::ForbiddenFileName(_))
                ),
                "{name}"
            );
            // Even outside the profile home, the name guard fires (it is
            // checked first).
            let outside = Path::new("/etc").join(name);
            assert!(matches!(
                validate_state_path(&outside, home),
                Err(StatePathError::ForbiddenFileName(_))
            ));
        }
    }

    #[test]
    fn rejects_paths_outside_profile_home() {
        let home = Path::new("/tmp/hermes-test-profile");
        for p in [
            "/tmp/other/crypto.db",
            "/tmp/hermes-test-profile-evil/crypto.db",
            "/tmp/hermes-test-profile/../escape/crypto.db",
            "/tmp/crypto.db",
            "/crypto.db",
        ] {
            assert!(
                matches!(
                    validate_state_path(Path::new(p), home),
                    Err(StatePathError::OutsideProfileHome { .. })
                ),
                "{p}"
            );
        }
        // `..` escape via a relative path.
        assert!(matches!(
            validate_state_path(Path::new("../crypto.db"), home),
            Err(StatePathError::OutsideProfileHome { .. })
        ));
        // The profile home itself names no file.
        assert!(matches!(
            validate_state_path(home, home),
            Err(StatePathError::NotAFilePath(_))
        ));
    }

    #[test]
    fn import_or_rebootstrap_by_header() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let store_dir = home.join("matrix");
        std::fs::create_dir_all(&store_dir).unwrap();

        // Missing file -> rebootstrap at the validated path.
        let missing = store_dir.join("crypto.db");
        assert_eq!(
            resolve_session_store(&missing, home).unwrap(),
            SessionStorePlan::Rebootstrap(missing.clone())
        );

        // SQLite-format file -> import.
        let mut f = std::fs::File::create(&missing).unwrap();
        f.write_all(SQLITE_MAGIC).unwrap();
        f.write_all(&[0u8; 100]).unwrap();
        drop(f);
        assert_eq!(
            resolve_session_store(&missing, home).unwrap(),
            SessionStorePlan::Import(missing.clone())
        );

        // Foreign format (e.g. legacy pickle bytes) -> rebootstrap, and
        // the file is left exactly as it was (never deleted/rewritten).
        let mut f = std::fs::File::create(&missing).unwrap();
        f.write_all(b"\x80\x04pickle-bytes").unwrap();
        drop(f);
        let before = std::fs::read(&missing).unwrap();
        assert_eq!(
            resolve_session_store(&missing, home).unwrap(),
            SessionStorePlan::Rebootstrap(missing.clone())
        );
        assert_eq!(std::fs::read(&missing).unwrap(), before);

        // Empty file -> rebootstrap.
        std::fs::write(&missing, b"").unwrap();
        assert_eq!(
            resolve_session_store(&missing, home).unwrap(),
            SessionStorePlan::Rebootstrap(missing)
        );
    }

    #[test]
    fn resolve_rejects_directory_and_forbidden_names() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let subdir = home.join("matrix");
        std::fs::create_dir_all(&subdir).unwrap();
        assert!(matches!(
            resolve_session_store(&subdir, home),
            Err(StatePathError::IsDirectory(_))
        ));
        assert!(matches!(
            resolve_session_store(&home.join("state.db"), home),
            Err(StatePathError::ForbiddenFileName(_))
        ));
        assert!(matches!(
            resolve_session_store(&home.join("credentials.db"), home),
            Err(StatePathError::ForbiddenFileName(_))
        ));
    }
}
