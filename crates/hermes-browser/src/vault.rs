//! Profile vault: confines every browser user-data directory to the
//! caller-provided home path.
//!
//! The caller owns home resolution (in the merged tree that is
//! `hermes-home`'s profile home); this crate never resolves `~/.hermes`
//! itself and never touches Python live files. Any path that is not
//! lexically (and, when it exists, canonically) under the home is
//! refused, as is any path naming another component's database
//! (`state.db`, `credentials.db`, `cron.db`, `metrics.db`) — this crate
//! owns no database at all (hard constraint 1), so those names can only
//! be a wiring mistake.

use std::path::{Component, Path, PathBuf};

/// Database filenames owned by sibling crates. Refused anywhere in a
/// vault path so a misconfigured profile can never point the browser
/// (or a future store) at a foreign DB.
pub const FOREIGN_DB_NAMES: [&str; 4] = ["state.db", "credentials.db", "cron.db", "metrics.db"];

/// Chromium's DevTools endpoint file, written inside the user-data dir.
pub const DEVTOOLS_FILE: &str = "DevToolsActivePort";
/// Chromium stderr log name inside the user-data dir (Python parity).
pub const CHROMIUM_LOG: &str = "hermes-chromium.log";

/// Errors from vault confinement checks. Carries the offending path for
/// operator diagnostics but never file contents.
#[derive(Debug, thiserror::Error)]
pub enum VaultError {
    #[error("home path must be absolute: {0}")]
    RelativeHome(PathBuf),
    #[error("path {path} is outside the vault home {home}")]
    OutsideHome { path: PathBuf, home: PathBuf },
    #[error("path {0} names a database owned by another component; refusing")]
    ForeignDatabase(PathBuf),
    #[error("invalid profile segment {name:?}: {reason}")]
    InvalidName { name: String, reason: String },
    #[error("creating directory {path}: {source}")]
    CreateDir {
        path: PathBuf,
        source: std::io::Error,
    },
}

/// A home-confined view of the browser profile tree:
/// `<home>/browser/<name>/…`.
#[derive(Debug, Clone)]
pub struct ProfileVault {
    home: PathBuf,
}

impl ProfileVault {
    /// Create a vault rooted at `home` (the caller's profile home).
    /// The path is normalised lexically; it must be absolute. The
    /// directory need not exist yet.
    pub fn new(home: impl AsRef<Path>) -> Result<Self, VaultError> {
        let home = home.as_ref();
        if !home.is_absolute() {
            return Err(VaultError::RelativeHome(home.to_path_buf()));
        }
        Ok(Self {
            home: normalize_lexical(home),
        })
    }

    /// The normalised vault home.
    pub fn home(&self) -> &Path {
        &self.home
    }

    /// `<home>/browser/<name>` for a validated single-segment name.
    pub fn user_data_dir(&self, name: &str) -> Result<PathBuf, VaultError> {
        validate_segment(name)?;
        let dir = self.home.join("browser").join(name);
        self.assert_confined(&dir)?;
        Ok(dir)
    }

    /// `<dir>/DevToolsActivePort` after confinement checks on `dir`.
    pub fn devtools_port_path(&self, user_data_dir: &Path) -> Result<PathBuf, VaultError> {
        self.assert_confined(user_data_dir)?;
        Ok(user_data_dir.join(DEVTOOLS_FILE))
    }

    /// `<dir>/hermes-chromium.log` after confinement checks on `dir`.
    pub fn chromium_log_path(&self, user_data_dir: &Path) -> Result<PathBuf, VaultError> {
        self.assert_confined(user_data_dir)?;
        Ok(user_data_dir.join(CHROMIUM_LOG))
    }

    /// Refuse any path that is relative, names a foreign database, or
    /// escapes the vault home — lexically first, then by canonical path
    /// when the path exists (symlink escapes).
    pub fn assert_confined(&self, path: &Path) -> Result<(), VaultError> {
        if !path.is_absolute() {
            return Err(VaultError::OutsideHome {
                path: path.to_path_buf(),
                home: self.home.clone(),
            });
        }
        for component in path.components() {
            if let Component::Normal(name) = component
                && let Some(name) = name.to_str()
                && FOREIGN_DB_NAMES
                    .iter()
                    .any(|db| db.eq_ignore_ascii_case(name))
            {
                return Err(VaultError::ForeignDatabase(path.to_path_buf()));
            }
        }
        let normalized = normalize_lexical(path);
        if !normalized.starts_with(&self.home) {
            return Err(VaultError::OutsideHome {
                path: path.to_path_buf(),
                home: self.home.clone(),
            });
        }
        // Symlink escape: when the path exists, its canonical form must
        // stay under the canonical home (when the home exists too).
        if path.exists()
            && let (Ok(canon_path), Ok(canon_home)) = (
                std::fs::canonicalize(path),
                std::fs::canonicalize(&self.home),
            )
            && !canon_path.starts_with(&canon_home)
        {
            return Err(VaultError::OutsideHome {
                path: path.to_path_buf(),
                home: self.home.clone(),
            });
        }
        Ok(())
    }

    /// Create `dir` (with parents) after confinement checks, with
    /// owner-only permissions on Unix. Returns the normalised path.
    pub fn ensure_dir(&self, dir: &Path) -> Result<PathBuf, VaultError> {
        self.assert_confined(dir)?;
        std::fs::create_dir_all(dir).map_err(|source| VaultError::CreateDir {
            path: dir.to_path_buf(),
            source,
        })?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700));
        }
        Ok(normalize_lexical(dir))
    }
}

/// Validate one path segment for a profile/session name: no separators,
/// no traversal, no leading dot, `[A-Za-z0-9][A-Za-z0-9._-]{0,63}`.
pub fn validate_segment(name: &str) -> Result<(), VaultError> {
    let invalid = |reason: &str| VaultError::InvalidName {
        name: name.to_owned(),
        reason: reason.to_owned(),
    };
    if name.is_empty() {
        return Err(invalid("name must not be empty"));
    }
    if name.len() > 64 {
        return Err(invalid("name exceeds 64 characters"));
    }
    if name.contains('/') || name.contains('\\') {
        return Err(invalid("name must not contain path separators"));
    }
    if name == "." || name == ".." {
        return Err(invalid("name must not be a traversal segment"));
    }
    let mut chars = name.chars();
    let first = chars.next().expect("non-empty checked above");
    if !first.is_ascii_alphanumeric() {
        return Err(invalid("name must start with [A-Za-z0-9]"));
    }
    if !chars.all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '_' || c == '-') {
        return Err(invalid("name must match [A-Za-z0-9._-]"));
    }
    if FOREIGN_DB_NAMES
        .iter()
        .any(|db| db.eq_ignore_ascii_case(name))
    {
        return Err(VaultError::ForeignDatabase(PathBuf::from(name)));
    }
    Ok(())
}

/// Lexical normalisation: fold `.` away and resolve `..` against prior
/// normal components without touching the filesystem. For absolute
/// paths a `..` at the root is dropped (POSIX lexical resolution).
pub fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::RootDir => out.push(Path::new("/")),
            Component::Prefix(p) => out.push(p.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                let last_is_normal =
                    matches!(out.components().next_back(), Some(Component::Normal(_)));
                if last_is_normal {
                    out.pop();
                } else if !path.is_absolute() {
                    out.push("..");
                }
            }
            Component::Normal(name) => out.push(name),
        }
    }
    if out.as_os_str().is_empty() {
        out.push(".");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn user_data_dir_sits_under_home_browser() {
        let v = ProfileVault::new("/tmp/hermes-home").unwrap();
        assert_eq!(
            v.user_data_dir("sess1").unwrap(),
            PathBuf::from("/tmp/hermes-home/browser/sess1")
        );
        assert_eq!(
            v.devtools_port_path(Path::new("/tmp/hermes-home/browser/sess1"))
                .unwrap(),
            PathBuf::from("/tmp/hermes-home/browser/sess1/DevToolsActivePort")
        );
    }

    #[test]
    fn relative_home_is_refused() {
        assert!(matches!(
            ProfileVault::new("relative/home"),
            Err(VaultError::RelativeHome(_))
        ));
        assert!(ProfileVault::new("").is_err());
    }

    #[test]
    fn foreign_paths_are_refused() {
        let v = ProfileVault::new("/tmp/hermes-home").unwrap();
        for p in [
            "/etc/chromium",
            "/tmp/other/browser/x",
            "/tmp/hermes-home-evil/x",
            "/tmp/hermes-home/../escape",
            "browser/x",
        ] {
            assert!(
                v.assert_confined(Path::new(p)).is_err(),
                "must refuse {p:?}"
            );
        }
        assert!(
            v.assert_confined(Path::new("/tmp/hermes-home/browser/x"))
                .is_ok()
        );
        // .. that folds back inside is fine after normalisation.
        assert!(
            v.assert_confined(Path::new("/tmp/hermes-home/browser/../browser/x"))
                .is_ok()
        );
    }

    #[test]
    fn foreign_database_names_are_refused() {
        let v = ProfileVault::new("/tmp/hermes-home").unwrap();
        for db in FOREIGN_DB_NAMES {
            let p = format!("/tmp/hermes-home/browser/{db}");
            assert!(
                matches!(
                    v.assert_confined(Path::new(&p)),
                    Err(VaultError::ForeignDatabase(_))
                ),
                "must refuse {p}"
            );
            let nested = format!("/tmp/hermes-home/{db}/child");
            assert!(v.assert_confined(Path::new(&nested)).is_err());
        }
        assert!(matches!(
            v.user_data_dir("state.db"),
            Err(VaultError::ForeignDatabase(_))
        ));
    }

    #[test]
    fn invalid_segment_names_are_refused() {
        let v = ProfileVault::new("/tmp/hermes-home").unwrap();
        for name in [
            "", ".", "..", "../x", "a/b", "a\\b", "/abs", ".hidden", "a b", "a;b",
        ] {
            assert!(v.user_data_dir(name).is_err(), "must refuse {name:?}");
        }
        assert!(v.user_data_dir(&"x".repeat(65)).is_err());
        assert!(v.user_data_dir("ok-name_1.2").is_ok());
    }

    #[test]
    fn ensure_dir_creates_private_directory() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().join("home");
        let v = ProfileVault::new(&home).unwrap();
        let dir = v.user_data_dir("sess").unwrap();
        let made = v.ensure_dir(&dir).unwrap();
        assert!(made.is_dir());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&made).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o700);
        }
        // ensure_dir must not create outside the vault.
        assert!(
            v.ensure_dir(Path::new("/tmp/definitely-outside-hermes-browser"))
                .is_err()
        );
    }

    #[cfg(unix)]
    #[test]
    fn symlink_escape_is_refused() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path().join("home");
        let outside = tmp.path().join("outside");
        std::fs::create_dir_all(&home).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(
            outside.join("DevToolsActivePort"),
            "1234\n/devtools/browser/x",
        )
        .unwrap();
        std::os::unix::fs::symlink(&outside, home.join("link")).unwrap();
        let v = ProfileVault::new(&home).unwrap();
        let escaping = home.join("link").join("DevToolsActivePort");
        assert!(
            matches!(
                v.devtools_port_path(&home.join("link")),
                Err(VaultError::OutsideHome { .. })
            ),
            "canonical escape must be refused"
        );
        assert!(v.assert_confined(&escaping).is_err());
    }
}
