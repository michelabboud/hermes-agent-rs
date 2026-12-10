//! Per-file WAL-layout assert for a profile home.
//!
//! [`assert_db_layout`] walks a caller-provided directory (a
//! profile home, or a snapshot copy of one in a temp/work dir)
//! and verifies two things for every `*.db` file found:
//!
//! 1. The file is in WAL mode, decided from the first 100 header
//!    bytes only: bytes 0..16 must be the `SQLite format 3`
//!    magic, and the legacy read/write version bytes at offsets
//!    18 and 19 must both be 2 (WAL). Version 1 means the
//!    rollback-journal mode every hermes store forbids.
//! 2. The file sits at an expected own-home location for one of
//!    the Rust-owned databases (see [`OWNED_DB_LOCATIONS`] and
//!    [`OWNED_DB_PREFIXES`], from the plan's DB-ownership table).
//!    A `*.db` anywhere else — including a nested copy of an
//!    owned name such as `backup/state.db` — is foreign.
//!
//! This module never opens SQLite: it reads plain file bytes, so
//! it cannot create, checkpoint, or recover anything, and it is
//! safe to point at snapshot copies of files this crate does not
//! own. Live profile databases are the caller's responsibility;
//! tests build throwaway header fixtures in tempdirs.

use std::collections::BTreeMap;
use std::fmt;
use std::path::{Path, PathBuf};

/// Length of the SQLite database header.
pub const HEADER_LEN: usize = 100;
/// Magic string at header bytes 0..16.
pub const SQLITE_MAGIC: &[u8; 16] = b"SQLite format 3\x00";
/// Legacy file-format version byte value meaning WAL mode.
pub const WAL_VERSION: u8 = 2;

/// Exact owned locations, relative to a profile home, mapped to
/// the crate that owns the file.
pub const OWNED_DB_LOCATIONS: &[(&str, &str)] = &[
    ("state.db", "hermes-store"),
    ("metrics.db", "hermes-observe"),
    ("credentials.db", "hermes-secrets"),
    ("kanban.db", "hermes-kanban"),
    ("cron/cron.db", "hermes-cron"),
    ("discord/recovery.db", "hermes-discord"),
];

/// Owned directory prefixes, relative to a profile home. Every
/// `*.db` directly or nested under one of these directories
/// belongs to the mapped crate (gateway `api/` databases, the
/// matrix sync store, and cron's directory).
pub const OWNED_DB_PREFIXES: &[(&str, &str)] = &[
    ("api/", "hermes-gateway"),
    ("cron/", "hermes-cron"),
    ("discord/", "hermes-discord"),
    ("matrix/", "hermes-matrix"),
];

/// The owner crate for a profile-relative `.db` path, if the
/// location is an expected own-home location.
pub fn expected_owner(relative_path: &Path) -> Option<&'static str> {
    let rel = relative_path.to_string_lossy().replace('\\', "/");
    for (loc, owner) in OWNED_DB_LOCATIONS {
        if rel == *loc {
            return Some(owner);
        }
    }
    for (prefix, owner) in OWNED_DB_PREFIXES {
        if rel.starts_with(prefix) {
            return Some(owner);
        }
    }
    None
}

/// Read/write version bytes interpreted from a 100-byte header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DbHeader {
    pub read_version: u8,
    pub write_version: u8,
}

impl DbHeader {
    /// True when both version bytes say WAL.
    pub fn is_wal(&self) -> bool {
        self.read_version == WAL_VERSION && self.write_version == WAL_VERSION
    }
}

/// Parse the version bytes out of a header slice. Returns `None`
/// when the slice is shorter than the header or the magic does
/// not match; malformed input never panics.
pub fn parse_header(bytes: &[u8]) -> Option<DbHeader> {
    if bytes.len() < HEADER_LEN {
        return None;
    }
    if &bytes[0..16] != SQLITE_MAGIC {
        return None;
    }
    Some(DbHeader {
        read_version: bytes[18],
        write_version: bytes[19],
    })
}

/// One verified database file in a passing layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckedDb {
    pub path: PathBuf,
    /// Path relative to the asserted home directory.
    pub relative_path: PathBuf,
    /// Owning crate per [`expected_owner`].
    pub owner: String,
    pub header: DbHeader,
}

/// A passing layout: every `*.db` under the home was owned and
/// in WAL mode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DbLayoutReport {
    pub profile_home: PathBuf,
    pub checked: Vec<CheckedDb>,
}

/// One layout violation. [`assert_db_layout`] collects every
/// violation it finds instead of stopping at the first.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WalViolation {
    /// The asserted directory does not exist or is not a directory.
    MissingHome { path: PathBuf },
    /// A `*.db` file shorter than the 100-byte header.
    HeaderTooShort { path: PathBuf, len: u64 },
    /// A `*.db` file whose first 16 bytes are not the SQLite magic.
    BadMagic { path: PathBuf },
    /// A `*.db` file not in WAL mode (rollback journal, version 1).
    NotWal {
        path: PathBuf,
        read_version: u8,
        write_version: u8,
    },
    /// A `*.db` file outside every expected own-home location.
    ForeignLocation {
        path: PathBuf,
        relative_path: PathBuf,
    },
    /// A `-journal` sidecar: rollback-journal mode in active use.
    RollbackJournalSidecar { path: PathBuf },
    /// A symlinked `*.db` file or directory; never followed.
    Symlink { path: PathBuf },
    /// An I/O failure while walking or reading.
    Io { path: PathBuf, message: String },
}

impl fmt::Display for WalViolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            WalViolation::MissingHome { path } => {
                write!(
                    f,
                    "profile home {} is missing or not a directory",
                    path.display()
                )
            }
            WalViolation::HeaderTooShort { path, len } => {
                write!(
                    f,
                    "{}: {} bytes, shorter than a SQLite header",
                    path.display(),
                    len
                )
            }
            WalViolation::BadMagic { path } => {
                write!(
                    f,
                    "{}: not a SQLite database (bad header magic)",
                    path.display()
                )
            }
            WalViolation::NotWal {
                path,
                read_version,
                write_version,
            } => write!(
                f,
                "{}: not WAL mode (read version {}, write version {})",
                path.display(),
                read_version,
                write_version
            ),
            WalViolation::ForeignLocation {
                path,
                relative_path,
            } => write!(
                f,
                "{}: database at foreign location {}",
                path.display(),
                relative_path.display()
            ),
            WalViolation::RollbackJournalSidecar { path } => {
                write!(f, "{}: rollback-journal sidecar present", path.display())
            }
            WalViolation::Symlink { path } => {
                write!(f, "{}: symlink, not followed", path.display())
            }
            WalViolation::Io { path, message } => {
                write!(f, "{}: io error: {}", path.display(), message)
            }
        }
    }
}

/// All violations found by one [`assert_db_layout`] call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WalAssertError {
    pub violations: Vec<WalViolation>,
}

impl fmt::Display for WalAssertError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "db layout assert failed ({} violation(s)):",
            self.violations.len()
        )?;
        for v in &self.violations {
            write!(f, "\n  {v}")?;
        }
        Ok(())
    }
}

impl std::error::Error for WalAssertError {}

fn is_db_file(path: &Path) -> bool {
    path.extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("db"))
}

/// Read and parse one file's header by plain file IO. Never
/// opens SQLite.
fn read_header(path: &Path) -> Result<DbHeader, WalViolation> {
    use std::io::Read;
    let mut file = std::fs::File::open(path).map_err(|e| WalViolation::Io {
        path: path.to_path_buf(),
        message: e.to_string(),
    })?;
    let mut buf = vec![0u8; HEADER_LEN];
    let mut read = 0usize;
    while read < HEADER_LEN {
        match file.read(&mut buf[read..]) {
            Ok(0) => break,
            Ok(n) => read += n,
            Err(e) => {
                return Err(WalViolation::Io {
                    path: path.to_path_buf(),
                    message: e.to_string(),
                });
            }
        }
    }
    if read < HEADER_LEN {
        return Err(WalViolation::HeaderTooShort {
            path: path.to_path_buf(),
            len: read as u64,
        });
    }
    parse_header(&buf).ok_or_else(|| WalViolation::BadMagic {
        path: path.to_path_buf(),
    })
}

/// Assert the layout of `dir`: every `*.db` under it is WAL-mode
/// and at an expected own-home location. Returns the verified
/// files on success; on failure, every violation found.
pub fn assert_db_layout(dir: &Path) -> Result<DbLayoutReport, WalAssertError> {
    if !dir.is_dir() {
        return Err(WalAssertError {
            violations: vec![WalViolation::MissingHome {
                path: dir.to_path_buf(),
            }],
        });
    }
    let mut violations: Vec<WalViolation> = Vec::new();
    let mut checked: Vec<CheckedDb> = Vec::new();
    let mut stack: Vec<PathBuf> = vec![dir.to_path_buf()];
    // Deterministic order: process directory entries sorted.
    let mut by_path: BTreeMap<PathBuf, CheckedDb> = BTreeMap::new();

    while let Some(current) = stack.pop() {
        let entries = match std::fs::read_dir(&current) {
            Ok(rd) => rd,
            Err(e) => {
                violations.push(WalViolation::Io {
                    path: current.clone(),
                    message: e.to_string(),
                });
                continue;
            }
        };
        let mut paths: Vec<PathBuf> = Vec::new();
        for entry in entries {
            match entry {
                Ok(e) => paths.push(e.path()),
                Err(e) => violations.push(WalViolation::Io {
                    path: current.clone(),
                    message: e.to_string(),
                }),
            }
        }
        paths.sort();
        // Push in reverse so the smallest path is processed first.
        for path in paths.iter().rev() {
            let file_type = match std::fs::symlink_metadata(path) {
                Ok(m) => m.file_type(),
                Err(e) => {
                    violations.push(WalViolation::Io {
                        path: path.clone(),
                        message: e.to_string(),
                    });
                    continue;
                }
            };
            if file_type.is_symlink() {
                let name = path.file_name().unwrap_or_default().to_string_lossy();
                if is_db_file(path) || name.ends_with("-journal") {
                    violations.push(WalViolation::Symlink { path: path.clone() });
                }
                continue;
            }
            if file_type.is_dir() {
                stack.push(path.clone());
                continue;
            }
            let name = path.file_name().unwrap_or_default().to_string_lossy();
            if name.ends_with("-journal") {
                violations.push(WalViolation::RollbackJournalSidecar { path: path.clone() });
                continue;
            }
            if !is_db_file(path) {
                continue;
            }
            let relative = path
                .strip_prefix(dir)
                .unwrap_or(path.as_path())
                .to_path_buf();
            let owner = expected_owner(&relative);
            if owner.is_none() {
                violations.push(WalViolation::ForeignLocation {
                    path: path.clone(),
                    relative_path: relative.clone(),
                });
            }
            match read_header(path) {
                Ok(header) => {
                    if header.is_wal() {
                        if let Some(owner_name) = owner {
                            by_path.insert(
                                path.clone(),
                                CheckedDb {
                                    path: path.clone(),
                                    relative_path: relative,
                                    owner: owner_name.to_owned(),
                                    header,
                                },
                            );
                        }
                    } else {
                        violations.push(WalViolation::NotWal {
                            path: path.clone(),
                            read_version: header.read_version,
                            write_version: header.write_version,
                        });
                    }
                }
                Err(v) => violations.push(v),
            }
        }
    }

    checked.extend(by_path.into_values());
    if violations.is_empty() {
        Ok(DbLayoutReport {
            profile_home: dir.to_path_buf(),
            checked,
        })
    } else {
        Err(WalAssertError { violations })
    }
}
