//! MD5 manifests, dual-read (Python `tools/skills_sync.py`).
//!
//! The bundled-skills manifest (`.bundled_manifest`) is newline text:
//! v2 lines are `name:hash`, legacy v1 lines are a bare `name` (empty
//! hash, migrated on next sync). [`Manifest::read`] accepts both;
//! [`Manifest::write`] always emits sorted v2. Hashes are
//! [`dir_hash`] values (MD5 over sorted package file paths + contents,
//! runtime caches excluded) for Python byte-compatibility — MD5 here is
//! a change detector for skill packages, never a security primitive.
//! Single-file [`file_md5_hex`] covers `verify on load` for one file.

use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};

use md5::{Digest, Md5};

use crate::SkillsError;
use crate::atomic_write;
use crate::io_err;

/// Dirs whose contents are disposable runtime state (`_RUNTIME_CACHE_DIRS`).
pub const RUNTIME_CACHE_DIRS: &[&str] =
    &["__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"];

/// The bundled manifest: `{skill_name: origin_hash}`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Manifest {
    entries: BTreeMap<String, String>,
}

impl Manifest {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn entries(&self) -> &BTreeMap<String, String> {
        &self.entries
    }

    pub fn get(&self, name: &str) -> Option<&str> {
        self.entries.get(name).map(String::as_str)
    }

    pub fn insert(&mut self, name: impl Into<String>, hash: impl Into<String>) {
        self.entries.insert(name.into(), hash.into());
    }

    /// Dual-read a manifest file: v2 `name:hash` and legacy v1 bare
    /// `name` (empty hash). A missing file reads as empty (Python parity);
    /// a UTF-8 BOM is tolerated. Blank lines are skipped.
    pub fn read(path: &Path) -> Result<Self, SkillsError> {
        if !path.exists() {
            return Ok(Self::new());
        }
        let text = std::fs::read_to_string(path).map_err(|e| io_err(path, e))?;
        let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
        let mut manifest = Self::new();
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            match line.split_once(':') {
                Some((name, hash)) => {
                    manifest.insert(name.trim(), hash.trim());
                }
                None => {
                    manifest.insert(line, "");
                }
            }
        }
        Ok(manifest)
    }

    /// Atomically write sorted v2 `name:hash\n` lines (tempfile + rename).
    pub fn write(&self, path: &Path) -> Result<(), SkillsError> {
        let mut data = String::new();
        for (name, hash) in &self.entries {
            data.push_str(&format!("{name}:{hash}\n"));
        }
        atomic_write(path, data.as_bytes())
    }
}

fn hex_digest(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

/// MD5 hex of one file's bytes.
pub fn file_md5_hex(path: &Path) -> Result<String, SkillsError> {
    let mut file = std::fs::File::open(path).map_err(|e| io_err(path, e))?;
    let mut hasher = Md5::new();
    let mut buf = [0u8; 8192];
    loop {
        let n = file.read(&mut buf).map_err(|e| io_err(path, e))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex_digest(hasher.finalize().as_slice()))
}

/// Verify a file against an expected MD5 hex digest. `false` on any IO
/// error or mismatch (fail closed, never panics).
pub fn verify_file_md5(path: &Path, expected_hex: &str) -> bool {
    file_md5_hex(path).is_ok_and(|h| h.eq_ignore_ascii_case(expected_hex.trim()))
}

/// Python `_is_runtime_cache` for a skill-relative path: any parent
/// component in [`RUNTIME_CACHE_DIRS`], or a `.pyc`/`.pyo` file with a
/// sibling `.py` source.
pub fn is_runtime_cache(relative: &Path, sibling_py_exists: bool) -> bool {
    let parts: Vec<_> = relative.components().collect();
    for comp in &parts[..parts.len().saturating_sub(1)] {
        if RUNTIME_CACHE_DIRS.contains(&comp.as_os_str().to_string_lossy().as_ref()) {
            return true;
        }
    }
    match relative.extension().and_then(|e| e.to_str()) {
        Some("pyc" | "pyo") => sibling_py_exists,
        _ => false,
    }
}

fn collect_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), SkillsError> {
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let rd = std::fs::read_dir(&d).map_err(|e| io_err(&d, e))?;
        for entry in rd.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.is_file() {
                out.push(path);
            }
        }
    }
    Ok(())
}

/// Python `dir_hash`: MD5 over, for each file sorted by path (runtime
/// caches excluded), the relative path bytes then the file bytes.
/// Relative paths join components with `/` (the Python `str(Path)` form
/// on POSIX; identical on Unix targets).
pub fn dir_hash(directory: &Path) -> Result<String, SkillsError> {
    dir_hash_impl(directory, false)
}

/// [`dir_hash`] including runtime-cache files (Python's legacy exact
/// pre-filter origin match).
pub fn dir_hash_including_runtime_cache(directory: &Path) -> Result<String, SkillsError> {
    dir_hash_impl(directory, true)
}

fn dir_hash_impl(directory: &Path, include_runtime_cache: bool) -> Result<String, SkillsError> {
    let mut files = Vec::new();
    if directory.is_dir() {
        collect_files(directory, &mut files)?;
    }
    files.sort();
    let mut hasher = Md5::new();
    for fpath in files {
        let Ok(rel) = fpath.strip_prefix(directory) else {
            continue;
        };
        if !include_runtime_cache {
            let sibling_py = matches!(
                rel.extension().and_then(|e| e.to_str()),
                Some("pyc" | "pyo")
            ) && directory.join(rel.with_extension("py")).is_file();
            if is_runtime_cache(rel, sibling_py) {
                continue;
            }
        }
        let rel_str = rel
            .components()
            .map(|c| c.as_os_str().to_string_lossy().into_owned())
            .collect::<Vec<_>>()
            .join("/");
        hasher.update(rel_str.as_bytes());
        let bytes = std::fs::read(&fpath).map_err(|e| io_err(&fpath, e))?;
        hasher.update(&bytes);
    }
    Ok(hex_digest(hasher.finalize().as_slice()))
}

/// Verify a skill directory against an expected [`dir_hash`] hex digest.
/// `false` on IO error or mismatch.
pub fn verify_dir_hash(directory: &Path, expected_hex: &str) -> bool {
    dir_hash(directory).is_ok_and(|h| h.eq_ignore_ascii_case(expected_hex.trim()))
}
