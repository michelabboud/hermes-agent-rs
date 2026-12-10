//! Bundle manifest: a deterministic JSON inventory of bundle
//! files (`path`, `sha256`, `size`, `executable`) sorted by path.
//!
//! The manifest is built from a staged directory tree without
//! following symlinks (a symlinked file or directory is an error,
//! so a bundle can never smuggle content from outside its root).
//! Rendering is byte-stable for identical content: sorted paths,
//! fixed field order, no timestamps.

use crate::error::{InstallerError, InstallerResult};
use crate::transport::sha256_hex_reader;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

/// Current manifest schema version.
pub const MANIFEST_SCHEMA_VERSION: u32 = 1;

/// One inventoried file. `path` is relative to the bundle root and
/// always uses `/` separators.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ManifestFile {
    /// Relative POSIX path (`bin/hermes-gateway`).
    pub path: String,
    /// Lowercase hex sha256 of the file bytes.
    pub sha256: String,
    /// File size in bytes.
    pub size: u64,
    /// Unix any-execute-bit (always `false` off Unix).
    pub executable: bool,
}

/// A whole-bundle manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BundleManifest {
    /// Schema version; see [`MANIFEST_SCHEMA_VERSION`].
    pub schema_version: u32,
    /// Files sorted ascending by `path`, no duplicates.
    pub files: Vec<ManifestFile>,
}

impl BundleManifest {
    /// An empty manifest at the current schema version.
    pub fn new() -> Self {
        Self {
            schema_version: MANIFEST_SCHEMA_VERSION,
            files: Vec::new(),
        }
    }

    /// Render deterministic pretty JSON (trailing newline included).
    pub fn render_json(&self) -> InstallerResult<String> {
        let mut text = serde_json::to_string_pretty(self)
            .map_err(|e| InstallerError::Manifest(e.to_string()))?;
        text.push('\n');
        Ok(text)
    }

    /// Parse and validate a manifest: schema version gate, sorted
    /// unique paths, no absolute/traversal paths, sha256 shape.
    pub fn parse_json(text: &str) -> InstallerResult<Self> {
        let manifest: BundleManifest =
            serde_json::from_str(text).map_err(|e| InstallerError::Manifest(e.to_string()))?;
        if manifest.schema_version != MANIFEST_SCHEMA_VERSION {
            return Err(InstallerError::Manifest(format!(
                "unsupported schema_version {} (expected {MANIFEST_SCHEMA_VERSION})",
                manifest.schema_version
            )));
        }
        let mut seen = BTreeSet::new();
        let mut prev: Option<&str> = None;
        for file in &manifest.files {
            validate_manifest_path(&file.path)?;
            if !is_sha256_hex(&file.sha256) {
                return Err(InstallerError::Manifest(format!(
                    "file {} has malformed sha256 {:?}",
                    file.path, file.sha256
                )));
            }
            if !seen.insert(file.path.as_str()) {
                return Err(InstallerError::Manifest(format!(
                    "duplicate manifest path {:?}",
                    file.path
                )));
            }
            if let Some(p) = prev
                && file.path.as_str() <= p
            {
                return Err(InstallerError::Manifest(format!(
                    "manifest paths not sorted: {file:?} after {p:?}",
                    file = file.path
                )));
            }
            prev = Some(&file.path);
        }
        Ok(manifest)
    }
}

impl Default for BundleManifest {
    fn default() -> Self {
        Self::new()
    }
}

/// True iff `text` is exactly 64 lowercase/uppercase hex chars.
pub fn is_sha256_hex(text: &str) -> bool {
    text.len() == 64 && text.chars().all(|c| c.is_ascii_hexdigit())
}

/// A manifest path must be relative, `/`-separated, and free of
/// `.`/`..`/empty components and backslashes.
pub fn validate_manifest_path(path: &str) -> InstallerResult<()> {
    let bad = path.is_empty()
        || path.starts_with('/')
        || path.contains('\\')
        || path.chars().any(|c| c.is_control())
        || path
            .split('/')
            .any(|part| part.is_empty() || part == "." || part == "..");
    if bad {
        return Err(InstallerError::Manifest(format!(
            "unsafe manifest path {path:?}"
        )));
    }
    Ok(())
}

/// Build a manifest from the tree at `root`. Directories are
/// walked recursively; symlinks (file or directory) are rejected
/// rather than followed. The result is sorted by path.
pub fn build_manifest(root: &Path) -> InstallerResult<BundleManifest> {
    let root_meta = fs::symlink_metadata(root).map_err(InstallerError::Io)?;
    if !root_meta.is_dir() {
        return Err(InstallerError::Manifest(format!(
            "manifest root {root:?} is not a directory"
        )));
    }
    let mut files = Vec::new();
    let mut stack: Vec<(std::path::PathBuf, String)> = vec![(root.to_path_buf(), String::new())];
    while let Some((dir, prefix)) = stack.pop() {
        let mut entries: Vec<_> = fs::read_dir(&dir)
            .map_err(InstallerError::Io)?
            .collect::<Result<_, _>>()
            .map_err(InstallerError::Io)?;
        entries.sort_by_key(|e| e.file_name());
        for entry in entries {
            let name = entry.file_name().to_string_lossy().into_owned();
            let rel = if prefix.is_empty() {
                name
            } else {
                format!("{prefix}/{name}")
            };
            let meta = entry.metadata().map_err(InstallerError::Io)?;
            let ft = meta.file_type();
            if ft.is_symlink() {
                return Err(InstallerError::Manifest(format!(
                    "refusing to inventory symlink {rel:?}"
                )));
            } else if ft.is_dir() {
                stack.push((entry.path(), rel));
            } else if ft.is_file() {
                validate_manifest_path(&rel)?;
                let mut f = fs::File::open(entry.path()).map_err(InstallerError::Io)?;
                let sha256 = sha256_hex_reader(&mut f)?;
                files.push(ManifestFile {
                    path: rel,
                    sha256,
                    size: meta.len(),
                    executable: is_executable(&meta),
                });
            } else {
                return Err(InstallerError::Manifest(format!(
                    "unsupported entry type at {rel:?}"
                )));
            }
        }
    }
    files.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(BundleManifest {
        schema_version: MANIFEST_SCHEMA_VERSION,
        files,
    })
}

#[cfg(unix)]
fn is_executable(meta: &fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;
    meta.mode() & 0o111 != 0
}

#[cfg(not(unix))]
fn is_executable(_meta: &fs::Metadata) -> bool {
    false
}

/// Rebuild the manifest for `root` and compare: the first
/// differing/missing/extra path is reported. Ok(()) iff identical.
pub fn verify_manifest(manifest: &BundleManifest, root: &Path) -> InstallerResult<()> {
    let actual = build_manifest(root)?;
    if actual.schema_version != manifest.schema_version {
        return Err(InstallerError::Manifest(format!(
            "schema_version mismatch: manifest {}, tree {}",
            manifest.schema_version, actual.schema_version
        )));
    }
    let n = actual.files.len().max(manifest.files.len());
    for i in 0..n {
        match (manifest.files.get(i), actual.files.get(i)) {
            (Some(want), Some(got)) if want == got => {}
            (Some(want), Some(got)) => {
                return Err(InstallerError::Manifest(format!(
                    "file mismatch at {}: manifest sha256 {} size {}, tree sha256 {} size {}",
                    want.path, want.sha256, want.size, got.sha256, got.size
                )));
            }
            (Some(want), None) => {
                return Err(InstallerError::Manifest(format!(
                    "file {} present in manifest but missing from tree",
                    want.path
                )));
            }
            (None, Some(got)) => {
                return Err(InstallerError::Manifest(format!(
                    "file {} present in tree but missing from manifest",
                    got.path
                )));
            }
            (None, None) => break,
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_file(root: &Path, rel: &str, bytes: &[u8]) -> std::path::PathBuf {
        let path = root.join(rel);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("mkdir");
        }
        let mut f = fs::File::create(&path).expect("create");
        f.write_all(bytes).expect("write");
        path
    }

    #[test]
    fn build_is_sorted_deterministic_and_render_stable() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_file(dir.path(), "share/doc.txt", b"doc");
        write_file(dir.path(), "bin/hermes-gateway", b"#!/bin/sh\n");
        write_file(dir.path(), "lib/libx.so", b"ELF");

        let first = build_manifest(dir.path()).expect("build");
        let second = build_manifest(dir.path()).expect("rebuild");
        assert_eq!(first, second);
        assert_eq!(
            first.render_json().expect("render1"),
            second.render_json().expect("render2")
        );
        let paths: Vec<&str> = first.files.iter().map(|f| f.path.as_str()).collect();
        assert_eq!(
            paths,
            ["bin/hermes-gateway", "lib/libx.so", "share/doc.txt"]
        );
        assert_eq!(first.files[0].size, 10);
        verify_manifest(&first, dir.path()).expect("verify ok");
    }

    #[cfg(unix)]
    #[test]
    fn executable_bit_recorded() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().expect("tempdir");
        let p = write_file(dir.path(), "bin/tool", b"x");
        fs::set_permissions(&p, fs::Permissions::from_mode(0o755)).expect("chmod");
        let q = write_file(dir.path(), "share/data", b"y");
        fs::set_permissions(&q, fs::Permissions::from_mode(0o644)).expect("chmod");
        let m = build_manifest(dir.path()).expect("build");
        assert!(
            m.files
                .iter()
                .find(|f| f.path == "bin/tool")
                .expect("tool")
                .executable
        );
        assert!(
            !m.files
                .iter()
                .find(|f| f.path == "share/data")
                .expect("data")
                .executable
        );
    }

    #[test]
    fn verify_detects_tamper_missing_and_extra() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_file(dir.path(), "bin/tool", b"original");
        let m = build_manifest(dir.path()).expect("build");
        verify_manifest(&m, dir.path()).expect("ok before tamper");

        write_file(dir.path(), "bin/tool", b"tampered!");
        let err = verify_manifest(&m, dir.path()).expect_err("tamper detected");
        assert!(err.to_string().contains("bin/tool"), "{err}");

        write_file(dir.path(), "bin/tool", b"original");
        write_file(dir.path(), "share/extra.txt", b"extra");
        assert!(verify_manifest(&m, dir.path()).is_err());

        fs::remove_file(dir.path().join("share/extra.txt")).expect("rm extra");
        fs::remove_file(dir.path().join("bin/tool")).expect("rm tool");
        assert!(verify_manifest(&m, dir.path()).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn symlink_entries_rejected() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_file(dir.path(), "bin/real", b"x");
        std::os::unix::fs::symlink("real", dir.path().join("bin/link")).expect("symlink");
        assert!(build_manifest(dir.path()).is_err());
    }

    #[test]
    fn parse_roundtrip_and_rejects_bad_manifests() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_file(dir.path(), "bin/tool", b"x");
        let m = build_manifest(dir.path()).expect("build");
        let text = m.render_json().expect("render");
        assert_eq!(BundleManifest::parse_json(&text).expect("parse"), m);

        // Traversal path.
        let evil = text.replace("bin/tool", "../evil");
        assert!(BundleManifest::parse_json(&evil).is_err());
        // Malformed sha.
        let bad_sha = text.replace(&m.files[0].sha256, "zz");
        assert!(BundleManifest::parse_json(&bad_sha).is_err());
        // Wrong schema.
        let wrong_schema = text.replace("\"schema_version\": 1", "\"schema_version\": 99");
        assert!(BundleManifest::parse_json(&wrong_schema).is_err());
        // Garbage.
        assert!(BundleManifest::parse_json("not json").is_err());
        assert!(BundleManifest::parse_json("").is_err());
    }

    #[test]
    fn parse_rejects_unsorted_and_duplicates() {
        let sha = "a".repeat(64);
        let unsorted = format!(
            "{{\"schema_version\":1,\"files\":[{{\"path\":\"b.txt\",\"sha256\":\"{sha}\",\"size\":1,\"executable\":false}},{{\"path\":\"a.txt\",\"sha256\":\"{sha}\",\"size\":1,\"executable\":false}}]}}"
        );
        assert!(BundleManifest::parse_json(&unsorted).is_err());
        let dup = format!(
            "{{\"schema_version\":1,\"files\":[{{\"path\":\"a.txt\",\"sha256\":\"{sha}\",\"size\":1,\"executable\":false}},{{\"path\":\"a.txt\",\"sha256\":\"{sha}\",\"size\":1,\"executable\":false}}]}}"
        );
        assert!(BundleManifest::parse_json(&dup).is_err());
    }

    #[test]
    fn empty_dir_and_missing_root() {
        let dir = tempfile::tempdir().expect("tempdir");
        let m = build_manifest(dir.path()).expect("empty ok");
        assert!(m.files.is_empty());
        assert!(build_manifest(&dir.path().join("nope")).is_err());
        let file = write_file(dir.path(), "afile", b"x");
        assert!(build_manifest(&file).is_err());
    }
}
