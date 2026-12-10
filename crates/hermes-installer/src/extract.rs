//! Zip-slip-safe bundle extraction and deterministic bundle
//! writing. Implemented locally (no dependency on hermes-update):
//! every entry name is validated before any byte is written —
//! absolute paths, drive prefixes, backslashes, `.`/`..`/empty
//! components, control characters, and symlink entries are all
//! rejected — then the destination is re-checked with the zip
//! crate's `enclosed_name`. Size caps bound decompression work.

use crate::error::{InstallerError, InstallerResult};
use std::fs;
use std::io::{Cursor, Write};
use std::path::{Component, Path, PathBuf};
use zip::ZipArchive;

/// Maximum entries in one bundle.
pub const MAX_ENTRIES: usize = 4096;
/// Maximum uncompressed bytes for a single entry (256 MiB).
pub const MAX_FILE_BYTES: u64 = 256 * 1024 * 1024;
/// Maximum total uncompressed bytes across the bundle (512 MiB).
pub const MAX_TOTAL_BYTES: u64 = 512 * 1024 * 1024;

/// One entry for [`write_bundle_zip`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BundleEntry {
    /// Relative `/`-separated entry name (`bin/hermes-gateway`).
    pub name: String,
    /// Entry bytes.
    pub data: Vec<u8>,
    /// Record the Unix executable bit (0o755 vs 0o644).
    pub executable: bool,
}

/// Validate a raw zip entry name; return the safe relative path.
/// Rejects anything that could escape the destination on either
/// POSIX or Windows semantics.
pub fn validate_entry_name(raw: &str) -> InstallerResult<PathBuf> {
    // Directory entries conventionally end in one `/`; strip it for
    // validation but reject `//` anywhere (empty components).
    let trimmed = raw.strip_suffix('/').unwrap_or(raw);
    let bad = trimmed.is_empty()
        || trimmed.starts_with('/')
        || trimmed.starts_with('\\')
        || trimmed.contains('\\')
        || trimmed.contains('\0')
        || raw.contains("//")
        || trimmed.chars().any(|c| c.is_control())
        // Drive prefix such as `C:` or `C:/…`.
        || trimmed.as_bytes().get(1) == Some(&b':');
    if bad {
        return Err(InstallerError::UnsafePath(raw.to_owned()));
    }
    let path = PathBuf::from(trimmed);
    let mut components = 0usize;
    for component in path.components() {
        match component {
            Component::Normal(_) => components += 1,
            // ParentDir, CurDir, RootDir, Prefix all reject.
            _ => return Err(InstallerError::UnsafePath(raw.to_owned())),
        }
    }
    if components == 0 {
        return Err(InstallerError::UnsafePath(raw.to_owned()));
    }
    Ok(path)
}

/// Pure size-cap check (unit-tested directly; also applied to zip
/// header sizes before reading each entry).
pub fn check_entry_size(name: &str, size: u64, total_so_far: u64) -> InstallerResult<u64> {
    if size > MAX_FILE_BYTES {
        return Err(InstallerError::EntryTooLarge {
            name: name.to_owned(),
            size,
        });
    }
    let total = total_so_far.saturating_add(size);
    if total > MAX_TOTAL_BYTES {
        return Err(InstallerError::EntryTooLarge {
            name: name.to_owned(),
            size: total,
        });
    }
    Ok(total)
}

/// Extract `zip_bytes` into `dest` (created if missing), returning
/// the sorted relative paths of extracted files (directories are
/// created but not listed). On any rejection, entries already
/// written stay in `dest` — callers extract into a staging dir and
/// discard it on error (see the installer flow).
pub fn extract_zip_safely(zip_bytes: &[u8], dest: &Path) -> InstallerResult<Vec<String>> {
    let mut archive = ZipArchive::new(Cursor::new(zip_bytes))?;
    if archive.len() > MAX_ENTRIES {
        return Err(InstallerError::TooManyEntries { limit: MAX_ENTRIES });
    }
    fs::create_dir_all(dest).map_err(InstallerError::Io)?;
    let mut total: u64 = 0;
    let mut extracted: Vec<String> = Vec::new();
    for i in 0..archive.len() {
        let mut file = archive.by_index(i)?;
        let raw_name = file.name()?.into_owned();
        let rel = validate_entry_name(&raw_name)?;
        // Belt and braces: the entry must also be enclosed per the
        // zip crate's own interpretation of the raw name.
        match file.enclosed_name() {
            Some(enclosed) if enclosed == rel => {}
            _ => return Err(InstallerError::UnsafePath(raw_name)),
        }
        // Symlink entries are never created (zip crate's own
        // classification plus the raw unix mode type bits).
        let mode_is_symlink = file
            .unix_mode()
            .map(|mode| mode & 0o170000 == 0o120000)
            .unwrap_or(false);
        if file.is_symlink() || mode_is_symlink {
            return Err(InstallerError::UnsafePath(format!(
                "{raw_name} (symlink entry)"
            )));
        }
        let out_path = dest.join(&rel);
        if file.is_dir() {
            fs::create_dir_all(&out_path).map_err(InstallerError::Io)?;
            continue;
        }
        total = check_entry_size(&raw_name, file.size(), total)?;
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent).map_err(InstallerError::Io)?;
        }
        let mut out = fs::File::create(&out_path).map_err(InstallerError::Io)?;
        let written = std::io::copy(&mut file, &mut out).map_err(InstallerError::Io)?;
        if written != file.size() {
            return Err(InstallerError::InvalidBundle(format!(
                "entry {raw_name} truncated: header {} bytes, wrote {written}",
                file.size()
            )));
        }
        drop(out);
        #[cfg(unix)]
        if let Some(mode) = file.unix_mode() {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&out_path, fs::Permissions::from_mode(mode & 0o777));
        }
        extracted.push(raw_name.trim_end_matches('/').to_owned());
    }
    extracted.sort();
    Ok(extracted)
}

/// Write a deterministic bundle zip: entries sorted by name,
/// Stored compression, fixed 1980-01-01 timestamp, no comments or
/// extra fields. Identical entry sets produce identical bytes.
pub fn write_bundle_zip(entries: &[BundleEntry]) -> InstallerResult<Vec<u8>> {
    let mut sorted: Vec<&BundleEntry> = entries.iter().collect();
    sorted.sort_by(|a, b| a.name.cmp(&b.name));
    for pair in sorted.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        if a.name == b.name {
            return Err(InstallerError::InvalidBundle(format!(
                "duplicate bundle entry {:?}",
                a.name
            )));
        }
    }
    let cursor = Cursor::new(Vec::new());
    let mut writer = zip::ZipWriter::new(cursor);
    let modified = zip::DateTime::from_date_and_time(1980, 1, 1, 0, 0, 0)
        .map_err(|e| InstallerError::InvalidBundle(e.to_string()))?;
    for entry in sorted {
        validate_entry_name(&entry.name).map_err(|_| {
            InstallerError::InvalidBundle(format!("unsafe bundle entry name {:?}", entry.name))
        })?;
        let mode = if entry.executable { 0o755 } else { 0o644 };
        let options = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Stored)
            .last_modified_time(modified)
            .unix_permissions(mode);
        writer.start_file(&entry.name, options)?;
        writer.write_all(&entry.data)?;
    }
    let cursor = writer.finish()?;
    Ok(cursor.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(name: &str, data: &[u8], executable: bool) -> BundleEntry {
        BundleEntry {
            name: name.into(),
            data: data.to_vec(),
            executable,
        }
    }

    #[test]
    fn roundtrip_extracts_contents_sorted() {
        let bytes = write_bundle_zip(&[
            entry("share/doc.txt", b"doc", false),
            entry("bin/hermes-gateway", b"#!/bin/sh\n", true),
            entry("lib/libx.so", b"ELF", false),
        ])
        .expect("write bundle");
        let dir = tempfile::tempdir().expect("tempdir");
        let names = extract_zip_safely(&bytes, dir.path()).expect("extract");
        assert_eq!(
            names,
            ["bin/hermes-gateway", "lib/libx.so", "share/doc.txt"]
        );
        assert_eq!(
            fs::read(dir.path().join("bin/hermes-gateway")).expect("read bin"),
            b"#!/bin/sh\n"
        );
        assert_eq!(
            fs::read(dir.path().join("lib/libx.so")).expect("read lib"),
            b"ELF"
        );
    }

    #[cfg(unix)]
    #[test]
    fn executable_bit_survives_roundtrip() {
        use std::os::unix::fs::PermissionsExt;
        let bytes = write_bundle_zip(&[entry("bin/tool", b"x", true)]).expect("write");
        let dir = tempfile::tempdir().expect("tempdir");
        extract_zip_safely(&bytes, dir.path()).expect("extract");
        let mode = fs::metadata(dir.path().join("bin/tool"))
            .expect("meta")
            .permissions()
            .mode();
        assert_ne!(mode & 0o111, 0, "expected an execute bit, mode {mode:o}");
    }

    #[test]
    fn bundle_writer_is_deterministic() {
        let a = vec![entry("b.txt", b"2", false), entry("a.txt", b"1", false)];
        let b = vec![entry("a.txt", b"1", false), entry("b.txt", b"2", false)];
        assert_eq!(
            write_bundle_zip(&a).expect("write a"),
            write_bundle_zip(&b).expect("write b")
        );
        assert!(
            write_bundle_zip(&[entry("a.txt", b"1", false), entry("a.txt", b"2", false)]).is_err()
        );
    }

    #[test]
    fn entry_name_validation() {
        for good in ["bin/tool", "a/b/c.txt", "file.txt", "a.b/c-d_e", "bin/"] {
            assert!(validate_entry_name(good).is_ok(), "{good}");
        }
        for bad in [
            "",
            "/",
            "/etc/passwd",
            "../evil",
            "a/../../evil",
            "a/../b",
            "a\\b",
            "\\evil",
            "C:/evil",
            "C:evil",
            "./a",
            "a//b",
            "a//",
        ] {
            assert!(validate_entry_name(bad).is_err(), "{bad:?} must reject");
        }
    }

    /// Build a hostile zip by hand (bypassing our writer's checks).
    fn hostile_zip(names: &[&str]) -> Vec<u8> {
        let cursor = Cursor::new(Vec::new());
        let mut writer = zip::ZipWriter::new(cursor);
        for name in names {
            writer
                .start_file(*name, zip::write::SimpleFileOptions::default())
                .expect("start hostile entry");
            writer.write_all(b"pwned").expect("write hostile");
        }
        writer.finish().expect("finish").into_inner()
    }

    #[test]
    fn zip_slip_entries_rejected_and_nothing_escapes() {
        for hostile in [
            "../evil.txt",
            "/abs.txt",
            "a/../../evil.txt",
            "..\\evil.txt",
        ] {
            let bytes = hostile_zip(&[hostile]);
            let dir = tempfile::tempdir().expect("tempdir");
            let dest = dir.path().join("staging");
            let err = extract_zip_safely(&bytes, &dest).expect_err("must reject");
            assert!(
                matches!(err, InstallerError::UnsafePath(_)),
                "{hostile}: {err:?}"
            );
            assert!(!dir.path().join("evil.txt").exists());
            assert!(!dest.join("evil.txt").exists());
        }
    }

    #[test]
    fn symlink_entry_rejected() {
        // Fixture built with Python zipfile (create_system=3,
        // external_attr=0o120777<<16): the zip crate's writer
        // normalizes file-type bits, so a true symlink entry can
        // only come from another tool — exactly the hostile case.
        let bytes = include_bytes!("../tests/fixtures/symlink-entry.zip");
        let dir = tempfile::tempdir().expect("tempdir");
        let err = extract_zip_safely(bytes, dir.path()).expect_err("symlink rejected");
        assert!(matches!(err, InstallerError::UnsafePath(_)), "{err:?}");
        assert!(!dir.path().join("bin/link").exists());
    }

    #[test]
    fn malformed_zip_bytes_error_not_panic() {
        let dir = tempfile::tempdir().expect("tempdir");
        assert!(extract_zip_safely(b"not a zip at all", dir.path()).is_err());
        assert!(extract_zip_safely(b"", dir.path()).is_err());
        let good = write_bundle_zip(&[entry("a.txt", b"hello world", false)]).expect("write");
        let truncated = &good[..good.len() / 2];
        assert!(extract_zip_safely(truncated, dir.path()).is_err());
    }

    #[test]
    fn size_cap_helper() {
        assert!(check_entry_size("f", MAX_FILE_BYTES, 0).is_ok());
        assert!(check_entry_size("f", MAX_FILE_BYTES + 1, 0).is_err());
        assert!(check_entry_size("f", 1, MAX_TOTAL_BYTES).is_err());
        assert_eq!(check_entry_size("f", 5, 7).expect("ok"), 12);
    }

    #[test]
    fn too_many_entries_rejected() {
        let entries: Vec<BundleEntry> = (0..=MAX_ENTRIES)
            .map(|i| entry(&format!("f{i}.txt"), b"x", false))
            .collect();
        let bytes = write_bundle_zip(&entries).expect("write many");
        let dir = tempfile::tempdir().expect("tempdir");
        let err = extract_zip_safely(&bytes, dir.path()).expect_err("too many");
        assert!(
            matches!(err, InstallerError::TooManyEntries { .. }),
            "{err:?}"
        );
    }
}
