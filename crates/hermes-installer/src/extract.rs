//! Zip-slip-safe bundle extraction and deterministic bundle
//! writing. Implemented locally (no dependency on hermes-update):
//! every entry name is validated before any byte is written —
//! absolute paths, drive prefixes, backslashes, `.`/`..`/empty
//! components, control characters, and symlink entries are all
//! rejected — then the destination is re-checked with the zip
//! crate's `enclosed_name`. Windows aliases are refused on every
//! host (`:` streams, trailing dot/space, device stems such as
//! `CON.txt`), as are case-insensitive duplicates and file/directory
//! collisions; all of this runs over the whole archive before the
//! destination is created. Size caps bound decompression work, and
//! each entry's advertised size is enforced while streaming.

use crate::error::{InstallerError, InstallerResult};
use std::fs;
use std::io::{Cursor, Read, Write};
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
    // Component checks on the literal `/` split, before any join:
    // `Path::components` silently drops interior `.` and treats
    // Windows-only hazards as ordinary names.
    for part in trimmed.split('/') {
        if !component_is_portable(part) {
            return Err(InstallerError::UnsafePath(raw.to_owned()));
        }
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

/// Windows device names. Win32 maps these to devices in any
/// directory and with any extension (`CON.txt` opens the console),
/// so the stem before the first `.` is what counts. `COM0`/`LPT0`,
/// the superscript-digit forms and `CONIN$`/`CONOUT$` are reserved
/// by current Windows too and refused with the rest.
const WINDOWS_DEVICE_STEMS: [&str; 32] = [
    "CON",
    "PRN",
    "AUX",
    "NUL",
    "CONIN$",
    "CONOUT$",
    "COM0",
    "COM1",
    "COM2",
    "COM3",
    "COM4",
    "COM5",
    "COM6",
    "COM7",
    "COM8",
    "COM9",
    "COM\u{b9}",
    "COM\u{b2}",
    "COM\u{b3}",
    "LPT0",
    "LPT1",
    "LPT2",
    "LPT3",
    "LPT4",
    "LPT5",
    "LPT6",
    "LPT7",
    "LPT8",
    "LPT9",
    "LPT\u{b9}",
    "LPT\u{b2}",
    "LPT\u{b3}",
];

/// One `/`-separated name component that is safe on every platform
/// the bundle may land on: not empty, not `.`/`..`, no `:` (NTFS
/// alternate data streams, drive prefixes), no trailing space or dot
/// (Win32 strips them, aliasing `tool.` to `tool`), and no Windows
/// device stem.
fn component_is_portable(part: &str) -> bool {
    if part.is_empty() || part == "." || part == ".." {
        return false;
    }
    if part.contains(':') || part.ends_with(' ') || part.ends_with('.') {
        return false;
    }
    // Win32 also ignores spaces before the extension (`CON .txt`).
    let stem = part.split('.').next().unwrap_or(part).trim_end_matches(' ');
    !WINDOWS_DEVICE_STEMS
        .iter()
        .any(|device| stem.eq_ignore_ascii_case(device))
}

/// Unix file-type bits (`S_IFMT`) and the two types an archive entry
/// may carry.
const S_IFMT: u32 = 0o170000;
const S_IFREG: u32 = 0o100000;
const S_IFDIR: u32 = 0o040000;

/// Only ordinary files and directories are extracted. A symlink by
/// the zip crate's classification, or any special type in the raw
/// Unix mode bits (symlink, FIFO, device, socket), refuses; so does
/// a mode whose type contradicts the name (a `/`-terminated entry
/// typed as a regular file, or a file typed as a directory). Archives
/// written without type bits (`0`) are accepted.
fn check_entry_type(
    raw_name: &str,
    is_symlink: bool,
    unix_mode: Option<u32>,
    is_dir: bool,
) -> InstallerResult<()> {
    let kind = unix_mode.map_or(0, |mode| mode & S_IFMT);
    if is_symlink || kind == 0o120000 {
        return Err(InstallerError::UnsafePath(format!(
            "{raw_name} (symlink entry)"
        )));
    }
    let ordinary = match kind {
        0 => true,
        S_IFREG => !is_dir,
        S_IFDIR => is_dir,
        _ => false,
    };
    if !ordinary {
        return Err(InstallerError::UnsafePath(format!(
            "{raw_name} (not an ordinary file or directory: type bits {kind:o})"
        )));
    }
    Ok(())
}

/// Case-insensitive key for collision checks: two names that one
/// filesystem would merge must never both appear in a bundle.
fn fold_name(name: &str) -> String {
    name.to_lowercase()
}

/// Refuse case-insensitive duplicates and file/directory collisions
/// across a whole entry set. `entries` are validated names (trailing
/// `/` already stripped) with an is-directory flag. Directories
/// implied by a file's ancestors may coincide with explicit directory
/// entries; nothing else may coincide.
fn check_entry_collisions(entries: &[(String, bool)]) -> InstallerResult<()> {
    use std::collections::{HashMap, HashSet};
    let mut explicit: HashMap<String, &str> = HashMap::with_capacity(entries.len());
    let mut implied_dirs: HashSet<String> = HashSet::new();
    let mut files: Vec<(String, &str)> = Vec::new();
    for (name, is_dir) in entries {
        let folded = fold_name(name);
        if let Some(previous) = explicit.insert(folded.clone(), name) {
            return Err(InstallerError::UnsafePath(format!(
                "{name} (duplicates {previous} case-insensitively)"
            )));
        }
        let mut end = 0;
        while let Some(pos) = folded[end..].find('/') {
            implied_dirs.insert(folded[..end + pos].to_owned());
            end += pos + 1;
        }
        if !is_dir {
            files.push((folded, name));
        }
    }
    for (folded, name) in files {
        if implied_dirs.contains(&folded) {
            return Err(InstallerError::UnsafePath(format!(
                "{name} (a file where another entry needs a directory)"
            )));
        }
    }
    Ok(())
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

    // Pass 1, metadata only: every name, type, advertised size and
    // collision is checked before `dest` is created or any byte is
    // written, so a refused archive leaves nothing behind.
    let mut planned: Vec<(PathBuf, bool)> = Vec::with_capacity(archive.len());
    let mut names: Vec<(String, bool)> = Vec::with_capacity(archive.len());
    let mut total: u64 = 0;
    for i in 0..archive.len() {
        let file = archive.by_index_raw(i)?;
        let raw_name = file.name()?.into_owned();
        let rel = validate_entry_name(&raw_name)?;
        // Belt and braces: the entry must also be enclosed per the
        // zip crate's own interpretation of the raw name.
        match file.enclosed_name() {
            Some(enclosed) if enclosed == rel => {}
            _ => return Err(InstallerError::UnsafePath(raw_name)),
        }
        let is_dir = file.is_dir();
        check_entry_type(&raw_name, file.is_symlink(), file.unix_mode(), is_dir)?;
        if !is_dir {
            total = check_entry_size(&raw_name, file.size(), total)?;
        }
        names.push((raw_name.trim_end_matches('/').to_owned(), is_dir));
        planned.push((rel, is_dir));
    }
    check_entry_collisions(&names)?;

    // Pass 2: write, enforcing each advertised size while streaming.
    fs::create_dir_all(dest).map_err(InstallerError::Io)?;
    let mut extracted: Vec<String> = Vec::new();
    for (i, (rel, is_dir)) in planned.into_iter().enumerate() {
        let mut file = archive.by_index(i)?;
        let raw_name = file.name()?.into_owned();
        let out_path = dest.join(&rel);
        if is_dir {
            fs::create_dir_all(&out_path).map_err(InstallerError::Io)?;
            continue;
        }
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent).map_err(InstallerError::Io)?;
        }
        let mut out = fs::File::create(&out_path).map_err(InstallerError::Io)?;
        let advertised = file.size();
        copy_exact(&mut file, &mut out, advertised, &raw_name)?;
        drop(out);
        #[cfg(unix)]
        if let Some(mode) = file.unix_mode() {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&out_path, fs::Permissions::from_mode(mode & 0o777))
                .map_err(InstallerError::Io)?;
        }
        extracted.push(raw_name.trim_end_matches('/').to_owned());
    }
    extracted.sort();
    Ok(extracted)
}

/// Copy exactly `advertised` bytes from `reader` to `writer`. At
/// most `advertised + 1` bytes are ever read, so a stream that lies
/// about its size cannot push more than one byte past the cap; a
/// long read (more than advertised) and a short read (fewer) both
/// refuse. Returns the byte count on success.
pub(crate) fn copy_exact<R: Read, W: Write>(
    reader: &mut R,
    writer: &mut W,
    advertised: u64,
    name: &str,
) -> InstallerResult<u64> {
    let mut limited = reader.take(advertised.saturating_add(1));
    let copied = std::io::copy(&mut limited, writer).map_err(InstallerError::Io)?;
    if copied > advertised {
        return Err(InstallerError::InvalidBundle(format!(
            "entry {name} is longer than its advertised {advertised} bytes"
        )));
    }
    if copied < advertised {
        return Err(InstallerError::InvalidBundle(format!(
            "entry {name} truncated: advertised {advertised} bytes, read {copied}"
        )));
    }
    Ok(copied)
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
    // Never produce an archive the extractor would refuse: no names
    // that collide case-insensitively or as file versus directory.
    let names: Vec<(String, bool)> = sorted.iter().map(|e| (e.name.clone(), false)).collect();
    check_entry_collisions(&names).map_err(|e| InstallerError::InvalidBundle(e.to_string()))?;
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
    fn archive_rejects_windows_aliases_and_duplicate_entries() {
        // Name level: every Windows alias form refuses before any
        // join — ADS colons, device stems with or without an
        // extension, trailing dot/space, and dot/empty components.
        for bad in [
            "bin/tool:ads",
            "bin/CON.txt",
            "bin/tool.",
            "bin/tool ",
            "bin/tool. ",
            "con",
            "bin/nul",
            "Aux.tar.gz",
            "bin/com1",
            "bin/COM9.dll",
            "LPT1",
            "lpt9.log",
            "bin/PRN",
            "bin/CON .txt",
            "bin/COM\u{b9}",
            "bin/CONIN$",
            "bin/./x",
            "bin/../x",
            "bin//x",
            "bin/./",
            "./",
            "..",
            ".",
        ] {
            assert!(
                matches!(validate_entry_name(bad), Err(InstallerError::UnsafePath(_))),
                "{bad:?} must reject"
            );
        }
        for good in [
            "bin/console",
            "bin/com10",
            "bin/comx",
            "bin/lpt",
            "bin/contact.txt",
            "bin/tool.sh",
            "lib/.keep",
            "share/LICENSE",
            "a.b/c",
        ] {
            assert!(validate_entry_name(good).is_ok(), "{good:?} must pass");
        }

        // Archive level: each alias refuses and nothing is written.
        for hostile in ["bin/tool:ads", "bin/CON.txt", "bin/tool.", "bin/tool "] {
            let bytes = hostile_zip(&[hostile]);
            let dir = tempfile::tempdir().expect("tempdir");
            let dest = dir.path().join("staging");
            let err = extract_zip_safely(&bytes, &dest).expect_err("alias must reject");
            assert!(
                matches!(err, InstallerError::UnsafePath(_)),
                "{hostile}: {err:?}"
            );
            assert!(!dest.exists(), "{hostile}: nothing may be written");
        }

        // Case-insensitive duplicates and file/directory collisions
        // refuse before the first byte lands, whatever the order.
        for set in [
            &["bin/main", "bin/Main"][..],
            &["bin/Main", "bin/main"][..],
            &["BIN/tool", "bin/tool"][..],
            &["bin/main", "bin/main/x"][..],
            &["bin/main/x", "bin/main"][..],
            &["bin/Main/x", "bin/main"][..],
            &["bin", "bin/x"][..],
        ] {
            let bytes = hostile_zip(set);
            let dir = tempfile::tempdir().expect("tempdir");
            let dest = dir.path().join("staging");
            let err = extract_zip_safely(&bytes, &dest).expect_err("collision must reject");
            assert!(
                matches!(err, InstallerError::UnsafePath(_)),
                "{set:?}: {err:?}"
            );
            assert!(!dest.exists(), "{set:?}: nothing may be written");
        }

        // Duplicate explicit directory entries differing only in case.
        let bytes = {
            let mut writer = zip::ZipWriter::new(Cursor::new(Vec::new()));
            let options = zip::write::SimpleFileOptions::default();
            writer.add_directory("bin/", options).expect("dir");
            writer.add_directory("BIN/", options).expect("dir");
            writer.finish().expect("finish").into_inner()
        };
        let dir = tempfile::tempdir().expect("tempdir");
        assert!(matches!(
            extract_zip_safely(&bytes, &dir.path().join("staging")),
            Err(InstallerError::UnsafePath(_))
        ));

        // A directory entry beside files below it is not a collision.
        let bytes = {
            let mut writer = zip::ZipWriter::new(Cursor::new(Vec::new()));
            let options = zip::write::SimpleFileOptions::default();
            writer.add_directory("bin/", options).expect("dir");
            writer.start_file("bin/tool", options).expect("file");
            writer.write_all(b"x").expect("write");
            writer.finish().expect("finish").into_inner()
        };
        let dir = tempfile::tempdir().expect("tempdir");
        assert_eq!(
            extract_zip_safely(&bytes, dir.path()).expect("dir + file ok"),
            ["bin/tool"]
        );

        // The writer refuses to produce what the extractor refuses.
        assert!(
            write_bundle_zip(&[entry("bin/main", b"1", true), entry("bin/Main", b"2", true)])
                .is_err()
        );
        assert!(
            write_bundle_zip(&[
                entry("bin/main", b"1", true),
                entry("bin/main/x", b"2", true)
            ])
            .is_err()
        );
    }

    #[test]
    fn streamed_copy_rejects_short_and_long_reads() {
        let mut out = Vec::new();
        assert_eq!(
            copy_exact(&mut Cursor::new(b"hello"), &mut out, 5, "f").expect("exact"),
            5
        );
        assert_eq!(out, b"hello");

        // Long: more bytes than advertised. At most advertised + 1
        // bytes are ever read.
        let mut out = Vec::new();
        let err =
            copy_exact(&mut Cursor::new(b"hello, world"), &mut out, 5, "f").expect_err("long read");
        assert!(matches!(err, InstallerError::InvalidBundle(_)), "{err:?}");
        assert!(out.len() <= 6, "read past the cap: {}", out.len());

        // Short: fewer bytes than advertised.
        let mut out = Vec::new();
        let err = copy_exact(&mut Cursor::new(b"hell"), &mut out, 5, "f").expect_err("short read");
        assert!(matches!(err, InstallerError::InvalidBundle(_)), "{err:?}");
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
