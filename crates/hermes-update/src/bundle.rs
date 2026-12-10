//! ZIP bundle extraction with zip-slip protection and size caps.
//!
//! Port of the safety half of Python `update_cmd_zip.py` (two-phase
//! swap journaled in the install root; symlink rejection) for the
//! extraction step itself: every entry name is validated and every
//! cap checked BEFORE anything is written, symlink entries are
//! rejected, and each written file's canonical parent must stay
//! under the destination. Entry names are judged on their RAW
//! bytes (`name_raw`), never on a sanitized/mangled form.
//!
//! Deliberately stricter than `zip`'s `enclosed_name`: any `..`
//! component anywhere is rejected (bundles are machine-generated
//! trees; `foo/../bar` never needs to extract), as are absolute
//! paths, drive prefixes, UNC heads, interior empty components,
//! `:` in any component (ADS/drive tricks), and control bytes.

use std::io::{Read, Seek};
use std::path::{Path, PathBuf};

use crate::error::{UpdateError, UpdateResult};

/// Hard caps for one bundle extraction. Defaults suit install-size
/// archives; tests (and cautious callers) pass smaller values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BundleLimits {
    pub max_entries: usize,
    pub max_entry_bytes: u64,
    pub max_total_bytes: u64,
}

impl Default for BundleLimits {
    fn default() -> Self {
        Self {
            max_entries: 10_000,
            max_entry_bytes: 256 * 1024 * 1024,
            max_total_bytes: 1024 * 1024 * 1024,
        }
    }
}

/// What an extraction wrote.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtractReport {
    /// Regular files written.
    pub files: usize,
    /// Directories created (explicit entries only).
    pub directories: usize,
    /// Total uncompressed bytes written.
    pub bytes_written: u64,
}

fn slip(entry: &str, reason: &str) -> UpdateError {
    UpdateError::ZipSlip {
        entry: entry.to_owned(),
        reason: reason.to_owned(),
    }
}

/// Validate one raw entry name and return its normalized relative
/// path (`.` components dropped). Pure; the corpus tests exercise
/// it directly without building archives.
pub fn validate_entry_name(raw: &str) -> UpdateResult<PathBuf> {
    if raw.is_empty() {
        return Err(slip(raw, "entry name is empty"));
    }
    if raw.bytes().any(|b| b == 0 || b < 0x20 || b == 0x7f) {
        return Err(slip(raw, "entry name contains a control byte"));
    }
    let bytes = raw.as_bytes();
    if bytes[0] == b'/' || bytes[0] == b'\\' {
        return Err(slip(raw, "entry name is absolute"));
    }
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return Err(slip(raw, "entry name carries a drive prefix"));
    }
    // Treat both separators as separators on every host: a bundle
    // crafted against Windows must not extract differently on Unix.
    let normalized = raw.replace('\\', "/");
    let trailing_slash = normalized.ends_with('/');
    let mut out = PathBuf::new();
    let components: Vec<&str> = normalized.split('/').collect();
    for (idx, component) in components.iter().enumerate() {
        let is_last = idx + 1 == components.len();
        if component.is_empty() {
            if is_last && trailing_slash {
                continue; // directory trailing slash
            }
            return Err(slip(raw, "entry name has an empty component"));
        }
        if *component == "." {
            continue;
        }
        if *component == ".." {
            return Err(slip(raw, "entry name contains a '..' component"));
        }
        if component.contains(':') {
            return Err(slip(raw, "entry component contains ':'"));
        }
        out.push(component);
    }
    if out.as_os_str().is_empty() {
        return Err(slip(raw, "entry name resolves to the destination itself"));
    }
    Ok(out)
}

struct PlannedEntry {
    index: usize,
    rel_path: PathBuf,
    is_dir: bool,
    size: u64,
}

/// Extract `source` (a ZIP archive) into `dest` under `limits`.
///
/// Two-pass: all names validated and all caps checked before the
/// first write, so a hostile bundle leaves `dest` untouched.
/// Duplicate entry paths: the last entry wins (each overwrites).
pub fn extract_zip<R: Read + Seek>(
    source: R,
    dest: &Path,
    limits: BundleLimits,
) -> UpdateResult<ExtractReport> {
    let mut archive = zip::ZipArchive::new(source).map_err(|e| UpdateError::BundleTooLarge {
        detail: format!("not a readable zip archive: {e}"),
    })?;
    if archive.len() > limits.max_entries {
        return Err(UpdateError::BundleTooLarge {
            detail: format!(
                "archive has {} entries, limit is {}",
                archive.len(),
                limits.max_entries
            ),
        });
    }
    // Pass 1: validate everything.
    let mut planned: Vec<PlannedEntry> = Vec::with_capacity(archive.len());
    let mut total: u64 = 0;
    for index in 0..archive.len() {
        let entry = archive.by_index(index).map_err(|e| UpdateError::ZipEntry {
            entry: format!("#{index}"),
            detail: format!("cannot read entry header: {e}"),
        })?;
        let raw = String::from_utf8_lossy(entry.name_raw()).into_owned();
        let rel_path = validate_entry_name(&raw)?;
        if entry.is_symlink() {
            return Err(slip(&raw, "symlink entries are rejected"));
        }
        let size = entry.size();
        if size > limits.max_entry_bytes {
            return Err(UpdateError::BundleTooLarge {
                detail: format!(
                    "entry {raw:?} is {size} bytes, limit is {}",
                    limits.max_entry_bytes
                ),
            });
        }
        total += size;
        if total > limits.max_total_bytes {
            return Err(UpdateError::BundleTooLarge {
                detail: format!(
                    "archive uncompressed total exceeds {} bytes",
                    limits.max_total_bytes
                ),
            });
        }
        planned.push(PlannedEntry {
            index,
            rel_path,
            is_dir: entry.is_dir(),
            size,
        });
    }

    // Pass 2: write.
    std::fs::create_dir_all(dest).map_err(|e| UpdateError::io(dest.to_path_buf(), e))?;
    let canon_dest =
        std::fs::canonicalize(dest).map_err(|e| UpdateError::io(dest.to_path_buf(), e))?;
    let mut report = ExtractReport {
        files: 0,
        directories: 0,
        bytes_written: 0,
    };
    for entry in planned {
        let out_path = dest.join(&entry.rel_path);
        if entry.is_dir {
            std::fs::create_dir_all(&out_path).map_err(|e| UpdateError::io(out_path.clone(), e))?;
            report.directories += 1;
            continue;
        }
        if let Some(parent) = out_path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| UpdateError::io(parent.to_path_buf(), e))?;
            // Defense in depth: a pre-existing symlink inside dest
            // must not redirect the write outside it.
            let canon_parent = std::fs::canonicalize(parent)
                .map_err(|e| UpdateError::io(parent.to_path_buf(), e))?;
            if !canon_parent.starts_with(&canon_dest) {
                return Err(slip(
                    &entry.rel_path.to_string_lossy(),
                    "entry parent resolves outside the destination",
                ));
            }
        }
        let file_media = archive
            .by_index(entry.index)
            .map_err(|e| UpdateError::ZipEntry {
                entry: entry.rel_path.to_string_lossy().into_owned(),
                detail: format!("cannot reopen entry: {e}"),
            })?;
        let mut out_file =
            std::fs::File::create(&out_path).map_err(|e| UpdateError::io(out_path.clone(), e))?;
        let mut limited = file_media.take(entry.size + 1);
        let written =
            std::io::copy(&mut limited, &mut out_file).map_err(|e| UpdateError::ZipEntry {
                entry: entry.rel_path.to_string_lossy().into_owned(),
                detail: format!("write failed: {e}"),
            })?;
        if written != entry.size {
            return Err(UpdateError::ZipEntry {
                entry: entry.rel_path.to_string_lossy().into_owned(),
                detail: format!(
                    "entry size mismatch: header says {} bytes, extracted {written}",
                    entry.size
                ),
            });
        }
        report.files += 1;
        report.bytes_written += written;
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn limits() -> BundleLimits {
        BundleLimits {
            max_entries: 100,
            max_entry_bytes: 1024,
            max_total_bytes: 4096,
        }
    }

    fn zip_bytes(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut buf = Cursor::new(Vec::new());
        {
            let mut writer = zip::ZipWriter::new(&mut buf);
            let options = zip::write::SimpleFileOptions::default()
                .compression_method(zip::CompressionMethod::Stored);
            for (name, data) in entries {
                if name.ends_with('/') {
                    writer.add_directory(*name, options).expect("add dir");
                } else {
                    use std::io::Write;
                    writer.start_file(*name, options).expect("start file");
                    writer.write_all(data).expect("write entry");
                }
            }
            writer.finish().expect("finish zip");
        }
        buf.into_inner()
    }

    #[test]
    fn happy_path_extracts_tree() {
        let dir = tempfile::tempdir().expect("tempdir");
        let dest = dir.path().join("out");
        let bytes = zip_bytes(&[
            ("pkg/", b""),
            ("pkg/mod.rs", b"fn main() {}\n"),
            ("README.md", b"# hermes\n"),
            ("pkg/nested/deep.txt", b"deep"),
        ]);
        let report = extract_zip(Cursor::new(bytes), &dest, limits()).expect("extract");
        assert_eq!(report.files, 3);
        assert_eq!(report.directories, 1);
        assert_eq!(report.bytes_written, 13 + 9 + 4);
        assert_eq!(
            std::fs::read_to_string(dest.join("pkg/mod.rs")).expect("mod"),
            "fn main() {}\n"
        );
        assert_eq!(
            std::fs::read_to_string(dest.join("pkg/nested/deep.txt")).expect("deep"),
            "deep"
        );
    }

    #[test]
    fn zip_slip_corpus_rejected_by_name_validator() {
        let bad = [
            "/etc/passwd",
            "/absolute/path.rs",
            "../escape.rs",
            "a/../../escape.rs",
            "a/../b.rs",
            "..",
            "a//b.rs",
            "C:\\evil.dll",
            "C:evil.dll",
            "\\\\server\\share\\evil",
            "\\leading-backslash.rs",
            "a\\..\\..\\evil.rs",
            "bad:name.rs",
            "a/\u{0}nul.rs",
            "",
            ".",
            "./",
        ];
        for name in bad {
            let err = validate_entry_name(name).expect_err("slip must refuse");
            assert!(
                matches!(err, UpdateError::ZipSlip { .. }),
                "{name:?}: {err:?}"
            );
        }
    }

    #[test]
    fn benign_names_normalize() {
        assert_eq!(
            validate_entry_name("a/b/c.rs").expect("plain"),
            PathBuf::from("a/b/c.rs")
        );
        assert_eq!(
            validate_entry_name("./a/b.rs").expect("curdir"),
            PathBuf::from("a/b.rs")
        );
        assert_eq!(
            validate_entry_name("a/./b.rs").expect("inner curdir"),
            PathBuf::from("a/b.rs")
        );
        assert_eq!(
            validate_entry_name("dir/").expect("dir"),
            PathBuf::from("dir")
        );
        assert_eq!(
            validate_entry_name("a\\b.rs").expect("backslash sep"),
            PathBuf::from("a/b.rs")
        );
    }

    #[test]
    fn hostile_archive_writes_nothing() {
        let dir = tempfile::tempdir().expect("tempdir");
        let dest = dir.path().join("out");
        // ZipWriter may itself sanitize '..' on write; build with a
        // good entry first, hostile second, and assert the error —
        // if the writer refuses to even build it, the archive-level
        // validator test above still covers the read path.
        let bytes = zip_bytes(&[("good.rs", b"good"), ("../evil.rs", b"evil")]);
        match extract_zip(Cursor::new(bytes), &dest, limits()) {
            Ok(report) => {
                // Writer mangled names at build time; extraction of
                // whatever it produced must still stay inside dest.
                assert!(dest.join("good.rs").exists(), "{report:?}");
                assert!(!dir.path().join("evil.rs").exists(), "escaped!");
            }
            Err(UpdateError::ZipSlip { .. }) => {
                assert!(
                    !dest.join("good.rs").exists(),
                    "two-pass: nothing written before validation completes"
                );
                assert!(!dir.path().join("evil.rs").exists());
            }
            Err(other) => panic!("unexpected error: {other:?}"),
        }
    }

    #[test]
    fn size_caps_enforced() {
        let dir = tempfile::tempdir().expect("tempdir");
        // Entry cap: 1024-byte limit, 2048-byte entry.
        let bytes = zip_bytes(&[("big.bin", &vec![b'x'; 2048])]);
        let err = extract_zip(Cursor::new(bytes), &dir.path().join("a"), limits())
            .expect_err("entry cap must refuse");
        assert!(matches!(err, UpdateError::BundleTooLarge { .. }), "{err:?}");
        // Total cap: five 1000-byte entries = 5000 > 4096.
        let entries: Vec<(String, Vec<u8>)> = (0..5)
            .map(|i| (format!("f{i}.bin"), vec![b'y'; 1000]))
            .collect();
        let refs: Vec<(&str, &[u8])> = entries
            .iter()
            .map(|(n, d)| (n.as_str(), d.as_slice()))
            .collect();
        let bytes = zip_bytes(&refs);
        let err = extract_zip(Cursor::new(bytes), &dir.path().join("b"), limits())
            .expect_err("total cap must refuse");
        assert!(matches!(err, UpdateError::BundleTooLarge { .. }), "{err:?}");
        // Entry-count cap.
        let bytes = zip_bytes(&[("a", b"1"), ("b", b"2"), ("c", b"3")]);
        let tight = BundleLimits {
            max_entries: 2,
            ..limits()
        };
        let err = extract_zip(Cursor::new(bytes), &dir.path().join("c"), tight)
            .expect_err("count cap must refuse");
        assert!(matches!(err, UpdateError::BundleTooLarge { .. }), "{err:?}");
        assert!(
            !dir.path().join("c").exists(),
            "nothing written on cap refusal"
        );
    }

    #[test]
    fn garbage_input_is_typed_error_not_panic() {
        let dir = tempfile::tempdir().expect("tempdir");
        let err = extract_zip(
            Cursor::new(b"this is not a zip archive at all".to_vec()),
            &dir.path().join("out"),
            limits(),
        )
        .expect_err("garbage must err");
        assert!(matches!(err, UpdateError::BundleTooLarge { .. }), "{err:?}");
        let err = extract_zip(Cursor::new(Vec::new()), &dir.path().join("out2"), limits())
            .expect_err("empty must err");
        assert!(matches!(err, UpdateError::BundleTooLarge { .. }), "{err:?}");
    }
}
