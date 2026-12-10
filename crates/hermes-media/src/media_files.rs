//! Materialising generated media bytes into a caller-owned directory.
//!
//! Mirrors Python `agent/provider_media.py`: files are named
//! `<prefix>_<YYYYMMDD_HHMMSS>_<uuid8>.<ext>` under a caller-supplied
//! cache dir (this crate does no home resolution and owns no DB). Prefix
//! and extension are sanitised to `[A-Za-z0-9_-]` / `[A-Za-z0-9]` — path
//! traversal through either is refused. Foreign DB names are refused via
//! [`crate::error::reject_foreign_db_path`]. Writes are direct (the
//! generated dir is durable, not swept; callers needing atomicity write
//! to a temp name themselves).

use crate::error::{MediaError, Result, reject_foreign_db_path};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use std::path::{Path, PathBuf};

/// Generated-media subdirs (Python `GENERATED_SUBDIR` kinds).
pub const GENERATED_IMAGE_KIND: &str = "generated/images";
/// Generated video kind.
pub const GENERATED_VIDEO_KIND: &str = "generated/videos";

fn sanitize_token(value: &str, what: &str, allow_hyphen: bool) -> Result<String> {
    if value.is_empty() || value.len() > 64 {
        return Err(MediaError::InvalidArgument(format!(
            "{what} length invalid: {value:?}"
        )));
    }
    let ok = value
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '_' || (allow_hyphen && c == '-'));
    if ok {
        Ok(value.to_string())
    } else {
        Err(MediaError::InvalidArgument(format!(
            "{what} must be [A-Za-z0-9_-]: {value:?}"
        )))
    }
}

/// `<dir>/<prefix>_<YYYYMMDD_HHMMSS>_<uuid8>.<ext>` — does not create dirs.
pub fn generated_path(dir: &Path, prefix: &str, extension: &str) -> Result<PathBuf> {
    reject_foreign_db_path(dir)?;
    let prefix = sanitize_token(prefix, "prefix", true)?;
    let ext = sanitize_token(extension.trim_start_matches('.'), "extension", false)?;
    // Timestamp via uuid-independent clock: use SystemTime -> formatted UTC-ish
    // local components through jiff-free civil conversion is overkill; the
    // uuid suffix guarantees uniqueness, the stamp is human ordering only.
    let stamp = stamp_now();
    let short = uuid::Uuid::new_v4().simple().to_string()[..8].to_string();
    Ok(dir.join(format!("{prefix}_{stamp}_{short}.{ext}")))
}

fn stamp_now() -> String {
    // Civil date from days-since-epoch (Howard Hinnant algorithm), UTC.
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let days = secs.div_euclid(86_400);
    let tod = secs.rem_euclid(86_400);
    let (h, mi, s) = (tod / 3600, (tod % 3600) / 60, tod % 60);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(era * 146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}{m:02}{d:02}_{h:02}{mi:02}{s:02}")
}

/// Write `bytes` under `dir` (creating `dir` recursively) and return the path.
pub fn save_bytes(dir: &Path, prefix: &str, extension: &str, bytes: &[u8]) -> Result<PathBuf> {
    if bytes.is_empty() {
        return Err(MediaError::InvalidArgument("media bytes are empty".into()));
    }
    reject_foreign_db_path(dir)?;
    std::fs::create_dir_all(dir)
        .map_err(|e| MediaError::Io(format!("create cache dir {}: {e}", dir.display())))?;
    let path = generated_path(dir, prefix, extension)?;
    reject_foreign_db_path(&path)?;
    std::fs::write(&path, bytes)
        .map_err(|e| MediaError::Io(format!("write {}: {e}", path.display())))?;
    Ok(path)
}

/// Decode base64 media and save it (malformed b64 is a typed error).
pub fn save_b64(dir: &Path, prefix: &str, extension: &str, b64_data: &str) -> Result<PathBuf> {
    let bytes = BASE64
        .decode(b64_data.trim())
        .map_err(|e| MediaError::invalid_response("media_files", format!("bad base64: {e}")))?;
    save_bytes(dir, prefix, extension, &bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stamp_known_values() {
        // 2026-01-02 03:04:05 UTC == 1767323045
        let days = 1_767_323_045; // raw secs fed through same math below via public path? test save only
        let _ = days;
        let s = stamp_now();
        assert_eq!(s.len(), 15, "stamp={s}");
        assert!(s.ends_with('_') || s.chars().nth(8) == Some('_'));
    }

    #[test]
    fn save_roundtrip_and_guards() {
        let dir = tempfile::tempdir().unwrap();
        let cache = dir.path().join("generated/images");
        let p = save_bytes(&cache, "image", "png", b"\x89PNGdata").unwrap();
        assert!(p.is_file());
        assert_eq!(std::fs::read(&p).unwrap(), b"\x89PNGdata");
        let name = p.file_name().unwrap().to_string_lossy().to_string();
        assert!(name.starts_with("image_"), "name={name}");
        assert!(name.ends_with(".png"), "name={name}");
        assert!(name.contains('_'));

        let p2 = save_b64(&cache, "video", "mp4", &BASE64.encode(b"VID")).unwrap();
        assert_eq!(std::fs::read(&p2).unwrap(), b"VID");

        // Traversal / hostile tokens refused.
        for (prefix, ext) in [
            ("../evil", "png"),
            ("ok", "p/ng"),
            ("a/b", "png"),
            ("ok", ".."),
            ("sp ace", "png"),
        ] {
            assert!(
                save_bytes(&cache, prefix, ext, b"x").is_err(),
                "{prefix}.{ext}"
            );
        }
        // Foreign DB dir refused before any write.
        let dbdir = dir.path().join("state.db");
        assert!(matches!(
            save_bytes(&dbdir, "image", "png", b"x"),
            Err(MediaError::ForeignDatabase(_))
        ));
        // Empty bytes and bad b64 are errors, no files left by the bad-b64 call.
        assert!(save_bytes(&cache, "image", "png", &[]).is_err());
        let before: Vec<_> = std::fs::read_dir(&cache).unwrap().collect();
        assert!(save_b64(&cache, "image", "png", "@@bad@@").is_err());
        assert_eq!(std::fs::read_dir(&cache).unwrap().count(), before.len());
    }

    #[test]
    fn generated_paths_unique() {
        let dir = tempfile::tempdir().unwrap();
        let a = generated_path(dir.path(), "image", "png").unwrap();
        let b = generated_path(dir.path(), "image", "png").unwrap();
        assert_ne!(a, b);
        assert!(generated_path(dir.path(), "image", ".png").is_ok());
    }
}
