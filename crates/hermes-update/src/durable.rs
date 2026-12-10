//! Durable atomic file replacement: temp file in the same directory,
//! write + fsync file, atomic rename, fsync directory. A crash keeps
//! either the old bytes or the new bytes, never a torn file.
//!
//! Same contract as `hermes-pm`'s durable write (Python
//! `pm/filesystem.py:durable_write_bytes`), reimplemented here so the
//! update crate owns its receipts/markers/fleet file writes.

use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::{UpdateError, UpdateResult};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn fsync_dir(dir: &Path) -> UpdateResult<()> {
    #[cfg(unix)]
    {
        let file = std::fs::File::open(dir).map_err(|e| UpdateError::io(dir.to_path_buf(), e))?;
        file.sync_all()
            .map_err(|e| UpdateError::io(dir.to_path_buf(), e))?;
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
    }
    Ok(())
}

/// Atomically replace `path` with `bytes`, fsyncing file and
/// directory before returning (fsync-before-ack). Parent directories
/// are created. The temporary file is always cleaned up on failure.
pub fn durable_write_bytes(path: &Path, bytes: &[u8]) -> UpdateResult<()> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent).map_err(|e| UpdateError::io(parent.to_path_buf(), e))?;
    let counter = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!(".publish-{}-{counter}", std::process::id());
    let tmp_path = parent.join(tmp_name);
    let write_result = (|| -> UpdateResult<()> {
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .open(&tmp_path)
            .map_err(|e| UpdateError::io(tmp_path.clone(), e))?;
        file.write_all(bytes)
            .map_err(|e| UpdateError::io(tmp_path.clone(), e))?;
        file.sync_all()
            .map_err(|e| UpdateError::io(tmp_path.clone(), e))?;
        drop(file);
        std::fs::rename(&tmp_path, path).map_err(|e| UpdateError::io(path.to_path_buf(), e))?;
        fsync_dir(parent)?;
        Ok(())
    })();
    if write_result.is_err() {
        let _ = std::fs::remove_file(&tmp_path);
    }
    write_result
}

/// String convenience wrapper over [`durable_write_bytes`].
pub fn durable_write_str(path: &Path, text: &str) -> UpdateResult<()> {
    durable_write_bytes(path, text.as_bytes())
}

/// Append `bytes` durably (single write + fsync). Creates parents.
pub fn durable_append_bytes(path: &Path, bytes: &[u8]) -> UpdateResult<()> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent).map_err(|e| UpdateError::io(parent.to_path_buf(), e))?;
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| UpdateError::io(path.to_path_buf(), e))?;
    file.write_all(bytes)
        .map_err(|e| UpdateError::io(path.to_path_buf(), e))?;
    file.sync_all()
        .map_err(|e| UpdateError::io(path.to_path_buf(), e))?;
    Ok(())
}

/// Seconds since the Unix epoch (0 before the epoch; never panics).
pub fn now_unix_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Format Unix seconds as ISO-8601 UTC (`YYYY-MM-DDTHH:MM:SSZ`).
/// Civil-date conversion (Howard Hinnant's algorithm); no clock
/// dependency beyond the caller-supplied seconds.
pub fn format_iso8601_utc(secs_since_epoch: u64) -> String {
    let days = (secs_since_epoch / 86_400) as i64;
    let tod = secs_since_epoch % 86_400;
    let (hour, minute, second) = (tod / 3600, (tod % 3600) / 60, tod % 60);
    // civil_from_days
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365; // [0,399]
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0,365]
    let mp = (5 * doy + 2) / 153; // [0,11]
    let day = doy - (153 * mp + 2) / 5 + 1; // [1,31]
    let month = if mp < 10 { mp + 3 } else { mp - 9 }; // [1,12]
    let year = if month <= 2 { y + 1 } else { y };
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
}

/// Current time as ISO-8601 UTC (see [`format_iso8601_utc`]).
pub fn now_iso8601() -> String {
    format_iso8601_utc(now_unix_secs())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_then_overwrite_roundtrip_no_temp_leftovers() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("nested").join("file.json");
        durable_write_bytes(&path, b"one").expect("first write");
        assert_eq!(std::fs::read(&path).expect("read"), b"one");
        durable_write_bytes(&path, b"two-two").expect("overwrite");
        assert_eq!(std::fs::read(&path).expect("read"), b"two-two");
        let names: Vec<String> = std::fs::read_dir(path.parent().expect("parent"))
            .expect("readdir")
            .filter_map(|e| e.ok())
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, vec!["file.json".to_string()], "no .publish-* left");
    }

    #[test]
    fn append_concatenates_durably() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("log.jsonl");
        durable_append_bytes(&path, b"a\n").expect("append 1");
        durable_append_bytes(&path, b"b\n").expect("append 2");
        assert_eq!(std::fs::read(&path).expect("read"), b"a\nb\n");
    }

    #[test]
    fn iso8601_known_instants() {
        assert_eq!(format_iso8601_utc(0), "1970-01-01T00:00:00Z");
        assert_eq!(format_iso8601_utc(86_400), "1970-01-02T00:00:00Z");
        // 2026-12-10T00:00:00Z
        assert_eq!(format_iso8601_utc(1_796_860_800), "2026-12-10T00:00:00Z");
        assert_eq!(
            format_iso8601_utc(1_796_860_800 + 3_723),
            "2026-12-10T01:02:03Z"
        );
    }
}
