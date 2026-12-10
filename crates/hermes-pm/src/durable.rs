//! Durable atomic file replacement: temp file in the same directory,
//! write + fsync file, atomic rename, fsync directory. A crash keeps
//! either the old bytes or the new bytes, never a torn file.
//!
//! Port of Python `pm/filesystem.py:durable_write_bytes` (mkstemp
//! `.publish-*` in parent, fsync file, `os.replace`, fsync dir on
//! non-Windows, temp cleanup in `finally`).

use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::{PmError, PmResult};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Fsync a directory so a rename inside it survives a crash.
/// Best-effort on platforms where opening a directory fails.
fn fsync_dir(dir: &Path) -> PmResult<()> {
    #[cfg(unix)]
    {
        let file = std::fs::File::open(dir).map_err(|e| PmError::io(dir.to_path_buf(), e))?;
        file.sync_all()
            .map_err(|e| PmError::io(dir.to_path_buf(), e))?;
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
pub fn durable_write_bytes(path: &Path, bytes: &[u8]) -> PmResult<()> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent).map_err(|e| PmError::io(parent.to_path_buf(), e))?;
    let counter = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!(".publish-{}-{counter}", std::process::id());
    let tmp_path = parent.join(tmp_name);
    let write_result = (|| -> PmResult<()> {
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(true)
            .write(true)
            .open(&tmp_path)
            .map_err(|e| PmError::io(tmp_path.clone(), e))?;
        file.write_all(bytes)
            .map_err(|e| PmError::io(tmp_path.clone(), e))?;
        file.sync_all()
            .map_err(|e| PmError::io(tmp_path.clone(), e))?;
        drop(file);
        std::fs::rename(&tmp_path, path).map_err(|e| PmError::io(path.to_path_buf(), e))?;
        fsync_dir(parent)?;
        Ok(())
    })();
    if write_result.is_err() {
        let _ = std::fs::remove_file(&tmp_path);
    }
    write_result
}

/// String convenience wrapper over [`durable_write_bytes`].
pub fn durable_write_str(path: &Path, text: &str) -> PmResult<()> {
    durable_write_bytes(path, text.as_bytes())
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
    fn empty_bytes_write_is_allowed() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("empty");
        durable_write_bytes(&path, b"").expect("empty write");
        assert_eq!(std::fs::read(&path).expect("read"), b"");
    }
}
