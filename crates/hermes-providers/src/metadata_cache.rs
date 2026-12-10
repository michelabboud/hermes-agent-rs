//! Model-metadata TTL cache: one JSON file in a caller-provided
//! directory, written atomically.
//!
//! Mirrors the disk tiers of Python `agent/model_metadata.py`: the
//! global OpenRouter catalog caches mem+disk for 1h and serves stale
//! on fetch failure; endpoint catalogs cache for 300s. This crate
//! owns only the disk file — freshness policy (when to refetch) is
//! the caller's, via [`MetadataCache::get_entry`] age reporting.
//!
//! Ownership: the cache owns exactly `dir/file_name`. Writes go
//! through a `tempfile` in the same directory, synced and persisted
//! over the target, so a crash mid-write never leaves a torn file.
//! A missing or corrupt file reads as a miss (Python's disk memo is
//! likewise best-effort). Tests point the cache at a `TempDir`.

use std::io;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

/// Global catalog TTL mirrored from Python `_MODEL_CACHE_TTL` (3600s).
pub const GLOBAL_CATALOG_TTL_SECS: u64 = 3600;
/// Endpoint catalog TTL mirrored from Python
/// `_ENDPOINT_MODEL_CACHE_TTL` (300s).
pub const ENDPOINT_CATALOG_TTL_SECS: u64 = 300;

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CacheFile {
    version: u32,
    entries: std::collections::BTreeMap<String, CacheEntryRecord>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CacheEntryRecord {
    value: serde_json::Value,
    stored_at_unix: i64,
}

/// One cache entry with its age and freshness at read time.
#[derive(Debug, Clone, PartialEq)]
pub struct MetadataCacheEntry {
    /// Stored JSON value.
    pub value: serde_json::Value,
    /// Unix seconds when stored.
    pub stored_at_unix: i64,
    /// Seconds between stored time and the read clock.
    pub age_secs: i64,
    /// `age_secs < ttl` (a negative age from clock skew reads fresh,
    /// matching Python's `age < TTL` checks).
    pub is_fresh: bool,
}

/// TTL cache over a single JSON file in a caller-provided directory.
#[derive(Debug, Clone)]
pub struct MetadataCache {
    dir: PathBuf,
    file_name: String,
    ttl_secs: u64,
}

impl MetadataCache {
    /// Cache file `dir/file_name` with an explicit TTL.
    pub fn new(dir: impl AsRef<Path>, file_name: impl Into<String>, ttl_secs: u64) -> Self {
        MetadataCache {
            dir: dir.as_ref().to_path_buf(),
            file_name: file_name.into(),
            ttl_secs,
        }
    }

    /// Global-catalog cache (3600s TTL) in `dir`.
    pub fn global_catalog(dir: impl AsRef<Path>) -> Self {
        Self::new(dir, "model_metadata_cache.json", GLOBAL_CATALOG_TTL_SECS)
    }

    /// Endpoint-catalog cache (300s TTL) in `dir`.
    pub fn endpoint_catalog(dir: impl AsRef<Path>) -> Self {
        Self::new(
            dir,
            "endpoint_model_metadata_cache.json",
            ENDPOINT_CATALOG_TTL_SECS,
        )
    }

    /// Full cache file path.
    pub fn path(&self) -> PathBuf {
        self.dir.join(&self.file_name)
    }

    /// TTL in seconds.
    pub fn ttl_secs(&self) -> u64 {
        self.ttl_secs
    }

    fn load(&self) -> CacheFile {
        match std::fs::read(self.path()) {
            Ok(bytes) => serde_json::from_slice(&bytes).unwrap_or_else(|_| CacheFile {
                version: 1,
                entries: Default::default(),
            }),
            Err(_) => CacheFile {
                version: 1,
                entries: Default::default(),
            },
        }
    }

    /// Read `key` against an explicit clock (unix seconds). Tests use
    /// this with synthetic timestamps; production callers use
    /// [`MetadataCache::get_entry`].
    pub fn get_entry_at(&self, key: &str, now_unix: i64) -> Option<MetadataCacheEntry> {
        let record = self.load().entries.remove(key)?;
        let age_secs = now_unix - record.stored_at_unix;
        Some(MetadataCacheEntry {
            value: record.value,
            stored_at_unix: record.stored_at_unix,
            age_secs,
            is_fresh: age_secs < self.ttl_secs as i64,
        })
    }

    /// Read `key` against the wall clock.
    pub fn get_entry(&self, key: &str) -> Option<MetadataCacheEntry> {
        self.get_entry_at(key, now_unix())
    }

    /// Fresh value for `key`, or `None` on miss/stale.
    pub fn get(&self, key: &str) -> Option<serde_json::Value> {
        self.get_entry(key).filter(|e| e.is_fresh).map(|e| e.value)
    }

    /// Fresh value for `key` at an explicit clock.
    pub fn get_at(&self, key: &str, now_unix: i64) -> Option<serde_json::Value> {
        self.get_entry_at(key, now_unix)
            .filter(|e| e.is_fresh)
            .map(|e| e.value)
    }

    /// Store `value` under `key` stamped at `now_unix`, atomically
    /// replacing the cache file. Sibling entries (even stale ones)
    /// are preserved; expiry is a read-time decision.
    pub fn put_at(&self, key: &str, value: serde_json::Value, now_unix: i64) -> io::Result<()> {
        std::fs::create_dir_all(&self.dir)?;
        let mut file = self.load();
        file.entries.insert(
            key.to_owned(),
            CacheEntryRecord {
                value,
                stored_at_unix: now_unix,
            },
        );
        let bytes = serde_json::to_vec_pretty(&file)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        // Atomic replace: temp file in the same directory, sync,
        // persist over the target (tempfile::NamedTempFile::persist
        // renames; on the same filesystem that is atomic).
        let mut temp = tempfile::NamedTempFile::new_in(&self.dir)?;
        use std::io::Write;
        temp.write_all(&bytes)?;
        temp.as_file().sync_all()?;
        temp.persist(self.path()).map_err(|e| e.error)?;
        // Sync the directory so the rename itself is durable.
        if let Ok(dir_handle) = std::fs::File::open(&self.dir) {
            let _ = dir_handle.sync_all();
        }
        Ok(())
    }

    /// Store `value` under `key` stamped at the wall clock.
    pub fn put(&self, key: &str, value: serde_json::Value) -> io::Result<()> {
        self.put_at(key, value, now_unix())
    }

    /// Drop expired sibling entries at `now_unix` and rewrite the
    /// file if anything was removed. Returns removed count.
    pub fn prune_expired_at(&self, now_unix: i64) -> io::Result<usize> {
        let mut file = self.load();
        let before = file.entries.len();
        file.entries
            .retain(|_, record| now_unix - record.stored_at_unix < self.ttl_secs as i64);
        let removed = before - file.entries.len();
        if removed > 0 {
            std::fs::create_dir_all(&self.dir)?;
            let bytes = serde_json::to_vec_pretty(&file)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            let mut temp = tempfile::NamedTempFile::new_in(&self.dir)?;
            use std::io::Write;
            temp.write_all(&bytes)?;
            temp.as_file().sync_all()?;
            temp.persist(self.path()).map_err(|e| e.error)?;
        }
        Ok(removed)
    }
}

fn now_unix() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn hit_miss_and_stale_with_synthetic_clock() {
        let dir = tempfile::TempDir::new().unwrap();
        let cache = MetadataCache::new(dir.path(), "meta.json", 3600);
        // Miss on empty cache.
        assert!(cache.get_at("model", 1_000).is_none());
        cache
            .put_at("model", json!({"context_length": 128000}), 1_000)
            .unwrap();
        // Fresh hit just inside TTL.
        let fresh = cache.get_at("model", 1_000 + 3599).unwrap();
        assert_eq!(fresh["context_length"], 128000);
        // Exactly at TTL boundary: age == ttl is stale.
        assert!(cache.get_at("model", 1_000 + 3600).is_none());
        // Stale entry is still readable with age for serve-stale paths.
        let stale = cache.get_entry_at("model", 1_000 + 7200).unwrap();
        assert!(!stale.is_fresh);
        assert_eq!(stale.age_secs, 7200);
        assert_eq!(stale.value["context_length"], 128000);
    }

    #[test]
    fn put_preserves_siblings_and_overwrites_same_key() {
        let dir = tempfile::TempDir::new().unwrap();
        let cache = MetadataCache::endpoint_catalog(dir.path());
        cache.put_at("a", json!(1), 100).unwrap();
        cache.put_at("b", json!(2), 100).unwrap();
        cache.put_at("a", json!(3), 200).unwrap();
        assert_eq!(cache.get_at("a", 200), Some(json!(3)));
        assert_eq!(cache.get_at("b", 200), Some(json!(2)));
        // Endpoint TTL is 300s: 301s later is stale.
        assert!(cache.get_at("b", 401).is_none());
    }

    #[test]
    fn corrupt_file_reads_as_miss_and_put_recovers() {
        let dir = tempfile::TempDir::new().unwrap();
        let cache = MetadataCache::new(dir.path(), "meta.json", 60);
        std::fs::write(cache.path(), b"not json{{{").unwrap();
        assert!(cache.get_at("k", 10).is_none());
        cache.put_at("k", json!("v"), 10).unwrap();
        assert_eq!(cache.get_at("k", 11), Some(json!("v")));
        // File is valid JSON on disk now.
        let raw: serde_json::Value =
            serde_json::from_slice(&std::fs::read(cache.path()).unwrap()).unwrap();
        assert_eq!(raw["entries"]["k"]["value"], "v");
    }

    #[test]
    fn prune_removes_only_expired() {
        let dir = tempfile::TempDir::new().unwrap();
        let cache = MetadataCache::new(dir.path(), "meta.json", 100);
        cache.put_at("old", json!(1), 0).unwrap();
        cache.put_at("new", json!(2), 500).unwrap();
        let removed = cache.prune_expired_at(550).unwrap();
        assert_eq!(removed, 1);
        assert!(cache.get_entry_at("old", 550).is_none());
        assert_eq!(cache.get_at("new", 550), Some(json!(2)));
    }

    #[test]
    fn wall_clock_roundtrip_and_parent_creation() {
        let dir = tempfile::TempDir::new().unwrap();
        let nested = dir.path().join("deep/cache");
        let cache = MetadataCache::global_catalog(&nested);
        cache.put("m", json!({"id": "m"})).unwrap();
        assert!(cache.path().exists());
        assert_eq!(cache.get("m"), Some(json!({"id": "m"})));
        assert!(cache.get_entry("m").unwrap().is_fresh);
    }
}
