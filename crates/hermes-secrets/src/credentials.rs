//! Credentials DB (Wave 2-E): secrets-owned SQLite at an *injected*
//! path (in production `<profile>/credentials.db`; in tests a TempDir
//! file). This crate owns this file exclusively — it never opens
//! `state.db`, `cron.db`, `metrics.db`, or any sibling component's DB,
//! and the path is never resolved from a profile home here.
//!
//! Schema: `credentials(key TEXT PRIMARY KEY, value_blob BLOB NOT NULL,
//! updated INTEGER NOT NULL)` where `updated` is unix seconds.
//! Values are stored as-is bytes (plaintext at rest): encryption at
//! rest (age) is Wave 3 hardening — noted, not half-implemented.
//!
//! Concurrency: every operation takes the fd-lock sidecar
//! (`<db>.lock`) — shared for reads, exclusive for writes — and the
//! connection runs under a mutex with a busy timeout, so one store is
//! safe to share across threads and processes serialize through the
//! sidecar rather than corrupting the file.

use std::future::Future;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use rusqlite::{Connection, params};
use secrecy::SecretString;
use zeroize::Zeroize;

use crate::{ExposeSecret, SecretError, SecretSource};

fn now_unix_seconds() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Secrets-owned credentials store over a single SQLite file.
pub struct CredentialsStore {
    path: PathBuf,
    lock_path: PathBuf,
    sidecar: Mutex<fd_lock::RwLock<std::fs::File>>,
    connection: Mutex<Connection>,
}

impl std::fmt::Debug for CredentialsStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CredentialsStore")
            .field("path", &self.path)
            .finish_non_exhaustive()
    }
}

impl CredentialsStore {
    /// Open (creating `0600` on unix) the credentials DB at `path`.
    pub fn open(path: impl Into<PathBuf>) -> Result<Self, SecretError> {
        let path = path.into();
        let err = |message: String| SecretError::Credentials {
            path: path.display().to_string(),
            message,
        };
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| err(format!("create parent dir: {e}")))?;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            std::fs::OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(false)
                .mode(0o600)
                .open(&path)
                .map_err(|e| err(format!("create file: {e}")))?;
        }
        #[cfg(not(unix))]
        {
            let _ = std::fs::OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(false)
                .open(&path)
                .map_err(|e| err(format!("create file: {e}")))?;
        }
        let connection = Connection::open(&path).map_err(|e| err(format!("open sqlite: {e}")))?;
        connection
            .busy_timeout(std::time::Duration::from_secs(5))
            .map_err(|e| err(format!("busy timeout: {e}")))?;
        connection
            .execute_batch(
                "CREATE TABLE IF NOT EXISTS credentials (
                     key TEXT PRIMARY KEY,
                     value_blob BLOB NOT NULL,
                     updated INTEGER NOT NULL
                 );",
            )
            .map_err(|e| err(format!("create schema: {e}")))?;
        let lock_path = {
            let mut p = path.clone().into_os_string();
            p.push(".lock");
            PathBuf::from(p)
        };
        let mut lock_opts = std::fs::OpenOptions::new();
        lock_opts.read(true).write(true).create(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            lock_opts.mode(0o600);
        }
        let lock_file = lock_opts
            .open(&lock_path)
            .map_err(|e| err(format!("open lock sidecar: {e}")))?;
        Ok(CredentialsStore {
            path,
            lock_path,
            sidecar: Mutex::new(fd_lock::RwLock::new(lock_file)),
            connection: Mutex::new(connection),
        })
    }

    pub fn path(&self) -> &std::path::Path {
        &self.path
    }

    /// The fd-lock sidecar path (`<db>.lock`).
    pub fn lock_path(&self) -> &std::path::Path {
        &self.lock_path
    }

    fn cred_err(&self, message: String) -> SecretError {
        SecretError::Credentials {
            path: self.path.display().to_string(),
            message,
        }
    }

    // fd_lock's `RwLock::write` needs `&mut`, so the sidecar lives behind
    // a std Mutex; each operation locks the mutex, takes the fd-lock
    // guard (shared for reads, exclusive — blocking — for writes), and
    // drops both at the end of the operation. The guard pattern is
    // inlined per operation because it borrows the mutex guard.

    /// Insert or replace `key`'s value (stored as-is bytes).
    pub fn put(&self, key: &str, value: &SecretString) -> Result<(), SecretError> {
        let mut sidecar = self
            .sidecar
            .lock()
            .map_err(|_| self.cred_err("sidecar lock poisoned".to_string()))?;
        let _guard = sidecar
            .write()
            .map_err(|e| self.cred_err(format!("acquire write lock: {e}")))?;
        let conn = self
            .connection
            .lock()
            .map_err(|_| self.cred_err("connection lock poisoned".to_string()))?;
        conn.execute(
            "INSERT INTO credentials (key, value_blob, updated) VALUES (?1, ?2, ?3)
             ON CONFLICT(key) DO UPDATE SET value_blob = excluded.value_blob,
                                            updated = excluded.updated",
            params![key, value.expose_secret().as_bytes(), now_unix_seconds()],
        )
        .map_err(|e| self.cred_err(format!("put: {e}")))?;
        Ok(())
    }

    /// Fetch `key`'s value, if present.
    pub fn get(&self, key: &str) -> Result<Option<SecretString>, SecretError> {
        let sidecar = self
            .sidecar
            .lock()
            .map_err(|_| self.cred_err("sidecar lock poisoned".to_string()))?;
        let _guard = sidecar
            .read()
            .map_err(|e| self.cred_err(format!("acquire read lock: {e}")))?;
        let conn = self
            .connection
            .lock()
            .map_err(|_| self.cred_err("connection lock poisoned".to_string()))?;
        let mut stmt = conn
            .prepare("SELECT value_blob FROM credentials WHERE key = ?1")
            .map_err(|e| self.cred_err(format!("prepare get: {e}")))?;
        let mut rows = stmt
            .query(params![key])
            .map_err(|e| self.cred_err(format!("get: {e}")))?;
        let found = match rows
            .next()
            .map_err(|e| self.cred_err(format!("get: {e}")))?
        {
            None => None,
            Some(row) => {
                let mut blob: Vec<u8> = row
                    .get(0)
                    .map_err(|e| self.cred_err(format!("decode blob: {e}")))?;
                let text = String::from_utf8(blob.clone())
                    .map_err(|_| self.cred_err(format!("value for '{key}' is not UTF-8")))?;
                blob.zeroize();
                let mut text = text;
                let secret = SecretString::new(text.clone().into_boxed_str());
                text.zeroize();
                Some(secret)
            }
        };
        Ok(found)
    }

    /// Delete `key`; returns whether a row was removed.
    pub fn delete(&self, key: &str) -> Result<bool, SecretError> {
        let mut sidecar = self
            .sidecar
            .lock()
            .map_err(|_| self.cred_err("sidecar lock poisoned".to_string()))?;
        let _guard = sidecar
            .write()
            .map_err(|e| self.cred_err(format!("acquire write lock: {e}")))?;
        let conn = self
            .connection
            .lock()
            .map_err(|_| self.cred_err("connection lock poisoned".to_string()))?;
        let n = conn
            .execute("DELETE FROM credentials WHERE key = ?1", params![key])
            .map_err(|e| self.cred_err(format!("delete: {e}")))?;
        Ok(n > 0)
    }

    /// All stored key names, sorted (never values).
    pub fn list_keys(&self) -> Result<Vec<String>, SecretError> {
        let sidecar = self
            .sidecar
            .lock()
            .map_err(|_| self.cred_err("sidecar lock poisoned".to_string()))?;
        let _guard = sidecar
            .read()
            .map_err(|e| self.cred_err(format!("acquire read lock: {e}")))?;
        let conn = self
            .connection
            .lock()
            .map_err(|_| self.cred_err("connection lock poisoned".to_string()))?;
        let mut stmt = conn
            .prepare("SELECT key FROM credentials ORDER BY key")
            .map_err(|e| self.cred_err(format!("prepare list: {e}")))?;
        let rows = stmt
            .query_map([], |row| row.get::<_, String>(0))
            .map_err(|e| self.cred_err(format!("list: {e}")))?;
        let mut keys = Vec::new();
        for row in rows {
            keys.push(row.map_err(|e| self.cred_err(format!("list: {e}")))?);
        }
        Ok(keys)
    }

    pub fn len(&self) -> Result<usize, SecretError> {
        Ok(self.list_keys()?.len())
    }

    pub fn is_empty(&self) -> Result<bool, SecretError> {
        Ok(self.len()? == 0)
    }
}

impl SecretSource for CredentialsStore {
    fn source_id(&self) -> &str {
        "credentials-db"
    }

    fn fetch<'a>(
        &'a self,
        name: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<Option<SecretString>, SecretError>> + Send + 'a>> {
        let found = self.get(name);
        Box::pin(async move { found })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn secret(v: &str) -> SecretString {
        SecretString::new(v.to_string().into_boxed_str())
    }

    #[tokio::test]
    async fn roundtrip_put_get_delete_list() {
        let dir = tempfile::TempDir::new().unwrap();
        let db = dir.path().join("credentials.db");
        let store = CredentialsStore::open(&db).unwrap();
        assert!(store.is_empty().unwrap());
        store.put("API_KEY", &secret("alpha-secret")).unwrap();
        store.put("OTHER", &secret("other-value")).unwrap();
        assert_eq!(
            store.get("API_KEY").unwrap().unwrap().expose_secret(),
            "alpha-secret"
        );
        // Overwrite replaces.
        store.put("API_KEY", &secret("rotated")).unwrap();
        assert_eq!(
            store.get("API_KEY").unwrap().unwrap().expose_secret(),
            "rotated"
        );
        assert!(store.get("MISSING").unwrap().is_none());
        assert_eq!(store.list_keys().unwrap(), vec!["API_KEY", "OTHER"]);
        assert!(store.delete("OTHER").unwrap());
        assert!(!store.delete("OTHER").unwrap());
        assert_eq!(store.list_keys().unwrap(), vec!["API_KEY"]);
        // Database persists across reopen (own file).
        drop(store);
        let reopened = CredentialsStore::open(&db).unwrap();
        assert_eq!(
            reopened.get("API_KEY").unwrap().unwrap().expose_secret(),
            "rotated"
        );
        // As a SecretSource.
        assert_eq!(reopened.source_id(), "credentials-db");
        let fetched = reopened.fetch("API_KEY").await.unwrap().unwrap();
        assert_eq!(fetched.expose_secret(), "rotated");
    }

    #[test]
    fn sidecar_lock_contention_smoke() {
        let dir = tempfile::TempDir::new().unwrap();
        let db = dir.path().join("credentials.db");
        let store = CredentialsStore::open(&db).unwrap();
        let lock_path = store.lock_path.clone();

        // Hold the exclusive sidecar lock from a second handle: a
        // try-write must fail while held and succeed after release.
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&lock_path)
            .unwrap();
        let mut lock = fd_lock::RwLock::new(file);
        let held = lock.write().unwrap();
        let file2 = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&lock_path)
            .unwrap();
        let mut lock2 = fd_lock::RwLock::new(file2);
        assert!(
            lock2.try_write().is_err(),
            "sidecar try_write succeeded while the write lock was held"
        );
        drop(held);

        // And a blocking store write proceeds once the lock is free.
        store.put("K", &secret("v")).unwrap();
        assert_eq!(store.get("K").unwrap().unwrap().expose_secret(), "v");
    }

    #[cfg(unix)]
    #[test]
    fn store_file_is_0600() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::TempDir::new().unwrap();
        let db = dir.path().join("credentials.db");
        let _store = CredentialsStore::open(&db).unwrap();
        let mode = std::fs::metadata(&db).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);
    }
}
