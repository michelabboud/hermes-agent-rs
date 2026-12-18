//! Durable per-profile messaging mailbox (`<home>/messaging.db`).
//!
//! A profile-local sidecar database, so messaging claims never contend
//! for the long `state.db` writer lock. It holds the six tables of the
//! messaging contract (`routes`, `history`, `inbox`, `sends`, `homes`,
//! `grants`); this module introduces the inbox and route verbs, and the
//! delivery-claim verbs land with their owning task.
//!
//! Every verb opens one short connection, runs one `BEGIN IMMEDIATE`
//! transaction and closes it; async callers wrap a call in
//! `spawn_blocking`. Each connection re-runs the holder's pre-open path
//! guard ([`guard_owned_db_path_bound`]), opens with
//! `SQLITE_OPEN_NOFOLLOW` and without `SQLITE_OPEN_CREATE`, binds the
//! opened file to the identity recorded when the mailbox was opened, and
//! runs the holder's post-open identity check
//! ([`verify_opened_db_identity_bound`]). A symlink or hardlink alias, or
//! a file swapped in after open, is refused before any statement runs.
//! The file is created only by [`Mailbox::open`], exclusively and
//! owner-only (`0600`); there is no in-memory fallback.
//!
//! Composite keys are canonical `serde_json` arrays: K =
//! `[platform,account,chat_key,kind,thread,scope]`, I =
//! `[platform,account,chat,event_id]`, absent fields `null`. Bodies are
//! opaque bytes (the daemon's serialized envelope), capped at
//! [`MAX_BODY_BYTES`]; the mailbox never parses them.
//!
//! Residuals (shared with the holder, documented there): pathname checks
//! cannot close a swap that lands between verification and the first
//! statement of a connection, and the profile home itself is trusted as
//! supplied — daemon-side enumeration of canonical roots guards that.

use std::fs::OpenOptions;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use hermes_contracts::{ContractsError, SessionId};
use rusqlite::{
    Connection, OpenFlags, OptionalExtension, Transaction, TransactionBehavior, params,
};

use crate::holder::{
    DbFileIdentity, guard_owned_db_path_bound, is_busy_error, verify_opened_db_identity_bound,
};
use crate::{StoreError, StoreResult};

/// File name of the mailbox inside a profile home.
pub const MESSAGING_DB_FILE: &str = "messaging.db";

/// Waiting rows admitted per K before [`Claim::Full`].
pub const MAILBOX_CAPACITY: usize = 32;

/// Largest opaque body [`Mailbox::enqueue`] accepts (1 MiB).
pub const MAX_BODY_BYTES: usize = 1024 * 1024;

/// Largest serialized composite key or id accepted. Platform ids are
/// short; this bounds what a malformed caller can write per row.
pub const MAX_KEY_BYTES: usize = 4096;

/// SQLite busy timeout for every mailbox connection.
pub const BUSY_TIMEOUT: Duration = Duration::from_secs(5);

/// `PRAGMA user_version` stamped by this build. A newer file is refused
/// rather than written with an older layout's assumptions.
pub const MESSAGING_SCHEMA_VERSION: i64 = 1;

/// Arity of K: `[platform,account,chat_key,kind,thread,scope]`.
const KEY_ARITY: usize = 6;
/// Arity of I: `[platform,account,chat,event_id]`.
const ID_ARITY: usize = 4;

const STATE_WAITING: &str = "waiting";
const STATE_RUNNING: &str = "running";
/// States [`Mailbox::finish`] may move a running row to.
const FINAL_STATES: [&str; 3] = ["done", "failed", "cancelled"];

/// Settings a route carries after creation or reset.
const DEFAULT_SETTINGS: &str = "{}";

/// SQLite sidecars that must never be symlinks.
const DB_SIDECAR_SUFFIXES: [&str; 3] = ["-wal", "-shm", "-journal"];

/// Retry pause while another opener holds the lock during the WAL switch.
const WAL_RETRY_PAUSE: Duration = Duration::from_millis(10);

/// The messaging contract's schema, installed idempotently.
const SCHEMA_SQL: &str = "\
CREATE TABLE IF NOT EXISTS routes(k TEXT PRIMARY KEY,sid TEXT NOT NULL,model TEXT,settings TEXT NOT NULL DEFAULT '{}');
CREATE TABLE IF NOT EXISTS history(k TEXT,sid TEXT,PRIMARY KEY(k,sid));
CREATE TABLE IF NOT EXISTS inbox(seq INTEGER PRIMARY KEY,id TEXT UNIQUE NOT NULL,k TEXT NOT NULL,body BLOB,state TEXT NOT NULL,ts INTEGER);
CREATE INDEX IF NOT EXISTS waiting ON inbox(k,state,seq);
CREATE TABLE IF NOT EXISTS sends(id TEXT PRIMARY KEY,state TEXT NOT NULL,receipt TEXT,ts INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS homes(p TEXT PRIMARY KEY,route TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS grants(k TEXT,u TEXT,fingerprint TEXT,scope TEXT,PRIMARY KEY(k,u,fingerprint,scope));
";

/// Tables [`SCHEMA_SQL`] must leave in place.
const SCHEMA_TABLES: [&str; 6] = ["routes", "history", "inbox", "sends", "homes", "grants"];

/// Outcome of [`Mailbox::enqueue`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Claim {
    /// Admitted as a waiting row; the committed `seq`.
    New(i64),
    /// This I was already accepted (in any state).
    Duplicate,
    /// K already holds [`MAILBOX_CAPACITY`] waiting rows.
    Full,
}

/// Handle on one verified profile's `messaging.db`.
///
/// Cheap to clone: it holds the path and the file identity recorded at
/// open, never a connection.
#[derive(Debug, Clone)]
pub struct Mailbox {
    path: PathBuf,
    identity: Option<DbFileIdentity>,
}

impl Mailbox {
    /// Open (creating owner-only if absent) `<home>/messaging.db` and
    /// install the messaging schema. Opens nothing else in `home`; the
    /// home must already exist as a directory and is never created.
    pub fn open(home: &Path) -> StoreResult<Self> {
        let home_meta = std::fs::metadata(home).map_err(|source| {
            invalid(format!(
                "messaging profile home {} is not accessible: {source}",
                home.display()
            ))
        })?;
        if !home_meta.is_dir() {
            return Err(invalid(format!(
                "messaging profile home {} is not a directory",
                home.display()
            )));
        }
        let path = home.join(MESSAGING_DB_FILE);
        create_private(&path)?;
        let (mut conn, identity) = connect_verified(&path, None)?;
        enable_wal(&conn)?;
        install_schema(&mut conn)?;
        Ok(Self { path, identity })
    }

    /// The verified `messaging.db` path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Admit one inbound event for K.
    ///
    /// `key` is K and `id` is I, both canonical `serde_json` arrays;
    /// `body` is the caller's opaque envelope; `now` is integer UTC
    /// seconds. The id is checked before capacity, so a redelivered
    /// event is [`Claim::Duplicate`] even when K is full.
    pub fn enqueue(&self, key: &str, id: &str, body: &[u8], now: i64) -> StoreResult<Claim> {
        validate_composite("key", key, KEY_ARITY)?;
        validate_composite("id", id, ID_ARITY)?;
        if body.len() > MAX_BODY_BYTES {
            return Err(invalid(format!(
                "mailbox body is {} bytes, over the {MAX_BODY_BYTES}-byte limit",
                body.len()
            )));
        }
        if now < 0 {
            return Err(invalid(format!(
                "mailbox timestamp {now} is negative; expected UTC seconds"
            )));
        }
        self.write(|tx| {
            let seen = tx
                .query_row("SELECT 1 FROM inbox WHERE id = ?1", [id], |_| Ok(()))
                .optional()?
                .is_some();
            if seen {
                return Ok(Claim::Duplicate);
            }
            let waiting: i64 = tx.query_row(
                "SELECT COUNT(*) FROM inbox WHERE k = ?1 AND state = ?2",
                params![key, STATE_WAITING],
                |row| row.get(0),
            )?;
            if usize::try_from(waiting).unwrap_or(usize::MAX) >= MAILBOX_CAPACITY {
                return Ok(Claim::Full);
            }
            tx.execute(
                "INSERT INTO inbox(id, k, body, state, ts) VALUES (?1, ?2, ?3, ?4, ?5)",
                params![id, key, body, STATE_WAITING, now],
            )?;
            Ok(Claim::New(tx.last_insert_rowid()))
        })
    }

    /// Move K's oldest waiting row to running and return `(seq, body)`.
    ///
    /// `None` when K already has a running row (one turn per K at a
    /// time) or nothing is waiting.
    pub fn take(&self, key: &str) -> StoreResult<Option<(i64, Vec<u8>)>> {
        validate_composite("key", key, KEY_ARITY)?;
        self.write(|tx| {
            let busy = tx
                .query_row(
                    "SELECT 1 FROM inbox WHERE k = ?1 AND state = ?2 LIMIT 1",
                    params![key, STATE_RUNNING],
                    |_| Ok(()),
                )
                .optional()?
                .is_some();
            if busy {
                return Ok(None);
            }
            let next: Option<(i64, Option<Vec<u8>>)> = tx
                .query_row(
                    "SELECT seq, body FROM inbox WHERE k = ?1 AND state = ?2 \
                     ORDER BY seq LIMIT 1",
                    params![key, STATE_WAITING],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )
                .optional()?;
            let Some((seq, body)) = next else {
                return Ok(None);
            };
            let Some(body) = body else {
                return Err(backend(format!(
                    "mailbox row {seq} is waiting without a body; refusing to run it"
                )));
            };
            let moved = tx.execute(
                "UPDATE inbox SET state = ?1 WHERE seq = ?2 AND state = ?3",
                params![STATE_RUNNING, seq, STATE_WAITING],
            )?;
            if moved != 1 {
                return Err(backend(format!(
                    "mailbox row {seq} changed state while being taken ({moved} rows updated)"
                )));
            }
            Ok(Some((seq, body)))
        })
    }

    /// Settle a running row as `done`, `failed` or `cancelled`, dropping
    /// its body. Exactly one running row must match `seq`.
    pub fn finish(&self, seq: i64, state: &str) -> StoreResult<()> {
        if !FINAL_STATES.contains(&state) {
            return Err(invalid(format!(
                "mailbox finish state {state:?} is not one of {FINAL_STATES:?}"
            )));
        }
        self.write(|tx| {
            let updated = tx.execute(
                "UPDATE inbox SET state = ?1, body = NULL WHERE seq = ?2 AND state = ?3",
                params![state, seq, STATE_RUNNING],
            )?;
            if updated != 1 {
                return Err(StoreError::Contracts(ContractsError::Conflict(format!(
                    "mailbox row {seq} is not running ({updated} rows matched); \
                     finish requires exactly one running row"
                ))));
            }
            Ok(())
        })
    }

    /// The session id K routes to, created on first use.
    ///
    /// `reset` rotates K to a fresh session, clears its model and
    /// settings, and keeps the previous id in `history`. A reset on a
    /// route created by this same call returns the new id without
    /// rotating twice. Transcripts are never touched: `state.db` is not
    /// opened here.
    pub fn route(&self, key: &str, reset: bool) -> StoreResult<SessionId> {
        validate_composite("key", key, KEY_ARITY)?;
        self.write(|tx| {
            let minted = SessionId::fresh();
            let inserted = tx.execute(
                "INSERT OR IGNORE INTO routes(k, sid, settings) VALUES (?1, ?2, ?3)",
                params![key, minted.as_str(), DEFAULT_SETTINGS],
            )? == 1;
            let current: String =
                tx.query_row("SELECT sid FROM routes WHERE k = ?1", [key], |row| {
                    row.get(0)
                })?;
            if current.is_empty() {
                return Err(backend(format!("route {key} holds an empty session id")));
            }
            if !reset || inserted {
                return Ok(SessionId::new(current));
            }
            tx.execute(
                "INSERT OR IGNORE INTO history(k, sid) VALUES (?1, ?2)",
                params![key, current],
            )?;
            let next = SessionId::fresh();
            let rotated = tx.execute(
                "UPDATE routes SET sid = ?1, model = NULL, settings = ?2 WHERE k = ?3",
                params![next.as_str(), DEFAULT_SETTINGS, key],
            )?;
            if rotated != 1 {
                return Err(backend(format!(
                    "route {key} vanished during reset ({rotated} rows updated)"
                )));
            }
            Ok(next)
        })
    }

    /// A fresh verified connection to this mailbox's file, bound to the
    /// identity recorded at [`Mailbox::open`].
    pub(crate) fn connection(&self) -> StoreResult<Connection> {
        let (conn, _) = connect_verified(&self.path, Some(self.identity))?;
        Ok(conn)
    }

    /// Run `f` inside one `BEGIN IMMEDIATE` transaction on a fresh
    /// connection; commit on `Ok`, roll back (on drop) on `Err`.
    fn write<R>(&self, f: impl FnOnce(&Transaction<'_>) -> StoreResult<R>) -> StoreResult<R> {
        let mut conn = self.connection()?;
        let started = Instant::now();
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|err| busy_or(err, started))?;
        let out = f(&tx)?;
        tx.commit().map_err(|err| busy_or(err, started))?;
        Ok(out)
    }
}

fn invalid(message: String) -> StoreError {
    StoreError::Contracts(ContractsError::InvalidInput(message))
}

fn backend(message: String) -> StoreError {
    StoreError::Contracts(ContractsError::Backend(message))
}

/// Map a lock-wait failure to the store's [`StoreError::WriteBusy`].
fn busy_or(err: rusqlite::Error, started: Instant) -> StoreError {
    if is_busy_error(&err) {
        StoreError::WriteBusy {
            waited_s: started.elapsed().as_secs_f64(),
        }
    } else {
        err.into()
    }
}

/// Require `raw` to be the canonical `serde_json` form of an array of
/// `arity` scalars (string, integer or null). Canonical form makes
/// string equality in SQL equal to logical equality of the key.
fn validate_composite(label: &str, raw: &str, arity: usize) -> StoreResult<()> {
    if raw.len() > MAX_KEY_BYTES {
        return Err(invalid(format!(
            "mailbox {label} is {} bytes, over the {MAX_KEY_BYTES}-byte limit",
            raw.len()
        )));
    }
    let value: serde_json::Value = serde_json::from_str(raw)
        .map_err(|err| invalid(format!("mailbox {label} is not JSON: {err}")))?;
    let Some(items) = value.as_array() else {
        return Err(invalid(format!("mailbox {label} must be a JSON array")));
    };
    if items.len() != arity {
        return Err(invalid(format!(
            "mailbox {label} has {} elements, expected {arity}",
            items.len()
        )));
    }
    for item in items {
        let scalar = match item {
            serde_json::Value::Null | serde_json::Value::String(_) => true,
            serde_json::Value::Number(n) => n.is_i64() || n.is_u64(),
            _ => false,
        };
        if !scalar {
            return Err(invalid(format!(
                "mailbox {label} element {item} must be a string, integer or null"
            )));
        }
    }
    let canonical = serde_json::to_string(&value)
        .map_err(|err| invalid(format!("mailbox {label} cannot be re-serialized: {err}")))?;
    if canonical != raw {
        return Err(invalid(format!(
            "mailbox {label} is not in canonical serde_json form"
        )));
    }
    Ok(())
}

/// Create `path` exclusively, owner-only, without following a symlink.
/// An existing entry (another opener won the race, or a prior run) is
/// left to the guard and the verified open to judge.
fn create_private(path: &Path) -> StoreResult<()> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.mode(0o600).custom_flags(libc::O_NOFOLLOW);
    }
    match options.open(path) {
        Ok(_) => Ok(()),
        Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => Ok(()),
        Err(err) => Err(err.into()),
    }
}

/// Guard, open no-follow without create, bind identity, verify.
///
/// `expected` is `None` at first open (record the identity) and
/// `Some(recorded)` afterwards (the file must still be that inode).
fn connect_verified(
    path: &Path,
    expected: Option<Option<DbFileIdentity>>,
) -> StoreResult<(Connection, Option<DbFileIdentity>)> {
    let (resolved, identity) = guard_owned_db_path_bound(path)?;
    let meta = std::fs::symlink_metadata(path).map_err(|source| {
        invalid(format!(
            "messaging database {} is missing ({source}); it is only created by Mailbox::open",
            path.display()
        ))
    })?;
    if !meta.file_type().is_file() {
        return Err(invalid(format!(
            "refusing messaging database {}: it is not a regular file (a symlink alias \
             is never followed)",
            path.display()
        )));
    }
    for suffix in DB_SIDECAR_SUFFIXES {
        let mut name = path.as_os_str().to_os_string();
        name.push(suffix);
        let sidecar = PathBuf::from(name);
        if let Ok(side) = std::fs::symlink_metadata(&sidecar)
            && side.file_type().is_symlink()
        {
            return Err(invalid(format!(
                "refusing messaging database {}: its sidecar {} is a symlink",
                path.display(),
                sidecar.display()
            )));
        }
    }
    if let Some(recorded) = expected
        && !same_file(recorded.as_ref(), identity.as_ref())
    {
        return Err(invalid(format!(
            "refusing messaging database {}: the file was replaced after the mailbox \
             opened it",
            path.display()
        )));
    }
    let conn = Connection::open_with_flags(
        path,
        OpenFlags::SQLITE_OPEN_READ_WRITE
            | OpenFlags::SQLITE_OPEN_NO_MUTEX
            | OpenFlags::SQLITE_OPEN_NOFOLLOW,
    )?;
    verify_opened_db_identity_bound(&conn, &resolved, identity.as_ref())?;
    conn.busy_timeout(BUSY_TIMEOUT)?;
    Ok((conn, identity))
}

/// Same (device, inode); link counts are checked by the guard itself.
fn same_file(recorded: Option<&DbFileIdentity>, now: Option<&DbFileIdentity>) -> bool {
    match (recorded, now) {
        (Some(a), Some(b)) => a.dev == b.dev && a.ino == b.ino,
        (None, None) => true,
        _ => false,
    }
}

/// Switch to WAL, retrying while a concurrent opener holds the lock.
fn enable_wal(conn: &Connection) -> StoreResult<()> {
    let started = Instant::now();
    loop {
        match conn.query_row("PRAGMA journal_mode=WAL", [], |row| row.get::<_, String>(0)) {
            Ok(mode) if mode.eq_ignore_ascii_case("wal") => return Ok(()),
            Ok(mode) => {
                return Err(backend(format!(
                    "messaging journal_mode is {mode:?}, expected WAL"
                )));
            }
            Err(err) if is_busy_error(&err) && started.elapsed() < BUSY_TIMEOUT => {
                std::thread::sleep(WAL_RETRY_PAUSE);
            }
            Err(err) => return Err(busy_or(err, started)),
        }
    }
}

/// Install the schema in one `BEGIN IMMEDIATE` transaction, then reread
/// it under the same transaction: a caller that lost the creation race
/// sees the winner's tables, and a missing one is an error.
fn install_schema(conn: &mut Connection) -> StoreResult<()> {
    let started = Instant::now();
    let tx = conn
        .transaction_with_behavior(TransactionBehavior::Immediate)
        .map_err(|err| busy_or(err, started))?;
    let version: i64 = tx.query_row("PRAGMA user_version", [], |row| row.get(0))?;
    if version > MESSAGING_SCHEMA_VERSION {
        return Err(StoreError::UnsupportedVersion { found: version });
    }
    tx.execute_batch(SCHEMA_SQL)?;
    if version < MESSAGING_SCHEMA_VERSION {
        tx.pragma_update(None, "user_version", MESSAGING_SCHEMA_VERSION)?;
    }
    for table in SCHEMA_TABLES {
        let present = tx
            .query_row(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?1",
                [table],
                |_| Ok(()),
            )
            .optional()?
            .is_some();
        if !present {
            return Err(backend(format!(
                "messaging table {table} is missing after schema install"
            )));
        }
    }
    tx.commit().map_err(|err| busy_or(err, started))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::{Arc, Barrier};

    use rusqlite::{Connection, OpenFlags};
    use serde::Serialize;
    use tempfile::TempDir;

    /// Test-local stand-in for the daemon's immutable `Queued`
    /// envelope: the mailbox only ever sees its serialized bytes.
    #[derive(Serialize)]
    struct QueuedFixture<'a> {
        text: &'a str,
        n: usize,
    }

    fn queued(n: usize) -> Vec<u8> {
        serde_json::to_vec(&QueuedFixture { text: "hello", n }).unwrap()
    }

    fn k(chat: &str) -> String {
        serde_json::to_string(&serde_json::json!([
            "telegram", "main", chat, "dm", null, null
        ]))
        .unwrap()
    }

    fn i(event: &str) -> String {
        serde_json::to_string(&serde_json::json!(["telegram", "main", "42", event])).unwrap()
    }

    fn inspect(path: &Path) -> Connection {
        Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY).unwrap()
    }

    fn file_bytes(path: &Path) -> Vec<u8> {
        std::fs::read(path).unwrap()
    }

    #[test]
    fn mailbox_race() {
        const RACERS: usize = 8;
        let home = TempDir::new().unwrap();
        let barrier = Arc::new(Barrier::new(RACERS));
        let handles: Vec<_> = (0..RACERS)
            .map(|_| {
                let home = home.path().to_path_buf();
                let barrier = Arc::clone(&barrier);
                std::thread::spawn(move || {
                    // Every racer opens its own mailbox on a fresh
                    // profile, so creation and enqueue both race.
                    barrier.wait();
                    let mailbox = Mailbox::open(&home).unwrap();
                    mailbox
                        .enqueue(&k("42"), &i("e1"), &queued(1), 100)
                        .unwrap()
                })
            })
            .collect();
        let claims: Vec<Claim> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        let new: Vec<i64> = claims
            .iter()
            .filter_map(|c| match c {
                Claim::New(seq) => Some(*seq),
                _ => None,
            })
            .collect();
        assert_eq!(new.len(), 1, "exactly one racer admits: {claims:?}");
        assert_eq!(
            claims.iter().filter(|c| **c == Claim::Duplicate).count(),
            RACERS - 1
        );
        let conn = inspect(&home.path().join(MESSAGING_DB_FILE));
        let rows: i64 = conn
            .query_row("SELECT COUNT(*) FROM inbox", [], |r| r.get(0))
            .unwrap();
        assert_eq!(rows, 1);
        let seq: i64 = conn
            .query_row("SELECT seq FROM inbox", [], |r| r.get(0))
            .unwrap();
        assert_eq!(seq, new[0], "returned seq is the committed rowid");
    }

    #[test]
    fn mailbox_fifo() {
        let home = TempDir::new().unwrap();
        let mailbox = Mailbox::open(home.path()).unwrap();
        let key = k("42");
        let mut seqs = Vec::new();
        for n in 0..MAILBOX_CAPACITY {
            match mailbox
                .enqueue(&key, &i(&format!("e{n}")), &queued(n), 100 + n as i64)
                .unwrap()
            {
                Claim::New(seq) => seqs.push(seq),
                other => panic!("enqueue {n} expected New, got {other:?}"),
            }
        }
        let overflow = i("overflow");
        assert_eq!(
            mailbox.enqueue(&key, &overflow, &queued(99), 200).unwrap(),
            Claim::Full
        );
        // Duplicate id is checked before capacity.
        assert_eq!(
            mailbox.enqueue(&key, &i("e0"), &queued(0), 201).unwrap(),
            Claim::Duplicate
        );
        // Another chat has its own capacity.
        assert!(matches!(
            mailbox
                .enqueue(&k("7"), &i("other"), &queued(0), 202)
                .unwrap(),
            Claim::New(_)
        ));

        let (seq, body) = mailbox.take(&key).unwrap().expect("oldest waiting");
        assert_eq!(seq, seqs[0]);
        assert_eq!(body, queued(0));
        // One running row per K: nothing more until it finishes.
        assert_eq!(mailbox.take(&key).unwrap(), None);

        assert!(matches!(
            mailbox.enqueue(&key, &overflow, &queued(99), 203).unwrap(),
            Claim::New(_)
        ));

        mailbox.finish(seq, "done").unwrap();
        let conn = inspect(&home.path().join(MESSAGING_DB_FILE));
        let (state, body): (String, Option<Vec<u8>>) = conn
            .query_row("SELECT state, body FROM inbox WHERE seq = ?1", [seq], |r| {
                Ok((r.get(0)?, r.get(1)?))
            })
            .unwrap();
        assert_eq!(state, "done");
        assert_eq!(body, None, "finished rows drop their body");
        // finish requires exactly one running row.
        assert!(mailbox.finish(seq, "done").is_err());

        let (next, body) = mailbox.take(&key).unwrap().expect("second oldest");
        assert_eq!(next, seqs[1]);
        assert_eq!(body, queued(1));
        assert!(
            mailbox.finish(next, "waiting").is_err(),
            "not a final state"
        );
        mailbox.finish(next, "failed").unwrap();
    }

    #[test]
    fn mailbox_limits_and_inputs() {
        let home = TempDir::new().unwrap();
        let mailbox = Mailbox::open(home.path()).unwrap();
        let key = k("42");

        let big = vec![0u8; MAX_BODY_BYTES + 1];
        assert!(mailbox.enqueue(&key, &i("big"), &big, 1).is_err());
        let exact = vec![1u8; MAX_BODY_BYTES];
        assert!(matches!(
            mailbox.enqueue(&key, &i("exact"), &exact, 1).unwrap(),
            Claim::New(_)
        ));

        // Composite keys must be canonical serde_json arrays.
        assert!(
            mailbox
                .enqueue("telegram:main:42", &i("x"), b"{}", 1)
                .is_err()
        );
        assert!(
            mailbox
                .enqueue(
                    r#"[ "telegram","main","42","dm",null,null]"#,
                    &i("x"),
                    b"{}",
                    1
                )
                .is_err()
        );
        assert!(
            mailbox
                .enqueue(&key, r#"["telegram","main"]"#, b"{}", 1)
                .is_err()
        );
        assert!(mailbox.take(r#"{"k":1}"#).is_err());
        assert!(mailbox.route("not json", false).is_err());

        let conn = inspect(&home.path().join(MESSAGING_DB_FILE));
        let rows: i64 = conn
            .query_row("SELECT COUNT(*) FROM inbox", [], |r| r.get(0))
            .unwrap();
        assert_eq!(rows, 1, "refused inputs write nothing");

        // An unknown seq is not silently accepted.
        assert!(mailbox.finish(9_999, "done").is_err());
        // Empty mailbox for an unseen key.
        assert_eq!(mailbox.take(&k("nobody")).unwrap(), None);
    }

    #[test]
    fn route_restart_reset() {
        let home_a = TempDir::new().unwrap();
        let home_b = TempDir::new().unwrap();
        let key = k("42");

        let first = Mailbox::open(home_a.path())
            .unwrap()
            .route(&key, false)
            .unwrap();
        // Reopen: same session survives a restart.
        let reopened = Mailbox::open(home_a.path()).unwrap();
        assert_eq!(reopened.route(&key, false).unwrap(), first);

        let db_a = home_a.path().join(MESSAGING_DB_FILE);
        {
            let conn = Connection::open(&db_a).unwrap();
            conn.execute(
                "UPDATE routes SET model = 'm', settings = '{\"x\":1}' WHERE k = ?1",
                [&key],
            )
            .unwrap();
        }
        let reset = reopened.route(&key, true).unwrap();
        assert_ne!(reset, first, "reset mints a fresh session");
        assert_eq!(reopened.route(&key, false).unwrap(), reset);
        assert_eq!(
            Mailbox::open(home_a.path())
                .unwrap()
                .route(&key, false)
                .unwrap(),
            reset
        );

        let conn = inspect(&db_a);
        let (model, settings): (Option<String>, String) = conn
            .query_row(
                "SELECT model, settings FROM routes WHERE k = ?1",
                [&key],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .unwrap();
        assert_eq!(model, None);
        assert_eq!(settings, "{}");
        let history: Vec<String> = conn
            .prepare("SELECT sid FROM history WHERE k = ?1")
            .unwrap()
            .query_map([&key], |r| r.get(0))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(history, vec![first.as_str().to_owned()]);

        // Reset on a fresh key: the new row is already fresh, nothing
        // goes to history.
        let fresh_key = k("fresh");
        reopened.route(&fresh_key, true).unwrap();
        let fresh_history: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM history WHERE k = ?1",
                [&fresh_key],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(fresh_history, 0);

        // Profile isolation: separate databases, separate sessions.
        let other = Mailbox::open(home_b.path())
            .unwrap()
            .route(&key, false)
            .unwrap();
        assert_ne!(other, first);
        assert_ne!(other, reset);
        assert_eq!(reopened.route(&key, false).unwrap(), reset);

        // Never touches state.db.
        assert!(!home_a.path().join("state.db").exists());
        assert!(!home_b.path().join("state.db").exists());
    }

    fn fixture_db(dir: &Path) -> std::path::PathBuf {
        let path = dir.join("fixture.db");
        let conn = Connection::open(&path).unwrap();
        conn.execute_batch("CREATE TABLE keep(v TEXT); INSERT INTO keep VALUES ('x');")
            .unwrap();
        drop(conn);
        path
    }

    fn table_names(path: &Path) -> Vec<String> {
        inspect(path)
            .prepare("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")
            .unwrap()
            .query_map([], |r| r.get(0))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap()
    }

    #[cfg(unix)]
    #[test]
    fn mailbox_alias_refused() {
        // Symlink into another directory (another profile's DB).
        let elsewhere = TempDir::new().unwrap();
        let fixture = fixture_db(elsewhere.path());
        let before = file_bytes(&fixture);
        let home = TempDir::new().unwrap();
        std::os::unix::fs::symlink(&fixture, home.path().join(MESSAGING_DB_FILE)).unwrap();
        assert!(Mailbox::open(home.path()).is_err());
        assert_eq!(file_bytes(&fixture), before, "no writes through the alias");
        assert_eq!(table_names(&fixture), vec!["keep".to_owned()]);

        // Symlink to a sibling in the same home (e.g. state.db).
        let home = TempDir::new().unwrap();
        let sibling = fixture_db(home.path());
        let before = file_bytes(&sibling);
        std::os::unix::fs::symlink(&sibling, home.path().join(MESSAGING_DB_FILE)).unwrap();
        assert!(Mailbox::open(home.path()).is_err());
        assert_eq!(file_bytes(&sibling), before);
        assert_eq!(table_names(&sibling), vec!["keep".to_owned()]);

        // Hardlink alias.
        let home = TempDir::new().unwrap();
        let other = TempDir::new().unwrap();
        let fixture = fixture_db(other.path());
        let before = file_bytes(&fixture);
        std::fs::hard_link(&fixture, home.path().join(MESSAGING_DB_FILE)).unwrap();
        assert!(Mailbox::open(home.path()).is_err());
        assert_eq!(file_bytes(&fixture), before);

        // Swapped after open: the next connection refuses too.
        let home = TempDir::new().unwrap();
        let mailbox = Mailbox::open(home.path()).unwrap();
        let db = home.path().join(MESSAGING_DB_FILE);
        std::fs::rename(&db, home.path().join("moved.db")).unwrap();
        let other = TempDir::new().unwrap();
        let fixture = fixture_db(other.path());
        let before = file_bytes(&fixture);
        std::os::unix::fs::symlink(&fixture, &db).unwrap();
        assert!(mailbox.enqueue(&k("42"), &i("e"), b"{}", 1).is_err());
        assert!(mailbox.route(&k("42"), false).is_err());
        assert_eq!(file_bytes(&fixture), before);
    }

    #[cfg(unix)]
    #[test]
    fn mailbox_created_private() {
        use std::os::unix::fs::PermissionsExt as _;
        let home = TempDir::new().unwrap();
        Mailbox::open(home.path()).unwrap();
        let meta = std::fs::metadata(home.path().join(MESSAGING_DB_FILE)).unwrap();
        assert_eq!(meta.permissions().mode() & 0o777, 0o600);
        // Absent profile home is refused, never created.
        let missing = home.path().join("no-such-profile");
        assert!(Mailbox::open(&missing).is_err());
        assert!(!missing.exists());
    }
}
