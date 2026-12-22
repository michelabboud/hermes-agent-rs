//! Durable per-profile messaging mailbox (`<home>/messaging.db`).
//!
//! A profile-local sidecar database, so messaging claims never contend
//! for the long `state.db` writer lock. It holds the six tables of the
//! messaging contract (`routes`, `history`, `inbox`, `sends`, `homes`,
//! `grants`); this module carries the inbox and route verbs, the
//! steering verbs (`mark_steering`, `defer`), the once-only control
//! claim (`claim_control`, `release_control`), the verbs of `/stop` and
//! `/discard` (`waiting`, `cancel_waiting`, `discard`), the delivery-claim
//! verbs (`reserve`, `settle`, `send_state`), startup `recover`, the route-scoped model, settings and queued title, the
//! per-platform homes, the compare-and-set `adopt` and `rotate`, the
//! route's session history (`remember`, `owns`, `owned`, `resume`,
//! `branch`), and the exact-call approval grants (`grant`, `granted`),
//! keyed by a call fingerprint, never the call's arguments.
//!
//! `history` is what a route owns: every session it has had, its current
//! one included. A verb that gives a route a session records it there in
//! the same transaction, so neither exists without the other. Ownership
//! is never inferred from a session's source or id: a route written before
//! this was recorded gains its current session and nothing else.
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
/// An input handed to the turn already running, not yet settled.
const STATE_STEERING: &str = "steering";
const STATE_DONE: &str = "done";
const STATE_CANCELLED: &str = "cancelled";
/// An input that may or may not have been acted on; never replayed.
const STATE_UNCERTAIN: &str = "uncertain";
/// An uncertain input its chat has given up on ([`Mailbox::discard`]).
const STATE_ACKNOWLEDGED: &str = "acknowledged";
/// States [`Mailbox::finish`] may move a running or steering row to.
const FINAL_STATES: [&str; 4] = [STATE_DONE, "failed", STATE_CANCELLED, STATE_UNCERTAIN];

const SEND_SENDING: &str = "sending";
const SEND_DELIVERED: &str = "delivered";
const SEND_FAILED: &str = "failed";
const SEND_UNCERTAIN: &str = "uncertain";
/// States [`Mailbox::settle`] may move a `sending` claim to.
const SETTLE_STATES: [&str; 3] = [SEND_DELIVERED, SEND_FAILED, SEND_UNCERTAIN];

/// Arity of a home key: `[platform,account]`.
const HOME_ARITY: usize = 2;

/// Largest settings or home JSON document stored per row (64 KiB).
pub const MAX_JSON_BYTES: usize = 64 * 1024;

/// Largest receipt, model name or session id accepted.
const MAX_TOKEN_BYTES: usize = 1024;

/// Length of a grant fingerprint: a SHA-256 digest in hex.
const FINGERPRINT_HEX_LEN: usize = 64;

/// Settings a route carries after creation or reset.
const DEFAULT_SETTINGS: &str = "{}";

/// Settings key of a title waiting for its session's first row.
const PENDING_TITLE_KEY: &str = "pending_title";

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
        validate_now(now)?;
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

    /// Claim the one right to act on control event `id` (I) of K, such as
    /// `/stop`.
    ///
    /// `true` when this call inserted the claim, a row that is terminal
    /// from the start and has no body; `false` when I was already accepted,
    /// as a control or as a message, so a redelivered control never acts
    /// twice, across restarts. It ignores capacity: a full queue must not
    /// block a stop. `now` is integer UTC seconds.
    pub fn claim_control(&self, k: &str, id: &str, now: i64) -> StoreResult<bool> {
        validate_composite("key", k, KEY_ARITY)?;
        validate_composite("id", id, ID_ARITY)?;
        validate_now(now)?;
        self.write(|tx| {
            let inserted = tx.execute(
                "INSERT OR IGNORE INTO inbox(id, k, body, state, ts) \
                 VALUES (?1, ?2, NULL, ?3, ?4)",
                params![id, k, STATE_DONE, now],
            )?;
            Ok(inserted == 1)
        })
    }

    /// Give back a claim [`Mailbox::claim_control`] granted, because the
    /// control event then failed and must act when it is delivered again.
    ///
    /// Only the caller that was granted the claim may do this: a settled
    /// message looks the same. `false` when K holds no such row.
    pub fn release_control(&self, k: &str, id: &str) -> StoreResult<bool> {
        validate_composite("key", k, KEY_ARITY)?;
        validate_composite("id", id, ID_ARITY)?;
        self.write(|tx| {
            let deleted = tx.execute(
                "DELETE FROM inbox WHERE id = ?1 AND k = ?2 AND state = ?3 AND body IS NULL",
                params![id, k, STATE_DONE],
            )?;
            Ok(deleted == 1)
        })
    }

    /// How many rows of K are waiting and the highest `seq` among them;
    /// `None` when nothing is.
    pub fn waiting(&self, k: &str) -> StoreResult<Option<(usize, i64)>> {
        validate_composite("key", k, KEY_ARITY)?;
        let (count, last): (i64, Option<i64>) = self.connection()?.query_row(
            "SELECT COUNT(*), MAX(seq) FROM inbox WHERE k = ?1 AND state = ?2",
            params![k, STATE_WAITING],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )?;
        Ok(last.map(|last| (usize::try_from(count).unwrap_or(usize::MAX), last)))
    }

    /// Cancel K's waiting rows up to and including `seq` `through`, drop
    /// their bodies, and return how many there were.
    ///
    /// Rows that run, steer or arrived after `through` stay as they are. A
    /// cancelled row keeps its id, so the message is not accepted again.
    pub fn cancel_waiting(&self, k: &str, through: i64) -> StoreResult<usize> {
        validate_composite("key", k, KEY_ARITY)?;
        self.write(|tx| {
            Ok(tx.execute(
                "UPDATE inbox SET state = ?1, body = NULL \
                 WHERE k = ?2 AND state = ?3 AND seq <= ?4",
                params![STATE_CANCELLED, k, STATE_WAITING, through],
            )?)
        })
    }

    /// Acknowledge K's uncertain rows, the inputs nobody can say were acted
    /// on, and return how many there were. Their bodies are dropped and
    /// their ids kept, so they are never run and never accepted again.
    pub fn discard(&self, k: &str) -> StoreResult<usize> {
        validate_composite("key", k, KEY_ARITY)?;
        self.write(|tx| {
            Ok(tx.execute(
                "UPDATE inbox SET state = ?1, body = NULL WHERE k = ?2 AND state = ?3",
                params![STATE_ACKNOWLEDGED, k, STATE_UNCERTAIN],
            )?)
        })
    }

    /// Move exactly the waiting row `seq` to steering, before its text is
    /// handed to the running turn.
    ///
    /// A steering row is never taken as a turn of its own. It ends by
    /// [`Mailbox::finish`] (the turn consumed it) or [`Mailbox::defer`] (it
    /// did not); after a crash [`Mailbox::recover`] makes it uncertain. A
    /// row that is not waiting is a [`ContractsError::Conflict`].
    pub fn mark_steering(&self, seq: i64) -> StoreResult<()> {
        self.transition(seq, STATE_WAITING, STATE_STEERING)
    }

    /// Return an unconsumed steering row to waiting. It keeps its `seq`,
    /// so it runs ahead of everything that arrived after it. A row that is
    /// not steering is a [`ContractsError::Conflict`]. Capacity is not
    /// rechecked: an accepted message is never dropped.
    pub fn defer(&self, seq: i64) -> StoreResult<()> {
        self.transition(seq, STATE_STEERING, STATE_WAITING)
    }

    /// Move row `seq` from state `from` to `to`, keeping its body.
    fn transition(&self, seq: i64, from: &str, to: &str) -> StoreResult<()> {
        self.write(|tx| {
            let updated = tx.execute(
                "UPDATE inbox SET state = ?1 WHERE seq = ?2 AND state = ?3",
                params![to, seq, from],
            )?;
            if updated != 1 {
                return Err(StoreError::Contracts(ContractsError::Conflict(format!(
                    "mailbox row {seq} is not {from} ({updated} rows matched); \
                     it cannot move to {to}"
                ))));
            }
            Ok(())
        })
    }

    /// Settle a running or steering row as `done`, `failed` or
    /// `cancelled`, dropping its body, or as `uncertain`, keeping it as
    /// evidence for the operator like [`Mailbox::recover`]. Exactly one
    /// such row must match `seq`.
    pub fn finish(&self, seq: i64, state: &str) -> StoreResult<()> {
        if !FINAL_STATES.contains(&state) {
            return Err(invalid(format!(
                "mailbox finish state {state:?} is not one of {FINAL_STATES:?}"
            )));
        }
        self.write(|tx| {
            let updated = tx.execute(
                "UPDATE inbox SET state = ?1, \
                 body = CASE WHEN ?1 = ?5 THEN body END \
                 WHERE seq = ?2 AND state IN (?3, ?4)",
                params![state, seq, STATE_RUNNING, STATE_STEERING, STATE_UNCERTAIN],
            )?;
            if updated != 1 {
                return Err(StoreError::Contracts(ContractsError::Conflict(format!(
                    "mailbox row {seq} is not running or steering ({updated} rows \
                     matched); finish requires exactly one such row"
                ))));
            }
            Ok(())
        })
    }

    /// The state of inbox row `seq`, `None` when there is no such row.
    pub fn state(&self, seq: i64) -> StoreResult<Option<String>> {
        let conn = self.connection()?;
        Ok(conn
            .query_row("SELECT state FROM inbox WHERE seq = ?1", [seq], |row| {
                row.get(0)
            })
            .optional()?)
    }

    /// The session id K routes to, created on first use.
    ///
    /// The session is recorded in K's history, also for a route written
    /// before history covered current sessions. `reset` rotates K to a
    /// fresh session, clears its model, its settings and the grants given
    /// for the previous session, which stays in `history`. A reset on a
    /// route created by this same call returns the new id without rotating
    /// twice. Transcripts are never touched: `state.db` is not opened here.
    /// A caller acting for someone who saw a particular session uses
    /// [`Mailbox::rotate`].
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
            record_session(tx, key, &current)?;
            if !reset || inserted {
                return Ok(SessionId::new(current));
            }
            rotate_route(tx, key, &current, DEFAULT_SETTINGS)
        })
    }

    /// Reset route `key` as [`Mailbox::route`] does, but only while its
    /// session is still `from`.
    ///
    /// `None`, with nothing changed, when K has moved to another session or
    /// has no route. The check and the rotation are one transaction, so of
    /// any number of concurrent resets of the same session exactly one
    /// wins. `title` is queued for the new session, see
    /// [`Mailbox::pending_title`].
    pub fn rotate(
        &self,
        key: &str,
        from: &str,
        title: Option<&str>,
    ) -> StoreResult<Option<SessionId>> {
        validate_composite("key", key, KEY_ARITY)?;
        validate_token("session id", from, MAX_TOKEN_BYTES)?;
        let settings = match title {
            Some(title) => {
                validate_token("session title", title, MAX_TOKEN_BYTES)?;
                serde_json::json!({ PENDING_TITLE_KEY: title }).to_string()
            }
            None => DEFAULT_SETTINGS.to_owned(),
        };
        self.write(|tx| {
            if current_session(tx, key)?.as_deref() != Some(from) {
                return Ok(None);
            }
            rotate_route(tx, key, from, &settings).map(Some)
        })
    }

    /// The title queued by [`Mailbox::rotate`] for session `sid` of K.
    ///
    /// A session has no row to carry a title until its first turn creates
    /// one. The turn's owner applies this title after that and then calls
    /// [`Mailbox::clear_pending_title`]. `None` when nothing is queued or K
    /// has moved to another session.
    pub fn pending_title(&self, key: &str, sid: &str) -> StoreResult<Option<String>> {
        validate_composite("key", key, KEY_ARITY)?;
        self.write(|tx| {
            let settings = session_settings(tx, key, sid)?;
            Ok(settings
                .and_then(|settings| Some(settings.get(PENDING_TITLE_KEY)?.as_str()?.to_owned())))
        })
    }

    /// Forget the title queued for session `sid` of K. The other settings
    /// are kept, and a route that moved to another session is left alone.
    pub fn clear_pending_title(&self, key: &str, sid: &str) -> StoreResult<()> {
        validate_composite("key", key, KEY_ARITY)?;
        self.write(|tx| {
            let Some(mut settings) = session_settings(tx, key, sid)? else {
                return Ok(());
            };
            if settings.remove(PENDING_TITLE_KEY).is_some() {
                tx.execute(
                    "UPDATE routes SET settings = ?1 WHERE k = ?2 AND sid = ?3",
                    params![serde_json::Value::Object(settings).to_string(), key, sid],
                )?;
            }
            Ok(())
        })
    }

    /// Claim the right to send obligation `id` (O), once.
    ///
    /// `true` when this call inserted the claim (state `sending`);
    /// `false` when O already has a row in any state, so a delivered,
    /// failed or uncertain obligation is never claimed again, across
    /// restarts. `now` is integer UTC seconds.
    pub fn reserve(&self, id: &str, now: i64) -> StoreResult<bool> {
        validate_token("send id", id, MAX_KEY_BYTES)?;
        validate_now(now)?;
        self.write(|tx| {
            let inserted = tx.execute(
                "INSERT INTO sends(id, state, ts) VALUES (?1, ?2, ?3) \
                 ON CONFLICT(id) DO NOTHING",
                params![id, SEND_SENDING, now],
            )?;
            Ok(inserted == 1)
        })
    }

    /// Settle a `sending` claim exactly once.
    ///
    /// `state` is `delivered` (requires a nonblank `receipt`), `failed`
    /// (the provider definitely refused) or `uncertain` (the provider may
    /// have acted). Only a row currently `sending` moves; every other
    /// transition, and an unknown id, is a [`ContractsError::Conflict`]
    /// that changes nothing. A blank receipt is refused in every state.
    pub fn settle(&self, id: &str, state: &str, receipt: Option<&str>) -> StoreResult<()> {
        validate_token("send id", id, MAX_KEY_BYTES)?;
        if !SETTLE_STATES.contains(&state) {
            return Err(invalid(format!(
                "send settle state {state:?} is not one of {SETTLE_STATES:?}"
            )));
        }
        if let Some(receipt) = receipt {
            validate_token("send receipt", receipt, MAX_TOKEN_BYTES)?;
        }
        if state == SEND_DELIVERED && receipt.is_none() {
            return Err(invalid(
                "a delivered send requires a nonblank receipt".to_owned(),
            ));
        }
        self.write(|tx| {
            let updated = tx.execute(
                "UPDATE sends SET state = ?1, receipt = ?2 WHERE id = ?3 AND state = ?4",
                params![state, receipt, id, SEND_SENDING],
            )?;
            if updated != 1 {
                return Err(StoreError::Contracts(ContractsError::Conflict(format!(
                    "send {id} is not sending ({updated} rows matched); settle requires \
                     exactly one sending row"
                ))));
            }
            Ok(())
        })
    }

    /// The `(state, receipt)` of obligation `id`, `None` when never
    /// reserved.
    pub fn send_state(&self, id: &str) -> StoreResult<Option<(String, Option<String>)>> {
        validate_token("send id", id, MAX_KEY_BYTES)?;
        self.write(|tx| {
            Ok(tx
                .query_row(
                    "SELECT state, receipt FROM sends WHERE id = ?1",
                    [id],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )
                .optional()?)
        })
    }

    /// Startup recovery: make every interrupted row honest and return the
    /// keys that still have work.
    ///
    /// Running and steering inbox rows become `uncertain` (their bodies are
    /// kept as evidence for the operator; a turn is never replayed, nor an
    /// input a turn may already have read), `sending`
    /// claims become `uncertain` (a remote send may have landed before the
    /// crash, so its receipt is unknowable; success is never synthesized
    /// and no tool is run to repair it), waiting rows are untouched, and
    /// terminal rows keep their ids so redelivery stays a duplicate. The
    /// result is each K with a waiting row, ordered by its minimum `seq`.
    ///
    /// **Precondition, the caller's:** the daemon PID lock is held. This
    /// verb cannot tell a crashed turn from a live one in another process.
    pub fn recover(&self) -> StoreResult<Vec<String>> {
        self.write(|tx| {
            tx.execute(
                "UPDATE inbox SET state = ?1 WHERE state IN (?2, ?3)",
                params![STATE_UNCERTAIN, STATE_RUNNING, STATE_STEERING],
            )?;
            tx.execute(
                "UPDATE sends SET state = ?1 WHERE state = ?2",
                params![SEND_UNCERTAIN, SEND_SENDING],
            )?;
            let mut stmt =
                tx.prepare("SELECT k FROM inbox WHERE state = ?1 GROUP BY k ORDER BY MIN(seq)")?;
            let keys = stmt
                .query_map([STATE_WAITING], |row| row.get::<_, String>(0))?
                .collect::<Result<Vec<_>, _>>()?;
            Ok(keys)
        })
    }

    /// The model override of route `key`; `None` when unset or when K has
    /// no route.
    pub fn model(&self, key: &str) -> StoreResult<Option<String>> {
        validate_composite("key", key, KEY_ARITY)?;
        self.write(|tx| {
            let stored: Option<Option<String>> = tx
                .query_row("SELECT model FROM routes WHERE k = ?1", [key], |row| {
                    row.get(0)
                })
                .optional()?;
            Ok(stored.flatten())
        })
    }

    /// Set (`Some`) or clear (`None`) the model of an existing route.
    pub fn set_model(&self, key: &str, model: Option<&str>) -> StoreResult<()> {
        validate_composite("key", key, KEY_ARITY)?;
        if let Some(model) = model {
            validate_token("model", model, MAX_TOKEN_BYTES)?;
        }
        self.write(|tx| {
            let updated = tx.execute(
                "UPDATE routes SET model = ?1 WHERE k = ?2",
                params![model, key],
            )?;
            require_route(key, updated)
        })
    }

    /// The settings JSON object of route `key`; `{}` when K has no route
    /// or none were set.
    pub fn settings(&self, key: &str) -> StoreResult<String> {
        validate_composite("key", key, KEY_ARITY)?;
        self.write(|tx| {
            let stored: Option<String> = tx
                .query_row("SELECT settings FROM routes WHERE k = ?1", [key], |row| {
                    row.get(0)
                })
                .optional()?;
            Ok(stored.unwrap_or_else(|| DEFAULT_SETTINGS.to_owned()))
        })
    }

    /// Replace the settings of an existing route. `json` must be a JSON
    /// object; it is stored in canonical `serde_json` form. A K without a
    /// route is [`ContractsError::NotFound`]; settings never mint one.
    pub fn set_settings(&self, key: &str, json: &str) -> StoreResult<()> {
        validate_composite("key", key, KEY_ARITY)?;
        let canonical = canonical_object("settings", json)?;
        self.write(|tx| {
            let updated = tx.execute(
                "UPDATE routes SET settings = ?1 WHERE k = ?2",
                params![canonical, key],
            )?;
            require_route(key, updated)
        })
    }

    /// The home route JSON of platform/account `p` (`[platform,account]`),
    /// `None` when unset.
    pub fn home(&self, p: &str) -> StoreResult<Option<String>> {
        validate_composite("home", p, HOME_ARITY)?;
        self.write(|tx| {
            Ok(tx
                .query_row("SELECT route FROM homes WHERE p = ?1", [p], |row| {
                    row.get(0)
                })
                .optional()?)
        })
    }

    /// Set the home route of `p` (`[platform,account]`), replacing any
    /// previous one (UPSERT). `json` must be a JSON object.
    pub fn set_home(&self, p: &str, json: &str) -> StoreResult<()> {
        validate_composite("home", p, HOME_ARITY)?;
        let canonical = canonical_object("home", json)?;
        self.write(|tx| {
            tx.execute(
                "INSERT INTO homes(p, route) VALUES (?1, ?2) \
                 ON CONFLICT(p) DO UPDATE SET route = excluded.route",
                params![p, canonical],
            )?;
            Ok(())
        })
    }

    /// Compare-and-set the session of route `key` from `old` to `new`.
    ///
    /// `true` when this call moved the route; `false` when the route's
    /// session is no longer `old` (a reset, or another adopter, won) or K
    /// has no route. Writers are serialized, so of any number of
    /// concurrent adopters of the same `old` exactly one wins. Both
    /// sessions are then in the route's history.
    pub fn adopt(&self, key: &str, old: &str, new: &str) -> StoreResult<bool> {
        validate_composite("key", key, KEY_ARITY)?;
        validate_token("session id", old, MAX_TOKEN_BYTES)?;
        validate_token("session id", new, MAX_TOKEN_BYTES)?;
        if old == new {
            return Err(invalid(
                "adopt needs a session id different from the one it replaces".to_owned(),
            ));
        }
        self.write(|tx| {
            let updated = tx.execute(
                "UPDATE routes SET sid = ?1 WHERE k = ?2 AND sid = ?3",
                params![new, key, old],
            )?;
            if updated == 1 {
                record_session(tx, key, old)?;
                record_session(tx, key, new)?;
            }
            Ok(updated == 1)
        })
    }

    /// Record that route `k` owns session `sid`.
    ///
    /// Only the session the route has right now can be recorded, or one it
    /// already owns (a no-op). Anything else is a
    /// [`ContractsError::Conflict`]: a caller that merely names a session
    /// never makes it the route's.
    pub fn remember(&self, k: &str, sid: &str) -> StoreResult<()> {
        validate_composite("key", k, KEY_ARITY)?;
        validate_token("session id", sid, MAX_TOKEN_BYTES)?;
        self.write(|tx| {
            if owns_session(tx, k, sid)? {
                return Ok(());
            }
            if current_session(tx, k)?.as_deref() != Some(sid) {
                return Err(StoreError::Contracts(ContractsError::Conflict(
                    "only the current session of a route can be added to its history".to_owned(),
                )));
            }
            record_session(tx, k, sid)
        })
    }

    /// Whether session `sid` is, or once was, the session of route `k`.
    pub fn owns(&self, k: &str, sid: &str) -> StoreResult<bool> {
        validate_composite("key", k, KEY_ARITY)?;
        validate_token("session id", sid, MAX_TOKEN_BYTES)?;
        self.write(|tx| owns_session(tx, k, sid))
    }

    /// Every session route `k` owns, the most recently acquired first.
    pub fn owned(&self, k: &str) -> StoreResult<Vec<String>> {
        validate_composite("key", k, KEY_ARITY)?;
        self.write(|tx| {
            let mut stmt =
                tx.prepare("SELECT sid FROM history WHERE k = ?1 ORDER BY rowid DESC")?;
            let sids = stmt
                .query_map([k], |row| row.get(0))?
                .collect::<Result<Vec<_>, _>>()?;
            Ok(sids)
        })
    }

    /// Return route `k` from session `from` to `to`, one it already owns.
    ///
    /// `false`, with nothing changed, when K's session is not `from`, when
    /// K does not own `to`, or when both are the same. Ownership is checked
    /// in the transaction that moves the route. Like a reset this starts a
    /// different conversation: the model, the settings and the grants given
    /// for `from` are dropped.
    pub fn resume(&self, k: &str, from: &str, to: &str) -> StoreResult<bool> {
        validate_composite("key", k, KEY_ARITY)?;
        validate_token("session id", from, MAX_TOKEN_BYTES)?;
        validate_token("session id", to, MAX_TOKEN_BYTES)?;
        self.write(|tx| {
            if from == to
                || current_session(tx, k)?.as_deref() != Some(from)
                || !owns_session(tx, k, to)?
            {
                return Ok(false);
            }
            leave_session(tx, k, from)?;
            let moved = tx.execute(
                "UPDATE routes SET sid = ?1, model = NULL, settings = ?2 \
                 WHERE k = ?3 AND sid = ?4",
                params![to, DEFAULT_SETTINGS, k, from],
            )?;
            require_route(k, moved)?;
            Ok(true)
        })
    }

    /// Move route `k` from session `from` to `child`, a copy of it made for
    /// this route just now, and record that K owns `child`.
    ///
    /// `false`, with nothing changed, when K's session is not `from`. The
    /// model and the settings stay, except a title queued for `from`; the
    /// grants given for `from` are dropped.
    pub fn branch(&self, k: &str, from: &str, child: &str) -> StoreResult<bool> {
        validate_composite("key", k, KEY_ARITY)?;
        validate_token("session id", from, MAX_TOKEN_BYTES)?;
        validate_token("session id", child, MAX_TOKEN_BYTES)?;
        if from == child {
            return Err(invalid(
                "a branch needs a session id different from its parent's".to_owned(),
            ));
        }
        self.write(|tx| {
            let Some(mut settings) = session_settings(tx, k, from)? else {
                return Ok(false);
            };
            settings.remove(PENDING_TITLE_KEY);
            leave_session(tx, k, from)?;
            record_session(tx, k, child)?;
            let moved = tx.execute(
                "UPDATE routes SET sid = ?1, settings = ?2 WHERE k = ?3 AND sid = ?4",
                params![
                    child,
                    serde_json::Value::Object(settings).to_string(),
                    k,
                    from
                ],
            )?;
            require_route(k, moved)?;
            Ok(true)
        })
    }

    /// Record that user `u` of route `k` approved the exact call
    /// `fingerprint` for `scope`.
    ///
    /// `fingerprint` is the lowercase hex SHA-256 the daemon derives from
    /// the tool name and canonical arguments; raw arguments never reach
    /// this table, and anything that is not such a digest is refused.
    /// `scope` is the session id for a session grant or `"always"` for a
    /// persistent one. Recording an existing grant again is a no-op.
    /// Callers persist a grant only after the choice was accepted by the
    /// waiting call.
    pub fn grant(&self, k: &str, u: &str, fingerprint: &str, scope: &str) -> StoreResult<()> {
        validate_grant(k, u, fingerprint, scope)?;
        self.write(|tx| {
            tx.execute(
                "INSERT OR IGNORE INTO grants(k, u, fingerprint, scope) VALUES (?1, ?2, ?3, ?4)",
                params![k, u, fingerprint, scope],
            )?;
            Ok(())
        })
    }

    /// Whether [`Mailbox::grant`] recorded exactly `(k, u, fingerprint,
    /// scope)`. Every column must match: a grant never covers another
    /// route, user, call or scope.
    pub fn granted(&self, k: &str, u: &str, fingerprint: &str, scope: &str) -> StoreResult<bool> {
        validate_grant(k, u, fingerprint, scope)?;
        self.write(|tx| {
            Ok(tx.query_row(
                "SELECT EXISTS(SELECT 1 FROM grants \
                 WHERE k = ?1 AND u = ?2 AND fingerprint = ?3 AND scope = ?4)",
                params![k, u, fingerprint, scope],
                |row| row.get(0),
            )?)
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

/// The session of route `key`, `None` when it has no route.
fn current_session(tx: &Transaction<'_>, key: &str) -> StoreResult<Option<String>> {
    Ok(tx
        .query_row("SELECT sid FROM routes WHERE k = ?1", [key], |row| {
            row.get(0)
        })
        .optional()?)
}

/// Whether `sid` is in the history of route `key`.
fn owns_session(tx: &Transaction<'_>, key: &str, sid: &str) -> StoreResult<bool> {
    Ok(tx.query_row(
        "SELECT EXISTS(SELECT 1 FROM history WHERE k = ?1 AND sid = ?2)",
        params![key, sid],
        |row| row.get(0),
    )?)
}

/// Add `sid` to the history of route `key`. The caller has established
/// that it is the route's.
fn record_session(tx: &Transaction<'_>, key: &str, sid: &str) -> StoreResult<()> {
    tx.execute(
        "INSERT OR IGNORE INTO history(k, sid) VALUES (?1, ?2)",
        params![key, sid],
    )?;
    Ok(())
}

/// Route `key` is about to leave session `sid`: keep it in the history and
/// drop the grants that were given for it alone.
fn leave_session(tx: &Transaction<'_>, key: &str, sid: &str) -> StoreResult<()> {
    record_session(tx, key, sid)?;
    tx.execute(
        "DELETE FROM grants WHERE k = ?1 AND scope = ?2",
        params![key, sid],
    )?;
    Ok(())
}

/// Move route `key` from session `current` to a fresh one with `settings`
/// and no model. Both are in the route's history afterwards, and the grants
/// that were given for `current` alone are gone.
fn rotate_route(
    tx: &Transaction<'_>,
    key: &str,
    current: &str,
    settings: &str,
) -> StoreResult<SessionId> {
    leave_session(tx, key, current)?;
    let next = SessionId::fresh();
    record_session(tx, key, next.as_str())?;
    let rotated = tx.execute(
        "UPDATE routes SET sid = ?1, model = NULL, settings = ?2 WHERE k = ?3",
        params![next.as_str(), settings, key],
    )?;
    if rotated != 1 {
        return Err(backend(format!(
            "route {key} vanished during reset ({rotated} rows updated)"
        )));
    }
    Ok(next)
}

/// The settings of route `key` while its session is `sid`.
fn session_settings(
    tx: &Transaction<'_>,
    key: &str,
    sid: &str,
) -> StoreResult<Option<serde_json::Map<String, serde_json::Value>>> {
    let raw: Option<String> = tx
        .query_row(
            "SELECT settings FROM routes WHERE k = ?1 AND sid = ?2",
            params![key, sid],
            |row| row.get(0),
        )
        .optional()?;
    raw.map(|raw| {
        serde_json::from_str(&raw)
            .map_err(|err| backend(format!("the settings of route {key} are unreadable: {err}")))
    })
    .transpose()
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

/// Zero rows updated on a route verb means K has no route.
fn require_route(key: &str, updated: usize) -> StoreResult<()> {
    if updated == 1 {
        Ok(())
    } else {
        Err(StoreError::Contracts(ContractsError::NotFound {
            kind: "route",
            id: key.to_owned(),
        }))
    }
}

/// Require a nonblank, bounded, control-free token (id, receipt, model).
fn validate_token(label: &str, value: &str, max: usize) -> StoreResult<()> {
    if value.trim().is_empty() {
        return Err(invalid(format!("mailbox {label} must not be blank")));
    }
    if value.len() > max {
        return Err(invalid(format!(
            "mailbox {label} is {} bytes, over the {max}-byte limit",
            value.len()
        )));
    }
    if value.chars().any(char::is_control) {
        return Err(invalid(format!(
            "mailbox {label} must not contain control characters"
        )));
    }
    Ok(())
}

/// Require `now` to be UTC seconds at or after the epoch.
fn validate_now(now: i64) -> StoreResult<()> {
    if now < 0 {
        return Err(invalid(format!(
            "mailbox timestamp {now} is negative; expected UTC seconds"
        )));
    }
    Ok(())
}

/// Validate the four columns of a grant: K, a user token, a SHA-256
/// hex fingerprint and a scope token. Messages never echo the values.
fn validate_grant(k: &str, u: &str, fingerprint: &str, scope: &str) -> StoreResult<()> {
    validate_composite("key", k, KEY_ARITY)?;
    validate_token("grant user", u, MAX_TOKEN_BYTES)?;
    let is_digest = fingerprint.len() == FINGERPRINT_HEX_LEN
        && fingerprint
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
    if !is_digest {
        return Err(invalid(format!(
            "mailbox grant fingerprint must be {FINGERPRINT_HEX_LEN} lowercase hex characters"
        )));
    }
    validate_token("grant scope", scope, MAX_TOKEN_BYTES)
}

/// Parse `raw` as a bounded JSON object and return its canonical form.
fn canonical_object(label: &str, raw: &str) -> StoreResult<String> {
    if raw.len() > MAX_JSON_BYTES {
        return Err(invalid(format!(
            "mailbox {label} is {} bytes, over the {MAX_JSON_BYTES}-byte limit",
            raw.len()
        )));
    }
    let value: serde_json::Value = serde_json::from_str(raw)
        .map_err(|err| invalid(format!("mailbox {label} is not JSON: {err}")))?;
    if !value.is_object() {
        return Err(invalid(format!("mailbox {label} must be a JSON object")));
    }
    serde_json::to_string(&value)
        .map_err(|err| invalid(format!("mailbox {label} cannot be re-serialized: {err}")))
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
            .prepare("SELECT sid FROM history WHERE k = ?1 ORDER BY rowid")
            .unwrap()
            .query_map([&key], |r| r.get(0))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(
            history,
            [first.as_str(), reset.as_str()],
            "the route owns the session it left and the one it has"
        );

        // Reset on a fresh key: the new row is already fresh, so its one
        // session is all the route owns.
        let fresh_key = k("fresh");
        reopened.route(&fresh_key, true).unwrap();
        let fresh_history: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM history WHERE k = ?1",
                [&fresh_key],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(fresh_history, 1);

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

    fn history(mailbox: &Mailbox, key: &str) -> Vec<String> {
        inspect(mailbox.path())
            .prepare("SELECT sid FROM history WHERE k = ?1 ORDER BY rowid")
            .unwrap()
            .query_map([key], |r| r.get(0))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap()
    }

    #[test]
    fn rotate_only_from_the_expected_session() {
        let home = TempDir::new().unwrap();
        let mailbox = Mailbox::open(home.path()).unwrap();
        let (a, b) = (k("42"), k("7"));
        let fp = "a".repeat(64);
        let old = mailbox.route(&a, false).unwrap();
        let other = mailbox.route(&b, false).unwrap();
        mailbox.set_model(&a, Some("openai/gpt-4o")).unwrap();
        mailbox.grant(&a, "u1", &fp, old.as_str()).unwrap();
        mailbox.grant(&a, "u1", &fp, "always").unwrap();
        mailbox.grant(&b, "u1", &fp, other.as_str()).unwrap();

        // Another session, an unknown route and bad input change nothing.
        assert_eq!(mailbox.rotate(&a, "someone-else", None).unwrap(), None);
        assert_eq!(
            mailbox.rotate(&k("none"), old.as_str(), None).unwrap(),
            None
        );
        assert!(mailbox.rotate(&a, "", None).is_err());
        assert!(mailbox.rotate(&a, old.as_str(), Some(" ")).is_err());
        assert_eq!(mailbox.route(&a, false).unwrap(), old);
        assert_eq!(mailbox.model(&a).unwrap().as_deref(), Some("openai/gpt-4o"));
        assert!(mailbox.granted(&a, "u1", &fp, old.as_str()).unwrap());
        assert_eq!(history(&mailbox, &a), [old.as_str()]);

        let new = mailbox.rotate(&a, old.as_str(), None).unwrap().unwrap();
        assert_ne!(new, old);
        assert_eq!(mailbox.route(&a, false).unwrap(), new);
        assert_eq!(mailbox.model(&a).unwrap(), None);
        assert_eq!(mailbox.settings(&a).unwrap(), "{}");
        assert_eq!(history(&mailbox, &a), [old.as_str(), new.as_str()]);
        // Only the grants of the session that ended are gone.
        assert!(!mailbox.granted(&a, "u1", &fp, old.as_str()).unwrap());
        assert!(mailbox.granted(&a, "u1", &fp, "always").unwrap());
        assert!(mailbox.granted(&b, "u1", &fp, other.as_str()).unwrap());

        // The same answer arriving twice rotates once.
        assert_eq!(mailbox.rotate(&a, old.as_str(), None).unwrap(), None);
        assert_eq!(mailbox.route(&a, false).unwrap(), new);

        // An unconditional reset ends session grants as well.
        mailbox.grant(&a, "u1", &fp, new.as_str()).unwrap();
        mailbox.route(&a, true).unwrap();
        assert!(!mailbox.granted(&a, "u1", &fp, new.as_str()).unwrap());
    }

    #[test]
    fn rotate_has_one_winner() {
        const RACERS: usize = 8;
        let home = TempDir::new().unwrap();
        let mailbox = Mailbox::open(home.path()).unwrap();
        let key = k("42");
        let old = mailbox.route(&key, false).unwrap();
        let barrier = Barrier::new(RACERS);
        let won: Vec<SessionId> = std::thread::scope(|scope| {
            let racers: Vec<_> = (0..RACERS)
                .map(|_| {
                    scope.spawn(|| {
                        barrier.wait();
                        mailbox.rotate(&key, old.as_str(), None).unwrap()
                    })
                })
                .collect();
            racers
                .into_iter()
                .filter_map(|racer| racer.join().unwrap())
                .collect()
        });
        assert_eq!(won, [mailbox.route(&key, false).unwrap()]);
    }

    #[test]
    fn rotate_reports_a_busy_store_and_changes_nothing() {
        let home = TempDir::new().unwrap();
        let mailbox = Mailbox::open(home.path()).unwrap();
        let key = k("42");
        let old = mailbox.route(&key, false).unwrap();
        let blocker = Connection::open(mailbox.path()).unwrap();
        blocker.execute_batch("BEGIN IMMEDIATE").unwrap();
        assert!(matches!(
            mailbox.rotate(&key, old.as_str(), None),
            Err(StoreError::WriteBusy { .. })
        ));
        blocker.execute_batch("ROLLBACK").unwrap();
        assert_eq!(mailbox.route(&key, false).unwrap(), old);
    }

    #[test]
    fn rotate_queues_a_title_for_the_new_session() {
        let home = TempDir::new().unwrap();
        let mailbox = Mailbox::open(home.path()).unwrap();
        let key = k("42");
        let old = mailbox.route(&key, false).unwrap();
        assert_eq!(mailbox.pending_title(&key, old.as_str()).unwrap(), None);
        let title = "Trip \"Rome\"";
        let new = mailbox.rotate(&key, old.as_str(), Some(title)).unwrap();
        let new = new.unwrap();

        // It survives a restart and belongs to the new session alone.
        let mailbox = Mailbox::open(home.path()).unwrap();
        let queued = |sid: &SessionId| mailbox.pending_title(&key, sid.as_str()).unwrap();
        assert_eq!(queued(&new).as_deref(), Some(title));
        assert_eq!(queued(&old), None);
        mailbox.clear_pending_title(&key, old.as_str()).unwrap();
        assert_eq!(queued(&new).as_deref(), Some(title));

        // Clearing keeps the other settings, and may be repeated.
        let mut settings: serde_json::Value =
            serde_json::from_str(&mailbox.settings(&key).unwrap()).unwrap();
        settings["footer"] = true.into();
        mailbox.set_settings(&key, &settings.to_string()).unwrap();
        for _ in 0..2 {
            mailbox.clear_pending_title(&key, new.as_str()).unwrap();
            assert_eq!(queued(&new), None);
            assert_eq!(mailbox.settings(&key).unwrap(), r#"{"footer":true}"#);
        }
    }

    fn o(n: &str) -> String {
        serde_json::to_string(&serde_json::json!(["telegram", "main", "42", n])).unwrap()
    }

    fn row_state(conn: &Connection, table: &str, id: &str) -> Option<String> {
        let sql = match table {
            "inbox" => "SELECT state FROM inbox WHERE id = ?1",
            _ => "SELECT state FROM sends WHERE id = ?1",
        };
        conn.query_row(sql, [id], |r| r.get(0)).optional().unwrap()
    }

    #[test]
    fn send_once_after_reopen() {
        let home = TempDir::new().unwrap();
        let mailbox = Mailbox::open(home.path()).unwrap();
        let obligation = o("send-1");
        assert!(mailbox.reserve(&obligation, 100).unwrap());
        assert!(!mailbox.reserve(&obligation, 101).unwrap());
        assert_eq!(
            mailbox.send_state(&obligation).unwrap(),
            Some(("sending".to_owned(), None))
        );
        mailbox
            .settle(&obligation, "delivered", Some("17"))
            .unwrap();

        let reopened = Mailbox::open(home.path()).unwrap();
        assert_eq!(
            reopened.send_state(&obligation).unwrap(),
            Some(("delivered".to_owned(), Some("17".to_owned())))
        );
        assert!(
            !reopened.reserve(&obligation, 200).unwrap(),
            "a delivered obligation is never claimed again"
        );
        let conn = inspect(&home.path().join(MESSAGING_DB_FILE));
        let sending: i64 = conn
            .query_row(
                "SELECT COUNT(*) FROM sends WHERE state = 'sending'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(sending, 0);
        let (rows, ts): (i64, i64) = conn
            .query_row("SELECT COUNT(*), MIN(ts) FROM sends", [], |r| {
                Ok((r.get(0)?, r.get(1)?))
            })
            .unwrap();
        assert_eq!((rows, ts), (1, 100), "the first claim's row is untouched");
        assert_eq!(reopened.send_state(&o("never")).unwrap(), None);
    }

    #[test]
    fn settle_rejects_invalid_transitions() {
        let home = TempDir::new().unwrap();
        let mailbox = Mailbox::open(home.path()).unwrap();
        let id = o("t");
        // Unknown obligation.
        assert!(mailbox.settle(&id, "delivered", Some("1")).is_err());
        assert!(mailbox.reserve(&id, 1).unwrap());
        // Receipt required for delivered, and never blank.
        assert!(mailbox.settle(&id, "delivered", None).is_err());
        assert!(mailbox.settle(&id, "delivered", Some("  ")).is_err());
        // Not a settle target.
        assert!(mailbox.settle(&id, "sending", None).is_err());
        assert!(mailbox.settle(&id, "bogus", None).is_err());
        assert_eq!(
            mailbox.send_state(&id).unwrap(),
            Some(("sending".to_owned(), None)),
            "refused settles change nothing"
        );
        mailbox.settle(&id, "uncertain", None).unwrap();
        // A settled row is final: no flip to delivered or failed.
        assert!(mailbox.settle(&id, "delivered", Some("9")).is_err());
        assert!(mailbox.settle(&id, "failed", None).is_err());
        assert!(mailbox.settle(&id, "uncertain", None).is_err());
        assert_eq!(
            mailbox.send_state(&id).unwrap(),
            Some(("uncertain".to_owned(), None))
        );
        let failed = o("f");
        assert!(mailbox.reserve(&failed, 2).unwrap());
        mailbox.settle(&failed, "failed", None).unwrap();
        assert_eq!(
            mailbox.send_state(&failed).unwrap(),
            Some(("failed".to_owned(), None))
        );
        assert!(
            !mailbox.reserve(&failed, 3).unwrap(),
            "a failed obligation is not silently re-claimed"
        );
        // Malformed ids are refused before any write.
        assert!(mailbox.reserve("", 1).is_err());
        assert!(mailbox.reserve(&id, -1).is_err());
    }

    #[test]
    fn recover_only_waiting() {
        let home = TempDir::new().unwrap();
        let mailbox = Mailbox::open(home.path()).unwrap();
        let (k_running, k_waiting, k_done) = (k("running"), k("waiting"), k("done"));
        let (i_running, i_waiting, i_done) = (i("r"), i("w"), i("d"));

        mailbox
            .enqueue(&k_running, &i_running, &queued(1), 10)
            .unwrap();
        mailbox.take(&k_running).unwrap().expect("running row");
        mailbox
            .enqueue(&k_waiting, &i_waiting, &queued(2), 11)
            .unwrap();
        mailbox.enqueue(&k_done, &i_done, &queued(3), 12).unwrap();
        let (done_seq, _) = mailbox.take(&k_done).unwrap().expect("done row");
        mailbox.finish(done_seq, "done").unwrap();
        let obligation = o("in-flight");
        assert!(mailbox.reserve(&obligation, 13).unwrap());

        let reopened = Mailbox::open(home.path()).unwrap();
        assert_eq!(reopened.recover().unwrap(), vec![k_waiting.clone()]);

        let conn = inspect(&home.path().join(MESSAGING_DB_FILE));
        assert_eq!(
            row_state(&conn, "inbox", &i_running).as_deref(),
            Some("uncertain")
        );
        assert_eq!(
            row_state(&conn, "inbox", &i_waiting).as_deref(),
            Some("waiting")
        );
        assert_eq!(row_state(&conn, "inbox", &i_done).as_deref(), Some("done"));
        assert_eq!(
            row_state(&conn, "sends", &obligation).as_deref(),
            Some("uncertain")
        );
        let body: Option<Vec<u8>> = conn
            .query_row("SELECT body FROM inbox WHERE id = ?1", [&i_running], |r| {
                r.get(0)
            })
            .unwrap();
        assert_eq!(
            body,
            Some(queued(1)),
            "evidence of the interrupted turn is kept"
        );
        assert_eq!(
            reopened.send_state(&obligation).unwrap(),
            Some(("uncertain".to_owned(), None)),
            "uncertain is never synthesized into success"
        );

        // No replay: the interrupted turn is not offered again, and its id
        // and the terminal id stay claimed across the restart.
        assert_eq!(reopened.take(&k_running).unwrap(), None);
        assert_eq!(reopened.take(&k_done).unwrap(), None);
        assert_eq!(
            reopened
                .enqueue(&k_running, &i_running, &queued(1), 20)
                .unwrap(),
            Claim::Duplicate
        );
        assert_eq!(
            reopened.enqueue(&k_done, &i_done, &queued(3), 20).unwrap(),
            Claim::Duplicate
        );
        assert!(!reopened.reserve(&obligation, 21).unwrap());
        // The waiting row still runs normally.
        let (_, body) = reopened.take(&k_waiting).unwrap().expect("waiting row");
        assert_eq!(body, queued(2));
        // A second recover has nothing left to mark.
        assert_eq!(reopened.recover().unwrap(), Vec::<String>::new());
    }

    #[test]
    fn recover_orders_waiting_keys_by_minimum_seq() {
        let home = TempDir::new().unwrap();
        let mailbox = Mailbox::open(home.path()).unwrap();
        let (a, b, c) = (k("a"), k("b"), k("c"));
        mailbox.enqueue(&b, &i("b1"), &queued(0), 1).unwrap();
        mailbox.enqueue(&a, &i("a1"), &queued(0), 2).unwrap();
        mailbox.enqueue(&b, &i("b2"), &queued(0), 3).unwrap();
        mailbox.enqueue(&c, &i("c1"), &queued(0), 4).unwrap();
        mailbox.enqueue(&a, &i("a2"), &queued(0), 5).unwrap();
        assert_eq!(mailbox.recover().unwrap(), vec![b, a, c]);
    }

    #[test]
    fn scoped_values() {
        let home = TempDir::new().unwrap();
        let mailbox = Mailbox::open(home.path()).unwrap();
        let (ka, kb) = (k("a"), k("b"));
        mailbox.route(&ka, false).unwrap();
        mailbox.route(&kb, false).unwrap();

        assert_eq!(mailbox.model(&ka).unwrap(), None);
        assert_eq!(mailbox.settings(&ka).unwrap(), "{}");
        mailbox.set_model(&ka, Some("gpt-x")).unwrap();
        mailbox.set_settings(&ka, r#"{"verbose":true}"#).unwrap();
        assert_eq!(mailbox.model(&ka).unwrap().as_deref(), Some("gpt-x"));
        assert_eq!(mailbox.settings(&ka).unwrap(), r#"{"verbose":true}"#);
        assert_eq!(mailbox.model(&kb).unwrap(), None, "another K sees no model");
        assert_eq!(mailbox.settings(&kb).unwrap(), "{}");
        // A route that was never created reads as unset.
        assert_eq!(mailbox.model(&k("none")).unwrap(), None);
        assert_eq!(mailbox.settings(&k("none")).unwrap(), "{}");

        mailbox.set_model(&ka, None).unwrap();
        assert_eq!(mailbox.model(&ka).unwrap(), None);

        // Settings and model changes require an existing route.
        let ghost = k("ghost");
        assert!(mailbox.set_model(&ghost, Some("m")).is_err());
        assert!(mailbox.set_settings(&ghost, "{}").is_err());
        let conn = inspect(&home.path().join(MESSAGING_DB_FILE));
        let routes: i64 = conn
            .query_row("SELECT COUNT(*) FROM routes WHERE k = ?1", [&ghost], |r| {
                r.get(0)
            })
            .unwrap();
        assert_eq!(routes, 0, "no route is minted by a settings write");

        // Settings must be a JSON object; a model must be non-blank.
        assert!(mailbox.set_settings(&ka, "not json").is_err());
        assert!(mailbox.set_settings(&ka, "[1]").is_err());
        assert!(mailbox.set_settings(&ka, "\"s\"").is_err());
        assert!(mailbox.set_model(&ka, Some("  ")).is_err());
        assert_eq!(mailbox.settings(&ka).unwrap(), r#"{"verbose":true}"#);

        // A reset clears model and settings again (route verb, unchanged).
        mailbox.set_model(&kb, Some("m")).unwrap();
        mailbox.route(&kb, true).unwrap();
        assert_eq!(mailbox.model(&kb).unwrap(), None);
        assert_eq!(mailbox.settings(&kb).unwrap(), "{}");

        // Homes: p is [platform, account]; UPSERT round-trip.
        let p = serde_json::to_string(&serde_json::json!(["telegram", "main"])).unwrap();
        let p_other = serde_json::to_string(&serde_json::json!(["telegram", "alt"])).unwrap();
        assert_eq!(mailbox.home(&p).unwrap(), None);
        mailbox.set_home(&p, r#"{"chat":"1"}"#).unwrap();
        assert_eq!(
            mailbox.home(&p).unwrap().as_deref(),
            Some(r#"{"chat":"1"}"#)
        );
        mailbox.set_home(&p, r#"{"chat":"2"}"#).unwrap();
        assert_eq!(
            mailbox.home(&p).unwrap().as_deref(),
            Some(r#"{"chat":"2"}"#)
        );
        assert_eq!(mailbox.home(&p_other).unwrap(), None);
        assert!(mailbox.home("telegram").is_err());
        assert!(mailbox.set_home(&p, "[1]").is_err());
        assert!(mailbox.set_home(r#"["telegram"]"#, "{}").is_err());
        assert_eq!(
            mailbox.home(&p).unwrap().as_deref(),
            Some(r#"{"chat":"2"}"#)
        );
        let homes: i64 = conn
            .query_row("SELECT COUNT(*) FROM homes", [], |r| r.get(0))
            .unwrap();
        assert_eq!(homes, 1);

        // Values survive a reopen.
        let reopened = Mailbox::open(home.path()).unwrap();
        assert_eq!(reopened.settings(&ka).unwrap(), r#"{"verbose":true}"#);
        assert_eq!(
            reopened.home(&p).unwrap().as_deref(),
            Some(r#"{"chat":"2"}"#)
        );
    }

    #[test]
    fn adoption_race() {
        let home = TempDir::new().unwrap();
        let mailbox = Mailbox::open(home.path()).unwrap();
        let key = k("42");
        let old = mailbox.route(&key, false).unwrap();

        assert!(mailbox.adopt(&key, old.as_str(), "tip-1").unwrap());
        assert!(
            !mailbox.adopt(&key, old.as_str(), "tip-2").unwrap(),
            "a stale second adopter loses"
        );
        assert_eq!(mailbox.route(&key, false).unwrap().as_str(), "tip-1");

        // A late compression tip cannot supersede a reset.
        let reset = mailbox.route(&key, true).unwrap();
        assert!(!mailbox.adopt(&key, "tip-1", "late-tip").unwrap());
        assert_eq!(mailbox.route(&key, false).unwrap(), reset);
        // An unknown route is never created by adopt.
        assert!(!mailbox.adopt(&k("none"), "a", "b").unwrap());
        assert!(mailbox.adopt(&key, reset.as_str(), reset.as_str()).is_err());
        assert!(mailbox.adopt(&key, reset.as_str(), " ").is_err());

        // Concurrent adopters of one sid: exactly one wins.
        const RACERS: usize = 8;
        let current = mailbox.route(&key, false).unwrap();
        let barrier = Arc::new(Barrier::new(RACERS));
        let handles: Vec<_> = (0..RACERS)
            .map(|n| {
                let mailbox = mailbox.clone();
                let barrier = Arc::clone(&barrier);
                let key = key.clone();
                let old = current.as_str().to_owned();
                std::thread::spawn(move || {
                    barrier.wait();
                    let new = format!("racer-{n}");
                    (new.clone(), mailbox.adopt(&key, &old, &new).unwrap())
                })
            })
            .collect();
        let results: Vec<(String, bool)> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        let winners: Vec<&String> = results
            .iter()
            .filter(|(_, won)| *won)
            .map(|(n, _)| n)
            .collect();
        assert_eq!(winners.len(), 1, "exactly one adopter wins: {results:?}");
        assert_eq!(mailbox.route(&key, false).unwrap().as_str(), winners[0]);

        // Every session the route has had is its own; a losing adopter's
        // never becomes so.
        for sid in [old.as_str(), "tip-1", reset.as_str(), winners[0]] {
            assert!(mailbox.owns(&key, sid).unwrap(), "{sid}");
        }
        assert!(!mailbox.owns(&key, "tip-2").unwrap());
        for (loser, _) in results.iter().filter(|(_, won)| !won) {
            assert!(!mailbox.owns(&key, loser).unwrap(), "{loser}");
        }
    }

    #[test]
    fn history_owns_only_what_the_route_had() {
        let home = TempDir::new().unwrap();
        let mailbox = Mailbox::open(home.path()).unwrap();
        let (a, b) = (k("42"), k("7"));
        let first = mailbox.route(&a, false).unwrap();
        let other = mailbox.route(&b, false).unwrap();

        assert!(mailbox.owns(&a, first.as_str()).unwrap());
        assert!(!mailbox.owns(&a, other.as_str()).unwrap());
        assert!(!mailbox.owns(&b, first.as_str()).unwrap());
        assert!(!mailbox.owns(&k("none"), first.as_str()).unwrap());

        // Remembering needs the route's own current session; nothing a
        // caller merely names becomes owned.
        mailbox.remember(&a, first.as_str()).unwrap();
        for (key, sid) in [(&a, other.as_str()), (&a, "guess"), (&k("none"), "guess")] {
            let refused = mailbox.remember(key, sid);
            assert!(
                matches!(
                    refused,
                    Err(StoreError::Contracts(ContractsError::Conflict(_)))
                ),
                "{sid}: {refused:?}"
            );
            assert!(!mailbox.owns(key, sid).unwrap(), "{sid}");
        }
        assert!(mailbox.remember(&a, "").is_err());
        assert!(mailbox.remember("42", first.as_str()).is_err());
        assert!(mailbox.owns(&a, " ").is_err());
        assert!(mailbox.owns("42", first.as_str()).is_err());

        // A session the route has left stays owned and may be remembered
        // again. The newest comes first.
        let second = mailbox.rotate(&a, first.as_str(), None).unwrap().unwrap();
        mailbox.remember(&a, first.as_str()).unwrap();
        assert_eq!(
            mailbox.owned(&a).unwrap(),
            [second.as_str(), first.as_str()]
        );
        assert_eq!(mailbox.owned(&b).unwrap(), [other.as_str()]);
        assert!(mailbox.owned(&k("none")).unwrap().is_empty());
    }

    #[test]
    fn history_backfills_the_current_session_only() {
        let home = TempDir::new().unwrap();
        let mailbox = Mailbox::open(home.path()).unwrap();
        let key = k("42");
        let old = mailbox.route(&key, false).unwrap();
        let current = mailbox.route(&key, true).unwrap();
        let forget = || {
            Connection::open(mailbox.path())
                .unwrap()
                .execute("DELETE FROM history", [])
                .unwrap()
        };

        // A route written before ownership was recorded.
        forget();
        assert!(!mailbox.owns(&key, current.as_str()).unwrap());
        assert_eq!(mailbox.route(&key, false).unwrap(), current);
        assert_eq!(mailbox.owned(&key).unwrap(), [current.as_str()]);
        assert!(!mailbox.owns(&key, old.as_str()).unwrap());

        forget();
        mailbox.remember(&key, current.as_str()).unwrap();
        assert!(mailbox.remember(&key, old.as_str()).is_err());
        assert_eq!(mailbox.owned(&key).unwrap(), [current.as_str()]);
    }

    #[test]
    fn history_and_route_move_together() {
        let home = TempDir::new().unwrap();
        let mailbox = Mailbox::open(home.path()).unwrap();
        let key = k("42");
        let sid = mailbox.route(&key, false).unwrap();
        let owned = mailbox.rotate(&key, sid.as_str(), None).unwrap().unwrap();
        Connection::open(mailbox.path())
            .unwrap()
            .execute_batch(
                "CREATE TRIGGER no_history BEFORE INSERT ON history \
                 BEGIN SELECT RAISE(ABORT, 'history is unavailable'); END;",
            )
            .unwrap();

        // No session may change hands without its history row.
        assert!(mailbox.route(&k("new"), false).is_err());
        assert!(mailbox.route(&key, true).is_err());
        assert!(mailbox.rotate(&key, owned.as_str(), None).is_err());
        assert!(mailbox.adopt(&key, owned.as_str(), "tip").is_err());
        assert!(mailbox.branch(&key, owned.as_str(), "child").is_err());
        let routes: Vec<(String, String)> = inspect(mailbox.path())
            .prepare("SELECT k, sid FROM routes")
            .unwrap()
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(routes, [(key.clone(), owned.as_str().to_owned())]);
        assert!(!mailbox.owns(&key, "tip").unwrap());
        assert!(!mailbox.owns(&key, "child").unwrap());
    }

    #[test]
    fn resume_needs_an_owned_session() {
        let home = TempDir::new().unwrap();
        let mailbox = Mailbox::open(home.path()).unwrap();
        let (a, b) = (k("42"), k("7"));
        let fp = "a".repeat(64);
        let old = mailbox.route(&a, false).unwrap();
        let foreign = mailbox.route(&b, false).unwrap();
        let new = mailbox.rotate(&a, old.as_str(), Some("queued")).unwrap();
        let new = new.unwrap();
        mailbox.set_model(&a, Some("m")).unwrap();
        mailbox.grant(&a, "u1", &fp, new.as_str()).unwrap();
        mailbox.grant(&a, "u1", &fp, "always").unwrap();

        // Another chat's session, a guess, a stale sender and an unknown
        // route change nothing.
        for (key, from, to) in [
            (&a, new.as_str(), foreign.as_str()),
            (&a, new.as_str(), "guess"),
            (&a, old.as_str(), old.as_str()),
            (&a, "stale", old.as_str()),
            (&k("none"), new.as_str(), old.as_str()),
        ] {
            assert!(!mailbox.resume(key, from, to).unwrap(), "{from} -> {to}");
        }
        assert!(mailbox.resume(&a, new.as_str(), "").is_err());
        assert_eq!(mailbox.route(&a, false).unwrap(), new);
        assert_eq!(mailbox.model(&a).unwrap().as_deref(), Some("m"));
        assert!(!mailbox.owns(&a, foreign.as_str()).unwrap());
        assert!(mailbox.granted(&a, "u1", &fp, new.as_str()).unwrap());

        // The session left behind keeps none of its state, and can be
        // resumed in turn.
        assert!(mailbox.resume(&a, new.as_str(), old.as_str()).unwrap());
        assert_eq!(mailbox.route(&a, false).unwrap(), old);
        assert_eq!(mailbox.model(&a).unwrap(), None);
        assert_eq!(mailbox.settings(&a).unwrap(), "{}");
        assert!(!mailbox.granted(&a, "u1", &fp, new.as_str()).unwrap());
        assert!(mailbox.granted(&a, "u1", &fp, "always").unwrap());
        assert!(mailbox.resume(&a, old.as_str(), new.as_str()).unwrap());
        assert_eq!(mailbox.route(&b, false).unwrap(), foreign);
    }

    #[test]
    fn branch_moves_the_route_and_owns_the_child() {
        let home = TempDir::new().unwrap();
        let mailbox = Mailbox::open(home.path()).unwrap();
        let key = k("42");
        let fp = "a".repeat(64);
        let first = mailbox.route(&key, false).unwrap();
        let parent = mailbox.rotate(&key, first.as_str(), Some("queued"));
        let parent = parent.unwrap().unwrap();
        mailbox.set_model(&key, Some("m")).unwrap();
        mailbox.grant(&key, "u1", &fp, parent.as_str()).unwrap();

        assert!(!mailbox.branch(&key, first.as_str(), "child").unwrap());
        assert!(!mailbox.branch(&k("none"), "x", "child").unwrap());
        assert!(
            mailbox
                .branch(&key, parent.as_str(), parent.as_str())
                .is_err()
        );
        assert!(!mailbox.owns(&key, "child").unwrap());
        assert_eq!(mailbox.route(&key, false).unwrap(), parent);

        assert!(mailbox.branch(&key, parent.as_str(), "child").unwrap());
        assert_eq!(mailbox.route(&key, false).unwrap().as_str(), "child");
        assert!(mailbox.owns(&key, "child").unwrap());
        assert!(mailbox.owns(&key, parent.as_str()).unwrap());
        // The branch goes on with the chat's model. A title queued for the
        // parent and the parent's grants are not the branch's.
        assert_eq!(mailbox.model(&key).unwrap().as_deref(), Some("m"));
        assert_eq!(mailbox.pending_title(&key, "child").unwrap(), None);
        assert!(!mailbox.granted(&key, "u1", &fp, parent.as_str()).unwrap());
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

    #[test]
    fn mailbox_grants() {
        let home = TempDir::new().unwrap();
        let mailbox = Mailbox::open(home.path()).unwrap();
        let fp = "a".repeat(64);
        let other = "b".repeat(64);

        assert!(!mailbox.granted(&k("42"), "u1", &fp, "s1").unwrap());
        mailbox.grant(&k("42"), "u1", &fp, "s1").unwrap();
        // Idempotent: a second accepted choice for the same call is one row.
        mailbox.grant(&k("42"), "u1", &fp, "s1").unwrap();
        assert!(mailbox.granted(&k("42"), "u1", &fp, "s1").unwrap());

        // Exact match on every column: another scope, user, K or call
        // is not covered by this grant.
        assert!(!mailbox.granted(&k("42"), "u1", &fp, "always").unwrap());
        assert!(!mailbox.granted(&k("42"), "u2", &fp, "s1").unwrap());
        assert!(!mailbox.granted(&k("43"), "u1", &fp, "s1").unwrap());
        assert!(!mailbox.granted(&k("42"), "u1", &other, "s1").unwrap());

        mailbox.grant(&k("42"), "u1", &other, "always").unwrap();
        assert!(mailbox.granted(&k("42"), "u1", &other, "always").unwrap());

        let conn = inspect(&home.path().join(MESSAGING_DB_FILE));
        let rows: i64 = conn
            .query_row("SELECT COUNT(*) FROM grants", [], |r| r.get(0))
            .unwrap();
        assert_eq!(rows, 2);

        // Only a SHA-256 hex digest is a fingerprint: raw arguments,
        // uppercase or short hashes are refused before any write.
        for bad in [
            "rm -rf /".to_owned(),
            "A".repeat(64),
            "a".repeat(63),
            "g".repeat(64),
            String::new(),
        ] {
            assert!(mailbox.grant(&k("42"), "u1", &bad, "s1").is_err(), "{bad}");
            assert!(
                mailbox.granted(&k("42"), "u1", &bad, "s1").is_err(),
                "{bad}"
            );
        }
        // Malformed K, blank user and blank or control-laden scope.
        assert!(mailbox.grant("[\"telegram\"]", "u1", &fp, "s1").is_err());
        assert!(mailbox.grant(&k("42"), " ", &fp, "s1").is_err());
        assert!(mailbox.grant(&k("42"), "u1", &fp, "").is_err());
        assert!(mailbox.grant(&k("42"), "u1", &fp, "s\n1").is_err());
        let rows: i64 = conn
            .query_row("SELECT COUNT(*) FROM grants", [], |r| r.get(0))
            .unwrap();
        assert_eq!(rows, 2, "refused grants write nothing");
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

    fn states(mailbox: &Mailbox) -> Vec<(i64, String, bool)> {
        inspect(mailbox.path())
            .prepare("SELECT seq, state, body IS NULL FROM inbox ORDER BY seq")
            .unwrap()
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap()
    }

    fn admitted(mailbox: &Mailbox, key: &str, event: &str) -> i64 {
        match mailbox.enqueue(key, &i(event), &queued(1), 100).unwrap() {
            Claim::New(seq) => seq,
            other => panic!("{event}: expected New, got {other:?}"),
        }
    }

    fn is_conflict<T: std::fmt::Debug>(result: StoreResult<T>) -> bool {
        matches!(
            result,
            Err(StoreError::Contracts(ContractsError::Conflict(_)))
        )
    }

    #[test]
    fn claim_control_acts_once_across_racers_and_reopen() {
        const RACERS: usize = 8;
        let home = TempDir::new().unwrap();
        let mailbox = Mailbox::open(home.path()).unwrap();
        let barrier = Arc::new(Barrier::new(RACERS));
        let handles: Vec<_> = (0..RACERS)
            .map(|_| {
                let (mailbox, barrier) = (mailbox.clone(), Arc::clone(&barrier));
                std::thread::spawn(move || {
                    barrier.wait();
                    mailbox.claim_control(&k("42"), &i("stop"), 100).unwrap()
                })
            })
            .collect();
        let won = handles
            .into_iter()
            .map(|h| h.join().unwrap())
            .filter(|won| *won)
            .count();
        assert_eq!(won, 1, "one delivery of a control event may act");
        let reopened = Mailbox::open(home.path()).unwrap();
        assert!(!reopened.claim_control(&k("42"), &i("stop"), 200).unwrap());

        // The row is terminal and bodiless: never taken, never recovered.
        let rows = states(&mailbox);
        assert_eq!(rows.len(), 1);
        assert_eq!((rows[0].1.as_str(), rows[0].2), ("done", true));
        assert_eq!(mailbox.take(&k("42")).unwrap(), None);
        assert!(mailbox.recover().unwrap().is_empty());
        assert_eq!(states(&mailbox), rows);
    }

    #[test]
    fn claim_control_shares_ids_with_messages_and_checks_inputs() {
        let home = TempDir::new().unwrap();
        let mailbox = Mailbox::open(home.path()).unwrap();
        admitted(&mailbox, &k("42"), "e1");
        // An id accepted as a message is never also a control, and back.
        assert!(!mailbox.claim_control(&k("42"), &i("e1"), 100).unwrap());
        assert!(mailbox.claim_control(&k("42"), &i("stop"), 100).unwrap());
        assert_eq!(
            mailbox
                .enqueue(&k("42"), &i("stop"), &queued(1), 101)
                .unwrap(),
            Claim::Duplicate
        );
        let before = states(&mailbox);
        assert!(mailbox.claim_control("[]", &i("x"), 1).is_err());
        assert!(mailbox.claim_control(&k("42"), "x", 1).is_err());
        assert!(mailbox.claim_control(&k("42"), &i("x"), -1).is_err());
        assert_eq!(states(&mailbox), before, "refused claims write nothing");

        // A full queue never blocks a control.
        for n in 0..MAILBOX_CAPACITY {
            admitted(&mailbox, &k("7"), &format!("f{n}"));
        }
        assert!(mailbox.claim_control(&k("7"), &i("stop7"), 100).unwrap());
    }

    #[test]
    fn steering_moves_only_a_waiting_row_and_defers_in_order() {
        let home = TempDir::new().unwrap();
        let mailbox = Mailbox::open(home.path()).unwrap();
        let key = k("42");
        let running = admitted(&mailbox, &key, "e1");
        let steer = admitted(&mailbox, &key, "e2");
        let later = admitted(&mailbox, &key, "e3");
        assert_eq!(mailbox.take(&key).unwrap().unwrap().0, running);

        assert!(is_conflict(mailbox.mark_steering(running)), "not waiting");
        assert!(is_conflict(mailbox.mark_steering(9_999)));
        assert!(is_conflict(mailbox.defer(steer)), "not steering");
        mailbox.mark_steering(steer).unwrap();
        assert!(is_conflict(mailbox.mark_steering(steer)), "moves once");
        assert_eq!(
            states(&mailbox),
            vec![
                (running, "running".to_owned(), false),
                (steer, "steering".to_owned(), false),
                (later, "waiting".to_owned(), false),
            ],
            "only its own seq moved"
        );

        // Unconsumed: back in its original place, ahead of later arrivals.
        mailbox.defer(steer).unwrap();
        assert!(is_conflict(mailbox.defer(steer)));
        assert!(is_conflict(mailbox.defer(running)));
        mailbox.finish(running, "done").unwrap();
        let (seq, body) = mailbox.take(&key).unwrap().unwrap();
        assert_eq!((seq, body), (steer, queued(1)));
    }

    #[test]
    fn steering_finishes_once_and_drops_its_body() {
        let home = TempDir::new().unwrap();
        let mailbox = Mailbox::open(home.path()).unwrap();
        let steer = admitted(&mailbox, &k("42"), "e1");
        assert!(is_conflict(mailbox.finish(steer, "done")), "still waiting");
        mailbox.mark_steering(steer).unwrap();
        mailbox.finish(steer, "done").unwrap();
        assert_eq!(states(&mailbox), vec![(steer, "done".to_owned(), true)]);
        assert!(is_conflict(mailbox.finish(steer, "done")));
        assert!(is_conflict(mailbox.defer(steer)), "consumed is final");
    }

    #[test]
    fn recover_makes_steering_uncertain_never_waiting() {
        let home = TempDir::new().unwrap();
        let mailbox = Mailbox::open(home.path()).unwrap();
        let steer = admitted(&mailbox, &k("42"), "e1");
        mailbox.mark_steering(steer).unwrap();
        let reopened = Mailbox::open(home.path()).unwrap();
        assert!(reopened.recover().unwrap().is_empty(), "nothing to replay");
        assert_eq!(
            states(&reopened),
            vec![(steer, "uncertain".to_owned(), false)],
            "the body stays as evidence"
        );
        assert_eq!(reopened.take(&k("42")).unwrap(), None);
        assert!(is_conflict(reopened.defer(steer)));
        assert_eq!(
            reopened
                .enqueue(&k("42"), &i("e1"), &queued(1), 200)
                .unwrap(),
            Claim::Duplicate
        );
    }

    #[test]
    fn steering_settles_each_row_by_seq() {
        let home = TempDir::new().unwrap();
        let mailbox = Mailbox::open(home.path()).unwrap();
        let key = k("42");
        let running = admitted(&mailbox, &key, "e1");
        mailbox.take(&key).unwrap().unwrap();
        // The same body every time: only the seq tells them apart.
        let steers = ["e2", "e3", "e4"].map(|event| admitted(&mailbox, &key, event));
        for seq in steers {
            mailbox.mark_steering(seq).unwrap();
        }
        let [saved, unknown, unread] = steers;
        mailbox.finish(saved, "done").unwrap();
        mailbox.finish(unknown, "uncertain").unwrap();
        mailbox.defer(unread).unwrap();
        mailbox.finish(running, "failed").unwrap();
        assert_eq!(
            states(&mailbox),
            vec![
                (running, "failed".to_owned(), true),
                (saved, "done".to_owned(), true),
                (unknown, "uncertain".to_owned(), false),
                (unread, "waiting".to_owned(), false),
            ],
            "an uncertain row keeps its body for the operator"
        );
        assert_eq!(mailbox.state(unknown).unwrap().unwrap(), "uncertain");
        assert_eq!(mailbox.state(9_999).unwrap(), None);

        // Uncertain is final: not settled again, not replayed.
        assert!(is_conflict(mailbox.finish(unknown, "done")));
        assert!(is_conflict(mailbox.defer(unknown)));
        assert_eq!(mailbox.recover().unwrap(), std::slice::from_ref(&key));
        assert_eq!(mailbox.take(&key).unwrap().unwrap().0, unread);
        mailbox.finish(unread, "done").unwrap();
        assert_eq!(mailbox.take(&key).unwrap(), None);
    }

    #[test]
    fn cancel_waiting_stops_at_the_bound_and_at_the_key() {
        let home = TempDir::new().unwrap();
        let mailbox = Mailbox::open(home.path()).unwrap();
        let key = k("42");
        assert_eq!(mailbox.waiting(&key).unwrap(), None);
        let running = admitted(&mailbox, &key, "e1");
        mailbox.take(&key).unwrap().unwrap();
        let steer = admitted(&mailbox, &key, "e2");
        mailbox.mark_steering(steer).unwrap();
        assert_eq!(mailbox.waiting(&key).unwrap(), None, "neither waits");
        let old = ["e3", "e4"].map(|event| admitted(&mailbox, &key, event));
        let other = admitted(&mailbox, &k("7"), "o1");
        assert_eq!(mailbox.waiting(&key).unwrap(), Some((2, old[1])));
        let later = admitted(&mailbox, &key, "e5");

        assert_eq!(mailbox.cancel_waiting(&key, old[1]).unwrap(), 2);
        assert_eq!(
            states(&mailbox),
            vec![
                (running, "running".to_owned(), false),
                (steer, "steering".to_owned(), false),
                (old[0], "cancelled".to_owned(), true),
                (old[1], "cancelled".to_owned(), true),
                (other, "waiting".to_owned(), false),
                (later, "waiting".to_owned(), false),
            ]
        );
        assert_eq!(mailbox.cancel_waiting(&key, old[1]).unwrap(), 0, "once");
        assert_eq!(
            mailbox.enqueue(&key, &i("e3"), &queued(1), 200).unwrap(),
            Claim::Duplicate,
            "a cancelled message is not accepted again"
        );
        mailbox.finish(running, "cancelled").unwrap();
        assert_eq!(mailbox.take(&key).unwrap().unwrap().0, later);
        assert!(mailbox.cancel_waiting("[]", 9).is_err());
        assert!(mailbox.waiting("[]").is_err());
    }

    #[test]
    fn release_control_undoes_only_a_claim() {
        let home = TempDir::new().unwrap();
        let mailbox = Mailbox::open(home.path()).unwrap();
        let key = k("42");
        assert!(mailbox.claim_control(&key, &i("c1"), 100).unwrap());
        assert!(!mailbox.release_control(&k("7"), &i("c1")).unwrap());
        assert!(mailbox.release_control(&key, &i("c1")).unwrap());
        assert!(!mailbox.release_control(&key, &i("c1")).unwrap(), "gone");
        assert!(mailbox.claim_control(&key, &i("c1"), 101).unwrap());

        // A message that waits or runs is not a claim.
        let seq = admitted(&mailbox, &key, "e1");
        assert!(!mailbox.release_control(&key, &i("e1")).unwrap());
        mailbox.take(&key).unwrap().unwrap();
        assert!(!mailbox.release_control(&key, &i("e1")).unwrap());
        assert_eq!(mailbox.state(seq).unwrap().unwrap(), "running");
        assert!(mailbox.release_control(&key, "x").is_err());
    }

    #[test]
    fn discard_acknowledges_only_this_keys_uncertain_rows() {
        let home = TempDir::new().unwrap();
        let mailbox = Mailbox::open(home.path()).unwrap();
        let key = k("42");
        let lost = admitted(&mailbox, &key, "e1");
        let other = admitted(&mailbox, &k("7"), "o1");
        mailbox.take(&key).unwrap().unwrap();
        mailbox.take(&k("7")).unwrap().unwrap();
        mailbox.recover().unwrap();
        let waiting = admitted(&mailbox, &key, "e2");

        assert_eq!(mailbox.discard(&key).unwrap(), 1);
        assert_eq!(mailbox.discard(&key).unwrap(), 0, "nothing is left");
        assert_eq!(
            states(&mailbox),
            vec![
                (lost, "acknowledged".to_owned(), true),
                (other, "uncertain".to_owned(), false),
                (waiting, "waiting".to_owned(), false),
            ]
        );
        // Dropped for good: not recovered, not accepted again.
        assert_eq!(mailbox.recover().unwrap(), std::slice::from_ref(&key));
        assert_eq!(
            mailbox.enqueue(&key, &i("e1"), &queued(1), 200).unwrap(),
            Claim::Duplicate
        );
        assert_eq!(mailbox.take(&key).unwrap().unwrap().0, waiting);
        assert!(mailbox.discard("[]").is_err());
    }
}
