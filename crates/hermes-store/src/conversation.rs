//! One writer at a time per conversation, across processes.
//!
//! A shared session store lets several processes write at once. A turn is many
//! separate writes, so the process running one holds a [`ConversationClaim`]
//! until the turn ends. The claim is an advisory lock on a small file beside
//! the database; the system releases it if the process dies.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use hermes_contracts::{ContractsError, EnsureSessionRequest, SessionId, SessionRecord};
use rusqlite::{Connection, OptionalExtension as _};

use crate::coordination::{LockFile, LockMode};
use crate::holder::{StoreHolder, TRANSCRIPT_WRITE_PATIENCE_S, WritePatience};
use crate::{StoreError, StoreResult};

/// Conversations a sweep claims at once. Each claim is an open file.
const SWEEP_BATCH: usize = 200;
/// Directory suffix beside the database that holds the claim files.
const CLAIMS_SUFFIX: &str = ".turns";
/// A finishing holder removes its file, which can race another process that
/// is opening it. Each attempt opens the path afresh, for at most this long.
const FILE_RACE_PATIENCE: Duration = Duration::from_secs(1);
const FILE_RACE_POLL: Duration = Duration::from_millis(1);

/// Exclusive right to change one conversation's transcript.
///
/// Hold it for a whole turn, and while undoing, rewinding, compressing or
/// deleting. Reading and forking need no claim.
#[derive(Debug)]
pub struct ConversationClaim {
    session_id: SessionId,
    path: PathBuf,
    lock: LockFile,
}

impl ConversationClaim {
    /// The claimed conversation.
    pub fn session_id(&self) -> &SessionId {
        &self.session_id
    }
}

impl Drop for ConversationClaim {
    fn drop(&mut self) {
        // Still locked here, so no other process can hold a claim on this
        // file. Whoever opened it meanwhile sees that the path changed.
        if self.lock.verify().is_ok() {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// A point in a conversation's history. It differs after any append, undo,
/// rewind or compression.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ConversationVersion {
    newest_row: i64,
    live_rows: i64,
}

pub(crate) fn version_on_conn(conn: &Connection, id: &str) -> StoreResult<ConversationVersion> {
    Ok(conn.query_row(
        "SELECT COALESCE((SELECT MAX(id) FROM messages WHERE session_id = ?1), 0), \
         COALESCE((SELECT message_count FROM sessions WHERE id = ?1), 0)",
        [id],
        |row| {
            Ok(ConversationVersion {
                newest_row: row.get(0)?,
                live_rows: row.get(1)?,
            })
        },
    )?)
}

pub(crate) fn claims_dir(writer_lock: &Path) -> PathBuf {
    let name = writer_lock
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    let db = name.strip_suffix(".writer.lock").unwrap_or(&name);
    writer_lock.with_file_name(format!("{db}{CLAIMS_SUFFIX}"))
}

/// Right to continue one conversation's goal or loop without being asked.
///
/// An open chat holds it for the conversation on screen and the gateway takes
/// it for each conversation it works on, so only one of them decides that the
/// next turn is due. It does not stop anyone from running a turn: that still
/// needs a [`ConversationClaim`].
#[derive(Debug)]
pub struct GoalDriverClaim(ConversationClaim);

impl GoalDriverClaim {
    /// The conversation whose goal and loop this process drives.
    pub fn session_id(&self) -> &SessionId {
        self.0.session_id()
    }
}

/// Delete the claimed conversation inside the caller's write transaction.
/// Conversations branched from it stay and lose their parent link. Reports
/// whether it existed. Keep the claim until the transaction has committed.
pub fn delete_conversation(conn: &Connection, claim: &ConversationClaim) -> StoreResult<bool> {
    let id = claim.session_id.as_str();
    conn.execute(
        "UPDATE sessions SET parent_session_id = NULL WHERE parent_session_id = ?1",
        [id],
    )?;
    conn.execute("DELETE FROM messages WHERE session_id = ?1", [id])?;
    Ok(conn.execute("DELETE FROM sessions WHERE id = ?1", [id])? > 0)
}

/// What a sweep over several conversations did.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct DeletedConversations {
    /// Ids that were deleted.
    pub deleted: Vec<String>,
    /// Ids left alone because a turn is using them.
    pub busy: Vec<String>,
}

/// Ids can be long or hold path characters, so the file is named by a hash
/// (FNV-1a). A collision only makes two conversations take turns.
fn claim_file_name(id: &str, extension: &str) -> String {
    let hash = id.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    });
    format!("{hash:016x}.{extension}")
}

fn ensure_claims_dir(dir: &Path) -> StoreResult<()> {
    let mut builder = std::fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt as _;
        builder.mode(0o700);
    }
    match builder.create(dir) {
        Err(err) if err.kind() != std::io::ErrorKind::AlreadyExists => return Err(err.into()),
        _ => {}
    }
    if !std::fs::symlink_metadata(dir)?.is_dir() {
        return Err(ContractsError::InvalidInput(format!(
            "refusing to use {}: a directory is required",
            dir.display()
        ))
        .into());
    }
    Ok(())
}

impl StoreHolder {
    /// Claim a conversation, or report at once that it is busy.
    pub fn claim_conversation(&self, session_id: &SessionId) -> StoreResult<ConversationClaim> {
        self.claim_file(session_id, "lock")
    }

    /// Become the one process that continues this conversation's goal or loop,
    /// or `None` while another process is.
    pub fn claim_goal_driver(
        &self,
        session_id: &SessionId,
    ) -> StoreResult<Option<GoalDriverClaim>> {
        match self.claim_file(session_id, "driver") {
            Ok(claim) => Ok(Some(GoalDriverClaim(claim))),
            Err(StoreError::ConversationBusy { .. }) => Ok(None),
            Err(err) => Err(err),
        }
    }

    fn claim_file(
        &self,
        session_id: &SessionId,
        extension: &str,
    ) -> StoreResult<ConversationClaim> {
        let dir = self.claims_dir();
        ensure_claims_dir(dir)?;
        let path = dir.join(claim_file_name(session_id.as_str(), extension));
        let deadline = Instant::now() + FILE_RACE_PATIENCE;
        loop {
            let tried = LockFile::create(&path)
                .and_then(|lock| Ok(lock.try_acquire(LockMode::Exclusive)?.then_some(lock)));
            match tried {
                Ok(Some(lock)) => {
                    return Ok(ConversationClaim {
                        session_id: session_id.clone(),
                        path,
                        lock,
                    });
                }
                Ok(None) => {
                    return Err(StoreError::ConversationBusy {
                        session_id: session_id.to_string(),
                    });
                }
                Err(_) if Instant::now() < deadline => std::thread::sleep(FILE_RACE_POLL),
                Err(err) => return Err(err),
            }
        }
    }

    /// The conversation's current version, for a later check that nothing changed.
    pub fn conversation_version(&self, session_id: &SessionId) -> StoreResult<ConversationVersion> {
        self.with_connection(|conn| version_on_conn(conn, session_id.as_str()))
    }

    /// Record that the user of this process is looking at the conversation as
    /// it is now. Undo and rewind refuse once another process has changed it.
    /// This process's own writes are recorded without calling this.
    pub fn mark_conversation_seen(&self, session_id: &SessionId) -> StoreResult<()> {
        let version = self.conversation_version(session_id)?;
        self.seen()?.insert(session_id.to_string(), version);
        Ok(())
    }

    pub(crate) fn refuse_unseen_changes(&self, conn: &Connection, id: &str) -> StoreResult<()> {
        let seen = self.seen()?.get(id).copied();
        match seen {
            Some(seen) if seen != version_on_conn(conn, id)? => {
                Err(StoreError::ConversationChanged {
                    session_id: id.to_owned(),
                })
            }
            _ => Ok(()),
        }
    }

    /// Find the session with this title, or create it with the title already
    /// set. Two processes asking for the same title get the same session.
    pub fn find_or_create_titled_session(
        &self,
        request: &EnsureSessionRequest,
        title: &str,
        cwd: Option<&Path>,
    ) -> StoreResult<SessionRecord> {
        if title.trim().is_empty() {
            return Err(
                ContractsError::InvalidInput("session title must not be empty".to_owned()).into(),
            );
        }
        crate::repo::validate_ensure_request(request)?;
        self.run_write(TRANSCRIPT_WRITE_PATIENCE_S, |conn| {
            let existing: Option<String> = conn
                .query_row("SELECT id FROM sessions WHERE title = ?1", [title], |row| {
                    row.get(0)
                })
                .optional()?;
            if let Some(id) = existing {
                return crate::repo::stored_session_record(conn, &SessionId::new(id), false);
            }
            let record = crate::repo::ensure_session_on_conn(conn, request, cwd, None)?;
            if !record.created {
                return Err(ContractsError::Conflict(format!(
                    "session {} already exists",
                    request.session_id
                ))
                .into());
            }
            conn.execute(
                "UPDATE sessions SET title = ?1 WHERE id = ?2",
                rusqlite::params![title, request.session_id.as_str()],
            )?;
            Ok(record)
        })
    }

    /// Delete the conversations `select` returns, except those a turn is
    /// using. Every batch is its own transaction and runs `select` again once
    /// it holds its claims, because a turn may have changed the answer.
    /// With `retire`, the ids can never be created again.
    pub fn delete_conversations_matching(
        &self,
        retire: bool,
        select: impl Fn(&Connection) -> StoreResult<Vec<String>>,
    ) -> StoreResult<DeletedConversations> {
        let candidates = self.with_connection(&select)?;
        let mut report = DeletedConversations::default();
        for batch in candidates.chunks(SWEEP_BATCH) {
            let mut claims = Vec::with_capacity(batch.len());
            for id in batch {
                match self.claim_conversation(&SessionId::new(id.clone())) {
                    Ok(claim) => claims.push(claim),
                    Err(StoreError::ConversationBusy { .. }) => report.busy.push(id.clone()),
                    Err(err) => return Err(err),
                }
            }
            let deleted = self.write_transaction(WritePatience::Routine, |conn| {
                let current: HashSet<String> = select(conn)?.into_iter().collect();
                let mut deleted = Vec::new();
                for claim in &claims {
                    let id = claim.session_id.as_str();
                    if !current.contains(id) || !delete_conversation(conn, claim)? {
                        continue;
                    }
                    if retire {
                        conn.execute(
                            "INSERT OR REPLACE INTO state_meta (key, value) VALUES (?1, '1')",
                            [format!("{}{id}", crate::repo::RETIRED_PREFIX)],
                        )?;
                    }
                    deleted.push(id.to_owned());
                }
                Ok(deleted)
            })?;
            report.deleted.extend(deleted);
        }
        Ok(report)
    }

    /// Delete every empty conversation counted by
    /// [`count_empty`](crate::SessionRepo::count_empty), except those in use.
    pub fn delete_empty_conversations(&self) -> StoreResult<DeletedConversations> {
        self.delete_conversations_matching(false, crate::repo::empty_session_ids)
    }
}
