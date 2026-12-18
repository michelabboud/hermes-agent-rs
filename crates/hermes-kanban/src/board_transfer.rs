//! Safe transfer of kanban rows between boards (K16b): the database
//! half of board export/import. Archive framing lives in the daemon
//! (`kanban_archive`); this module only ever sees a staged SQLite file
//! plus a staged attachments directory.
//!
//! **Export** ([`snapshot_board`]) takes a `VACUUM INTO` snapshot of
//! the live board through its own connection, so committed rows still
//! sitting in the WAL are included (copying the main file alone would
//! drop them), then scrubs machine-local state from the snapshot in
//! one transaction ([`scrub_local_state`]).
//!
//! **Import** ([`import_board_rows`]) treats the incoming file as
//! hostile input:
//! - it is opened read-only and immutable, with `trusted_schema=OFF`
//!   and `query_only=ON`: its triggers never fire, its journal is
//!   never replayed, its migrations never run, and functions named in
//!   its schema are not trusted;
//! - its schema must be the kernel's: the six application tables are
//!   ordinary tables, no unknown table or view exists, and a stamped
//!   schema version is known. Python archives may lack Rust-only
//!   optional columns and `kanban_meta`; target defaults fill those in;
//! - rows move through explicit column lists built from the
//!   kernel-owned identifier constants below, every value bound as a
//!   parameter, into an **empty** target board in one write
//!   transaction. Row ids and `sqlite_sequence` are preserved, and
//!   dangling task/run references abort the whole import;
//! - nothing else crosses: not the schema, triggers, notify
//!   subscriptions, `kanban_meta`, or extensions.
//!
//! The same scrub then runs on the imported rows, and
//! [`relocate_rows`] re-anchors attachments that were really shipped,
//! drops the rest, clears foreign workspace paths, and parks tasks
//! whose `dir`/`worktree` workspace cannot move between machines.

use std::collections::BTreeMap;
use std::path::{Component, Path};

use rusqlite::types::Value;
use rusqlite::{Connection, OpenFlags, OptionalExtension, Transaction, params_from_iter};
use serde_json::json;

use crate::db::{KanbanDb, append_event};
use crate::error::{KanbanError, KanbanResult};
use crate::schema::SCHEMA_VERSION;
use crate::types::TaskStatus;

/// Attachments live under `<board dir>/attachments/<task id>/<filename>`
/// on a board and under `<staged dir>/attachments/...` in an archive.
const ATTACHMENTS_DIR: &str = "attachments";

/// Workspace kinds a task may carry. Mirrors the kernel's private
/// `VALID_WORKSPACE_KINDS` (Python `VALID_WORKSPACE_KINDS`).
const WORKSPACE_KINDS: [&str; 3] = ["scratch", "worktree", "dir"];

/// Workspace kinds bound to a path on the exporting machine.
const MACHINE_BOUND_WORKSPACE_KINDS: [&str; 2] = ["dir", "worktree"];

/// Statuses a machine-bound task would be dispatched from; on import
/// such a task is parked in `triage` for a human to re-home it.
const PARKED_FROM_STATUSES: [&str; 4] = ["ready", "running", "todo", "scheduled"];

/// The event kind appended to every imported task.
const IMPORTED_EVENT_KIND: &str = "imported";

/// Storage class a kernel column must hold after the copy (`NULL` is
/// always allowed; `NOT NULL` is enforced by the target schema).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Text,
    Integer,
}

impl Kind {
    fn sqlite_type(self) -> &'static str {
        match self {
            Kind::Text => "text",
            Kind::Integer => "integer",
        }
    }
}

/// One kernel-owned column. `required` columns must exist in every
/// archive (primary keys and the `NOT NULL` columns without a default
/// that both the Python and the Rust schema define); the rest may be
/// absent from an older or Python archive and take the target default.
struct Column {
    name: &'static str,
    kind: Kind,
    required: bool,
}

const fn req(name: &'static str, kind: Kind) -> Column {
    Column {
        name,
        kind,
        required: true,
    }
}

const fn opt(name: &'static str, kind: Kind) -> Column {
    Column {
        name,
        kind,
        required: false,
    }
}

/// One transferable table: kernel name, columns, and whether its id is
/// `AUTOINCREMENT` (so its `sqlite_sequence` row travels too).
struct Table {
    name: &'static str,
    columns: &'static [Column],
    autoincrement: bool,
}

use Kind::{Integer as I, Text as T};

/// `tasks` columns, in `schema::BASE_DDL` order.
const TASK_COLUMNS: &[Column] = &[
    req("id", T),
    req("title", T),
    opt("body", T),
    opt("assignee", T),
    req("status", T),
    opt("priority", I),
    opt("created_by", T),
    req("created_at", I),
    opt("started_at", I),
    opt("completed_at", I),
    opt("workspace_kind", T),
    opt("workspace_path", T),
    opt("branch_name", T),
    opt("project_id", T),
    opt("claim_lock", T),
    opt("claim_expires", I),
    opt("tenant", T),
    opt("result", T),
    opt("idempotency_key", T),
    opt("consecutive_failures", I),
    opt("worker_pid", I),
    opt("worker_started_at", I),
    opt("last_failure_error", T),
    opt("max_runtime_seconds", I),
    opt("last_heartbeat_at", I),
    opt("current_run_id", I),
    opt("workflow_template_id", T),
    opt("current_step_key", T),
    opt("skills", T),
    opt("model_override", T),
    opt("provider_override", T),
    opt("reasoning_effort", T),
    opt("max_retries", I),
    opt("goal_mode", I),
    opt("goal_max_turns", I),
    opt("session_id", T),
    opt("block_kind", T),
    opt("block_recurrences", I),
    opt("completion_contract", T),
    opt("scheduled_until", I),
    opt("pr_url", T),
    opt("pr_expected_head_sha", T),
];

const LINK_COLUMNS: &[Column] = &[req("parent_id", T), req("child_id", T)];

const RUN_COLUMNS: &[Column] = &[
    req("id", I),
    req("task_id", T),
    opt("profile", T),
    opt("step_key", T),
    req("status", T),
    opt("claim_lock", T),
    opt("claim_expires", I),
    opt("worker_pid", I),
    opt("worker_started_at", I),
    opt("max_runtime_seconds", I),
    opt("last_heartbeat_at", I),
    req("started_at", I),
    opt("ended_at", I),
    opt("outcome", T),
    opt("summary", T),
    opt("metadata", T),
    opt("error", T),
];

const COMMENT_COLUMNS: &[Column] = &[
    req("id", I),
    req("task_id", T),
    req("author", T),
    req("body", T),
    req("created_at", I),
];

const EVENT_COLUMNS: &[Column] = &[
    req("id", I),
    req("task_id", T),
    opt("run_id", I),
    req("kind", T),
    opt("payload", T),
    req("created_at", I),
];

const ATTACHMENT_COLUMNS: &[Column] = &[
    req("id", I),
    req("task_id", T),
    req("filename", T),
    req("stored_path", T),
    opt("content_type", T),
    opt("size", I),
    opt("uploaded_by", T),
    req("created_at", I),
];

/// The six application tables, in insert order (parents first).
const TABLES: &[Table] = &[
    Table {
        name: "tasks",
        columns: TASK_COLUMNS,
        autoincrement: false,
    },
    Table {
        name: "task_links",
        columns: LINK_COLUMNS,
        autoincrement: false,
    },
    Table {
        name: "task_runs",
        columns: RUN_COLUMNS,
        autoincrement: true,
    },
    Table {
        name: "task_comments",
        columns: COMMENT_COLUMNS,
        autoincrement: true,
    },
    Table {
        name: "task_events",
        columns: EVENT_COLUMNS,
        autoincrement: true,
    },
    Table {
        name: "task_attachments",
        columns: ATTACHMENT_COLUMNS,
        autoincrement: true,
    },
];

/// Kernel tables an archive may carry that are never copied.
const IGNORED_KERNEL_TABLES: [&str; 2] = ["kanban_meta", "kanban_notify_subs"];

/// Tables of the kernel schema that must be empty in an import target.
const TARGET_EMPTY_TABLES: [&str; 7] = [
    "tasks",
    "task_links",
    "task_runs",
    "task_comments",
    "task_events",
    "task_attachments",
    "kanban_notify_subs",
];

/// Outcome of [`import_board_rows`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportRows {
    /// Rows copied from the archive, per application table (before
    /// relocation drops attachments or appends `imported` events), so
    /// it equals the exporting [`snapshot_board`] counts.
    pub counts: BTreeMap<String, i64>,
    /// Attachment rows re-anchored to a shipped artifact.
    pub restored: i64,
    /// Tasks parked in `triage` because their workspace is machine-bound.
    pub parked: i64,
    /// Human-readable notes: ignored archive columns, dropped
    /// attachments, parked tasks.
    pub warnings: Vec<String>,
}

/// Outcome of [`relocate_rows`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Relocation {
    /// Attachment rows re-anchored to `final_dir`.
    pub restored: i64,
    /// Tasks parked in `triage`.
    pub parked: i64,
    /// One line per dropped attachment and per parked task.
    pub warnings: Vec<String>,
}

/// Snapshot the live board `db` into the new file `private_output`
/// and scrub machine-local state from the snapshot. Returns the row
/// count of each application table in the snapshot.
///
/// `private_output` must not exist; its parent directory must. The
/// file is claimed exclusively with mode `0600` (unix) before SQLite
/// writes it, and is left in rollback-journal mode so it is
/// self-contained. The live board is only read. On error a partial
/// (possibly unscrubbed) file may remain at `private_output`: the
/// caller owns the private staging directory and discards it.
pub fn snapshot_board(
    db: &KanbanDb,
    private_output: &Path,
    now: i64,
) -> KanbanResult<BTreeMap<String, i64>> {
    let target = path_text(private_output)?;
    let parent = private_output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    if !std::fs::metadata(parent)?.is_dir() {
        return Err(KanbanError::InvalidInput(format!(
            "snapshot directory {} is not a directory",
            parent.display()
        )));
    }
    claim_private_file(private_output)?;

    // VACUUM INTO through the live connection reads one consistent
    // snapshot, WAL frames included. The path is a bound parameter.
    db.with_connection(|conn| {
        conn.execute("VACUUM INTO ?1", [target])?;
        Ok(())
    })?;

    let mut conn = Connection::open_with_flags(
        private_output,
        OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )?;
    conn.execute_batch("PRAGMA trusted_schema=OFF;")?;
    let mode: String = conn.query_row("PRAGMA journal_mode=DELETE", [], |row| row.get(0))?;
    if !mode.eq_ignore_ascii_case("delete") {
        return Err(KanbanError::InvalidInput(format!(
            "snapshot {} kept journal_mode {mode:?}, expected delete",
            private_output.display()
        )));
    }
    let tx = conn.transaction()?;
    scrub_local_state(&tx, now)?;
    let counts = table_counts(&tx)?;
    tx.commit()?;
    conn.close().map_err(|(_, err)| KanbanError::Sqlite(err))?;
    Ok(counts)
}

/// Clear every machine-local field a board carries, inside `tx`:
/// task claims, leases, worker PIDs and fingerprints, the current run,
/// heartbeats, session and project links, the last failure and the
/// failure counter; `running` tasks go back to `ready`. Open runs are
/// released (`outcome` defaults to `reclaimed`, `ended_at` to `now`),
/// every run loses its lock, lease, PID, fingerprint and heartbeat,
/// and notify subscriptions are removed.
pub fn scrub_local_state(tx: &Transaction<'_>, now: i64) -> KanbanResult<()> {
    tx.execute(
        "UPDATE tasks SET \
            status = CASE WHEN status = 'running' THEN 'ready' ELSE status END, \
            claim_lock = NULL, claim_expires = NULL, worker_pid = NULL, \
            worker_started_at = NULL, current_run_id = NULL, last_heartbeat_at = NULL, \
            session_id = NULL, project_id = NULL, last_failure_error = NULL, \
            consecutive_failures = 0",
        [],
    )?;
    tx.execute(
        "UPDATE task_runs SET status = 'released', \
            outcome = COALESCE(outcome, 'reclaimed'), ended_at = COALESCE(ended_at, ?1) \
         WHERE status = 'running'",
        [now],
    )?;
    tx.execute(
        "UPDATE task_runs SET claim_lock = NULL, claim_expires = NULL, worker_pid = NULL, \
            worker_started_at = NULL, last_heartbeat_at = NULL",
        [],
    )?;
    tx.execute("DELETE FROM kanban_notify_subs", [])?;
    Ok(())
}

/// Copy the rows of the staged archive database `input` into the
/// empty board `target`, then scrub and relocate them, all in one
/// write transaction: any failure leaves `target` untouched.
///
/// `staged_dir` is the extracted archive root (attachments are looked
/// up under `staged_dir/attachments/<task id>/`); `final_dir` is where
/// the board directory will live once published, so re-anchored
/// `stored_path`s point there. `slug` names the board in each task's
/// `imported` event.
pub fn import_board_rows(
    input: &Path,
    target: &KanbanDb,
    final_dir: &Path,
    staged_dir: &Path,
    slug: &str,
    now: i64,
) -> KanbanResult<ImportRows> {
    if slug.trim().is_empty() {
        return Err(KanbanError::InvalidInput(
            "import board slug is required".into(),
        ));
    }
    let source = open_input(input)?;
    let inspected = inspect_input(&source)?;
    let mut data: Vec<Vec<Vec<Value>>> = Vec::with_capacity(TABLES.len());
    for (table, present) in TABLES.iter().zip(&inspected.present) {
        data.push(read_rows(&source, table.name, present)?);
    }
    drop(source);

    let counts: BTreeMap<String, i64> = TABLES
        .iter()
        .zip(&data)
        .map(|(table, rows)| (table.name.to_string(), rows.len() as i64))
        .collect();

    let relocation = target.write_txn(|tx| {
        ensure_target_empty(tx)?;
        for ((table, present), rows) in TABLES.iter().zip(&inspected.present).zip(&data) {
            insert_rows(tx, table.name, present, rows)?;
        }
        for (name, seq) in &inspected.sequences {
            restore_sequence(tx, name, *seq)?;
        }
        validate_imported(tx)?;
        scrub_local_state(tx, now)?;
        relocate_rows(tx, final_dir, staged_dir, slug, now)
    })?;

    let mut warnings = inspected.warnings;
    warnings.extend(relocation.warnings);
    Ok(ImportRows {
        counts,
        restored: relocation.restored,
        parked: relocation.parked,
        warnings,
    })
}

/// Re-home freshly imported rows on this machine, inside `tx`:
/// - an attachment row is kept only when `<staged_dir>/attachments/
///   <task id>/<filename>` is a regular file (no symlinks at any of
///   the three levels, filename and task id each a single plain path
///   component); its `stored_path` becomes the same location under
///   `final_dir`. Every other attachment row is deleted with a warning;
/// - tasks whose workspace kind is `dir`/`worktree` and whose status
///   is `ready`, `running`, `todo` or `scheduled` are parked in
///   `triage`, with a warning;
/// - every task loses `workspace_path` and `branch_name` and gets one
///   `imported` event `{"board": slug, "parked": bool}`.
pub fn relocate_rows(
    tx: &Transaction<'_>,
    final_dir: &Path,
    staged_dir: &Path,
    slug: &str,
    now: i64,
) -> KanbanResult<Relocation> {
    let mut out = Relocation::default();
    let staged_root = staged_dir.join(ATTACHMENTS_DIR);
    let final_root = final_dir.join(ATTACHMENTS_DIR);

    let attachments: Vec<(i64, String, String)> = {
        let mut stmt =
            tx.prepare("SELECT id, task_id, filename FROM task_attachments ORDER BY id")?;
        let rows = stmt.query_map([], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))?;
        rows.collect::<Result<_, _>>()?
    };
    for (id, task_id, filename) in attachments {
        match staged_artifact(&staged_root, &task_id, &filename)? {
            Ok(()) => {
                let stored = final_root.join(&task_id).join(&filename);
                tx.execute(
                    "UPDATE task_attachments SET stored_path = ?1 WHERE id = ?2",
                    rusqlite::params![path_text(&stored)?, id],
                )?;
                out.restored += 1;
            }
            Err(reason) => {
                tx.execute("DELETE FROM task_attachments WHERE id = ?1", [id])?;
                out.warnings.push(format!(
                    "attachment {filename:?} (id {id}) on task {task_id} dropped: {reason}"
                ));
            }
        }
    }

    let tasks: Vec<(String, String, String)> = {
        let mut stmt = tx.prepare("SELECT id, workspace_kind, status FROM tasks ORDER BY id")?;
        let rows = stmt.query_map([], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))?;
        rows.collect::<Result<_, _>>()?
    };
    for (task_id, kind, status) in tasks {
        let parked = MACHINE_BOUND_WORKSPACE_KINDS.contains(&kind.as_str())
            && PARKED_FROM_STATUSES.contains(&status.as_str());
        if parked {
            tx.execute(
                "UPDATE tasks SET status = ?1 WHERE id = ?2",
                rusqlite::params![TaskStatus::Triage.as_str(), task_id],
            )?;
            out.parked += 1;
            out.warnings.push(format!(
                "task {task_id} parked in triage: its {kind} workspace does not move between machines"
            ));
        }
        append_event(
            tx,
            &task_id,
            IMPORTED_EVENT_KIND,
            Some(json!({"board": slug, "parked": parked})),
            None,
            now,
        )?;
    }
    tx.execute(
        "UPDATE tasks SET workspace_path = NULL, branch_name = NULL",
        [],
    )?;
    Ok(out)
}

// --- Internals ---

/// What [`inspect_input`] learned about a validated archive database.
struct Inspected {
    /// Per [`TABLES`] entry, the kernel columns present in the archive.
    present: Vec<Vec<&'static str>>,
    /// `(table, seq)` rows of the archive's `sqlite_sequence`.
    sequences: Vec<(&'static str, i64)>,
    /// Ignored extra columns.
    warnings: Vec<String>,
}

/// Open the staged archive database read-only. On unix it is opened
/// as an immutable URI, so no `-wal`/`-shm`/journal next to it is
/// read, created or replayed.
fn open_input(path: &Path) -> KanbanResult<Connection> {
    let meta = std::fs::symlink_metadata(path)?;
    if !meta.is_file() {
        return Err(KanbanError::InvalidInput(format!(
            "board archive database {} is not a regular file",
            path.display()
        )));
    }
    let conn = open_read_only(path)?;
    conn.execute_batch(
        "PRAGMA trusted_schema=OFF;\
         PRAGMA query_only=ON;\
         PRAGMA cell_size_check=ON;",
    )?;
    let trusted: i64 = conn.query_row("PRAGMA trusted_schema", [], |row| row.get(0))?;
    if trusted != 0 {
        return Err(KanbanError::InvalidInput(
            "SQLite refused to disable trusted_schema for the board archive".into(),
        ));
    }
    Ok(conn)
}

#[cfg(unix)]
fn open_read_only(path: &Path) -> KanbanResult<Connection> {
    use std::os::unix::ffi::OsStrExt as _;
    let mut uri = String::from("file:");
    for &byte in path.as_os_str().as_bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~' | b'/') {
            uri.push(char::from(byte));
        } else {
            uri.push_str(&format!("%{byte:02X}"));
        }
    }
    uri.push_str("?mode=ro&immutable=1");
    Ok(Connection::open_with_flags(
        &uri,
        OpenFlags::SQLITE_OPEN_READ_ONLY
            | OpenFlags::SQLITE_OPEN_URI
            | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )?)
}

#[cfg(not(unix))]
fn open_read_only(path: &Path) -> KanbanResult<Connection> {
    Ok(Connection::open_with_flags(
        path,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )?)
}

/// Validate the archive schema and collect what the copy needs.
fn inspect_input(conn: &Connection) -> KanbanResult<Inspected> {
    let check: String = conn.query_row("PRAGMA quick_check(1)", [], |row| row.get(0))?;
    if check != "ok" {
        return Err(KanbanError::InvalidInput(format!(
            "board archive database failed its integrity check: {check}"
        )));
    }

    let objects: Vec<(String, String, Option<String>)> = {
        let mut stmt = conn.prepare("SELECT type, name, sql FROM sqlite_master")?;
        let rows = stmt.query_map([], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))?;
        rows.collect::<Result<_, _>>()?
    };
    let mut found: Vec<&str> = Vec::new();
    let mut has_meta = false;
    let mut has_sequence = false;
    for (kind, name, sql) in &objects {
        match kind.as_str() {
            "table" => {
                let kernel = TABLES
                    .iter()
                    .map(|t| t.name)
                    .chain(IGNORED_KERNEL_TABLES)
                    .find(|t| *t == name.as_str());
                if let Some(kernel) = kernel {
                    if !is_ordinary_table_sql(sql.as_deref()) {
                        return Err(KanbanError::InvalidInput(format!(
                            "board archive table {name} is not an ordinary table"
                        )));
                    }
                    found.push(kernel);
                    has_meta |= kernel == "kanban_meta";
                } else if name == "sqlite_sequence" {
                    has_sequence = true;
                } else if !name.starts_with("sqlite_stat") {
                    return Err(KanbanError::InvalidInput(format!(
                        "board archive database has unknown table {name:?}"
                    )));
                }
            }
            // Indexes and triggers are inert here: the connection is
            // read-only and query-only, and the copy only reads rows.
            "index" | "trigger" => {}
            other => {
                return Err(KanbanError::InvalidInput(format!(
                    "board archive database has unexpected {other} {name:?}"
                )));
            }
        }
    }
    for table in TABLES {
        if !found.contains(&table.name) {
            return Err(KanbanError::InvalidInput(format!(
                "board archive database has no {} table",
                table.name
            )));
        }
    }

    if has_meta {
        let stamped: Option<Value> = conn
            .query_row(
                "SELECT value FROM kanban_meta WHERE key = 'schema_version'",
                [],
                |row| row.get(0),
            )
            .optional()?;
        if let Some(stamped) = stamped {
            let version = match &stamped {
                Value::Integer(v) => Some(*v),
                Value::Text(s) => s.trim().parse::<i64>().ok(),
                _ => None,
            };
            match version {
                Some(v) if v > SCHEMA_VERSION => {
                    return Err(KanbanError::UnsupportedSchemaVersion { found: v });
                }
                Some(v) if v >= 1 => {}
                _ => {
                    return Err(KanbanError::InvalidInput(format!(
                        "board archive has unknown schema version {stamped:?}"
                    )));
                }
            }
        }
    }

    let mut present = Vec::with_capacity(TABLES.len());
    let mut warnings = Vec::new();
    for table in TABLES {
        let columns: Vec<(String, i64)> = {
            let mut stmt = conn.prepare("SELECT name, hidden FROM pragma_table_xinfo(?1)")?;
            let rows = stmt.query_map([table.name], |row| Ok((row.get(0)?, row.get(1)?)))?;
            rows.collect::<Result<_, _>>()?
        };
        if let Some((name, _)) = columns.iter().find(|(_, hidden)| *hidden != 0) {
            return Err(KanbanError::InvalidInput(format!(
                "board archive column {}.{name} is hidden or generated",
                table.name
            )));
        }
        let mut kept = Vec::new();
        for column in table.columns {
            if columns.iter().any(|(name, _)| name == column.name) {
                kept.push(column.name);
            } else if column.required {
                return Err(KanbanError::InvalidInput(format!(
                    "board archive table {} lacks required column {}",
                    table.name, column.name
                )));
            }
        }
        for (name, _) in &columns {
            if !table.columns.iter().any(|c| c.name == name) {
                warnings.push(format!(
                    "ignored unknown column {}.{name} in board archive",
                    table.name
                ));
            }
        }
        present.push(kept);
    }

    let mut sequences = Vec::new();
    if has_sequence {
        for table in TABLES.iter().filter(|t| t.autoincrement) {
            let seq: Option<Value> = conn
                .query_row(
                    "SELECT seq FROM sqlite_sequence WHERE name = ?1",
                    [table.name],
                    |row| row.get(0),
                )
                .optional()?;
            match seq {
                None | Some(Value::Null) => {}
                Some(Value::Integer(seq)) if seq >= 0 => sequences.push((table.name, seq)),
                Some(other) => {
                    return Err(KanbanError::InvalidInput(format!(
                        "board archive sqlite_sequence for {} is invalid: {other:?}",
                        table.name
                    )));
                }
            }
        }
    }

    Ok(Inspected {
        present,
        sequences,
        warnings,
    })
}

/// `CREATE TABLE ...` (not virtual) as recorded in `sqlite_master`.
fn is_ordinary_table_sql(sql: Option<&str>) -> bool {
    let Some(sql) = sql else { return false };
    let words: Vec<String> = sql
        .split_whitespace()
        .take(2)
        .map(str::to_ascii_uppercase)
        .collect();
    words.len() == 2 && words[0] == "CREATE" && words[1] == "TABLE"
}

/// `"a", "b", ...` from kernel-owned identifier constants.
fn quoted_list(columns: &[&'static str]) -> String {
    columns
        .iter()
        .map(|c| format!("\"{c}\""))
        .collect::<Vec<_>>()
        .join(", ")
}

fn read_rows(
    conn: &Connection,
    table: &'static str,
    columns: &[&'static str],
) -> KanbanResult<Vec<Vec<Value>>> {
    let sql = format!("SELECT {} FROM \"{table}\"", quoted_list(columns));
    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt.query_map([], |row| {
        (0..columns.len())
            .map(|i| row.get::<_, Value>(i))
            .collect::<Result<Vec<_>, _>>()
    })?;
    Ok(rows.collect::<Result<_, _>>()?)
}

fn ensure_target_empty(tx: &Transaction<'_>) -> KanbanResult<()> {
    for table in TARGET_EMPTY_TABLES {
        let used: bool = tx.query_row(
            &format!("SELECT EXISTS (SELECT 1 FROM \"{table}\")"),
            [],
            |row| row.get(0),
        )?;
        if used {
            return Err(KanbanError::InvalidInput(format!(
                "import target board is not empty: {table} has rows"
            )));
        }
    }
    Ok(())
}

fn insert_rows(
    tx: &Transaction<'_>,
    table: &'static str,
    columns: &[&'static str],
    rows: &[Vec<Value>],
) -> KanbanResult<()> {
    let placeholders = (1..=columns.len())
        .map(|i| format!("?{i}"))
        .collect::<Vec<_>>()
        .join(", ");
    let sql = format!(
        "INSERT INTO \"{table}\" ({}) VALUES ({placeholders})",
        quoted_list(columns)
    );
    let mut stmt = tx.prepare(&sql)?;
    for row in rows {
        stmt.execute(params_from_iter(row.iter()))?;
    }
    Ok(())
}

/// Keep the archive's AUTOINCREMENT high-water mark (it may exceed the
/// largest surviving id when rows were deleted on the source board).
fn restore_sequence(tx: &Transaction<'_>, table: &'static str, seq: i64) -> KanbanResult<()> {
    let updated = tx.execute(
        "UPDATE sqlite_sequence SET seq = MAX(seq, ?2) WHERE name = ?1",
        rusqlite::params![table, seq],
    )?;
    if updated == 0 {
        tx.execute(
            "INSERT INTO sqlite_sequence (name, seq) VALUES (?1, ?2)",
            rusqlite::params![table, seq],
        )?;
    }
    Ok(())
}

/// Reject copied rows the kernel could not read or that dangle.
fn validate_imported(tx: &Transaction<'_>) -> KanbanResult<()> {
    for table in TABLES {
        for column in table.columns {
            let wrong: i64 = tx.query_row(
                &format!(
                    "SELECT COUNT(*) FROM \"{}\" WHERE typeof(\"{}\") NOT IN ('null', ?1)",
                    table.name, column.name
                ),
                [column.kind.sqlite_type()],
                |row| row.get(0),
            )?;
            if wrong > 0 {
                return Err(KanbanError::InvalidInput(format!(
                    "board archive column {}.{} holds {wrong} value(s) that are not {}",
                    table.name,
                    column.name,
                    column.kind.sqlite_type()
                )));
            }
        }
    }

    let statuses: Vec<String> = {
        let mut stmt = tx.prepare("SELECT DISTINCT status FROM tasks")?;
        let rows = stmt.query_map([], |row| row.get(0))?;
        rows.collect::<Result<_, _>>()?
    };
    if let Some(bad) = statuses
        .into_iter()
        .find(|s| TaskStatus::from_db_str(s).is_none())
    {
        return Err(KanbanError::InvalidStatus(bad));
    }
    let kinds: Vec<String> = {
        let mut stmt = tx.prepare("SELECT DISTINCT workspace_kind FROM tasks")?;
        let rows = stmt.query_map([], |row| row.get(0))?;
        rows.collect::<Result<_, _>>()?
    };
    if let Some(bad) = kinds
        .into_iter()
        .find(|k| !WORKSPACE_KINDS.contains(&k.as_str()))
    {
        return Err(KanbanError::InvalidInput(format!(
            "board archive task has unknown workspace kind {bad:?}"
        )));
    }

    let dangling_link: Option<(String, String)> = tx
        .query_row(
            "SELECT l.parent_id, l.child_id FROM task_links l \
             WHERE NOT EXISTS (SELECT 1 FROM tasks t WHERE t.id = l.parent_id) \
                OR NOT EXISTS (SELECT 1 FROM tasks t WHERE t.id = l.child_id) LIMIT 1",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .optional()?;
    if let Some((parent, child)) = dangling_link {
        return Err(KanbanError::InvalidInput(format!(
            "board archive link {parent} -> {child} references a missing task"
        )));
    }
    for table in TABLES.iter().filter(|t| t.autoincrement) {
        let missing: Option<String> = tx
            .query_row(
                &format!(
                    "SELECT x.task_id FROM \"{}\" x \
                     WHERE NOT EXISTS (SELECT 1 FROM tasks t WHERE t.id = x.task_id) LIMIT 1",
                    table.name
                ),
                [],
                |row| row.get(0),
            )
            .optional()?;
        if let Some(task_id) = missing {
            return Err(KanbanError::InvalidInput(format!(
                "board archive {} row references missing task {task_id}",
                table.name
            )));
        }
    }
    let dangling_run: Option<(i64, i64)> = tx
        .query_row(
            "SELECT e.id, e.run_id FROM task_events e WHERE e.run_id IS NOT NULL \
               AND NOT EXISTS (SELECT 1 FROM task_runs r \
                               WHERE r.id = e.run_id AND r.task_id = e.task_id) LIMIT 1",
            [],
            |row| Ok((row.get(0)?, row.get(1)?)),
        )
        .optional()?;
    if let Some((event, run)) = dangling_run {
        return Err(KanbanError::InvalidInput(format!(
            "board archive event {event} references run {run}, which is not a run of its task"
        )));
    }
    Ok(())
}

fn table_counts(conn: &Connection) -> KanbanResult<BTreeMap<String, i64>> {
    let mut counts = BTreeMap::new();
    for table in TABLES {
        let n: i64 = conn.query_row(
            &format!("SELECT COUNT(*) FROM \"{}\"", table.name),
            [],
            |row| row.get(0),
        )?;
        counts.insert(table.name.to_string(), n);
    }
    Ok(counts)
}

/// Whether the shipped artifact for one attachment row is usable:
/// `Ok(Ok(()))` when `root/<task_id>/<filename>` is a regular file
/// reached through real directories, `Ok(Err(reason))` when the row
/// must be dropped, `Err` on an unexpected filesystem failure.
fn staged_artifact(
    root: &Path,
    task_id: &str,
    filename: &str,
) -> KanbanResult<Result<(), &'static str>> {
    if !is_plain_component(task_id) || !is_plain_component(filename) {
        return Ok(Err("unsafe attachment path"));
    }
    let task_dir = root.join(task_id);
    let file = task_dir.join(filename);
    for dir in [root, task_dir.as_path()] {
        match std::fs::symlink_metadata(dir) {
            Ok(meta) if meta.is_dir() => {}
            Ok(_) => return Ok(Err("attachment directory is not a real directory")),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Ok(Err("file missing from archive"));
            }
            Err(e) => return Err(e.into()),
        }
    }
    match std::fs::symlink_metadata(&file) {
        Ok(meta) if meta.is_file() => Ok(Ok(())),
        Ok(_) => Ok(Err("not a regular file in archive")),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Err("file missing from archive")),
        Err(e) => Err(e.into()),
    }
}

/// A single ordinary path component on every platform.
fn is_plain_component(name: &str) -> bool {
    if name.is_empty() || name.contains(['/', '\\', '\0']) {
        return false;
    }
    let mut parts = Path::new(name).components();
    matches!(
        (parts.next(), parts.next()),
        (Some(Component::Normal(part)), None) if part == name
    )
}

fn path_text(path: &Path) -> KanbanResult<&str> {
    path.to_str().ok_or_else(|| {
        KanbanError::InvalidInput(format!("path {} is not valid UTF-8", path.display()))
    })
}

/// Create `path` exclusively (never following or replacing an
/// existing entry), owner-only on unix. SQLite's `VACUUM INTO`
/// accepts an existing empty file as its target.
fn claim_private_file(path: &Path) -> KanbanResult<()> {
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.mode(0o600);
    }
    match options.open(path) {
        Ok(_) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Err(KanbanError::InvalidInput(
            format!("snapshot output {} already exists", path.display()),
        )),
        Err(e) => Err(e.into()),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::path::Path;

    use rusqlite::{Connection, OptionalExtension};

    use super::{import_board_rows, snapshot_board};
    use crate::KanbanDb;
    use crate::error::KanbanError;
    use crate::types::{CreateTask, StoreAttachment, TaskStatus};

    const T0: i64 = 1_700_000_000;
    const SNAP_AT: i64 = T0 + 500;
    const IMPORT_AT: i64 = T0 + 900;

    fn spec(title: &str, kind: &str, path: Option<&str>, parents: &[&str]) -> CreateTask {
        CreateTask {
            title: title.to_string(),
            workspace_kind: Some(kind.to_string()),
            workspace_path: path.map(str::to_string),
            parents: parents.iter().map(|p| p.to_string()).collect(),
            ..Default::default()
        }
    }

    fn count(conn: &Connection, sql: &str) -> i64 {
        conn.query_row(sql, [], |row| row.get(0)).unwrap()
    }

    fn table_counts(conn: &Connection) -> BTreeMap<String, i64> {
        [
            "tasks",
            "task_links",
            "task_comments",
            "task_events",
            "task_runs",
            "task_attachments",
        ]
        .iter()
        .map(|t| {
            (
                t.to_string(),
                count(conn, &format!("SELECT COUNT(*) FROM {t}")),
            )
        })
        .collect()
    }

    fn target_is_empty(db: &KanbanDb) -> bool {
        db.with_connection(|conn| {
            Ok(table_counts(conn).values().all(|n| *n == 0)
                && count(conn, "SELECT COUNT(*) FROM kanban_notify_subs") == 0)
        })
        .unwrap()
    }

    struct Source {
        running: String,
        pending: String,
        done: String,
        todo: String,
        running_run: i64,
    }

    /// A source board whose every write stays in the WAL: a running
    /// claimed task (foreign worktree), a ready task with a pending
    /// claim (foreign dir), a done task with a released run and three
    /// attachments, a todo dir task, a comment, and a notify sub.
    fn build_source(db: &KanbanDb) -> Source {
        db.with_connection(|conn| {
            conn.execute_batch("PRAGMA wal_autocheckpoint=0;")?;
            Ok(())
        })
        .unwrap();
        let mut wt = spec("run me", "worktree", Some("/home/elsewhere/wt/a"), &[]);
        wt.branch_name = Some("feat/elsewhere".into());
        wt.session_id = Some("sess-foreign".into());
        let running = db.create_task(&wt, T0).unwrap().id;
        let claim = db
            .claim_task(&running, Some("otherhost:7:n"), 600, None, T0 + 1)
            .unwrap()
            .expect("claim wins");
        let pending = db
            .create_task(&spec("pending", "dir", Some("/srv/foreign/dir"), &[]), T0)
            .unwrap()
            .id;
        let done = db
            .create_task(
                &spec("done", "scratch", Some("/tmp/foreign-scratch"), &[]),
                T0,
            )
            .unwrap()
            .id;
        let todo = db
            .create_task(
                &spec("todo", "dir", Some("/srv/foreign/child"), &[&pending]),
                T0,
            )
            .unwrap()
            .id;
        db.add_comment(&running, "alice", "looks good", T0 + 2)
            .unwrap();
        for name in ["present.txt", "missing.txt", "linked.txt"] {
            let stored = format!("/home/elsewhere/.hermes/kanban/attachments/{done}/{name}");
            db.store_attachment(
                &done,
                &StoreAttachment {
                    filename: name,
                    stored_path: &stored,
                    content_type: Some("text/plain"),
                    size: 5,
                    uploaded_by: Some("alice"),
                },
                T0 + 3,
            )
            .unwrap();
        }
        db.with_connection(|conn| {
            conn.execute(
                "UPDATE tasks SET claim_lock = 'otherhost:9:p', claim_expires = ?1, \
                 worker_pid = 4242, last_failure_error = 'boom', consecutive_failures = 2, \
                 project_id = 'proj-x' WHERE id = ?2",
                rusqlite::params![T0 + 10_000, pending],
            )?;
            conn.execute(
                "UPDATE tasks SET status = 'done', completed_at = ?1 WHERE id = ?2",
                rusqlite::params![T0 + 4, done],
            )?;
            conn.execute(
                "UPDATE tasks SET worker_pid = 5151, worker_started_at = ?1, \
                 last_heartbeat_at = ?1 WHERE id = ?2",
                rusqlite::params![T0 + 5, running],
            )?;
            conn.execute(
                "UPDATE task_runs SET worker_pid = 5151, worker_started_at = ?1, \
                 last_heartbeat_at = ?1 WHERE id = ?2",
                rusqlite::params![T0 + 5, claim.run_id],
            )?;
            conn.execute(
                "INSERT INTO task_runs (task_id, status, claim_lock, claim_expires, worker_pid, \
                 started_at, ended_at, outcome) \
                 VALUES (?1, 'released', 'otherhost:3:q', ?2, 77, ?3, ?4, 'released')",
                rusqlite::params![done, T0 + 100, T0, T0 + 1],
            )?;
            conn.execute(
                "INSERT INTO kanban_notify_subs (task_id, platform, chat_id, created_at) \
                 VALUES (?1, 'telegram', 'chat-1', ?2)",
                rusqlite::params![running, T0],
            )?;
            Ok(())
        })
        .unwrap();
        Source {
            running,
            pending,
            done,
            todo,
            running_run: claim.run_id,
        }
    }

    fn snapshot(dir: &Path) -> (KanbanDb, Source, std::path::PathBuf, BTreeMap<String, i64>) {
        let src_path = dir.join("src").join("kanban.db");
        let src = KanbanDb::open(&src_path).unwrap();
        let source = build_source(&src);
        let expected = src.with_connection(|conn| Ok(table_counts(conn))).unwrap();

        // A naive copy of the main file without its WAL misses the
        // committed rows: the reason snapshots go through VACUUM INTO.
        let naive = dir.join("naive.db");
        std::fs::copy(&src_path, &naive).unwrap();
        let naive_tasks = Connection::open(&naive)
            .and_then(|c| c.query_row("SELECT COUNT(*) FROM tasks", [], |r| r.get::<_, i64>(0)));
        assert_ne!(naive_tasks.ok(), Some(expected["tasks"]));

        let out = dir.join("stage").join("snapshot.db");
        std::fs::create_dir_all(out.parent().unwrap()).unwrap();
        let counts = snapshot_board(&src, &out, SNAP_AT).unwrap();
        assert_eq!(counts, expected);
        (src, source, out, counts)
    }

    #[test]
    fn board_transfer_relocates_and_scrubs() {
        let dir = tempfile::TempDir::new().unwrap();
        let (src, s, snap, counts) = snapshot(dir.path());
        assert_eq!(counts["tasks"], 4);
        assert_eq!(counts["task_links"], 1);
        assert_eq!(counts["task_comments"], 1);
        assert_eq!(counts["task_runs"], 2);
        assert_eq!(counts["task_attachments"], 3);

        // Snapshot refuses to overwrite an existing file.
        assert!(matches!(
            snapshot_board(&src, &snap, SNAP_AT),
            Err(KanbanError::InvalidInput(_))
        ));

        // --- The snapshot is scrubbed; the live board is untouched.
        {
            let conn = Connection::open(&snap).unwrap();
            assert_eq!(
                count(
                    &conn,
                    "SELECT COUNT(*) FROM tasks WHERE claim_lock IS NOT NULL \
                     OR claim_expires IS NOT NULL OR worker_pid IS NOT NULL \
                     OR worker_started_at IS NOT NULL OR current_run_id IS NOT NULL \
                     OR last_heartbeat_at IS NOT NULL OR session_id IS NOT NULL \
                     OR project_id IS NOT NULL OR last_failure_error IS NOT NULL \
                     OR consecutive_failures != 0"
                ),
                0
            );
            assert_eq!(
                count(&conn, "SELECT COUNT(*) FROM tasks WHERE status = 'running'"),
                0
            );
            let status: String = conn
                .query_row(
                    "SELECT status FROM tasks WHERE id = ?1",
                    [&s.running],
                    |r| r.get(0),
                )
                .unwrap();
            assert_eq!(status, "ready");
            assert_eq!(
                count(
                    &conn,
                    "SELECT COUNT(*) FROM task_runs WHERE status = 'running' \
                     OR claim_lock IS NOT NULL OR claim_expires IS NOT NULL \
                     OR worker_pid IS NOT NULL OR worker_started_at IS NOT NULL \
                     OR last_heartbeat_at IS NOT NULL"
                ),
                0
            );
            let (status, outcome, ended): (String, Option<String>, Option<i64>) = conn
                .query_row(
                    "SELECT status, outcome, ended_at FROM task_runs WHERE id = ?1",
                    [s.running_run],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
                )
                .unwrap();
            assert_eq!(status, "released");
            assert_eq!(outcome.as_deref(), Some("reclaimed"));
            assert_eq!(ended, Some(SNAP_AT));
            // The pre-existing released run keeps its own outcome.
            let outcome: Option<String> = conn
                .query_row(
                    "SELECT outcome FROM task_runs WHERE task_id = ?1",
                    [&s.done],
                    |r| r.get(0),
                )
                .unwrap();
            assert_eq!(outcome.as_deref(), Some("released"));
            assert_eq!(count(&conn, "SELECT COUNT(*) FROM kanban_notify_subs"), 0);
        }
        let live = src.get_task(&s.running).unwrap().unwrap();
        assert_eq!(live.status, TaskStatus::Running);
        assert!(live.claim_lock.is_some());

        // --- Malformed inputs are refused and leave the target empty.
        let target_path = dir.path().join("target").join("kanban.db");
        let target = KanbanDb::open(&target_path).unwrap();
        let staged = dir.path().join("staged");
        let final_dir = dir.path().join("boards").join("imported");
        let att_dir = staged.join("attachments").join(&s.done);
        std::fs::create_dir_all(&att_dir).unwrap();
        std::fs::write(att_dir.join("present.txt"), b"hello").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(att_dir.join("present.txt"), att_dir.join("linked.txt"))
            .unwrap();

        let foreign = dir.path().join("foreign.db");
        std::fs::copy(&snap, &foreign).unwrap();
        Connection::open(&foreign)
            .unwrap()
            .execute_batch("CREATE TABLE evil (x TEXT); INSERT INTO evil VALUES ('x');")
            .unwrap();
        let err = import_board_rows(
            &foreign, &target, &final_dir, &staged, "imported", IMPORT_AT,
        )
        .unwrap_err();
        assert!(
            matches!(err, KanbanError::InvalidInput(ref m) if m.contains("evil")),
            "{err}"
        );
        assert!(target_is_empty(&target));

        let newer = dir.path().join("newer.db");
        std::fs::copy(&snap, &newer).unwrap();
        Connection::open(&newer)
            .unwrap()
            .execute(
                "UPDATE kanban_meta SET value = '99' WHERE key = 'schema_version'",
                [],
            )
            .unwrap();
        let err = import_board_rows(&newer, &target, &final_dir, &staged, "imported", IMPORT_AT)
            .unwrap_err();
        assert!(
            matches!(err, KanbanError::UnsupportedSchemaVersion { found: 99 }),
            "{err}"
        );
        assert!(target_is_empty(&target));

        let viewed = dir.path().join("viewed.db");
        std::fs::copy(&snap, &viewed).unwrap();
        Connection::open(&viewed)
            .unwrap()
            .execute_batch(
                "ALTER TABLE task_links RENAME TO old_links; \
                 CREATE VIEW task_links AS SELECT * FROM old_links;",
            )
            .unwrap();
        assert!(
            import_board_rows(&viewed, &target, &final_dir, &staged, "imported", IMPORT_AT)
                .is_err()
        );
        assert!(target_is_empty(&target));

        // --- A valid import: ids kept, leases gone, paths relocated.
        let rows =
            import_board_rows(&snap, &target, &final_dir, &staged, "imported", IMPORT_AT).unwrap();
        assert_eq!(rows.counts, counts);
        assert_eq!(rows.restored, 1);
        assert_eq!(rows.parked, 3);
        let dropped: Vec<&String> = rows
            .warnings
            .iter()
            .filter(|w| w.contains("dropped"))
            .collect();
        #[cfg(unix)]
        assert_eq!(dropped.len(), 2, "{:?}", rows.warnings);
        assert!(dropped.iter().any(|w| w.contains("missing.txt")));
        assert_eq!(
            rows.warnings
                .iter()
                .filter(|w| w.contains("parked"))
                .count(),
            3
        );

        for (id, status) in [
            (&s.running, TaskStatus::Triage),
            (&s.pending, TaskStatus::Triage),
            (&s.todo, TaskStatus::Triage),
            (&s.done, TaskStatus::Done),
        ] {
            let task = target.get_task(id).unwrap().expect("task imported");
            assert_eq!(task.status, status, "{id}");
            assert!(task.claim_lock.is_none() && task.claim_expires.is_none());
            assert!(task.worker_pid.is_none() && task.current_run_id.is_none());
            assert!(task.session_id.is_none() && task.project_id.is_none());
            assert!(task.workspace_path.is_none() && task.branch_name.is_none());
            assert_eq!(task.consecutive_failures, 0);
            let imported: Vec<_> = target
                .list_events(id)
                .unwrap()
                .into_iter()
                .filter(|e| e.kind == "imported")
                .collect();
            assert_eq!(imported.len(), 1, "{id}");
            let parked = status == TaskStatus::Triage;
            let payload: serde_json::Value =
                serde_json::from_str(imported[0].payload.as_deref().unwrap()).unwrap();
            assert_eq!(
                payload,
                serde_json::json!({"board": "imported", "parked": parked})
            );
        }
        assert_eq!(target.parent_ids(&s.todo).unwrap(), vec![s.pending.clone()]);
        let runs = target.list_runs(&s.running).unwrap();
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].id, s.running_run);
        assert!(runs[0].claim_lock.is_none());
        assert_eq!(runs[0].status, "released");

        let atts = target.list_attachments(&s.done).unwrap();
        assert_eq!(atts.len(), 1);
        assert_eq!(atts[0].filename, "present.txt");
        let expected_path = final_dir
            .join("attachments")
            .join(&s.done)
            .join("present.txt");
        assert_eq!(Path::new(&atts[0].stored_path), expected_path);

        target
            .with_connection(|conn| {
                assert_eq!(count(conn, "SELECT COUNT(*) FROM kanban_notify_subs"), 0);
                let seq: Option<i64> = conn
                    .query_row(
                        "SELECT seq FROM sqlite_sequence WHERE name = 'task_runs'",
                        [],
                        |r| r.get(0),
                    )
                    .optional()?;
                assert!(seq.unwrap_or(0) >= s.running_run);
                Ok(())
            })
            .unwrap();

        // A second import into the now-populated board is refused.
        assert!(matches!(
            import_board_rows(&snap, &target, &final_dir, &staged, "again", IMPORT_AT),
            Err(KanbanError::InvalidInput(_))
        ));
    }

    #[test]
    fn board_transfer_accepts_python_shape_and_rejects_dangling_rows() {
        let dir = tempfile::TempDir::new().unwrap();
        let (_src, s, snap, counts) = snapshot(dir.path());
        let staged = dir.path().join("staged");
        std::fs::create_dir_all(&staged).unwrap();
        let final_dir = dir.path().join("final");

        // Dangling comment: rows are inserted then the check fails, so
        // the single transaction must roll every row back.
        let dangling = dir.path().join("dangling.db");
        std::fs::copy(&snap, &dangling).unwrap();
        Connection::open(&dangling)
            .unwrap()
            .execute(
                "INSERT INTO task_comments (task_id, author, body, created_at) \
                 VALUES ('t_ghost', 'bob', 'orphan', 1)",
                [],
            )
            .unwrap();
        let target = KanbanDb::open(&dir.path().join("t1").join("kanban.db")).unwrap();
        let err =
            import_board_rows(&dangling, &target, &final_dir, &staged, "b", IMPORT_AT).unwrap_err();
        assert!(
            matches!(err, KanbanError::InvalidInput(ref m) if m.contains("t_ghost")),
            "{err}"
        );
        assert!(target_is_empty(&target));

        // Python-shaped archive: no kanban_meta, no Rust-only PR
        // columns, no attachment size column. Defaults fill in.
        let python = dir.path().join("python.db");
        std::fs::copy(&snap, &python).unwrap();
        Connection::open(&python)
            .unwrap()
            .execute_batch(
                "DROP TABLE kanban_meta; \
                 ALTER TABLE tasks DROP COLUMN pr_url; \
                 ALTER TABLE tasks DROP COLUMN pr_expected_head_sha; \
                 ALTER TABLE task_attachments DROP COLUMN size;",
            )
            .unwrap();
        let target = KanbanDb::open(&dir.path().join("t2").join("kanban.db")).unwrap();
        let rows =
            import_board_rows(&python, &target, &final_dir, &staged, "py", IMPORT_AT).unwrap();
        assert_eq!(rows.counts, counts);
        assert_eq!(rows.restored, 0);
        let task = target.get_task(&s.done).unwrap().unwrap();
        assert!(task.pr_url.is_none());
        assert!(target.list_attachments(&s.done).unwrap().is_empty());
    }
}
