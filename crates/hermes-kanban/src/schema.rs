//! Hand-rolled schema and idempotent migrations for `kanban.db`.
//!
//! The DDL follows the Python `SCHEMA_SQL` (`kanban_db.py`) for the
//! tables this kernel owns — `tasks`, `task_links`, `task_comments`,
//! `task_events`, `task_runs`, `kanban_notify_subs` — plus
//! `kanban_meta` for the schema version and the two Rust PR-link
//! columns. `task_attachments` landed with schema v2 (the
//! `kanban_attach*` tools); `kanban_notify_subs` joins the same
//! idempotent base DDL, so an older database gains it on next open
//! without a version-gated rebuild.
//!
//! Migration is declarative and re-runnable (the `hermes-store`
//! precedent): `CREATE TABLE/INDEX IF NOT EXISTS`, then column
//! reconciliation (`PRAGMA table_info` + guarded `ALTER TABLE ADD
//! COLUMN`) so a database created by an older build gains new columns
//! without a table rebuild. The version stamp only ever moves forward
//! to [`SCHEMA_VERSION`]; a newer found version is refused.

use rusqlite::Transaction;

use crate::error::{KanbanError, KanbanResult};

/// Current schema version stamped in `kanban_meta`.
pub const SCHEMA_VERSION: i64 = 2;

/// Base DDL, applied idempotently on every open.
const BASE_DDL: &str = "\
CREATE TABLE IF NOT EXISTS kanban_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS tasks (
    id                   TEXT PRIMARY KEY,
    title                TEXT NOT NULL,
    body                 TEXT,
    assignee             TEXT,
    status               TEXT NOT NULL,
    priority             INTEGER DEFAULT 0,
    created_by           TEXT,
    created_at           INTEGER NOT NULL,
    started_at           INTEGER,
    completed_at         INTEGER,
    workspace_kind       TEXT NOT NULL DEFAULT 'scratch',
    workspace_path       TEXT,
    branch_name          TEXT,
    project_id           TEXT,
    claim_lock           TEXT,
    claim_expires        INTEGER,
    tenant               TEXT,
    result               TEXT,
    idempotency_key      TEXT,
    consecutive_failures INTEGER NOT NULL DEFAULT 0,
    worker_pid           INTEGER,
    worker_started_at    INTEGER,
    last_failure_error   TEXT,
    max_runtime_seconds  INTEGER,
    last_heartbeat_at    INTEGER,
    current_run_id       INTEGER,
    workflow_template_id TEXT,
    current_step_key     TEXT,
    skills               TEXT,
    model_override       TEXT,
    provider_override    TEXT,
    reasoning_effort     TEXT,
    max_retries          INTEGER,
    goal_mode            INTEGER NOT NULL DEFAULT 0,
    goal_max_turns       INTEGER,
    session_id           TEXT,
    block_kind           TEXT,
    block_recurrences    INTEGER NOT NULL DEFAULT 0,
    completion_contract  TEXT,
    scheduled_until      INTEGER,
    pr_url               TEXT,
    pr_expected_head_sha TEXT
);
CREATE TABLE IF NOT EXISTS task_links (
    parent_id  TEXT NOT NULL,
    child_id   TEXT NOT NULL,
    PRIMARY KEY (parent_id, child_id)
);
CREATE TABLE IF NOT EXISTS task_comments (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id    TEXT NOT NULL,
    author     TEXT NOT NULL,
    body       TEXT NOT NULL,
    created_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS task_events (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id    TEXT NOT NULL,
    run_id     INTEGER,
    kind       TEXT NOT NULL,
    payload    TEXT,
    created_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS task_runs (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id             TEXT NOT NULL,
    profile             TEXT,
    step_key            TEXT,
    status              TEXT NOT NULL,
    claim_lock          TEXT,
    claim_expires       INTEGER,
    worker_pid          INTEGER,
    worker_started_at   INTEGER,
    max_runtime_seconds INTEGER,
    last_heartbeat_at   INTEGER,
    started_at          INTEGER NOT NULL,
    ended_at            INTEGER,
    outcome             TEXT,
    summary             TEXT,
    metadata            TEXT,
    error               TEXT
);
CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks(status);
CREATE INDEX IF NOT EXISTS idx_links_child  ON task_links(child_id);
CREATE INDEX IF NOT EXISTS idx_links_parent ON task_links(parent_id);
CREATE INDEX IF NOT EXISTS idx_comments_task ON task_comments(task_id, created_at);
CREATE INDEX IF NOT EXISTS idx_events_task  ON task_events(task_id, created_at);
CREATE INDEX IF NOT EXISTS idx_runs_task    ON task_runs(task_id, started_at);
CREATE INDEX IF NOT EXISTS idx_runs_status  ON task_runs(status);
CREATE TABLE IF NOT EXISTS task_attachments (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id      TEXT NOT NULL,
    filename     TEXT NOT NULL,
    stored_path  TEXT NOT NULL,
    content_type TEXT,
    size         INTEGER NOT NULL DEFAULT 0,
    uploaded_by  TEXT,
    created_at   INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_attachments_task ON task_attachments(task_id, created_at);
CREATE TABLE IF NOT EXISTS kanban_notify_subs (
    task_id            TEXT NOT NULL,
    platform           TEXT NOT NULL,
    chat_id            TEXT NOT NULL,
    thread_id          TEXT NOT NULL DEFAULT '',
    user_id            TEXT,
    user_id_alt        TEXT,
    chat_type          TEXT,
    notifier_profile   TEXT,
    delivery_mode      TEXT NOT NULL DEFAULT 'notify',
    delivery_metadata  TEXT,
    created_at         INTEGER NOT NULL,
    last_event_id      INTEGER NOT NULL DEFAULT 0,
    last_ping_event_id INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (task_id, platform, chat_id, thread_id)
);
CREATE INDEX IF NOT EXISTS idx_notify_task ON kanban_notify_subs(task_id);
";

/// `(column, ADD COLUMN ddl)` pairs reconciliation can add to a
/// pre-existing `tasks` table. Every column in [`BASE_DDL`] is listed
/// so an old minimal table converges to the current shape.
const TASK_COLUMN_ADDS: &[(&str, &str)] = &[
    ("body", "ALTER TABLE tasks ADD COLUMN body TEXT"),
    ("assignee", "ALTER TABLE tasks ADD COLUMN assignee TEXT"),
    (
        "priority",
        "ALTER TABLE tasks ADD COLUMN priority INTEGER DEFAULT 0",
    ),
    ("created_by", "ALTER TABLE tasks ADD COLUMN created_by TEXT"),
    (
        "started_at",
        "ALTER TABLE tasks ADD COLUMN started_at INTEGER",
    ),
    (
        "completed_at",
        "ALTER TABLE tasks ADD COLUMN completed_at INTEGER",
    ),
    (
        "workspace_kind",
        "ALTER TABLE tasks ADD COLUMN workspace_kind TEXT NOT NULL DEFAULT 'scratch'",
    ),
    (
        "workspace_path",
        "ALTER TABLE tasks ADD COLUMN workspace_path TEXT",
    ),
    (
        "branch_name",
        "ALTER TABLE tasks ADD COLUMN branch_name TEXT",
    ),
    ("project_id", "ALTER TABLE tasks ADD COLUMN project_id TEXT"),
    ("claim_lock", "ALTER TABLE tasks ADD COLUMN claim_lock TEXT"),
    (
        "claim_expires",
        "ALTER TABLE tasks ADD COLUMN claim_expires INTEGER",
    ),
    ("tenant", "ALTER TABLE tasks ADD COLUMN tenant TEXT"),
    ("result", "ALTER TABLE tasks ADD COLUMN result TEXT"),
    (
        "idempotency_key",
        "ALTER TABLE tasks ADD COLUMN idempotency_key TEXT",
    ),
    (
        "consecutive_failures",
        "ALTER TABLE tasks ADD COLUMN consecutive_failures INTEGER NOT NULL DEFAULT 0",
    ),
    (
        "worker_pid",
        "ALTER TABLE tasks ADD COLUMN worker_pid INTEGER",
    ),
    (
        "worker_started_at",
        "ALTER TABLE tasks ADD COLUMN worker_started_at INTEGER",
    ),
    (
        "last_failure_error",
        "ALTER TABLE tasks ADD COLUMN last_failure_error TEXT",
    ),
    (
        "max_runtime_seconds",
        "ALTER TABLE tasks ADD COLUMN max_runtime_seconds INTEGER",
    ),
    (
        "last_heartbeat_at",
        "ALTER TABLE tasks ADD COLUMN last_heartbeat_at INTEGER",
    ),
    (
        "current_run_id",
        "ALTER TABLE tasks ADD COLUMN current_run_id INTEGER",
    ),
    (
        "workflow_template_id",
        "ALTER TABLE tasks ADD COLUMN workflow_template_id TEXT",
    ),
    (
        "current_step_key",
        "ALTER TABLE tasks ADD COLUMN current_step_key TEXT",
    ),
    ("skills", "ALTER TABLE tasks ADD COLUMN skills TEXT"),
    (
        "model_override",
        "ALTER TABLE tasks ADD COLUMN model_override TEXT",
    ),
    (
        "provider_override",
        "ALTER TABLE tasks ADD COLUMN provider_override TEXT",
    ),
    (
        "reasoning_effort",
        "ALTER TABLE tasks ADD COLUMN reasoning_effort TEXT",
    ),
    (
        "max_retries",
        "ALTER TABLE tasks ADD COLUMN max_retries INTEGER",
    ),
    (
        "goal_mode",
        "ALTER TABLE tasks ADD COLUMN goal_mode INTEGER NOT NULL DEFAULT 0",
    ),
    (
        "goal_max_turns",
        "ALTER TABLE tasks ADD COLUMN goal_max_turns INTEGER",
    ),
    ("session_id", "ALTER TABLE tasks ADD COLUMN session_id TEXT"),
    ("block_kind", "ALTER TABLE tasks ADD COLUMN block_kind TEXT"),
    (
        "block_recurrences",
        "ALTER TABLE tasks ADD COLUMN block_recurrences INTEGER NOT NULL DEFAULT 0",
    ),
    (
        "completion_contract",
        "ALTER TABLE tasks ADD COLUMN completion_contract TEXT",
    ),
    (
        "scheduled_until",
        "ALTER TABLE tasks ADD COLUMN scheduled_until INTEGER",
    ),
    ("pr_url", "ALTER TABLE tasks ADD COLUMN pr_url TEXT"),
    (
        "pr_expected_head_sha",
        "ALTER TABLE tasks ADD COLUMN pr_expected_head_sha TEXT",
    ),
];

/// Apply the schema inside `tx`: base DDL, column reconciliation, then
/// the version stamp. Idempotent — safe on a fresh file, on a current
/// database, and on an older minimal one.
pub fn migrate(tx: &Transaction<'_>) -> KanbanResult<()> {
    tx.execute_batch(BASE_DDL)?;

    // Column reconciliation: add any missing `tasks` columns.
    let mut stmt = tx.prepare("PRAGMA table_info(tasks)")?;
    let mut present: Vec<String> = Vec::new();
    let mut rows = stmt.query([])?;
    while let Some(row) = rows.next()? {
        present.push(row.get::<_, String>(1)?);
    }
    drop(rows);
    drop(stmt);
    for (name, ddl) in TASK_COLUMN_ADDS {
        if !present.iter().any(|c| c == name) {
            tx.execute(ddl, [])?;
        }
    }
    // Indexes over reconciled columns come after reconciliation.
    tx.execute_batch(
        "CREATE INDEX IF NOT EXISTS idx_tasks_idempotency ON tasks(idempotency_key);",
    )?;

    // Version stamp: insert on a fresh database, bump forward when
    // older, refuse when newer (never downgrade silently).
    let existing: Option<String> = tx
        .query_row(
            "SELECT value FROM kanban_meta WHERE key = 'schema_version'",
            [],
            |row| row.get(0),
        )
        .ok();
    match existing {
        None => {
            tx.execute(
                "INSERT INTO kanban_meta (key, value) VALUES ('schema_version', ?1)",
                [SCHEMA_VERSION.to_string()],
            )?;
        }
        Some(v) => {
            let found: i64 = v.trim().parse().unwrap_or(0);
            if found > SCHEMA_VERSION {
                return Err(KanbanError::UnsupportedSchemaVersion { found });
            }
            if found < SCHEMA_VERSION {
                tx.execute(
                    "UPDATE kanban_meta SET value = ?1 WHERE key = 'schema_version'",
                    [SCHEMA_VERSION.to_string()],
                )?;
            }
        }
    }
    Ok(())
}
