//! Declarative column reconciliation and table-shape heals, ported from
//! Python `_schema.py` (`_reconcile_columns`, `_heal_gateway_routing_pk`,
//! `_heal_session_model_usage_pk`, `_heal_reset_rows_carrying_a_delegate_marker`).
//!
//! Ordering contract (Python `_init_schema`): `SCHEMA_SQL` runs first
//! (whole-table `CREATE TABLE IF NOT EXISTS`, so only pre-existing tables
//! can be behind), then this module ADDs every missing declared column,
//! then the two PK rebuilds repair shapes `ADD COLUMN` cannot express,
//! and only then do the deferred indexes run — indexes referencing
//! reconciler-added columns must not be created before the columns exist.
//! The caller owns the surrounding `BEGIN IMMEDIATE` transaction and the
//! FK-off window the usage rebuild needs (Python toggles
//! `PRAGMA foreign_keys` outside any transaction; inside one the pragma
//! is a no-op, so the holder opens the window before `BEGIN`).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use rusqlite::{Connection, OptionalExtension};

use crate::StoreResult;
use crate::holder::is_busy_error;
use crate::schema::{SCHEMA_SQL, SESSION_MODEL_USAGE_HEAL_DDL, SESSION_MODEL_USAGE_INDEX_SQL};

/// Declared columns per table as `(column, ADD COLUMN type expression)`:
/// the reference parse of [`SCHEMA_SQL`] (Python `_parse_schema_columns`
/// executes the DDL in an in-memory database and reads
/// `PRAGMA table_info`; the on-disk JSON cache is a Python startup
/// optimization this port skips — the parse is computed once per process).
type DeclaredColumns = BTreeMap<String, Vec<(String, String)>>;

fn declared_columns() -> &'static DeclaredColumns {
    static DECLARED: OnceLock<DeclaredColumns> = OnceLock::new();
    DECLARED.get_or_init(|| {
        let reference = Connection::open_in_memory().expect("in-memory reference database");
        reference
            .execute_batch(SCHEMA_SQL)
            .expect("SCHEMA_SQL applies to an empty reference database");
        let mut tables = DeclaredColumns::new();
        let mut stmt = reference
            .prepare(
                "SELECT name FROM sqlite_master WHERE type = 'table' \
                 AND name NOT LIKE 'sqlite_%' ORDER BY name",
            )
            .expect("reference table list");
        let names: Vec<String> = stmt
            .query_map([], |row| row.get::<_, String>(0))
            .expect("reference rows")
            .collect::<Result<_, _>>()
            .expect("reference table names");
        drop(stmt);
        for table in names {
            let mut cols = Vec::new();
            let mut stmt = reference
                .prepare(&format!("PRAGMA table_info({})", quote_ident(&table)))
                .expect("reference pragma");
            let rows = stmt
                .query_map([], |row| {
                    Ok((
                        row.get::<_, String>(1)?,
                        row.get::<_, String>(2)?,
                        row.get::<_, i64>(3)?,
                        row.get::<_, Option<String>>(4)?,
                        row.get::<_, i64>(5)?,
                    ))
                })
                .expect("reference pragma rows");
            for row in rows {
                let (name, col_type, notnull, default, pk) = row.expect("reference column");
                // Reconstruct the type expression for ALTER TABLE ADD COLUMN
                // exactly as Python does: declared type, NOT NULL when the
                // column is NOT NULL but not part of the PK, DEFAULT verbatim.
                let mut parts: Vec<String> = Vec::new();
                if !col_type.is_empty() {
                    parts.push(col_type);
                }
                if notnull != 0 && pk == 0 {
                    parts.push("NOT NULL".to_owned());
                }
                if let Some(default) = default {
                    parts.push(format!("DEFAULT {default}"));
                }
                cols.push((name, parts.join(" ")));
            }
            tables.insert(table, cols);
        }
        tables
    })
}

/// Double-quote an SQL identifier (Python `_q`).
fn quote_ident(ident: &str) -> String {
    format!("\"{}\"", ident.replace('"', "\"\""))
}

/// Live column names of one table; empty when the table does not exist.
fn live_columns(conn: &Connection, table: &str) -> StoreResult<BTreeSet<String>> {
    let mut stmt = conn.prepare(&format!("PRAGMA table_info({})", quote_ident(table)))?;
    let rows = stmt.query_map([], |row| row.get::<_, String>(1))?;
    let mut out = BTreeSet::new();
    for row in rows {
        out.insert(row?);
    }
    Ok(out)
}

/// ADD every `SCHEMA_SQL` column missing from the live tables.
///
/// A duplicate-column failure means a sibling process won the ADD race
/// and the store is correct — skipped. A lock failure propagates so the
/// caller's jittered whole-init retry replays it (swallowing it would
/// leave the store half-reconciled behind deferred indexes). Any other
/// failure is skipped, mirroring Python's warn-and-continue: the column
/// is one the live table cannot take (for example a declared PK column),
/// and failing the whole open would strand every legacy store.
pub(crate) fn reconcile_columns(conn: &Connection) -> StoreResult<()> {
    for (table, declared) in declared_columns() {
        let live = live_columns(conn, table)?;
        if live.is_empty() {
            continue; // No such table: SCHEMA_SQL creates it whole.
        }
        for (column, type_expr) in declared {
            if live.contains(column) {
                continue;
            }
            let sql = format!(
                "ALTER TABLE {} ADD COLUMN {} {}",
                quote_ident(table),
                quote_ident(column),
                type_expr
            );
            match conn.execute(&sql, []) {
                Ok(_) => {}
                Err(err) if err.to_string().to_lowercase().contains("duplicate column") => {}
                Err(err) if is_busy_error(&err) => return Err(err.into()),
                Err(_) => {}
            }
        }
    }
    Ok(())
}

/// PRIMARY KEY column names of `table` in key order; `None` when the
/// table is missing or has no columns (Python `_live_pk_columns`).
pub(crate) fn live_pk_columns(conn: &Connection, table: &str) -> StoreResult<Option<Vec<String>>> {
    let mut stmt = conn.prepare(&format!("PRAGMA table_info({})", quote_ident(table)))?;
    let rows = stmt.query_map([], |row| {
        Ok((row.get::<_, String>(1)?, row.get::<_, i64>(5)?))
    })?;
    let mut pk: Vec<(i64, String)> = Vec::new();
    for row in rows {
        let (name, pk_ord) = row?;
        if pk_ord > 0 {
            pk.push((pk_ord, name));
        }
    }
    if pk.is_empty() {
        // Distinguish "table exists, no PK" from "no table": both read
        // back as no key columns, and Python heals only a real table.
        // An existing table reaches here with an empty pk list only when
        // it truly has no PK; the heal comparisons treat that as legacy.
        let exists = live_columns(conn, table)?.is_empty();
        return Ok(if exists { None } else { Some(Vec::new()) });
    }
    pk.sort_by_key(|(ord, _)| *ord);
    Ok(Some(pk.into_iter().map(|(_, name)| name).collect()))
}

/// RENAME `table` to `legacy_name`, CREATE it fresh from `ddl`, copy rows
/// back with `copy_sql`, DROP the legacy copy, recreate `indexes`
/// (Python `_rebuild_table_statements`; the caller already holds the
/// write transaction, as in Python's in-transaction path).
fn rebuild_table(
    conn: &Connection,
    table: &str,
    legacy_name: &str,
    ddl: &str,
    copy_sql: &str,
    indexes: &[&str],
) -> StoreResult<()> {
    conn.execute(&format!("ALTER TABLE {table} RENAME TO {legacy_name}"), [])?;
    conn.execute(ddl, [])?;
    conn.execute(copy_sql, [])?;
    conn.execute(&format!("DROP TABLE {legacy_name}"), [])?;
    for sql in indexes {
        conn.execute(sql, [])?;
    }
    Ok(())
}

/// Rebuild `gateway_routing` when its PRIMARY KEY predates scoping
/// (`session_key TEXT PRIMARY KEY`): the reconciler ADDs `scope` but
/// SQLite cannot ALTER a PK, so every routing write would fail. Newest
/// row wins a cross-scope `session_key` collision.
pub(crate) fn heal_gateway_routing_pk(conn: &Connection) -> StoreResult<()> {
    let Some(pk) = live_pk_columns(conn, "gateway_routing")? else {
        return Ok(());
    };
    if pk == ["scope", "session_key"] {
        return Ok(());
    }
    rebuild_table(
        conn,
        "gateway_routing",
        "gateway_routing_legacy_pk",
        "CREATE TABLE gateway_routing (\n    scope TEXT NOT NULL DEFAULT '',\n    session_key TEXT NOT NULL,\n    entry_json TEXT NOT NULL,\n    updated_at REAL NOT NULL,\n    PRIMARY KEY (scope, session_key)\n)",
        "INSERT OR REPLACE INTO gateway_routing (scope, session_key, entry_json, updated_at) \
         SELECT COALESCE(scope, ''), session_key, entry_json, updated_at \
         FROM gateway_routing_legacy_pk ORDER BY updated_at ASC",
        &[],
    )
}

/// Rebuild `session_model_usage` when its PRIMARY KEY lacks `task`
/// (installs already at v22+ when the column landed carry the 5-column
/// PK; the reconciler ADDs `task` but cannot extend the key). The copy
/// is `INSERT OR IGNORE` with `COALESCE(task, '')`: a legacy NULL can
/// collide with a genuine `''`-task row, and the first wins. The caller
/// holds the FK-off window Python uses here, because `INSERT OR IGNORE`
/// does not suppress FK violations from orphaned usage rows.
pub(crate) fn heal_session_model_usage_pk(conn: &Connection) -> StoreResult<()> {
    let Some(pk) = live_pk_columns(conn, "session_model_usage")? else {
        return Ok(());
    };
    if pk.iter().any(|col| col == "task") {
        return Ok(());
    }
    // Python best-effort swallows an OperationalError here because its
    // rebuild runs in its own transaction and rolls back cleanly. This
    // heal runs inside the single init transaction, where a swallowed
    // mid-rebuild failure would commit a renamed-away live table — so
    // every failure propagates and aborts the init instead.
    rebuild_table(
        conn,
        "session_model_usage",
        "session_model_usage_legacy_pk",
        SESSION_MODEL_USAGE_HEAL_DDL,
        "INSERT OR IGNORE INTO session_model_usage (\n                       session_id, model, billing_provider, billing_base_url,\n                       billing_mode, task, api_call_count, input_tokens,\n                       output_tokens, cache_read_tokens, cache_write_tokens,\n                       reasoning_tokens, estimated_cost_usd, actual_cost_usd,\n                       cost_status, cost_source, first_seen, last_seen\n                   )\n                   SELECT session_id, model,\n                          COALESCE(billing_provider, ''),\n                          COALESCE(billing_base_url, ''),\n                          COALESCE(billing_mode, ''),\n                          COALESCE(task, ''),\n                          api_call_count, input_tokens,\n                          output_tokens, cache_read_tokens, cache_write_tokens,\n                          reasoning_tokens, estimated_cost_usd, actual_cost_usd,\n                          cost_status, cost_source, first_seen, last_seen\n                   FROM session_model_usage_legacy_pk",
        SESSION_MODEL_USAGE_INDEX_SQL,
    )?;
    Ok(())
}

/// Strip `_delegate_from` from a chat's `/new` continuation (`session_key`
/// set, `_reset_from` set) that picked it up: the marker hides the row
/// from every session list while the gateway keeps routing the chat into
/// it. Probes first so a clean store takes no write beyond the caller's
/// transaction. The trigram re-index of healed rows Python performs is
/// deferred with the rebuild machinery; the rows become searchable on
/// the next index rebuild.
pub(crate) fn heal_reset_delegate_marker(conn: &Connection) -> StoreResult<()> {
    let polluted = "session_key IS NOT NULL AND session_key != '' \
        AND json_valid(model_config) \
        AND json_extract((CASE WHEN json_valid(model_config) THEN model_config ELSE json_object() END), '$._delegate_from') IS NOT NULL \
        AND json_extract((CASE WHEN json_valid(model_config) THEN model_config ELSE json_object() END), '$._reset_from') IS NOT NULL";
    let found: Option<i64> = conn
        .query_row(
            &format!("SELECT 1 FROM sessions WHERE {polluted} LIMIT 1"),
            [],
            |row| row.get(0),
        )
        .optional()?;
    if found.is_none() {
        return Ok(());
    }
    conn.execute(
        &format!(
            "UPDATE sessions SET model_config = json_remove(model_config, '$._delegate_from') WHERE {polluted}"
        ),
        [],
    )?;
    Ok(())
}
