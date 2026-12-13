//! Read-only inventory of a store that is safe to open without initialization.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;
use std::time::Instant;

use rusqlite::{Connection, OptionalExtension, Transaction};

use crate::holder::{
    FTS_REBUILD_MARKERS, FTS_STORAGE_VERSION_KEY, SCHEMA_REPAIRS_MARKER_KEY,
    repairs_marker_complete,
};
use crate::schema::{
    DEFERRED_INDEX_SQL, FTS_SQL, FTS_STORAGE_VERSION, FTS_TRIGRAM_SQL, PLATFORM_MESSAGE_INDEX_SQL,
    SCHEMA_SQL, SCHEMA_VERSION, SESSIONS_LIST_REVISION_SQL, STATE_META_LINEAGE_INDEX_SQL,
    STATE_META_LOCAL_POLICY_TARGET_INDEX_SQL, STATE_META_LOCAL_TARGET_INDEX_SQL,
    TITLE_UNIQUE_INDEX_SQL,
};
use crate::{StoreError, StoreResult};

const PROBE_PROGRESS_INTERVAL: i32 = 1_000;
const FTS_NAMES: [&str; 2] = ["messages_fts", "messages_fts_trigram"];

#[derive(PartialEq, Eq)]
struct Object {
    kind: String,
    table: String,
    sql: Option<String>,
}

type Catalog = BTreeMap<String, Object>;

#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Column {
    table: String,
    name: String,
    declared_type: String,
    not_null: bool,
    default: Option<String>,
    pk: i64,
    hidden: i64,
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct ForeignKey {
    table: String,
    id: i64,
    seq: i64,
    parent: String,
    child_column: String,
    parent_column: Option<String>,
    on_update: String,
    on_delete: String,
    matching: String,
}

type AutoIndexColumn = (String, i64, Option<String>, bool, String, bool);

struct Reference {
    catalog: Catalog,
    columns: BTreeSet<Column>,
    foreign_keys: BTreeSet<ForeignKey>,
    autoindex_columns: BTreeSet<AutoIndexColumn>,
}

impl Reference {
    fn create() -> StoreResult<Self> {
        let conn = Connection::open_in_memory()?;
        for ddl in [
            SCHEMA_SQL,
            STATE_META_LINEAGE_INDEX_SQL,
            STATE_META_LOCAL_POLICY_TARGET_INDEX_SQL,
            STATE_META_LOCAL_TARGET_INDEX_SQL,
            PLATFORM_MESSAGE_INDEX_SQL,
            DEFERRED_INDEX_SQL,
            SESSIONS_LIST_REVISION_SQL,
            TITLE_UNIQUE_INDEX_SQL,
            FTS_SQL,
            FTS_TRIGRAM_SQL,
        ] {
            conn.execute_batch(ddl)?;
        }
        Ok(Self {
            catalog: catalog(&conn)?,
            columns: columns(&conn)?,
            foreign_keys: foreign_keys(&conn)?,
            autoindex_columns: autoindex_columns(&conn)?,
        })
    }
}

fn reference() -> StoreResult<&'static Reference> {
    static REFERENCE: OnceLock<Result<Reference, String>> = OnceLock::new();
    REFERENCE
        .get_or_init(|| Reference::create().map_err(|err| err.to_string()))
        .as_ref()
        .map_err(|err| {
            hermes_contracts::ContractsError::Backend(format!(
                "invalid store schema reference: {err}"
            ))
            .into()
        })
}

fn catalog(conn: &Connection) -> StoreResult<Catalog> {
    let mut stmt = conn.prepare("SELECT name, type, tbl_name, sql FROM main.sqlite_schema")?;
    let rows = stmt.query_map([], |row| {
        Ok((
            row.get(0)?,
            Object {
                kind: row.get(1)?,
                table: row.get(2)?,
                sql: row.get(3)?,
            },
        ))
    })?;
    Ok(rows.collect::<Result<_, _>>()?)
}

fn columns(conn: &Connection) -> StoreResult<BTreeSet<Column>> {
    let mut stmt = conn.prepare(
        "SELECT s.name, c.name, c.type, c.[notnull], c.dflt_value, c.pk, c.hidden
         FROM main.sqlite_schema AS s JOIN pragma_table_xinfo(s.name, 'main') AS c
         WHERE s.type = 'table'",
    )?;
    let rows = stmt.query_map([], |row| {
        Ok(Column {
            table: row.get(0)?,
            name: row.get(1)?,
            declared_type: row.get::<_, String>(2)?.to_ascii_uppercase(),
            not_null: row.get(3)?,
            default: row.get(4)?,
            pk: row.get(5)?,
            hidden: row.get(6)?,
        })
    })?;
    Ok(rows.collect::<Result<_, _>>()?)
}

fn foreign_keys(conn: &Connection) -> StoreResult<BTreeSet<ForeignKey>> {
    let mut stmt = conn.prepare(
        "SELECT s.name, f.id, f.seq, f.[table], f.[from], f.[to], f.on_update, f.on_delete, f.[match]
         FROM main.sqlite_schema AS s JOIN pragma_foreign_key_list(s.name, 'main') AS f
         WHERE s.type = 'table'",
    )?;
    let rows = stmt.query_map([], |row| {
        Ok(ForeignKey {
            table: row.get(0)?,
            id: row.get(1)?,
            seq: row.get(2)?,
            parent: row.get(3)?,
            child_column: row.get(4)?,
            parent_column: row.get(5)?,
            on_update: row.get(6)?,
            on_delete: row.get(7)?,
            matching: row.get(8)?,
        })
    })?;
    Ok(rows.collect::<Result<_, _>>()?)
}

fn autoindex_columns(conn: &Connection) -> StoreResult<BTreeSet<AutoIndexColumn>> {
    let mut stmt = conn.prepare(
        "SELECT s.name, i.seqno, i.name, i.[desc], i.coll, i.[key]
         FROM main.sqlite_schema AS s JOIN pragma_index_xinfo(s.name, 'main') AS i
         WHERE s.type = 'index' AND s.sql IS NULL",
    )?;
    let rows = stmt.query_map([], |row| {
        Ok((
            row.get(0)?,
            row.get(1)?,
            row.get(2)?,
            row.get(3)?,
            row.get(4)?,
            row.get(5)?,
        ))
    })?;
    Ok(rows.collect::<Result<_, _>>()?)
}

fn meta(conn: &Connection, key: &str) -> StoreResult<Option<String>> {
    Ok(conn
        .query_row(
            "SELECT CASE WHEN typeof(value) = 'text' THEN value ELSE '' END
             FROM state_meta WHERE key = ?1",
            [key],
            |row| row.get(0),
        )
        .optional()?)
}

fn has_columns(conn: &Connection, table: &str, names: &[&str]) -> StoreResult<bool> {
    let mut stmt = conn.prepare("SELECT name FROM pragma_table_xinfo(?1, 'main')")?;
    let columns: BTreeSet<String> = stmt
        .query_map([table], |row| row.get(0))?
        .collect::<Result<_, _>>()?;
    Ok(names.iter().all(|name| columns.contains(*name)))
}

fn fts_family(name: &str) -> Option<usize> {
    FTS_NAMES.iter().rposition(|fts| {
        name == *fts
            || name
                .strip_prefix(fts)
                .is_some_and(|rest| rest.starts_with('_'))
    })
}

pub(crate) struct Setup {
    reason: String,
    replace_fts: [bool; 2],
    rebuild_fts: [bool; 2],
    replace_indexes: Vec<String>,
}

impl Setup {
    pub(crate) fn reason(&self) -> &str {
        &self.reason
    }

    pub(crate) fn prepare(&self, tx: &Transaction<'_>) -> StoreResult<()> {
        for name in &self.replace_indexes {
            tx.execute_batch(&format!("DROP INDEX main.\"{name}\""))?;
        }
        for (name, replace) in FTS_NAMES.into_iter().zip(self.replace_fts) {
            if replace {
                tx.execute_batch(&format!(
                    "DROP TRIGGER IF EXISTS main.{name}_insert;
                     DROP TRIGGER IF EXISTS main.{name}_update;
                     DROP TRIGGER IF EXISTS main.{name}_delete;
                     DROP TABLE IF EXISTS main.{name};
                     DROP VIEW IF EXISTS main.{name}_src;"
                ))?;
            }
        }
        Ok(())
    }

    pub(crate) fn rebuild_word(&self) -> bool {
        self.rebuild_fts[0]
    }

    pub(crate) fn rebuild_trigram(&self) -> bool {
        self.rebuild_fts[1]
    }
}

/// Inspect a consistent SQLite snapshot using SELECT and read-only pragmas.
pub(crate) fn inspect(conn: &mut Connection, deadline: Instant) -> StoreResult<Option<Setup>> {
    conn.progress_handler(
        PROBE_PROGRESS_INTERVAL,
        Some(move || Instant::now() >= deadline),
    )?;
    let result = (|| {
        let tx = conn.transaction()?;
        let result = inspect_snapshot(&tx)?;
        tx.rollback()?;
        Ok(result)
    })();
    conn.progress_handler(0, None::<fn() -> bool>)?;
    result
}

fn inspect_snapshot(conn: &Connection) -> StoreResult<Option<Setup>> {
    let expected = reference()?;
    let actual = catalog(conn)?;
    let mut setup = Setup {
        reason: String::new(),
        replace_fts: [false; 2],
        rebuild_fts: [false; 2],
        replace_indexes: Vec::new(),
    };

    let has_version = has_columns(conn, "schema_version", &["version"])?;
    let version_current = if has_version {
        let mut stmt = conn.prepare(
            "SELECT CASE WHEN typeof(version) = 'integer' THEN version END FROM schema_version LIMIT 2",
        )?;
        let values: Vec<Option<i64>> = stmt
            .query_map([], |row| row.get(0))?
            .collect::<Result<_, _>>()?;
        if let Some(found) = values
            .iter()
            .flatten()
            .copied()
            .find(|&version| version > SCHEMA_VERSION)
        {
            return Err(StoreError::UnsupportedVersion { found });
        }
        values == [Some(SCHEMA_VERSION)]
    } else {
        false
    };

    let has_meta = has_columns(conn, "state_meta", &["key", "value"])?;
    let (repairs_complete, uid_backfill_complete, fts_settled) = if has_meta {
        let fts_version = meta(conn, FTS_STORAGE_VERSION_KEY)?;
        let mut rebuild_pending = false;
        for key in FTS_REBUILD_MARKERS {
            rebuild_pending |= meta(conn, key)?.is_some();
        }
        if let Some(found) = fts_version
            .as_deref()
            .and_then(|version| version.parse::<i64>().ok())
            && found > FTS_STORAGE_VERSION
        {
            return Err(hermes_contracts::ContractsError::Backend(format!(
                "unsupported full-text storage version {found}: newer than this build"
            ))
            .into());
        }
        (
            meta(conn, SCHEMA_REPAIRS_MARKER_KEY)?
                .is_some_and(|marker| repairs_marker_complete(&marker)),
            meta(conn, "message_uid_backfill")?.as_deref() == Some("1")
                && meta(conn, "message_uid_backfill_id")?.is_none(),
            !rebuild_pending && fts_version.as_deref() == Some(&FTS_STORAGE_VERSION.to_string()),
        )
    } else {
        (false, false, false)
    };

    for (name, wanted) in &expected.catalog {
        let found = actual.get(name);
        let family = fts_family(name);
        let matches = found.is_some_and(|found| {
            found.kind == wanted.kind
                && found.table == wanted.table
                && (wanted.kind == "table" && family.is_none() || found.sql == wanted.sql)
        });
        if !matches {
            if setup.reason.is_empty() {
                setup.reason = format!("missing or changed {} {name}", wanted.kind);
            }
            if let Some(index) = family {
                setup.replace_fts[index] = true;
            } else if wanted.kind == "index"
                && wanted.sql.is_some()
                && found.is_some_and(|found| found.kind == "index" && found.sql.is_some())
            {
                setup.replace_indexes.push(name.clone());
            }
        }
    }

    setup.rebuild_fts = setup.replace_fts.map(|replace| replace || !fts_settled);
    if !setup.reason.is_empty() {
        return Ok(Some(setup));
    }

    let mut actual_columns = columns(conn)?;
    // Early stores could have a nullable active column. Current writes
    // supply active explicitly, and the partial index makes the NULL check cheap.
    let legacy_active = actual_columns
        .iter()
        .find(|column| column.table == "messages" && column.name == "active" && !column.not_null);
    if let Some(column) = legacy_active
        && column.declared_type == "INTEGER"
        && column
            .default
            .as_deref()
            .is_none_or(|default| default == "1")
        && column.pk == 0
        && column.hidden == 0
    {
        if conn
            .query_row(
                "SELECT 1 FROM messages WHERE active IS NULL LIMIT 1",
                [],
                |_| Ok(()),
            )
            .optional()?
            .is_some()
        {
            setup.reason = "legacy messages have NULL active values".to_owned();
            return Ok(Some(setup));
        }
        let column = Column {
            table: "messages".to_owned(),
            name: "active".to_owned(),
            declared_type: "INTEGER".to_owned(),
            not_null: true,
            default: Some("1".to_owned()),
            pk: 0,
            hidden: 0,
        };
        actual_columns.insert(column);
    }
    setup.reason = if let Some(column) = expected.columns.difference(&actual_columns).next() {
        format!("missing or changed column {}.{}", column.table, column.name)
    } else if let Some(column) = actual_columns.difference(&expected.columns).find(|column| {
        expected.catalog.contains_key(&column.table) && column.not_null && column.default.is_none()
    }) {
        format!(
            "unrecognized required column {}.{}",
            column.table, column.name
        )
    } else if !expected.foreign_keys.is_subset(&foreign_keys(conn)?) {
        "foreign-key definitions differ".to_owned()
    } else if !expected
        .autoindex_columns
        .is_subset(&autoindex_columns(conn)?)
    {
        "implicit index definitions differ".to_owned()
    } else if let Some((name, _)) = actual.iter().find(|(name, obj)| {
        obj.kind == "trigger"
            && expected.catalog.contains_key(&obj.table)
            && !expected.catalog.contains_key(*name)
    }) {
        format!("unrecognized trigger {name}")
    } else if !version_current {
        "schema version is missing or out of date".to_owned()
    } else if !repairs_complete {
        "schema repairs marker is incomplete".to_owned()
    } else if !uid_backfill_complete {
        "message UID backfill is incomplete".to_owned()
    } else if !fts_settled {
        "full-text layout is unsettled".to_owned()
    } else {
        let mode: String = conn.query_row("PRAGMA main.journal_mode", [], |row| row.get(0))?;
        if mode.eq_ignore_ascii_case("wal") {
            return Ok(None);
        }
        format!("journal mode is {mode}, expected WAL")
    };
    Ok(Some(setup))
}
