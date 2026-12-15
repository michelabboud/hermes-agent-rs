//! `GET /api/profiles/sessions` — upstream
//! `hermes_cli/web_routers/profiles.py::get_profiles_sessions`:
//! the legacy cross-profile session list Electron aggregates.
//! Rows are read from each profile's own `state.db` through the
//! read-only door, merged by recency or creation time, then
//! windowed with upstream pinned back-fill. The answer carries
//! per-profile totals, partial per-profile errors, and a content
//! ETag for conditional revalidation.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, Uri};
use axum::response::Response;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::dashboard_api::{
    DashboardState, bad, now_unix_s, profile_home, profile_names, query_param, root_of, server_err,
    serving_profile_name, state_db_of,
};

/// `sessions` columns in table order (upstream `SESSION_ROW_COLUMNS`).
const SESSION_COLUMNS: &[&str] = &[
    "id",
    "runtime_revision",
    "runtime_generation",
    "source",
    "created_source",
    "user_id",
    "session_key",
    "chat_id",
    "chat_type",
    "thread_id",
    "display_name",
    "origin_json",
    "expiry_finalized",
    "model",
    "model_config",
    "system_prompt",
    "system_prompt_hash",
    "parent_session_id",
    "started_at",
    "ended_at",
    "end_reason",
    "message_count",
    "tool_call_count",
    "input_tokens",
    "output_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "reasoning_tokens",
    "cwd",
    "git_branch",
    "git_repo_root",
    "git_metadata_generation",
    "billing_provider",
    "billing_base_url",
    "billing_mode",
    "estimated_cost_usd",
    "actual_cost_usd",
    "cost_status",
    "cost_source",
    "pricing_version",
    "title",
    "title_source",
    "last_activity_at",
    "last_activity_description",
    "last_activity_provenance",
    "api_call_count",
    "handoff_state",
    "handoff_platform",
    "handoff_error",
    "compression_failure_cooldown_until",
    "compression_failure_error",
    "compression_fallback_streak",
    "compression_ineffective_count",
    "compression_recovery_deadline",
    "compression_overload_streak",
    "profile_name",
    "transport_profile",
    "rewind_count",
    "archived",
    "auto_archived",
    "pinned",
    "hidden",
    "last_read_at",
    "tool_names",
    "transcript_revision",
    "prompt_cache_clock",
    "project_id",
];

/// Columns a compact (`full=false`) listing does not read.
const COMPACT_EXCLUDED: &[&str] = &[
    "system_prompt",
    "system_prompt_hash",
    "git_metadata_generation",
];

/// `sessions` columns stored as integers (schema types, for typed reads).
const INTEGER_COLUMNS: &[&str] = &[
    "runtime_revision",
    "runtime_generation",
    "expiry_finalized",
    "message_count",
    "tool_call_count",
    "input_tokens",
    "output_tokens",
    "cache_read_tokens",
    "cache_write_tokens",
    "reasoning_tokens",
    "git_metadata_generation",
    "api_call_count",
    "compression_fallback_streak",
    "compression_ineffective_count",
    "compression_overload_streak",
    "rewind_count",
    "archived",
    "auto_archived",
    "pinned",
    "hidden",
    "transcript_revision",
];

/// `sessions` columns stored as reals (schema types, for typed reads).
const REAL_COLUMNS: &[&str] = &[
    "started_at",
    "ended_at",
    "estimated_cost_usd",
    "actual_cost_usd",
    "last_activity_at",
    "compression_failure_cooldown_until",
    "compression_recovery_deadline",
    "last_read_at",
];

/// Reset-boundary parent end reasons (legacy reset-child heuristic).
const RESET_END_REASONS_SQL: &str =
    "'session_reset', 'session_switch', 'idle', 'daily', 'suspended', 'resume_pending_expired'";

/// Trusted epoch window for recency cells (upstream `EPOCH_MAX`).
const EPOCH_MAX: f64 = 4_200_000_000.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ArchivedMode {
    Exclude,
    Only,
    Include,
}

impl ArchivedMode {
    fn include_archived(self) -> bool {
        matches!(self, Self::Include)
    }

    fn archived_only(self) -> bool {
        matches!(self, Self::Only)
    }
}

/// Decoded and validated `GET /api/profiles/sessions` parameters.
struct AggregateParams {
    limit: i64,
    offset: i64,
    per_profile: i64,
    min_messages: i64,
    archived: ArchivedMode,
    order_recent: bool,
    profile: String,
    source: Option<String>,
    sources: Vec<String>,
    exclude_sources: Vec<String>,
    full: bool,
    search_folded: String,
    active_before: Option<f64>,
    max_messages: Option<i64>,
    exclude_pinned: bool,
}

impl AggregateParams {
    /// Server-side row predicates beyond the SQL filters (upstream
    /// `_ListRowFilter.active`): the profile is read whole and matched.
    fn row_filter_active(&self) -> bool {
        !self.search_folded.is_empty()
            || self.active_before.is_some()
            || self.max_messages.is_some()
            || self.exclude_pinned
    }
}

/// One listed session before profile tagging.
struct SessionRowData {
    json: Map<String, Value>,
    id: String,
    title: Option<String>,
    started_at: Option<f64>,
    ended_at: Option<f64>,
    last_active: Option<f64>,
    message_count: i64,
    archived: bool,
    pinned: bool,
    preview: String,
}

/// One profile's read result: merged rows plus its trusted total.
struct ProfileRead {
    rows: Vec<SessionRowData>,
    total: i64,
}

/// Non-throwing JSON marker lookup (upstream `_sql_json_extract`).
fn json_extract_expr(alias: &str, path: &str) -> String {
    format!(
        "json_extract((CASE WHEN json_valid({alias}.model_config) \
         THEN {alias}.model_config ELSE json_object() END), '{path}')"
    )
}

/// Picker-visible rows clause: roots plus branch/reset children,
/// never subagent runs or compression continuations (upstream
/// `_LISTABLE_CHILD_SQL` with the `_delegate_from` gate).
fn children_clause(include_subagents: bool) -> String {
    let branched = json_extract_expr("s", "$._branched_from");
    let reset = json_extract_expr("s", "$._reset_from");
    let delegate = json_extract_expr("s", "$._delegate_from");
    let listable = format!(
        "(s.parent_session_id IS NULL \
         OR ({branched} IS NOT NULL OR EXISTS (SELECT 1 FROM sessions p \
             WHERE p.id = s.parent_session_id AND p.end_reason = 'branched' \
             AND s.started_at >= p.ended_at)) \
         OR ({reset} IS NOT NULL OR EXISTS (SELECT 1 FROM sessions p \
             WHERE p.id = s.parent_session_id \
             AND p.end_reason IN ({RESET_END_REASONS_SQL}) \
             AND s.session_key IS NOT NULL AND s.session_key != '' \
             AND s.session_key = p.session_key)))"
    );
    if include_subagents {
        format!("({listable} OR {delegate} IS NOT NULL)")
    } else {
        format!("{listable} AND {delegate} IS NULL")
    }
}

/// Recency expression: freshest trusted `last_activity_at` or latest
/// message timestamp, else `started_at` (upstream `_sql_freshest_of`).
fn last_active_expr() -> String {
    format!(
        "COALESCE((SELECT MAX(_act_v.v) FROM (SELECT s.last_activity_at AS v \
         UNION ALL SELECT (SELECT MAX(_act_m.timestamp) FROM messages _act_m \
             WHERE _act_m.session_id = s.id \
             AND _act_m.timestamp BETWEEN 0.0 AND {EPOCH_MAX})) _act_v \
         WHERE _act_v.v BETWEEN 0.0 AND {EPOCH_MAX}), \
        (CASE WHEN s.started_at BETWEEN 0.0 AND {EPOCH_MAX} THEN s.started_at END))"
    )
}

/// First eligible user prompt head (upstream `_sql_preview_raw`,
/// without the scaffold/summary-carrier shaping done in SQL there).
const PREVIEW_EXPR: &str = "(SELECT SUBSTR(LTRIM(REPLACE(REPLACE(_pm.content, CHAR(10), ' '), \
    CHAR(13), ' '), CHAR(9) || CHAR(10) || CHAR(13) || CHAR(32)), 1, 63) \
    FROM messages _pm WHERE _pm.session_id = s.id AND _pm.role = 'user' \
    AND _pm.content IS NOT NULL AND COALESCE(_pm.display_kind, '') <> 'hidden' \
    AND TRIM(_pm.content) != '' ORDER BY _pm.timestamp, _pm.id LIMIT 1) AS _preview_raw";

/// Shared `SELECT` head for listing queries (compact unless `full`).
fn row_select_head(full: bool) -> String {
    let cols: Vec<String> = SESSION_COLUMNS
        .iter()
        .filter(|column| full || !COMPACT_EXCLUDED.contains(column))
        .map(|column| format!("s.{column}"))
        .collect();
    let (resolved, join) = if full {
        (
            ", COALESCE(_sp.prompt, s.system_prompt) AS _resolved_system_prompt",
            "LEFT JOIN system_prompts _sp ON _sp.hash = s.system_prompt_hash",
        )
    } else {
        ("", "")
    };
    let reset = json_extract_expr("s", "$._reset_from");
    let branched = json_extract_expr("s", "$._branched_from");
    let fork = json_extract_expr("s", "$._fork_after_row_id");
    format!(
        "SELECT {cols} {resolved}, {last_active} AS last_active, {PREVIEW_EXPR}, \
         {reset} AS _reset_from, {branched} AS _branched_from, {fork} AS _fork_after \
         FROM sessions s {join}",
        cols = cols.join(", "),
        last_active = last_active_expr(),
    )
}

/// `WHERE` clause with numbered binds ?1 include-sources JSON,
/// ?2 exclude-sources JSON, ?3 minimum message count (upstream
/// `_session_filter_where` plus the caller's hidden predicate).
fn where_sql(
    children: &str,
    include_archived: bool,
    archived_only: bool,
    hidden_filter: bool,
) -> String {
    let archived_clause = if archived_only {
        " AND s.archived = 1"
    } else if !include_archived {
        " AND s.archived = 0"
    } else {
        ""
    };
    let hidden_clause = if hidden_filter {
        " AND s.hidden = 0"
    } else {
        ""
    };
    format!(
        "WHERE {children} \
         AND (?1 IS NULL OR s.source IN (SELECT value FROM json_each(?1))) \
         AND (?2 IS NULL OR (s.source IS NOT NULL \
             AND NOT EXISTS (SELECT 1 FROM json_each(?2) WHERE value = s.source))) \
         AND COALESCE(s.message_count, 0) >= ?3{archived_clause}{hidden_clause}"
    )
}

fn order_sql(order_recent: bool) -> &'static str {
    if order_recent {
        "ORDER BY last_active DESC, s.started_at DESC, s.id DESC"
    } else {
        "ORDER BY s.started_at DESC, s.id DESC"
    }
}

fn json_number_or_null(value: Option<f64>) -> Value {
    value
        .and_then(serde_json::Number::from_f64)
        .map_or(Value::Null, Value::Number)
}

/// Run a listing query and map each row to [`SessionRowData`].
/// Column values are read by declared type; internal helper columns
/// are consumed here and never reach the wire map directly.
macro_rules! select_session_rows {
    ($conn:expr, $sql:expr, $binds:expr) => {{
        let sql_owned: String = $sql;
        let mut stmt = $conn.prepare(&sql_owned)?;
        let col_names: Vec<String> = stmt.column_names().map(|s| s.to_string()).collect();
        let idx_of = |name: &str| {
            col_names
                .iter()
                .position(|n| n == name)
                .unwrap_or(usize::MAX)
        };
        let preview_idx = idx_of("_preview_raw");
        let reset_idx = idx_of("_reset_from");
        let branched_idx = idx_of("_branched_from");
        let fork_idx = col_names.iter().position(|n| n == "_fork_after");
        let resolved_idx = col_names
            .iter()
            .position(|n| n == "_resolved_system_prompt");
        let id_idx = idx_of("id");
        let title_idx = idx_of("title");
        let started_idx = idx_of("started_at");
        let ended_idx = idx_of("ended_at");
        let last_active_idx = idx_of("last_active");
        let count_idx = idx_of("message_count");
        let archived_idx = idx_of("archived");
        let pinned_idx = idx_of("pinned");
        let last_read_idx = idx_of("last_read_at");
        let mapped = stmt.query_map($binds, |row| {
            let mut map = Map::new();
            for (i, name) in col_names.iter().enumerate() {
                match name.as_str() {
                    "_preview_raw"
                    | "_reset_from"
                    | "_branched_from"
                    | "_fork_after"
                    | "_resolved_system_prompt" => continue,
                    "last_active" => {
                        let v = row.get::<_, Option<f64>>(i)?;
                        map.insert(name.clone(), json_number_or_null(v));
                    }
                    _ => {
                        let v = if INTEGER_COLUMNS.contains(&name.as_str()) {
                            let v = row.get::<_, Option<i64>>(i)?;
                            v.map_or(Value::Null, |n| json!(n))
                        } else if REAL_COLUMNS.contains(&name.as_str()) {
                            let v = row.get::<_, Option<f64>>(i)?;
                            json_number_or_null(v)
                        } else {
                            let v = row.get::<_, Option<String>>(i)?;
                            v.map_or(Value::Null, |s| json!(s))
                        };
                        map.insert(name.clone(), v);
                    }
                }
            }
            if let Some(ri) = resolved_idx {
                let resolved = row.get::<_, Option<String>>(ri)?;
                map.insert(
                    "system_prompt".to_owned(),
                    resolved.map_or(Value::Null, |s| json!(s)),
                );
            }
            if let Some(marker) = row.get::<_, Option<String>>(reset_idx)?
                && !marker.is_empty()
            {
                map.insert("_reset_from".to_owned(), json!(marker));
            }
            if let Some(marker) = row.get::<_, Option<String>>(branched_idx)?
                && !marker.is_empty()
            {
                map.insert("_branched_from".to_owned(), json!(marker));
            }
            if let Some(fi) = fork_idx
                && let Ok(Some(v)) = row.get::<_, Option<i64>>(fi)
            {
                map.insert("fork_after_row_id".to_owned(), json!(v));
            }
            let preview_raw = row
                .get::<_, Option<String>>(preview_idx)?
                .unwrap_or_default();
            let preview = shape_preview(&preview_raw);
            map.insert("preview".to_owned(), json!(preview.clone()));
            let last_active = row.get::<_, Option<f64>>(last_active_idx)?;
            let started_at = row.get::<_, Option<f64>>(started_idx)?;
            let last_read = row.get::<_, Option<f64>>(last_read_idx)?;
            let unread = match last_read {
                None => false,
                Some(watermark) => {
                    let active = last_active
                        .filter(|v| *v != 0.0)
                        .or_else(|| started_at.filter(|v| *v != 0.0))
                        .unwrap_or(0.0);
                    active > watermark
                }
            };
            map.insert("unread".to_owned(), json!(unread));
            Ok(SessionRowData {
                id: row.get::<_, String>(id_idx)?,
                title: row.get::<_, Option<String>>(title_idx)?,
                started_at,
                ended_at: row.get::<_, Option<f64>>(ended_idx)?,
                last_active,
                message_count: row.get::<_, Option<i64>>(count_idx)?.unwrap_or(0),
                archived: row.get::<_, Option<i64>>(archived_idx)?.unwrap_or(0) != 0,
                pinned: row.get::<_, Option<i64>>(pinned_idx)?.unwrap_or(0) != 0,
                preview,
                json: map,
            })
        })?;
        let mut out = Vec::new();
        for item in mapped {
            out.push(item?);
        }
        out
    }};
}

/// Union-find families over parent links and `_delegate_from`
/// markers, marking every family that holds a pinned row. Used by
/// the `exclude_pinned` filter as a conservative reach test:
/// upstream refines the family by its delete-footprint walk, and
/// over-exclusion is the safe side for a cleanup dry run.
struct PinnedFamilies {
    index: HashMap<String, usize>,
    parent: Vec<usize>,
    hot_root: Vec<bool>,
}

impl PinnedFamilies {
    fn family_has_pin(&self, id: &str) -> bool {
        let Some(&start) = self.index.get(id) else {
            return false;
        };
        let mut root = start;
        while self.parent[root] != root {
            root = self.parent[root];
        }
        self.hot_root[root]
    }
}

fn pinned_families(entries: &[(String, Option<String>, bool, Option<String>)]) -> PinnedFamilies {
    fn find(parent: &[usize], mut node: usize) -> usize {
        while parent[node] != node {
            node = parent[node];
        }
        node
    }
    let index: HashMap<String, usize> = entries
        .iter()
        .enumerate()
        .map(|(i, (id, _, _, _))| (id.clone(), i))
        .collect();
    let mut parent: Vec<usize> = (0..entries.len()).collect();
    let union = |a: usize, b: usize, parent: &mut Vec<usize>| {
        let (ra, rb) = (find(parent, a), find(parent, b));
        if ra != rb {
            parent[ra] = rb;
        }
    };
    for (i, (_, link_parent, _, delegate)) in entries.iter().enumerate() {
        if let Some(link) = link_parent
            && let Some(&j) = index.get(link)
        {
            union(i, j, &mut parent);
        }
        if let Some(marker) = delegate
            && !marker.is_empty()
            && let Some(&j) = index.get(marker)
        {
            union(i, j, &mut parent);
        }
    }
    let mut hot_root = vec![false; entries.len()];
    for (i, (_, _, pinned, _)) in entries.iter().enumerate() {
        if *pinned {
            let root = find(&parent, i);
            hot_root[root] = true;
        }
    }
    PinnedFamilies {
        index,
        parent,
        hot_root,
    }
}

/// Load [`PinnedFamilies`] from the open connection (one scan).
macro_rules! load_pinned_families {
    ($conn:expr) => {{
        let delegate_expr = "json_extract((CASE WHEN json_valid(model_config) \
            THEN model_config ELSE json_object() END), '$._delegate_from')";
        let mut stmt = $conn.prepare(&format!(
            "SELECT id, parent_session_id, COALESCE(pinned, 0), {delegate_expr} FROM sessions"
        ))?;
        let fam_mapped = stmt.query_map([], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, Option<String>>(1)?,
                row.get::<_, i64>(2)? != 0,
                row.get::<_, Option<String>>(3)?,
            ))
        })?;
        let mut fam_entries = Vec::new();
        for item in fam_mapped {
            fam_entries.push(item?);
        }
        pinned_families(&fam_entries)
    }};
}

/// Read one profile inside a single read transaction: listing rows
/// (plus pinned back-fill) and the trusted total, or the whole
/// filtered set when a row filter is active.
fn read_profile_db(
    db: &Path,
    params: &AggregateParams,
    include_subagents: bool,
    include_json: Option<String>,
    exclude_json: Option<String>,
    per_profile: i64,
) -> Result<ProfileRead, String> {
    let store = hermes_store::ReadOnlyStore::open_read_only(db)
        .map_err(|e| format!("open own state.db: {e}"))?;
    let full = params.full;
    store
        .with_connection(|conn| {
            conn.execute_batch("BEGIN")?;
            let inner = (|| -> hermes_store::StoreResult<ProfileRead> {
                let children = children_clause(include_subagents);
                let head = row_select_head(full);
                let order = order_sql(params.order_recent);
                let main_where = where_sql(
                    &children,
                    params.archived.include_archived(),
                    params.archived.archived_only(),
                    params.archived != ArchivedMode::Only,
                );
                let mut rows: Vec<SessionRowData> = if params.row_filter_active() {
                    select_session_rows!(
                        conn,
                        format!("{head} {main_where} {order}"),
                        (
                            include_json.clone(),
                            exclude_json.clone(),
                            params.min_messages
                        )
                    )
                } else {
                    select_session_rows!(
                        conn,
                        format!("{head} {main_where} {order} LIMIT ?4 OFFSET ?5"),
                        (
                            include_json.clone(),
                            exclude_json.clone(),
                            params.min_messages,
                            per_profile,
                            0_i64
                        )
                    )
                };
                // Pinned back-fill obeys every filter except archived:
                // a pin stays reachable even when its row is archived.
                let pinned_where = where_sql(
                    &children,
                    true,
                    false,
                    params.archived != ArchivedMode::Only,
                );
                let pinned_rows = select_session_rows!(
                    conn,
                    format!(
                        "{head} {pinned_where} AND s.pinned = 1 \
                             ORDER BY s.started_at DESC"
                    ),
                    (
                        include_json.clone(),
                        exclude_json.clone(),
                        params.min_messages
                    )
                );
                let mut seen: HashSet<String> = rows.iter().map(|r| r.id.clone()).collect();
                for prow in pinned_rows {
                    if seen.insert(prow.id.clone()) {
                        rows.push(prow);
                    }
                }
                if params.row_filter_active() {
                    let families = if params.exclude_pinned {
                        Some(load_pinned_families!(conn))
                    } else {
                        None
                    };
                    rows.retain(|r| row_matches(r, params, families.as_ref()));
                    let total = rows.len() as i64;
                    Ok(ProfileRead { rows, total })
                } else {
                    // Upstream counts carry no hidden predicate; the
                    // listing above does (except in the archived view).
                    let count_where = where_sql(
                        &children,
                        params.archived.include_archived(),
                        params.archived.archived_only(),
                        false,
                    );
                    let total: i64 = conn.query_row(
                        &format!("SELECT COUNT(*) FROM sessions s {count_where}"),
                        (
                            include_json.clone(),
                            exclude_json.clone(),
                            params.min_messages,
                        ),
                        |row| row.get(0),
                    )?;
                    Ok(ProfileRead { rows, total })
                }
            })();
            match inner {
                Ok(read) => {
                    conn.execute_batch("COMMIT")?;
                    Ok(read)
                }
                Err(e) => {
                    let _ = conn.execute_batch("ROLLBACK");
                    Err(e)
                }
            }
        })
        .map_err(|e| e.to_string())
}

/// Case-fold for search (upstream `_fold_case`): lowercase, drop
/// combining dots, fold dotless i to `i`.
fn fold_case(text: &str) -> String {
    text.to_lowercase()
        .replace('\u{307}', "")
        .replace('\u{131}', "i")
}

/// Truthiness mirroring upstream `is_truthy_value` over YAML values.
fn truthy(value: &Value) -> bool {
    match value {
        Value::Bool(b) => *b,
        Value::Null => false,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => matches!(
            s.trim().to_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        ),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

/// `sessions.show_subagents` from the profile's own `config.yaml`.
fn show_subagents(home: &Path) -> bool {
    let Ok(text) = std::fs::read_to_string(home.join("config.yaml")) else {
        return false;
    };
    let Ok(config) = hermes_yaml::parse_yaml_to_value(&text) else {
        return false;
    };
    config
        .get("sessions")
        .and_then(|sessions| sessions.get("show_subagents"))
        .is_some_and(truthy)
}

/// `(include_subagents, effective_exclude_sources)` for one profile
/// (upstream `subagent_listing_scope`).
fn subagent_scope(
    home: &Path,
    source: &Option<String>,
    sources: &[String],
    exclude_sources: &[String],
) -> (bool, Vec<String>) {
    if source.is_some()
        || !sources.is_empty()
        || (!exclude_sources.is_empty() && !exclude_sources.iter().any(|s| s == "subagent"))
    {
        return (false, exclude_sources.to_vec());
    }
    if !show_subagents(home) {
        return (false, exclude_sources.to_vec());
    }
    (
        true,
        exclude_sources
            .iter()
            .filter(|s| s.as_str() != "subagent")
            .cloned()
            .collect(),
    )
}

fn csv_list(value: Option<String>) -> Vec<String> {
    value
        .unwrap_or_default()
        .split(',')
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .collect()
}

fn json_array_text(values: &[String]) -> String {
    serde_json::to_string(values).unwrap_or_else(|_| "[]".to_owned())
}

fn parse_bool_param(uri: &Uri, name: &str) -> Result<bool, Response> {
    let Some(raw) = query_param(uri, name) else {
        return Ok(false);
    };
    match raw.trim().to_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Ok(true),
        "false" | "0" | "no" | "off" => Ok(false),
        _ => Err(bad(format!("{name} must be a boolean"))),
    }
}

fn parse_params(uri: &Uri) -> Result<AggregateParams, Response> {
    let limit = match query_param(uri, "limit") {
        None => 20,
        Some(raw) => {
            let value: i64 = raw
                .trim()
                .parse()
                .map_err(|_| bad("limit must be an integer between 0 and 500"))?;
            if !(0..=500).contains(&value) {
                return Err(bad("limit must be an integer between 0 and 500"));
            }
            value
        }
    };
    let offset = match query_param(uri, "offset") {
        None => 0,
        Some(raw) => {
            let value: i64 = raw
                .trim()
                .parse()
                .map_err(|_| bad("offset must be a non-negative integer"))?;
            if value < 0 {
                return Err(bad("offset must be a non-negative integer"));
            }
            value
        }
    };
    let per_profile = limit
        .checked_add(offset)
        .ok_or_else(|| bad("offset + limit overflows the supported range"))?;
    let min_messages = match query_param(uri, "min_messages") {
        None => 0,
        Some(raw) => raw
            .trim()
            .parse::<i64>()
            .map_err(|_| bad("min_messages must be an integer"))?
            .max(0),
    };
    let archived = match query_param(uri, "archived").as_deref() {
        None | Some("exclude") => ArchivedMode::Exclude,
        Some("only") => ArchivedMode::Only,
        Some("include") => ArchivedMode::Include,
        Some(_) => {
            return Err(bad("archived must be one of: exclude, only, include"));
        }
    };
    let order_recent = match query_param(uri, "order").as_deref() {
        None | Some("recent") => true,
        Some("created") => false,
        Some(_) => {
            return Err(bad("order must be one of: created, recent"));
        }
    };
    let profile = query_param(uri, "profile")
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "all".to_owned());
    let source = query_param(uri, "source").filter(|s| !s.is_empty());
    let active_before = match query_param(uri, "active_before") {
        None => None,
        Some(raw) => {
            let value: f64 = raw
                .trim()
                .parse()
                .map_err(|_| bad("active_before must be a finite number"))?;
            if !value.is_finite() {
                return Err(bad("active_before must be a finite number"));
            }
            Some(value)
        }
    };
    let max_messages = match query_param(uri, "max_messages") {
        None => None,
        Some(raw) => {
            let value: i64 = raw
                .trim()
                .parse()
                .map_err(|_| bad("max_messages must be a non-negative integer"))?;
            if value < 0 {
                return Err(bad("max_messages must be a non-negative integer"));
            }
            Some(value)
        }
    };
    Ok(AggregateParams {
        limit,
        offset,
        per_profile,
        min_messages,
        archived,
        order_recent,
        profile,
        source,
        sources: csv_list(query_param(uri, "sources")),
        exclude_sources: csv_list(query_param(uri, "exclude_sources")),
        full: parse_bool_param(uri, "full")?,
        search_folded: fold_case(query_param(uri, "search").unwrap_or_default().trim()),
        active_before,
        max_messages,
        exclude_pinned: parse_bool_param(uri, "exclude_pinned")?,
    })
}

/// Shape a raw preview head for the wire (upstream `_shape_preview`
/// without the skill-scaffold describer).
fn shape_preview(raw: &str) -> String {
    let flat: String = raw
        .trim()
        .chars()
        .map(|c| if c == '\n' || c == '\r' { ' ' } else { c })
        .collect();
    let head = flat.split('\u{1e}').next().unwrap_or("");
    if head.chars().count() > 60 {
        let shortened: String = head.chars().take(60).collect();
        format!("{shortened}...")
    } else {
        head.to_owned()
    }
}

/// Server-side row predicates (upstream `_ListRowFilter.matches`).
fn row_matches(
    row: &SessionRowData,
    params: &AggregateParams,
    families: Option<&PinnedFamilies>,
) -> bool {
    if params.archived != ArchivedMode::Include
        && row.archived != (params.archived == ArchivedMode::Only)
    {
        return false;
    }
    if !params.search_folded.is_empty() {
        let haystack = fold_case(&format!(
            "{}\n{}\n{}",
            row.title.as_deref().unwrap_or(""),
            row.preview,
            row.id
        ));
        if !haystack.contains(&params.search_folded) {
            return false;
        }
    }
    if let Some(before) = params.active_before {
        let active = row
            .last_active
            .filter(|v| *v != 0.0)
            .or_else(|| row.started_at.filter(|v| *v != 0.0))
            .unwrap_or(0.0);
        if !(0.0 < active && active < before) {
            return false;
        }
    }
    if let Some(max) = params.max_messages
        && row.message_count > max
    {
        return false;
    }
    if params.exclude_pinned {
        let reached = row.pinned || families.is_some_and(|f| f.family_has_pin(&row.id));
        if reached {
            return false;
        }
    }
    true
}

/// Stamp a row with its owning profile (upstream `_tag_rows`).
fn tag_row(row: SessionRowData, profile: &str, now: f64) -> Value {
    let active_ref = row.last_active.or(row.started_at).unwrap_or(0.0);
    let is_active = row.ended_at.is_none() && (now - active_ref) < 300.0;
    let (archived, pinned) = (row.archived, row.pinned);
    let mut map = row.json;
    map.insert("profile".to_owned(), json!(profile));
    map.insert("is_default_profile".to_owned(), json!(profile == "default"));
    map.insert("is_active".to_owned(), json!(is_active));
    map.insert("archived".to_owned(), json!(archived));
    map.insert("pinned".to_owned(), json!(pinned));
    Value::Object(map)
}

fn sort_key(row: &Value, order_recent: bool) -> f64 {
    let primary = if order_recent {
        row.get("last_active")
    } else {
        row.get("started_at")
    }
    .and_then(Value::as_f64);
    let started = row.get("started_at").and_then(Value::as_f64);
    primary
        .filter(|v| *v != 0.0)
        .or_else(|| started.filter(|v| *v != 0.0))
        .unwrap_or(0.0)
}

/// `rows[offset:offset+limit]` plus every pinned row past the window.
fn pinned_window(rows: Vec<Value>, offset: usize, limit: usize) -> Vec<Value> {
    let mut rest = rows.into_iter().skip(offset);
    let mut window: Vec<Value> = rest.by_ref().take(limit).collect();
    window.extend(rest.filter(|row| row["pinned"] == json!(true)));
    window
}

fn if_none_match_hits(headers: &HeaderMap, etag: &str) -> bool {
    let combined: Vec<&str> = headers
        .get_all(axum::http::header::IF_NONE_MATCH)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .collect();
    if combined.is_empty() {
        return false;
    }
    let joined = combined.join(",");
    if joined.trim() == "*" {
        return true;
    }
    joined.split(',').any(|token| {
        let token = token.trim();
        token.strip_prefix("W/").unwrap_or(token) == etag
    })
}

/// Serialize with a content ETag; honor `If-None-Match` (upstream
/// `_conditional_list_response`): matching validators answer 304
/// with an empty body, everything carries `no-cache`.
fn conditional_response(headers: &HeaderMap, payload: Value) -> Response {
    let body = match serde_json::to_vec(&payload) {
        Ok(bytes) => bytes,
        Err(e) => return server_err(format!("serialize sessions: {e}")),
    };
    let digest = Sha256::digest(&body);
    let mut etag = String::with_capacity(66);
    etag.push('"');
    for byte in digest {
        etag.push_str(&format!("{byte:02x}"));
    }
    etag.push('"');
    let builder = Response::builder()
        .header(axum::http::header::ETAG, &etag)
        .header(axum::http::header::CACHE_CONTROL, "no-cache");
    if if_none_match_hits(headers, &etag) {
        return builder
            .status(StatusCode::NOT_MODIFIED)
            .body(axum::body::Body::empty())
            .unwrap_or_else(|_| server_err("build sessions response"));
    }
    builder
        .status(StatusCode::OK)
        .header(axum::http::header::CONTENT_TYPE, "application/json")
        .body(axum::body::Body::from(body))
        .unwrap_or_else(|_| server_err("build sessions response"))
}

/// Detail string of an error response, for per-profile error lists.
async fn response_detail(resp: Response) -> String {
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap_or_default();
    serde_json::from_slice::<Value>(&bytes)
        .ok()
        .and_then(|v| v["detail"].as_str().map(ToOwned::to_owned))
        .unwrap_or_else(|| "profile unavailable".to_owned())
}

/// `GET /api/profiles/sessions` — upstream `get_profiles_sessions`:
/// the read-only cross-profile session list. Each profile's own
/// store is read once, rows are tagged with their owner, merged by
/// the requested order, and windowed with pinned back-fill.
pub async fn get_profiles_sessions(
    State(state): State<DashboardState>,
    uri: Uri,
    headers: HeaderMap,
) -> Response {
    let params = match parse_params(&uri) {
        Ok(params) => params,
        Err(resp) => return resp,
    };
    let now = now_unix_s() as f64;
    let root = root_of(&state);
    let mut errors: Vec<Value> = Vec::new();
    let mut targets: Vec<(String, PathBuf)> = Vec::new();
    if params.profile == "all" {
        for name in profile_names(&root) {
            if name.starts_with('.') {
                continue;
            }
            match profile_home(&state, Some(&name)) {
                Ok(home) => targets.push((serving_profile_name(Some(&name)), home)),
                Err(resp) => {
                    let detail = response_detail(resp).await;
                    errors.push(json!({ "profile": name, "error": detail }));
                }
            }
        }
    } else {
        match profile_home(&state, Some(&params.profile)) {
            Ok(home) => targets.push((serving_profile_name(Some(&params.profile)), home)),
            Err(resp) => return resp,
        }
    }

    let mut merged: Vec<Value> = Vec::new();
    let mut totals: Map<String, Value> = Map::new();
    for (name, home) in &targets {
        let db = state_db_of(home);
        if !db.exists() {
            continue;
        }
        let (include_subagents, effective_exclude) = subagent_scope(
            home,
            &params.source,
            &params.sources,
            &params.exclude_sources,
        );
        let include_list: Vec<String> = match &params.source {
            Some(source) => vec![source.clone()],
            None => params.sources.clone(),
        };
        let include_json = if include_list.is_empty() {
            None
        } else {
            Some(json_array_text(&include_list))
        };
        let exclude_json = if effective_exclude.is_empty() {
            None
        } else {
            Some(json_array_text(&effective_exclude))
        };
        match read_profile_db(
            &db,
            &params,
            include_subagents,
            include_json,
            exclude_json,
            params.per_profile,
        ) {
            Ok(read) => {
                totals.insert(name.clone(), json!(read.total));
                for row in read.rows {
                    merged.push(tag_row(row, name, now));
                }
            }
            Err(detail) => errors.push(json!({ "profile": name, "error": detail })),
        }
    }

    let order_recent = params.order_recent;
    merged.sort_by(|a, b| {
        sort_key(b, order_recent)
            .partial_cmp(&sort_key(a, order_recent))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let offset = usize::try_from(params.offset).unwrap_or(usize::MAX);
    let limit = usize::try_from(params.limit).unwrap_or(usize::MAX);
    let mut window = if params.archived == ArchivedMode::Only && !params.row_filter_active() {
        // Live pins back-fill past the archived cursor; they do not
        // consume positions in it (their total counts archived only).
        let (mut archived_rows, rest) = (Vec::new(), merged);
        let mut pinned_live: Vec<Value> = Vec::new();
        for row in rest {
            if row["archived"] == json!(true) {
                archived_rows.push(row);
            } else if row["pinned"] == json!(true) {
                pinned_live.push(row);
            }
        }
        let mut window = pinned_window(archived_rows, offset, limit);
        window.append(&mut pinned_live);
        window
    } else {
        pinned_window(merged, offset, limit)
    };
    if !params.full {
        for row in &mut window {
            if let Some(object) = row.as_object_mut() {
                object.remove("system_prompt");
                object.remove("model_config");
            }
        }
    }
    let total: i64 = totals.values().filter_map(Value::as_i64).sum();
    let mut payload = Map::new();
    payload.insert("sessions".to_owned(), Value::Array(window));
    payload.insert("total".to_owned(), json!(total));
    payload.insert("profile_totals".to_owned(), Value::Object(totals));
    payload.insert("limit".to_owned(), json!(params.limit));
    payload.insert("offset".to_owned(), json!(params.offset));
    payload.insert("errors".to_owned(), Value::Array(errors));
    payload.insert("storage".to_owned(), json!({}));
    if !params.search_folded.is_empty() {
        payload.insert("search".to_owned(), json!(params.search_folded.clone()));
    }
    conditional_response(&headers, Value::Object(payload))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use std::sync::Arc;

    fn test_state(home: &Path) -> DashboardState {
        Arc::new(crate::state::RuntimeState::new(4242, home.to_path_buf()))
    }

    fn uri(path: &str) -> Uri {
        path.parse().expect("uri")
    }

    // HeaderValue is named by the conditional-GET tests below.
    use axum::http::HeaderValue;
    use serde_json::Value;

    async fn call(
        state: DashboardState,
        path: &str,
        headers: HeaderMap,
    ) -> (StatusCode, HeaderMap, Value) {
        let resp = get_profiles_sessions(State(state), uri(path), headers).await;
        let status = resp.status();
        let out_headers = resp.headers().clone();
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .expect("body bytes");
        let value = if bytes.is_empty() {
            Value::Null
        } else {
            serde_json::from_slice(&bytes).expect("json body")
        };
        (status, out_headers, value)
    }

    fn session_ids(body: &Value) -> Vec<String> {
        body["sessions"]
            .as_array()
            .expect("sessions array")
            .iter()
            .filter_map(|row| row["id"].as_str().map(ToOwned::to_owned))
            .collect()
    }

    struct SeedRow {
        id: &'static str,
        source: &'static str,
        started_at: f64,
        last_activity_at: Option<f64>,
        archived: bool,
        pinned: bool,
        message_count: i64,
        title: Option<&'static str>,
        model_config: Option<&'static str>,
        system_prompt: Option<&'static str>,
        messages: &'static [(&'static str, &'static str, f64)],
    }

    fn seed_db(home: &Path, rows: &[SeedRow]) {
        let holder =
            hermes_store::StoreHolder::open_own_db(&home.join("state.db")).expect("holder");
        holder
            .with_connection(|conn| {
                for row in rows {
                    conn.execute(
                        "INSERT INTO sessions (id, source, started_at, last_activity_at, \
                         archived, pinned, message_count, title, model_config, \
                         system_prompt, tool_call_count) \
                         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, 0)",
                        (
                            row.id,
                            row.source,
                            row.started_at,
                            row.last_activity_at,
                            row.archived as i64,
                            row.pinned as i64,
                            row.message_count,
                            row.title,
                            row.model_config,
                            row.system_prompt,
                        ),
                    )?;
                    for (role, content, ts) in row.messages {
                        conn.execute(
                            "INSERT INTO messages (session_id, role, content, timestamp, active) \
                             VALUES (?1, ?2, ?3, ?4, 1)",
                            (row.id, role, content, ts),
                        )?;
                    }
                }
                Ok(())
            })
            .expect("seed db");
    }

    /// Two profiles with interleaved recency: default holds
    /// d-old/d-new/d-arch/d-cron/d-pin, work holds w-mid/w-new.
    fn seed_two_profiles(root: &Path) -> DashboardState {
        seed_db(
            root,
            &[
                SeedRow {
                    id: "d-old",
                    source: "tui",
                    started_at: 100.0,
                    last_activity_at: Some(1000.0),
                    archived: false,
                    pinned: false,
                    message_count: 2,
                    title: Some("Alpha"),
                    model_config: None,
                    system_prompt: None,
                    messages: &[
                        ("user", "alpha prompt", 900.0),
                        ("assistant", "done", 950.0),
                    ],
                },
                SeedRow {
                    id: "d-new",
                    source: "tui",
                    started_at: 200.0,
                    last_activity_at: Some(4000.0),
                    archived: false,
                    pinned: false,
                    message_count: 2,
                    title: Some("Beta"),
                    model_config: Some("{\"k\":1}"),
                    system_prompt: Some("prompt-body"),
                    messages: &[("user", "beta prompt", 3900.0)],
                },
                SeedRow {
                    id: "d-arch",
                    source: "tui",
                    started_at: 300.0,
                    last_activity_at: Some(5000.0),
                    archived: true,
                    pinned: false,
                    message_count: 2,
                    title: Some("Archived"),
                    model_config: None,
                    system_prompt: None,
                    messages: &[("user", "archived prompt", 4900.0)],
                },
                SeedRow {
                    id: "d-cron",
                    source: "cron",
                    started_at: 400.0,
                    last_activity_at: Some(3000.0),
                    archived: false,
                    pinned: false,
                    message_count: 1,
                    title: None,
                    model_config: None,
                    system_prompt: None,
                    messages: &[("user", "cron prompt", 2900.0)],
                },
                SeedRow {
                    id: "d-pin",
                    source: "tui",
                    started_at: 90.0,
                    last_activity_at: Some(10.0),
                    archived: false,
                    pinned: true,
                    message_count: 1,
                    title: Some("Pinned chat"),
                    model_config: None,
                    system_prompt: None,
                    messages: &[("user", "pinned prompt", 9.0)],
                },
            ],
        );
        let work = root.join("profiles").join("work");
        seed_db(
            &work,
            &[
                SeedRow {
                    id: "w-mid",
                    source: "tui",
                    started_at: 150.0,
                    last_activity_at: Some(2000.0),
                    archived: false,
                    pinned: false,
                    message_count: 3,
                    title: Some("Gamma"),
                    model_config: None,
                    system_prompt: None,
                    messages: &[("user", "gamma prompt", 1900.0)],
                },
                SeedRow {
                    id: "w-new",
                    source: "tui",
                    started_at: 250.0,
                    last_activity_at: Some(6000.0),
                    archived: false,
                    pinned: false,
                    message_count: 1,
                    title: Some("Delta"),
                    model_config: None,
                    system_prompt: None,
                    messages: &[
                        ("user", "delta prompt", 5800.0),
                        ("tool", "needle-tool-payload", 5900.0),
                    ],
                },
            ],
        );
        test_state(root)
    }

    #[tokio::test]
    async fn desktop_aggregate_sessions_preserves_owner_and_pagination() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = seed_two_profiles(dir.path());
        // Global recent order: w-new, d-new, d-cron, w-mid, d-old, d-pin.
        // limit=1&offset=1 must return the global second row (d-new),
        // owned by default; pinned back-fill may append d-pin after it.
        let (status, headers, body) = call(
            state.clone(),
            "/api/profiles/sessions?limit=1&offset=1",
            HeaderMap::new(),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert!(headers.get("etag").is_some(), "etag present: {headers:?}");
        assert_eq!(
            headers.get("cache-control").and_then(|v| v.to_str().ok()),
            Some("no-cache")
        );
        let ids = session_ids(&body);
        assert_eq!(ids.first().map(String::as_str), Some("d-new"), "{body}");
        let first = &body["sessions"][0];
        assert_eq!(first["profile"], "default", "{body}");
        assert_eq!(first["is_default_profile"], true, "{body}");
        assert_eq!(body["total"], 6, "{body}");
        assert_eq!(body["profile_totals"]["default"], 4, "{body}");
        assert_eq!(body["profile_totals"]["work"], 2, "{body}");
        assert_eq!(body["limit"], 1, "{body}");
        assert_eq!(body["offset"], 1, "{body}");
        assert_eq!(body["errors"], json!([]), "{body}");

        // Full page: archived excluded, cron included, work rows tagged.
        let (status, _, body) = call(
            state.clone(),
            "/api/profiles/sessions?limit=20",
            HeaderMap::new(),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let ids = session_ids(&body);
        assert!(!ids.iter().any(|id| id == "d-arch"), "{body}");
        assert!(ids.iter().any(|id| id == "d-cron"), "{body}");
        let work_row = body["sessions"]
            .as_array()
            .expect("sessions")
            .iter()
            .find(|row| row["id"] == "w-new")
            .expect("w-new row");
        assert_eq!(work_row["profile"], "work", "{body}");
        assert_eq!(work_row["is_default_profile"], false, "{body}");
        assert_eq!(ids.first().map(String::as_str), Some("w-new"), "{body}");
    }

    #[tokio::test]
    async fn desktop_aggregate_sessions_conditional_get() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = seed_two_profiles(dir.path());
        let (status, headers, body) = call(
            state.clone(),
            "/api/profiles/sessions?limit=20",
            HeaderMap::new(),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let etag = headers
            .get("etag")
            .expect("etag header")
            .to_str()
            .expect("etag str")
            .to_owned();
        assert!(etag.starts_with('"') && etag.ends_with('"'), "{etag}");

        let mut match_headers = HeaderMap::new();
        match_headers.insert(
            axum::http::header::IF_NONE_MATCH,
            HeaderValue::from_str(&etag).expect("etag header value"),
        );
        let (status, headers2, body2) = call(
            state.clone(),
            "/api/profiles/sessions?limit=20",
            match_headers,
        )
        .await;
        assert_eq!(status, StatusCode::NOT_MODIFIED, "{body2}");
        assert_eq!(body2, Value::Null, "304 body must be empty: {body2}");
        assert_eq!(
            headers2.get("etag").and_then(|v| v.to_str().ok()),
            Some(etag.as_str())
        );
        assert_eq!(
            headers2.get("cache-control").and_then(|v| v.to_str().ok()),
            Some("no-cache")
        );

        // Weak validator form also hits; a foreign validator misses.
        let mut weak = HeaderMap::new();
        weak.insert(
            axum::http::header::IF_NONE_MATCH,
            HeaderValue::from_str(&format!("W/{etag}")).expect("weak etag"),
        );
        let (status, _, _) = call(state.clone(), "/api/profiles/sessions?limit=20", weak).await;
        assert_eq!(status, StatusCode::NOT_MODIFIED);

        let mut miss = HeaderMap::new();
        miss.insert(
            axum::http::header::IF_NONE_MATCH,
            HeaderValue::from_static("\"deadbeef\""),
        );
        let (status, _, body3) = call(state.clone(), "/api/profiles/sessions?limit=20", miss).await;
        assert_eq!(status, StatusCode::OK, "{body3}");
    }

    #[tokio::test]
    async fn desktop_aggregate_sessions_filters_and_validation() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = seed_two_profiles(dir.path());

        // Search folds case, echoes the folded needle, and never
        // matches tool payloads (the needle lives only in a tool row).
        let (status, _, body) = call(
            state.clone(),
            "/api/profiles/sessions?search=NEEDLE",
            HeaderMap::new(),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["total"], 0, "{body}");
        assert_eq!(session_ids(&body), Vec::<String>::new(), "{body}");
        assert_eq!(body["search"], "needle", "{body}");

        let (status, _, body) = call(
            state.clone(),
            "/api/profiles/sessions?search=GAMMA",
            HeaderMap::new(),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(session_ids(&body), vec!["w-mid".to_owned()], "{body}");
        assert_eq!(body["total"], 1, "{body}");
        assert_eq!(body["search"], "gamma", "{body}");

        // Row filters count matches, not the selected page.
        let (status, _, body) = call(
            state.clone(),
            "/api/profiles/sessions?active_before=2500",
            HeaderMap::new(),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["total"], 3, "{body}");

        let (status, _, body) = call(
            state.clone(),
            "/api/profiles/sessions?max_messages=1",
            HeaderMap::new(),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["total"], 3, "{body}");

        // Source scoping.
        let (status, _, body) = call(
            state.clone(),
            "/api/profiles/sessions?source=cron",
            HeaderMap::new(),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(session_ids(&body), vec!["d-cron".to_owned()], "{body}");
        assert_eq!(body["total"], 1, "{body}");

        let (status, _, body) = call(
            state.clone(),
            "/api/profiles/sessions?exclude_sources=cron",
            HeaderMap::new(),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["total"], 5, "{body}");
        assert!(
            !session_ids(&body).iter().any(|id| id == "d-cron"),
            "{body}"
        );

        // Created order sorts by started_at descending.
        let (status, _, body) = call(
            state.clone(),
            "/api/profiles/sessions?order=created&limit=20",
            HeaderMap::new(),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(
            session_ids(&body).first().map(String::as_str),
            Some("d-cron"),
            "{body}"
        );

        // Archived-only: archived window first, live pin appended;
        // the pin does not consume a cursor position in the total.
        let (status, _, body) = call(
            state.clone(),
            "/api/profiles/sessions?archived=only",
            HeaderMap::new(),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(
            session_ids(&body),
            vec!["d-arch".to_owned(), "d-pin".to_owned()],
            "{body}"
        );
        assert_eq!(body["total"], 1, "{body}");

        // Exclude pinned drops the pin and recounts.
        let (status, _, body) = call(
            state.clone(),
            "/api/profiles/sessions?exclude_pinned=true&limit=20",
            HeaderMap::new(),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert!(!session_ids(&body).iter().any(|id| id == "d-pin"), "{body}");
        assert_eq!(body["total"], 5, "{body}");

        // Validation mirrors upstream messages and bounds.
        let (status, _, body) = call(
            state.clone(),
            "/api/profiles/sessions?archived=bogus",
            HeaderMap::new(),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert_eq!(
            body["detail"], "archived must be one of: exclude, only, include",
            "{body}"
        );
        let (status, _, body) = call(
            state.clone(),
            "/api/profiles/sessions?order=bogus",
            HeaderMap::new(),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{body}");
        assert_eq!(
            body["detail"], "order must be one of: created, recent",
            "{body}"
        );
        let (status, _, _) = call(
            state.clone(),
            "/api/profiles/sessions?limit=501",
            HeaderMap::new(),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let (status, _, _) = call(
            state.clone(),
            "/api/profiles/sessions?offset=9223372036854775807&limit=20",
            HeaderMap::new(),
        )
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "offset+limit overflow");
    }

    #[tokio::test]
    async fn desktop_aggregate_sessions_full_and_partial_errors() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state = seed_two_profiles(dir.path());

        // Omit-heavy-fields default; full keeps model_config/prompt.
        let (status, _, body) = call(
            state.clone(),
            "/api/profiles/sessions?profile=default&limit=20",
            HeaderMap::new(),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let dnew = body["sessions"]
            .as_array()
            .expect("sessions")
            .iter()
            .find(|row| row["id"] == "d-new")
            .expect("d-new row");
        assert!(dnew.get("model_config").is_none(), "{body}");
        assert!(dnew.get("system_prompt").is_none(), "{body}");
        assert_eq!(body["profile_totals"]["default"], 4, "{body}");
        assert!(body["profile_totals"].get("work").is_none(), "{body}");

        let (status, _, body) = call(
            state.clone(),
            "/api/profiles/sessions?profile=default&full=true&limit=20",
            HeaderMap::new(),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let dnew = body["sessions"]
            .as_array()
            .expect("sessions")
            .iter()
            .find(|row| row["id"] == "d-new")
            .expect("d-new row");
        assert_eq!(dnew["model_config"], "{\"k\":1}", "{body}");
        assert_eq!(dnew["system_prompt"], "prompt-body", "{body}");

        // A corrupt sibling store is a partial error, not a failure.
        let dir2 = tempfile::tempdir().expect("tempdir");
        let state2 = seed_two_profiles(dir2.path());
        let work_db = dir2.path().join("profiles").join("work").join("state.db");
        std::fs::write(&work_db, b"not a database").expect("corrupt work db");
        let (status, _, body) =
            call(state2, "/api/profiles/sessions?limit=20", HeaderMap::new()).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let errors = body["errors"].as_array().expect("errors array");
        assert_eq!(errors.len(), 1, "{body}");
        assert_eq!(errors[0]["profile"], "work", "{body}");
        assert!(body["profile_totals"].get("work").is_none(), "{body}");
        assert_eq!(body["profile_totals"]["default"], 4, "{body}");
        assert!(
            session_ids(&body).iter().all(|id| id.starts_with("d-")),
            "{body}"
        );
    }
}
