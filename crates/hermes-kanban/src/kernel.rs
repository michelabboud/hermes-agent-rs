//! Task kernel: create/claim/complete/fail/block/unblock and friends.
//!
//! Every transition is a compare-and-swap
//! (`UPDATE ... WHERE id = ? AND status = <expected>`, row-count
//! checked) inside one `BEGIN IMMEDIATE` transaction together with
//! its run-row closing and audit event — Python's `write_txn` + CAS
//! discipline. All methods take an explicit `now` (epoch seconds) so
//! lease/heartbeat behaviour is deterministic under test; chain
//! [`now_unix`](crate::db::now_unix) for wall-clock callers.
//!
//! Semantics mirror `kanban_db.py` where the Python body was read:
//! initial-state resolution, claim parent re-check with demotion,
//! empty-evidence and live-claim completion gates, typed block
//! routing with the recurrence loop breaker, sticky blocks, the
//! unified failure breaker (`max_retries` > dispatcher > 2), and
//! scheduled-wake inside `recompute_ready`.

use rusqlite::{OptionalExtension, Transaction};
use serde_json::json;

use crate::db::{
    EndRun, TASK_COLUMNS, append_event, cap_chars, claim_is_live, claimer_id, current_run_id,
    end_or_synthesize_run, end_run, event_from_row, first_line, has_sticky_block, landing_status,
    latest_review_requested_event, live_claim_blocks, load_task, now_unix, parents_satisfied,
    reclaim_dangling_run_in, resume_status, retry_status_for_run, review_cycle_boundary,
    run_from_row, substantive, task_from_row,
};
use crate::error::{KanbanError, KanbanResult};
use crate::notify::inherit_notify_subs;
use crate::types::{
    BlockKind, Claim, CompleteOpts, CreateTask, DecomposedChild, DryBlockReport, DryCompleteReport,
    DryCreateReport, EditTask, FailureDisposition, RecordFailure, ResolvedProject, ReviewHandoff,
    StoreAttachment, SwarmCreated, SwarmSpec, Task, TaskAttachment, TaskComment, TaskEvent,
    TaskRun, TaskStatus,
};

/// Default claim lease TTL (Python `DEFAULT_CLAIM_TTL_SECONDS`).
pub const DEFAULT_CLAIM_TTL_SECONDS: i64 = 15 * 60;
/// Default consecutive-failure breaker limit (Python dispatch default).
pub const DEFAULT_FAILURE_LIMIT: i64 = 2;
/// Same-kind block/unblock cycles before routing to triage.
pub const BLOCK_RECURRENCE_LIMIT: i64 = 2;
/// A live worker whose heartbeat is older than this is wedged and its
/// expired lease is reclaimed anyway (Python default, 1 h).
pub const CLAIM_HEARTBEAT_MAX_STALE_SECONDS: i64 = 60 * 60;
/// Failure excerpts stored on the task are capped at this many chars.
pub const FAILURE_ERROR_CAP_CHARS: usize = 500;

/// Valid workspace kinds at creation (Python `VALID_WORKSPACE_KINDS`).
const VALID_WORKSPACE_KINDS: [&str; 3] = ["scratch", "worktree", "dir"];
/// Valid reasoning efforts (Python `VALID_REASONING_EFFORTS` + `none`).
const VALID_REASONING_EFFORTS: [&str; 8] = [
    "none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra",
];

/// `YYYY-MM-DD HH:MM` in UTC for an epoch stamp (civil-from-days;
/// Python `_ctx_stamp` renders server-local time — this crate
/// carries no timezone, see `build_worker_context`).
fn format_utc(ts: i64) -> String {
    let days = ts.div_euclid(86_400);
    let secs = ts.rem_euclid(86_400);
    let (hh, mm) = (secs / 3600, (secs % 3600) / 60);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}-{m:02}-{d:02} {hh:02}:{mm:02}")
}

/// `t_<8hex>` task id (Python `_new_task_id`).
fn new_task_id() -> String {
    let hex = uuid::Uuid::new_v4().simple().to_string();
    format!("t_{}", &hex[..8])
}

/// Lowercase-trimmed assignee; empty reads as unassigned (Python
/// `_canonical_assignee`).
fn canonical_assignee(a: Option<&str>) -> Option<String> {
    a.map(|s| s.trim().to_lowercase()).filter(|s| !s.is_empty())
}

/// Reclaim reason a dashboard reassignment records when the caller
/// gives none (Python `reassign_task`).
const DEFAULT_REASSIGN_REASON: &str = "reassign";

/// A worker holds this task right now: assignment must not change
/// under it without a reclaim first.
fn is_claimed_running(task: &Task) -> bool {
    task.claim_lock.is_some() && task.status == TaskStatus::Running
}

/// Validate a completion contract: `local-only`, `OWNER/REPO`, or an
/// exact `https://github.com/OWNER/REPO/pull/N` URL (Python
/// `validate_contract`). Returns the normalized stored form.
pub fn validate_completion_contract(v: Option<&str>) -> KanbanResult<Option<String>> {
    let Some(raw) = v else {
        return Ok(Some("local-only".to_string()));
    };
    let value = raw.trim();
    if value.is_empty() || value == "local-only" {
        return Ok(Some("local-only".to_string()));
    }
    if is_repo_slug(value) || is_pr_url(value) {
        return Ok(Some(value.to_string()));
    }
    Err(KanbanError::InvalidInput(
        "completion_contract must be local-only, OWNER/REPO, or an exact GitHub PR URL".to_string(),
    ))
}

fn is_repo_slug(s: &str) -> bool {
    let mut parts = s.split('/');
    let (Some(owner), Some(name), None) = (parts.next(), parts.next(), parts.next()) else {
        return false;
    };
    !owner.is_empty()
        && !name.is_empty()
        && owner
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
}

fn is_pr_url(s: &str) -> bool {
    let Some(rest) = s.strip_prefix("https://github.com/") else {
        return false;
    };
    let Some((repo, num)) = rest.split_once("/pull/") else {
        return false;
    };
    is_repo_slug(repo)
        && !num.is_empty()
        && num.chars().all(|c| c.is_ascii_digit())
        && !num.starts_with('0')
}

/// Normalize an expected PR head SHA: exactly 40 hex chars -> lowercase.
fn normalize_expected_sha(s: &str) -> KanbanResult<String> {
    let t = s.trim().to_lowercase();
    if t.len() == 40 && t.chars().all(|c| c.is_ascii_hexdigit()) {
        Ok(t)
    } else {
        Err(KanbanError::InvalidInput(format!(
            "pr_expected_head_sha must be 40 hex characters, got {s:?}"
        )))
    }
}

/// Whether an observed head satisfies the recorded expectation:
/// both well-formed (40 hex) and equal after lowercase normalization.
fn observed_matches(expected: &str, observed: Option<&str>) -> bool {
    match observed {
        Some(o) => {
            let t = o.trim().to_lowercase();
            t.len() == 40 && t.chars().all(|c| c.is_ascii_hexdigit()) && t == expected
        }
        None => false,
    }
}

impl crate::db::KanbanDb {
    /// Create a task and return the stored row. Initial status:
    /// `blocked` (if requested) > `triage` (if requested) > `todo`
    /// (any parent not `done`) > `ready` (Python `initial_task_state`).
    pub fn create_task(&self, spec: &CreateTask, now: i64) -> KanbanResult<Task> {
        self.create_task_with_project(spec, None, now)
    }

    /// [`Self::create_task`] with a caller-resolved project link
    /// (upstream `_resolve_project_link`): a resolved project with a
    /// primary repo upgrades a `scratch` request to `worktree`,
    /// anchors the workspace at `<primary_path>/.worktrees/<task-id>`
    /// when no explicit path was given, and defaults the branch to
    /// the deterministic `<slug>/<task-id>[-<title-slug>]` form.
    /// A malformed resolved project refuses by name (upstream drops
    /// an unresolvable link silently; this kernel never does).
    pub fn create_task_with_project(
        &self,
        spec: &CreateTask,
        project: Option<&ResolvedProject>,
        now: i64,
    ) -> KanbanResult<Task> {
        let prep = prepare_create(spec, project)?;
        let title = &prep.title;
        let workspace_kind = &prep.workspace_kind;
        let branch_name = &prep.branch_name;
        let assignee = &prep.assignee;
        let parents = &prep.parents;
        let contract = &prep.contract;
        let pr_url = &prep.pr_url;
        let pr_expected_head_sha = &prep.pr_expected_head_sha;
        let reasoning_effort = &prep.reasoning_effort;
        let skills = &prep.skills;

        // Retry once on the (astronomically unlikely) id collision.
        let mut last_err: Option<KanbanError> = None;
        for _attempt in 0..2 {
            let task_id = new_task_id();
            let eff_workspace_path = effective_workspace_path(spec, project, &task_id);
            let eff_branch_name = branch_name
                .clone()
                .or_else(|| project.map(|p| project_branch_name(&p.slug, &task_id, title)));
            let result = self.write_txn(|tx| {
                self.insert_task(
                    tx,
                    TaskInsert {
                        task_id: &task_id,
                        spec,
                        title,
                        workspace_kind,
                        branch_name: eff_branch_name.as_deref(),
                        assignee: assignee.as_deref(),
                        parents,
                        contract: contract.as_deref(),
                        pr_url: pr_url.as_deref(),
                        pr_expected_head_sha: pr_expected_head_sha.as_deref(),
                        reasoning_effort: reasoning_effort.as_deref(),
                        skills: skills.as_ref(),
                        workspace_path: eff_workspace_path.as_deref(),
                        project_id: prep.project_id.as_deref(),
                        now,
                    },
                )
            });
            match result {
                Ok(task) => return Ok(task),
                Err(e) => {
                    let msg = e.to_string();
                    last_err = Some(e);
                    if !msg.contains("UNIQUE constraint failed") {
                        break;
                    }
                }
            }
        }
        Err(last_err.unwrap_or_else(|| KanbanError::InvalidInput("task creation failed".into())))
    }

    /// Dry-run create: the full validation `create_task` runs
    /// (including project shape, parent existence, and the
    /// idempotency winner) with no task row, link, or event
    /// written. Upstream has no kernel dry-run create (its
    /// dry-runs are CLI `promote`/`dispatch`); this is the kernel
    /// counterpart the tool/CLI dry-run surfaces report from.
    pub fn dry_run_create_task(
        &self,
        spec: &CreateTask,
        project: Option<&ResolvedProject>,
    ) -> KanbanResult<DryCreateReport> {
        let prep = prepare_create(spec, project)?;
        let idempotency_key = spec
            .idempotency_key
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(str::to_string);
        let parents = prep.parents.clone();
        let (existing_task_id, parent_statuses) = self.with_connection(|conn| {
            let existing: Option<String> = match idempotency_key.as_deref() {
                Some(key) => conn
                    .query_row(
                        "SELECT id FROM tasks WHERE idempotency_key = ?1 \
                         AND status != 'archived' ORDER BY created_at DESC LIMIT 1",
                        [key],
                        |row| row.get(0),
                    )
                    .optional()?,
                None => None,
            };
            let mut statuses: Vec<TaskStatus> = Vec::with_capacity(parents.len());
            for pid in &parents {
                let row: Option<(String, Option<String>)> = conn
                    .query_row(
                        "SELECT status, tenant FROM tasks WHERE id = ?1",
                        [pid],
                        |row| Ok((row.get(0)?, row.get(1)?)),
                    )
                    .optional()?;
                let Some((status_raw, _)) = row else {
                    return Err(KanbanError::UnknownParent {
                        parent_id: pid.clone(),
                    });
                };
                statuses.push(
                    TaskStatus::from_db_str(&status_raw)
                        .ok_or_else(|| KanbanError::InvalidStatus(status_raw.clone()))?,
                );
            }
            Ok((existing, statuses))
        })?;
        let initial_status = if spec.initial_blocked {
            TaskStatus::Blocked
        } else if spec.triage {
            TaskStatus::Triage
        } else if parent_statuses.iter().any(|s| *s != TaskStatus::Done) {
            TaskStatus::Todo
        } else {
            TaskStatus::Ready
        };
        Ok(DryCreateReport {
            existing_task_id,
            initial_status,
            workspace_kind: prep.workspace_kind,
            project_id: prep.project_id,
        })
    }
}

/// Validated create inputs shared by the real and dry-run paths.
struct PreparedCreate {
    title: String,
    workspace_kind: String,
    branch_name: Option<String>,
    assignee: Option<String>,
    parents: Vec<String>,
    contract: Option<String>,
    pr_url: Option<String>,
    pr_expected_head_sha: Option<String>,
    reasoning_effort: Option<String>,
    skills: Option<Vec<String>>,
    project_id: Option<String>,
}

/// Full pre-write validation for `create_task` (Python
/// `create_task` checks), including the project-link shape and
/// the scratch-to-worktree upgrade for a resolved project.
fn prepare_create(
    spec: &CreateTask,
    project: Option<&ResolvedProject>,
) -> KanbanResult<PreparedCreate> {
    let title = spec.title.trim().to_string();
    if title.is_empty() {
        return Err(KanbanError::InvalidInput("title is required".into()));
    }
    let mut workspace_kind = spec
        .workspace_kind
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("scratch")
        .to_string();
    if !VALID_WORKSPACE_KINDS.contains(&workspace_kind.as_str()) {
        return Err(KanbanError::InvalidInput(format!(
            "workspace_kind must be one of {VALID_WORKSPACE_KINDS:?}, got {workspace_kind:?}"
        )));
    }
    let branch_name = spec
        .branch_name
        .as_deref()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    if branch_name.is_some() && workspace_kind != "worktree" {
        return Err(KanbanError::InvalidInput(
            "branch_name is only valid for worktree workspaces".into(),
        ));
    }
    // Project link: refuse a malformed resolution by name; upgrade
    // scratch to worktree when the project anchors a primary repo.
    let mut project_id: Option<String> = None;
    if let Some(p) = project {
        if p.id.trim().is_empty() || p.slug.trim().is_empty() {
            return Err(KanbanError::InvalidInput(
                "project link requires a non-empty project id and slug".into(),
            ));
        }
        if let Some(repo) = p.primary_path.as_deref().filter(|s| !s.trim().is_empty())
            && !std::path::Path::new(repo.trim()).is_absolute()
        {
            return Err(KanbanError::InvalidInput(format!(
                "project {:?} primary_path must be an absolute path, got {repo:?}",
                p.id
            )));
        }
        project_id = Some(p.id.trim().to_string());
        if workspace_kind == "scratch"
            && p.primary_path
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty())
        {
            workspace_kind = "worktree".to_string();
        }
    }
    if spec
        .provider_override
        .as_deref()
        .map(str::trim)
        .is_some_and(|s| !s.is_empty())
        && spec
            .model_override
            .as_deref()
            .map(str::trim)
            .is_none_or(|s| s.is_empty())
    {
        return Err(KanbanError::InvalidInput(
            "provider_override requires a model_override".into(),
        ));
    }
    let reasoning_effort = match spec.reasoning_effort.as_deref() {
        None => None,
        Some(r) => {
            let v = r.trim().to_lowercase();
            if v.is_empty() {
                None
            } else if VALID_REASONING_EFFORTS.contains(&v.as_str()) {
                Some(v)
            } else {
                return Err(KanbanError::InvalidInput(format!(
                    "reasoning_effort must be one of {VALID_REASONING_EFFORTS:?}, got {r:?}"
                )));
            }
        }
    };
    let contract = validate_completion_contract(spec.completion_contract.as_deref())?;
    let pr_url = spec
        .pr_url
        .as_deref()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let pr_expected_head_sha = match spec.pr_expected_head_sha.as_deref() {
        None => None,
        Some(s) if s.trim().is_empty() => None,
        Some(s) => {
            if pr_url.is_none() {
                return Err(KanbanError::InvalidInput(
                    "pr_expected_head_sha requires pr_url".into(),
                ));
            }
            Some(normalize_expected_sha(s)?)
        }
    };
    let skills: Option<Vec<String>> = spec.skills.as_ref().map(|list| {
        list.iter()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect()
    });
    if let Some(list) = &skills
        && list.iter().any(|s| s.contains(','))
    {
        return Err(KanbanError::InvalidInput(
            "skills entries must not contain commas".into(),
        ));
    }
    let assignee = canonical_assignee(spec.assignee.as_deref());
    let parents: Vec<String> = spec
        .parents
        .iter()
        .map(|p| p.trim().to_string())
        .filter(|p| !p.is_empty())
        .collect();
    Ok(PreparedCreate {
        title,
        workspace_kind,
        branch_name,
        assignee,
        parents,
        contract,
        pr_url,
        pr_expected_head_sha,
        reasoning_effort,
        skills,
        project_id,
    })
}

/// Explicit workspace path wins; a resolved project with a primary
/// repo anchors `<repo>/.worktrees/<task-id>` (upstream).
fn effective_workspace_path(
    spec: &CreateTask,
    project: Option<&ResolvedProject>,
    task_id: &str,
) -> Option<String> {
    if let Some(p) = spec
        .workspace_path
        .as_deref()
        .filter(|s| !s.trim().is_empty())
    {
        return Some(p.to_string());
    }
    let repo = project?
        .primary_path
        .as_deref()
        .filter(|s| !s.trim().is_empty())?;
    Some(
        std::path::Path::new(repo.trim())
            .join(".worktrees")
            .join(task_id)
            .to_string_lossy()
            .into_owned(),
    )
}

/// Deterministic project branch (upstream `branch_name_for`):
/// `<slug>/<task-id>[-<title-slug>]`, title slug capped at 40 chars.
fn project_branch_name(slug: &str, task_id: &str, title: &str) -> String {
    let base = format!("{}/{}", slug.trim(), task_id);
    let mut tslug = String::with_capacity(title.len());
    for c in title.trim().to_lowercase().chars() {
        if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
            tslug.push(c);
        } else {
            tslug.push('-');
        }
    }
    let tslug = tslug.trim_matches('-');
    let tslug: String = tslug.chars().take(40).collect();
    let tslug = tslug.trim_matches('-');
    if tslug.is_empty() {
        base
    } else {
        format!("{base}-{tslug}")
    }
}

/// Resolve a project id or slug from a profile `projects.db`
/// (upstream `projects_db.get_project`: id first, then slug),
/// read-only. A missing file or row resolves to `Ok(None)` —
/// callers refuse by name; this never creates the file. A blank
/// `primary_path` reads as `None`.
pub fn resolve_project_link(
    projects_db_path: &std::path::Path,
    id_or_slug: &str,
) -> KanbanResult<Option<ResolvedProject>> {
    let needle = id_or_slug.trim();
    if needle.is_empty() || !projects_db_path.exists() {
        return Ok(None);
    }
    let conn = rusqlite::Connection::open_with_flags(
        projects_db_path,
        rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY,
    )?;
    let row: Option<(String, String, Option<String>)> = conn
        .query_row(
            "SELECT id, slug, primary_path FROM projects WHERE id = ?1",
            [needle],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
        )
        .optional()?;
    let row = match row {
        Some(r) => Some(r),
        None => conn
            .query_row(
                "SELECT id, slug, primary_path FROM projects WHERE slug = ?1",
                [needle.to_lowercase()],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )
            .optional()?,
    };
    Ok(row.map(|(id, slug, primary_path)| ResolvedProject {
        id,
        slug,
        primary_path: primary_path.filter(|s| !s.trim().is_empty()),
    }))
}

/// One row of a profile `projects.db` projected for board scoping
/// (upstream `plugin_api.list_kanban_projects`): nullable display
/// columns read as empty strings, mirroring Python's `or ""`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoardProject {
    pub id: String,
    pub slug: String,
    pub name: String,
    pub primary_path: String,
    pub icon: String,
    pub color: String,
    pub archived: bool,
}

/// List projects from a profile `projects.db`, read-only (upstream
/// `projects_db.list_projects` projection): archived rows are
/// filtered unless `include_archived`, ordered by `created_at`
/// then `id`. A missing file lists as empty and is never created;
/// a symlinked file is refused by name. The projects owner keeps
/// the table and its migrations — this kernel never creates or
/// alters it, so a legacy db missing optional columns surfaces
/// the SQLite error instead of being silently migrated here.
pub fn list_board_projects(
    db_path: &std::path::Path,
    include_archived: bool,
) -> KanbanResult<Vec<BoardProject>> {
    match db_path.symlink_metadata() {
        Ok(md) if md.file_type().is_symlink() => {
            return Err(KanbanError::InvalidInput(format!(
                "refusing symlinked projects.db at {}",
                db_path.display()
            )));
        }
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(KanbanError::Io(e)),
    }
    let conn =
        rusqlite::Connection::open_with_flags(db_path, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)?;
    let mut stmt = conn.prepare(
        "SELECT id, slug, name, COALESCE(primary_path, ''), COALESCE(icon, ''), \
         COALESCE(color, ''), archived FROM projects \
         WHERE (?1 OR archived = 0) ORDER BY created_at ASC, id ASC",
    )?;
    let rows = stmt.query_map([include_archived as i64], |row| {
        Ok(BoardProject {
            id: row.get(0)?,
            slug: row.get(1)?,
            name: row.get(2)?,
            primary_path: row.get(3)?,
            icon: row.get(4)?,
            color: row.get(5)?,
            archived: row.get::<_, i64>(6)? != 0,
        })
    })?;
    let mut projects = Vec::new();
    for project in rows {
        projects.push(project?);
    }
    Ok(projects)
}

/// Borrowed parameters for one `insert_task` call.
struct TaskInsert<'a> {
    task_id: &'a str,
    spec: &'a CreateTask,
    title: &'a str,
    workspace_kind: &'a str,
    branch_name: Option<&'a str>,
    assignee: Option<&'a str>,
    parents: &'a [String],
    contract: Option<&'a str>,
    pr_url: Option<&'a str>,
    pr_expected_head_sha: Option<&'a str>,
    reasoning_effort: Option<&'a str>,
    skills: Option<&'a Vec<String>>,
    workspace_path: Option<&'a str>,
    project_id: Option<&'a str>,
    now: i64,
}

impl crate::db::KanbanDb {
    /// Insert + links + `created` event inside the caller's txn.
    /// Idempotency and parent validation happen here, under the lock.
    #[allow(clippy::too_many_lines)]
    fn insert_task(&self, tx: &Transaction<'_>, ins: TaskInsert<'_>) -> KanbanResult<Task> {
        let spec = ins.spec;
        // Idempotency: an existing non-archived task with the key wins.
        if let Some(key) = spec
            .idempotency_key
            .as_deref()
            .filter(|s| !s.trim().is_empty())
        {
            let existing: Option<String> = tx
                .query_row(
                    "SELECT id FROM tasks WHERE idempotency_key = ?1 AND status != 'archived' \
                     ORDER BY created_at DESC LIMIT 1",
                    [key],
                    |row| row.get(0),
                )
                .optional()?;
            if let Some(id) = existing
                && let Some(task) = load_task(tx, &id)?
            {
                return Ok(task);
            }
        }
        // Validate parents; resolve tenant inheritance (first parent wins).
        let mut tenant = spec.tenant.clone();
        let mut parent_statuses: Vec<TaskStatus> = Vec::new();
        for pid in ins.parents {
            let row: Option<(String, Option<String>)> = tx
                .query_row(
                    "SELECT status, tenant FROM tasks WHERE id = ?1",
                    [pid],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )
                .optional()?;
            let Some((status_raw, p_tenant)) = row else {
                return Err(KanbanError::UnknownParent {
                    parent_id: pid.clone(),
                });
            };
            let status = TaskStatus::from_db_str(&status_raw)
                .ok_or_else(|| KanbanError::InvalidStatus(status_raw.clone()))?;
            if tenant.is_none() && p_tenant.is_some() {
                tenant = p_tenant;
            }
            parent_statuses.push(status);
        }
        // Initial state (Python initial_task_state): note `!= done`
        // here — an archived parent still parks the child at create.
        let status = if spec.initial_blocked {
            TaskStatus::Blocked
        } else if spec.triage {
            TaskStatus::Triage
        } else if parent_statuses.iter().any(|s| *s != TaskStatus::Done) {
            TaskStatus::Todo
        } else {
            TaskStatus::Ready
        };
        let skills_text = ins
            .skills
            .map(|list| serde_json::to_string(list).unwrap_or_else(|_| "[]".to_string()));
        tx.execute(
            "INSERT INTO tasks (id, title, body, assignee, status, priority, created_by, \
                created_at, workspace_kind, workspace_path, branch_name, tenant, \
                idempotency_key, max_runtime_seconds, skills, max_retries, model_override, \
                provider_override, reasoning_effort, goal_mode, goal_max_turns, session_id, \
                completion_contract, pr_url, pr_expected_head_sha, project_id) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, \
                     ?16, ?17, ?18, ?19, ?20, ?21, ?22, ?23, ?24, ?25, ?26)",
            rusqlite::params![
                ins.task_id,
                ins.title,
                spec.body,
                ins.assignee,
                status.as_str(),
                spec.priority,
                spec.created_by,
                ins.now,
                ins.workspace_kind,
                ins.workspace_path,
                ins.branch_name,
                tenant,
                spec.idempotency_key,
                spec.max_runtime_seconds,
                skills_text,
                spec.max_retries,
                spec.model_override
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty()),
                spec.provider_override
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty()),
                ins.reasoning_effort,
                spec.goal_mode as i64,
                spec.goal_max_turns,
                spec.session_id,
                ins.contract,
                ins.pr_url,
                ins.pr_expected_head_sha,
                ins.project_id,
            ],
        )?;
        for pid in ins.parents {
            tx.execute(
                "INSERT OR IGNORE INTO task_links (parent_id, child_id) VALUES (?1, ?2)",
                rusqlite::params![pid, ins.task_id],
            )?;
        }
        append_event(
            tx,
            ins.task_id,
            "created",
            Some(json!({
                "assignee": ins.assignee,
                "status": status.as_str(),
                "parents": ins.parents,
                "workspace_kind": ins.workspace_kind,
                "workspace_path": ins.workspace_path,
                "project_id": ins.project_id,
                "goal_mode": spec.goal_mode.then_some(true),
            })),
            None,
            ins.now,
        )?;
        if status == TaskStatus::Blocked {
            append_event(
                tx,
                ins.task_id,
                "blocked",
                Some(json!({"reason": "initial_status", "status": "blocked"})),
                None,
                ins.now,
            )?;
        }
        if status == TaskStatus::Todo
            && let Some(gating) = ins
                .parents
                .iter()
                .zip(parent_statuses.iter())
                .find(|(_, s)| **s != TaskStatus::Done)
                .map(|(p, _)| p.clone())
        {
            append_event(
                tx,
                ins.task_id,
                "dependency_wait",
                Some(json!({"reason": "parent_not_done", "parent": gating})),
                None,
                ins.now,
            )?;
        }
        let parent_refs: Vec<&str> = ins.parents.iter().map(String::as_str).collect();
        inherit_notify_subs(tx, ins.task_id, &parent_refs, ins.now)?;
        load_task(tx, ins.task_id)?.ok_or_else(|| {
            KanbanError::InvalidInput(format!("task {} vanished after insert", ins.task_id))
        })
    }

    /// `(parent_id, status)` for every direct parent still open
    /// (claim/refusal diagnostics; Python `unsatisfied_parents`).
    pub fn unsatisfied_parents(&self, task_id: &str) -> KanbanResult<Vec<(String, String)>> {
        self.with_connection(|conn| crate::db::unsatisfied_parents(conn, task_id))
    }

    /// Load one task by id (`None` when absent).
    pub fn get_task(&self, task_id: &str) -> KanbanResult<Option<Task>> {
        self.with_connection(|conn| load_task(conn, task_id))
    }

    /// List tasks (optionally one status), priority DESC then oldest first.
    pub fn list_tasks(
        &self,
        status: Option<TaskStatus>,
        limit: Option<usize>,
    ) -> KanbanResult<Vec<Task>> {
        self.with_connection(|conn| {
            let sql = format!(
                "SELECT {TASK_COLUMNS} FROM tasks \
                 WHERE (?1 IS NULL OR status = ?1) \
                 ORDER BY priority DESC, created_at ASC, id ASC LIMIT ?2"
            );
            let mut stmt = conn.prepare(&sql)?;
            let mut rows = stmt.query(rusqlite::params![
                status.map(|s| s.as_str()),
                limit.map(|l| l as i64).unwrap_or(-1),
            ])?;
            let mut out = Vec::new();
            while let Some(row) = rows.next()? {
                match task_from_row(row) {
                    Ok(t) => out.push(t),
                    Err(e) => return Err(crate::db::map_task_err("", e)),
                }
            }
            Ok(out)
        })
    }

    /// Count tasks in one status (dispatcher concurrency accounting).
    pub fn count_status(&self, status: TaskStatus) -> KanbanResult<i64> {
        self.with_connection(|conn| {
            Ok(conn.query_row(
                "SELECT COUNT(*) FROM tasks WHERE status = ?1",
                [status.as_str()],
                |row| row.get(0),
            )?)
        })
    }

    /// Audit events for one task, oldest first.
    pub fn list_events(&self, task_id: &str) -> KanbanResult<Vec<TaskEvent>> {
        self.with_connection(|conn| {
            let mut stmt = conn.prepare(
                "SELECT id, task_id, run_id, kind, payload, created_at FROM task_events \
                 WHERE task_id = ?1 ORDER BY id ASC",
            )?;
            let mut rows = stmt.query([task_id])?;
            let mut out = Vec::new();
            while let Some(row) = rows.next()? {
                out.push(event_from_row(row)?);
            }
            Ok(out)
        })
    }

    /// Attempt history (`task_runs`) for one task, oldest first.
    pub fn list_runs(&self, task_id: &str) -> KanbanResult<Vec<TaskRun>> {
        self.with_connection(|conn| {
            let mut stmt = conn.prepare(
                "SELECT id, task_id, profile, step_key, status, claim_lock, claim_expires, \
                    worker_pid, worker_started_at, max_runtime_seconds, last_heartbeat_at, \
                    started_at, ended_at, outcome, summary, metadata, error \
                 FROM task_runs WHERE task_id = ?1 ORDER BY id ASC",
            )?;
            let mut rows = stmt.query([task_id])?;
            let mut out = Vec::new();
            while let Some(row) = rows.next()? {
                out.push(run_from_row(row)?);
            }
            Ok(out)
        })
    }

    /// Newest run row for one task, if any (Python `latest_run`).
    pub fn latest_run(&self, task_id: &str) -> KanbanResult<Option<TaskRun>> {
        self.with_connection(|conn| {
            let mut stmt = conn.prepare(
                "SELECT id, task_id, profile, step_key, status, claim_lock, claim_expires, \
                    worker_pid, worker_started_at, max_runtime_seconds, last_heartbeat_at, \
                    started_at, ended_at, outcome, summary, metadata, error \
                 FROM task_runs WHERE task_id = ?1 ORDER BY id DESC LIMIT 1",
            )?;
            let mut rows = stmt.query([task_id])?;
            match rows.next()? {
                Some(row) => Ok(Some(run_from_row(row)?)),
                None => Ok(None),
            }
        })
    }

    /// Record the metadata row (+ `attached` event) for a blob the
    /// caller already wrote under the per-task attachments dir
    /// (Python `add_attachment`). The task must exist.
    pub fn store_attachment(
        &self,
        task_id: &str,
        att: &StoreAttachment<'_>,
        now: i64,
    ) -> KanbanResult<i64> {
        let StoreAttachment {
            filename,
            stored_path,
            content_type,
            size,
            uploaded_by,
        } = *att;
        if filename.trim().is_empty() {
            return Err(KanbanError::InvalidInput(
                "attachment filename is required".into(),
            ));
        }
        if stored_path.trim().is_empty() {
            return Err(KanbanError::InvalidInput(
                "attachment stored_path is required".into(),
            ));
        }
        let filename = filename.trim().to_string();
        self.write_txn(|tx| {
            if load_task(tx, task_id)?.is_none() {
                return Err(KanbanError::InvalidInput(format!("unknown task {task_id}")));
            }
            tx.execute(
                "INSERT INTO task_attachments \
                    (task_id, filename, stored_path, content_type, size, uploaded_by, created_at) \
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                rusqlite::params![
                    task_id,
                    filename,
                    stored_path,
                    content_type,
                    size,
                    uploaded_by,
                    now
                ],
            )?;
            let id = tx.last_insert_rowid();
            append_event(
                tx,
                task_id,
                "attached",
                Some(json!({"filename": filename, "size": size, "by": uploaded_by})),
                None,
                now,
            )?;
            Ok(id)
        })
    }

    /// All attachments for one task, oldest first (Python
    /// `list_attachments`).
    pub fn list_attachments(&self, task_id: &str) -> KanbanResult<Vec<TaskAttachment>> {
        self.with_connection(|conn| {
            let mut stmt = conn.prepare(&format!(
                "SELECT {ATTACHMENT_COLUMNS} FROM task_attachments WHERE task_id = ?1 \
                 ORDER BY created_at ASC, id ASC"
            ))?;
            let mut rows = stmt.query([task_id])?;
            let mut out = Vec::new();
            while let Some(row) = rows.next()? {
                out.push(attachment_from_row(row)?);
            }
            Ok(out)
        })
    }

    /// One attachment row by id, or `None` when absent (Python
    /// `get_attachment`). Same columns and mapping as
    /// [`Self::list_attachments`].
    pub fn get_attachment(&self, id: i64) -> KanbanResult<Option<TaskAttachment>> {
        self.with_connection(|conn| {
            Ok(conn
                .query_row(
                    &format!("SELECT {ATTACHMENT_COLUMNS} FROM task_attachments WHERE id = ?1"),
                    [id],
                    attachment_from_row,
                )
                .optional()?)
        })
    }

    /// Delete one attachment row and append its `attachment_removed`
    /// event in a single transaction (the row half of Python
    /// `delete_attachment`). Returns the removed row and whether no
    /// other row still refers to its `stored_path` — `true` means the
    /// caller may unlink the blob. `None` when the id is absent (no
    /// event is written). The blob itself is never touched here:
    /// unlinking belongs to the caller's confined file service, which
    /// must act only after this commit.
    pub fn remove_attachment_row(
        &self,
        id: i64,
        now: i64,
    ) -> KanbanResult<Option<(TaskAttachment, bool)>> {
        self.write_txn(|tx| {
            let Some(att) = tx
                .query_row(
                    &format!("SELECT {ATTACHMENT_COLUMNS} FROM task_attachments WHERE id = ?1"),
                    [id],
                    attachment_from_row,
                )
                .optional()?
            else {
                return Ok(None);
            };
            tx.execute("DELETE FROM task_attachments WHERE id = ?1", [id])?;
            let still_referenced: bool = tx.query_row(
                "SELECT EXISTS(SELECT 1 FROM task_attachments WHERE stored_path = ?1)",
                [&att.stored_path],
                |row| row.get(0),
            )?;
            append_event(
                tx,
                &att.task_id,
                "attachment_removed",
                Some(json!({"filename": att.filename})),
                None,
                now,
            )?;
            Ok(Some((att, !still_referenced)))
        })
    }

    /// Tool-level heartbeat (Python `heartbeat_claim` + `heartbeat_worker`
    /// composed by the `kanban_heartbeat` tool): stamp liveness on the
    /// task and its active run, extend the lease by the default TTL,
    /// and append a `heartbeat` event. Unlike the claim-lock-keyed
    /// kernel heartbeat, this keys on `running` status alone — the
    /// tool layer in this build carries no worker claim identity
    /// (see the crate docs deviation note). Returns `false` when the
    /// task is unknown or not `running`.
    pub fn heartbeat_task(
        &self,
        task_id: &str,
        note: Option<&str>,
        now: i64,
    ) -> KanbanResult<bool> {
        let expires = now + DEFAULT_CLAIM_TTL_SECONDS;
        self.write_txn(|tx| {
            let n = tx.execute(
                "UPDATE tasks SET last_heartbeat_at = ?1, claim_expires = ?2 \
                 WHERE id = ?3 AND status = 'running'",
                rusqlite::params![now, expires, task_id],
            )?;
            if n != 1 {
                return Ok(false);
            }
            let run_id = current_run_id(tx, task_id)?;
            if let Some(rid) = run_id {
                tx.execute(
                    "UPDATE task_runs SET last_heartbeat_at = ?1, claim_expires = ?2 \
                     WHERE id = ?3",
                    rusqlite::params![now, expires, rid],
                )?;
            }
            let payload = note.filter(|n| !n.is_empty()).map(|n| json!({"note": n}));
            append_event(tx, task_id, "heartbeat", payload, run_id, now)?;
            Ok(true)
        })
    }

    /// The pre-formatted worker context for one task (Python
    /// `build_worker_context` via `kanban_db_context`): header, body,
    /// attachments, prior attempts, done-parent handoffs, the
    /// assignee's recent work, and the comment thread — tail-capped
    /// and char-capped. Deviations from Python: stamps render in UTC
    /// (Python renders server-local time; this crate carries no
    /// timezone), and the env-derived "Terminal timeout" header line
    /// is omitted (no environment reads in this crate).
    pub fn build_worker_context(&self, task_id: &str, now: i64) -> KanbanResult<String> {
        const MAX_PRIOR_ATTEMPTS: usize = 10;
        const MAX_COMMENTS: usize = 30;
        const MAX_FIELD_CHARS: usize = 4 * 1024;
        const MAX_BODY_CHARS: usize = 8 * 1024;
        const MAX_COMMENT_CHARS: usize = 2 * 1024;

        fn relative_age(ts: Option<i64>, now: i64) -> String {
            let Some(ts) = ts else { return String::new() };
            let delta = now - ts;
            if delta < 60 {
                "just now".to_string()
            } else if delta < 3600 {
                format!("{}m ago", delta / 60)
            } else if delta < 86400 {
                format!("{}h ago", delta / 3600)
            } else {
                format!("{}d ago", delta / 86400)
            }
        }

        fn ctx_cap(s: Option<&str>, limit: usize) -> String {
            let Some(s) = s else { return String::new() };
            let s = s.trim();
            if s.chars().count() <= limit {
                return s.to_string();
            }
            let kept: String = s.chars().take(limit).collect();
            format!(
                "{kept}… [truncated, {} chars omitted]",
                s.chars().count() - limit
            )
        }

        fn stamp(ts: i64, now: i64) -> String {
            let disp = format_utc(ts);
            let age = relative_age(Some(ts), now);
            if age.is_empty() {
                disp
            } else {
                format!("{disp}, {age}")
            }
        }

        fn metadata_line(metadata: Option<&str>) -> Option<String> {
            let raw = metadata?;
            if raw.is_empty() {
                return None;
            }
            let rendered = match serde_json::from_str::<serde_json::Value>(raw) {
                Ok(v) => v.to_string(),
                Err(_) => raw.to_string(),
            };
            Some(format!(
                "_metadata_: `{}`",
                ctx_cap(Some(&rendered), MAX_FIELD_CHARS)
            ))
        }

        fn tail<'a, T>(items: &'a [T], cap: usize, noun: &str) -> (&'a [T], Option<String>) {
            let omitted = items.len().saturating_sub(cap);
            if omitted == 0 {
                (items, None)
            } else {
                (
                    &items[items.len() - cap..],
                    Some(format!(
                        "_({omitted} earlier {noun}{} omitted; showing most recent {cap})_",
                        if omitted == 1 { "" } else { "s" }
                    )),
                )
            }
        }

        let Some(task) = self.get_task(task_id)? else {
            return Err(KanbanError::InvalidInput(format!("unknown task {task_id}")));
        };
        let mut lines: Vec<String> = Vec::new();
        // Header.
        lines.push(format!("# Kanban task {}: {}", task.id, task.title));
        lines.push(String::new());
        lines.push(format!(
            "Assignee: {}",
            task.assignee.as_deref().unwrap_or("(unassigned)")
        ));
        lines.push(format!("Status:   {}", task.status.as_str()));
        if let Some(tenant) = task.tenant.as_deref() {
            lines.push(format!("Tenant:   {tenant}"));
        }
        lines.push(format!(
            "Workspace: {} @ {}",
            task.workspace_kind,
            task.workspace_path.as_deref().unwrap_or("(unresolved)")
        ));
        if let Some(max_runtime) = task.max_runtime_seconds {
            lines.push(format!("Max runtime: {max_runtime}s"));
        }
        if let Some(branch) = task.branch_name.as_deref() {
            lines.push(format!("Branch:   {branch}"));
        }
        lines.push(String::new());
        if let Some(body) = task.body.as_deref()
            && !body.trim().is_empty()
        {
            lines.push("## Body".to_string());
            lines.push(ctx_cap(Some(body), MAX_BODY_CHARS));
            lines.push(String::new());
        }
        // Attachments.
        let attachments = self.list_attachments(task_id)?;
        if !attachments.is_empty() {
            lines.push("## Attachments".to_string());
            lines.push(
                "Files attached to this task. Read them with the file/terminal \
                 tools at the absolute paths below:"
                    .to_string(),
            );
            for att in &attachments {
                let size_kb = if att.size > 0 {
                    (att.size + 1023) / 1024
                } else {
                    0
                };
                let size_str = if size_kb > 0 {
                    format!(", {size_kb} KB")
                } else {
                    String::new()
                };
                let ctype = att
                    .content_type
                    .as_ref()
                    .map(|c| format!(", {c}"))
                    .unwrap_or_default();
                lines.push(format!(
                    "- `{}`{ctype}{size_str} → `{}`",
                    att.filename, att.stored_path
                ));
            }
            lines.push(String::new());
        }
        // Prior attempts.
        let runs = self.list_runs(task_id)?;
        let prior: Vec<&TaskRun> = runs.iter().filter(|r| r.ended_at.is_some()).collect();
        let (shown, omitted_note) = tail(&prior, MAX_PRIOR_ATTEMPTS, "attempt");
        if !shown.is_empty() {
            lines.push("## Prior attempts on this task".to_string());
            if let Some(note) = omitted_note {
                lines.push(note);
            }
            let first_shown_idx = prior.len() - shown.len() + 1;
            for (offset, run) in shown.iter().enumerate() {
                let profile = run.profile.as_deref().unwrap_or("(unknown)");
                let outcome = run.outcome.as_deref().unwrap_or(run.status.as_str());
                lines.push(format!(
                    "### Attempt {} — {outcome} ({profile}, {})",
                    first_shown_idx + offset,
                    stamp(run.started_at, now)
                ));
                if run.summary.as_deref().is_some_and(|s| !s.trim().is_empty()) {
                    lines.push(ctx_cap(run.summary.as_deref(), MAX_FIELD_CHARS));
                }
                if run.error.as_deref().is_some_and(|s| !s.trim().is_empty()) {
                    lines.push(format!(
                        "_error_: {}",
                        ctx_cap(run.error.as_deref(), MAX_FIELD_CHARS)
                    ));
                }
                if let Some(meta) = metadata_line(run.metadata.as_deref()) {
                    lines.push(meta);
                }
                lines.push(String::new());
            }
        }
        // Done-parent handoffs.
        let mut parent_ids = self.parent_ids(task_id)?;
        parent_ids.sort();
        let mut wrote_header = false;
        for pid in &parent_ids {
            let Some(pt) = self.get_task(pid)? else {
                continue;
            };
            if pt.status != TaskStatus::Done {
                continue;
            }
            let parent_runs = self.list_runs(pid)?;
            let run = parent_runs
                .iter()
                .filter(|r| r.outcome.as_deref() == Some("completed"))
                .max_by_key(|r| r.started_at);
            if !wrote_header {
                lines.push("## Parent task results".to_string());
                lines.push(
                    "_Handoffs from upstream tasks, captured when each parent \
                     completed (see age below). These are point-in-time \
                     snapshots, not live state — if a result drives your \
                     current work and it's not recent, re-verify against the \
                     source before acting on it as current._"
                        .to_string(),
                );
                wrote_header = true;
            }
            let done_ts = run.and_then(|r| r.ended_at).or(pt.completed_at);
            let age = relative_age(done_ts, now);
            lines.push(if age.is_empty() {
                format!("### {pid}")
            } else {
                format!("### {pid} (completed {age})")
            });
            if let Some(summary) = run.and_then(|r| r.summary.as_deref())
                && !summary.trim().is_empty()
            {
                lines.push(ctx_cap(Some(summary), MAX_FIELD_CHARS));
                if let Some(meta) = metadata_line(run.and_then(|r| r.metadata.as_deref())) {
                    lines.push(meta);
                }
                continue;
            }
            if let Some(result) = pt.result.as_deref() {
                lines.push(ctx_cap(Some(result), MAX_FIELD_CHARS));
            } else {
                lines.push("(no result recorded)".to_string());
            }
            if let Some(meta) = metadata_line(run.and_then(|r| r.metadata.as_deref())) {
                lines.push(meta);
            }
        }
        // Assignee role history.
        if let Some(assignee) = task.assignee.as_deref() {
            let rows = self.with_connection(|conn| {
                let mut stmt = conn.prepare(
                    "SELECT t.id, t.title, r.summary, r.ended_at \
                     FROM task_runs r JOIN tasks t ON r.task_id = t.id \
                     WHERE r.profile = ?1 AND r.task_id != ?2 \
                       AND r.outcome = 'completed' \
                     ORDER BY r.ended_at DESC LIMIT 5",
                )?;
                let mut rows = stmt.query(rusqlite::params![assignee, task_id])?;
                let mut out = Vec::new();
                while let Some(row) = rows.next()? {
                    out.push((
                        row.get::<_, String>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, Option<String>>(2)?,
                        row.get::<_, Option<i64>>(3)?,
                    ));
                }
                Ok(out)
            })?;
            if !rows.is_empty() {
                lines.push(format!("## Recent work by @{assignee}"));
                for (rid, title, summary, ended_at) in &rows {
                    let first = first_line(summary.as_deref(), 200);
                    let first = if first.is_empty() {
                        "(no summary)"
                    } else {
                        &first
                    };
                    lines.push(format!(
                        "- {rid} — {title} ({}): {first}",
                        stamp(ended_at.unwrap_or(0), now)
                    ));
                }
                lines.push(String::new());
            }
        }
        // Comment thread.
        let comments = self.list_comments(task_id)?;
        let (shown_comments, comments_note) = tail(&comments, MAX_COMMENTS, "comment");
        if !shown_comments.is_empty() {
            lines.push("## Comment thread".to_string());
            if let Some(note) = comments_note {
                lines.push(note);
            }
            for c in shown_comments {
                let safe_author = c.author.replace('`', "");
                lines.push(format!(
                    "comment from worker `{safe_author}` at {}:",
                    stamp(c.created_at, now)
                ));
                lines.push(ctx_cap(Some(&c.body), MAX_COMMENT_CHARS));
            }
        }
        Ok(lines.join("\n").trim_end().to_string() + "\n")
    }

    /// Add a dependency edge `parent -> child` (idempotent).
    /// Parents must exist (`UnknownParent`); an unknown child is
    /// `InvalidInput`. Refuses self-links. A `ready` child gated by
    /// a non-terminal parent is demoted back to `todo` with a
    /// `dependency_wait` event (Python `link_tasks`). Returns
    /// whether the edge was newly inserted.
    pub fn link_tasks(&self, parent_id: &str, child_id: &str) -> KanbanResult<bool> {
        self.link_tasks_at(parent_id, child_id, now_unix())
    }

    /// [`Self::link_tasks`] at an explicit clock reading.
    pub fn link_tasks_at(&self, parent_id: &str, child_id: &str, now: i64) -> KanbanResult<bool> {
        if parent_id == child_id {
            return Err(KanbanError::InvalidInput(
                "a task cannot be its own parent".into(),
            ));
        }
        self.write_txn(|tx| {
            let parent = load_task(tx, parent_id)?.ok_or_else(|| KanbanError::UnknownParent {
                parent_id: parent_id.to_string(),
            })?;
            let child = load_task(tx, child_id)?.ok_or_else(|| {
                KanbanError::InvalidInput(format!("unknown child task {child_id}"))
            })?;
            let edge = link_edge_in(tx, &parent, &child, false, now)?;
            Ok(edge.inserted)
        })
    }

    /// Dashboard edge creation (Python `link_tasks` as the dashboard
    /// calls it, with `_would_cycle`). Every check runs inside the
    /// one write transaction, before insertion, and refuses with the
    /// upstream message as [`KanbanError::InvalidInput`]: self-link
    /// (`a task cannot depend on itself`), missing ids
    /// (`unknown task(s): <ids>`), a running child
    /// (`cannot link <parent> -> <child>: child is already running`)
    /// and a cycle — the child can already reach the parent
    /// (`linking <parent> -> <child> would create a cycle`).
    ///
    /// A newly inserted edge is audited `linked` (`parent`, `child`)
    /// on the child. Returns whether the new edge gated the child
    /// (a `ready` child demoted to `todo` behind an unfinished
    /// parent), not whether the edge was inserted — that is
    /// [`Self::link_tasks_at`]'s answer. Both share one helper, so
    /// subscription inheritance is identical on both paths.
    pub fn link_tasks_with_gate(
        &self,
        parent_id: &str,
        child_id: &str,
        now: i64,
    ) -> KanbanResult<bool> {
        if parent_id == child_id {
            return Err(KanbanError::InvalidInput(
                "a task cannot depend on itself".into(),
            ));
        }
        self.write_txn(|tx| {
            let parent = load_task(tx, parent_id)?;
            let child = load_task(tx, child_id)?;
            let (parent, child) = match (parent, child) {
                (Some(p), Some(c)) => (p, c),
                (p, c) => {
                    let mut missing: Vec<&str> = Vec::new();
                    if p.is_none() {
                        missing.push(parent_id);
                    }
                    if c.is_none() {
                        missing.push(child_id);
                    }
                    return Err(KanbanError::InvalidInput(format!(
                        "unknown task(s): {}",
                        missing.join(", ")
                    )));
                }
            };
            if child.status == TaskStatus::Running {
                return Err(KanbanError::InvalidInput(format!(
                    "cannot link {parent_id} -> {child_id}: child is already running"
                )));
            }
            if reaches_in(tx, child_id, parent_id)? {
                return Err(KanbanError::InvalidInput(format!(
                    "linking {parent_id} -> {child_id} would create a cycle"
                )));
            }
            let edge = link_edge_in(tx, &parent, &child, true, now)?;
            Ok(edge.demoted)
        })
    }

    /// Dashboard status drag (Python `_set_status_direct`), one write
    /// transaction for the whole move.
    ///
    /// Only `ready`, `todo` and `triage` are drag targets; any other
    /// target is a caller error ([`KanbanError::InvalidInput`]) and
    /// writes nothing. `Ok(false)` — nothing written — when the task
    /// is missing, the move would not change its status, or the
    /// status CAS lost. The effective status can differ from the
    /// requested one: a `ready` target lands in `todo` while any
    /// parent is unfinished, and a `running` task dragged to `ready`
    /// resumes its run's retry phase (`review` for a reviewer run).
    ///
    /// The move clears the claim lock/expiry and the worker PID and
    /// fingerprint, closes the current run (looked up from the task
    /// row, never from a caller-supplied PID) as `reclaimed` with
    /// summary `status changed to <effective> (dashboard/direct)`,
    /// and audits `status` with `status` and `requested_status`. The
    /// closed run keeps its PID evidence; this kernel never signals
    /// the worker — a live worker loses its lease and the run-id
    /// fence refuses its late completion.
    ///
    /// Reopening a `done`/`archived` task also demotes every
    /// transitive descendant in `ready`/`review`/`running`/`done` to
    /// `todo` in the same transaction (Python
    /// `invalidate_descendants_for_parent_reopen`), then runs
    /// [`Self::recompute_ready`] after commit. An error from that
    /// post-commit pass is returned even though the drag itself is
    /// already durable.
    pub fn dashboard_drag(&self, id: &str, target: TaskStatus, now: i64) -> KanbanResult<bool> {
        if !matches!(
            target,
            TaskStatus::Ready | TaskStatus::Todo | TaskStatus::Triage
        ) {
            return Err(KanbanError::InvalidInput(format!(
                "dashboard drag target must be ready, todo or triage, not {target}"
            )));
        }
        let landed = self.write_txn(|tx| {
            let Some(cur) = load_task(tx, id)? else {
                return Ok(None);
            };
            let effective = if target == TaskStatus::Ready {
                let phase = if cur.status == TaskStatus::Running {
                    retry_status_for_run(tx, id, cur.current_run_id)?
                } else {
                    TaskStatus::Ready
                };
                if parents_satisfied(tx, id)? {
                    phase
                } else {
                    TaskStatus::Todo
                }
            } else {
                target
            };
            if effective == cur.status {
                return Ok(None);
            }
            let n = tx.execute(
                "UPDATE tasks SET status = ?1, claim_lock = NULL, claim_expires = NULL, \
                    worker_pid = NULL, worker_started_at = NULL \
                 WHERE id = ?2 AND status = ?3",
                rusqlite::params![effective.as_str(), id, cur.status.as_str()],
            )?;
            if n != 1 {
                return Ok(None);
            }
            let summary = format!("status changed to {effective} (dashboard/direct)");
            let run_id = end_run(
                tx,
                id,
                &EndRun {
                    status: Some("reclaimed"),
                    summary: Some(&summary),
                    ..EndRun::new("reclaimed", now)
                },
            )?;
            append_event(
                tx,
                id,
                "status",
                Some(json!({
                    "status": effective.as_str(),
                    "requested_status": target.as_str(),
                })),
                run_id,
                now,
            )?;
            let demoted = if cur.status.is_terminal_for_parents() {
                invalidate_descendants_in(tx, id, now)?
            } else {
                0
            };
            Ok(Some(demoted))
        })?;
        match landed {
            None => Ok(false),
            Some(0) => Ok(true),
            Some(_) => {
                self.recompute_ready(DEFAULT_FAILURE_LIMIT, now)?;
                Ok(true)
            }
        }
    }
}

/// Operator reclaim inside the caller's write transaction (shared by
/// [`KanbanDb::reclaim_task`], [`KanbanDb::reclaim_dashboard_run`]
/// and [`KanbanDb::reassign_dashboard_task`]). With `expected_run`,
/// refuses (`Ok(false)`) unless `tasks.current_run_id` is that run
/// and the run row is open and owned by `task_id`. On success: the
/// run's retry phase is restored, the claim and worker fields are
/// cleared, the failure streak is reset, the run closes `reclaimed`
/// and a `reclaimed` event is appended.
fn reclaim_in(
    tx: &Transaction<'_>,
    task_id: &str,
    expected_run: Option<i64>,
    reason: Option<&str>,
    now: i64,
) -> KanbanResult<bool> {
    let Some(cur) = load_task(tx, task_id)? else {
        return Ok(false);
    };
    if cur.status != TaskStatus::Running && cur.claim_lock.is_none() {
        return Ok(false);
    }
    if let Some(expected) = expected_run {
        if cur.current_run_id != Some(expected) {
            return Ok(false);
        }
        let open_and_owned = tx
            .query_row(
                "SELECT 1 FROM task_runs WHERE id = ?1 AND task_id = ?2 AND ended_at IS NULL",
                rusqlite::params![expected, task_id],
                |_| Ok(()),
            )
            .optional()?
            .is_some();
        if !open_and_owned {
            return Ok(false);
        }
    }
    let prev_lock = cur.claim_lock.clone();
    let retry = retry_status_for_run(tx, task_id, cur.current_run_id)?;
    let n = tx.execute(
        "UPDATE tasks SET status = ?1, claim_lock = NULL, claim_expires = NULL, \
            worker_pid = NULL, worker_started_at = NULL, \
            consecutive_failures = 0, last_failure_error = NULL \
         WHERE id = ?2 AND status IN ('running', 'ready', 'blocked') \
           AND claim_lock IS ?3 AND current_run_id IS ?4",
        rusqlite::params![retry.as_str(), task_id, prev_lock, cur.current_run_id],
    )?;
    if n != 1 {
        return Ok(false);
    }
    let lock_text = prev_lock.as_deref().unwrap_or("None");
    let error = match reason {
        Some(r) if !r.trim().is_empty() => format!("manual_reclaim: {r}"),
        _ => format!("manual_reclaim lock={lock_text}"),
    };
    let run_id = end_run(
        tx,
        task_id,
        &EndRun {
            status: Some("reclaimed"),
            error: Some(&error),
            metadata: Some(json!({"manual": true})),
            ..EndRun::new("reclaimed", now)
        },
    )?;
    append_event(
        tx,
        task_id,
        "reclaimed",
        Some(json!({
            "manual": true,
            "reason": reason,
            "prev_lock": prev_lock,
            "retry_status": retry.as_str(),
        })),
        run_id,
        now,
    )?;
    Ok(true)
}

/// Assignment mutation inside the caller's write transaction (shared
/// by [`KanbanDb::assign_task`] and
/// [`KanbanDb::reassign_dashboard_task`]): `profile` is already
/// canonical; a changed assignee resets the failure streak; always
/// audits `assigned` with the previous assignee. The running-claim
/// guard is the caller's, because the two callers answer it
/// differently.
fn assign_in(
    tx: &Transaction<'_>,
    cur: &Task,
    profile: Option<&str>,
    now: i64,
) -> KanbanResult<()> {
    if cur.assignee.as_deref() != profile {
        tx.execute(
            "UPDATE tasks SET assignee = ?1, consecutive_failures = 0, \
                last_failure_error = NULL WHERE id = ?2",
            rusqlite::params![profile, cur.id],
        )?;
    } else {
        tx.execute(
            "UPDATE tasks SET assignee = ?1 WHERE id = ?2",
            rusqlite::params![profile, cur.id],
        )?;
    }
    append_event(
        tx,
        &cur.id,
        "assigned",
        Some(json!({"assignee": profile, "from": cur.assignee})),
        None,
        now,
    )?;
    Ok(())
}

/// What one `parent -> child` edge write did.
struct LinkedEdge {
    /// The edge row was newly inserted.
    inserted: bool,
    /// A `ready` child was demoted to `todo` behind the parent.
    demoted: bool,
}

/// Insert `parent -> child` (idempotent) inside the caller's write
/// transaction, gate a `ready` child behind an unfinished parent
/// (`dependency_wait`), and inherit the parent's notification
/// subscriptions. `audit_linked` appends a `linked` event for a
/// newly inserted edge (the dashboard path); the subscription
/// inheritance runs last so its cursor covers every event this
/// write appended.
fn link_edge_in(
    tx: &Transaction<'_>,
    parent: &Task,
    child: &Task,
    audit_linked: bool,
    now: i64,
) -> KanbanResult<LinkedEdge> {
    let (parent_id, child_id) = (parent.id.as_str(), child.id.as_str());
    let inserted = tx.execute(
        "INSERT OR IGNORE INTO task_links (parent_id, child_id) VALUES (?1, ?2)",
        rusqlite::params![parent_id, child_id],
    )? == 1;
    if inserted && audit_linked {
        append_event(
            tx,
            child_id,
            "linked",
            Some(json!({"parent": parent_id, "child": child_id})),
            None,
            now,
        )?;
    }
    let mut demoted = false;
    if child.status == TaskStatus::Ready && !parent.status.is_terminal_for_parents() {
        demoted = tx.execute(
            "UPDATE tasks SET status = 'todo' WHERE id = ?1 AND status = 'ready'",
            [child_id],
        )? == 1;
        if demoted {
            append_event(
                tx,
                child_id,
                "dependency_wait",
                Some(json!({
                    "reason": "parent_not_done",
                    "demoted": true,
                    "parent": parent_id,
                })),
                None,
                now,
            )?;
        }
    }
    inherit_notify_subs(tx, child_id, &[parent_id], now)?;
    Ok(LinkedEdge { inserted, demoted })
}

/// Whether `to` is reachable from `from` along existing
/// `parent -> child` edges (`from` itself counts). Linking
/// `parent -> child` closes a cycle exactly when the child already
/// reaches the parent (Python `_would_cycle`). `UNION` deduplicates,
/// so a malformed cyclic graph still terminates.
fn reaches_in(tx: &Transaction<'_>, from: &str, to: &str) -> KanbanResult<bool> {
    Ok(tx.query_row(
        "WITH RECURSIVE reach(id) AS (SELECT ?1 UNION \
            SELECT l.child_id FROM task_links l JOIN reach r ON l.parent_id = r.id) \
         SELECT EXISTS(SELECT 1 FROM reach WHERE id = ?2)",
        rusqlite::params![from, to],
        |row| row.get::<_, bool>(0),
    )?)
}

/// Demote every transitive descendant of a reopened `parent_id` that
/// sits in `ready`/`review`/`running`/`done` back to `todo` inside the
/// caller's write transaction (Python
/// `invalidate_descendants_for_parent_reopen`). Each demotion clears
/// the claim lock/expiry and worker PID/fingerprint, closes any open
/// run as `reclaimed` (its PID evidence stays on the run row for the
/// caller), and audits `status` on the descendant with the old status
/// and the reopened parent, booked to the closed run. Returns the
/// number demoted.
fn invalidate_descendants_in(
    tx: &Transaction<'_>,
    parent_id: &str,
    now: i64,
) -> KanbanResult<usize> {
    let mut stmt = tx.prepare(
        "WITH RECURSIVE descendants(id) AS (SELECT child_id FROM task_links WHERE parent_id=?1 \
            UNION SELECT l.child_id FROM task_links l JOIN descendants d ON l.parent_id=d.id) \
         SELECT t.id, t.status FROM descendants d JOIN tasks t ON t.id = d.id \
         WHERE t.status IN ('ready', 'review', 'running', 'done') ORDER BY t.id",
    )?;
    let mut rows = stmt.query([parent_id])?;
    let mut targets: Vec<(String, String)> = Vec::new();
    while let Some(row) = rows.next()? {
        targets.push((row.get(0)?, row.get(1)?));
    }
    drop(rows);
    drop(stmt);
    let summary = format!("parent {parent_id} reopened (dashboard/direct)");
    let mut demoted = 0;
    for (task_id, previous) in targets {
        let n = tx.execute(
            "UPDATE tasks SET status = 'todo', claim_lock = NULL, claim_expires = NULL, \
                worker_pid = NULL, worker_started_at = NULL \
             WHERE id = ?1 AND status = ?2",
            rusqlite::params![task_id, previous],
        )?;
        if n != 1 {
            continue;
        }
        let run_id = end_run(
            tx,
            &task_id,
            &EndRun {
                status: Some("reclaimed"),
                summary: Some(&summary),
                ..EndRun::new("reclaimed", now)
            },
        )?;
        append_event(
            tx,
            &task_id,
            "status",
            Some(json!({
                "status": TaskStatus::Todo.as_str(),
                "previous_status": previous,
                "reason": "parent_reopened",
                "parent": parent_id,
            })),
            run_id,
            now,
        )?;
        demoted += 1;
    }
    Ok(demoted)
}

/// `task_attachments` column list read by every attachment query, in
/// the order [`attachment_from_row`] maps.
const ATTACHMENT_COLUMNS: &str = "id, task_id, filename, stored_path, content_type, size, \
     uploaded_by, created_at";

fn attachment_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<TaskAttachment> {
    Ok(TaskAttachment {
        id: row.get(0)?,
        task_id: row.get(1)?,
        filename: row.get(2)?,
        stored_path: row.get(3)?,
        content_type: row.get(4)?,
        size: row.get(5)?,
        uploaded_by: row.get(6)?,
        created_at: row.get(7)?,
    })
}

fn comment_from_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<TaskComment> {
    Ok(TaskComment {
        id: row.get("id")?,
        task_id: row.get("task_id")?,
        author: row.get("author")?,
        body: row.get("body")?,
        created_at: row.get("created_at")?,
    })
}

impl crate::db::KanbanDb {
    /// Append a comment (Python `add_comment`): blank author/body
    /// refused, unknown task refused; the `commented` event carries
    /// the author and body length only. Returns the comment id.
    pub fn add_comment(
        &self,
        task_id: &str,
        author: &str,
        body: &str,
        now: i64,
    ) -> KanbanResult<i64> {
        if body.trim().is_empty() {
            return Err(KanbanError::InvalidInput("comment body is required".into()));
        }
        if author.trim().is_empty() {
            return Err(KanbanError::InvalidInput(
                "comment author is required".into(),
            ));
        }
        let author = author.trim().to_string();
        let body = body.trim().to_string();
        self.write_txn(|tx| {
            if load_task(tx, task_id)?.is_none() {
                return Err(KanbanError::InvalidInput(format!("unknown task {task_id}")));
            }
            tx.execute(
                "INSERT INTO task_comments (task_id, author, body, created_at) \
                 VALUES (?1, ?2, ?3, ?4)",
                rusqlite::params![task_id, author, body, now],
            )?;
            let id = tx.last_insert_rowid();
            append_event(
                tx,
                task_id,
                "commented",
                Some(json!({"author": author, "len": body.len()})),
                None,
                now,
            )?;
            Ok(id)
        })
    }

    /// All comments for one task, oldest first (Python
    /// `list_comments`; id breaks same-second ties deterministically).
    pub fn list_comments(&self, task_id: &str) -> KanbanResult<Vec<TaskComment>> {
        self.with_connection(|conn| {
            let mut stmt = conn.prepare(
                "SELECT id, task_id, author, body, created_at FROM task_comments \
                 WHERE task_id = ?1 ORDER BY created_at ASC, id ASC",
            )?;
            let mut rows = stmt.query([task_id])?;
            let mut out = Vec::new();
            while let Some(row) = rows.next()? {
                out.push(comment_from_row(row)?);
            }
            Ok(out)
        })
    }

    /// Comments with `id > after_id`, oldest first (Python
    /// `list_comments_after`): keyed on rowid so a same-second burst
    /// is never skipped.
    pub fn list_comments_after(
        &self,
        task_id: &str,
        after_id: i64,
    ) -> KanbanResult<Vec<TaskComment>> {
        self.with_connection(|conn| {
            let mut stmt = conn.prepare(
                "SELECT id, task_id, author, body, created_at FROM task_comments \
                 WHERE task_id = ?1 AND id > ?2 ORDER BY id ASC",
            )?;
            let mut rows = stmt.query(rusqlite::params![task_id, after_id])?;
            let mut out = Vec::new();
            while let Some(row) = rows.next()? {
                out.push(comment_from_row(row)?);
            }
            Ok(out)
        })
    }

    /// Assign/reassign (`None` unassigns; Python `assign_task`).
    /// A changed assignee resets the failure streak; `Ok(false)`
    /// when the task does not exist. A running task under a claim
    /// refuses with [`KanbanError::InvalidInput`] naming the reclaim
    /// path — never a silent reclaim.
    pub fn assign_task(
        &self,
        task_id: &str,
        profile: Option<&str>,
        now: i64,
    ) -> KanbanResult<bool> {
        let profile = canonical_assignee(profile);
        self.write_txn(|tx| {
            let Some(cur) = load_task(tx, task_id)? else {
                return Ok(false);
            };
            if is_claimed_running(&cur) {
                return Err(KanbanError::InvalidInput(format!(
                    "cannot reassign {task_id}: currently running (claimed). \
                     Wait for completion or reclaim the stale lock first."
                )));
            }
            assign_in(tx, &cur, profile.as_deref(), now)?;
            Ok(true)
        })
    }

    /// Set (empty `model` clears BOTH) the per-task model/provider
    /// override (Python `set_model_override`); allowed while running
    /// (applies on the next dispatch). Archived tasks refuse.
    /// `Ok(false)` when the task does not exist.
    pub fn set_model_override(
        &self,
        task_id: &str,
        model: Option<&str>,
        provider: Option<&str>,
        now: i64,
    ) -> KanbanResult<bool> {
        let model = model.map(str::trim).filter(|s| !s.is_empty());
        let provider = provider.map(str::trim).filter(|s| !s.is_empty());
        if provider.is_some() && model.is_none() {
            return Err(KanbanError::InvalidInput(
                "provider_override requires a model_override".into(),
            ));
        }
        self.write_txn(|tx| {
            let Some(cur) = load_task(tx, task_id)? else {
                return Ok(false);
            };
            if cur.status == TaskStatus::Archived {
                return Err(KanbanError::InvalidInput(format!(
                    "cannot set model override on archived task {task_id}"
                )));
            }
            tx.execute(
                "UPDATE tasks SET model_override = ?1, provider_override = ?2 WHERE id = ?3",
                rusqlite::params![model, provider, task_id],
            )?;
            append_event(
                tx,
                task_id,
                "model_override_set",
                Some(json!({"model": model, "provider": provider})),
                None,
                now,
            )?;
            Ok(true)
        })
    }

    /// Set (empty clears; `"none"` pins thinking OFF) the per-task
    /// reasoning effort (Python `set_reasoning_effort`). Archived
    /// tasks refuse. `Ok(false)` when the task does not exist.
    pub fn set_reasoning_effort(
        &self,
        task_id: &str,
        effort: Option<&str>,
        now: i64,
    ) -> KanbanResult<bool> {
        let value = effort.unwrap_or("").trim().to_lowercase();
        let normalized: Option<String> = if value.is_empty() {
            None
        } else if VALID_REASONING_EFFORTS.contains(&value.as_str()) {
            Some(value)
        } else {
            return Err(KanbanError::InvalidInput(format!(
                "reasoning_effort must be one of {VALID_REASONING_EFFORTS:?}, got {effort:?}"
            )));
        };
        self.write_txn(|tx| {
            let Some(cur) = load_task(tx, task_id)? else {
                return Ok(false);
            };
            if cur.status == TaskStatus::Archived {
                return Err(KanbanError::InvalidInput(format!(
                    "cannot set reasoning effort on archived task {task_id}"
                )));
            }
            tx.execute(
                "UPDATE tasks SET reasoning_effort = ?1 WHERE id = ?2",
                rusqlite::params![normalized, task_id],
            )?;
            append_event(
                tx,
                task_id,
                "reasoning_effort_set",
                Some(json!({"reasoning_effort": normalized})),
                None,
                now,
            )?;
            Ok(true)
        })
    }
}

impl crate::db::KanbanDb {
    /// Atomically claim a `ready` task (`ready -> running` CAS).
    /// Returns `None` when the CAS loses, the task is not `ready`,
    /// the assignee no longer matches `expect_assignee`, or a parent
    /// reopened meanwhile (demoted to `todo` with a `claim_rejected`
    /// event, Python `claim_task`). `ttl_seconds` <= 0 means the
    /// 15-minute default; pass an explicit small TTL for leases.
    pub fn claim_task(
        &self,
        task_id: &str,
        claimer: Option<&str>,
        ttl_seconds: i64,
        expect_assignee: Option<&str>,
        now: i64,
    ) -> KanbanResult<Option<Claim>> {
        self.claim_from(
            task_id,
            TaskStatus::Ready,
            claimer,
            ttl_seconds,
            expect_assignee,
            now,
        )
    }

    /// Atomically claim a task in `review` for a reviewer run
    /// (`review -> running` CAS; Python `claim_review_task`).
    pub fn claim_review_task(
        &self,
        task_id: &str,
        claimer: Option<&str>,
        ttl_seconds: i64,
        expect_assignee: Option<&str>,
        now: i64,
    ) -> KanbanResult<Option<Claim>> {
        self.claim_from(
            task_id,
            TaskStatus::Review,
            claimer,
            ttl_seconds,
            expect_assignee,
            now,
        )
    }

    fn claim_from(
        &self,
        task_id: &str,
        source: TaskStatus,
        claimer: Option<&str>,
        ttl_seconds: i64,
        expect_assignee: Option<&str>,
        now: i64,
    ) -> KanbanResult<Option<Claim>> {
        let lock = claimer
            .map(|c| c.trim().to_string())
            .filter(|c| !c.is_empty())
            .unwrap_or_else(claimer_id);
        let ttl = if ttl_seconds > 0 {
            ttl_seconds
        } else {
            DEFAULT_CLAIM_TTL_SECONDS
        };
        let expires = now + ttl;
        let expected = expect_assignee.map(str::trim).filter(|s| !s.is_empty());
        self.write_txn(|tx| {
            // Parent re-check: never run with an undone parent,
            // whichever writer set the source status. Demote + audit.
            if !parents_satisfied(tx, task_id)? {
                if source == TaskStatus::Ready {
                    tx.execute(
                        "UPDATE tasks SET status = 'todo' WHERE id = ?1 AND status = 'ready'",
                        [task_id],
                    )?;
                    append_event(
                        tx,
                        task_id,
                        "claim_rejected",
                        Some(json!({"reason": "parents_not_done"})),
                        None,
                        now,
                    )?;
                } else {
                    let n = tx.execute(
                        "UPDATE tasks SET status = 'todo' WHERE id = ?1 AND status = 'review' \
                         AND claim_lock IS NULL",
                        [task_id],
                    )?;
                    if n == 1 {
                        append_event(
                            tx,
                            task_id,
                            "dependency_wait",
                            Some(json!({"reason": "parent_reopened", "source_status": "review"})),
                            None,
                            now,
                        )?;
                    }
                }
                return Ok(None);
            }
            if source == TaskStatus::Ready {
                reclaim_dangling_run_in(tx, task_id, &[TaskStatus::Ready], now)?;
            }
            // The CAS itself: exactly one dispatcher wins this UPDATE.
            let n = tx.execute(
                "UPDATE tasks SET status = 'running', claim_lock = ?1, claim_expires = ?2, \
                    started_at = COALESCE(started_at, ?3) \
                 WHERE id = ?4 AND status = ?5 AND claim_lock IS NULL \
                   AND (?6 IS NULL OR assignee = ?6)",
                rusqlite::params![lock, expires, now, task_id, source.as_str(), expected],
            )?;
            if n != 1 {
                return Ok(None);
            }
            let (assignee, max_runtime, step_key): (
                Option<String>,
                Option<i64>,
                Option<String>,
            ) = tx.query_row(
                "SELECT assignee, max_runtime_seconds, current_step_key FROM tasks WHERE id = ?1",
                [task_id],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)),
            )?;
            tx.execute(
                "INSERT INTO task_runs \
                    (task_id, profile, step_key, status, claim_lock, claim_expires, \
                     max_runtime_seconds, started_at) \
                 VALUES (?1, ?2, ?3, 'running', ?4, ?5, ?6, ?7)",
                rusqlite::params![task_id, assignee, step_key, lock, expires, max_runtime, now],
            )?;
            let run_id = tx.last_insert_rowid();
            tx.execute(
                "UPDATE tasks SET current_run_id = ?1 WHERE id = ?2",
                rusqlite::params![run_id, task_id],
            )?;
            let mut payload = json!({"lock": lock, "expires": expires, "run_id": run_id});
            if source == TaskStatus::Review {
                payload["source_status"] = json!("review");
            }
            append_event(tx, task_id, "claimed", Some(payload), Some(run_id), now)?;
            Ok(Some(Claim {
                task_id: task_id.to_string(),
                run_id,
                claim_lock: lock.clone(),
                claim_expires: expires,
                source_status: source,
            }))
        })
    }

    /// Extend a running claim's lease; `true` iff the lock still owns it.
    pub fn heartbeat_claim(
        &self,
        task_id: &str,
        claim_lock: &str,
        ttl_seconds: i64,
        now: i64,
    ) -> KanbanResult<bool> {
        let ttl = if ttl_seconds > 0 {
            ttl_seconds
        } else {
            DEFAULT_CLAIM_TTL_SECONDS
        };
        let expires = now + ttl;
        self.write_txn(|tx| {
            let n = tx.execute(
                "UPDATE tasks SET claim_expires = ?1, last_heartbeat_at = ?2 \
                 WHERE id = ?3 AND status = 'running' AND claim_lock = ?4",
                rusqlite::params![expires, now, task_id, claim_lock],
            )?;
            if n != 1 {
                return Ok(false);
            }
            if let Some(rid) = current_run_id(tx, task_id)? {
                tx.execute(
                    "UPDATE task_runs SET claim_expires = ?1, last_heartbeat_at = ?2 WHERE id = ?3",
                    rusqlite::params![expires, now, rid],
                )?;
            }
            Ok(true)
        })
    }

    /// Record worker activity heartbeat without touching the lease
    /// expiry (Python `_touch_activity` analogue; wedged-worker
    /// detection reads this stamp).
    pub fn record_heartbeat(
        &self,
        task_id: &str,
        claim_lock: &str,
        now: i64,
    ) -> KanbanResult<bool> {
        self.write_txn(|tx| {
            let n = tx.execute(
                "UPDATE tasks SET last_heartbeat_at = ?1 \
                 WHERE id = ?2 AND status = 'running' AND claim_lock = ?3",
                rusqlite::params![now, task_id, claim_lock],
            )?;
            if n != 1 {
                return Ok(false);
            }
            if let Some(rid) = current_run_id(tx, task_id)? {
                tx.execute(
                    "UPDATE task_runs SET last_heartbeat_at = ?1 WHERE id = ?2",
                    rusqlite::params![now, rid],
                )?;
            }
            Ok(true)
        })
    }

    /// Publish a spawned worker's PID on a live claimed run (CAS on
    /// status + run + lock). The Python restart-stable process
    /// fingerprint is not captured here (no spawning in this crate);
    /// `worker_started_at` is left unset. Returns `false` when the
    /// claim was already reclaimed.
    pub fn record_worker_pid(
        &self,
        task_id: &str,
        run_id: Option<i64>,
        claim_lock: Option<&str>,
        pid: i64,
    ) -> KanbanResult<bool> {
        self.write_txn(|tx| {
            let rid = match run_id {
                Some(r) => Some(r),
                None => current_run_id(tx, task_id)?,
            };
            let n = tx.execute(
                "UPDATE tasks SET worker_pid = ?1 WHERE id = ?2 AND status = 'running' \
                   AND current_run_id IS ?3 AND worker_pid IS NULL \
                   AND (?4 IS NULL OR claim_lock = ?4)",
                rusqlite::params![pid, task_id, rid, claim_lock],
            )?;
            if n != 1 {
                return Ok(false);
            }
            if let Some(rid) = rid {
                tx.execute(
                    "UPDATE task_runs SET worker_pid = ?1 WHERE id = ?2",
                    rusqlite::params![pid, rid],
                )?;
            }
            Ok(true)
        })
    }

    /// Stamp the restart-stable start fingerprint (`worker_started_at`)
    /// of the worker PID already recorded on a live claimed run.
    /// Publish-only CAS in one write transaction: the task must still
    /// be `running` under this run and lock with this recorded PID
    /// and no fingerprint yet, and the run row must still be open
    /// (`running`) under the same lock and PID. Returns `false` —
    /// changing nothing — when the current claim, run, lock or
    /// recorded PID differs, so a reclaimed run can never stamp its
    /// successor and another process's PID is never substituted for
    /// the recorded one.
    pub fn record_worker_fingerprint(
        &self,
        task_id: &str,
        run_id: i64,
        claim_lock: &str,
        pid: i64,
        started: i64,
    ) -> KanbanResult<bool> {
        self.write_txn(|tx| {
            // Pre-check both rows under the write lock before any
            // write: a mismatch leaves the board untouched, and the
            // immediate transaction keeps the checks and the two
            // updates atomic against every other writer.
            let task_n = tx.query_row(
                "SELECT COUNT(*) FROM tasks WHERE id = ?1 AND status = 'running' \
                   AND current_run_id IS ?2 AND claim_lock = ?3 AND worker_pid = ?4 \
                   AND worker_started_at IS NULL",
                rusqlite::params![task_id, run_id, claim_lock, pid],
                |row| row.get::<_, i64>(0),
            )?;
            if task_n != 1 {
                return Ok(false);
            }
            let run_n = tx.query_row(
                "SELECT COUNT(*) FROM task_runs WHERE id = ?1 AND task_id = ?2 \
                   AND status = 'running' AND claim_lock = ?3 AND worker_pid = ?4 \
                   AND worker_started_at IS NULL",
                rusqlite::params![run_id, task_id, claim_lock, pid],
                |row| row.get::<_, i64>(0),
            )?;
            if run_n != 1 {
                return Ok(false);
            }
            let n = tx.execute(
                "UPDATE tasks SET worker_started_at = ?1 WHERE id = ?2 AND status = 'running' \
                   AND current_run_id IS ?3 AND claim_lock = ?4 AND worker_pid = ?5 \
                   AND worker_started_at IS NULL",
                rusqlite::params![started, task_id, run_id, claim_lock, pid],
            )?;
            if n != 1 {
                return Err(KanbanError::InvalidInput(
                    "worker fingerprint task row changed under the write lock".to_owned(),
                ));
            }
            let n = tx.execute(
                "UPDATE task_runs SET worker_started_at = ?1 WHERE id = ?2 AND task_id = ?3 \
                   AND status = 'running' AND claim_lock = ?4 AND worker_pid = ?5 \
                   AND worker_started_at IS NULL",
                rusqlite::params![started, run_id, task_id, claim_lock, pid],
            )?;
            if n != 1 {
                return Err(KanbanError::InvalidInput(
                    "worker fingerprint run row changed under the write lock".to_owned(),
                ));
            }
            Ok(true)
        })
    }
}

impl crate::db::KanbanDb {
    /// Complete a task: `running|ready|blocked|review -> done` CAS.
    ///
    /// Gates, in order: parents satisfied (else `Ok(false)`); PR
    /// exact-head (task recorded an expected SHA -> the observed SHA
    /// must match exactly, else [`KanbanError::PrHeadMismatch`] and
    /// state is unchanged, with an auditable `pr_head_mismatch`
    /// event); empty-evidence outside `review`
    /// ([`KanbanError::EmptyCompletion`]); live-claim fence
    /// ([`KanbanError::LiveClaim`] without `expected_run_id`/`force`).
    /// On success the run closes `completed`, the failure counter
    /// resets, and children are promoted via a separate
    /// `recompute_ready` transaction. `Ok(false)` means the CAS lost
    /// (wrong run id, wrong status, missing task, reopened parent).
    pub fn complete_task(
        &self,
        task_id: &str,
        opts: &CompleteOpts,
        now: i64,
    ) -> KanbanResult<bool> {
        self.complete_task_with_metadata(task_id, opts, None, now)
    }

    /// [`Self::complete_task`] with structured handoff `metadata`
    /// (Python's `metadata` kwarg) stored as JSON text on the closing
    /// run row and the `completed` event. Kept as a sibling so
    /// [`CompleteOpts`] literals in other crates stay valid.
    pub fn complete_task_with_metadata(
        &self,
        task_id: &str,
        opts: &CompleteOpts,
        metadata: Option<serde_json::Value>,
        now: i64,
    ) -> KanbanResult<bool> {
        self.complete_task_with_metadata_and_attachments(task_id, opts, metadata, &[], now)
    }

    /// [`Self::complete_task_with_metadata`] plus handoff attachment
    /// rows committed in the SAME transaction as the completion CAS:
    /// the staged blob rows and their `attached` events persist only
    /// when the transition commits, and roll back with it on any
    /// failure (callers stage files first and remove them when this
    /// returns `Ok(false)` or an error).
    pub fn complete_task_with_metadata_and_attachments(
        &self,
        task_id: &str,
        opts: &CompleteOpts,
        metadata: Option<serde_json::Value>,
        attachments: &[StoreAttachment<'_>],
        now: i64,
    ) -> KanbanResult<bool> {
        for att in attachments {
            if att.filename.trim().is_empty() || att.stored_path.trim().is_empty() {
                return Err(KanbanError::InvalidInput(
                    "attachment filename and stored_path are required".into(),
                ));
            }
        }
        let Some(task) = self.get_task(task_id)? else {
            return Ok(false);
        };
        if !self.with_connection(|conn| parents_satisfied(conn, task_id))? {
            return Ok(false);
        }
        // PR exact-head gate (before the write txn; the expected SHA
        // is immutable once recorded, so this cannot race).
        if let Some(expected) = task.pr_expected_head_sha.as_deref()
            && !observed_matches(expected, opts.observed_pr_head_sha.as_deref())
        {
            let expected = expected.to_string();
            let actual = opts.observed_pr_head_sha.clone();
            let tid = task_id.to_string();
            let cur_run = task.current_run_id;
            let _ = self.write_txn(|tx| {
                append_event(
                    tx,
                    &tid,
                    "pr_head_mismatch",
                    Some(json!({"expected": expected, "actual": actual})),
                    cur_run,
                    now,
                )?;
                Ok(())
            });
            return Err(KanbanError::PrHeadMismatch {
                task_id: task_id.to_string(),
                expected,
                actual: opts.observed_pr_head_sha.clone(),
            });
        }
        // Empty-evidence gate. `review` approvals are exempt only
        // when an evidence-bearing handoff was recorded for the
        // CURRENT review cycle (see `completion_has_evidence`): an
        // operator Ready -> Review move without a summary must not
        // launder an empty completion through the review exemption,
        // and neither must a previous cycle's handoff. The gate is
        // evaluated inside the transition transaction below, against
        // the task row loaded there, so the evidence it reads and
        // the CAS it guards commit (or refuse) atomically.
        let handoff_summary = opts.summary.clone().or_else(|| opts.result.clone());
        let result = opts.result.clone();
        let expected_run = opts.expected_run_id;
        let force = opts.force;
        let done = match self.write_txn(|tx| {
            if !parents_satisfied(tx, task_id)? {
                return Ok(false);
            }
            let Some(current) = load_task(tx, task_id)? else {
                return Ok(false);
            };
            if !completion_has_evidence(
                tx,
                task_id,
                &current,
                opts,
                metadata.as_ref(),
                attachments,
            )? {
                return Err(KanbanError::EmptyCompletion {
                    task_id: task_id.to_string(),
                });
            }
            if live_claim_blocks(&current, now, expected_run, force) {
                return Err(KanbanError::LiveClaim {
                    task_id: task_id.to_string(),
                });
            }
            let prior_status = current.status;
            let n = tx.execute(
                "UPDATE tasks SET status = 'done', result = ?1, completed_at = ?2, \
                    claim_lock = NULL, claim_expires = NULL, worker_pid = NULL, \
                    block_kind = NULL, block_recurrences = 0, \
                    consecutive_failures = 0, last_failure_error = NULL \
                 WHERE id = ?3 AND status IN ('running', 'ready', 'blocked', 'review') \
                   AND (?4 IS NULL OR current_run_id = ?4)",
                rusqlite::params![result, now, task_id, expected_run],
            )?;
            if n != 1 {
                return Ok(false);
            }
            insert_attachments_in_tx(tx, task_id, attachments, now)?;
            let run_id = end_run(
                tx,
                task_id,
                &EndRun {
                    status: Some("done"),
                    summary: handoff_summary.as_deref(),
                    metadata: metadata.clone(),
                    ..EndRun::new("completed", now)
                },
            )?;
            let run_id = match run_id {
                Some(r) => Some(r),
                None => {
                    if handoff_summary.is_some()
                        || result.is_some()
                        || prior_status == TaskStatus::Review
                    {
                        Some(crate::db::synthesize_ended_run(
                            tx,
                            task_id,
                            "completed",
                            handoff_summary.as_deref(),
                            metadata.clone(),
                            None,
                            now,
                        )?)
                    } else {
                        None
                    }
                }
            };
            let event_summary = if prior_status == TaskStatus::Review && handoff_summary.is_none() {
                "Review approved without additional evidence.".to_string()
            } else {
                first_line(handoff_summary.as_deref(), 400)
            };
            let summary_value = if event_summary.is_empty() {
                serde_json::Value::Null
            } else {
                json!(event_summary)
            };
            let mut event_payload = json!({
                "result_len": result.as_ref().map(|r| r.len()).unwrap_or(0),
                "summary": summary_value,
            });
            if force {
                event_payload["forced"] = json!(true);
            }
            if let Some(meta) = metadata.as_ref() {
                event_payload["metadata"] = meta.clone();
            }
            append_event(tx, task_id, "completed", Some(event_payload), run_id, now)?;
            Ok(true)
        }) {
            Ok(done) => done,
            Err(KanbanError::EmptyCompletion { .. }) => {
                // The in-tx gate refused before any write; record the
                // auditable blocked event in its own transaction,
                // then surface the refusal.
                let tid = task_id.to_string();
                let _ = self.write_txn(|tx| {
                    append_event(
                        tx,
                        &tid,
                        "completion_blocked_empty_result",
                        Some(json!({
                            "result_preview": first_line(opts.result.as_deref(), 200),
                            "summary_preview": first_line(opts.summary.as_deref(), 200),
                        })),
                        None,
                        now,
                    )?;
                    Ok(())
                });
                return Err(KanbanError::EmptyCompletion {
                    task_id: task_id.to_string(),
                });
            }
            Err(e) => return Err(e),
        };
        if done {
            let _ = self.recompute_ready(DEFAULT_FAILURE_LIMIT, now);
        }
        Ok(done)
    }

    /// Record one non-success attempt and maybe trip the breaker
    /// (Python `_record_task_failure`, spawn-path shape): releases the
    /// claim back to the run's retry phase, or parks the task
    /// `blocked` with a `gave_up` event when failures reach the
    /// effective limit (`max_retries` > `failure_limit` > 2) or
    /// `force_trip` holds. `outcome` is the run outcome when not
    /// tripped (`crashed`, `failed`, `reclaimed`, ...). A stale
    /// `run_id` changes nothing ([`FailureDisposition::StaleRun`]).
    pub fn record_failure(
        &self,
        task_id: &str,
        rec: &RecordFailure<'_>,
        now: i64,
    ) -> KanbanResult<FailureDisposition> {
        let run_id = rec.run_id;
        let outcome = rec.outcome;
        let force_trip = rec.force_trip;
        let failure_limit = rec.failure_limit;
        let error = cap_chars(rec.error, FAILURE_ERROR_CAP_CHARS);
        self.write_txn(|tx| {
            let Some(task) = load_task(tx, task_id)? else {
                return Ok(FailureDisposition::StaleRun);
            };
            if let Some(rid) = run_id
                && task.current_run_id != Some(rid)
            {
                return Ok(FailureDisposition::StaleRun);
            }
            let retry_status = retry_status_for_run(tx, task_id, run_id)?;
            let failures = task.consecutive_failures + 1;
            let effective_limit = match task.max_retries {
                Some(m) => m,
                None => {
                    if failure_limit > 0 {
                        failure_limit
                    } else {
                        DEFAULT_FAILURE_LIMIT
                    }
                }
            };
            let trip = force_trip || failures >= effective_limit;
            let n = if trip {
                tx.execute(
                    "UPDATE tasks SET status = 'blocked', claim_lock = NULL, \
                        claim_expires = NULL, worker_pid = NULL, worker_started_at = NULL, \
                        consecutive_failures = ?1, last_failure_error = ?2 \
                     WHERE id = ?3 AND status IN ('running', 'ready', 'review') \
                       AND (?4 IS NULL OR current_run_id = ?4)",
                    rusqlite::params![failures, error, task_id, run_id],
                )?
            } else {
                tx.execute(
                    "UPDATE tasks SET status = ?1, claim_lock = NULL, claim_expires = NULL, \
                        worker_pid = NULL, worker_started_at = NULL, \
                        consecutive_failures = ?2, last_failure_error = ?3 \
                     WHERE id = ?4 AND status = 'running' \
                       AND (?5 IS NULL OR current_run_id = ?5)",
                    rusqlite::params![retry_status.as_str(), failures, error, task_id, run_id],
                )?
            };
            if n != 1 {
                return Ok(FailureDisposition::StaleRun);
            }
            let closed_outcome = if trip { "gave_up" } else { outcome };
            end_run(
                tx,
                task_id,
                &EndRun {
                    status: Some(closed_outcome),
                    error: Some(&error),
                    metadata: Some(json!({
                        "failures": failures,
                        "effective_limit": effective_limit,
                        "retry_status": retry_status.as_str(),
                    })),
                    ..EndRun::new(closed_outcome, now)
                },
            )?;
            if trip {
                let mut payload = json!({
                    "failures": failures,
                    "effective_limit": effective_limit,
                    "error": error,
                    "trigger_outcome": outcome,
                    "retry_status": retry_status.as_str(),
                });
                if force_trip {
                    payload["sticky"] = json!(true);
                }
                append_event(tx, task_id, "gave_up", Some(payload), None, now)?;
                Ok(FailureDisposition::Blocked)
            } else {
                append_event(
                    tx,
                    task_id,
                    outcome,
                    Some(json!({
                        "error": error,
                        "failures": failures,
                        "retry_status": retry_status.as_str(),
                    })),
                    None,
                    now,
                )?;
                Ok(FailureDisposition::Requeued)
            }
        })
    }

    /// Convenience: record a worker `failed` outcome through the breaker.
    pub fn fail_task(
        &self,
        task_id: &str,
        run_id: Option<i64>,
        error: &str,
        failure_limit: i64,
        now: i64,
    ) -> KanbanResult<FailureDisposition> {
        self.record_failure(
            task_id,
            &RecordFailure {
                run_id,
                error,
                outcome: "failed",
                failure_limit,
                force_trip: false,
            },
            now,
        )
    }

    /// Release a claim back to its retry phase WITHOUT counting a
    /// failure (rate-limit and cancelled bookings). Ends the run with
    /// `outcome` and audits it. Returns `false` on a stale run.
    pub fn release_claim(
        &self,
        task_id: &str,
        run_id: i64,
        outcome: &str,
        error: Option<&str>,
        now: i64,
    ) -> KanbanResult<bool> {
        let error = error.map(|e| cap_chars(e, FAILURE_ERROR_CAP_CHARS));
        self.write_txn(|tx| {
            let retry_status = retry_status_for_run(tx, task_id, Some(run_id))?;
            let n = tx.execute(
                "UPDATE tasks SET status = ?1, claim_lock = NULL, claim_expires = NULL, \
                    worker_pid = NULL, worker_started_at = NULL \
                 WHERE id = ?2 AND status = 'running' AND current_run_id = ?3",
                rusqlite::params![retry_status.as_str(), task_id, run_id],
            )?;
            if n != 1 {
                return Ok(false);
            }
            end_run(
                tx,
                task_id,
                &EndRun {
                    status: Some(outcome),
                    error: error.as_deref(),
                    ..EndRun::new(outcome, now)
                },
            )?;
            append_event(
                tx,
                task_id,
                outcome,
                Some(json!({"error": error, "retry_status": retry_status.as_str()})),
                Some(run_id),
                now,
            )?;
            Ok(true)
        })
    }
}

impl crate::db::KanbanDb {
    /// Block a `running`/`ready` task (Python `block_task` +
    /// `_route_block`): `dependency` parks in `todo` awaiting parents
    /// (re-kinded to `needs_input` when no parent is open so it stays
    /// sticky), other kinds park in `blocked`, and a same-kind
    /// re-block after an unblock increments `block_recurrences` —
    /// reaching [`BLOCK_RECURRENCE_LIMIT`] routes to `triage`. An
    /// already-`blocked` untyped breaker card is classified in place
    /// when `kind` is given. Returns `false` when no transition applies.
    pub fn block_task(
        &self,
        task_id: &str,
        kind: Option<BlockKind>,
        reason: Option<&str>,
        expected_run_id: Option<i64>,
        now: i64,
    ) -> KanbanResult<bool> {
        self.block_task_with_force(task_id, kind, reason, expected_run_id, None, now)
    }

    /// [`Self::block_task`] with an explicit operator-force path:
    /// `force_actor` names the operator overriding a live claim
    /// owned by another run (audited as `operator_force` on the
    /// block event). Without it, clearing a live claim with no
    /// matching `expected_run_id` is [`KanbanError::LiveClaim`] —
    /// a stale worker must never clear its replacement's claim by
    /// passing `None`.
    pub fn block_task_with_force(
        &self,
        task_id: &str,
        kind: Option<BlockKind>,
        reason: Option<&str>,
        expected_run_id: Option<i64>,
        force_actor: Option<&str>,
        now: i64,
    ) -> KanbanResult<bool> {
        self.write_txn(|tx| {
            let Some(cur) = load_task(tx, task_id)? else {
                return Ok(false);
            };
            // Classify-in-place for a breaker-parked untyped card.
            if cur.status == TaskStatus::Blocked {
                let Some(kind) = kind else {
                    return Ok(false);
                };
                if expected_run_id.is_some() || cur.block_kind.is_some() {
                    return Ok(false);
                }
                let n = tx.execute(
                    "UPDATE tasks SET block_kind = ?1, block_recurrences = 1 \
                     WHERE id = ?2 AND status = 'blocked' AND block_kind IS NULL \
                       AND current_run_id IS NULL",
                    rusqlite::params![kind.as_str(), task_id],
                )?;
                if n != 1 {
                    return Ok(false);
                }
                append_event(
                    tx,
                    task_id,
                    "blocked",
                    Some(json!({
                        "kind": kind.as_str(), "reason": reason,
                        "classified_in_place": true,
                    })),
                    None,
                    now,
                )?;
                return Ok(true);
            }
            if cur.status != TaskStatus::Running && cur.status != TaskStatus::Ready {
                return Ok(false);
            }
            // Live-claim fence: `None` must not silently clear a
            // live claim owned by another run. A matching
            // `expected_run_id` proves ownership; `force_actor`
            // is the explicit operator override (audited below).
            let live = claim_is_live(&cur, now);
            if live_claim_blocks(&cur, now, expected_run_id, force_actor.is_some()) {
                return Err(KanbanError::LiveClaim {
                    task_id: task_id.to_string(),
                });
            }
            let forced = force_actor.is_some() && live && expected_run_id != cur.current_run_id;
            let cas_expected = if forced { None } else { expected_run_id };
            let source_status = if cur.status == TaskStatus::Running {
                retry_status_for_run(tx, task_id, cur.current_run_id)?
            } else {
                TaskStatus::Ready
            };
            // `dependency` with no open parent re-kinds to sticky input.
            let mut effective_kind = kind;
            let mut rekind = false;
            if kind == Some(BlockKind::Dependency) && parents_satisfied(tx, task_id)? {
                effective_kind = Some(BlockKind::NeedsInput);
                rekind = true;
            }
            let (new_status, event_kind, payload) = route_block(
                effective_kind,
                reason,
                source_status,
                cur.block_kind,
                cur.block_recurrences,
            );
            let mut payload = payload;
            if rekind {
                payload["requested_kind"] = json!("dependency");
                payload["rekind_reason"] = json!("no_open_parent");
            }
            if forced {
                payload["operator_force"] = json!({
                    "actor": force_actor,
                    "cleared_run_id": cur.current_run_id,
                });
            }
            let (set_kind, set_rec): (Option<String>, Option<i64>) = match effective_kind {
                Some(BlockKind::Dependency) => {
                    (Some(BlockKind::Dependency.as_str().to_string()), None)
                }
                _ => {
                    let rec = payload
                        .get("recurrences")
                        .and_then(|v| v.as_i64())
                        .unwrap_or(1);
                    (effective_kind.map(|k| k.as_str().to_string()), Some(rec))
                }
            };
            let n = tx.execute(
                "UPDATE tasks SET status = ?1, claim_lock = NULL, claim_expires = NULL, \
                    worker_pid = NULL, worker_started_at = NULL, \
                    block_kind = COALESCE(?2, block_kind), \
                    block_recurrences = COALESCE(?3, block_recurrences) \
                 WHERE id = ?4 AND status IN ('running', 'ready') \
                   AND (?5 IS NULL OR current_run_id = ?5)",
                rusqlite::params![
                    new_status.as_str(),
                    set_kind,
                    set_rec,
                    task_id,
                    cas_expected
                ],
            )?;
            if n != 1 {
                return Ok(false);
            }
            let run_id = end_or_synthesize_run(
                tx,
                task_id,
                &EndRun {
                    status: Some("blocked"),
                    summary: reason,
                    ..EndRun::new("blocked", now)
                },
                reason.is_some(),
                None,
            )?;
            append_event(tx, task_id, event_kind, Some(payload), run_id, now)?;
            Ok(true)
        })
    }

    /// Unblock a `blocked`/`scheduled` task to its resumable phase
    /// (parent re-gated; `review` when that is where it left off).
    /// Resets the failure counter; preserves `block_kind` /
    /// `block_recurrences` so the loop breaker can see re-blocks.
    pub fn unblock_task(&self, task_id: &str, now: i64) -> KanbanResult<bool> {
        self.write_txn(|tx| {
            let Some(cur) = load_task(tx, task_id)? else {
                return Ok(false);
            };
            let resume = if cur.status == TaskStatus::Blocked {
                resume_status(tx, task_id)?
            } else {
                TaskStatus::Ready
            };
            reclaim_dangling_run_in(
                tx,
                task_id,
                &[TaskStatus::Blocked, TaskStatus::Scheduled],
                now,
            )?;
            let landing = landing_status(tx, task_id)?;
            let new_status = if landing == TaskStatus::Ready && resume == TaskStatus::Review {
                TaskStatus::Review
            } else {
                landing
            };
            let n = tx.execute(
                "UPDATE tasks SET status = ?1, current_run_id = NULL, scheduled_until = NULL, \
                    consecutive_failures = 0, last_failure_error = NULL \
                 WHERE id = ?2 AND status IN ('blocked', 'scheduled')",
                rusqlite::params![new_status.as_str(), task_id],
            )?;
            if n != 1 {
                return Ok(false);
            }
            let payload = if new_status != TaskStatus::Ready || resume != TaskStatus::Ready {
                Some(json!({"status": new_status.as_str(), "resume_status": resume.as_str()}))
            } else {
                None
            };
            append_event(tx, task_id, "unblocked", payload, None, now)?;
            Ok(true)
        })
    }

    /// Park a task in `scheduled` until `until` (epoch seconds, if
    /// given). Due parks wake inside `recompute_ready`; without a
    /// deadline only `unblock_task` exits. From
    /// `todo|ready|running|blocked` CAS.
    pub fn schedule_task(
        &self,
        task_id: &str,
        until: Option<i64>,
        reason: Option<&str>,
        expected_run_id: Option<i64>,
        now: i64,
    ) -> KanbanResult<bool> {
        self.write_txn(|tx| {
            // Live-claim fence: scheduling clears the claim columns,
            // so `None` (or a mismatched run id) must not park a task
            // out from under its live lease. This transition has no
            // operator-force surface, so a live claim is a named
            // refusal here.
            let Some(cur) = load_task(tx, task_id)? else {
                return Ok(false);
            };
            if live_claim_blocks(&cur, now, expected_run_id, false) {
                return Err(KanbanError::LiveClaim {
                    task_id: task_id.to_string(),
                });
            }
            let n = tx.execute(
                "UPDATE tasks SET status = 'scheduled', claim_lock = NULL, \
                    claim_expires = NULL, worker_pid = NULL, worker_started_at = NULL, \
                    scheduled_until = ?1 \
                 WHERE id = ?2 AND status IN ('todo', 'ready', 'running', 'blocked') \
                   AND (?3 IS NULL OR current_run_id = ?3)",
                rusqlite::params![until, task_id, expected_run_id],
            )?;
            if n != 1 {
                return Ok(false);
            }
            let run_id = end_or_synthesize_run(
                tx,
                task_id,
                &EndRun {
                    status: Some("scheduled"),
                    summary: reason,
                    ..EndRun::new("scheduled", now)
                },
                reason.is_some(),
                None,
            )?;
            let mut payload = json!({"reason": reason});
            if let Some(u) = until {
                payload["scheduled_until"] = json!(u);
            }
            append_event(tx, task_id, "scheduled", Some(payload), run_id, now)?;
            Ok(true)
        })
    }

    /// Hand a `running`/`ready` task to `review` (Python
    /// `request_review`, minus artifact staging/redaction — see crate
    /// docs). A live claim needs a matching `expected_run_id` or
    /// `force`, else [`KanbanError::LiveClaim`]. `reviewer`
    /// reassigns the card when given.
    pub fn request_review(
        &self,
        task_id: &str,
        summary: Option<&str>,
        reviewer: Option<&str>,
        expected_run_id: Option<i64>,
        force: bool,
        now: i64,
    ) -> KanbanResult<bool> {
        self.request_review_with_metadata(
            task_id,
            &ReviewHandoff {
                summary,
                reviewer,
                metadata: None,
                expected_run_id,
                force,
            },
            now,
        )
    }

    /// [`Self::request_review`] with structured handoff `metadata`
    /// stored on the closing run row (Python's `metadata` kwarg).
    pub fn request_review_with_metadata(
        &self,
        task_id: &str,
        handoff: &ReviewHandoff<'_>,
        now: i64,
    ) -> KanbanResult<bool> {
        self.request_review_with_metadata_and_attachments(task_id, handoff, &[], now)
    }

    /// [`Self::request_review_with_metadata`] plus handoff attachment
    /// rows committed in the SAME transaction as the review CAS
    /// (see [`Self::complete_task_with_metadata_and_attachments`]).
    pub fn request_review_with_metadata_and_attachments(
        &self,
        task_id: &str,
        handoff: &ReviewHandoff<'_>,
        attachments: &[StoreAttachment<'_>],
        now: i64,
    ) -> KanbanResult<bool> {
        for att in attachments {
            if att.filename.trim().is_empty() || att.stored_path.trim().is_empty() {
                return Err(KanbanError::InvalidInput(
                    "attachment filename and stored_path are required".into(),
                ));
            }
        }
        let ReviewHandoff {
            summary,
            reviewer,
            metadata,
            expected_run_id,
            force,
        } = *handoff;
        let reviewer = reviewer
            .map(|r| r.trim().to_string())
            .filter(|r| !r.is_empty());
        self.write_txn(|tx| {
            if !parents_satisfied(tx, task_id)? {
                return Ok(false);
            }
            let Some(cur) = load_task(tx, task_id)? else {
                return Ok(false);
            };
            if live_claim_blocks(&cur, now, expected_run_id, force) {
                return Err(KanbanError::LiveClaim {
                    task_id: task_id.to_string(),
                });
            }
            // Implementer: the active run's profile, else the assignee
            // when it is not the reviewer (never reviewer-as-self).
            let mut implementer: Option<String> = None;
            if let Some(rid) = cur.current_run_id {
                implementer = tx
                    .query_row(
                        "SELECT profile FROM task_runs WHERE id = ?1",
                        [rid],
                        |row| row.get::<_, Option<String>>(0),
                    )
                    .optional()?
                    .flatten();
            }
            if implementer.is_none() && cur.assignee.is_some() && cur.assignee != reviewer {
                implementer = cur.assignee.clone();
            }
            let n = tx.execute(
                "UPDATE tasks SET status = 'review', claim_lock = NULL, \
                    claim_expires = NULL, worker_pid = NULL, worker_started_at = NULL, \
                    assignee = COALESCE(?1, assignee) \
                 WHERE id = ?2 AND status IN ('running', 'ready') \
                   AND (?3 IS NULL OR current_run_id = ?3)",
                rusqlite::params![reviewer, task_id, expected_run_id],
            )?;
            if n != 1 {
                return Ok(false);
            }
            insert_attachments_in_tx(tx, task_id, attachments, now)?;
            let run_id = end_or_synthesize_run(
                tx,
                task_id,
                &EndRun {
                    status: Some("review"),
                    summary,
                    metadata: metadata.cloned(),
                    ..EndRun::new("review_requested", now)
                },
                summary.is_some() || metadata.is_some(),
                implementer.clone(),
            )?;
            let first = first_line(summary, 400);
            append_event(
                tx,
                task_id,
                "review_requested",
                Some(json!({
                    "summary": (!first.is_empty()).then_some(first),
                    "implementer": implementer,
                    "reviewer": reviewer,
                })),
                run_id,
                now,
            )?;
            Ok(true)
        })
    }

    /// Send a task under active review back to its implementer
    /// (Python `request_changes`). Returns the implementer on
    /// success, `None` when refused (not a review run, run mismatch,
    /// no durable implementer provenance, empty reason).
    pub fn request_changes(
        &self,
        task_id: &str,
        reason: &str,
        expected_run_id: Option<i64>,
        now: i64,
    ) -> KanbanResult<Option<String>> {
        let reason = reason.trim();
        if reason.is_empty() {
            return Ok(None);
        }
        self.write_txn(|tx| {
            let Some(cur) = load_task(tx, task_id)? else {
                return Ok(None);
            };
            let Some(rid) = cur.current_run_id else {
                return Ok(None);
            };
            if cur.status != TaskStatus::Running {
                return Ok(None);
            }
            if let Some(exp) = expected_run_id
                && exp != rid
            {
                return Ok(None);
            }
            // The active run must have been claimed from review.
            let claimed = crate::db::latest_event_payload(tx, task_id, "claimed", Some(rid))?;
            if claimed
                .as_ref()
                .and_then(|p| p.get("source_status"))
                .and_then(|v| v.as_str())
                != Some("review")
            {
                return Ok(None);
            }
            let requested = crate::db::latest_event_payload(tx, task_id, "review_requested", None)?;
            let implementer = requested
                .as_ref()
                .and_then(|p| p.get("implementer"))
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            let Some(implementer) = implementer else {
                return Ok(None);
            };
            let reviewer = cur.assignee.clone();
            let landing = landing_status(tx, task_id)?;
            let n = tx.execute(
                "UPDATE tasks SET status = ?1, assignee = ?2, claim_lock = NULL, \
                    claim_expires = NULL, worker_pid = NULL, worker_started_at = NULL \
                 WHERE id = ?3 AND status = 'running' AND current_run_id = ?4",
                rusqlite::params![landing.as_str(), implementer, task_id, rid],
            )?;
            if n != 1 {
                return Ok(None);
            }
            end_run(
                tx,
                task_id,
                &EndRun {
                    status: Some(landing.as_str()),
                    summary: Some(reason),
                    ..EndRun::new("changes_requested", now)
                },
            )?;
            append_event(
                tx,
                task_id,
                "changes_requested",
                Some(json!({
                    "reason": reason,
                    "implementer": implementer,
                    "reviewer": reviewer,
                    "status": landing.as_str(),
                })),
                Some(rid),
                now,
            )?;
            Ok(Some(implementer))
        })
    }

    /// Reopen a `review` task for the implementer (`review -> ready|todo`,
    /// Python `reopen_review_task`). Preserves failure counters.
    pub fn reopen_review_task(&self, task_id: &str, now: i64) -> KanbanResult<bool> {
        self.write_txn(|tx| {
            reclaim_dangling_run_in(tx, task_id, &[TaskStatus::Review], now)?;
            let landing = landing_status(tx, task_id)?;
            let requested = crate::db::latest_event_payload(tx, task_id, "review_requested", None)?;
            let implementer = requested
                .as_ref()
                .and_then(|p| p.get("implementer"))
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            let n = tx.execute(
                "UPDATE tasks SET status = ?1, current_run_id = NULL, claim_lock = NULL, \
                    claim_expires = NULL, worker_pid = NULL, worker_started_at = NULL, \
                    assignee = COALESCE(?2, assignee) \
                 WHERE id = ?3 AND status = 'review'",
                rusqlite::params![landing.as_str(), implementer, task_id],
            )?;
            if n != 1 {
                return Ok(false);
            }
            append_event(
                tx,
                task_id,
                "review_reopened",
                Some(json!({"status": landing.as_str()})),
                None,
                now,
            )?;
            Ok(true)
        })
    }

    /// Operator promotion `todo|blocked -> ready` (Python
    /// `promote_task`): refused (`Ok(false)`) outside those statuses
    /// or while a parent is unfinished — the claim re-check would
    /// demote it anyway.
    pub fn promote_task(
        &self,
        task_id: &str,
        actor: &str,
        reason: Option<&str>,
        now: i64,
    ) -> KanbanResult<bool> {
        self.write_txn(|tx| {
            let Some(cur) = load_task(tx, task_id)? else {
                return Ok(false);
            };
            if cur.status != TaskStatus::Todo && cur.status != TaskStatus::Blocked {
                return Ok(false);
            }
            if !parents_satisfied(tx, task_id)? {
                return Ok(false);
            }
            let n = tx.execute(
                "UPDATE tasks SET status = 'ready' \
                 WHERE id = ?1 AND status IN ('todo', 'blocked')",
                [task_id],
            )?;
            if n != 1 {
                return Ok(false);
            }
            append_event(
                tx,
                task_id,
                "promoted_manual",
                Some(json!({"actor": actor, "reason": reason})),
                None,
                now,
            )?;
            Ok(true)
        })
    }

    /// Dry-run promote (upstream `promote_task(dry_run=True)`):
    /// validates status and parent satisfaction only, writes
    /// nothing. Returns `(would_promote, refusal_reason)`.
    pub fn promote_task_dry_run(&self, task_id: &str) -> KanbanResult<(bool, Option<String>)> {
        let Some(cur) = self.get_task(task_id)? else {
            return Ok((false, Some(format!("task {task_id} not found"))));
        };
        if cur.status != TaskStatus::Todo && cur.status != TaskStatus::Blocked {
            return Ok((
                false,
                Some(format!(
                    "task {task_id} is {:?}; promote only applies to 'todo' or 'blocked'",
                    cur.status.as_str()
                )),
            ));
        }
        let unsatisfied = self.unsatisfied_parents(task_id)?;
        if !unsatisfied.is_empty() {
            return Ok((
                false,
                Some(format!(
                    "unsatisfied parent dependencies: {}",
                    unsatisfied
                        .iter()
                        .map(|(pid, _)| pid.clone())
                        .collect::<Vec<_>>()
                        .join(", ")
                )),
            ));
        }
        Ok((true, None))
    }

    /// Dry-run complete: previews every completion gate (parents,
    /// PR exact-head, empty evidence, live claim, run-id CAS,
    /// eligible status) in gate order, writing nothing — the real
    /// gates append auditable events, dry-run never does.
    pub fn dry_run_complete_task(
        &self,
        task_id: &str,
        opts: &CompleteOpts,
        now: i64,
    ) -> KanbanResult<DryCompleteReport> {
        let refuse = |reason: String, status: Option<TaskStatus>| DryCompleteReport {
            would_complete: false,
            reason: Some(reason),
            status,
        };
        let Some(task) = self.get_task(task_id)? else {
            return Ok(refuse(format!("task {task_id} not found"), None));
        };
        let status = task.status;
        if !self.with_connection(|conn| parents_satisfied(conn, task_id))? {
            return Ok(refuse(
                "unsatisfied parent dependencies".to_string(),
                Some(status),
            ));
        }
        if let Some(expected) = task.pr_expected_head_sha.as_deref()
            && !observed_matches(expected, opts.observed_pr_head_sha.as_deref())
        {
            return Ok(refuse(
                format!(
                    "PR head mismatch: expected {expected}, observed {:?}",
                    opts.observed_pr_head_sha
                ),
                Some(status),
            ));
        }
        let has_evidence = self.with_connection(|conn| {
            completion_has_evidence(conn, task_id, &task, opts, None, &[])
        })?;
        if !has_evidence {
            return Ok(refuse(
                "no completion evidence (result/summary empty)".to_string(),
                Some(status),
            ));
        }
        if live_claim_blocks(&task, now, opts.expected_run_id, opts.force) {
            return Ok(refuse(
                "task is running under a live claim; pass expected_run_id or force".to_string(),
                Some(status),
            ));
        }
        if let Some(expected_run) = opts.expected_run_id
            && task.current_run_id != Some(expected_run)
        {
            return Ok(refuse(
                "expected_run_id does not match the task's current run".to_string(),
                Some(status),
            ));
        }
        if !matches!(
            status,
            TaskStatus::Running | TaskStatus::Ready | TaskStatus::Blocked | TaskStatus::Review
        ) {
            return Ok(refuse(
                format!(
                    "task is {}; complete requires running, ready, blocked, or review",
                    status.as_str()
                ),
                Some(status),
            ));
        }
        Ok(DryCompleteReport {
            would_complete: true,
            reason: None,
            status: Some(status),
        })
    }

    /// Dry-run block: previews the classify-in-place and
    /// running/ready transition rules (including the `dependency`
    /// re-kind to sticky `needs_input` and the recurrence loop
    /// routing) without mutating the task, its run, or events.
    pub fn dry_run_block_task(
        &self,
        task_id: &str,
        kind: Option<BlockKind>,
        expected_run_id: Option<i64>,
        force: bool,
        now: i64,
    ) -> KanbanResult<DryBlockReport> {
        let refuse = |reason: String| DryBlockReport {
            would_block: false,
            reason: Some(reason),
            landed_status: None,
            requested_kind: kind,
            effective_kind: kind,
        };
        let Some(cur) = self.get_task(task_id)? else {
            return Ok(refuse(format!("task {task_id} not found")));
        };
        if cur.status == TaskStatus::Blocked {
            if kind.is_none() {
                return Ok(refuse(
                    "task is blocked without a kind; nothing to classify".to_string(),
                ));
            }
            if expected_run_id.is_some() {
                return Ok(refuse(
                    "a parked blocked card has no live run to own; expected_run_id refused"
                        .to_string(),
                ));
            }
            if cur.block_kind.is_some() {
                return Ok(refuse(
                    "task is already blocked with a typed kind".to_string(),
                ));
            }
            if cur.current_run_id.is_some() {
                return Ok(refuse(
                    "task is blocked with a live run; classify-in-place refused".to_string(),
                ));
            }
            return Ok(DryBlockReport {
                would_block: true,
                reason: None,
                landed_status: Some(TaskStatus::Blocked),
                requested_kind: kind,
                effective_kind: kind,
            });
        }
        if cur.status != TaskStatus::Running && cur.status != TaskStatus::Ready {
            return Ok(refuse(format!(
                "task is {}; block requires running or ready",
                cur.status.as_str()
            )));
        }
        if !force
            && let Some(expected_run) = expected_run_id
            && cur.current_run_id != Some(expected_run)
        {
            return Ok(refuse(
                "expected_run_id does not match the task's current run".to_string(),
            ));
        }
        if live_claim_blocks(&cur, now, expected_run_id, force) {
            return Ok(refuse(
                "task is running under a live claim; pass expected_run_id or operator force"
                    .to_string(),
            ));
        }
        let source_status = if cur.status == TaskStatus::Running {
            self.with_connection(|conn| retry_status_for_run(conn, task_id, cur.current_run_id))?
        } else {
            TaskStatus::Ready
        };
        let mut effective_kind = kind;
        if kind == Some(BlockKind::Dependency)
            && self.with_connection(|conn| parents_satisfied(conn, task_id))?
        {
            effective_kind = Some(BlockKind::NeedsInput);
        }
        let (landed, _, _) = route_block(
            effective_kind,
            None,
            source_status,
            cur.block_kind,
            cur.block_recurrences,
        );
        Ok(DryBlockReport {
            would_block: true,
            reason: None,
            landed_status: Some(landed),
            requested_kind: kind,
            effective_kind,
        })
    }
}

/// Insert handoff attachment rows (+ `attached` events) inside the
/// caller's transaction, so they commit or roll back together with
/// the lifecycle transition that carries them.
fn insert_attachments_in_tx(
    tx: &Transaction<'_>,
    task_id: &str,
    attachments: &[StoreAttachment<'_>],
    now: i64,
) -> KanbanResult<()> {
    for att in attachments {
        let filename = att.filename.trim();
        tx.execute(
            "INSERT INTO task_attachments \
                (task_id, filename, stored_path, content_type, size, uploaded_by, created_at) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            rusqlite::params![
                task_id,
                filename,
                att.stored_path,
                att.content_type,
                att.size,
                att.uploaded_by,
                now
            ],
        )?;
        append_event(
            tx,
            task_id,
            "attached",
            Some(json!({"filename": filename, "size": att.size, "by": att.uploaded_by})),
            None,
            now,
        )?;
    }
    Ok(())
}

/// Whether handoff `metadata` names artifacts (evidence-bearing).
fn metadata_has_artifacts(metadata: Option<&serde_json::Value>) -> bool {
    metadata
        .and_then(|m| m.get("artifacts"))
        .and_then(|v| v.as_array())
        .is_some_and(|a| !a.is_empty())
}

/// Completion evidence for the empty-evidence gate: this call's
/// result/summary, the task's stored result, handoff artifacts
/// (pending in-txn attachments or metadata `artifacts`) — and,
/// only from `review`, an evidence-bearing handoff belonging to
/// the CURRENT review cycle: the latest `review_requested` event's
/// summary, the closing run row linked from that event (`run_id`
/// on the event) with a summary or metadata artifacts, or an
/// `attached` event recorded after the previous cycle ended (see
/// [`review_cycle_boundary`]; every attachment row is committed in
/// the same transaction as its `attached` event). Evidence from
/// an earlier cycle never qualifies: a bare re-entry into
/// `review` must not ride a previous cycle's handoff to an empty
/// approval. A `review` card reached without any of those has no
/// evidence and the gate refuses.
fn completion_has_evidence(
    conn: &rusqlite::Connection,
    task_id: &str,
    task: &Task,
    opts: &CompleteOpts,
    metadata: Option<&serde_json::Value>,
    pending_attachments: &[StoreAttachment<'_>],
) -> KanbanResult<bool> {
    if substantive(opts.result.as_deref())
        || substantive(opts.summary.as_deref())
        || substantive(task.result.as_deref())
        || !pending_attachments.is_empty()
        || metadata_has_artifacts(metadata)
    {
        return Ok(true);
    }
    if task.status != TaskStatus::Review {
        return Ok(false);
    }
    let Some(cycle) = latest_review_requested_event(conn, task_id)? else {
        return Ok(false);
    };
    let Some(boundary) = review_cycle_boundary(conn, task_id, cycle.event_id)? else {
        return Ok(false);
    };
    if let Some(summary) = cycle
        .payload
        .as_ref()
        .and_then(|p| p.get("summary"))
        .and_then(|v| v.as_str())
        && substantive(Some(summary))
    {
        return Ok(true);
    }
    if let Some(run_id) = cycle.run_id {
        let row: Option<(Option<String>, Option<String>)> = conn
            .query_row(
                "SELECT summary, metadata FROM task_runs \
                 WHERE id = ?1 AND task_id = ?2 AND outcome = 'review_requested'",
                rusqlite::params![run_id, task_id],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )
            .optional()?;
        if let Some((summary, meta_text)) = row {
            if substantive(summary.as_deref()) {
                return Ok(true);
            }
            if let Some(text) = meta_text.as_deref()
                && let Ok(value) = serde_json::from_str::<serde_json::Value>(text)
                && metadata_has_artifacts(Some(&value))
            {
                return Ok(true);
            }
        }
    }
    let exists = conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM task_events \
         WHERE task_id = ?1 AND kind = 'attached' AND id > ?2)",
        rusqlite::params![task_id, boundary],
        |row| row.get(0),
    )?;
    Ok(exists)
}

/// Pure block routing (Python `_route_block`): returns
/// `(new_status, event_kind, payload)`.
fn route_block(
    kind: Option<BlockKind>,
    reason: Option<&str>,
    source_status: TaskStatus,
    prev_kind: Option<BlockKind>,
    prev_recurrences: i64,
) -> (TaskStatus, &'static str, serde_json::Value) {
    if kind == Some(BlockKind::Dependency) {
        return (
            TaskStatus::Todo,
            "dependency_wait",
            json!({
                "reason": reason,
                "kind": "dependency",
                "source_status": source_status.as_str(),
            }),
        );
    }
    let recurrences = if prev_kind == kind {
        prev_recurrences + 1
    } else {
        1
    };
    let mut payload = json!({
        "reason": reason,
        "kind": kind.map(|k| k.as_str()),
        "recurrences": recurrences,
        "source_status": source_status.as_str(),
    });
    if recurrences >= BLOCK_RECURRENCE_LIMIT {
        payload["limit"] = json!(BLOCK_RECURRENCE_LIMIT);
        (TaskStatus::Triage, "block_loop_detected", payload)
    } else {
        (TaskStatus::Blocked, "blocked", payload)
    }
}

impl crate::db::KanbanDb {
    /// Remove a dependency edge (Python `unlink_tasks`): audits
    /// `unlinked` on the child and re-promotes it immediately when
    /// the removal lands. `Ok(false)` when no such edge exists.
    pub fn unlink_tasks(&self, parent_id: &str, child_id: &str, now: i64) -> KanbanResult<bool> {
        let removed = self.write_txn(|tx| {
            let n = tx.execute(
                "DELETE FROM task_links WHERE parent_id = ?1 AND child_id = ?2",
                rusqlite::params![parent_id, child_id],
            )?;
            if n > 0 {
                append_event(
                    tx,
                    child_id,
                    "unlinked",
                    Some(json!({"parent": parent_id, "child": child_id})),
                    None,
                    now,
                )?;
            }
            Ok(n > 0)
        })?;
        if removed {
            let _ = self.recompute_ready(DEFAULT_FAILURE_LIMIT, now);
        }
        Ok(removed)
    }

    /// Direct parent ids, sorted (Python `parent_ids`).
    pub fn parent_ids(&self, task_id: &str) -> KanbanResult<Vec<String>> {
        self.linked_ids(task_id, true)
    }

    /// Direct child ids, sorted (Python `child_ids`).
    pub fn child_ids(&self, task_id: &str) -> KanbanResult<Vec<String>> {
        self.linked_ids(task_id, false)
    }

    fn linked_ids(&self, task_id: &str, want_parents: bool) -> KanbanResult<Vec<String>> {
        let sql = if want_parents {
            "SELECT parent_id FROM task_links WHERE child_id = ?1 ORDER BY parent_id"
        } else {
            "SELECT child_id FROM task_links WHERE parent_id = ?1 ORDER BY child_id"
        };
        self.with_connection(|conn| {
            let mut stmt = conn.prepare(sql)?;
            let mut rows = stmt.query([task_id])?;
            let mut out = Vec::new();
            while let Some(row) = rows.next()? {
                out.push(row.get(0)?);
            }
            Ok(out)
        })
    }

    /// Operator reclaim regardless of TTL (Python `reclaim_task`,
    /// minus worker termination — this kernel never signals
    /// processes): CAS on the previous claim lock restores the
    /// run's retry phase, closes the run `reclaimed` and resets the
    /// failure counter, all in one transaction. `Ok(false)` when
    /// not running / nothing claimed.
    pub fn reclaim_task(
        &self,
        task_id: &str,
        reason: Option<&str>,
        now: i64,
    ) -> KanbanResult<bool> {
        self.write_txn(|tx| reclaim_in(tx, task_id, None, reason, now))
    }

    /// Dashboard reclaim fenced on the run the operator saw. With
    /// `expected_run`, the reclaim lands only while
    /// `tasks.current_run_id` is that run and the run is still open
    /// and owned by `task_id`; a stale click after the task moved on
    /// to a replacement worker is `Ok(false)` and leaves the
    /// replacement's lock, run and failure streak untouched. `None`
    /// reclaims whatever is current, exactly like
    /// [`Self::reclaim_task`]. The status/lock update, the run close,
    /// the `reclaimed` audit and the failure-counter reset share one
    /// transaction, so a concurrent new worker's failure can never
    /// be wiped by a reset that lands after it. Never signals a
    /// process: the old worker observes lease loss through its
    /// heartbeat, and the run-id fence refuses its late result.
    pub fn reclaim_dashboard_run(
        &self,
        task_id: &str,
        expected_run: Option<i64>,
        reason: Option<&str>,
        now: i64,
    ) -> KanbanResult<bool> {
        self.write_txn(|tx| reclaim_in(tx, task_id, expected_run, reason, now))
    }

    /// Dashboard reassignment (Python `reassign_task`, minus worker
    /// termination). `reclaim_first` reclaims a running task's
    /// current claim (reason defaults to `reassign`; a task that is
    /// not running is not reclaimed) and assigns in the same
    /// transaction, so no worker can claim under the old assignee
    /// in between. Without it, a task running under a claim is
    /// `Ok(false)` and nothing changes; a missing task is
    /// `Ok(false)`. The assignment reuses [`Self::assign_task`]'s
    /// normalization, `assigned` audit and changed-assignee failure
    /// reset.
    pub fn reassign_dashboard_task(
        &self,
        task_id: &str,
        assignee: Option<&str>,
        reclaim_first: bool,
        reason: Option<&str>,
        now: i64,
    ) -> KanbanResult<bool> {
        let profile = canonical_assignee(assignee);
        let reason = match reason {
            Some(r) if !r.trim().is_empty() => r,
            _ => DEFAULT_REASSIGN_REASON,
        };
        self.write_txn(|tx| {
            let Some(before) = load_task(tx, task_id)? else {
                return Ok(false);
            };
            if reclaim_first && before.status == TaskStatus::Running {
                reclaim_in(tx, task_id, None, Some(reason), now)?;
            }
            let Some(cur) = load_task(tx, task_id)? else {
                return Ok(false);
            };
            if is_claimed_running(&cur) {
                return Ok(false);
            }
            assign_in(tx, &cur, profile.as_deref(), now)?;
            Ok(true)
        })
    }

    /// Edit whitelisted fields (Python `edit_task`): `title`/`body`/
    /// `priority`, plus `result` backfill on `done` tasks only
    /// (refused `Ok(false)` otherwise, and when nothing is set).
    /// Priority edits audit `reprioritized`; other edits `edited`.
    /// A result backfill also refreshes the latest completed run's
    /// summary (synthesizing one when none exists).
    pub fn edit_task(&self, task_id: &str, edit: &EditTask, now: i64) -> KanbanResult<bool> {
        self.write_txn(|tx| {
            let Some(cur) = load_task(tx, task_id)? else {
                return Ok(false);
            };
            if edit.result.is_some() && cur.status != TaskStatus::Done {
                return Ok(false);
            }
            let mut sets: Vec<&str> = Vec::new();
            if edit.title.is_some() {
                sets.push("title = ?");
            }
            if edit.body.is_some() {
                sets.push("body = ?");
            }
            if edit.priority.is_some() {
                sets.push("priority = ?");
            }
            if edit.result.is_some() {
                sets.push("result = ?");
            }
            if sets.is_empty() {
                return Ok(false);
            }
            let sql = format!("UPDATE tasks SET {} WHERE id = ?", sets.join(", "));
            let mut params: Vec<rusqlite::types::Value> = Vec::new();
            if let Some(title) = &edit.title {
                params.push(rusqlite::types::Value::Text(title.clone()));
            }
            if let Some(body) = &edit.body {
                params.push(rusqlite::types::Value::Text(body.clone()));
            }
            if let Some(priority) = edit.priority {
                params.push(rusqlite::types::Value::Integer(priority));
            }
            if let Some(result) = &edit.result {
                params.push(rusqlite::types::Value::Text(result.clone()));
            }
            params.push(rusqlite::types::Value::Text(task_id.to_string()));
            let n = tx.execute(&sql, rusqlite::params_from_iter(params))?;
            if n != 1 {
                return Ok(false);
            }
            if let Some(priority) = edit.priority {
                append_event(
                    tx,
                    task_id,
                    "reprioritized",
                    Some(json!({"priority": priority})),
                    None,
                    now,
                )?;
            }
            if let Some(result) = &edit.result {
                let summary = first_line(Some(result), 400);
                let run_id: i64 = match tx.query_row(
                    "SELECT id FROM task_runs WHERE task_id = ?1 AND outcome = 'completed' \
                     ORDER BY COALESCE(ended_at, started_at, 0) DESC, id DESC LIMIT 1",
                    [task_id],
                    |row| row.get(0),
                ) {
                    Ok(id) => {
                        tx.execute(
                            "UPDATE task_runs SET summary = ?1 WHERE id = ?2",
                            rusqlite::params![summary, id],
                        )?;
                        id
                    }
                    Err(rusqlite::Error::QueryReturnedNoRows) => crate::db::synthesize_ended_run(
                        tx,
                        task_id,
                        "completed",
                        Some(&summary),
                        None,
                        None,
                        now,
                    )?,
                    Err(e) => return Err(e.into()),
                };
                append_event(
                    tx,
                    task_id,
                    "edited",
                    Some(json!({
                        "fields": ["result", "summary"],
                        "result_len": result.len(),
                        "summary": (!summary.is_empty()).then_some(summary),
                    })),
                    Some(run_id),
                    now,
                )?;
            } else {
                let mut fields: Vec<&str> = Vec::new();
                if edit.title.is_some() {
                    fields.push("title");
                }
                if edit.body.is_some() {
                    fields.push("body");
                }
                if !fields.is_empty() {
                    append_event(
                        tx,
                        task_id,
                        "edited",
                        Some(json!({"fields": fields})),
                        None,
                        now,
                    )?;
                }
            }
            Ok(true)
        })
    }
}

impl crate::db::KanbanDb {
    /// Specify a triage task (Python `specify_triage_task`): update
    /// changed fields and move `triage -> todo` in one transaction;
    /// an audit comment is written only when a field changed.
    /// `Ok(false)` outside triage. Blank title refuses.
    pub fn specify_triage_task(
        &self,
        task_id: &str,
        title: Option<&str>,
        body: Option<&str>,
        assignee: Option<&str>,
        author: Option<&str>,
        now: i64,
    ) -> KanbanResult<bool> {
        if let Some(t) = title
            && t.trim().is_empty()
        {
            return Err(KanbanError::InvalidInput("title cannot be blank".into()));
        }
        let assignee = canonical_assignee(assignee);
        let landed = self.write_txn(|tx| {
            let Some(cur) = load_task(tx, task_id)? else {
                return Ok(false);
            };
            if cur.status != TaskStatus::Triage {
                return Ok(false);
            }
            let mut sets: Vec<String> = vec!["status = 'todo'".to_string()];
            let mut changed: Vec<&str> = Vec::new();
            let mut params: Vec<rusqlite::types::Value> = Vec::new();
            if let Some(t) = title
                && t.trim() != cur.title
            {
                sets.push("title = ?".to_string());
                params.push(rusqlite::types::Value::Text(t.trim().to_string()));
                changed.push("title");
            }
            if let Some(b) = body
                && b != cur.body.as_deref().unwrap_or("")
            {
                sets.push("body = ?".to_string());
                params.push(rusqlite::types::Value::Text(b.to_string()));
                changed.push("body");
            }
            if let Some(a) = &assignee
                && cur.assignee.as_deref() != Some(a.as_str())
            {
                sets.push("assignee = ?".to_string());
                params.push(rusqlite::types::Value::Text(a.clone()));
                changed.push("assignee");
            }
            params.push(rusqlite::types::Value::Text(task_id.to_string()));
            let sql = format!(
                "UPDATE tasks SET {} WHERE id = ? AND status = 'triage'",
                sets.join(", ")
            );
            let n = tx.execute(&sql, rusqlite::params_from_iter(params))?;
            if n != 1 {
                return Ok(false);
            }
            if !changed.is_empty()
                && let Some(author) = author.map(str::trim).filter(|s| !s.is_empty())
            {
                tx.execute(
                    "INSERT INTO task_comments (task_id, author, body, created_at) \
                     VALUES (?1, ?2, ?3, ?4)",
                    rusqlite::params![
                        task_id,
                        author,
                        format!(
                            "Specified — updated {} and promoted to todo.",
                            changed.join(", ")
                        ),
                        now
                    ],
                )?;
            }
            let payload = if changed.is_empty() {
                None
            } else {
                Some(json!({"changed_fields": changed}))
            };
            append_event(tx, task_id, "specified", payload, None, now)?;
            Ok(true)
        })?;
        if landed {
            let _ = self.recompute_ready(DEFAULT_FAILURE_LIMIT, now);
        }
        Ok(landed)
    }

    /// Archive a task (Python `archive_task`, minus worker
    /// termination — this kernel never signals processes; the run
    /// fence still closes the active run). CAS `status != archived`,
    /// clears claim/worker fields, ends the active run `reclaimed`,
    /// audits `archived`, strips the task's notify subscriptions
    /// (the transfer scrub's per-task analogue), then promotes
    /// children via `recompute_ready`. Completion booking afterwards loses the
    /// run fence (no current run remains).
    pub fn archive_task(&self, task_id: &str, now: i64) -> KanbanResult<bool> {
        let landed = self.write_txn(|tx| {
            let n = tx.execute(
                "UPDATE tasks SET status = 'archived', claim_lock = NULL, \
                    claim_expires = NULL, worker_pid = NULL, worker_started_at = NULL \
                 WHERE id = ?1 AND status != 'archived'",
                [task_id],
            )?;
            if n != 1 {
                return Ok(false);
            }
            let run_id = end_run(
                tx,
                task_id,
                &EndRun {
                    status: Some("reclaimed"),
                    summary: Some("task archived with run still active"),
                    ..EndRun::new("reclaimed", now)
                },
            )?;
            append_event(tx, task_id, "archived", None, run_id, now)?;
            tx.execute(
                "DELETE FROM kanban_notify_subs WHERE task_id = ?1",
                [task_id],
            )?;
            Ok(true)
        })?;
        if landed {
            let _ = self.recompute_ready(DEFAULT_FAILURE_LIMIT, now);
        }
        Ok(landed)
    }

    /// Hard-delete an ARCHIVED task plus every related row in one
    /// transaction (Python `delete_archived_task`): anything else
    /// must be archived first, so data loss takes two deliberate
    /// actions. `Ok(false)` when missing or not archived.
    pub fn delete_archived_task(&self, task_id: &str) -> KanbanResult<bool> {
        self.write_txn(|tx| {
            let Some(cur) = load_task(tx, task_id)? else {
                return Ok(false);
            };
            if cur.status != TaskStatus::Archived {
                return Ok(false);
            }
            delete_task_relations(tx, task_id)?;
            let n = tx.execute("DELETE FROM tasks WHERE id = ?1", [task_id])?;
            Ok(n == 1)
        })
    }

    /// Hard-delete a task and its related rows in one transaction
    /// (Python `delete_task` kernel parity; surfaces gate on the
    /// archived-only variant). `Ok(false)` when not found.
    pub fn delete_task(&self, task_id: &str, now: i64) -> KanbanResult<bool> {
        let landed = self.write_txn(|tx| {
            let n = tx.execute("DELETE FROM tasks WHERE id = ?1", [task_id])?;
            if n != 1 {
                return Ok(false);
            }
            delete_task_relations(tx, task_id)?;
            Ok(true)
        })?;
        if landed {
            let _ = self.recompute_ready(DEFAULT_FAILURE_LIMIT, now);
        }
        Ok(landed)
    }

    /// Fan a triage task out into children and move the root to
    /// `todo` (Python `decompose_triage_task`): atomic in one
    /// transaction; the graph is validated DB-free first (titles,
    /// parent indices, Kahn cycle check). Children inherit the
    /// root's tenant/workspace kind (path inherits only for
    /// non-worktree kinds). The root links under EVERY child and
    /// wakes when all complete. Returns child ids in input order,
    /// or `Ok(None)` when children is empty, the root is missing /
    /// not in triage, or it already decomposed.
    pub fn decompose_triage_task(
        &self,
        task_id: &str,
        root_assignee: Option<&str>,
        children: &[DecomposedChild],
        author: Option<&str>,
        auto_promote: bool,
        now: i64,
    ) -> KanbanResult<Option<Vec<String>>> {
        if children.is_empty() {
            return Ok(None);
        }
        validate_decompose_children(children)?;
        let root_assignee = canonical_assignee(root_assignee);
        let author_text = author.map(str::trim).filter(|s| !s.is_empty());
        let child_ids = self.write_txn(|tx| {
            let Some(root) = load_task(tx, task_id)? else {
                return Ok(None);
            };
            if root.status != TaskStatus::Triage {
                return Ok(None);
            }
            let already: bool = tx.query_row(
                "SELECT EXISTS(SELECT 1 FROM task_events WHERE task_id = ?1 AND kind = 'decomposed')",
                [task_id],
                |row| row.get(0),
            )?;
            if already {
                return Ok(None);
            }
            let mut ids: Vec<String> = Vec::with_capacity(children.len());
            for child in children {
                let new_id = new_task_id();
                let ws_kind = root.workspace_kind.clone();
                let ws_path = if ws_kind == "worktree" {
                    None
                } else {
                    root.workspace_path.clone()
                };
                tx.execute(
                    "INSERT INTO tasks (id, title, body, assignee, status, workspace_kind, \
                        workspace_path, tenant, created_at, created_by) \
                     VALUES (?1, ?2, ?3, ?4, 'todo', ?5, ?6, ?7, ?8, ?9)",
                    rusqlite::params![
                        new_id,
                        child.title.trim(),
                        child.body,
                        canonical_assignee(child.assignee.as_deref()),
                        ws_kind,
                        ws_path,
                        root.tenant,
                        now,
                        author_text.unwrap_or("decomposer"),
                    ],
                )?;
                append_event(
                    tx,
                    &new_id,
                    "created",
                    Some(json!({
                        "by": author_text.unwrap_or("decomposer"),
                        "from_decompose_of": task_id,
                    })),
                    None,
                    now,
                )?;
                ids.push(new_id);
            }
            for (idx, child) in children.iter().enumerate() {
                for &p in &child.parents {
                    tx.execute(
                        "INSERT OR IGNORE INTO task_links (parent_id, child_id) VALUES (?1, ?2)",
                        rusqlite::params![ids[p], ids[idx]],
                    )?;
                    append_event(
                        tx,
                        &ids[idx],
                        "linked",
                        Some(json!({"parent": ids[p], "child": ids[idx]})),
                        None,
                        now,
                    )?;
                }
            }
            // Inherit after every child event (created + linked) is
            // appended, so inherited cursors sit at each child's
            // current max and no synthetic event replays.
            for cid in &ids {
                inherit_notify_subs(tx, cid, &[task_id], now)?;
            }
            for cid in &ids {
                tx.execute(
                    "INSERT OR IGNORE INTO task_links (parent_id, child_id) VALUES (?1, ?2)",
                    rusqlite::params![cid, task_id],
                )?;
            }
            match &root_assignee {
                Some(a) => {
                    tx.execute(
                        "UPDATE tasks SET status = 'todo', assignee = ?1 WHERE id = ?2",
                        rusqlite::params![a, task_id],
                    )?;
                }
                None => {
                    tx.execute(
                        "UPDATE tasks SET status = 'todo' WHERE id = ?1",
                        [task_id],
                    )?;
                }
            }
            if let Some(author) = author_text {
                tx.execute(
                    "INSERT INTO task_comments (task_id, author, body, created_at) \
                     VALUES (?1, ?2, ?3, ?4)",
                    rusqlite::params![
                        task_id,
                        author,
                        format!(
                            "Decomposed into {}. Root will wake when all children complete.",
                            ids.join(", ")
                        ),
                        now
                    ],
                )?;
            }
            append_event(
                tx,
                task_id,
                "decomposed",
                Some(json!({"child_ids": ids, "root_assignee": root_assignee})),
                None,
                now,
            )?;
            Ok(Some(ids))
        })?;
        if child_ids.is_some() && auto_promote {
            let _ = self.recompute_ready(DEFAULT_FAILURE_LIMIT, now);
        }
        Ok(child_ids)
    }
}

/// Structured blackboard comment prefix (upstream
/// `BLACKBOARD_PREFIX` in `kanban_swarm.py`).
pub const SWARM_BLACKBOARD_PREFIX: &str = "[swarm:blackboard] ";

impl crate::db::KanbanDb {
    /// Atomically create a Kanban Swarm v1 graph (upstream
    /// `create_swarm`): a planning root that starts `blocked` and
    /// is completed inline in the same transaction so parallel
    /// workers can dispatch while the root stays the shared
    /// blackboard, one `ready`/`todo` worker per spec under the
    /// root, a verifier waiting on every worker, and a
    /// synthesizer waiting on the verifier. The topology is
    /// recorded as a structured blackboard comment on the root;
    /// an idempotent replay recovers it instead of duplicating
    /// the graph. `recompute_ready` runs after commit when the
    /// root activated.
    pub fn create_swarm(&self, spec: &SwarmSpec, now: i64) -> KanbanResult<SwarmCreated> {
        let goal = spec.goal.trim().to_string();
        if goal.is_empty() {
            return Err(KanbanError::InvalidInput("goal is required".into()));
        }
        if spec.verifier_assignee.trim().is_empty() {
            return Err(KanbanError::InvalidInput(
                "verifier_assignee is required".into(),
            ));
        }
        if spec.synthesizer_assignee.trim().is_empty() {
            return Err(KanbanError::InvalidInput(
                "synthesizer_assignee is required".into(),
            ));
        }
        if spec.workers.is_empty() {
            return Err(KanbanError::InvalidInput(
                "at least one worker is required".into(),
            ));
        }
        for (i, w) in spec.workers.iter().enumerate() {
            if w.profile.trim().is_empty() {
                return Err(KanbanError::InvalidInput(format!(
                    "workers[{}].profile is required",
                    i + 1
                )));
            }
            if w.title.trim().is_empty() {
                return Err(KanbanError::InvalidInput(format!(
                    "workers[{}].title is required",
                    i + 1
                )));
            }
        }
        let created_by = if spec.created_by.trim().is_empty() {
            "swarm-orchestrator".to_string()
        } else {
            spec.created_by.trim().to_string()
        };
        let root_title = spec.root_title.clone().unwrap_or_else(|| {
            let first = goal
                .lines()
                .next()
                .unwrap_or("")
                .chars()
                .take(80)
                .collect::<String>();
            format!("Swarm: {first}")
        });
        let root_body = format!(
            "Kanban Swarm v1 planning/root card. This card is completed \
             immediately so parallel workers can start while it remains the \
             shared blackboard and audit anchor.\n\nGoal:\n{goal}"
        );
        let common = |title: String,
                      body: Option<String>,
                      assignee: Option<String>,
                      parents: Vec<String>,
                      priority: i64,
                      skills: Option<Vec<String>>,
                      max_runtime_seconds: Option<i64>,
                      initial_blocked: bool,
                      idempotency_key: Option<String>|
         -> CreateTask {
            CreateTask {
                title,
                body,
                assignee,
                created_by: Some(created_by.clone()),
                workspace_kind: spec.workspace_kind.clone(),
                workspace_path: spec.workspace_path.clone(),
                tenant: spec.tenant.clone(),
                priority,
                parents,
                initial_blocked,
                idempotency_key,
                skills,
                max_runtime_seconds,
                ..Default::default()
            }
        };
        // One transaction for the whole graph (upstream
        // `create_swarm` + `_activate_root_inline`): the dispatcher
        // never sees a half-built swarm.
        let (created, activated) = self.write_txn(|tx| {
            let root_spec = common(
                root_title.clone(),
                Some(root_body.clone()),
                Some(created_by.clone()),
                Vec::new(),
                spec.priority,
                None,
                None,
                true,
                spec.idempotency_key.clone(),
            );
            let root_prep = prepare_create(&root_spec, None)?;
            let root_id = new_task_id();
            let root = self.insert_task(
                tx,
                TaskInsert {
                    task_id: &root_id,
                    spec: &root_spec,
                    title: &root_prep.title,
                    workspace_kind: &root_prep.workspace_kind,
                    branch_name: root_prep.branch_name.as_deref(),
                    assignee: root_prep.assignee.as_deref(),
                    parents: &root_prep.parents,
                    contract: root_prep.contract.as_deref(),
                    pr_url: root_prep.pr_url.as_deref(),
                    pr_expected_head_sha: root_prep.pr_expected_head_sha.as_deref(),
                    reasoning_effort: root_prep.reasoning_effort.as_deref(),
                    skills: root_prep.skills.as_ref(),
                    workspace_path: root_spec.workspace_path.as_deref(),
                    project_id: None,
                    now,
                },
            )?;
            let root_id = root.id.clone();
            // Idempotency may have returned an existing root:
            // recover its topology from the blackboard.
            if let Some(existing) = swarm_topology_in(tx, &root_id)? {
                return Ok((existing, false));
            }
            let context_suffix = format!(
                "\n\n## Swarm protocol\n- Swarm root / shared blackboard: `{root_id}`.\n\
                 - Read sibling/parent handoffs from Kanban context before working.\n\
                 - Put machine-readable facts in completion metadata.\n\
                 - Put cross-worker notes on the root task using structured comments.\n\
                 - Goal: {goal}\n"
            );
            let mut worker_ids: Vec<String> = Vec::with_capacity(spec.workers.len());
            for w in &spec.workers {
                let ws = common(
                    w.title.clone(),
                    Some(format!("{}{context_suffix}", w.body)),
                    Some(w.profile.clone()),
                    vec![root_id.clone()],
                    if w.priority != 0 {
                        w.priority
                    } else {
                        spec.priority
                    },
                    (!w.skills.is_empty()).then(|| w.skills.clone()),
                    w.max_runtime_seconds,
                    false,
                    None,
                );
                let prep = prepare_create(&ws, None)?;
                let wid = new_task_id();
                let task = self.insert_task(tx, swarm_insert(&wid, &ws, &prep, now))?;
                worker_ids.push(task.id);
            }
            let verifier_spec = common(
                spec.verifier_title.clone(),
                Some(format!(
                    "Review every worker handoff and blackboard update. Gate the swarm: \
                     complete only with metadata {{\"gate\": \"pass\"}} when evidence is \
                     sufficient; otherwise block with exact missing work.{context_suffix}"
                )),
                Some(spec.verifier_assignee.clone()),
                worker_ids.clone(),
                spec.priority,
                Some(vec!["requesting-code-review".to_string()]),
                None,
                false,
                None,
            );
            let v_prep = prepare_create(&verifier_spec, None)?;
            let vid = new_task_id();
            let verifier =
                self.insert_task(tx, swarm_insert(&vid, &verifier_spec, &v_prep, now))?;
            let synth_spec = common(
                spec.synthesizer_title.clone(),
                Some(format!(
                    "Synthesize the verified worker outputs into the final deliverable. \
                     Do not start until the verifier has passed the gate.{context_suffix}"
                )),
                Some(spec.synthesizer_assignee.clone()),
                vec![verifier.id.clone()],
                spec.priority,
                Some(vec!["humanizer".to_string()]),
                None,
                false,
                None,
            );
            let s_prep = prepare_create(&synth_spec, None)?;
            let sid = new_task_id();
            let synthesizer =
                self.insert_task(tx, swarm_insert(&sid, &synth_spec, &s_prep, now))?;
            let created = SwarmCreated {
                root_id: root_id.clone(),
                worker_ids,
                verifier_id: verifier.id,
                synthesizer_id: synthesizer.id,
            };
            let mut topology = serde_json::to_value(&created).unwrap_or(serde_json::Value::Null);
            if let serde_json::Value::Object(map) = &mut topology {
                map.insert("goal".to_string(), json!(goal));
            }
            insert_blackboard_comment(tx, &root_id, &created_by, "topology", &topology, now)?;
            // Activate the root inline (upstream
            // `_activate_root_inline`): blocked -> done with a
            // synthesized completed run, same transaction.
            let mut activated = false;
            if let Some(cur) = load_task(tx, &root_id)?
                && cur.status == TaskStatus::Blocked
            {
                let n = tx.execute(
                    "UPDATE tasks SET status = 'done', completed_at = ?1, \
                        claim_lock = NULL, claim_expires = NULL, worker_pid = NULL \
                     WHERE id = ?2 AND status = 'blocked'",
                    rusqlite::params![now, root_id],
                )?;
                if n != 1 {
                    return Err(KanbanError::InvalidInput(
                        "could not activate the completed swarm topology".into(),
                    ));
                }
                let summary = "Swarm topology planned; root remains the shared blackboard.";
                let run_id = crate::db::synthesize_ended_run(
                    tx,
                    &root_id,
                    "completed",
                    Some(summary),
                    Some(json!({
                        "kind": "kanban_swarm_v1",
                        "goal": goal,
                        "worker_count": created.worker_ids.len(),
                    })),
                    None,
                    now,
                )?;
                append_event(
                    tx,
                    &root_id,
                    "completed",
                    Some(json!({"result_len": 0, "summary": summary})),
                    Some(run_id),
                    now,
                )?;
                activated = true;
            }
            Ok((created, activated))
        })?;
        if activated {
            let _ = self.recompute_ready(DEFAULT_FAILURE_LIMIT, now);
        }
        Ok(created)
    }

    /// Append one structured update to a swarm root blackboard
    /// (upstream `post_blackboard_update`).
    pub fn post_swarm_blackboard_update(
        &self,
        root_id: &str,
        author: &str,
        key: &str,
        value: &serde_json::Value,
        now: i64,
    ) -> KanbanResult<i64> {
        if root_id.trim().is_empty() {
            return Err(KanbanError::InvalidInput("root_id is required".into()));
        }
        if author.trim().is_empty() {
            return Err(KanbanError::InvalidInput("author is required".into()));
        }
        if key.trim().is_empty() {
            return Err(KanbanError::InvalidInput("key is required".into()));
        }
        let mut payload = std::collections::BTreeMap::new();
        payload.insert("key".to_string(), json!(key.trim()));
        payload.insert("value".to_string(), value.clone());
        let body = format!(
            "{SWARM_BLACKBOARD_PREFIX}{}",
            serde_json::to_string(&payload).unwrap_or_default()
        );
        self.add_comment(root_id, author.trim(), &body, now)
    }

    /// Merge a swarm root's structured blackboard comments
    /// (upstream `latest_blackboard`): later comments win per key;
    /// `_authors` records the winning author per key.
    pub fn latest_swarm_blackboard(&self, root_id: &str) -> KanbanResult<serde_json::Value> {
        let comments = self.list_comments(root_id)?;
        let mut merged: serde_json::Map<String, serde_json::Value> = serde_json::Map::new();
        let mut authors: serde_json::Map<String, serde_json::Value> = serde_json::Map::new();
        for comment in comments {
            let Some(rest) = comment.body.strip_prefix(SWARM_BLACKBOARD_PREFIX) else {
                continue;
            };
            let Ok(parsed) = serde_json::from_str::<serde_json::Value>(rest) else {
                continue;
            };
            let Some(key) = parsed.get("key").and_then(|v| v.as_str()) else {
                continue;
            };
            if key.is_empty() {
                continue;
            }
            merged.insert(
                key.to_string(),
                parsed
                    .get("value")
                    .cloned()
                    .unwrap_or(serde_json::Value::Null),
            );
            authors.insert(key.to_string(), json!(comment.author));
        }
        if !authors.is_empty() {
            merged.insert("_authors".to_string(), serde_json::Value::Object(authors));
        }
        Ok(serde_json::Value::Object(merged))
    }
}

/// `TaskInsert` for one swarm graph node from its prepared spec.
fn swarm_insert<'a>(
    task_id: &'a str,
    spec: &'a CreateTask,
    prep: &'a PreparedCreate,
    now: i64,
) -> TaskInsert<'a> {
    TaskInsert {
        task_id,
        spec,
        title: &prep.title,
        workspace_kind: &prep.workspace_kind,
        branch_name: prep.branch_name.as_deref(),
        assignee: prep.assignee.as_deref(),
        parents: &prep.parents,
        contract: prep.contract.as_deref(),
        pr_url: prep.pr_url.as_deref(),
        pr_expected_head_sha: prep.pr_expected_head_sha.as_deref(),
        reasoning_effort: prep.reasoning_effort.as_deref(),
        skills: prep.skills.as_ref(),
        workspace_path: spec.workspace_path.as_deref(),
        project_id: None,
        now,
    }
}

/// Insert one blackboard comment inside the caller's transaction.
fn insert_blackboard_comment(
    tx: &Transaction<'_>,
    root_id: &str,
    author: &str,
    key: &str,
    value: &serde_json::Value,
    now: i64,
) -> KanbanResult<()> {
    let mut payload = std::collections::BTreeMap::new();
    payload.insert("key".to_string(), json!(key));
    payload.insert("value".to_string(), value.clone());
    let body = format!(
        "{SWARM_BLACKBOARD_PREFIX}{}",
        serde_json::to_string(&payload).unwrap_or_default()
    );
    tx.execute(
        "INSERT INTO task_comments (task_id, author, body, created_at) \
         VALUES (?1, ?2, ?3, ?4)",
        rusqlite::params![root_id, author, body, now],
    )?;
    append_event(
        tx,
        root_id,
        "commented",
        Some(json!({"author": author, "len": body_len(&payload)})),
        None,
        now,
    )?;
    Ok(())
}

fn body_len(payload: &std::collections::BTreeMap<String, serde_json::Value>) -> usize {
    serde_json::to_string(payload).map(|s| s.len()).unwrap_or(0) + SWARM_BLACKBOARD_PREFIX.len()
}

/// Recover a swarm topology recorded on the root blackboard, if
/// one is complete (upstream idempotent-recovery branch).
fn swarm_topology_in(tx: &Transaction<'_>, root_id: &str) -> KanbanResult<Option<SwarmCreated>> {
    let mut stmt = tx.prepare(
        "SELECT author, body FROM task_comments WHERE task_id = ?1 \
         ORDER BY created_at ASC, id ASC",
    )?;
    let mut rows = stmt.query([root_id])?;
    let mut topology: Option<SwarmCreated> = None;
    while let Some(row) = rows.next()? {
        let body: String = row.get(1)?;
        let Some(rest) = body.strip_prefix(SWARM_BLACKBOARD_PREFIX) else {
            continue;
        };
        let Ok(parsed) = serde_json::from_str::<serde_json::Value>(rest) else {
            continue;
        };
        if parsed.get("key").and_then(|v| v.as_str()) != Some("topology") {
            continue;
        }
        let value = parsed
            .get("value")
            .cloned()
            .unwrap_or(serde_json::Value::Null);
        let worker_ids: Vec<String> = value
            .get("worker_ids")
            .and_then(|v| v.as_array())
            .map(|items| {
                items
                    .iter()
                    .filter_map(|i| i.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default();
        let verifier_id = value.get("verifier_id").and_then(|v| v.as_str());
        let synthesizer_id = value.get("synthesizer_id").and_then(|v| v.as_str());
        if worker_ids.is_empty() || verifier_id.is_none() || synthesizer_id.is_none() {
            continue;
        }
        topology = Some(SwarmCreated {
            root_id: root_id.to_string(),
            worker_ids,
            verifier_id: verifier_id.unwrap().to_string(),
            synthesizer_id: synthesizer_id.unwrap().to_string(),
        });
    }
    Ok(topology)
}

/// Delete every row referencing `task_id` (the schema has no
/// `ON DELETE CASCADE`). Caller holds the write txn; call AFTER
/// deleting the task row when that order matters.
fn delete_task_relations(tx: &Transaction<'_>, task_id: &str) -> KanbanResult<()> {
    tx.execute(
        "DELETE FROM task_links WHERE parent_id = ?1 OR child_id = ?1",
        [task_id],
    )?;
    for table in [
        "task_comments",
        "task_events",
        "task_runs",
        "kanban_notify_subs",
    ] {
        tx.execute(
            &format!("DELETE FROM {table} WHERE task_id = ?1"),
            [task_id],
        )?;
    }
    Ok(())
}

/// DB-free shape + Kahn cycle check for decomposed children
/// (upstream `_validate_children_graph`).
fn validate_decompose_children(children: &[DecomposedChild]) -> KanbanResult<()> {
    for (idx, child) in children.iter().enumerate() {
        if child.title.trim().is_empty() {
            return Err(KanbanError::InvalidInput(format!(
                "child[{idx}].title is required"
            )));
        }
        for &p in &child.parents {
            if p >= children.len() {
                return Err(KanbanError::InvalidInput(format!(
                    "child[{idx}].parents[{p}] is not a valid index into children"
                )));
            }
            if p == idx {
                return Err(KanbanError::InvalidInput(format!(
                    "child[{idx}] cannot list itself as a parent"
                )));
            }
        }
    }
    let mut in_deg = vec![0usize; children.len()];
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); children.len()];
    for (i, child) in children.iter().enumerate() {
        for &p in &child.parents {
            adj[p].push(i);
            in_deg[i] += 1;
        }
    }
    let mut queue: Vec<usize> = (0..children.len()).filter(|&i| in_deg[i] == 0).collect();
    let mut seen = 0usize;
    while let Some(n) = queue.pop() {
        seen += 1;
        for &nb in &adj[n] {
            in_deg[nb] -= 1;
            if in_deg[nb] == 0 {
                queue.push(nb);
            }
        }
    }
    if seen != children.len() {
        return Err(KanbanError::InvalidInput(
            "cyclic dependency detected in decomposed children list".into(),
        ));
    }
    Ok(())
}

impl crate::db::KanbanDb {
    /// Wake due `scheduled` parks, then promote `todo`/`blocked`
    /// tasks whose parents are all done/archived (Python
    /// `recompute_ready` + `wake_due_scheduled`). A `blocked` task is
    /// skipped when sticky (explicit block or sticky breaker trip)
    /// or when its failure count reached the effective limit.
    /// Returns the number promoted (wakes included), matching Python.
    pub fn recompute_ready(&self, failure_limit: i64, now: i64) -> KanbanResult<i64> {
        let limit = if failure_limit > 0 {
            failure_limit
        } else {
            DEFAULT_FAILURE_LIMIT
        };
        self.write_txn(|tx| {
            let mut promoted = wake_due_scheduled_in(tx, now)?;
            // Snapshot candidates first; promote with per-row CAS.
            let mut stmt = tx.prepare(
                "SELECT id, status, consecutive_failures, max_retries FROM tasks \
                 WHERE status IN ('todo', 'blocked') ORDER BY id",
            )?;
            let mut rows = stmt.query([])?;
            let mut candidates: Vec<(String, TaskStatus, i64, Option<i64>)> = Vec::new();
            while let Some(row) = rows.next()? {
                let id: String = row.get(0)?;
                let status_raw: String = row.get(1)?;
                let status = TaskStatus::from_db_str(&status_raw)
                    .ok_or_else(|| KanbanError::InvalidStatus(status_raw.clone()))?;
                candidates.push((id, status, row.get(2)?, row.get(3)?));
            }
            drop(rows);
            drop(stmt);
            for (task_id, cur_status, failures, max_retries) in candidates {
                if cur_status == TaskStatus::Blocked && has_sticky_block(tx, &task_id)? {
                    continue;
                }
                if !parents_satisfied(tx, &task_id)? {
                    continue;
                }
                let resume = resume_status(tx, &task_id)?;
                if cur_status == TaskStatus::Blocked {
                    let effective = max_retries.unwrap_or(limit);
                    if failures >= effective {
                        continue;
                    }
                }
                let n = tx.execute(
                    "UPDATE tasks SET status = ?1 WHERE id = ?2 AND status = ?3",
                    rusqlite::params![resume.as_str(), task_id, cur_status.as_str()],
                )?;
                if n == 1 {
                    let payload = if resume != TaskStatus::Ready {
                        Some(json!({"status": resume.as_str()}))
                    } else {
                        None
                    };
                    append_event(tx, &task_id, "promoted", payload, None, now)?;
                    promoted += 1;
                }
            }
            Ok(promoted)
        })
    }

    /// Reclaim `running` tasks whose claim lease expired (Python
    /// `release_stale_claims` core): each reclaim is a counted
    /// non-success attempt through the breaker (`reclaimed` outcome).
    /// A claimed worker with a recorded PID and a heartbeat fresher
    /// than [`CLAIM_HEARTBEAT_MAX_STALE_SECONDS`] gets its lease
    /// extended instead — a slow worker inside one tool-free call
    /// must not be duplicated. Returns reclaimed task ids.
    pub fn release_expired_leases(
        &self,
        failure_limit: i64,
        now: i64,
    ) -> KanbanResult<Vec<String>> {
        struct StaleClaim {
            task_id: String,
            claim_lock: Option<String>,
            worker_pid: Option<i64>,
            heartbeat: Option<i64>,
        }
        let stale: Vec<StaleClaim> = self.with_connection(|conn| {
            let mut stmt = conn.prepare(
                "SELECT id, claim_lock, worker_pid, last_heartbeat_at \
                     FROM tasks WHERE status = 'running' AND claim_expires IS NOT NULL \
                       AND claim_expires < ?1 ORDER BY id",
            )?;
            let mut rows = stmt.query([now])?;
            let mut out = Vec::new();
            while let Some(row) = rows.next()? {
                out.push(StaleClaim {
                    task_id: row.get(0)?,
                    claim_lock: row.get(1)?,
                    worker_pid: row.get(2)?,
                    heartbeat: row.get(3)?,
                });
            }
            Ok(out)
        })?;
        let mut reclaimed = Vec::new();
        for StaleClaim {
            task_id,
            claim_lock,
            worker_pid,
            heartbeat,
        } in stale
        {
            let heartbeat_fresh = heartbeat
                .map(|hb| now - hb <= CLAIM_HEARTBEAT_MAX_STALE_SECONDS)
                .unwrap_or(false);
            if worker_pid.is_some() && heartbeat_fresh {
                // Extend the live worker's lease instead of reclaiming.
                if let Some(lock) = claim_lock.as_deref() {
                    let new_expires = now + DEFAULT_CLAIM_TTL_SECONDS;
                    let _ = self.write_txn(|tx| {
                        let n = tx.execute(
                            "UPDATE tasks SET claim_expires = ?1 \
                             WHERE id = ?2 AND status = 'running' AND claim_lock = ?3",
                            rusqlite::params![new_expires, task_id, lock],
                        )?;
                        if n == 1
                            && let Some(rid) = current_run_id(tx, &task_id)?
                        {
                            tx.execute(
                                "UPDATE task_runs SET claim_expires = ?1 WHERE id = ?2",
                                rusqlite::params![new_expires, rid],
                            )?;
                        }
                        Ok(())
                    });
                }
                continue;
            }
            let run_id = self.with_connection(|conn| current_run_id(conn, &task_id))?;
            let disposition = self.record_failure(
                &task_id,
                &RecordFailure {
                    run_id,
                    error: "claim lease expired",
                    outcome: "reclaimed",
                    failure_limit,
                    force_trip: false,
                },
                now,
            )?;
            if disposition != FailureDisposition::StaleRun {
                reclaimed.push(task_id);
            }
        }
        Ok(reclaimed)
    }
}

/// Wake due scheduled parks inside `tx`; returns the count. Landing
/// is parent-re-gated and the failure counter resets (Python
/// `wake_due_scheduled`).
fn wake_due_scheduled_in(tx: &Transaction<'_>, now: i64) -> KanbanResult<i64> {
    let mut stmt = tx.prepare(
        "SELECT id, scheduled_until FROM tasks WHERE status = 'scheduled' \
           AND scheduled_until IS NOT NULL AND scheduled_until <= ?1 ORDER BY id",
    )?;
    let mut rows = stmt.query([now])?;
    let mut due: Vec<(String, i64)> = Vec::new();
    while let Some(row) = rows.next()? {
        due.push((row.get(0)?, row.get(1)?));
    }
    drop(rows);
    drop(stmt);
    let mut count = 0;
    for (task_id, until) in due {
        reclaim_dangling_run_in(tx, &task_id, &[TaskStatus::Scheduled], now)?;
        let landing = landing_status(tx, &task_id)?;
        let n = tx.execute(
            "UPDATE tasks SET status = ?1, scheduled_until = NULL, current_run_id = NULL, \
                consecutive_failures = 0, last_failure_error = NULL \
             WHERE id = ?2 AND status = 'scheduled'",
            rusqlite::params![landing.as_str(), task_id],
        )?;
        if n == 1 {
            append_event(
                tx,
                &task_id,
                "unblocked",
                Some(json!({
                    "reason": "scheduled deadline elapsed",
                    "status": landing.as_str(),
                    "deadline": until,
                })),
                None,
                now,
            )?;
            count += 1;
        }
    }
    Ok(count)
}

#[cfg(test)]
mod review_cycle_tests {
    use super::*;

    const T0: i64 = 1_700_000_000;

    fn spec(title: &str) -> CreateTask {
        CreateTask {
            title: title.to_string(),
            assignee: Some("impl".to_string()),
            ..Default::default()
        }
    }

    /// An evidence-bearing handoff from an EARLIER review cycle must
    /// not satisfy the empty-evidence exemption for a later cycle:
    /// only the latest `review_requested` event, its linked run, and
    /// attachments recorded in the current cycle count. (Pre-fix the
    /// gate scanned every `review_requested` run and every attachment
    /// row ever stored, so a bare re-entry into `review` rode the
    /// previous cycle's evidence to an empty `done`.)
    #[test]
    fn stale_cycle_handoff_does_not_satisfy_review_exemption() {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let db = crate::KanbanDb::open(&dir.path().join("kanban.db")).expect("open");

        // Cycle 1: claimed run hands off with a summary, then the
        // review is reopened for the implementer.
        let task = db.create_task(&spec("stale summary"), T0).expect("create");
        let claim = db
            .claim_task(&task.id, Some("impl"), 600, None, T0)
            .expect("claim")
            .expect("won");
        assert!(
            db.request_review(
                &task.id,
                Some("cycle1 evidence"),
                None,
                Some(claim.run_id),
                false,
                T0 + 10,
            )
            .expect("cycle1 review")
        );
        assert!(db.reopen_review_task(&task.id, T0 + 20).expect("reopen"));
        // Cycle 2: bare operator re-entry into review, no new handoff.
        assert!(
            db.request_review(&task.id, None, None, None, false, T0 + 30)
                .expect("cycle2 bare review")
        );
        let err = db
            .complete_task(&task.id, &CompleteOpts::default(), T0 + 40)
            .expect_err("stale cycle1 summary must not exempt cycle2");
        assert!(
            matches!(err, KanbanError::EmptyCompletion { .. }),
            "{err:?}"
        );
        assert_eq!(
            db.get_task(&task.id).expect("get").expect("p").status,
            TaskStatus::Review
        );
        // A fresh evidenced handoff in the CURRENT cycle exempts again.
        assert!(db.reopen_review_task(&task.id, T0 + 50).expect("reopen2"));
        assert!(
            db.request_review(
                &task.id,
                Some("cycle2 evidence"),
                None,
                None,
                false,
                T0 + 60,
            )
            .expect("cycle2 evidenced review")
        );
        assert!(
            db.complete_task(&task.id, &CompleteOpts::default(), T0 + 70)
                .expect("current-cycle handoff exempts")
        );

        // Attachments from an earlier cycle are stale evidence too.
        let task2 = db
            .create_task(&spec("stale attachment"), T0)
            .expect("create2");
        assert!(
            db.request_review(&task2.id, None, None, None, false, T0 + 1)
                .expect("cycle1 bare")
        );
        db.store_attachment(
            &task2.id,
            &StoreAttachment {
                filename: "report.txt",
                stored_path: "/tmp/report.txt",
                content_type: None,
                size: 4,
                uploaded_by: Some("agent"),
            },
            T0 + 2,
        )
        .expect("store cycle1 artifact");
        let dry = db
            .dry_run_complete_task(&task2.id, &CompleteOpts::default(), T0 + 3)
            .expect("dry cycle1");
        assert!(dry.would_complete, "cycle1 artifact qualifies: {dry:?}");
        assert!(db.reopen_review_task(&task2.id, T0 + 4).expect("reopen3"));
        assert!(
            db.request_review(&task2.id, None, None, None, false, T0 + 5)
                .expect("cycle2 bare")
        );
        let err = db
            .complete_task(&task2.id, &CompleteOpts::default(), T0 + 6)
            .expect_err("stale cycle1 attachment must not exempt cycle2");
        assert!(
            matches!(err, KanbanError::EmptyCompletion { .. }),
            "{err:?}"
        );
        assert_eq!(
            db.get_task(&task2.id).expect("get").expect("p").status,
            TaskStatus::Review
        );

        // Cycle 1 exited via dependency_wait (review -> todo -> ready -> review)
        // must also close the cycle so Cycle 1 attachments do not exempt Cycle 2.
        let parent = db.create_task(&spec("parent"), T0).expect("parent");
        let child = db.create_task(&spec("dep-wait child"), T0).expect("child");
        assert!(
            db.request_review(&child.id, None, None, None, false, T0 + 2)
                .expect("child cycle1 bare review")
        );
        db.store_attachment(
            &child.id,
            &StoreAttachment {
                filename: "cycle1.txt",
                stored_path: "/tmp/cycle1.txt",
                content_type: None,
                size: 4,
                uploaded_by: Some("agent"),
            },
            T0 + 3,
        )
        .expect("cycle1 attachment");
        db.link_tasks_at(&parent.id, &child.id, T0 + 3)
            .expect("link unfinished parent");
        assert!(
            db.claim_review_task(&child.id, Some("rev"), 600, None, T0 + 4)
                .expect("claim review hits unfinished parent -> dependency_wait")
                .is_none()
        );
        assert_eq!(
            db.get_task(&child.id).expect("get").expect("p").status,
            TaskStatus::Todo
        );
        // Same-cycle resume via unlink_tasks -> recompute_ready puts child
        // back in Review (resuming Cycle 1) so Cycle 1 attachment remains valid.
        assert!(
            db.unlink_tasks(&parent.id, &child.id, T0 + 5)
                .expect("unlink parent")
        );
        assert_eq!(
            db.get_task(&child.id).expect("get").expect("p").status,
            TaskStatus::Review
        );
        let dry_resumed = db
            .dry_run_complete_task(&child.id, &CompleteOpts::default(), T0 + 5)
            .expect("dry resumed cycle1");
        assert!(
            dry_resumed.would_complete,
            "same-cycle resume keeps cycle1 attachment valid: {dry_resumed:?}"
        );
        // New-cycle boundary: dependency_wait -> manual promote_task -> Cycle 2 request_review
        // must close Cycle 1 so Cycle 1 attachment does not exempt Cycle 2.
        db.link_tasks_at(&parent.id, &child.id, T0 + 6)
            .expect("re-link unfinished parent");
        assert!(
            db.claim_review_task(&child.id, Some("rev"), 600, None, T0 + 6)
                .expect("claim review hits unfinished parent again -> dependency_wait")
                .is_none()
        );
        assert_eq!(
            db.get_task(&child.id).expect("get").expect("p").status,
            TaskStatus::Todo
        );
        assert!(!db.promote_task(&child.id, "op", None, T0 + 6).unwrap());
        db.store_attachment(
            &child.id,
            &StoreAttachment {
                filename: "paused-review.txt",
                stored_path: "/attachments/paused-review.txt",
                content_type: None,
                size: 4,
                uploaded_by: Some("reviewer"),
            },
            T0 + 6,
        )
        .unwrap();
        // Complete the dependency without running automatic promotion, so
        // the explicit operator promotion wins this scheduling order.
        db.write_txn(|tx| {
            tx.execute(
                "UPDATE tasks SET status = 'done' WHERE id = ?1",
                [&parent.id],
            )?;
            Ok(())
        })
        .expect("finish parent before recompute_ready");
        assert!(
            db.promote_task(&child.id, "op", None, T0 + 7)
                .expect("promote back to ready")
        );
        assert!(
            db.request_review(&child.id, None, None, None, false, T0 + 8)
                .expect("child cycle2 bare review")
        );
        let err = db
            .complete_task(&child.id, &CompleteOpts::default(), T0 + 9)
            .expect_err("dependency_wait cycle1 attachment must not exempt cycle2");
        assert!(
            matches!(err, KanbanError::EmptyCompletion { .. }),
            "{err:?}"
        );
    }

    #[test]
    fn scheduled_review_abandonment_with_base_events_requires_new_evidence() {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::KanbanDb::open(&dir.path().join("kanban.db")).unwrap();
        for timed_wakeup in [false, true] {
            let task = db.create_task(&spec("scheduled review"), T0).unwrap();
            assert!(
                db.request_review(&task.id, None, None, None, false, T0 + 1)
                    .unwrap()
            );
            let claim = db
                .claim_review_task(&task.id, Some("reviewer"), 600, None, T0 + 2)
                .unwrap()
                .unwrap();
            // Upload after the claim, so the old claim-based boundary
            // would count this review upload as fresh on a later request.
            let attachment = StoreAttachment {
                filename: "review.txt",
                stored_path: "/attachments/review.txt",
                content_type: None,
                size: 4,
                uploaded_by: Some("reviewer"),
            };
            db.store_attachment(&task.id, &attachment, T0 + 3).unwrap();
            let until = timed_wakeup.then_some(T0 + 5);
            assert!(
                db.schedule_task(&task.id, until, None, Some(claim.run_id), T0 + 4)
                    .unwrap()
            );
            if timed_wakeup {
                db.recompute_ready(3, T0 + 5).unwrap();
            } else {
                assert!(db.unblock_task(&task.id, T0 + 5).unwrap());
            }
            assert_eq!(
                db.get_task(&task.id).unwrap().unwrap().status,
                TaskStatus::Ready
            );
            assert!(
                db.request_review(&task.id, None, None, None, false, T0 + 6)
                    .unwrap()
            );
            assert!(matches!(
                db.complete_task(&task.id, &CompleteOpts::default(), T0 + 7),
                Err(KanbanError::EmptyCompletion { .. })
            ));
            db.store_attachment(&task.id, &attachment, T0 + 8).unwrap();
            assert!(
                db.complete_task(&task.id, &CompleteOpts::default(), T0 + 9)
                    .unwrap()
            );
        }
    }

    #[test]
    fn manual_return_to_review_cannot_restore_an_abandoned_handoff() {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::KanbanDb::open(&dir.path().join("kanban.db")).unwrap();
        let task = db.create_task(&spec("manual status changes"), T0).unwrap();
        assert!(
            db.request_review(
                &task.id,
                Some("abandoned handoff"),
                None,
                None,
                false,
                T0 + 1
            )
            .unwrap()
        );
        // Imported task history can include manual status events
        // without a new review_requested handoff.
        db.write_txn(|tx| {
            for (time, status) in [(T0 + 2, "ready"), (T0 + 3, "review")] {
                tx.execute(
                    "UPDATE tasks SET status = ?1 WHERE id = ?2",
                    (status, &task.id),
                )?;
                append_event(
                    tx,
                    &task.id,
                    "status",
                    Some(json!({"status": status})),
                    None,
                    time,
                )?;
            }
            Ok(())
        })
        .unwrap();
        assert!(matches!(
            db.complete_task(&task.id, &CompleteOpts::default(), T0 + 4),
            Err(KanbanError::EmptyCompletion { .. })
        ));
    }

    #[test]
    fn reclaim_and_unblock_into_review_preserve_the_current_handoff() {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::KanbanDb::open(&dir.path().join("kanban.db")).unwrap();
        let task = db.create_task(&spec("resume review"), T0).unwrap();
        assert!(
            db.request_review(&task.id, Some("current handoff"), None, None, false, T0 + 1)
                .unwrap()
        );
        let claim_review = |now| {
            db.claim_review_task(&task.id, Some("reviewer"), 600, None, now)
                .unwrap()
                .unwrap()
        };
        claim_review(T0 + 2);
        assert!(db.reclaim_task(&task.id, None, T0 + 3).unwrap());
        let claim = claim_review(T0 + 4);
        assert!(
            db.block_task(
                &task.id,
                Some(BlockKind::NeedsInput),
                None,
                Some(claim.run_id),
                T0 + 5
            )
            .unwrap()
        );
        assert!(db.unblock_task(&task.id, T0 + 6).unwrap());
        assert_eq!(
            db.get_task(&task.id).unwrap().unwrap().status,
            TaskStatus::Review
        );
        assert!(
            db.complete_task(&task.id, &CompleteOpts::default(), T0 + 7)
                .unwrap()
        );
    }

    #[test]
    fn ready_review_handoff_with_only_metadata_artifacts_can_be_approved() {
        let dir = tempfile::TempDir::new().unwrap();
        let db = crate::KanbanDb::open(&dir.path().join("kanban.db")).unwrap();
        let task = db.create_task(&spec("metadata handoff"), T0).unwrap();
        let metadata = json!({"artifacts": ["report.txt"]});
        assert!(
            db.request_review_with_metadata(
                &task.id,
                &ReviewHandoff {
                    metadata: Some(&metadata),
                    ..Default::default()
                },
                T0 + 1,
            )
            .unwrap()
        );
        let events = db.list_events(&task.id).unwrap();
        let handoff = events
            .iter()
            .find(|event| event.kind == "review_requested")
            .unwrap();
        let run = db.list_runs(&task.id).unwrap().pop().unwrap();
        assert_eq!(handoff.run_id, Some(run.id));
        assert!(db.list_attachments(&task.id).unwrap().is_empty());
        assert!(
            db.dry_run_complete_task(&task.id, &CompleteOpts::default(), T0 + 2)
                .unwrap()
                .would_complete
        );
        assert!(
            db.complete_task(&task.id, &CompleteOpts::default(), T0 + 3)
                .unwrap()
        );
    }

    #[test]
    fn manual_promotion_of_a_blocked_review_starts_new_evidence_window() {
        let dir = tempfile::TempDir::new().unwrap();
        let db = crate::KanbanDb::open(&dir.path().join("kanban.db")).unwrap();
        let evidence = StoreAttachment {
            filename: "report.txt",
            stored_path: "/attachments/report.txt",
            content_type: None,
            size: 4,
            uploaded_by: Some("agent"),
        };
        for fresh_evidence in [false, true] {
            let task = db.create_task(&spec("blocked review"), T0).unwrap();
            assert!(
                db.request_review(&task.id, None, None, None, false, T0 + 1)
                    .unwrap()
            );
            db.store_attachment(&task.id, &evidence, T0 + 2).unwrap();
            assert!(matches!(
                db.fail_task(&task.id, None, "review failed", 1, T0 + 3)
                    .unwrap(),
                FailureDisposition::Blocked
            ));
            assert!(db.promote_task(&task.id, "operator", None, T0 + 4).unwrap());
            if fresh_evidence {
                db.store_attachment(&task.id, &evidence, T0 + 5).unwrap();
            }
            assert!(
                db.request_review(&task.id, None, None, None, false, T0 + 6)
                    .unwrap()
            );
            let approval = db.complete_task(&task.id, &CompleteOpts::default(), T0 + 7);
            if fresh_evidence {
                assert!(approval.unwrap());
            } else {
                assert!(matches!(approval, Err(KanbanError::EmptyCompletion { .. })));
            }
        }
    }

    #[test]
    fn review_changes_discard_old_attachments_and_new_handoff_commits_its_own() {
        let dir = tempfile::TempDir::new().unwrap();
        let db = crate::KanbanDb::open(&dir.path().join("kanban.db")).unwrap();
        let task = db.create_task(&spec("review changes"), T0).unwrap();
        let att = |filename, stored_path| StoreAttachment {
            filename,
            stored_path,
            content_type: None,
            size: 4,
            uploaded_by: Some("agent"),
        };
        let handoff = ReviewHandoff {
            reviewer: Some("reviewer"),
            ..Default::default()
        };
        assert!(
            db.request_review_with_metadata_and_attachments(
                &task.id,
                &handoff,
                &[att("initial.txt", "/attachments/initial.txt")],
                T0 + 1,
            )
            .unwrap()
        );
        let review = db
            .claim_review_task(&task.id, Some("reviewer"), 600, None, T0 + 2)
            .unwrap()
            .unwrap();
        db.store_attachment(
            &task.id,
            &att("review.txt", "/attachments/review.txt"),
            T0 + 3,
        )
        .unwrap();
        assert_eq!(
            db.request_changes(&task.id, "Revise the report", Some(review.run_id), T0 + 4)
                .unwrap()
                .as_deref(),
            Some("impl")
        );
        assert!(
            db.request_review_with_metadata(&task.id, &handoff, T0 + 5)
                .unwrap()
        );
        assert!(matches!(
            db.complete_task(&task.id, &CompleteOpts::default(), T0 + 6),
            Err(KanbanError::EmptyCompletion { .. })
        ));

        assert!(db.reopen_review_task(&task.id, T0 + 7).unwrap());
        assert!(
            db.request_review_with_metadata_and_attachments(
                &task.id,
                &handoff,
                &[att("updated.txt", "/attachments/updated.txt")],
                T0 + 8,
            )
            .unwrap()
        );
        assert!(
            db.list_attachments(&task.id)
                .unwrap()
                .iter()
                .any(|att| att.filename == "updated.txt")
        );
        assert!(
            db.complete_task(&task.id, &CompleteOpts::default(), T0 + 9)
                .unwrap()
        );
    }
}

#[cfg(test)]
mod worker_fingerprint_tests {
    use super::*;

    const T0: i64 = 1_700_000_000;

    fn spec(title: &str) -> CreateTask {
        CreateTask {
            title: title.to_string(),
            assignee: Some("impl".to_string()),
            ..Default::default()
        }
    }

    /// `record_worker_fingerprint` is fenced to the matching run,
    /// lock and recorded PID: the current run updates both rows, a
    /// mismatched PID or lock changes nothing, an already-recorded
    /// fingerprint is never overwritten, and the old run id after a
    /// lease reclaim cannot stamp the new run.
    #[test]
    fn worker_fingerprint_fenced_to_matching_run_and_pid() {
        let dir = tempfile::TempDir::new().expect("tempdir");
        let db = crate::KanbanDb::open(&dir.path().join("kanban.db")).expect("open");
        let task = db
            .create_task(&spec("fingerprint fence"), T0)
            .expect("create");
        let claim = db
            .claim_task(&task.id, Some("lock-a"), 600, None, T0)
            .expect("claim")
            .expect("won");
        let pid: i64 = 4242;
        assert!(
            db.record_worker_pid(&task.id, Some(claim.run_id), Some("lock-a"), pid)
                .expect("record pid")
        );

        // Mismatched PID: refused, nothing changes (never substitute
        // another PID for the recorded one).
        assert!(
            !db.record_worker_fingerprint(&task.id, claim.run_id, "lock-a", pid + 1, 999)
                .expect("mismatched pid")
        );
        // Mismatched lock: refused, nothing changes.
        assert!(
            !db.record_worker_fingerprint(&task.id, claim.run_id, "lock-b", pid, 999)
                .expect("mismatched lock")
        );
        let current = db.get_task(&task.id).expect("get").expect("present");
        assert_eq!(current.worker_started_at, None);
        let run = db.latest_run(&task.id).expect("run").expect("present");
        assert_eq!(run.worker_started_at, None);

        // Matching run, lock and PID: both rows stamped.
        assert!(
            db.record_worker_fingerprint(&task.id, claim.run_id, "lock-a", pid, 12345)
                .expect("matching fingerprint")
        );
        let current = db.get_task(&task.id).expect("get").expect("present");
        assert_eq!(current.worker_started_at, Some(12345));
        let run = db.latest_run(&task.id).expect("run").expect("present");
        assert_eq!(run.id, claim.run_id);
        assert_eq!(run.worker_started_at, Some(12345));

        // Already recorded: a second stamp never overwrites.
        assert!(
            !db.record_worker_fingerprint(&task.id, claim.run_id, "lock-a", pid, 777)
                .expect("second fingerprint")
        );
        let current = db.get_task(&task.id).expect("get").expect("present");
        assert_eq!(current.worker_started_at, Some(12345));

        // Lease expires and is reclaimed; a fresh claim opens a new
        // run under a new lock with its own recorded PID.
        let reclaimed = db
            .release_expired_leases(10, T0 + 601)
            .expect("release expired");
        assert_eq!(reclaimed, vec![task.id.clone()]);
        db.recompute_ready(10, T0 + 601).expect("recompute");
        let claim2 = db
            .claim_task(&task.id, Some("lock-c"), 600, None, T0 + 602)
            .expect("reclaim")
            .expect("won again");
        assert_ne!(claim2.run_id, claim.run_id);
        assert!(
            db.record_worker_pid(&task.id, Some(claim2.run_id), Some("lock-c"), pid)
                .expect("record pid 2")
        );

        // The old run id and lock cannot stamp the new run.
        assert!(
            !db.record_worker_fingerprint(&task.id, claim.run_id, "lock-a", pid, 555)
                .expect("stale run fingerprint")
        );
        let current = db.get_task(&task.id).expect("get").expect("present");
        assert_eq!(current.current_run_id, Some(claim2.run_id));
        assert_eq!(current.worker_started_at, None);
        let runs = db.list_runs(&task.id).expect("runs");
        let new_run = runs
            .iter()
            .find(|r| r.id == claim2.run_id)
            .expect("new run row");
        assert_eq!(new_run.worker_started_at, None);
        // The closed old run keeps its own fingerprint untouched.
        let old_run = runs
            .iter()
            .find(|r| r.id == claim.run_id)
            .expect("old run row");
        assert_eq!(old_run.worker_started_at, Some(12345));

        // The new run stamps normally under its own identity.
        assert!(
            db.record_worker_fingerprint(&task.id, claim2.run_id, "lock-c", pid, 6789)
                .expect("new run fingerprint")
        );
        let current = db.get_task(&task.id).expect("get").expect("present");
        assert_eq!(current.worker_started_at, Some(6789));
    }
}
