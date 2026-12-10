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
    load_task, parents_satisfied, reclaim_dangling_run_in, resume_status, retry_status_for_run,
    run_from_row, substantive, task_from_row,
};
use crate::error::{KanbanError, KanbanResult};
use crate::types::{
    BlockKind, Claim, CompleteOpts, CreateTask, FailureDisposition, RecordFailure, Task, TaskEvent,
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
        // --- Validation (before any write; Python create_task) ---
        let title = spec.title.trim().to_string();
        if title.is_empty() {
            return Err(KanbanError::InvalidInput("title is required".into()));
        }
        let workspace_kind = spec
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

        // Retry once on the (astronomically unlikely) id collision.
        let mut last_err: Option<KanbanError> = None;
        for _attempt in 0..2 {
            let task_id = new_task_id();
            let result = self.write_txn(|tx| {
                self.insert_task(
                    tx,
                    TaskInsert {
                        task_id: &task_id,
                        spec,
                        title: &title,
                        workspace_kind: &workspace_kind,
                        branch_name: branch_name.as_deref(),
                        assignee: assignee.as_deref(),
                        parents: &parents,
                        contract: contract.as_deref(),
                        pr_url: pr_url.as_deref(),
                        pr_expected_head_sha: pr_expected_head_sha.as_deref(),
                        reasoning_effort: reasoning_effort.as_deref(),
                        skills: skills.as_ref(),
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
                completion_contract, pr_url, pr_expected_head_sha) \
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, \
                     ?16, ?17, ?18, ?19, ?20, ?21, ?22, ?23, ?24, ?25)",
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
                spec.workspace_path,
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
                "workspace_path": spec.workspace_path,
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

    /// Add a dependency edge `parent -> child` (idempotent).
    /// Parents must exist (`UnknownParent`); an unknown child is
    /// `InvalidInput`. Refuses self-links.
    pub fn link_tasks(&self, parent_id: &str, child_id: &str) -> KanbanResult<bool> {
        if parent_id == child_id {
            return Err(KanbanError::InvalidInput(
                "a task cannot be its own parent".into(),
            ));
        }
        self.write_txn(|tx| {
            if load_task(tx, parent_id)?.is_none() {
                return Err(KanbanError::UnknownParent {
                    parent_id: parent_id.to_string(),
                });
            }
            if load_task(tx, child_id)?.is_none() {
                return Err(KanbanError::InvalidInput(format!(
                    "unknown child task {child_id}"
                )));
            }
            let n = tx.execute(
                "INSERT OR IGNORE INTO task_links (parent_id, child_id) VALUES (?1, ?2)",
                rusqlite::params![parent_id, child_id],
            )?;
            Ok(n == 1)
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
        // Empty-evidence gate (review approvals exempt).
        if task.status != TaskStatus::Review
            && !substantive(opts.result.as_deref())
            && !substantive(opts.summary.as_deref())
            && !substantive(task.result.as_deref())
        {
            let tid = task_id.to_string();
            let result = opts.result.clone();
            let summary = opts.summary.clone();
            let _ = self.write_txn(|tx| {
                append_event(
                    tx,
                    &tid,
                    "completion_blocked_empty_result",
                    Some(json!({
                        "result_preview": first_line(result.as_deref(), 200),
                        "summary_preview": first_line(summary.as_deref(), 200),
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
        let handoff_summary = opts.summary.clone().or_else(|| opts.result.clone());
        let result = opts.result.clone();
        let expected_run = opts.expected_run_id;
        let force = opts.force;
        let done = self.write_txn(|tx| {
            if !parents_satisfied(tx, task_id)? {
                return Ok(false);
            }
            let Some(current) = load_task(tx, task_id)? else {
                return Ok(false);
            };
            if expected_run.is_none() && !force && claim_is_live(&current, now) {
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
            let run_id = end_run(
                tx,
                task_id,
                &EndRun {
                    status: Some("done"),
                    summary: handoff_summary.as_deref(),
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
                            None,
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
            append_event(
                tx,
                task_id,
                "completed",
                Some(json!({
                    "result_len": result.as_ref().map(|r| r.len()).unwrap_or(0),
                    "summary": summary_value,
                })),
                run_id,
                now,
            )?;
            Ok(true)
        })?;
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
            let payload = if rekind {
                let mut p = payload;
                p["requested_kind"] = json!("dependency");
                p["rekind_reason"] = json!("no_open_parent");
                p
            } else {
                payload
            };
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
                    expected_run_id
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
    /// docs). A live claim needs `expected_run_id` or `force`, else
    /// `Ok(false)`. `reviewer` reassigns the card when given.
    pub fn request_review(
        &self,
        task_id: &str,
        summary: Option<&str>,
        reviewer: Option<&str>,
        expected_run_id: Option<i64>,
        force: bool,
        now: i64,
    ) -> KanbanResult<bool> {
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
            if expected_run_id.is_none() && !force && claim_is_live(&cur, now) {
                return Ok(false);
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
            let run_id = end_or_synthesize_run(
                tx,
                task_id,
                &EndRun {
                    status: Some("review"),
                    summary,
                    ..EndRun::new("review_requested", now)
                },
                summary.is_some(),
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
