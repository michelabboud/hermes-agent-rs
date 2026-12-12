//! Delegation core: request/result types, the injected [`TurnFn`] seam, and
//! the background registry with CAS state transitions persisted in the
//! owned `cron.db` `delegations` table (same holder as jobs — this crate
//! owns both tables in its one database).
//!
//! Wave 2 scope is the lifecycle shell only: a runner that spawns a tokio
//! task per delegation calling an injected turn function. Agent wiring
//! (real child turns, depth/toolset policy, resumable recovery) is Wave 3;
//! the [`TurnFn`] trait is the frozen seam it plugs into.
//!
//! State machine (every edge a CAS `UPDATE … WHERE state = from`):
//! `pending -> running -> done | failed | cancelled`, plus
//! `pending -> cancelled` for cancel-before-start. First finisher wins; a
//! losing finisher's result is discarded (the row is the authority).

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use jiff::ZonedDateTime as Zoned;
use tokio_util::sync::CancellationToken;

use crate::store::{CronStore, DelegationRecord, DelegationState};
use crate::{CronError, CronResult};

/// One unit of delegated work handed to [`DelegateRunner::spawn`].
#[derive(Debug, Clone, PartialEq)]
pub struct DelegateRequest {
    /// Explicit id; minted (12-hex) when `None`.
    pub id: Option<String>,
    /// The child prompt.
    pub prompt: String,
    /// Parent session this delegation was spawned from, when known.
    pub parent_session: Option<String>,
    /// Session id the child turn will run in, when the caller mints
    /// it up front. Persisted on the delegation row at spawn so a
    /// later `continue` can rebuild the child in the same session
    /// (upstream `registry.py` `_resume_spec` carries the session id;
    /// route/toolsets/model are rebuilt from the caller's context —
    /// see [`DelegateRunner::resume_spec`]). `None` = not persisted;
    /// a later stamp is still possible via
    /// [`DelegateRunner::record_child_session`].
    pub child_session_id: Option<String>,
}

impl DelegateRequest {
    /// Bare prompt request (no id, no parent, no child session).
    pub fn new(prompt: impl Into<String>) -> Self {
        Self {
            id: None,
            prompt: prompt.into(),
            parent_session: None,
            child_session_id: None,
        }
    }

    /// Builder: stamp the child session id persisted at spawn.
    pub fn with_child_session(mut self, child_session_id: impl Into<String>) -> Self {
        self.child_session_id = Some(child_session_id.into());
        self
    }
}

/// Terminal (or current, while running) view of one delegation.
#[derive(Debug, Clone, PartialEq)]
pub struct DelegateResult {
    pub id: String,
    pub state: DelegationState,
    pub text: Option<String>,
    pub error: Option<String>,
    /// Persisted child session id, when stamped (see
    /// [`DelegateRequest::child_session_id`]).
    pub child_session_id: Option<String>,
}

impl From<&DelegationRecord> for DelegateResult {
    fn from(record: &DelegationRecord) -> Self {
        Self {
            id: record.id.clone(),
            state: record.state,
            text: record.result_text.clone(),
            error: record.error.clone(),
            child_session_id: record.child_session_id.clone(),
        }
    }
}

/// What a `continue` needs to rebuild a finished child in its own
/// session: the persisted child session id plus the original prompt
/// and parentage. Upstream `_resume_spec` also carries route,
/// toolsets, and model from the child's build stamps; this store
/// persists none of those (the child ran over a clone of the
/// parent's context), so the continue caller rebuilds route/toolsets/
/// model from its current profile context and reuses only the
/// session id + transcript held by the store. `None` from
/// [`DelegateRunner::resume_spec`] (known delegation, no child
/// session ever stamped) means the child cannot be resumed — the
/// caller refuses `continue` by name instead of minting a fresh
/// session and pretending it is the same child.
#[derive(Debug, Clone, PartialEq)]
pub struct DelegateResumeSpec {
    /// Delegation id this spec was read from.
    pub delegation_id: String,
    /// Persisted child session id (holds the child's transcript).
    pub child_session_id: String,
    /// Parent session the delegation was spawned from, when known.
    pub parent_session: Option<String>,
    /// The child's original prompt.
    pub prompt: String,
    /// Lifecycle state at read time (continue applies to finished
    /// children; a live child is steered/stopped, not continued).
    pub state: DelegationState,
}

/// The injected child-turn seam. Wave 3 implements this over the agent
/// loop; tests use fakes. Implementations must observe `cancel` promptly —
/// the runner fences their late result either way.
#[async_trait::async_trait]
pub trait TurnFn: Send + Sync {
    /// Run one child turn to completion text, or fallible error text.
    async fn run_turn(&self, prompt: &str, cancel: CancellationToken) -> Result<String, String>;
}

/// Background delegation registry + runner over one [`CronStore`].
pub struct DelegateRunner {
    store: Arc<CronStore>,
    tokens: Mutex<HashMap<String, CancellationToken>>,
}

impl DelegateRunner {
    /// Runner over an owned store (shared with the scheduler when both run).
    pub fn new(store: Arc<CronStore>) -> Self {
        Self {
            store,
            tokens: Mutex::new(HashMap::new()),
        }
    }

    /// Persist `pending`, mint its cancellation token, and spawn the tokio
    /// task. Returns the delegation id immediately; poll [`Self::result`]
    /// or [`Self::wait`] for the outcome (background semantics: the spawner
    /// never blocks on the child).
    pub fn spawn(&self, request: DelegateRequest, turn: Arc<dyn TurnFn>) -> CronResult<String> {
        let id = request
            .id
            .clone()
            .unwrap_or_else(|| uuid::Uuid::new_v4().simple().to_string()[..12].to_string());
        let now = Zoned::now();
        self.store.create_delegation(
            &id,
            &request.prompt,
            request.parent_session.as_deref(),
            &now,
        )?;
        if let Some(child_session_id) = &request.child_session_id {
            // Stamp before the task spawns: a `continue` after this
            // child finishes reads the session from the row, never
            // from memory. Failure refuses the spawn by name and
            // settles the row cancelled so no orphan `pending` remains.
            if let Err(err) = self
                .store
                .set_delegation_child_session(&id, child_session_id)
            {
                let _ = self.store.transition_delegation(
                    &id,
                    DelegationState::Pending,
                    DelegationState::Cancelled,
                    None,
                    Some(&format!("child session stamp failed at spawn: {err}")),
                    &Zoned::now(),
                );
                return Err(err);
            }
        }
        let token = CancellationToken::new();
        self.tokens
            .lock()
            .unwrap()
            .insert(id.clone(), token.clone());
        let store = self.store.clone();
        let task_id = id.clone();
        let prompt = request.prompt;
        tokio::spawn(async move {
            run_delegation(store, task_id, prompt, turn, token).await;
        });
        Ok(id)
    }

    /// Stamp the child session id on a persisted delegation (for
    /// spawns whose session is minted inside the child turn rather
    /// than by the caller). `false` when the delegation id is
    /// unknown. The stamp is what [`Self::resume_spec`] reads.
    pub fn record_child_session(&self, id: &str, child_session_id: &str) -> CronResult<bool> {
        self.store
            .set_delegation_child_session(id, child_session_id)
    }

    /// Resume spec for a `continue` of this delegation: `Ok(None)`
    /// when the delegation is known but no child session was ever
    /// stamped (cannot honestly resume), `Err(NotFound)` for an
    /// unknown id. See [`DelegateResumeSpec`] for what is and is not
    /// persisted.
    pub fn resume_spec(&self, id: &str) -> CronResult<Option<DelegateResumeSpec>> {
        let record = self
            .store
            .get_delegation(id)?
            .ok_or_else(|| CronError::NotFound(format!("delegation {id}")))?;
        Ok(record
            .child_session_id
            .map(|child_session_id| DelegateResumeSpec {
                delegation_id: record.id.clone(),
                child_session_id,
                parent_session: record.parent_session.clone(),
                prompt: record.prompt.clone(),
                state: record.state,
            }))
    }

    /// Request that one delegation stop at its next iteration
    /// boundary (upstream `interrupt_subagent` parity): CAS to
    /// `cancelled`, then fire the child's token so a cooperative
    /// turn exits `interrupted`. `true` iff a pending/running
    /// delegation was transitioned. Prefer [`Self::cancel`] at
    /// call sites that mean the CAS row semantics by name.
    pub fn interrupt(&self, id: &str) -> CronResult<bool> {
        self.cancel(id)
    }

    /// Cancel a pending/running delegation: CAS to `cancelled` first (the
    /// row wins the race against the runner's finish), then fire the token
    /// so a cooperative turn stops. `false` when already terminal/missing.
    pub fn cancel(&self, id: &str) -> CronResult<bool> {
        let now = Zoned::now();
        let cancelled = self.store.transition_delegation(
            id,
            DelegationState::Pending,
            DelegationState::Cancelled,
            None,
            Some("cancelled by request"),
            &now,
        )? || self.store.transition_delegation(
            id,
            DelegationState::Running,
            DelegationState::Cancelled,
            None,
            Some("cancelled by request"),
            &now,
        )?;
        if cancelled && let Some(token) = self.tokens.lock().unwrap().get(id) {
            token.cancel();
        }
        Ok(cancelled)
    }

    /// Every persisted delegation record, newest first (the
    /// store's `list_delegations`, exposed so control-plane
    /// callers holding this runner can list/own-check rows
    /// without opening a second store — `CronStore::open` takes
    /// an exclusive writer flock, so a second concurrent open
    /// would block).
    pub fn list_records(&self) -> CronResult<Vec<DelegationRecord>> {
        self.store.list_delegations()
    }

    /// Current snapshot, or `NotFound`.
    pub fn result(&self, id: &str) -> CronResult<DelegateResult> {
        let record = self
            .store
            .get_delegation(id)?
            .ok_or_else(|| CronError::NotFound(format!("delegation {id}")))?;
        Ok(DelegateResult::from(&record))
    }

    /// Poll until terminal or `timeout` elapses; returns the last snapshot
    /// either way (callers branch on `state`).
    pub async fn wait(&self, id: &str, timeout: Duration) -> CronResult<DelegateResult> {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            let result = self.result(id)?;
            if result.state.is_terminal() || tokio::time::Instant::now() >= deadline {
                return Ok(result);
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }
}

/// Task body: `pending -> running`, run the turn, fence the finish by CAS.
async fn run_delegation(
    store: Arc<CronStore>,
    id: String,
    prompt: String,
    turn: Arc<dyn TurnFn>,
    token: CancellationToken,
) {
    let now = Zoned::now();
    let started = store
        .transition_delegation(
            &id,
            DelegationState::Pending,
            DelegationState::Running,
            None,
            None,
            &now,
        )
        .unwrap_or(false);
    if !started {
        return; // cancelled before start (or row vanished): nothing to run
    }
    let outcome = turn.run_turn(&prompt, token.clone()).await;
    let now = Zoned::now();
    if token.is_cancelled() {
        let _ = store.transition_delegation(
            &id,
            DelegationState::Running,
            DelegationState::Cancelled,
            None,
            Some("cancelled"),
            &now,
        );
        return;
    }
    match outcome {
        Ok(text) => {
            let _ = store.transition_delegation(
                &id,
                DelegationState::Running,
                DelegationState::Done,
                Some(&text),
                None,
                &now,
            );
        }
        Err(error) => {
            let _ = store.transition_delegation(
                &id,
                DelegationState::Running,
                DelegationState::Failed,
                None,
                Some(&error),
                &now,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use tempfile::TempDir;

    struct EchoTurn;

    #[async_trait::async_trait]
    impl TurnFn for EchoTurn {
        async fn run_turn(
            &self,
            prompt: &str,
            _cancel: CancellationToken,
        ) -> Result<String, String> {
            Ok(format!("echo:{prompt}"))
        }
    }

    /// Blocks until the cancellation token fires (cooperative child).
    struct BlockingTurn;

    #[async_trait::async_trait]
    impl TurnFn for BlockingTurn {
        async fn run_turn(
            &self,
            _prompt: &str,
            cancel: CancellationToken,
        ) -> Result<String, String> {
            tokio::select! {
                _ = cancel.cancelled() => Err("stopped".into()),
                _ = tokio::time::sleep(Duration::from_secs(60)) => Ok("never".into()),
            }
        }
    }

    fn setup() -> (TempDir, Arc<CronStore>, DelegateRunner) {
        let dir = TempDir::new().unwrap();
        let store = Arc::new(CronStore::open(&dir.path().join("cron.db")).unwrap());
        let runner = DelegateRunner::new(store.clone());
        (dir, store, runner)
    }

    #[tokio::test]
    async fn child_session_id_persists_and_resume_spec_roundtrips() {
        let (dir, store, runner) = setup();
        let mut request =
            DelegateRequest::new("do the thing").with_child_session("delegate-abc123");
        request.parent_session = Some("parent-1".to_owned());
        let id = runner.spawn(request, Arc::new(EchoTurn)).unwrap();
        let result = runner.wait(&id, Duration::from_secs(5)).await.unwrap();
        assert_eq!(result.state, DelegationState::Done);
        assert_eq!(result.child_session_id.as_deref(), Some("delegate-abc123"));

        let record = store.get_delegation(&id).unwrap().unwrap();
        assert_eq!(record.child_session_id.as_deref(), Some("delegate-abc123"));

        let spec = runner.resume_spec(&id).unwrap().expect("resume spec");
        assert_eq!(spec.delegation_id, id);
        assert_eq!(spec.child_session_id, "delegate-abc123");
        assert_eq!(spec.parent_session.as_deref(), Some("parent-1"));
        assert_eq!(spec.prompt, "do the thing");
        assert_eq!(spec.state, DelegationState::Done);

        // True durability: close the store (releases the writer
        // flock), reopen the same file, and read the spec back.
        drop(runner);
        drop(store);
        let reopened = DelegateRunner::new(Arc::new(
            CronStore::open(&dir.path().join("cron.db")).unwrap(),
        ));
        let spec = reopened
            .resume_spec(&id)
            .unwrap()
            .expect("resume spec after reopen");
        assert_eq!(spec.child_session_id, "delegate-abc123");
    }

    #[tokio::test]
    async fn resume_spec_unknown_is_not_found_and_unstamped_is_none() {
        let (_dir, _store, runner) = setup();
        let err = runner.resume_spec("nope").unwrap_err();
        assert!(
            matches!(err, CronError::NotFound(_)),
            "unknown id is a named NotFound, got {err:?}"
        );
        // Known delegation without a stamped child session: honestly
        // unresumable (None), never a fabricated spec.
        let id = runner
            .spawn(DelegateRequest::new("no child stamp"), Arc::new(EchoTurn))
            .unwrap();
        let spec = runner.resume_spec(&id).unwrap();
        assert_eq!(spec, None);
    }

    #[tokio::test]
    async fn record_child_session_stamps_late_and_unknown_is_false() {
        let (_dir, _store, runner) = setup();
        assert!(!runner.record_child_session("nope", "delegate-x").unwrap());
        let id = runner
            .spawn(DelegateRequest::new("late stamp"), Arc::new(EchoTurn))
            .unwrap();
        assert!(runner.record_child_session(&id, "delegate-late").unwrap());
        let spec = runner.resume_spec(&id).unwrap().expect("resume spec");
        assert_eq!(spec.child_session_id, "delegate-late");
    }

    #[tokio::test]
    async fn interrupt_stops_running_child_and_reports_once() {
        let (_dir, _store, runner) = setup();
        let id = runner
            .spawn(DelegateRequest::new("long task"), Arc::new(BlockingTurn))
            .unwrap();
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        loop {
            if runner.result(&id).unwrap().state == DelegationState::Running {
                break;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "never reached running"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert!(
            runner.interrupt(&id).unwrap(),
            "interrupt observed the child"
        );
        let result = runner.wait(&id, Duration::from_secs(5)).await.unwrap();
        assert_eq!(result.state, DelegationState::Cancelled);
        assert!(!runner.interrupt(&id).unwrap(), "already terminal");
        assert!(!runner.interrupt("nope").unwrap(), "unknown id");
    }
}
