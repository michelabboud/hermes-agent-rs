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
}

impl DelegateRequest {
    /// Bare prompt request (no id, no parent).
    pub fn new(prompt: impl Into<String>) -> Self {
        Self {
            id: None,
            prompt: prompt.into(),
            parent_session: None,
        }
    }
}

/// Terminal (or current, while running) view of one delegation.
#[derive(Debug, Clone, PartialEq)]
pub struct DelegateResult {
    pub id: String,
    pub state: DelegationState,
    pub text: Option<String>,
    pub error: Option<String>,
}

impl From<&DelegationRecord> for DelegateResult {
    fn from(record: &DelegationRecord) -> Self {
        Self {
            id: record.id.clone(),
            state: record.state,
            text: record.result_text.clone(),
            error: record.error.clone(),
        }
    }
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
