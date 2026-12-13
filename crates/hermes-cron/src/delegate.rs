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

use std::sync::Arc;
use std::time::Duration;

use jiff::ZonedDateTime as Zoned;
use tokio_util::sync::CancellationToken;

use crate::store::{
    CronStore, DelegationContinueClaim, DelegationRecord, DelegationStamps, DelegationState,
};
use crate::{CronError, CronResult};

/// Re-exported so callers reaching this crate through
/// `hermes_cron::delegate::` find the stamp type the runner
/// persists (the crate root re-export list is owned elsewhere).
pub use crate::store::DelegationStamps as DelegateStamps;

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
    /// Phase-1 resume stamps persisted on the row at spawn (goal/
    /// context separately from the flattened `prompt`, effective
    /// toolsets, model/provider, endpoint digest, route, cwd —
    /// upstream `_delegate_resume`/`_spec` stamps). Applied inside
    /// [`DelegateRunner::spawn`] before the task starts, exactly
    /// like `child_session_id`; a stamp failure refuses the spawn
    /// and settles the row cancelled. `None` leaves the stamp
    /// columns NULL (legacy behavior).
    pub stamps: Option<DelegationStamps>,
    /// Stable subagent identity to stamp at spawn (`sa-<hex>`).
    /// `None` mints a fresh one at this FIRST spawn; a continue
    /// passes the source row's id so every generation shares it
    /// (upstream `continuation.py`: new delegation id, same
    /// `subagent_id`). A stamps-carried id is honored when this is
    /// `None`.
    pub subagent_id: Option<String>,
    /// Ancestor root session to stamp at spawn. `None` inherits
    /// the parent child's stamped root, else the parent session
    /// itself, else stays unstamped (no parent known).
    pub root_session: Option<String>,
}

impl DelegateRequest {
    /// Bare prompt request (no id, no parent, no child session).
    pub fn new(prompt: impl Into<String>) -> Self {
        Self {
            id: None,
            prompt: prompt.into(),
            parent_session: None,
            child_session_id: None,
            stamps: None,
            subagent_id: None,
            root_session: None,
        }
    }

    /// Builder: stamp the child session id persisted at spawn.
    pub fn with_child_session(mut self, child_session_id: impl Into<String>) -> Self {
        self.child_session_id = Some(child_session_id.into());
        self
    }

    /// Builder: stamp the phase-1 resume stamps persisted at spawn.
    pub fn with_stamps(mut self, stamps: DelegationStamps) -> Self {
        self.stamps = Some(stamps);
        self
    }

    /// Builder: stamp the stable subagent id at spawn (continues
    /// pass the source row's id; fresh spawns leave `None` to mint).
    pub fn with_subagent_id(mut self, subagent_id: impl Into<String>) -> Self {
        self.subagent_id = Some(subagent_id.into());
        self
    }

    /// Builder: stamp the ancestor root session at spawn.
    pub fn with_root_session(mut self, root_session: impl Into<String>) -> Self {
        self.root_session = Some(root_session.into());
        self
    }
}

/// Mint a fresh stable subagent id (`sa-<16 hex>`), distinct from
/// the delegation row id minted in [`DelegateRunner::spawn`].
#[must_use]
pub fn mint_subagent_id() -> String {
    format!("sa-{}", &uuid::Uuid::new_v4().simple().to_string()[..16])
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
    /// Stable subagent id stamped on the row (`sa-<hex>`);
    /// survives continues while `id` changes per generation.
    pub subagent_id: Option<String>,
}

impl From<&DelegationRecord> for DelegateResult {
    fn from(record: &DelegationRecord) -> Self {
        Self {
            id: record.id.clone(),
            state: record.state,
            text: record.result_text.clone(),
            error: record.error.clone(),
            child_session_id: record.child_session_id.clone(),
            subagent_id: record.subagent_id.clone(),
        }
    }
}

/// What a `continue` needs to rebuild a finished child in its own
/// session: the persisted child session id plus the phase-1 stamps
/// (upstream `_resume_spec`/`resumable._spec`: goal/context the
/// system prompt came from, effective toolsets, model, provider,
/// endpoint digest, route, cwd). Rows predating the stamp columns
/// carry `None` stamps; the continue caller then falls back to its
/// current profile context for route/toolsets/model (legacy
/// behavior) and skips the endpoint check. `None` from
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
    /// The child's original (flattened) prompt.
    pub prompt: String,
    /// Lifecycle state at read time (continue applies to finished
    /// children; a live child is steered/stopped, not continued).
    pub state: DelegationState,
    /// Stamped original goal (kept separate from `prompt`).
    pub goal: Option<String>,
    /// Stamped original context, when the task carried one.
    pub context: Option<String>,
    /// Stamped effective toolset names applied to the child.
    pub toolsets: Option<Vec<String>>,
    /// Stamped model the child ran on.
    pub model: Option<String>,
    /// Stamped resolved provider slug.
    pub provider: Option<String>,
    /// Stamped sha256 hex digest ONLY of the resolved base URL
    /// (never the URL or any key — upstream `endpoint_identity`).
    pub endpoint_sha256: Option<String>,
    /// Stamped route JSON (wire/provider/model/digest).
    pub route_json: Option<String>,
    /// Stamped cwd at spawn.
    pub cwd: Option<String>,
    /// Live continue-claim owner at read time (`Some` only while a
    /// continue holds the claim).
    pub claim_owner: Option<String>,
    /// Continue-claim lease expiry (unix seconds) at read time;
    /// `Some` only while a claim is held. Past expiry the claim is
    /// reclaimable by a rival continue.
    pub claim_expires_ts: Option<i64>,
    /// Stable subagent id stamped on the row, when minted or
    /// backfilled (phase-2 addressing).
    pub subagent_id: Option<String>,
    /// Ancestor root session stamped on the row, when known.
    pub root_session: Option<String>,
}

/// Overrides a `continue` hands the replay turn factory (upstream
/// `continuation._start` rebuild: stamped model/toolsets, endpoint
/// re-resolved for the stamped provider, stamped cwd). `None`
/// fields mean "fall back to the factory's current resolution" —
/// for toolsets that is the intersect-with-current result computed
/// by the caller, never a silent widening past the stamped set
/// when a stamp exists.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DelegateReplayOverrides {
    pub model: Option<String>,
    pub provider: Option<String>,
    pub toolsets: Option<Vec<String>>,
    pub cwd: Option<String>,
}

/// Phase-2 ownership (upstream `registry.py`
/// `_owns_subagent_record` tier 2, within the stamped data this
/// build persists): the caller session owns a row when it is the
/// exact stamped parent OR the stamped ancestor
/// `root_session`. Legacy rows without a root rest on the exact
/// parent alone.
#[must_use]
pub fn record_owned_by(record: &DelegationRecord, caller_session: &str) -> bool {
    record.parent_session.as_deref() == Some(caller_session)
        || record.root_session.as_deref() == Some(caller_session)
}

/// Latest inserted row (first in the store's newest-first listing)
/// carrying stable `subagent_id`,
/// or `None`. The in-memory twin of
/// `CronStore::get_latest_delegation_by_subagent_id` for callers
/// holding a record list (read-only listing paths).
#[must_use]
pub fn latest_by_subagent_id<'a>(
    rows: &'a [DelegationRecord],
    subagent_id: &str,
) -> Option<&'a DelegationRecord> {
    rows.iter()
        .find(|row| row.subagent_id.as_deref() == Some(subagent_id))
}

/// Resolve a phase-2 address (`subagent_id` stable OR phase-1
/// delegation id) to the owned row it names for `caller_session`:
/// an exact delegation-id match wins for that generation;
/// otherwise the stable id resolves to its LATEST owned row.
/// `None` when unknown or not owned (callers refuse by name —
/// never leak another conversation's row).
#[must_use]
pub fn resolve_delegation_ref<'a>(
    rows: &'a [DelegationRecord],
    sid: &str,
    caller_session: &str,
) -> Option<&'a DelegationRecord> {
    rows.iter()
        .find(|row| row.id == sid && record_owned_by(row, caller_session))
        .or_else(|| {
            rows.iter().find(|row| {
                row.subagent_id.as_deref() == Some(sid) && record_owned_by(row, caller_session)
            })
        })
}

/// The injected child-turn seam. Wave 3 implements this over the agent
/// loop; tests use fakes. Implementations must observe `cancel` promptly —
/// the runner fences their late result either way.
///
/// Phase-1 `continue` replay probes (all defaulted: a turn that
/// cannot answer its current resolution honestly — test fakes,
/// legacy seams — returns `None` and the caller runs its legacy
/// continue path for that check instead of fabricating data):
/// [`TurnFn::delegate_stamps`] reports the resolution a NEW child
/// built by this turn would run on right now (its current
/// provider/endpoint/toolsets — upstream `_build_children` route
/// stamps); [`TurnFn::delegate_transcript_nonempty`] reports
/// whether the child's saved transcript exists to continue from
/// (upstream `_conversation`); [`TurnFn::delegate_endpoint_sha256`]
/// resolves the endpoint digest for one stamped provider/model
/// (upstream `endpoint_identity` re-resolution);
/// [`TurnFn::delegate_replay_turn`] builds the continued turn with
/// stamped overrides applied (upstream `rebuild`).
#[async_trait::async_trait]
pub trait TurnFn: Send + Sync {
    /// Run one child turn to completion text, or fallible error text.
    async fn run_turn(&self, prompt: &str, cancel: CancellationToken) -> Result<String, String>;

    /// Current-resolution stamps for a child this turn would spawn
    /// now. `goal`/`context` stay `None` here — only the spawn
    /// caller knows the task text and fills them before stamping.
    fn delegate_stamps(&self) -> Option<DelegationStamps> {
        None
    }

    /// Whether `child_session_id` holds a non-empty saved
    /// transcript. `None` = this seam cannot probe (legacy path).
    async fn delegate_transcript_nonempty(&self, _child_session_id: &str) -> Option<bool> {
        None
    }

    /// SHA-256 digest of the effective primary endpoint for the
    /// given provider and model in the current profile.
    /// The URL itself is never returned. `None` when this seam
    /// cannot resolve honestly.
    fn delegate_endpoint_sha256(&self, _provider: &str, _model: &str) -> Option<String> {
        None
    }

    /// SHA-256 digest of the nominal base URL, before credential
    /// selection, for provider/model stamps written by older versions.
    fn delegate_nominal_endpoint_sha256(&self, _provider: &str, _model: &str) -> Option<String> {
        None
    }

    /// Build the continued turn for `child_session_id` with
    /// `replay` overrides applied, or `None` to run the plain
    /// factory turn (legacy seam).
    fn delegate_replay_turn(
        &self,
        _child_session_id: &str,
        _replay: &DelegateReplayOverrides,
    ) -> Option<Arc<dyn TurnFn>> {
        None
    }
}

/// Background delegation registry + runner over one [`CronStore`].
pub struct DelegateRunner {
    store: Arc<CronStore>,
}

/// Keep the generation registered until its turn (including child-registry
/// cleanup) has exited, even if cancellation already settled the row.
struct ActiveDelegation {
    store: Arc<CronStore>,
    id: String,
}

impl Drop for ActiveDelegation {
    fn drop(&mut self) {
        self.store
            .active_delegations
            .lock()
            .unwrap()
            .remove(&self.id);
    }
}

impl DelegateRunner {
    /// Runner over an owned store (shared with the scheduler when both run).
    pub fn new(store: Arc<CronStore>) -> Self {
        Self { store }
    }

    /// Persist `pending`, mint its cancellation token, and spawn the tokio
    /// task. Returns the delegation id immediately; poll [`Self::result`]
    /// or [`Self::wait`] for the outcome (background semantics: the spawner
    /// never blocks on the child).
    pub fn spawn(&self, request: DelegateRequest, turn: Arc<dyn TurnFn>) -> CronResult<String> {
        self.spawn_with_claim(request, turn, None)
    }

    /// Publish a resumed generation only while the source claim still belongs
    /// to this caller. The claim is consumed in the same transaction that
    /// inserts the new generation.
    pub fn spawn_claimed_continuation(
        &self,
        source_id: &str,
        claim_token: &str,
        request: DelegateRequest,
        turn: Arc<dyn TurnFn>,
    ) -> CronResult<String> {
        self.spawn_with_claim(request, turn, Some((source_id, claim_token)))
    }

    fn spawn_with_claim(
        &self,
        mut request: DelegateRequest,
        turn: Arc<dyn TurnFn>,
        claim: Option<(&str, &str)>,
    ) -> CronResult<String> {
        let id = request
            .id
            .take()
            .unwrap_or_else(|| uuid::Uuid::new_v4().simple().to_string()[..12].to_string());
        let mut stamps = request.stamps.take().unwrap_or_default();
        stamps.subagent_id = Some(
            request
                .subagent_id
                .take()
                .or(stamps.subagent_id)
                .unwrap_or_else(mint_subagent_id),
        );
        stamps.root_session = request
            .root_session
            .take()
            .or(stamps.root_session)
            .or_else(|| {
                request
                    .parent_session
                    .as_deref()
                    .map(|parent| self.root_session_for(parent))
            });
        let token = CancellationToken::new();
        {
            let mut active = self.store.active_delegations.lock().unwrap();
            self.store
                .insert_pending_delegation(&id, &request, &stamps, claim, &Zoned::now())?;
            active.insert(id.clone(), token.clone());
        }
        let active = ActiveDelegation {
            store: self.store.clone(),
            id: id.clone(),
        };
        let prompt = request.prompt;
        tokio::spawn(async move {
            run_delegation(&active.store, &active.id, prompt, turn, token).await;
            drop(active);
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

    /// Effective stable subagent id for a delegation row, minting
    /// and persisting one on first use (legacy-row backfill on
    /// first continue): already-stamped rows return their id; an
    /// unstamped row is stamped under a mint-if-unset CAS so a
    /// racing continue never mints a second identity for the same
    /// child. `Ok(None)` for an unknown delegation id.
    pub fn ensure_subagent_id(&self, id: &str) -> CronResult<Option<String>> {
        let Some(record) = self.store.get_delegation(id)? else {
            return Ok(None);
        };
        if let Some(existing) = record.subagent_id {
            return Ok(Some(existing));
        }
        let candidate = mint_subagent_id();
        let _ = self
            .store
            .set_delegation_subagent_id_if_unset(id, &candidate)?;
        Ok(self
            .store
            .get_delegation(id)?
            .and_then(|row| row.subagent_id))
    }

    /// Ancestor root for a child spawned from `parent_session`:
    /// the latest row run in that child session contributes its
    /// stamped root when it has one; otherwise the parent session
    /// itself is the root (top-level spawn). Mirrors upstream's
    /// retained ancestor-owner set within stamped data.
    #[must_use]
    pub fn root_session_for(&self, parent_session: &str) -> String {
        match self
            .store
            .get_latest_delegation_by_child_session(parent_session)
        {
            Ok(Some(row)) => row
                .root_session
                .unwrap_or_else(|| parent_session.to_owned()),
            _ => parent_session.to_owned(),
        }
    }

    /// Latest row carrying stable `subagent_id` (writer store),
    /// or `None`. See [`latest_by_subagent_id`] for listing paths.
    pub fn latest_by_subagent_id(&self, subagent_id: &str) -> CronResult<Option<DelegationRecord>> {
        self.store.get_latest_delegation_by_subagent_id(subagent_id)
    }

    /// Resolve `sid` (stable subagent id OR delegation id) to the
    /// latest/exact row owned by `caller_session` (exact parent
    /// or stamped root; see [`resolve_delegation_ref`]).
    pub fn resolve_owned(
        &self,
        sid: &str,
        caller_session: &str,
    ) -> CronResult<Option<DelegationRecord>> {
        let rows = self.store.list_delegations()?;
        Ok(resolve_delegation_ref(&rows, sid, caller_session).cloned())
    }

    /// CAS-claim a finished delegation for `continue` under
    /// `token` (upstream `resumable.claim`), keyed on the stable
    /// child identity: only the LATEST generation for a stamped
    /// `child_session_id` may claim, and no generation of that
    /// child may be pending/running while a claim is taken (see
    /// `CronStore::claim_delegation_continue`). Exactly one caller
    /// wins `true`; the winner holds the claim until it releases it,
    /// the lease expires, or the new generation is published.
    pub fn claim_continue(&self, id: &str, token: &str) -> CronResult<bool> {
        self.claim_continue_status(id, token)
            .map(|claim| claim == DelegationContinueClaim::Claimed)
    }

    /// Claim continuation with the reason a request was refused.
    pub fn claim_continue_status(
        &self,
        id: &str,
        token: &str,
    ) -> CronResult<DelegationContinueClaim> {
        self.store.claim_delegation_continue_status(
            id,
            token,
            &Zoned::now(),
            crate::store::DELEGATION_CONTINUE_CLAIM_TTL_SECONDS,
        )
    }

    /// Release a `continue` claim held under `token` (upstream
    /// `resumable.release`): `true` iff the token still owned it.
    /// Every pre-run `continue` refusal releases through here,
    /// leaving the resume spec unconsumed for a later retry.
    pub fn release_claim(&self, id: &str, token: &str) -> CronResult<bool> {
        self.store.release_delegation_claim(id, token)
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
                goal: record.goal.clone(),
                context: record.context.clone(),
                toolsets: record.toolsets.clone(),
                model: record.model.clone(),
                provider: record.provider.clone(),
                endpoint_sha256: record.endpoint_sha256.clone(),
                route_json: record.route_json.clone(),
                cwd: record.cwd.clone(),
                claim_owner: record.claim_owner.clone(),
                claim_expires_ts: record.claim_expires_ts,
                subagent_id: record.subagent_id.clone(),
                root_session: record.root_session.clone(),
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
        let active = self.store.active_delegations.lock().unwrap();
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
        if cancelled && let Some(token) = active.get(id) {
            token.cancel();
        }
        Ok(cancelled)
    }

    /// Whether the generation can still be running after its row settled.
    pub fn is_task_active(&self, id: &str) -> bool {
        self.store
            .active_delegations
            .lock()
            .unwrap()
            .contains_key(id)
    }

    /// Whether this store still owns any executing delegation tasks.
    pub fn has_active_tasks(&self) -> bool {
        !self.store.active_delegations.lock().unwrap().is_empty()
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
            if result.state == DelegationState::Cancelled
                || (result.state.is_terminal() && !self.is_task_active(id))
                || tokio::time::Instant::now() >= deadline
            {
                return Ok(result);
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }
}

/// Task body: `pending -> running`, run the turn, fence the finish by CAS.
async fn run_delegation(
    store: &CronStore,
    id: &str,
    prompt: String,
    turn: Arc<dyn TurnFn>,
    token: CancellationToken,
) {
    let now = Zoned::now();
    let started = store
        .transition_delegation(
            id,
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
            id,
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
                id,
                DelegationState::Running,
                DelegationState::Done,
                Some(&text),
                None,
                &now,
            );
        }
        Err(error) => {
            let _ = store.transition_delegation(
                id,
                DelegationState::Running,
                DelegationState::Failed,
                None,
                Some(&error),
                &now,
            );
        }
    }
}

/// sha256 hex digest of `bytes` (upstream `endpoint_identity`:
/// `hashlib.sha256(base_url.encode()).hexdigest()`).
///
/// Hand-rolled because this crate owns no sha2 dependency edge
/// (adding one is outside the phase-1 owned files) and the digest
/// is only ever compared for equality against a digest computed
/// the same way. Correctness is pinned below against the FIPS
/// 180-4 test vectors. The raw input (a base URL that may carry a
/// key in its query or userinfo) is never stored or printed by
/// callers — only this digest is.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut state: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    // Padding: append 0x80, zeros to 56 mod 64, then the bit length.
    let bit_len = (bytes.len() as u64).wrapping_mul(8);
    let mut padded: Vec<u8> = Vec::with_capacity(bytes.len() + 72);
    padded.extend_from_slice(bytes);
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (i, word) in chunk.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*word);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        state = [
            state[0].wrapping_add(a),
            state[1].wrapping_add(b),
            state[2].wrapping_add(c),
            state[3].wrapping_add(d),
            state[4].wrapping_add(e),
            state[5].wrapping_add(f),
            state[6].wrapping_add(g),
            state[7].wrapping_add(h),
        ];
    }
    let mut hex = String::with_capacity(64);
    for word in state {
        hex.push_str(&format!("{word:08x}"));
    }
    hex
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

    struct SlowCancellationTurn {
        started: tokio::sync::Notify,
        release: tokio::sync::Notify,
    }

    #[async_trait::async_trait]
    impl TurnFn for SlowCancellationTurn {
        async fn run_turn(
            &self,
            _prompt: &str,
            cancel: CancellationToken,
        ) -> Result<String, String> {
            self.started.notify_one();
            cancel.cancelled().await;
            self.release.notified().await;
            Err("stopped".to_owned())
        }
    }

    async fn wait_for_task_exit(runner: &DelegateRunner, id: &str) {
        tokio::time::timeout(Duration::from_secs(5), async {
            while runner.is_task_active(id) {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("old task exited");
    }

    #[tokio::test]
    async fn cancelled_generation_stays_busy_until_its_task_exits() {
        use DelegationContinueClaim as Claim;

        let (_dir, store, runner) = setup();
        let child = Arc::new(SlowCancellationTurn {
            started: tokio::sync::Notify::new(),
            release: tokio::sync::Notify::new(),
        });
        let request = DelegateRequest::new("old turn").with_child_session("same-transcript");
        let id = runner.spawn(request, child.clone()).unwrap();
        tokio::time::timeout(Duration::from_secs(5), child.started.notified())
            .await
            .expect("child started");
        assert!(runner.cancel(&id).unwrap());
        assert_eq!(
            runner.result(&id).unwrap().state,
            DelegationState::Cancelled
        );

        let contender = DelegateRunner::new(store);
        assert_eq!(
            contender.claim_continue_status(&id, "claim").unwrap(),
            Claim::Busy
        );
        child.release.notify_one();
        wait_for_task_exit(&contender, &id).await;

        assert_eq!(
            contender.claim_continue_status(&id, "claim").unwrap(),
            Claim::Claimed
        );
        let subagent_id = contender
            .resume_spec(&id)
            .unwrap()
            .unwrap()
            .subagent_id
            .unwrap();
        let request = DelegateRequest::new("new turn")
            .with_child_session("same-transcript")
            .with_subagent_id(subagent_id);
        let next = contender
            .spawn_claimed_continuation(&id, "claim", request, Arc::new(EchoTurn))
            .unwrap();
        assert_eq!(
            contender
                .wait(&next, Duration::from_secs(5))
                .await
                .unwrap()
                .state,
            DelegationState::Done
        );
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

    #[test]
    fn sha256_hex_matches_fips_vectors() {
        // FIPS 180-4 examples: empty, "abc", and the 56-byte
        // two-block message (exercises the padding boundary).
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        let digest = sha256_hex(b"https://spawn.invalid/v1");
        assert_eq!(digest.len(), 64);
        assert!(digest.chars().all(|c| c.is_ascii_hexdigit()));
        assert_ne!(digest, sha256_hex(b"https://other.invalid/v1"));
    }

    #[tokio::test]
    async fn continue_claim_single_winner_and_release_allows_retry() {
        let (_dir, _store, runner) = setup();
        let id = runner
            .spawn(DelegateRequest::new("claim me"), Arc::new(EchoTurn))
            .unwrap();
        let result = runner.wait(&id, Duration::from_secs(5)).await.unwrap();
        assert_eq!(result.state, DelegationState::Done);
        assert!(
            runner.claim_continue(&id, "tok-a").unwrap(),
            "first claim wins"
        );
        assert!(
            !runner.claim_continue(&id, "tok-b").unwrap(),
            "exactly one claim wins"
        );
        assert!(
            !runner.release_claim(&id, "tok-b").unwrap(),
            "non-owner cannot release"
        );
        assert!(
            runner.release_claim(&id, "tok-a").unwrap(),
            "owner releases"
        );
        // Released: the spec is unconsumed and a retry claims again.
        assert!(runner.claim_continue(&id, "tok-b").unwrap(), "retry claims");
        assert!(runner.release_claim(&id, "tok-b").unwrap());
        // Unknown and non-terminal rows never claim.
        assert!(!runner.claim_continue("nope", "tok").unwrap());
    }

    #[tokio::test]
    async fn older_generation_claim_refused_while_newer_generation_runs_same_child() {
        let (_dir, _store, runner) = setup();
        let gen1 = runner
            .spawn(
                DelegateRequest::new("gen one").with_child_session("child-x"),
                Arc::new(EchoTurn),
            )
            .unwrap();
        let done = runner.wait(&gen1, Duration::from_secs(5)).await.unwrap();
        assert_eq!(done.state, DelegationState::Done);
        // Generation 2 of the SAME child session starts running.
        let gen2 = runner
            .spawn(
                DelegateRequest::new("gen two").with_child_session("child-x"),
                Arc::new(BlockingTurn),
            )
            .unwrap();
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        loop {
            if runner.result(&gen2).unwrap().state == DelegationState::Running {
                break;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "gen2 never reached running"
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        // The exact older delegation id cannot claim the child out
        // from under the running newer generation (Hexe #7 H9).
        assert!(
            !runner.claim_continue(&gen1, "tok-old").unwrap(),
            "older generation refused while newer runs"
        );
        assert!(
            !runner.claim_continue(&gen2, "tok-new").unwrap(),
            "running generation refuses a claim"
        );
        assert!(runner.cancel(&gen2).unwrap());
        let settled = runner.wait(&gen2, Duration::from_secs(5)).await.unwrap();
        assert_eq!(settled.state, DelegationState::Cancelled);
        wait_for_task_exit(&runner, &gen2).await;
        // Even with gen2 finished, only the latest generation claims.
        assert!(
            !runner.claim_continue(&gen1, "tok-old").unwrap(),
            "non-latest generation never claims"
        );
        assert!(runner.claim_continue(&gen2, "tok-new").unwrap());
        assert!(runner.release_claim(&gen2, "tok-new").unwrap());
    }

    #[tokio::test]
    async fn concurrent_continues_same_child_exactly_one_claims() {
        let (_dir, store, runner) = setup();
        let id = runner
            .spawn(
                DelegateRequest::new("race me").with_child_session("child-race"),
                Arc::new(EchoTurn),
            )
            .unwrap();
        let done = runner.wait(&id, Duration::from_secs(5)).await.unwrap();
        assert_eq!(done.state, DelegationState::Done);
        let rival_a = DelegateRunner::new(store.clone());
        let rival_b = DelegateRunner::new(store.clone());
        let (a, b) = std::thread::scope(|scope| {
            let ha = scope.spawn(|| rival_a.claim_continue(&id, "tok-a").unwrap());
            let hb = scope.spawn(|| rival_b.claim_continue(&id, "tok-b").unwrap());
            (ha.join().expect("thread a"), hb.join().expect("thread b"))
        });
        assert!(
            a ^ b,
            "exactly one concurrent continue claims the child (a={a}, b={b})"
        );
        let winner = if a { "tok-a" } else { "tok-b" };
        assert!(runner.release_claim(&id, winner).unwrap());
    }

    #[tokio::test]
    async fn spawn_stamps_roundtrip_through_resume_spec() {
        let (_dir, store, runner) = setup();
        let stamps = DelegationStamps {
            goal: Some("write the parser".to_owned()),
            context: Some("repo at /src".to_owned()),
            toolsets: Some(vec!["file".to_owned()]),
            model: Some("parent-model".to_owned()),
            provider: Some("openai".to_owned()),
            endpoint_sha256: Some(sha256_hex(b"https://spawn.invalid/v1")),
            route_json: Some("{\"wire\":\"openai\"}".to_owned()),
            cwd: Some("/src".to_owned()),
            subagent_id: Some("sa-0123456789abcdef".to_owned()),
            root_session: Some("parent-1".to_owned()),
        };
        let request = DelegateRequest::new("write the parser\n\nContext:\nrepo at /src")
            .with_child_session("delegate-stamped")
            .with_stamps(stamps.clone());
        let id = runner.spawn(request, Arc::new(EchoTurn)).unwrap();
        let result = runner.wait(&id, Duration::from_secs(5)).await.unwrap();
        assert_eq!(result.state, DelegationState::Done);
        let row = store.get_delegation(&id).unwrap().unwrap();
        assert_eq!(row.goal.as_deref(), Some("write the parser"));
        assert_eq!(row.context.as_deref(), Some("repo at /src"));
        assert!(
            row.endpoint_sha256
                .as_deref()
                .is_some_and(|d| d.len() == 64 && d.chars().all(|c| c.is_ascii_hexdigit())),
            "digest only, got {:?}",
            row.endpoint_sha256
        );
        let dump = format!("{row:?}");
        assert!(
            !dump.contains("spawn.invalid"),
            "raw endpoint must never appear in the stored row: {dump}"
        );
        let spec = runner.resume_spec(&id).unwrap().expect("resume spec");
        assert_eq!(spec.goal.as_deref(), Some("write the parser"));
        assert_eq!(spec.context.as_deref(), Some("repo at /src"));
        assert_eq!(spec.toolsets, Some(vec!["file".to_owned()]));
        assert_eq!(spec.model.as_deref(), Some("parent-model"));
        assert_eq!(spec.provider.as_deref(), Some("openai"));
        assert_eq!(spec.endpoint_sha256, stamps.endpoint_sha256);
        assert_eq!(spec.route_json, stamps.route_json);
        assert_eq!(spec.cwd.as_deref(), Some("/src"));
        assert_eq!(spec.claim_owner, None);
        // The spec surfaces a live claim while one is held.
        assert!(runner.claim_continue(&id, "tok").unwrap());
        let spec = runner.resume_spec(&id).unwrap().expect("resume spec");
        assert_eq!(spec.claim_owner.as_deref(), Some("tok"));
        assert!(
            spec.claim_expires_ts.is_some(),
            "a held claim carries its lease expiry: {spec:?}"
        );
        assert_eq!(spec.subagent_id.as_deref(), Some("sa-0123456789abcdef"));
        assert_eq!(spec.root_session.as_deref(), Some("parent-1"));
    }

    #[tokio::test]
    async fn spawn_mints_stable_subagent_id_once_distinct_from_delegation_id() {
        let (_dir, store, runner) = setup();
        let mut request =
            DelegateRequest::new("first generation").with_child_session("delegate-gen1");
        request.parent_session = Some("root-session".to_owned());
        let id = runner.spawn(request, Arc::new(EchoTurn)).unwrap();
        let result = runner.wait(&id, Duration::from_secs(5)).await.unwrap();
        let sa = result.subagent_id.clone().expect("minted subagent id");
        assert!(
            sa.starts_with("sa-")
                && sa.len() == 19
                && sa[3..].chars().all(|c| c.is_ascii_hexdigit()),
            "sa-<16hex> shape, got {sa}"
        );
        assert_ne!(sa, id, "subagent id is distinct from the delegation id");
        let row = store.get_delegation(&id).unwrap().unwrap();
        assert_eq!(row.subagent_id.as_deref(), Some(sa.as_str()));
        assert_eq!(row.root_session.as_deref(), Some("root-session"));
        // Minted once: ensure returns the same id, never a second.
        assert_eq!(
            runner.ensure_subagent_id(&id).unwrap().as_deref(),
            Some(sa.as_str())
        );
        let spec = runner.resume_spec(&id).unwrap().expect("spec");
        assert_eq!(spec.subagent_id.as_deref(), Some(sa.as_str()));
        assert_eq!(spec.root_session.as_deref(), Some("root-session"));
    }

    #[tokio::test]
    async fn sequential_generations_share_subagent_and_child_latest_resolves() {
        let (_dir, store, runner) = setup();
        let sa = "sa-aaaabbbbccccdddd".to_owned();
        let mut first = DelegateRequest::new("gen one").with_child_session("delegate-shared");
        first.parent_session = Some("parent-1".to_owned());
        first.subagent_id = Some(sa.clone());
        let id1 = runner.spawn(first, Arc::new(EchoTurn)).unwrap();
        runner.wait(&id1, Duration::from_secs(5)).await.unwrap();
        // Continue-shaped second generation: new delegation row,
        // SAME stable subagent id + same child session.
        let mut second = DelegateRequest::new("gen two").with_child_session("delegate-shared");
        second.parent_session = Some("parent-1".to_owned());
        second.subagent_id = Some(sa.clone());
        let id2 = runner.spawn(second, Arc::new(EchoTurn)).unwrap();
        assert_ne!(id1, id2, "each generation is a new delegation row");
        runner.wait(&id2, Duration::from_secs(5)).await.unwrap();
        for id in [&id1, &id2] {
            let row = store.get_delegation(id).unwrap().unwrap();
            assert_eq!(row.subagent_id.as_deref(), Some(sa.as_str()));
            assert_eq!(row.child_session_id.as_deref(), Some("delegate-shared"));
        }
        // Stable addressing resolves the LATEST generation;
        // delegation-id addressing still names its exact row.
        let latest = runner.latest_by_subagent_id(&sa).unwrap().expect("latest");
        assert_eq!(latest.id, id2);
        let rows = runner.list_records().unwrap();
        assert_eq!(
            resolve_delegation_ref(&rows, &sa, "parent-1")
                .expect("owned")
                .id,
            id2
        );
        assert_eq!(
            resolve_delegation_ref(&rows, &id1, "parent-1")
                .expect("owned")
                .id,
            id1,
            "delegation-id addressing keeps working (phase 1)"
        );
        // Root = parent at top level, so the parent owns; a
        // stranger resolves nothing.
        assert!(record_owned_by(&rows[0], "parent-1"));
        assert!(!record_owned_by(&rows[0], "stranger-session"));
        assert!(resolve_delegation_ref(&rows, &sa, "stranger-session").is_none());
        assert!(
            runner
                .resolve_owned(&sa, "stranger-session")
                .unwrap()
                .is_none()
        );
    }

    #[tokio::test]
    async fn ancestor_root_owns_and_inherits_at_spawn() {
        let (_dir, store, runner) = setup();
        // Depth-1 row roots at its parent (top-level spawn).
        let mut mid = DelegateRequest::new("middle child").with_child_session("delegate-mid");
        mid.parent_session = Some("root-session".to_owned());
        let mid_id = runner.spawn(mid, Arc::new(EchoTurn)).unwrap();
        runner.wait(&mid_id, Duration::from_secs(5)).await.unwrap();
        // Depth-2 row spawned FROM the middle child inherits the
        // stamped root instead of rooting at its immediate parent.
        let mut leaf = DelegateRequest::new("leaf child").with_child_session("delegate-leaf");
        leaf.parent_session = Some("delegate-mid".to_owned());
        let leaf_id = runner.spawn(leaf, Arc::new(EchoTurn)).unwrap();
        runner.wait(&leaf_id, Duration::from_secs(5)).await.unwrap();
        let leaf_row = store.get_delegation(&leaf_id).unwrap().unwrap();
        assert_eq!(leaf_row.root_session.as_deref(), Some("root-session"));
        let rows = runner.list_records().unwrap();
        // Ancestor (root) and exact parent both own the leaf; a
        // stranger does not (registry.py tier-2 intent).
        assert!(record_owned_by(&leaf_row, "delegate-mid"));
        assert!(record_owned_by(&leaf_row, "root-session"));
        assert!(!record_owned_by(&leaf_row, "other-session"));
        let leaf_sa = leaf_row.subagent_id.clone().expect("leaf sa");
        assert_eq!(
            resolve_delegation_ref(&rows, &leaf_sa, "root-session")
                .expect("ancestor resolves")
                .id,
            leaf_id
        );
        assert!(resolve_delegation_ref(&rows, &leaf_sa, "other-session").is_none());
        assert_eq!(runner.root_session_for("delegate-mid"), "root-session");
        assert_eq!(runner.root_session_for("never-a-child"), "never-a-child");
    }

    #[tokio::test]
    async fn legacy_row_without_subagent_id_backfills_on_ensure() {
        let (_dir, store, runner) = setup();
        // Legacy row: created + child-stamped + finished through
        // the store directly (no phase-2 stamp ever landed).
        let created = store
            .create_delegation(
                "d-legacy-gen0",
                "old prompt",
                Some("parent-1"),
                &Zoned::now(),
            )
            .unwrap();
        assert_eq!(created.subagent_id, None);
        assert!(
            store
                .set_delegation_child_session("d-legacy-gen0", "delegate-legacy")
                .unwrap()
        );
        assert!(
            store
                .transition_delegation(
                    "d-legacy-gen0",
                    DelegationState::Pending,
                    DelegationState::Done,
                    Some("old result"),
                    None,
                    &Zoned::now(),
                )
                .unwrap()
        );
        let minted = runner
            .ensure_subagent_id("d-legacy-gen0")
            .unwrap()
            .expect("backfilled");
        assert!(
            minted.starts_with("sa-") && minted.len() == 19,
            "backfill mints sa-<16hex>, got {minted}"
        );
        let row = store.get_delegation("d-legacy-gen0").unwrap().unwrap();
        assert_eq!(
            row.subagent_id.as_deref(),
            Some(minted.as_str()),
            "persisted"
        );
        // Second ensure is stable (minted once).
        assert_eq!(
            runner
                .ensure_subagent_id("d-legacy-gen0")
                .unwrap()
                .as_deref(),
            Some(minted.as_str())
        );
        assert_eq!(runner.ensure_subagent_id("nope").unwrap(), None);
        // Backfill is visible to addressing immediately.
        let resolved = runner
            .resolve_owned(&minted, "parent-1")
            .unwrap()
            .expect("owned");
        assert_eq!(resolved.id, "d-legacy-gen0");
    }
}
