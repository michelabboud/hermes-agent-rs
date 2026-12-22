//! Native-dialog queue over the shared multiplexed CDP session (plan 08 G1b).
//!
//! One [`BrowserSession`] is shared by `browser_exec`, `browser_cdp`
//! and `browser_dialog` for the current scoped registry: it lazily
//! owns a single [`CdpSession`] actor, pumps its events for native
//! `Page.javascriptDialogOpening` / `Page.javascriptDialogClosed`
//! traffic, and answers `browser_dialog` against the queue — the
//! upstream `browser/supervisor.py` + `supervisor_dialogs.py`
//! contract. The Browserbase Fetch bridge (G1c, the sibling
//! `dialog_bridge` module) feeds the same queue from injected-script
//! sync XHRs intercepted via `Fetch.requestPaused`; native capture
//! stays live for `beforeunload` and bridge-less endpoints.
//!
//! Upstream semantics kept exactly: `d-{sequence}` ids, claimed
//! once, retired on response or close, `recent_dialogs` ring of 20,
//! `closed_by` agent/auto_policy/remote/watchdog, auto policies
//! archiving before they respond, `promptText` handling, and every
//! `respond_to_dialog` validation message including candidate
//! order (insertion) versus known-id order (sorted).
//!
//! Deliberate divergences, stated honestly:
//!
//! * `promptText` is sent only when accepting a prompt. Upstream's
//!   `Optional` check also sends `""` when dismissing one; the plan
//!   body wins here.
//! * There is no inactive/loop state: with an endpoint configured
//!   the supervisor counts as attached (lazy), without one the
//!   tool answers the exact no-supervisor message. A dead session
//!   clears its queue, so later calls report no open dialog.
//! * Snapshots are redacted with `hermes-security` over the full
//!   text and then capped at [`DIALOG_SNAPSHOT_MAX_CHARS`]:
//!   redacting first keeps a secret straddling the cut masked.
//! * A lagged event consumer retires its whole queue as `remote`
//!   (the G1a contract declares the derived snapshot invalid).
//! * Explicit-target `browser_cdp` calls detach afterwards so
//!   one-shot sessions never accumulate on the shared socket.
//! * Closed is terminal with no reconnect (same as [`CdpSession`]):
//!   a dead session keeps failing loudly instead of resuming a
//!   dialog operation on a fresh socket by accident.
//! * Bridge fulfills reuse this module's 10s tool deadline where
//!   upstream allows 5s for `Fetch.fulfillRequest` (the plan requires
//!   reusing G1b deadlines exactly), and the bridge JSON body's
//!   `prompt_text` is gated on accept like the native `promptText`
//!   rule, where upstream sends it whenever the type is prompt.
//!
//! Teardown: the pump and watchdog tasks hold only [`Weak`]
//! handles, and dropping the last registry handle aborts them
//! through the inner `Drop`, so no handler outlives teardown.

use std::collections::HashMap;
use std::sync::{Arc, Weak};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use hermes_browser::{CdpClientError, CdpEventReceiver, CdpSession};
use hermes_security::{RegexSecretScanner, SecretScanner};
use serde_json::{Value, json};
use tokio::sync::Mutex;
use tokio::task::JoinHandle;
use tokio::time::Instant;

use super::dialog_bridge::{BridgeState, dialog_response_wire_call};

/// Tool-level timeout for `browser_dialog` (upstream
/// `respond_to_dialog(timeout=10.0)`).
pub const DIALOG_TOOL_TIMEOUT_SECS: u64 = 10;
/// Default `browser.dialog_timeout_s` (upstream
/// `DEFAULT_DIALOG_TIMEOUT_S`).
pub const DEFAULT_DIALOG_TIMEOUT_SECS: u64 = 300;
/// Last N closed dialogs kept (upstream `RECENT_DIALOGS_MAX`).
pub const RECENT_DIALOGS_MAX: usize = 20;
/// Char cap on redacted message/prompt snapshots (upstream only
/// redacts; the plan additionally requires the cap).
pub const DIALOG_SNAPSHOT_MAX_CHARS: usize = 2000;

/// Exact no-supervisor message (upstream `browser_dialog`, when no
/// CDP supervisor is attached to the task).
pub const NO_SUPERVISOR_MESSAGE: &str = "No CDP supervisor is attached to this task: no browser \
    session has been started yet. Call browser_exec or /browser connect first.";

/// Upstream dialog policy (`browser.dialog_policy`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DialogPolicy {
    /// Queue dialogs and arm the watchdog (upstream default).
    #[default]
    MustRespond,
    /// Dismiss immediately, archiving as `auto_policy`.
    AutoDismiss,
    /// Accept with the default prompt text, archiving as `auto_policy`.
    AutoAccept,
}

impl DialogPolicy {
    /// Parse the exact upstream policy name; anything else (absent,
    /// mistyped) falls back to the upstream default `must_respond`
    /// instead of failing registry build.
    pub fn parse(raw: &str) -> Self {
        match raw.trim() {
            "must_respond" => Self::MustRespond,
            "auto_dismiss" => Self::AutoDismiss,
            "auto_accept" => Self::AutoAccept,
            _ => Self::MustRespond,
        }
    }

    /// Exact upstream policy name.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::MustRespond => "must_respond",
            Self::AutoDismiss => "auto_dismiss",
            Self::AutoAccept => "auto_accept",
        }
    }
}

/// Dialog settings captured from [`super::BrowserExecConfig`] on the
/// first call that starts the session (first start wins, matching
/// the upstream supervisor's constructor semantics).
#[derive(Debug, Clone, Copy)]
pub struct DialogSettings {
    /// Queue/auto-dismiss/auto-accept policy.
    pub policy: DialogPolicy,
    /// `must_respond` watchdog per dialog.
    pub timeout: Duration,
}

/// Who closed a dialog (upstream `closed_by` vocabulary).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ClosedBy {
    Agent,
    AutoPolicy,
    Remote,
    Watchdog,
}

impl ClosedBy {
    fn as_str(&self) -> &'static str {
        match self {
            Self::Agent => "agent",
            Self::AutoPolicy => "auto_policy",
            Self::Remote => "remote",
            Self::Watchdog => "watchdog",
        }
    }
}

/// A JS dialog currently open on some frame's session (upstream
/// `PendingDialog`; `cdp_session_id` stays private, never snapshotted).
#[derive(Debug, Clone)]
struct PendingDialog {
    id: String,
    dialog_type: String,
    message: String,
    default_prompt: String,
    opened_at: f64,
    cdp_session_id: String,
    frame_id: Option<String>,
    /// `Fetch` pause correlation for bridge-captured dialogs
    /// (upstream `bridge_request_id`); `None` is a native dialog,
    /// answered with `Page.handleJavaScriptDialog`.
    bridge_request_id: Option<String>,
}

impl PendingDialog {
    /// Upstream `to_dict` keys with redacted, capped text.
    fn snapshot(&self) -> Value {
        json!({
            "id": self.id,
            "type": self.dialog_type,
            "message": snapshot_text(&self.message),
            "default_prompt": snapshot_text(&self.default_prompt),
            "opened_at": self.opened_at,
            "frame_id": self.frame_id.clone().map(Value::String).unwrap_or(Value::Null),
        })
    }
}

/// A dialog that was opened and then handled (upstream
/// `DialogRecord`, kept briefly in `recent_dialogs`).
#[derive(Debug, Clone)]
struct DialogRecord {
    id: String,
    dialog_type: String,
    message: String,
    opened_at: f64,
    closed_at: f64,
    closed_by: ClosedBy,
    frame_id: Option<String>,
}

impl DialogRecord {
    /// Upstream `to_dict` keys with redacted, capped text.
    fn snapshot(&self) -> Value {
        json!({
            "id": self.id,
            "type": self.dialog_type,
            "message": snapshot_text(&self.message),
            "opened_at": self.opened_at,
            "closed_at": self.closed_at,
            "closed_by": self.closed_by.as_str(),
            "frame_id": self.frame_id.clone().map(Value::String).unwrap_or(Value::Null),
        })
    }
}

/// Admission inputs for one dialog, native or bridge-captured.
#[derive(Debug)]
pub(super) struct AdmitDialogParams {
    pub(super) dialog_type: String,
    pub(super) message: String,
    pub(super) default_prompt: String,
    pub(super) cdp_session_id: String,
    pub(super) frame_id: Option<String>,
    pub(super) bridge_request_id: Option<String>,
}

/// Queue state behind one mutex. `pending` keeps insertion order:
/// it is both the claim list and the candidate order.
struct DialogState {
    pending: Vec<PendingDialog>,
    recent: Vec<DialogRecord>,
    seq: u64,
    watchdogs: HashMap<String, JoinHandle<()>>,
    bridge: BridgeState,
}

/// The lazily started actor: one socket, its pump task, and the
/// attached page session once a page call needs it.
struct StartedSession {
    session: CdpSession,
    page_session_id: Option<String>,
    pump: JoinHandle<()>,
}

struct BrowserSessionInner {
    started: Mutex<Option<StartedSession>>,
    dialogs: Mutex<DialogState>,
}

impl Drop for BrowserSessionInner {
    fn drop(&mut self) {
        // Best-effort prompt teardown: abort the pump and every
        // watchdog so no task outlives the last registry handle.
        // `abort` is synchronous and runtime-free, hence safe here;
        // tasks stranded by a contended lock still exit on their
        // next `Weak` upgrade, holding no strong handle meanwhile.
        if let Ok(started) = self.started.try_lock()
            && let Some(session) = started.as_ref()
        {
            session.pump.abort();
        }
        if let Ok(mut dialogs) = self.dialogs.try_lock() {
            for (_, handle) in dialogs.watchdogs.drain() {
                handle.abort();
            }
        }
    }
}

/// Shared lazy CDP supervisor session: one actor per scoped
/// registry, cloned into every browser tool config. Clones share
/// the socket, the queue, and the pump; the socket opens on first
/// use and never reconnects once closed.
#[derive(Clone)]
pub struct BrowserSession {
    inner: Arc<BrowserSessionInner>,
}

impl BrowserSession {
    /// Fresh unstarted session (no socket until first use).
    pub fn new() -> Self {
        Self {
            inner: Arc::new(BrowserSessionInner {
                started: Mutex::new(None),
                dialogs: Mutex::new(DialogState {
                    pending: Vec::new(),
                    recent: Vec::new(),
                    seq: 0,
                    watchdogs: HashMap::new(),
                    bridge: BridgeState::new(),
                }),
            }),
        }
    }

    /// Connect the shared socket (spawning the dialog pump once) and
    /// return it. Without an endpoint this is the named
    /// `no_cdp_endpoint` payload; past close it is the closed error.
    /// Holds the start lock across connect: concurrent callers share
    /// one single-flight start.
    pub async fn ensure_connected(
        &self,
        cdp_ws_url: Option<&str>,
        settings: DialogSettings,
        tool: &str,
        timeout: Duration,
    ) -> Result<CdpSession, Value> {
        let mut started = self.inner.started.lock().await;
        if let Some(session) = started.as_ref() {
            if session.session.is_closed() {
                return Err(super::err_payload(
                    "cdp_error",
                    CdpClientError::Closed.to_string(),
                ));
            }
            return Ok(session.session.clone());
        }
        let Some(url) = cdp_ws_url.filter(|u| !u.trim().is_empty()) else {
            return Err(super::no_endpoint_payload(tool));
        };
        let deadline = Instant::now() + timeout;
        // `connect` takes no deadline; bound it so a dead endpoint
        // cannot hang the tool past its timeout.
        let session = match tokio::time::timeout_at(deadline, CdpSession::connect(url)).await {
            Ok(Ok(session)) => session,
            Ok(Err(e)) => return Err(super::err_payload("cdp_error", e.to_string())),
            Err(_) => {
                return Err(super::err_payload(
                    "browser_exec_timeout",
                    format!(
                        "{tool}: timed out after {}s attaching to the CDP endpoint.",
                        timeout.as_secs()
                    ),
                ));
            }
        };
        // Subscribe before any attach so early events are captured.
        let events = session.subscribe();
        let pump = tokio::spawn(pump_events(Arc::downgrade(&self.inner), events, settings));
        *started = Some(StartedSession {
            session: session.clone(),
            page_session_id: None,
            pump,
        });
        Ok(session)
    }

    /// The shared socket plus its attached page session, attaching
    /// to the first page target on first use (creating an
    /// `about:blank` page when none exists, like the old client).
    pub async fn ensure_page(
        &self,
        cdp_ws_url: Option<&str>,
        settings: DialogSettings,
        tool: &str,
        timeout: Duration,
    ) -> Result<(CdpSession, String), Value> {
        let session = self
            .ensure_connected(cdp_ws_url, settings, tool, timeout)
            .await?;
        let sid = {
            let mut started = self.inner.started.lock().await;
            let Some(slot) = started.as_mut() else {
                // `ensure_connected` just started it; only a racing
                // `close` can empty the slot — report closed, never panic.
                return Err(super::err_payload(
                    "cdp_error",
                    CdpClientError::Closed.to_string(),
                ));
            };
            if let Some(sid) = slot.page_session_id.clone() {
                return Ok((session, sid));
            }
            let deadline = Instant::now() + timeout;
            let cdp_error = |e: CdpClientError| super::err_payload("cdp_error", e.to_string());
            let targets = session
                .call(None, "Target.getTargets", json!({}), deadline)
                .await
                .map_err(cdp_error)?;
            let page_target = targets
                .get("targetInfos")
                .and_then(Value::as_array)
                .and_then(|infos| {
                    infos
                        .iter()
                        .find(|t| t.get("type").and_then(Value::as_str) == Some("page"))
                })
                .and_then(|t| t.get("targetId").and_then(Value::as_str))
                .map(str::to_owned);
            let target_id = match page_target {
                Some(id) => id,
                None => {
                    let created = session
                        .call(
                            None,
                            "Target.createTarget",
                            json!({ "url": "about:blank" }),
                            deadline,
                        )
                        .await
                        .map_err(cdp_error)?;
                    created
                        .get("targetId")
                        .and_then(Value::as_str)
                        .map(str::to_owned)
                        .ok_or_else(|| cdp_error(CdpClientError::NoPageTarget))?
                }
            };
            let sid = session
                .attach_to_target(&target_id, deadline)
                .await
                .map_err(cdp_error)?;
            slot.page_session_id = Some(sid.clone());
            sid
        };
        // Install the dialog bridge on the freshly admitted page
        // session (upstream `_attach_initial_page`), after releasing
        // the start lock so its bounded quiet steps cannot stall a
        // racing caller. Failure only records into the bridge
        // snapshot; native capture stays live either way.
        self.install_dialog_bridge(&session, &sid).await;
        Ok((session, sid))
    }

    /// Accept or dismiss a pending dialog (upstream
    /// `respond_to_dialog`): exact validation messages, claim-once
    /// under the queue lock, `Page.handleJavaScriptDialog` on the
    /// captured CDP session bounded by the 10s tool timeout, retired
    /// as `agent` whatever the outcome. Success
    /// `{success:true,action,dialog}`; failure `{success:false,error}`.
    pub async fn respond_to_dialog(
        &self,
        action: &str,
        prompt_text: Option<&str>,
        dialog_id: Option<&str>,
    ) -> Value {
        if action != "accept" && action != "dismiss" {
            return fail(format!(
                "action must be 'accept' or 'dismiss', got {}",
                py_repr(action)
            ));
        }
        let mut dialogs = self.inner.dialogs.lock().await;
        if dialogs.pending.is_empty() {
            return fail("no dialog is currently open");
        }
        let index = match dialog_id {
            Some(id) => match dialogs.pending.iter().position(|d| d.id == id) {
                Some(index) => index,
                None => {
                    let mut known: Vec<String> =
                        dialogs.pending.iter().map(|d| d.id.clone()).collect();
                    known.sort();
                    return fail(format!(
                        "dialog_id {} not found (known: {})",
                        py_repr(id),
                        py_str_list(&known)
                    ));
                }
            },
            None => {
                if dialogs.pending.len() > 1 {
                    let ids: Vec<String> = dialogs.pending.iter().map(|d| d.id.clone()).collect();
                    return fail(format!(
                        "{} pending dialogs; specify dialog_id. Candidates: {}",
                        ids.len(),
                        py_str_list(&ids)
                    ));
                }
                0
            }
        };
        // Claim exactly once: pop from the queue and cancel the
        // watchdog before any await, so a concurrent claim sees the
        // exact not-found message instead of double-responding.
        let dialog = dialogs.pending.remove(index);
        if let Some(handle) = dialogs.watchdogs.remove(&dialog.id) {
            handle.abort();
        }
        let snapshot = dialog.snapshot();
        drop(dialogs);
        let outcome = self
            .send_dialog_response(&dialog, action == "accept", prompt_text)
            .await;
        self.archive(dialog, ClosedBy::Agent).await;
        match outcome {
            Ok(()) => json!({ "success": true, "action": action, "dialog": snapshot }),
            Err(error) => fail(error),
        }
    }

    /// Redacted pending-dialog snapshots in candidate order.
    pub async fn pending_dialogs(&self) -> Vec<Value> {
        self.inner
            .dialogs
            .lock()
            .await
            .pending
            .iter()
            .map(PendingDialog::snapshot)
            .collect()
    }

    /// Redacted recent-dialog snapshots, oldest first.
    pub async fn recent_dialogs(&self) -> Vec<Value> {
        self.inner
            .dialogs
            .lock()
            .await
            .recent
            .iter()
            .map(DialogRecord::snapshot)
            .collect()
    }

    /// Whether this session/requestId pair already correlates to a
    /// bridge dialog: either still pending, or in the bounded seen
    /// ring (replays after a response must not re-admit).
    pub(super) async fn bridge_request_seen(&self, cdp_session_id: &str, request_id: &str) -> bool {
        let dialogs = self.inner.dialogs.lock().await;
        dialogs.bridge.seen_contains(cdp_session_id, request_id)
            || dialogs.pending.iter().any(|d| {
                d.cdp_session_id == cdp_session_id
                    && d.bridge_request_id.as_deref() == Some(request_id)
            })
    }

    /// Record a bridge requestId correlation before admitting, so a
    /// replayed pause is dropped as a duplicate.
    pub(super) async fn record_bridge_request(&self, cdp_session_id: &str, request_id: &str) {
        self.inner
            .dialogs
            .lock()
            .await
            .bridge
            .record_seen(cdp_session_id, request_id);
    }

    /// Forget every bridge correlation (event lag invalidated the
    /// derived queue; a later genuine pause may admit afresh).
    pub(super) async fn clear_bridge_seen(&self) {
        self.inner.dialogs.lock().await.bridge.clear_seen();
    }

    /// Snapshot of bridge install/correlation state for
    /// `dialog_bridge_snapshot`.
    pub(super) async fn bridge_state(&self) -> BridgeState {
        self.inner.dialogs.lock().await.bridge.clone()
    }

    /// Whether bridge install was already attempted on this session.
    pub(super) async fn bridge_install_attempted(&self, session_id: &str) -> bool {
        self.inner
            .dialogs
            .lock()
            .await
            .bridge
            .install_attempted(session_id)
    }

    /// Record one install attempt's outcome (`None` error = success).
    pub(super) async fn record_bridge_install(&self, session_id: &str, error: Option<String>) {
        self.inner
            .dialogs
            .lock()
            .await
            .bridge
            .record_install(session_id, error);
    }

    /// The live shared socket, if started (bridge sends go through
    /// its actor like every other call).
    pub(super) async fn live_session(&self) -> Option<CdpSession> {
        self.inner
            .started
            .lock()
            .await
            .as_ref()
            .map(|slot| slot.session.clone())
    }

    /// The attached page session id, if a page call attached one
    /// (the native pump's session fallback, reused by the bridge).
    pub(super) async fn page_session_id(&self) -> Option<String> {
        self.inner
            .started
            .lock()
            .await
            .as_ref()
            .and_then(|slot| slot.page_session_id.clone())
    }

    /// Close the shared socket and retire every pending dialog as
    /// `remote`. Closed is terminal: the started record stays so
    /// later calls fail loudly instead of resuming on a new socket.
    pub async fn close(&self) {
        // Abort the pump first so no event can re-admit mid-teardown.
        let session = {
            let started = self.inner.started.lock().await;
            started.as_ref().map(|slot| {
                slot.pump.abort();
                slot.session.clone()
            })
        };
        if let Some(session) = session {
            session.close();
        }
        self.retire_all_as(ClosedBy::Remote).await;
        self.clear_bridge_seen().await;
    }

    /// Admit one dialog (upstream `_admit_dialog`): auto policies
    /// archive first as `auto_policy` and respond quietly;
    /// `must_respond` queues plus a watchdog that dismisses on
    /// expiry. The event pump is the caller for native dialogs; the
    /// bridge handler calls it for Fetch-captured ones. Returns the
    /// minted `d-{sequence}` id.
    pub(super) async fn admit_dialog(
        &self,
        settings: DialogSettings,
        params: AdmitDialogParams,
    ) -> String {
        let dialog = self
            .next_pending(
                params.dialog_type,
                params.message,
                params.default_prompt,
                params.cdp_session_id,
                params.frame_id,
                params.bridge_request_id,
            )
            .await;
        let id = dialog.id.clone();
        if settings.policy != DialogPolicy::MustRespond {
            let accept = settings.policy == DialogPolicy::AutoAccept;
            let prompt = if accept {
                dialog.default_prompt.clone()
            } else {
                String::new()
            };
            self.archive(dialog.clone(), ClosedBy::AutoPolicy).await;
            let weak = Arc::downgrade(&self.inner);
            tokio::spawn(async move {
                let Some(inner) = weak.upgrade() else {
                    return;
                };
                let _ = Self { inner }
                    .send_dialog_response(&dialog, accept, Some(&prompt))
                    .await;
            });
            return id;
        }
        {
            let mut dialogs = self.inner.dialogs.lock().await;
            dialogs.pending.push(dialog);
        }
        let weak = Arc::downgrade(&self.inner);
        let timeout = settings.timeout;
        let sticker = id.clone();
        let handle = tokio::spawn(async move {
            tokio::time::sleep(timeout).await;
            let Some(inner) = weak.upgrade() else {
                return;
            };
            Self { inner }.expire_dialog(&sticker).await;
        });
        self.inner
            .dialogs
            .lock()
            .await
            .watchdogs
            .insert(id.clone(), handle);
        id
    }

    /// Mint the next `d-{sequence}` dialog.
    async fn next_pending(
        &self,
        dialog_type: String,
        message: String,
        default_prompt: String,
        cdp_session_id: String,
        frame_id: Option<String>,
        bridge_request_id: Option<String>,
    ) -> PendingDialog {
        let mut dialogs = self.inner.dialogs.lock().await;
        dialogs.seq += 1;
        PendingDialog {
            id: format!("d-{}", dialogs.seq),
            dialog_type,
            message,
            default_prompt,
            opened_at: now_epoch(),
            cdp_session_id,
            frame_id,
            bridge_request_id,
        }
    }

    /// Watchdog expiry (upstream `_dialog_timeout_expired`): retire
    /// as `watchdog` first, then dismiss quietly to unblock the page.
    /// A re-admitted same-id dialog cannot exist (ids are unique),
    /// so pop-if-present is exact.
    async fn expire_dialog(&self, id: &str) {
        let dialog = {
            let mut dialogs = self.inner.dialogs.lock().await;
            let found = dialogs
                .pending
                .iter()
                .position(|d| d.id == id)
                .map(|index| dialogs.pending.remove(index));
            dialogs.watchdogs.remove(id);
            match found {
                Some(dialog) => {
                    archive_locked(&mut dialogs, dialog.clone(), ClosedBy::Watchdog);
                    Some(dialog)
                }
                None => None,
            }
        };
        if let Some(dialog) = dialog {
            let _ = self.send_dialog_response(&dialog, false, None).await;
        }
    }

    /// Remove one pending dialog, archiving it and cancelling its
    /// watchdog (upstream `_retire_dialog`).
    async fn retire(&self, id: &str, closed_by: ClosedBy) {
        let mut dialogs = self.inner.dialogs.lock().await;
        if let Some(index) = dialogs.pending.iter().position(|d| d.id == id) {
            let dialog = dialogs.pending.remove(index);
            if let Some(handle) = dialogs.watchdogs.remove(id) {
                handle.abort();
            }
            archive_locked(&mut dialogs, dialog, closed_by);
        }
    }

    /// Retire every pending dialog matching `matches` (detach,
    /// target close, session close, lag invalidation).
    async fn retire_all_where(
        &self,
        closed_by: ClosedBy,
        mut matches: impl FnMut(&PendingDialog) -> bool,
    ) {
        let mut dialogs = self.inner.dialogs.lock().await;
        let mut index = 0;
        while index < dialogs.pending.len() {
            if matches(&dialogs.pending[index]) {
                let dialog = dialogs.pending.remove(index);
                if let Some(handle) = dialogs.watchdogs.remove(&dialog.id) {
                    handle.abort();
                }
                archive_locked(&mut dialogs, dialog, closed_by);
            } else {
                index += 1;
            }
        }
    }

    /// Retire the whole queue (session close, lag invalidation).
    async fn retire_all_as(&self, closed_by: ClosedBy) {
        self.retire_all_where(closed_by, |_| true).await;
    }

    /// Move a dialog to the recent ring (upstream `_retire_dialog`
    /// archive half, for already-claimed dialogs).
    async fn archive(&self, dialog: PendingDialog, closed_by: ClosedBy) {
        let mut dialogs = self.inner.dialogs.lock().await;
        archive_locked(&mut dialogs, dialog, closed_by);
    }

    /// The one response funnel (upstream `_respond`): bridge
    /// dialogs go out as `Fetch.fulfillRequest` on their captured
    /// session, native dialogs as `Page.handleJavaScriptDialog`;
    /// `dialog_response_wire_call` owns both shapes. Agent, auto
    /// policy, and watchdog callers all land here, so bridge dialogs
    /// reuse G1b policy, claim-once, the 10s tool deadline, and
    /// cleanup exactly. An empty captured session falls back to a
    /// browser-level call, mirroring the upstream `or None`.
    async fn send_dialog_response(
        &self,
        dialog: &PendingDialog,
        accept: bool,
        prompt_text: Option<&str>,
    ) -> Result<(), String> {
        let session = {
            self.inner
                .started
                .lock()
                .await
                .as_ref()
                .map(|slot| slot.session.clone())
        };
        let Some(session) = session else {
            return Err(CdpClientError::Closed.to_string());
        };
        if session.is_closed() {
            return Err(CdpClientError::Closed.to_string());
        }
        let (method, params) = dialog_response_wire_call(
            &dialog.id,
            &dialog.dialog_type,
            dialog.bridge_request_id.as_deref(),
            accept,
            prompt_text,
        );
        let session_id =
            (!dialog.cdp_session_id.is_empty()).then_some(dialog.cdp_session_id.as_str());
        let deadline = Instant::now() + Duration::from_secs(DIALOG_TOOL_TIMEOUT_SECS);
        session
            .call(session_id, method, params, deadline)
            .await
            .map(|_| ())
            .map_err(|e| e.to_string())
    }
}

impl std::fmt::Debug for BrowserSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let started = self
            .inner
            .started
            .try_lock()
            .map(|slot| slot.is_some())
            .unwrap_or(false);
        f.debug_struct("BrowserSession")
            .field("started", &started)
            .finish_non_exhaustive()
    }
}

impl Default for BrowserSession {
    fn default() -> Self {
        Self::new()
    }
}

/// Move a dialog to the recent ring, capped at 20 (upstream trims
/// past double capacity but snapshots the last 20, so a strict cap
/// is observationally identical). Caller holds the dialog lock.
fn archive_locked(dialogs: &mut DialogState, dialog: PendingDialog, closed_by: ClosedBy) {
    dialogs.recent.push(DialogRecord {
        id: dialog.id,
        dialog_type: dialog.dialog_type,
        message: dialog.message,
        opened_at: dialog.opened_at,
        closed_at: now_epoch(),
        closed_by,
        frame_id: dialog.frame_id,
    });
    let overflow = dialogs.recent.len().saturating_sub(RECENT_DIALOGS_MAX);
    dialogs.recent.drain(..overflow);
}

/// The dialog pump: the only event consumer of the shared socket.
/// Holds no strong handle — it exits when the session closes or the
/// last registry handle drops. Lock order everywhere is `started`
/// before `dialogs`, never nested across an await holding both.
async fn pump_events(
    inner: Weak<BrowserSessionInner>,
    mut events: CdpEventReceiver,
    settings: DialogSettings,
) {
    loop {
        match events.recv().await {
            Ok(event) => {
                let Some(inner) = inner.upgrade() else {
                    return;
                };
                let session = BrowserSession { inner };
                match event.method.as_str() {
                    "Page.javascriptDialogOpening" => {
                        // Fallback mirrors upstream `session_id or
                        // page_session or ""`.
                        let fallback = {
                            session
                                .inner
                                .started
                                .lock()
                                .await
                                .as_ref()
                                .and_then(|slot| slot.page_session_id.clone())
                                .unwrap_or_default()
                        };
                        let sid = event
                            .session_id
                            .clone()
                            .filter(|sid| !sid.is_empty())
                            .unwrap_or(fallback);
                        let params = &event.params;
                        session
                            .admit_dialog(
                                settings,
                                AdmitDialogParams {
                                    dialog_type: params
                                        .get("type")
                                        .and_then(Value::as_str)
                                        .unwrap_or("")
                                        .to_owned(),
                                    message: params
                                        .get("message")
                                        .and_then(Value::as_str)
                                        .unwrap_or("")
                                        .to_owned(),
                                    default_prompt: params
                                        .get("defaultPrompt")
                                        .and_then(Value::as_str)
                                        .unwrap_or("")
                                        .to_owned(),
                                    cdp_session_id: sid,
                                    frame_id: params
                                        .get("frameId")
                                        .and_then(Value::as_str)
                                        .map(str::to_owned),
                                    bridge_request_id: None,
                                },
                            )
                            .await;
                    }
                    "Page.javascriptDialogClosed" => {
                        // The close event carries no id: clear the
                        // oldest pending native dialog on its session
                        // (bridge dialogs resolve via Fetch, upstream
                        // `_on_dialog_closed`). A session-less close
                        // matches nothing, mirroring upstream.
                        if let Some(sid) = event.session_id.as_ref() {
                            let id = {
                                session
                                    .inner
                                    .dialogs
                                    .lock()
                                    .await
                                    .pending
                                    .iter()
                                    .find(|d| {
                                        d.bridge_request_id.is_none() && &d.cdp_session_id == sid
                                    })
                                    .map(|d| d.id.clone())
                            };
                            if let Some(id) = id {
                                session.retire(&id, ClosedBy::Remote).await;
                            }
                        }
                    }
                    "Target.detachedFromTarget" => {
                        if let Some(sid) = event.params.get("sessionId").and_then(Value::as_str) {
                            session
                                .retire_all_where(ClosedBy::Remote, |d| d.cdp_session_id == sid)
                                .await;
                        }
                    }
                    "Target.targetDestroyed" | "Target.targetCrashed" | "Target.targetClosed" => {
                        if let Some(target) = event.params.get("targetId").and_then(Value::as_str) {
                            let live = {
                                session
                                    .inner
                                    .started
                                    .lock()
                                    .await
                                    .as_ref()
                                    .map(|slot| slot.session.clone())
                            };
                            if let Some(live) = live {
                                let doomed: Vec<String> = {
                                    session
                                        .inner
                                        .dialogs
                                        .lock()
                                        .await
                                        .pending
                                        .iter()
                                        .filter(|d| {
                                            live.target_of_session(&d.cdp_session_id).as_deref()
                                                == Some(target)
                                        })
                                        .map(|d| d.id.clone())
                                        .collect()
                                };
                                for id in doomed {
                                    session.retire(&id, ClosedBy::Remote).await;
                                }
                            }
                        }
                    }
                    "Fetch.requestPaused" => {
                        // Bridge pauses are scoped by the synthetic
                        // pattern installed at attach; anything else
                        // that reaches this handler is continued
                        // unchanged by `handle_fetch_paused`.
                        session
                            .handle_fetch_paused(
                                settings,
                                &event.params,
                                event.session_id.as_deref(),
                            )
                            .await;
                    }
                    _ => {}
                }
            }
            Err(CdpClientError::Closed) => {
                if let Some(inner) = inner.upgrade() {
                    BrowserSession { inner }
                        .retire_all_as(ClosedBy::Remote)
                        .await;
                }
                return;
            }
            Err(CdpClientError::Lagged) => {
                // The derived queue may have missed openings or
                // closes; invalidate it per the G1a contract and
                // keep pumping. Bridge correlations derive from the
                // same event stream, so they invalidate with it.
                if let Some(inner) = inner.upgrade() {
                    let session = BrowserSession { inner };
                    session.retire_all_as(ClosedBy::Remote).await;
                    session.clear_bridge_seen().await;
                }
            }
            Err(_) => {}
        }
    }
}

/// Failure shape `{success:false,error}` (exactly; no `code` key —
/// the upstream tool returns these two keys only).
fn fail(message: impl Into<String>) -> Value {
    json!({ "success": false, "error": message.into() })
}

/// Python `repr()` for short diagnostic strings: single quotes
/// unless the text holds a single quote but no double quote, with
/// backslash/quote/control escapes in Python order.
fn py_repr(text: &str) -> String {
    if text.contains('\'') && !text.contains('"') {
        return format!("\"{text}\"");
    }
    let escaped = text
        .replace('\\', "\\\\")
        .replace('\'', "\\'")
        .replace('\n', "\\n")
        .replace('\r', "\\r")
        .replace('\t', "\\t");
    format!("'{escaped}'")
}

/// Python `repr()` of a string list (`[]`, `['d-1', 'd-2']`).
fn py_str_list(items: &[String]) -> String {
    format!(
        "[{}]",
        items
            .iter()
            .map(|s| py_repr(s))
            .collect::<Vec<_>>()
            .join(", ")
    )
}

/// Redact page-originated text with `hermes-security`, then cap it.
/// Redacting the full text first keeps a secret straddling the cut
/// masked; the cap marker is the catalogue `…` convention.
fn snapshot_text(text: &str) -> String {
    cap_chars(
        &RegexSecretScanner::new().redact_text(text),
        DIALOG_SNAPSHOT_MAX_CHARS,
    )
}

fn cap_chars(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        return text.to_owned();
    }
    let mut out: String = text.chars().take(max).collect();
    out.push('…');
    out
}

fn now_epoch() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings() -> DialogSettings {
        DialogSettings {
            policy: DialogPolicy::MustRespond,
            // Never fires inside a test; the queue is driven by hand.
            timeout: Duration::from_secs(3600),
        }
    }

    async fn admit(session: &BrowserSession, sid: &str) -> String {
        session
            .admit_dialog(
                settings(),
                AdmitDialogParams {
                    dialog_type: "confirm".to_owned(),
                    message: "sure?".to_owned(),
                    default_prompt: String::new(),
                    cdp_session_id: sid.to_owned(),
                    frame_id: Some("F1".to_owned()),
                    bridge_request_id: None,
                },
            )
            .await;
        session
            .pending_dialogs()
            .await
            .last()
            .and_then(|d| d.get("id").and_then(Value::as_str))
            .expect("admitted")
            .to_owned()
    }

    #[test]
    fn dialog_policy_parses_exact_names_and_defaults() {
        assert_eq!(
            DialogPolicy::parse("must_respond"),
            DialogPolicy::MustRespond
        );
        assert_eq!(
            DialogPolicy::parse("auto_dismiss"),
            DialogPolicy::AutoDismiss
        );
        assert_eq!(DialogPolicy::parse("auto_accept"), DialogPolicy::AutoAccept);
        assert_eq!(DialogPolicy::default(), DialogPolicy::MustRespond);
        // Absent, blank, or mistyped falls back, never fails the build.
        for raw in ["", "  ", "MUST_RESPOND", "auto", "nope"] {
            assert_eq!(
                DialogPolicy::parse(raw),
                DialogPolicy::MustRespond,
                "{raw:?}"
            );
        }
        assert_eq!(DialogPolicy::AutoDismiss.as_str(), "auto_dismiss");
    }

    #[test]
    fn dialog_repr_matches_python_quoting() {
        assert_eq!(py_repr("accept"), "'accept'");
        assert_eq!(py_repr(""), "''");
        assert_eq!(py_repr("it's"), "\"it's\"");
        assert_eq!(py_repr("a'b\"c"), "'a\\'b\"c'");
        assert_eq!(py_repr("a\\b"), "'a\\\\b'");
        assert_eq!(py_str_list(&[]), "[]");
        assert_eq!(
            py_str_list(&["d-1".to_owned(), "d-2".to_owned()]),
            "['d-1', 'd-2']"
        );
    }

    #[tokio::test]
    async fn dialog_validation_errors_are_exact() {
        let session = BrowserSession::new();
        // Bad action wins even on an empty queue (upstream order).
        let out = session.respond_to_dialog("bogus", None, None).await;
        assert_eq!(out["success"], false, "{out}");
        assert_eq!(
            out["error"], "action must be 'accept' or 'dismiss', got 'bogus'",
            "{out}"
        );
        // Empty queue, with or without an id: upstream checks
        // emptiness before the id lookup.
        let out = session.respond_to_dialog("accept", None, None).await;
        assert_eq!(out["error"], "no dialog is currently open", "{out}");
        let out = session.respond_to_dialog("accept", None, Some("d-1")).await;
        assert_eq!(out["error"], "no dialog is currently open", "{out}");
    }

    #[tokio::test]
    async fn dialog_claim_once_with_candidate_order() {
        let session = BrowserSession::new();
        admit(&session, "S1").await;
        admit(&session, "S2").await;
        // Multiple without an id: insertion-ordered candidates.
        let out = session.respond_to_dialog("dismiss", None, None).await;
        assert_eq!(
            out["error"], "2 pending dialogs; specify dialog_id. Candidates: ['d-1', 'd-2']",
            "{out}"
        );
        // Unknown id against a live queue: sorted known ids.
        let out = session
            .respond_to_dialog("dismiss", None, Some("d-9"))
            .await;
        assert_eq!(
            out["error"], "dialog_id 'd-9' not found (known: ['d-1', 'd-2'])",
            "{out}"
        );
        // Claiming pops immediately: without a started socket the
        // send fails closed, the dialog still retires as agent, and
        // a second claim sees the exact not-found message.
        let out = session.respond_to_dialog("accept", None, Some("d-1")).await;
        assert_eq!(out["success"], false, "{out}");
        assert_eq!(out["error"], CdpClientError::Closed.to_string(), "{out}");
        let pending = session.pending_dialogs().await;
        assert_eq!(pending.len(), 1, "{pending:?}");
        assert_eq!(pending[0]["id"], "d-2", "{pending:?}");
        let out = session.respond_to_dialog("accept", None, Some("d-1")).await;
        assert_eq!(
            out["error"], "dialog_id 'd-1' not found (known: ['d-2'])",
            "{out}"
        );
        let recent = session.recent_dialogs().await;
        assert_eq!(recent.len(), 1, "{recent:?}");
        assert_eq!(recent[0]["id"], "d-1", "{recent:?}");
        assert_eq!(recent[0]["closed_by"], "agent", "{recent:?}");
    }

    #[tokio::test]
    async fn dialog_snapshot_redacts_and_caps() {
        let session = BrowserSession::new();
        // A token-shaped secret must not survive into the snapshot.
        session
            .admit_dialog(
                settings(),
                AdmitDialogParams {
                    dialog_type: "alert".to_owned(),
                    message: "key ghp_abcdefghij123456 leaked".to_owned(),
                    default_prompt: "x".repeat(3000),
                    cdp_session_id: "S1".to_owned(),
                    frame_id: None,
                    bridge_request_id: None,
                },
            )
            .await;
        let pending = session.pending_dialogs().await;
        assert_eq!(pending.len(), 1, "{pending:?}");
        let message = pending[0]["message"].as_str().expect("message");
        assert!(!message.contains("ghp_abcdefghij123456"), "{message}");
        assert!(message.contains("key"), "{message}");
        assert!(message.contains("leaked"), "{message}");
        // The 3000-char prompt caps at 2000 plus the marker, and the
        // private session id never appears in the snapshot.
        let prompt = pending[0]["default_prompt"].as_str().expect("prompt");
        assert_eq!(
            prompt.chars().count(),
            DIALOG_SNAPSHOT_MAX_CHARS + 1,
            "{prompt}"
        );
        assert!(prompt.ends_with('…'), "{prompt}");
        assert!(pending[0].get("cdp_session_id").is_none(), "{pending:?}");
        assert!(
            pending[0]
                .get("opened_at")
                .and_then(Value::as_f64)
                .is_some(),
            "{pending:?}"
        );
    }

    #[tokio::test]
    async fn dialog_recent_ring_caps_at_twenty() {
        let session = BrowserSession::new();
        for _ in 0..25 {
            let id = admit(&session, "S1").await;
            session.retire(&id, ClosedBy::Remote).await;
        }
        let recent = session.recent_dialogs().await;
        assert_eq!(recent.len(), RECENT_DIALOGS_MAX, "{recent:?}");
        assert_eq!(recent[0]["id"], "d-6", "{recent:?}");
        assert_eq!(recent[19]["id"], "d-25", "{recent:?}");
    }

    #[tokio::test]
    async fn dialog_close_retires_queue_as_remote() {
        let session = BrowserSession::new();
        admit(&session, "S1").await;
        session.close().await;
        assert!(session.pending_dialogs().await.is_empty());
        let recent = session.recent_dialogs().await;
        assert_eq!(recent.len(), 1, "{recent:?}");
        assert_eq!(recent[0]["closed_by"], "remote", "{recent:?}");
    }
}
