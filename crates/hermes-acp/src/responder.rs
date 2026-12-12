//! Turn execution behind the ACP surface: the injected responder trait,
//! its cancellation token, and the echo responder used by tests and by
//! the explicit `--echo-responder` stdio flag.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use hermes_agent::{Agent, CancellationToken, TurnObserver, TurnResult};
use hermes_contracts::{MessageRecord, SessionId};
use tokio::sync::{Notify, mpsc};

use crate::types::{PromptBlock, StopReason};

/// Shared cancellation signal for one in-flight turn.
///
/// `session/cancel` flips the flag and wakes any waiter; the server also
/// races the responder future against [`CancelToken::cancelled`], so a
/// responder that ignores the token still cannot hang the turn.
#[derive(Debug, Clone)]
pub struct CancelToken {
    flag: Arc<AtomicBool>,
    notify: Arc<Notify>,
}

impl CancelToken {
    /// A fresh, uncancelled token.
    pub fn new() -> Self {
        Self {
            flag: Arc::new(AtomicBool::new(false)),
            notify: Arc::new(Notify::new()),
        }
    }

    /// Signal cancellation. Idempotent.
    pub fn cancel(&self) {
        self.flag.store(true, Ordering::SeqCst);
        self.notify.notify_waiters();
    }

    /// Whether cancellation was requested.
    pub fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::SeqCst)
    }

    /// Resolves once cancellation is requested (immediately if it already
    /// was). Safe against lost wakeups.
    pub async fn cancelled(&self) {
        let notified = self.notify.notified();
        tokio::pin!(notified);
        // Register interest first, then re-check the flag: a cancel()
        // racing the check either sets the flag before we look, or
        // wakes the registered future.
        let _ = notified.as_mut().enable();
        if self.is_cancelled() {
            return;
        }
        notified.await;
    }
}

impl Default for CancelToken {
    fn default() -> Self {
        Self::new()
    }
}

/// Channel the server gives a responder to stream text deltas on. Each
/// item becomes one `agent_message_chunk` `session/update` notification.
pub type DeltaSender = mpsc::Sender<String>;

/// One prompt turn handed to a responder.
#[derive(Debug, Clone)]
pub struct RespondRequest {
    /// ACP session id (also the mapped hermes session id in gateway mode).
    pub session_id: String,
    /// Session working directory captured at
    /// `session/new` / `session/load` / `session/resume` (`"."` when
    /// the client sent none). The production factory binds the
    /// turn's tools to this directory instead of the launcher's.
    pub cwd: String,
    /// Prompt content blocks, in order.
    pub prompt: Vec<PromptBlock>,
    /// Cancellation signal for this turn.
    pub cancel: CancelToken,
}

impl RespondRequest {
    /// Concatenated text of all text blocks.
    pub fn prompt_text(&self) -> String {
        let mut out = String::new();
        for block in &self.prompt {
            if block.kind == "text" {
                out.push_str(&block.text);
            }
        }
        out
    }
}

/// Failure reported by a responder (maps to JSON-RPC `-32603`).
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[error("responder error: {0}")]
pub struct ResponderError(pub String);

/// Runs prompt turns and streams text deltas.
///
/// Implementations must stop promptly when `request.cancel` fires: the
/// server races the returned future against cancellation and drops the
/// delta receiver, so a well-behaved responder observes either the token
/// or a failed send and returns [`StopReason::Cancelled`].
#[async_trait]
pub trait AcpResponder: Send + Sync {
    /// Stream one turn's deltas into `deltas`; resolve with the stop
    /// reason when the turn ends.
    async fn respond(
        &self,
        request: RespondRequest,
        deltas: DeltaSender,
    ) -> Result<StopReason, ResponderError>;

    /// Whether this responder can load a stored session's history
    /// (`session/load` + `session/resume`); advertised in
    /// `initialize` only when true. Default: no.
    fn supports_load(&self) -> bool {
        false
    }

    /// Stored history for `session_id`, in transcript order:
    /// `Ok(Some(records))` when a non-empty history exists,
    /// `Ok(None)` when the session is unknown or has no stored
    /// messages, and `Err(detail)` when the store itself failed.
    /// The server maps those honestly: unknown is "session not
    /// found" for `session/load` (fresh session for resume,
    /// upstream semantics), while a store failure is an internal
    /// error and never a synthesized empty session.
    async fn load_history(&self, _session_id: &str) -> Result<Option<Vec<MessageRecord>>, String> {
        Ok(None)
    }
}

/// Echo responder: streams `echo: <prompt>` back word by word.
///
/// Exists for tests and for smoke-testing the stdio surface with the
/// explicit `--echo-responder` flag. It is *not* a model-backed agent.
#[derive(Debug, Clone)]
pub struct EchoResponder {
    /// Pause between word deltas (tests use this to cancel mid-stream).
    pub chunk_delay: Duration,
}

impl EchoResponder {
    /// Echo with no artificial delay.
    pub fn new() -> Self {
        Self {
            chunk_delay: Duration::ZERO,
        }
    }

    /// Echo with a per-word delay.
    pub fn with_delay(chunk_delay: Duration) -> Self {
        Self { chunk_delay }
    }
}

impl Default for EchoResponder {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl AcpResponder for EchoResponder {
    async fn respond(
        &self,
        request: RespondRequest,
        deltas: DeltaSender,
    ) -> Result<StopReason, ResponderError> {
        let text = request.prompt_text();
        let mut first = true;
        for word in text.split_whitespace() {
            if request.cancel.is_cancelled() {
                return Ok(StopReason::Cancelled);
            }
            let piece = if first {
                first = false;
                format!("echo: {word}")
            } else {
                format!(" {word}")
            };
            if deltas.send(piece).await.is_err() {
                return Ok(StopReason::Cancelled);
            }
            if !self.chunk_delay.is_zero() {
                tokio::time::sleep(self.chunk_delay).await;
            }
        }
        if request.cancel.is_cancelled() {
            return Ok(StopReason::Cancelled);
        }
        Ok(StopReason::EndTurn)
    }
}

/// Builds one real [`Agent`] per ACP turn (the CLI wires this to
/// its chat transport / tool registry / own-profile store; tests
/// wire scripted transports). The responder owns no transport,
/// store, or registry itself — every turn goes through
/// `hermes_agent::Agent::run_conversation`, which persists the user
/// message before the first model call and runs the full
/// budget/classifier/tool loop.
#[async_trait]
pub trait AgentFactory: Send + Sync {
    /// Agent for one turn in `session_id`, already carrying
    /// `cancel` (fired by the ACP cancel watcher) and `observer`
    /// (streaming text deltas back). `cwd` is the session working
    /// directory from `session/new` / `session/load` /
    /// `session/resume`; the factory must bind the turn's tools to
    /// it (never silently fall back to the launcher's directory).
    /// Errors are surfaced to the client as a `refusal` turn
    /// carrying a short error detail — never a fake reply.
    async fn build_agent(
        &self,
        session_id: &str,
        cwd: &str,
        cancel: CancellationToken,
        observer: Arc<dyn TurnObserver>,
    ) -> Result<Agent, String>;

    /// Stored transcript for `session_id` (for
    /// `session/load` / `session/resume` replay).
    async fn load_messages(&self, session_id: &str) -> Result<Vec<MessageRecord>, String>;
}

/// [`TurnObserver`] forwarding text fragments into an unbounded
/// channel the responder drains onto the bounded ACP delta
/// channel. Tool-call observations are deliberately not forwarded:
/// this ACP subset streams assistant text only (documented in the
/// crate docs); tool work still runs and persists through the
/// agent loop exactly as in chat.
struct ChannelObserver {
    tx: mpsc::UnboundedSender<String>,
    forwarded_bytes: Arc<AtomicUsize>,
}

impl TurnObserver for ChannelObserver {
    fn on_text_delta(&self, fragment: &str) {
        if fragment.is_empty() {
            return;
        }
        self.forwarded_bytes
            .fetch_add(fragment.len(), Ordering::SeqCst);
        let _ = self.tx.send(fragment.to_owned());
    }

    fn on_tool_call_start(&self, _name: &str) {}

    fn on_tool_call_args(&self, _name: &str, _fragment: &str) {}

    fn on_tool_result(&self, _name: &str, _is_error: bool, _preview: &str) {}
}

/// Short failure detail for a refusal payload: the first line of
/// `raw`, capped at 200 chars. Callers prefix the failure kind
/// (`auth_failed: HTTP 401 …`); implementations must not embed
/// secret values in the strings they pass here — the cap bounds
/// length, it is not a redactor.
pub(crate) fn short_error_detail(raw: &str) -> String {
    const MAX_CHARS: usize = 200;
    let first = raw.lines().next().unwrap_or("").trim();
    if first.chars().count() <= MAX_CHARS {
        first.to_string()
    } else {
        let mut out: String = first.chars().take(MAX_CHARS - 3).collect();
        out.push_str("...");
        out
    }
}

/// `kind: detail` refusal text, capped via [`short_error_detail`].
fn refusal_detail(kind: &str, raw: &str) -> String {
    let detail = short_error_detail(raw);
    if detail.is_empty() {
        short_error_detail(kind)
    } else {
        short_error_detail(&format!("{kind}: {detail}"))
    }
}

/// Map a finished agent turn onto an ACP stop reason.
fn stop_reason_for(result: &TurnResult) -> StopReason {
    if result.interrupted {
        return StopReason::Cancelled;
    }
    if result.completed {
        return StopReason::EndTurn;
    }
    match result.turn_exit_reason.as_str() {
        hermes_agent::REASON_CONTENT_POLICY => StopReason::Refusal,
        hermes_agent::REASON_BUDGET_EXHAUSTED => StopReason::MaxTurnRequests,
        hermes_agent::REASON_TRUNCATED => StopReason::MaxTokens,
        // ACP has no error stop reason; every other failure (auth,
        // billing, retries exhausted, persistence, …) ends the
        // turn as a refusal. The responder returns the failure
        // kind + short detail as a `ResponderError` so the server
        // attaches it to the refusal payload even when text
        // already streamed this turn.
        _ => StopReason::Refusal,
    }
}

/// Real model-backed responder: one `hermes_agent::Agent` turn per
/// ACP prompt, built by the injected [`AgentFactory`]. Text
/// fragments stream to the client through a [`TurnObserver`]; the
/// ACP cancel token is bridged onto the agent's
/// [`CancellationToken`] so `session/cancel` interrupts the turn
/// at its next boundary (the server also races the future).
pub struct AgentResponder {
    factory: Arc<dyn AgentFactory>,
}

impl AgentResponder {
    /// Responder over a per-turn agent factory.
    pub fn new(factory: Arc<dyn AgentFactory>) -> Self {
        Self { factory }
    }
}

#[async_trait]
impl AcpResponder for AgentResponder {
    fn supports_load(&self) -> bool {
        true
    }

    async fn load_history(&self, session_id: &str) -> Result<Option<Vec<MessageRecord>>, String> {
        match self.factory.load_messages(session_id).await {
            Ok(records) if !records.is_empty() => Ok(Some(records)),
            Ok(_) => Ok(None),
            Err(e) => Err(e),
        }
    }

    async fn respond(
        &self,
        request: RespondRequest,
        deltas: DeltaSender,
    ) -> Result<StopReason, ResponderError> {
        let prompt_text = request.prompt_text();
        let (obs_tx, mut obs_rx) = mpsc::unbounded_channel::<String>();
        let forwarded = Arc::new(AtomicUsize::new(0));
        let observer: Arc<dyn TurnObserver> = Arc::new(ChannelObserver {
            tx: obs_tx,
            forwarded_bytes: Arc::clone(&forwarded),
        });
        let cancel = CancellationToken::new();
        let agent = match self
            .factory
            .build_agent(&request.session_id, &request.cwd, cancel.clone(), observer)
            .await
        {
            Ok(agent) => agent,
            Err(error) => {
                // Surface the honest failure (missing key, paused,
                // …) as the turn's text and as the refusal detail;
                // never a fabricated reply.
                let detail = refusal_detail("agent_build_failed", &error);
                if deltas.send(short_error_detail(&error)).await.is_err() {
                    return Ok(StopReason::Cancelled);
                }
                return Err(ResponderError(detail));
            }
        };

        // ACP cancel -> agent-interrupt bridge.
        let acp_cancel = request.cancel.clone();
        let watcher = tokio::spawn(async move {
            acp_cancel.cancelled().await;
            cancel.cancel();
        });

        // Observer fragments -> bounded ACP delta channel.
        let forward_deltas = deltas.clone();
        let forwarder = tokio::spawn(async move {
            while let Some(fragment) = obs_rx.recv().await {
                if forward_deltas.send(fragment).await.is_err() {
                    break;
                }
            }
        });

        let session_id = SessionId::new(request.session_id.clone());
        let outcome = agent.run_conversation(&session_id, &prompt_text).await;
        watcher.abort();
        // Drop the agent (and its observer) so the fragment channel
        // closes; give the forwarder a bounded moment to drain,
        // then abort rather than hang the turn on a wedged drain.
        drop(agent);
        let _ = tokio::time::timeout(Duration::from_secs(2), forwarder).await;

        match outcome {
            Ok(result) => {
                let stop = stop_reason_for(&result);
                if stop == StopReason::Refusal {
                    // Provider/infrastructure/content-policy failure:
                    // carry kind + short detail on the refusal even
                    // when text already streamed (previously the
                    // detail was lost in exactly that case). When
                    // nothing streamed, also surface the short
                    // detail as the turn's text.
                    let raw = result.final_response.as_deref().unwrap_or("");
                    if forwarded.load(Ordering::SeqCst) == 0
                        && !raw.is_empty()
                        && deltas.send(short_error_detail(raw)).await.is_err()
                    {
                        return Ok(StopReason::Cancelled);
                    }
                    return Err(ResponderError(refusal_detail(
                        &result.turn_exit_reason,
                        raw,
                    )));
                }
                // Burst paths that never reached the observer (none
                // in the agent loop today, but keep the contract):
                // stream the final text once instead of losing it.
                if forwarded.load(Ordering::SeqCst) == 0
                    && stop != StopReason::Cancelled
                    && let Some(text) = result.final_response.as_deref().filter(|t| !t.is_empty())
                    && deltas.send(text.to_owned()).await.is_err()
                {
                    return Ok(StopReason::Cancelled);
                }
                Ok(stop)
            }
            Err(error) => {
                let detail = refusal_detail("transport_failed", &error.to_string());
                if forwarded.load(Ordering::SeqCst) == 0
                    && deltas
                        .send(short_error_detail(&error.to_string()))
                        .await
                        .is_err()
                {
                    return Ok(StopReason::Cancelled);
                }
                Err(ResponderError(detail))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn cancel_token_wakes_waiters() {
        let token = CancelToken::new();
        let clone = token.clone();
        let waiter = tokio::spawn(async move {
            clone.cancelled().await;
            clone.is_cancelled()
        });
        token.cancel();
        assert!(waiter.await.unwrap());
    }

    #[tokio::test]
    async fn cancel_token_already_cancelled_resolves_immediately() {
        let token = CancelToken::new();
        token.cancel();
        tokio::time::timeout(Duration::from_millis(50), token.cancelled())
            .await
            .unwrap();
    }

    #[test]
    fn short_error_detail_caps_at_200_chars_first_line() {
        let long = format!("{}\nsecond line must not leak", "x".repeat(300));
        let short = short_error_detail(&long);
        assert_eq!(short.chars().count(), 200);
        assert!(short.ends_with("..."), "{short}");
        assert_eq!(
            short_error_detail("  HTTP 401 unauthorized  \nignored"),
            "HTTP 401 unauthorized"
        );
        assert_eq!(refusal_detail("auth_failed", ""), "auth_failed");
    }

    #[tokio::test]
    async fn echo_streams_words_then_end_turn() {
        let (tx, mut rx) = mpsc::channel(8);
        let req = RespondRequest {
            session_id: "s1".into(),
            cwd: ".".into(),
            prompt: vec![PromptBlock {
                kind: "text".into(),
                text: "hello brave world".into(),
            }],
            cancel: CancelToken::new(),
        };
        let stop = EchoResponder::new().respond(req, tx).await.unwrap();
        assert_eq!(stop, StopReason::EndTurn);
        let mut got = String::new();
        while let Ok(piece) = rx.try_recv() {
            got.push_str(&piece);
        }
        assert!(got.contains("hello"), "echo pieces: {got:?}");
        assert!(got.contains("world"), "echo pieces: {got:?}");
    }
}
