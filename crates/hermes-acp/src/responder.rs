//! Turn execution behind the ACP surface: the injected responder trait,
//! its cancellation token, and the echo responder used by tests and by
//! the explicit `--echo-responder` stdio flag.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use async_trait::async_trait;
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

    #[tokio::test]
    async fn echo_streams_words_then_end_turn() {
        let (tx, mut rx) = mpsc::channel(8);
        let req = RespondRequest {
            session_id: "s1".into(),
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
