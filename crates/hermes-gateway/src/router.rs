//! Router: admission → session resolution → handler dispatch.
//!
//! Session mapping is CAS-style over the `hermes-contracts`
//! [`SessionPort`] trait (never a database file): the router derives a
//! deterministic [`SessionId`] from the `(platform, chat_id)` session
//! key and claims it in an in-memory map with compare-and-set
//! semantics — the first resolver wins, concurrent resolvers observe
//! the same id — then persists via `ensure_session`. Because the id is
//! derived, a restart re-derives the same mapping without a lookup
//! trait verb; Python's reset/rotation policies (new id per reset) are
//! a later package (see crate docs).

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use hermes_contracts::{ContractsError, EnsureSessionRequest, SessionId, SessionPort};
use sha2::{Digest, Sha256};

use crate::adapter::{InboundMessage, OutboundMessage, ReceiptId};
use crate::admission::{AdmissionConfig, AdmissionDecision, DenyReason, admit};
use crate::ledger::{SendLedger, SendLedgerError, send_ledgered};
use crate::registry::{AdapterRegistry, RegistryError};
use crate::webhook::hex_encode;

/// Session key for one `(platform, chat_id)` conversation.
///
/// Python's `build_session_key` also encodes chat type, thread, and
/// per-user group isolation; the frozen [`InboundMessage`] carries none
/// of those, so this subset keys strictly by platform + chat. Adapters
/// needing finer keys must reintroduce them with the fields.
pub fn session_key_for(platform: &str, chat_id: &str) -> String {
    format!("{platform}:{chat_id}")
}

/// Deterministic session id for a session key: `gw-<first 16 bytes of
/// sha256(key), hex>`. Stable across restarts and processes.
pub fn deterministic_session_id(session_key: &str) -> SessionId {
    let digest = Sha256::digest(session_key.as_bytes());
    SessionId::new(format!("gw-{}", hex_encode(&digest[..16])))
}

/// Handler for admitted inbound messages (the `_handle_message_with_agent`
/// seam). Returns an optional reply text the caller delivers via the
/// ledger; `Ok(None)` means "handled, nothing to send" (Python's
/// empty/None reply path).
#[async_trait]
pub trait MessageHandler: Send + Sync {
    /// Handle one admitted message bound to `session_id`.
    async fn handle(
        &self,
        msg: &InboundMessage,
        session_id: &SessionId,
    ) -> Result<Option<String>, RouterError>;
}

/// Router failure.
#[derive(Debug, thiserror::Error)]
pub enum RouterError {
    /// Blank platform or chat id on the inbound message.
    #[error("invalid inbound message: {0}")]
    InvalidMessage(String),
    /// Admission ladder denied the sender.
    #[error("admission denied for platform '{platform}': {reason}")]
    Denied {
        /// Platform of the denied message.
        platform: String,
        /// Why the ladder denied it.
        reason: DenyReason,
    },
    /// No handler registered for this `(platform, chat_id)` or platform.
    #[error("no handler for platform '{platform}' chat '{chat_id}'")]
    NoHandler {
        /// Platform of the unrouted message.
        platform: String,
        /// Chat of the unrouted message.
        chat_id: String,
    },
    /// Session persistence through [`SessionPort`] failed; the turn
    /// does not proceed (persist-before-execute).
    #[error(transparent)]
    Session(#[from] ContractsError),
    /// A handler returned its own failure.
    #[error("handler error: {0}")]
    Handler(String),
}

/// Outcome of a successful [`Router::dispatch`].
#[derive(Debug, Clone, PartialEq)]
pub struct DispatchOutcome {
    /// Session key the message routed under.
    pub session_key: String,
    /// Durable session the message bound to.
    pub session_id: SessionId,
    /// Reply text from the handler, when it produced one.
    pub reply: Option<String>,
}

/// Result of [`Router::resolve_session`].
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedSession {
    /// Session key resolved.
    pub session_key: String,
    /// Session id claimed for the key.
    pub session_id: SessionId,
}

type ChatKey = (String, String);

/// Admission + session + handler router over an [`AdapterRegistry`].
pub struct Router {
    registry: AdapterRegistry,
    sessions: Arc<dyn SessionPort>,
    admission: AdmissionConfig,
    chat_handlers: HashMap<ChatKey, Arc<dyn MessageHandler>>,
    platform_handlers: HashMap<String, Arc<dyn MessageHandler>>,
    /// CAS claim map: session_key → claimed SessionId. First insert wins.
    claims: Mutex<HashMap<String, SessionId>>,
}

impl Router {
    /// Router with an empty registry, persisting sessions through
    /// `sessions` and gating with `admission`.
    pub fn new(sessions: Arc<dyn SessionPort>, admission: AdmissionConfig) -> Self {
        Self {
            registry: AdapterRegistry::new(),
            sessions,
            admission,
            chat_handlers: HashMap::new(),
            platform_handlers: HashMap::new(),
            claims: Mutex::new(HashMap::new()),
        }
    }

    /// Register an outbound adapter (duplicate platform rejected).
    pub fn register_adapter(
        &mut self,
        adapter: Box<dyn crate::adapter::PlatformAdapter>,
    ) -> Result<(), RegistryError> {
        self.registry.register(adapter)
    }

    /// The adapter registry (outbound sends, status).
    pub fn registry(&self) -> &AdapterRegistry {
        &self.registry
    }

    /// Handler for exactly one `(platform, chat_id)`; beats the
    /// platform default.
    pub fn register_handler(
        &mut self,
        platform: impl Into<String>,
        chat_id: impl Into<String>,
        handler: Arc<dyn MessageHandler>,
    ) {
        self.chat_handlers
            .insert((platform.into(), chat_id.into()), handler);
    }

    /// Default handler for a platform (any chat without an exact one).
    pub fn register_platform_handler(
        &mut self,
        platform: impl Into<String>,
        handler: Arc<dyn MessageHandler>,
    ) {
        self.platform_handlers.insert(platform.into(), handler);
    }

    /// Claim-then-ensure the session for `msg`'s `(platform, chat_id)`.
    ///
    /// Admission is *not* checked here (callers that only resolve a
    /// session still get CAS + persistence); [`Self::dispatch`] checks
    /// admission first.
    pub async fn resolve_session(
        &self,
        msg: &InboundMessage,
    ) -> Result<ResolvedSession, RouterError> {
        validate_inbound(msg)?;
        let session_key = session_key_for(&msg.platform, &msg.chat_id);
        let session_id = self.claim_session_id(&session_key);
        self.sessions
            .ensure_session(EnsureSessionRequest {
                session_id: session_id.clone(),
                source: "gateway".to_owned(),
                parent_session_id: None,
                model: None,
                user_id: Some(msg.user_id.clone()),
                session_key: Some(session_key.clone()),
            })
            .await?;
        Ok(ResolvedSession {
            session_key,
            session_id,
        })
    }

    /// CAS claim: returns the existing id for `session_key` or installs
    /// the deterministic derivation. Exactly one concurrent caller
    /// installs; the rest observe the winner.
    fn claim_session_id(&self, session_key: &str) -> SessionId {
        let mut claims = self.claims.lock().expect("lock");
        if let Some(existing) = claims.get(session_key) {
            return existing.clone();
        }
        let fresh = deterministic_session_id(session_key);
        claims.insert(session_key.to_owned(), fresh.clone());
        fresh
    }

    /// Full path: validate → admit → resolve session → dispatch to the
    /// exact-chat handler, else the platform handler, else
    /// [`RouterError::NoHandler`]. Session persistence completes before
    /// the handler runs.
    pub async fn dispatch(&self, msg: &InboundMessage) -> Result<DispatchOutcome, RouterError> {
        validate_inbound(msg)?;
        if let AdmissionDecision::Denied(reason) =
            admit(&self.admission, &msg.platform, &msg.user_id, &msg.chat_id)
        {
            return Err(RouterError::Denied {
                platform: msg.platform.clone(),
                reason,
            });
        }
        let resolved = self.resolve_session(msg).await?;
        let handler = self
            .chat_handlers
            .get(&(msg.platform.clone(), msg.chat_id.clone()))
            .or_else(|| self.platform_handlers.get(&msg.platform));
        let Some(handler) = handler else {
            return Err(RouterError::NoHandler {
                platform: msg.platform.clone(),
                chat_id: msg.chat_id.clone(),
            });
        };
        let reply = handler.handle(msg, &resolved.session_id).await?;
        Ok(DispatchOutcome {
            session_key: resolved.session_key,
            session_id: resolved.session_id,
            reply,
        })
    }

    /// Ledger-before-send through the registered adapter for `platform`.
    pub async fn send(
        &self,
        ledger: &dyn SendLedger,
        platform: &str,
        msg: &OutboundMessage,
    ) -> Result<ReceiptId, SendLedgerError> {
        send_ledgered(&self.registry, ledger, platform, msg).await
    }
}

fn validate_inbound(msg: &InboundMessage) -> Result<(), RouterError> {
    if msg.platform.trim().is_empty() {
        return Err(RouterError::InvalidMessage(
            "platform must not be empty".to_owned(),
        ));
    }
    if msg.chat_id.trim().is_empty() {
        return Err(RouterError::InvalidMessage(
            "chat_id must not be empty".to_owned(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adapter::{AdapterError, OutboundMessage, PlatformAdapter};
    use hermes_contracts::{AppendMessagesRequest, ContractsResult, MessageRecord, SessionRecord};
    use std::collections::HashMap as StdMap;

    /// In-memory SessionPort fake recording ensures; can be told to fail.
    #[derive(Default)]
    struct FakeSessionPort {
        sessions: Mutex<StdMap<String, SessionRecord>>,
        ensures: Mutex<Vec<String>>,
        fail_ensure: bool,
    }

    #[async_trait]
    impl SessionPort for FakeSessionPort {
        async fn ensure_session(
            &self,
            request: EnsureSessionRequest,
        ) -> ContractsResult<SessionRecord> {
            if self.fail_ensure {
                return Err(ContractsError::Backend("store down".to_owned()));
            }
            self.ensures
                .lock()
                .expect("lock")
                .push(request.session_id.to_string());
            let mut sessions = self.sessions.lock().expect("lock");
            let record = sessions
                .entry(request.session_id.to_string())
                .or_insert_with(|| SessionRecord {
                    session_id: request.session_id.clone(),
                    source: request.source.clone(),
                    parent_session_id: request.parent_session_id.clone(),
                    created: true,
                })
                .clone();
            Ok(record)
        }
        async fn append_messages(&self, _request: AppendMessagesRequest) -> ContractsResult<usize> {
            Ok(0)
        }
        async fn load_messages(
            &self,
            _session_id: &SessionId,
        ) -> ContractsResult<Vec<MessageRecord>> {
            Ok(Vec::new())
        }
    }

    struct EchoHandler;

    #[async_trait]
    impl MessageHandler for EchoHandler {
        async fn handle(
            &self,
            msg: &InboundMessage,
            _session_id: &SessionId,
        ) -> Result<Option<String>, RouterError> {
            Ok(Some(format!("echo:{}", msg.text)))
        }
    }

    struct FailingHandler;

    #[async_trait]
    impl MessageHandler for FailingHandler {
        async fn handle(
            &self,
            _msg: &InboundMessage,
            _session_id: &SessionId,
        ) -> Result<Option<String>, RouterError> {
            Err(RouterError::Handler("boom".to_owned()))
        }
    }

    fn inbound(platform: &str, chat_id: &str, user_id: &str) -> InboundMessage {
        InboundMessage {
            platform: platform.to_owned(),
            chat_id: chat_id.to_owned(),
            user_id: user_id.to_owned(),
            text: "hi".to_owned(),
            message_id: Some("m1".to_owned()),
            timestamp: 1.0,
        }
    }

    fn router_with_fake() -> (Router, Arc<FakeSessionPort>) {
        let fake = Arc::new(FakeSessionPort::default());
        let sessions: Arc<dyn SessionPort> = fake.clone();
        (Router::new(sessions, AdmissionConfig::allow_all()), fake)
    }

    #[test]
    fn session_key_and_id_derivation_are_deterministic() {
        assert_eq!(session_key_for("telegram", "c1"), "telegram:c1");
        let a = deterministic_session_id("telegram:c1");
        let b = deterministic_session_id("telegram:c1");
        let c = deterministic_session_id("telegram:c2");
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert!(a.as_str().starts_with("gw-"));
        assert_eq!(a.as_str().len(), 35); // "gw-" + 32 hex chars
    }

    #[tokio::test]
    async fn dispatch_admits_resolves_and_replies() {
        let (mut router, fake) = router_with_fake();
        router.register_platform_handler("telegram", Arc::new(EchoHandler));

        let outcome = router
            .dispatch(&inbound("telegram", "c1", "alice"))
            .await
            .expect("dispatch ok");
        assert_eq!(outcome.session_key, "telegram:c1");
        assert_eq!(outcome.session_id, deterministic_session_id("telegram:c1"));
        assert_eq!(outcome.reply.as_deref(), Some("echo:hi"));
        assert_eq!(fake.ensures.lock().expect("lock").len(), 1);

        // Same chat resolves to the same session (claimed mapping).
        let again = router
            .dispatch(&inbound("telegram", "c1", "alice"))
            .await
            .expect("dispatch ok");
        assert_eq!(again.session_id, outcome.session_id);
    }

    #[tokio::test]
    async fn exact_chat_handler_beats_platform_default() {
        struct ChatHandler;
        #[async_trait::async_trait]
        impl MessageHandler for ChatHandler {
            async fn handle(
                &self,
                _msg: &InboundMessage,
                _session_id: &SessionId,
            ) -> Result<Option<String>, RouterError> {
                Ok(Some("chat-specific".to_owned()))
            }
        }
        let (mut router, _fake) = router_with_fake();
        router.register_platform_handler("telegram", Arc::new(EchoHandler));
        router.register_handler("telegram", "vip", Arc::new(ChatHandler));

        let vip = router
            .dispatch(&inbound("telegram", "vip", "alice"))
            .await
            .expect("dispatch ok");
        assert_eq!(vip.reply.as_deref(), Some("chat-specific"));
        let other = router
            .dispatch(&inbound("telegram", "c9", "alice"))
            .await
            .expect("dispatch ok");
        assert_eq!(other.reply.as_deref(), Some("echo:hi"));
    }

    #[tokio::test]
    async fn denied_sender_never_reaches_handler_or_store() {
        let fake = Arc::new(FakeSessionPort::default());
        let sessions: Arc<dyn SessionPort> = fake.clone();
        let mut router = Router::new(sessions, AdmissionConfig::deny_all());
        router.register_platform_handler("telegram", Arc::new(EchoHandler));

        let err = router
            .dispatch(&inbound("telegram", "c1", "mallory"))
            .await
            .expect_err("must deny");
        assert!(matches!(
            err,
            RouterError::Denied {
                reason: DenyReason::NotAllowlisted,
                ..
            }
        ));
        assert!(fake.ensures.lock().expect("lock").is_empty());
    }

    #[tokio::test]
    async fn missing_handler_is_typed_error_after_session_resolve() {
        let (router, _fake) = router_with_fake();
        let err = router
            .dispatch(&inbound("telegram", "c1", "alice"))
            .await
            .expect_err("no handler");
        assert!(matches!(err, RouterError::NoHandler { .. }));
    }

    #[tokio::test]
    async fn blank_platform_or_chat_is_invalid_not_panic() {
        let (router, _fake) = router_with_fake();
        let err = router
            .dispatch(&inbound("", "c1", "alice"))
            .await
            .expect_err("blank platform");
        assert!(matches!(err, RouterError::InvalidMessage(_)));
        let err = router
            .dispatch(&inbound("telegram", "  ", "alice"))
            .await
            .expect_err("blank chat");
        assert!(matches!(err, RouterError::InvalidMessage(_)));
    }

    #[tokio::test]
    async fn session_store_failure_aborts_before_handler() {
        let fake = Arc::new(FakeSessionPort {
            fail_ensure: true,
            ..FakeSessionPort::default()
        });
        let sessions: Arc<dyn SessionPort> = fake.clone();
        let mut router = Router::new(sessions, AdmissionConfig::allow_all());
        router.register_platform_handler("telegram", Arc::new(EchoHandler));

        let err = router
            .dispatch(&inbound("telegram", "c1", "alice"))
            .await
            .expect_err("store failure must abort");
        assert!(matches!(err, RouterError::Session(_)), "got {err:?}");
    }

    #[tokio::test]
    async fn handler_failure_propagates() {
        let (mut router, _fake) = router_with_fake();
        router.register_platform_handler("telegram", Arc::new(FailingHandler));
        let err = router
            .dispatch(&inbound("telegram", "c1", "alice"))
            .await
            .expect_err("handler fails");
        assert!(matches!(err, RouterError::Handler(_)));
    }

    #[tokio::test]
    async fn concurrent_resolves_claim_one_session_per_chat() {
        let (router, _fake) = router_with_fake();
        let router = Arc::new(router);
        let mut handles = Vec::new();
        for _ in 0..16 {
            let router = Arc::clone(&router);
            handles.push(tokio::spawn(async move {
                router
                    .resolve_session(&inbound("telegram", "race", "alice"))
                    .await
                    .expect("resolve ok")
                    .session_id
            }));
        }
        let mut ids = Vec::new();
        for handle in handles {
            ids.push(handle.await.expect("join"));
        }
        assert!(
            ids.iter().all(|id| *id == ids[0]),
            "all racers must observe the one claimed id: {ids:?}"
        );
        assert_eq!(ids[0], deterministic_session_id("telegram:race"));
    }

    #[tokio::test]
    async fn router_send_uses_ledger_before_adapter() {
        struct FakeAdapter;
        #[async_trait]
        impl PlatformAdapter for FakeAdapter {
            fn platform(&self) -> &str {
                "telegram"
            }
            async fn send(&self, _msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
                Ok("r-1".to_owned())
            }
            async fn next_inbound(&self) -> Option<InboundMessage> {
                None
            }
        }
        let (mut router, _fake) = router_with_fake();
        router
            .register_adapter(Box::new(FakeAdapter))
            .expect("register");
        let ledger = crate::ledger::InMemoryLedger::new();
        let receipt = router
            .send(
                &ledger,
                "telegram",
                &OutboundMessage {
                    chat_id: "c1".to_owned(),
                    text: "out".to_owned(),
                    reply_to: None,
                },
            )
            .await
            .expect("send ok");
        assert_eq!(receipt, "r-1");
        assert_eq!(ledger.entries().await.len(), 1);
    }
}
