//! Router against the real `hermes-store` [`SessionPort`] impl, in a
//! throwaway temp-dir profile DB owned by the store crate (the gateway
//! itself never opens a database file — hard constraint 1).

use std::sync::Arc;

use async_trait::async_trait;
use hermes_contracts::{EnsureSessionRequest, SessionPort};
use hermes_gateway::InboundMessage;
use hermes_gateway::admission::AdmissionConfig;
use hermes_gateway::router::{MessageHandler, Router, RouterError, deterministic_session_id};
use hermes_store::StoreHolder;

struct EchoHandler;

#[async_trait]
impl MessageHandler for EchoHandler {
    async fn handle(
        &self,
        msg: &InboundMessage,
        _session_id: &hermes_contracts::SessionId,
    ) -> Result<Option<String>, RouterError> {
        Ok(Some(format!("echo:{}", msg.text)))
    }
}

fn inbound(chat_id: &str) -> InboundMessage {
    InboundMessage {
        platform: "telegram".to_owned(),
        chat_id: chat_id.to_owned(),
        user_id: "alice".to_owned(),
        text: "persist me".to_owned(),
        message_id: Some("m1".to_owned()),
        timestamp: 1.0,
    }
}

#[tokio::test]
async fn router_persists_gateway_sessions_through_store_trait() {
    let dir = tempfile::TempDir::new().expect("tempdir");
    let db_path = dir.path().join("state.db");
    let holder = Arc::new(StoreHolder::open_own_db(&db_path).expect("open store-owned temp db"));
    let sessions: Arc<dyn SessionPort> = holder.clone();

    let mut router = Router::new(sessions.clone(), AdmissionConfig::allow_all());
    router.register_platform_handler("telegram", Arc::new(EchoHandler));

    let outcome = router.dispatch(&inbound("c1")).await.expect("dispatch ok");
    assert_eq!(outcome.session_id, deterministic_session_id("telegram:c1"));
    assert_eq!(outcome.reply.as_deref(), Some("echo:persist me"));

    // The session row really landed in the store-owned DB: a second
    // ensure for the same id reports created=false, and the transcript
    // loads (empty — the router ensures, the agent appends).
    let again = sessions
        .ensure_session(EnsureSessionRequest {
            session_id: outcome.session_id.clone(),
            source: "gateway".to_owned(),
            parent_session_id: None,
            model: None,
            user_id: Some("alice".to_owned()),
            session_key: Some("telegram:c1".to_owned()),
        })
        .await
        .expect("ensure again");
    assert!(!again.created, "session must already exist (created=false)");

    let messages = sessions
        .load_messages(&outcome.session_id)
        .await
        .expect("load messages");
    assert!(messages.is_empty());

    // A different chat is a different persisted session.
    let other = router.dispatch(&inbound("c2")).await.expect("dispatch ok");
    assert_ne!(other.session_id, outcome.session_id);
}
