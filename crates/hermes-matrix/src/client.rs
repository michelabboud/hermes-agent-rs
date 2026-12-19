//! The injected Matrix client seam.
//!
//! [`MatrixAdapter`](crate::MatrixAdapter) talks only to this trait. The
//! live implementation is in the `live` module behind the `live` feature;
//! tests use a fake client. Everything the adapter
//! needs from a homeserver client for sending is one operation: deliver a
//! room text message and return its event id (the F3a receipt).

#[cfg(feature = "live")]
use crate::adapter::MatrixAdapter;
use async_trait::async_trait;
#[cfg(any(test, feature = "testing"))]
use std::sync::Mutex;
#[cfg(feature = "live")]
use std::sync::atomic::AtomicBool;

/// One room text message handed to a [`MatrixClient`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SendRequest {
    /// Validated Matrix room id (`!opaque:server`).
    pub room_id: String,
    /// Plain-text body (`m.room.message` `body`).
    pub body: String,
    /// Sanitized/escaped `formatted_body`, when the client should send one.
    pub formatted_html: Option<String>,
    /// Event id this message replies to, when applicable.
    pub reply_to_event_id: Option<String>,
    /// Mentioned user ids (for `m.mentions`), in first-seen order.
    pub mentions: Vec<String>,
}

/// Client-layer send failure. The adapter maps these onto
/// `hermes_gateway::AdapterError`; messages must never contain credentials.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum MatrixClientError {
    /// The client has not joined the target room.
    #[error("not joined to room {0}")]
    RoomNotJoined(String),
    /// The target room was not in the client's room list at all.
    #[error("unknown room {0}")]
    UnknownRoom(String),
    /// Homeserver/transport failure (already secret-redacted by the client).
    #[error("transport error: {0}")]
    Transport(String),
    /// Client is shutting down or was never connected.
    #[error("client unavailable: {0}")]
    Unavailable(String),
}

/// Sync-loop lifecycle status for clients that own a homeserver sync
/// loop (Plan 02 M2). Send-only clients report [`SyncLoopStatus::Unsupported`].
#[cfg(feature = "live")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SyncLoopStatus {
    /// This client owns no sync loop.
    #[default]
    Unsupported,
    /// Configured but the loop is not running.
    Idle,
    /// The loop is running.
    Running,
    /// The loop exited after a shutdown request.
    Stopped,
    /// The loop exited after a permanent authentication failure.
    AuthFailed,
}

/// How one cancelable sync-loop run ended (Plan 02 M2).
#[cfg(feature = "live")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SyncLoopOutcome {
    /// This client owns no sync loop (default implementation).
    Unsupported,
    /// The shutdown flag was observed; the cursor was kept.
    Shutdown,
    /// A permanent authentication or identity failure stopped the loop;
    /// retrying without fixing credentials or setup is pointless.
    AuthFailed,
}

/// Minimal sending surface the adapter depends on. Object-safe so the
/// adapter can hold the live client or a fake behind a trait object.
#[async_trait]
pub trait MatrixClient: Send + Sync {
    /// Deliver one room text message; returns the homeserver event id.
    async fn send_room_message(&self, request: &SendRequest) -> Result<String, MatrixClientError>;

    /// Deliver one room text message inside the thread rooted at
    /// `root`; returns the homeserver event id. The reply anchor is
    /// `request.reply_to_event_id` when set, otherwise `root` itself.
    /// Default: explicit [`MatrixClientError::Unavailable`] refusal —
    /// a client without thread support must say so, never silently
    /// flatten the message into the room.
    async fn send_thread_message(
        &self,
        _request: &SendRequest,
        _root: &str,
    ) -> Result<String, MatrixClientError> {
        Err(MatrixClientError::Unavailable(
            "thread message sending is not supported by this client".to_owned(),
        ))
    }

    /// Current status of this client's sync loop. Default:
    /// [`SyncLoopStatus::Unsupported`] — only sync-owning clients
    /// (the live client) implement this.
    #[cfg(feature = "live")]
    fn sync_status(&self) -> SyncLoopStatus {
        SyncLoopStatus::Unsupported
    }

    /// Run one cancelable sync session: verify the token identity, then
    /// poll `/sync` and route admitted events through `adapter` until
    /// `shutdown` is set or a permanent failure stops the loop. The
    /// `initial_since` cursor resumes a previous session; `None` starts
    /// with a full-state sync. Default: [`SyncLoopOutcome::Unsupported`] —
    /// only the live client implements this.
    #[cfg(feature = "live")]
    async fn run_sync_loop(
        &self,
        adapter: &MatrixAdapter<Self>,
        initial_since: Option<String>,
        shutdown: &AtomicBool,
    ) -> SyncLoopOutcome
    where
        Self: Sized,
    {
        let _ = (adapter, initial_since, shutdown);
        SyncLoopOutcome::Unsupported
    }
}

/// In-memory [`MatrixClient`] double for tests: records every request,
/// returns synthetic event ids, and can be told to fail. Available under
/// `cfg(test)` and the `testing` feature.
#[cfg(any(test, feature = "testing"))]
#[derive(Debug, Default)]
pub struct FakeMatrixClient {
    sent: Mutex<Vec<SendRequest>>,
    thread_sent: Mutex<Vec<(String, SendRequest)>>,
    fail_next: Mutex<Vec<MatrixClientError>>,
    counter: Mutex<u64>,
}

#[cfg(any(test, feature = "testing"))]
impl FakeMatrixClient {
    /// A fake that succeeds, minting `$fake-event-1`, `$fake-event-2`, …
    pub fn new() -> Self {
        Self::default()
    }

    /// Queue one failure to return on the next send (consumed once).
    pub fn fail_next(&self, error: MatrixClientError) {
        self.fail_next.lock().expect("fake client lock").push(error);
    }

    /// Every request received so far, in order.
    pub fn sent(&self) -> Vec<SendRequest> {
        self.sent.lock().expect("fake client lock").clone()
    }

    /// Every `(root, request)` thread send received so far, in order.
    pub fn thread_sent(&self) -> Vec<(String, SendRequest)> {
        self.thread_sent.lock().expect("fake client lock").clone()
    }

    fn take_failure(&self) -> Option<MatrixClientError> {
        let mut failures = self.fail_next.lock().expect("fake client lock");
        if failures.is_empty() {
            None
        } else {
            Some(failures.remove(0))
        }
    }

    fn mint_event_id(&self) -> String {
        let mut counter = self.counter.lock().expect("fake client lock");
        *counter += 1;
        format!("$fake-event-{}:example.invalid", *counter)
    }
}

#[cfg(any(test, feature = "testing"))]
#[async_trait]
impl MatrixClient for FakeMatrixClient {
    async fn send_room_message(&self, request: &SendRequest) -> Result<String, MatrixClientError> {
        self.sent
            .lock()
            .expect("fake client lock")
            .push(request.clone());
        if let Some(error) = self.take_failure() {
            return Err(error);
        }
        Ok(self.mint_event_id())
    }

    async fn send_thread_message(
        &self,
        request: &SendRequest,
        root: &str,
    ) -> Result<String, MatrixClientError> {
        self.thread_sent
            .lock()
            .expect("fake client lock")
            .push((root.to_owned(), request.clone()));
        if let Some(error) = self.take_failure() {
            return Err(error);
        }
        Ok(self.mint_event_id())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn fake_records_and_mints_event_ids() {
        let fake = FakeMatrixClient::new();
        let req = SendRequest {
            room_id: "!r:example.org".to_owned(),
            body: "hi".to_owned(),
            formatted_html: Some("hi".to_owned()),
            reply_to_event_id: None,
            mentions: vec![],
        };
        assert_eq!(
            fake.send_room_message(&req).await.unwrap(),
            "$fake-event-1:example.invalid"
        );
        assert_eq!(
            fake.send_room_message(&req).await.unwrap(),
            "$fake-event-2:example.invalid"
        );
        assert_eq!(fake.sent(), vec![req.clone(), req]);
    }

    #[tokio::test]
    async fn default_thread_send_is_explicit_unavailable() {
        struct RoomOnly;
        #[async_trait]
        impl MatrixClient for RoomOnly {
            async fn send_room_message(
                &self,
                _request: &SendRequest,
            ) -> Result<String, MatrixClientError> {
                Ok("$room-only:x".to_owned())
            }
        }
        let req = SendRequest {
            room_id: "!r:x".to_owned(),
            body: "b".to_owned(),
            formatted_html: None,
            reply_to_event_id: None,
            mentions: vec![],
        };
        assert!(matches!(
            RoomOnly.send_thread_message(&req, "$root:x").await,
            Err(MatrixClientError::Unavailable(_))
        ));
    }

    #[tokio::test]
    async fn fake_thread_send_records_root() {
        let fake = FakeMatrixClient::new();
        let req = SendRequest {
            room_id: "!r:x".to_owned(),
            body: "b".to_owned(),
            formatted_html: None,
            reply_to_event_id: Some("$m:x".to_owned()),
            mentions: vec![],
        };
        assert_eq!(
            fake.send_thread_message(&req, "$root:x").await.unwrap(),
            "$fake-event-1:example.invalid"
        );
        assert_eq!(fake.thread_sent(), vec![("$root:x".to_owned(), req)]);
        assert!(fake.sent().is_empty());
    }

    #[tokio::test]
    async fn fake_fail_next_is_consumed_once() {
        let fake = FakeMatrixClient::new();
        fake.fail_next(MatrixClientError::Transport("hs down".to_owned()));
        let req = SendRequest {
            room_id: "!r:x".to_owned(),
            body: "b".to_owned(),
            formatted_html: None,
            reply_to_event_id: None,
            mentions: vec![],
        };
        assert!(fake.send_room_message(&req).await.is_err());
        assert!(fake.send_room_message(&req).await.is_ok());
    }
}
