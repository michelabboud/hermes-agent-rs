//! Wedged-stream fence: partial events preserved on a stream error.
//!
//! The frozen [`Transport`](hermes_llm::Transport) contract returns either
//! the full event sequence or an error — events delivered before a wedge
//! are lost at that seam. Python preserves them (`_build_partial_stream_stub`
//! in `chat_completion_helpers.py`: a stub response tagged
//! `PARTIAL_STREAM_STUB_ID` with `finish_reason=length` so the loop enters
//! continuation instead of accepting truncated output as complete).
//!
//! This module is the opt-in seam for that subset without changing the
//! frozen trait: a transport that can report its partial events also
//! implements [`PartialStreamTransport`], and the agent uses it for
//! streaming calls when one is installed
//! ([`Agent::with_partial_transport`](crate::Agent::with_partial_transport)).
//! On failure the agent persists the accumulated partial text as an
//! assistant row marked with [`PARTIAL_STREAM_STUB_ID`] before deciding
//! (retry / continue / fail) from the classified error.
//!
//! Transports without partial reporting keep the Wave 1 behavior; a stream
//! that ends with text but no `Finish` reason is still fenced by the loop
//! itself as a partial stub (see `agent.rs`).

use hermes_llm::{NormalizedEvent, NormalizedRequest, Transport, TransportError};

/// Python `hermes_constants.PARTIAL_STREAM_STUB_ID`: durable marker stamped
/// as `message_uid` on the preserved partial assistant row.
pub const PARTIAL_STREAM_STUB_ID: &str = "partial-stream-stub";

/// A streaming failure together with the events delivered before the wedge.
#[derive(Debug, Clone)]
pub struct PartialStreamFailure {
    /// The classified transport error that ended the stream.
    pub error: TransportError,
    /// Events delivered before the failure, in wire order.
    pub partial_events: Vec<NormalizedEvent>,
}

/// A [`Transport`] that can report partial events on a streaming failure.
#[async_trait::async_trait]
pub trait PartialStreamTransport: Transport {
    /// Streaming call preserving partial events on failure. On success the
    /// returned events are the full sequence (same contract as
    /// [`Transport::stream`]).
    async fn stream_partial(
        &self,
        req: &NormalizedRequest,
    ) -> Result<Vec<NormalizedEvent>, PartialStreamFailure>;
}

#[cfg(test)]
mod tests {
    use super::*;
    use hermes_llm::NormalizedResponse;

    /// Minimal partial-aware fake: first streaming call wedges after one
    /// text delta; later calls succeed.
    struct WedgingFake {
        calls: std::sync::atomic::AtomicUsize,
    }

    #[async_trait::async_trait]
    impl Transport for WedgingFake {
        async fn complete(
            &self,
            _req: &NormalizedRequest,
        ) -> Result<NormalizedResponse, TransportError> {
            Ok(NormalizedResponse::text("complete"))
        }

        async fn stream(
            &self,
            req: &NormalizedRequest,
        ) -> Result<Vec<NormalizedEvent>, TransportError> {
            match self.stream_partial(req).await {
                Ok(events) => Ok(events),
                Err(failure) => Err(failure.error),
            }
        }
    }

    #[async_trait::async_trait]
    impl PartialStreamTransport for WedgingFake {
        async fn stream_partial(
            &self,
            _req: &NormalizedRequest,
        ) -> Result<Vec<NormalizedEvent>, PartialStreamFailure> {
            let call = self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if call == 0 {
                Err(PartialStreamFailure {
                    error: TransportError::Transport("stream wedged".into()),
                    partial_events: vec![NormalizedEvent::TextDelta("Hel".into())],
                })
            } else {
                Ok(vec![
                    NormalizedEvent::TextDelta("lo".into()),
                    NormalizedEvent::Finish {
                        reason: Some("stop".into()),
                    },
                ])
            }
        }
    }

    #[tokio::test]
    async fn fake_reports_partial_events_on_wedge() {
        let fake = WedgingFake {
            calls: std::sync::atomic::AtomicUsize::new(0),
        };
        let req = NormalizedRequest::new("m", vec![]);
        let failure = fake.stream_partial(&req).await.unwrap_err();
        assert_eq!(failure.partial_events.len(), 1);
        let events = fake.stream_partial(&req).await.unwrap();
        assert_eq!(events.len(), 2);
    }
}
