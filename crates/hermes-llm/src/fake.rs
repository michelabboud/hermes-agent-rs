//! Scripted in-memory [`Transport`] for tests (agent-loop fakes).
//!
//! One FIFO queue holds both step kinds; `complete()` pops the head
//! and expects a response step, `stream()` expects an events step. A
//! kind mismatch is `InvalidResponse` (the step is still consumed, so
//! a mis-scripted test fails at the call it made, not mysteriously
//! later). An empty queue is `Transport` with a "queue empty" message —
//! never a silent default: an unscripted call in a test is a bug in
//! the test. Every request is recorded before the queue is touched,
//! including calls that then fail.
//!
//! Cheap to clone: clones share queue and recordings (`Arc` inside),
//! staying `Send + Sync` so agent tests can hold one handle while the
//! loop under test owns another.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use crate::types::{
    NormalizedEvent, NormalizedRequest, NormalizedResponse, Transport, TransportError,
};

/// One scripted step for [`FakeTransport`].
#[derive(Debug, Clone)]
pub enum FakeStep {
    /// Returned by the next `complete()` call.
    Complete(NormalizedResponse),
    /// Returned by the next `stream()` call.
    Stream(Vec<NormalizedEvent>),
    /// Returned as `Err` by whichever method pops it.
    Error(TransportError),
}

#[derive(Debug, Default)]
struct FakeState {
    queue: VecDeque<FakeStep>,
    requests: Vec<NormalizedRequest>,
}

/// Scripted fake transport; see module docs.
#[derive(Debug, Clone, Default)]
pub struct FakeTransport {
    state: Arc<Mutex<FakeState>>,
    shared_log: Option<Arc<Mutex<Vec<String>>>>,
}

impl FakeTransport {
    /// Empty fake: every call errors until steps are queued.
    pub fn new() -> Self {
        FakeTransport {
            state: Arc::new(Mutex::new(FakeState::default())),
            shared_log: None,
        }
    }

    /// Fake that also records `"transport:complete"` / `"transport:stream"`
    /// markers into a log shared with other test fakes, so cross-component
    /// ordering (e.g. persist-before-execute) can be asserted exactly.
    pub fn with_shared_log(shared_log: Arc<Mutex<Vec<String>>>) -> Self {
        FakeTransport {
            state: Arc::new(Mutex::new(FakeState::default())),
            shared_log: Some(shared_log),
        }
    }

    fn note(&self, label: &str) {
        if let Some(log) = &self.shared_log {
            log.lock()
                .expect("shared log poisoned")
                .push(label.to_owned());
        }
    }

    /// Queue `complete()` steps from fallible results (agent-test shim
    /// kept for the Wave 1 conversation tests).
    pub fn script_complete(
        &self,
        steps: impl IntoIterator<Item = Result<NormalizedResponse, TransportError>>,
    ) {
        for step in steps {
            match step {
                Ok(response) => self.push_response(response),
                Err(error) => self.push_error(error),
            }
        }
    }

    /// Queue `stream()` steps from fallible results (agent-test shim).
    pub fn script_stream(
        &self,
        steps: impl IntoIterator<Item = Result<Vec<NormalizedEvent>, TransportError>>,
    ) {
        for step in steps {
            match step {
                Ok(events) => self.push_events(events),
                Err(error) => self.push_error(error),
            }
        }
    }

    /// Number of model calls recorded so far (alias of `request_count`).
    pub fn call_count(&self) -> usize {
        self.request_count()
    }

    /// Fake preloaded from a response script (for `complete()` tests).
    pub fn from_responses(responses: Vec<NormalizedResponse>) -> Self {
        let fake = Self::new();
        for response in responses {
            fake.push_response(response);
        }
        fake
    }

    /// Fake preloaded from an event-batch script (for `stream()` tests).
    pub fn from_event_batches(batches: Vec<Vec<NormalizedEvent>>) -> Self {
        let fake = Self::new();
        for batch in batches {
            fake.push_events(batch);
        }
        fake
    }

    /// Fake preloaded from a mixed step script.
    pub fn from_steps(steps: Vec<FakeStep>) -> Self {
        let fake = Self::new();
        for step in steps {
            fake.push_step(step);
        }
        fake
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, FakeState> {
        self.state.lock().expect("FakeTransport mutex poisoned")
    }

    /// Queue one response step.
    pub fn push_response(&self, response: NormalizedResponse) {
        self.push_step(FakeStep::Complete(response));
    }

    /// Queue one events step.
    pub fn push_events(&self, events: Vec<NormalizedEvent>) {
        self.push_step(FakeStep::Stream(events));
    }

    /// Queue one error step.
    pub fn push_error(&self, error: TransportError) {
        self.push_step(FakeStep::Error(error));
    }

    /// Queue any step.
    pub fn push_step(&self, step: FakeStep) {
        self.lock().queue.push_back(step);
    }

    /// Every request recorded so far, in call order.
    pub fn requests(&self) -> Vec<NormalizedRequest> {
        self.lock().requests.clone()
    }

    /// Number of requests recorded so far.
    pub fn request_count(&self) -> usize {
        self.lock().requests.len()
    }

    /// Steps still queued.
    pub fn remaining(&self) -> usize {
        self.lock().queue.len()
    }

    fn pop_step(&self, method: &str) -> Result<FakeStep, TransportError> {
        let (step, recorded) = {
            let mut state = self.lock();
            (state.queue.pop_front(), state.requests.len())
        };
        step.ok_or_else(|| {
            TransportError::Transport(format!(
                "FakeTransport: script queue empty on {method}() call #{recorded}"
            ))
        })
    }
}

#[async_trait::async_trait]
impl Transport for FakeTransport {
    async fn complete(
        &self,
        req: &NormalizedRequest,
    ) -> Result<NormalizedResponse, TransportError> {
        self.note("transport:complete");
        self.lock().requests.push(req.clone());
        match self.pop_step("complete")? {
            FakeStep::Complete(response) => Ok(response),
            FakeStep::Stream(_) => Err(TransportError::InvalidResponse(
                "FakeTransport: complete() popped a Stream step; script mismatch".into(),
            )),
            FakeStep::Error(err) => Err(err),
        }
    }

    async fn stream(
        &self,
        req: &NormalizedRequest,
    ) -> Result<Vec<NormalizedEvent>, TransportError> {
        self.note("transport:stream");
        self.lock().requests.push(req.clone());
        match self.pop_step("stream")? {
            FakeStep::Stream(events) => Ok(events),
            FakeStep::Complete(_) => Err(TransportError::InvalidResponse(
                "FakeTransport: stream() popped a Complete step; script mismatch".into(),
            )),
            FakeStep::Error(err) => Err(err),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ToolCallReq;

    fn req(model: &str) -> NormalizedRequest {
        NormalizedRequest::new(
            model,
            vec![serde_json::json!({"role": "user", "content": "hi"})],
        )
    }

    fn sample_response(text: &str) -> NormalizedResponse {
        NormalizedResponse {
            text: text.into(),
            tool_calls: vec![ToolCallReq {
                id: "c1".into(),
                name: "file_read".into(),
                arguments: serde_json::json!({"path": "/tmp/x"}),
            }],
            finish_reason: Some("tool_calls".into()),
            usage: None,
        }
    }

    #[tokio::test]
    async fn complete_pops_in_order_and_records() {
        let fake =
            FakeTransport::from_responses(vec![sample_response("one"), sample_response("two")]);
        let first = fake.complete(&req("m1")).await.unwrap();
        assert_eq!(first.text, "one");
        assert_eq!(first.tool_calls[0].name, "file_read");
        let second = fake.complete(&req("m2")).await.unwrap();
        assert_eq!(second.text, "two");
        let recorded = fake.requests();
        assert_eq!(recorded.len(), 2);
        assert_eq!(recorded[0].model, "m1");
        assert_eq!(recorded[1].model, "m2");
        assert_eq!(fake.remaining(), 0);
    }

    #[tokio::test]
    async fn stream_returns_scripted_events() {
        let events = vec![
            NormalizedEvent::TextDelta("Hi".into()),
            NormalizedEvent::Finish {
                reason: Some("stop".into()),
            },
        ];
        let fake = FakeTransport::from_steps(vec![FakeStep::Stream(events.clone())]);
        let got = fake.stream(&req("m")).await.unwrap();
        assert_eq!(got, events);
        assert_eq!(fake.request_count(), 1);
    }

    #[tokio::test]
    async fn stream_observed_default_replays_in_order() {
        use crate::types::EventObserver;
        use std::sync::Mutex as StdMutex;
        struct Recorder(StdMutex<Vec<NormalizedEvent>>);
        impl EventObserver for Recorder {
            fn on_event(&self, event: &NormalizedEvent) {
                self.0.lock().unwrap().push(event.clone());
            }
        }
        let events = vec![
            NormalizedEvent::TextDelta("Hel".into()),
            NormalizedEvent::TextDelta("lo".into()),
            NormalizedEvent::ToolCallStarted {
                id: "c1".into(),
                name: "echo".into(),
            },
            NormalizedEvent::Finish {
                reason: Some("tool_calls".into()),
            },
        ];
        let fake = FakeTransport::from_steps(vec![FakeStep::Stream(events.clone())]);
        let recorder = Recorder(StdMutex::new(Vec::new()));
        let got = fake
            .stream_observed(&req("m"), Some(&recorder))
            .await
            .unwrap();
        assert_eq!(got, events, "collected sequence unchanged");
        assert_eq!(
            recorder.0.lock().unwrap().as_slice(),
            events.as_slice(),
            "observer saw the same events in order"
        );
    }

    #[tokio::test]
    async fn empty_queue_errors_and_still_records() {
        let fake = FakeTransport::new();
        let err = fake.complete(&req("m")).await.unwrap_err();
        assert!(matches!(err, TransportError::Transport(_)), "{err:?}");
        assert!(err.to_string().contains("queue empty"));
        assert_eq!(fake.request_count(), 1, "failed calls still recorded");
    }

    #[tokio::test]
    async fn kind_mismatch_and_scripted_error() {
        let fake = FakeTransport::new();
        fake.push_events(vec![NormalizedEvent::Finish { reason: None }]);
        let err = fake.complete(&req("m")).await.unwrap_err();
        assert!(matches!(err, TransportError::InvalidResponse(_)), "{err:?}");

        fake.push_error(TransportError::Provider("HTTP 429".into()));
        let err = fake.stream(&req("m")).await.unwrap_err();
        assert_eq!(err, TransportError::Provider("HTTP 429".into()));
    }

    #[tokio::test]
    async fn clones_share_queue_and_records() {
        let fake = FakeTransport::new();
        let clone = fake.clone();
        clone.push_response(sample_response("shared"));
        let got = fake.complete(&req("m")).await.unwrap();
        assert_eq!(got.text, "shared");
        assert_eq!(clone.request_count(), 1);
    }
}
