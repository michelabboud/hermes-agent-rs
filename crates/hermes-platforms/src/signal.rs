//! Signal adapter over the external signal-cli REST sidecar.
//!
//! The sidecar process stays external (signal-cli daemon); this adapter
//! keeps its HTTP contract byte-compatible with the Python adapter:
//! JSON-RPC 2.0 envelopes POSTed to `{base}/api/v1/rpc`, liveness at
//! `{base}/api/v1/check`, events at `{base}/api/v1/events?account=…`.
//! Base URL comes from config or `SIGNAL_SIDECAR_URL` (also accepting
//! `SIGNAL_HTTP_URL`); with neither set the adapter reports itself
//! unavailable instead of guessing a port.

use crate::common::{
    Inbox, json_str, json_str_nonempty, malformed, now_millis_string, now_unix_secs,
    platform_error, resolve_setting, trim_base_url,
};
use crate::transport::{HttpRequest, HttpTransport, ensure_success, transport_error};
use hermes_gateway::{AdapterError, InboundMessage, OutboundMessage, PlatformAdapter, ReceiptId};
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Platform id for this adapter.
pub const PLATFORM: &str = "signal";

/// Signal adapter configuration.
#[derive(Debug, Clone, Default)]
pub struct SignalConfig {
    /// Sidecar base URL, e.g. from `SIGNAL_SIDECAR_URL`.
    pub base_url: Option<String>,
    /// signal-cli account identifier (phone number or UUID).
    pub account: Option<String>,
}

impl SignalConfig {
    /// Resolve from explicit values and environment variables.
    pub fn from_env() -> Self {
        Self {
            base_url: Some(resolve_setting(
                None,
                "SIGNAL_SIDECAR_URL",
                &resolve_setting(None, "SIGNAL_HTTP_URL", ""),
            )),
            account: Some(resolve_setting(None, "SIGNAL_ACCOUNT", "")),
        }
    }

    fn resolved_base_url(&self) -> String {
        trim_base_url(&resolve_setting(
            self.base_url.as_deref(),
            "SIGNAL_SIDECAR_URL",
            &resolve_setting(None, "SIGNAL_HTTP_URL", ""),
        ))
    }

    fn resolved_account(&self) -> String {
        resolve_setting(self.account.as_deref(), "SIGNAL_ACCOUNT", "")
    }

    /// Human-readable reason the adapter cannot operate, if any.
    pub fn unavailable_reason(&self) -> Option<String> {
        if self.resolved_base_url().is_empty() {
            return Some("SIGNAL_SIDECAR_URL is not set (signal-cli sidecar base URL)".to_owned());
        }
        if self.resolved_account().is_empty() {
            return Some("SIGNAL_ACCOUNT is not set".to_owned());
        }
        None
    }
}

/// Build one signal-cli JSON-RPC request envelope (Python `_rpc` shape):
/// `{"jsonrpc":"2.0","method":…,"params":…,"id":…}`.
pub fn build_rpc_request(method: &str, params: Value, rpc_id: Option<&str>) -> Value {
    let id = rpc_id
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| format!("{method}_{}", now_millis_string()));
    json!({
        "jsonrpc": "2.0",
        "method": method,
        "params": params,
        "id": id,
    })
}

/// Build `send` RPC params (Python `_with_target` + `send` shape):
/// `{"account":…,"recipient":[…]|"groupId":…,"message":…}` with optional
/// `textStyle` (single) / `textStyles` (multiple).
pub fn build_send_params(
    account: &str,
    chat_id: &str,
    message: &str,
    text_styles: &[String],
) -> Value {
    let mut params = json!({ "account": account, "message": message });
    if let Some(group_id) = chat_id.strip_prefix("group:") {
        params["groupId"] = json!(group_id);
    } else {
        params["recipient"] = json!([chat_id]);
    }
    if text_styles.len() == 1 {
        params["textStyle"] = json!(text_styles[0]);
    } else if !text_styles.is_empty() {
        params["textStyles"] = json!(text_styles);
    }
    params
}

/// Validate a signal-cli `send` result (Python `_validate_send_result`).
/// Returns `Err(detail)` when any result entry reports failure.
pub fn validate_send_result(result: &Value) -> Result<(), String> {
    let results = result.get("results").and_then(Value::as_array);
    if let Some(results) = results {
        for r in results {
            let rtype = r.get("type").and_then(Value::as_str);
            if let Some(t) = rtype
                && t != "SUCCESS"
            {
                return Err(t.to_owned());
            }
            if let Some(success) = r.get("success").and_then(Value::as_bool)
                && !success
            {
                let failure = r.get("failure").and_then(Value::as_str);
                return Err(failure
                    .map(ToOwned::to_owned)
                    .unwrap_or_else(|| "Recipient delivery failed".to_owned()));
            }
        }
    }
    Ok(())
}

/// Pure inbound normalisation (Python `_handle_envelope`, text path).
///
/// Returns `Ok(None)` for envelopes that carry no dispatchable user
/// message (self echo, story, contentless, non-note-to-self sync), and
/// `Err(Malformed)` only for structurally impossible payloads. Group
/// mention gating and attachment fetching are gateway concerns left to
/// the caller / gateway layer.
pub fn parse_envelope(envelope: &Value) -> Result<Option<InboundMessage>, AdapterError> {
    let data = envelope
        .get("envelope")
        .filter(|v| v.is_object())
        .unwrap_or(envelope);
    let data = data
        .as_object()
        .ok_or_else(|| malformed(PLATFORM, "envelope is not an object"))?;

    // Note-to-Self / group sync-sent promotion (Python _unwrap_sync_message):
    // only promote a sentMessage; sender stays the envelope source.
    let mut promoted: Option<Value> = None;
    if let Some(sync) = data.get("syncMessage") {
        let sent = sync.get("sentMessage").filter(|v| v.is_object());
        match sent {
            Some(sent_msg) => {
                let mut copy = data.clone();
                copy.insert("dataMessage".to_owned(), sent_msg.clone());
                promoted = Some(Value::Object(copy));
            }
            None => return Ok(None),
        }
    }
    let owned;
    let data: &serde_json::Map<String, Value> = match &promoted {
        Some(v) => {
            owned = v.as_object().expect("promoted object").clone();
            &owned
        }
        None => data,
    };

    let sender = first_nonempty(data, &["sourceNumber", "sourceUuid", "source"]);
    let Some(sender) = sender else {
        return Ok(None);
    };
    if data.contains_key("storyMessage") {
        return Ok(None);
    }
    let data_message = data
        .get("dataMessage")
        .filter(|v| v.is_object())
        .or_else(|| {
            data.get("editMessage")
                .and_then(|e| e.get("dataMessage"))
                .filter(|v| v.is_object())
        });
    let Some(data_message) = data_message else {
        return Ok(None);
    };
    let text = json_str(data_message, "message");
    let has_attachments = data_message
        .get("attachments")
        .and_then(Value::as_array)
        .is_some_and(|a| !a.is_empty());
    if text.trim().is_empty() && !has_attachments {
        return Ok(None);
    }
    let group_id = data_message
        .get("groupInfo")
        .and_then(|g| json_str_nonempty(g, "groupId"));
    let chat_id = match &group_id {
        Some(g) => format!("group:{g}"),
        None => sender.clone(),
    };
    // Quote id (the quoted message's timestamp) becomes the message id of
    // the *quoted* message; the inbound message's own id is its timestamp
    // when present (Python keeps quote in raw_message; F3a has no reply
    // field, so the quoted id is surfaced via message_id fallback only
    // when no own timestamp exists).
    let ts_ms = data.get("timestamp").and_then(Value::as_i64).unwrap_or(0);
    let timestamp = if ts_ms > 0 {
        ts_ms as f64 / 1000.0
    } else {
        now_unix_secs()
    };
    let message_id = if ts_ms > 0 {
        Some(ts_ms.to_string())
    } else {
        data_message
            .get("quote")
            .and_then(|q| q.get("id"))
            .and_then(Value::as_i64)
            .map(|id| id.to_string())
    };
    Ok(Some(InboundMessage {
        platform: PLATFORM.to_owned(),
        chat_id,
        user_id: sender,
        text: text.to_owned(),
        message_id,
        timestamp,
    }))
}

fn first_nonempty(map: &serde_json::Map<String, Value>, keys: &[&str]) -> Option<String> {
    keys.iter().find_map(|k| {
        map.get(*k)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
    })
}

/// Signal adapter implementing the frozen F3a contract over an injected
/// [`HttpTransport`]. Inbound envelopes are fed via [`SignalAdapter::ingest_envelope`]
/// (the SSE `/events` reader stays wiring for the gateway daemon).
pub struct SignalAdapter {
    transport: Arc<dyn HttpTransport>,
    config: SignalConfig,
    inbox: Arc<Inbox>,
    closed: AtomicBool,
}

impl SignalAdapter {
    /// Adapter over the given transport and config.
    pub fn new(transport: Arc<dyn HttpTransport>, config: SignalConfig) -> Self {
        Self {
            transport,
            config,
            inbox: Arc::new(Inbox::default()),
            closed: AtomicBool::new(false),
        }
    }

    /// Shared inbox handle (for a future SSE reader task).
    pub fn inbox(&self) -> Arc<Inbox> {
        self.inbox.clone()
    }

    /// Normalise one provider envelope and queue it when dispatchable.
    /// Returns the normalised message when one was queued.
    pub fn ingest_envelope(
        &self,
        envelope: &Value,
    ) -> Result<Option<InboundMessage>, AdapterError> {
        let parsed = parse_envelope(envelope)?;
        if let Some(msg) = &parsed {
            self.inbox.push(msg.clone());
        }
        Ok(parsed)
    }

    fn rpc_url(&self) -> String {
        format!("{}/api/v1/rpc", self.config.resolved_base_url())
    }
}

#[async_trait::async_trait]
impl PlatformAdapter for SignalAdapter {
    fn platform(&self) -> &str {
        PLATFORM
    }

    async fn send(&self, msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
        if self.closed.load(Ordering::Relaxed) {
            return Err(AdapterError::Unavailable(
                "signal adapter shut down".to_owned(),
            ));
        }
        if let Some(reason) = self.config.unavailable_reason() {
            return Err(AdapterError::Unavailable(reason));
        }
        if msg.text.trim().is_empty() {
            // Python returns success with no message id for empty content.
            return Ok(String::new());
        }
        let account = self.config.resolved_account();
        let params = build_send_params(&account, &msg.chat_id, &msg.text, &[]);
        let payload = build_rpc_request("send", params, None);
        let req = HttpRequest::new("POST", self.rpc_url()).json(&payload);
        let resp = self
            .transport
            .request(req)
            .await
            .map_err(|e| transport_error(PLATFORM, &e))?;
        let resp = ensure_success(PLATFORM, resp)?;
        let data: Value = resp
            .json_value()
            .map_err(|e| malformed(PLATFORM, format!("invalid JSON-RPC response: {e}")))?;
        if let Some(err) = data.get("error") {
            let detail = err
                .get("message")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned)
                .unwrap_or_else(|| err.to_string());
            return Err(platform_error(PLATFORM, detail));
        }
        let result = data.get("result").cloned().unwrap_or(Value::Null);
        validate_send_result(&result).map_err(|d| platform_error(PLATFORM, d))?;
        let receipt = result
            .get("timestamp")
            .map(|t| t.to_string())
            .filter(|s| s != "null")
            .unwrap_or_else(now_millis_string);
        Ok(receipt)
    }

    async fn next_inbound(&self) -> Option<InboundMessage> {
        self.inbox.pop()
    }

    async fn shutdown(&self) {
        self.closed.store(true, Ordering::Relaxed);
        self.inbox.close();
        self.inbox.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport::{FakeTransport, HttpResponse};

    fn cfg() -> SignalConfig {
        SignalConfig {
            base_url: Some("http://sidecar.test".to_owned()),
            account: Some("+15550001111".to_owned()),
        }
    }

    fn outbound(chat: &str, text: &str) -> OutboundMessage {
        OutboundMessage {
            chat_id: chat.to_owned(),
            text: text.to_owned(),
            reply_to: None,
        }
    }

    #[tokio::test]
    async fn send_builds_rpc_envelope_and_returns_timestamp_receipt() {
        let fake = Arc::new(FakeTransport::from_responses(vec![HttpResponse::json(
            200,
            &json!({"jsonrpc":"2.0","id":"x","result":{"timestamp": 1767000000000_i64, "results":[{"type":"SUCCESS"}]}}),
        )]));
        let adapter = SignalAdapter::new(fake.clone(), cfg());
        let receipt = adapter
            .send(&outbound("+15559992222", "hello"))
            .await
            .expect("send ok");
        assert_eq!(receipt, "1767000000000");
        let reqs = fake.requests();
        assert_eq!(reqs.len(), 1);
        assert_eq!(reqs[0].method, "POST");
        assert_eq!(reqs[0].url, "http://sidecar.test/api/v1/rpc");
        let body = reqs[0].body_json().expect("json body");
        assert_eq!(body["jsonrpc"], "2.0");
        assert_eq!(body["method"], "send");
        assert_eq!(body["params"]["account"], "+15550001111");
        assert_eq!(body["params"]["recipient"], json!(["+15559992222"]));
        assert_eq!(body["params"]["message"], "hello");
        assert!(body["id"].as_str().expect("id").starts_with("send_"));
    }

    #[tokio::test]
    async fn group_send_uses_group_id_key() {
        let fake = Arc::new(FakeTransport::with_handler(|_| {
            HttpResponse::json(200, &json!({"result": {"results":[{"type":"SUCCESS"}]}}))
        }));
        let adapter = SignalAdapter::new(fake.clone(), cfg());
        adapter
            .send(&outbound("group:abc123", "hi group"))
            .await
            .expect("ok");
        let body = fake.requests()[0].body_json().expect("json");
        assert_eq!(body["params"]["groupId"], "abc123");
        assert!(body["params"].get("recipient").is_none());
    }

    #[tokio::test]
    async fn rpc_error_and_result_failure_map_to_platform_error() {
        let fake = Arc::new(FakeTransport::from_responses(vec![
            HttpResponse::json(200, &json!({"error": {"message": "unknown recipient"}})),
            HttpResponse::json(
                200,
                &json!({"result": {"results":[{"type":"RATE_LIMITED"}]}}),
            ),
            HttpResponse::text(500, "sidecar exploded"),
        ]));
        let adapter = SignalAdapter::new(fake.clone(), cfg());
        let e1 = adapter
            .send(&outbound("+1555", "a"))
            .await
            .expect_err("rpc error");
        assert!(
            matches!(e1, AdapterError::Platform { .. })
                && e1.to_string().contains("unknown recipient")
        );
        let e2 = adapter
            .send(&outbound("+1555", "a"))
            .await
            .expect_err("result failure");
        assert!(e2.to_string().contains("RATE_LIMITED"));
        let e3 = adapter
            .send(&outbound("+1555", "a"))
            .await
            .expect_err("http 500");
        assert!(e3.to_string().contains("sidecar exploded"));
    }

    #[tokio::test]
    async fn unconfigured_adapter_is_unavailable_and_empty_text_is_noop() {
        let fake = Arc::new(FakeTransport::with_handler(|_| {
            HttpResponse::text(200, "{}")
        }));
        let adapter = SignalAdapter::new(
            fake.clone(),
            SignalConfig {
                base_url: None,
                account: None,
            },
        );
        match adapter.send(&outbound("+1555", "hi")).await {
            Err(AdapterError::Unavailable(reason)) => {
                assert!(reason.contains("SIGNAL_SIDECAR_URL"))
            }
            other => panic!("expected Unavailable, got {other:?}"),
        }
        assert_eq!(fake.request_count(), 0);

        let ready = SignalAdapter::new(fake.clone(), cfg());
        let receipt = ready
            .send(&outbound("+1555", "   "))
            .await
            .expect("empty noop ok");
        assert_eq!(receipt, "");
        assert_eq!(fake.request_count(), 0);
    }

    #[test]
    fn parse_envelope_dm_group_and_filters() {
        let dm = parse_envelope(&json!({
            "envelope": {
                "sourceNumber": "+15559992222",
                "timestamp": 1767000000000_i64,
                "dataMessage": {"message": "hello signal"}
            }
        }))
        .expect("parse ok")
        .expect("dispatchable");
        assert_eq!(dm.platform, "signal");
        assert_eq!(dm.chat_id, "+15559992222");
        assert_eq!(dm.user_id, "+15559992222");
        assert_eq!(dm.text, "hello signal");
        assert_eq!(dm.message_id.as_deref(), Some("1767000000000"));
        assert_eq!(dm.timestamp, 1767000000.0);

        let group = parse_envelope(&json!({
            "sourceUuid": "uuid-1",
            "timestamp": 1767000001000_i64,
            "dataMessage": {"message": "group hi", "groupInfo": {"groupId": "g1"}}
        }))
        .expect("parse ok")
        .expect("dispatchable");
        assert_eq!(group.chat_id, "group:g1");
        assert_eq!(group.user_id, "uuid-1");

        // Contentless, story, senderless and non-object payloads never panic.
        assert!(
            parse_envelope(&json!({"envelope": {"sourceNumber":"+1","dataMessage":{}}}))
                .expect("ok")
                .is_none()
        );
        assert!(
            parse_envelope(
                &json!({"sourceNumber":"+1","storyMessage":{},"dataMessage":{"message":"x"}})
            )
            .expect("ok")
            .is_none()
        );
        assert!(
            parse_envelope(&json!({"dataMessage":{"message":"x"}}))
                .expect("ok")
                .is_none()
        );
        assert!(matches!(
            parse_envelope(&json!("just a string")),
            Err(AdapterError::Malformed { .. })
        ));
        assert!(matches!(
            parse_envelope(&Value::Null),
            Err(AdapterError::Malformed { .. })
        ));
    }

    #[test]
    fn parse_envelope_promotes_note_to_self() {
        let parsed = parse_envelope(&json!({
            "sourceNumber": "+15550001111",
            "syncMessage": {"sentMessage": {
                "destinationNumber": "+15550001111",
                "timestamp": 1767000002000_i64,
                "message": "note to self"
            }}
        }))
        .expect("parse ok")
        .expect("promoted");
        assert_eq!(parsed.text, "note to self");
        // Non-message sync payloads are dropped, not promoted.
        assert!(
            parse_envelope(&json!({"syncMessage": {"readMessages": []}}))
                .expect("ok")
                .is_none()
        );
    }

    #[tokio::test]
    async fn ingest_queues_for_next_inbound_and_shutdown_closes() {
        let fake = Arc::new(FakeTransport::with_handler(|_| {
            HttpResponse::text(200, "{}")
        }));
        let adapter = SignalAdapter::new(fake, cfg());
        let queued = adapter
            .ingest_envelope(&json!({"sourceNumber":"+1555","dataMessage":{"message":"queued"}}))
            .expect("ingest ok");
        assert!(queued.is_some());
        let first = adapter.next_inbound().await.expect("one inbound");
        assert_eq!(first.text, "queued");
        assert!(adapter.next_inbound().await.is_none());
        adapter.shutdown().await;
        assert!(matches!(
            adapter.send(&outbound("+1555", "late")).await,
            Err(AdapterError::Unavailable(_))
        ));
    }

    #[test]
    fn validate_send_result_cases() {
        assert!(validate_send_result(&json!({"results":[{"type":"SUCCESS"}]})).is_ok());
        assert!(validate_send_result(&json!({})).is_ok());
        assert_eq!(
            validate_send_result(&json!({"results":[{"success":false,"failure":"nope"}]}))
                .expect_err("fail"),
            "nope"
        );
    }
}
