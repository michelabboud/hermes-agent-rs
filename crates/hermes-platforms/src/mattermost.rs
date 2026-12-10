//! Mattermost adapter (REST v4 + WebSocket `posted` event shape).
//!
//! Wire contract mirrors the Python adapter: posts are
//! `POST {base}/api/v4/posts` with a Bearer token and a
//! mentions-disabled payload (`props.disable_mentions`); inbound
//! WebSocket events carry the post as a JSON *string* under
//! `data.post`. Base URL and token come from config /
//! `MATTERMOST_URL` and `MATTERMOST_TOKEN`.

use crate::common::{
    Inbox, bearer_header, chunk_text, json_str, json_str_nonempty, malformed, now_unix_secs,
    resolve_setting, trim_base_url,
};
use crate::transport::{HttpRequest, HttpTransport, ensure_success, transport_error};
use hermes_gateway::{AdapterError, InboundMessage, OutboundMessage, PlatformAdapter, ReceiptId};
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Platform id for this adapter.
pub const PLATFORM: &str = "mattermost";

/// Python `MAX_POST_LENGTH` (long posts are chunked).
pub const MAX_POST_LENGTH: usize = 4000;

/// Build a mentions-disabled post payload (Python `_with_mentions_disabled`
/// and `_post_message` shape): `channel_id`, `message`, optional `root_id` and
/// `file_ids`, and `props.disable_mentions = true`.
pub fn build_post_payload(
    channel_id: &str,
    message: &str,
    root_id: Option<&str>,
    file_ids: Option<&[String]>,
) -> Value {
    let mut payload = json!({
        "channel_id": channel_id,
        "message": message,
        "props": { "disable_mentions": true },
    });
    if let Some(root) = root_id.filter(|s| !s.trim().is_empty()) {
        payload["root_id"] = json!(root);
    }
    if let Some(files) = file_ids
        && !files.is_empty()
    {
        payload["file_ids"] = json!(files);
    }
    payload
}

/// Mattermost adapter configuration.
#[derive(Debug, Clone, Default)]
pub struct MattermostConfig {
    /// Server base URL (`MATTERMOST_URL`), no trailing slash needed.
    pub base_url: Option<String>,
    /// Bot token (`MATTERMOST_TOKEN`).
    pub token: Option<String>,
    /// When true, `reply_to` becomes the post `root_id` (thread mode).
    pub thread_mode: bool,
}

impl MattermostConfig {
    /// Resolve from explicit values and environment variables.
    pub fn from_env() -> Self {
        Self {
            base_url: Some(resolve_setting(None, "MATTERMOST_URL", "")),
            token: Some(resolve_setting(None, "MATTERMOST_TOKEN", "")),
            thread_mode: false,
        }
    }

    fn base_url(&self) -> String {
        trim_base_url(&resolve_setting(
            self.base_url.as_deref(),
            "MATTERMOST_URL",
            "",
        ))
    }

    fn token(&self) -> String {
        resolve_setting(self.token.as_deref(), "MATTERMOST_TOKEN", "")
    }

    /// Human-readable reason the adapter cannot operate, if any.
    pub fn unavailable_reason(&self) -> Option<String> {
        if self.base_url().is_empty() {
            Some("MATTERMOST_URL is not set".to_owned())
        } else if self.token().is_empty() {
            Some("MATTERMOST_TOKEN is not set".to_owned())
        } else {
            None
        }
    }
}

/// Normalise one Mattermost WebSocket event.
///
/// Returns `Ok(None)` for non-`posted` events, system posts, and posts
/// we recognise as our own when `bot_user_id` is supplied. A `posted`
/// event whose `data.post` is not valid JSON is `Err(Malformed)` —
/// never a panic (Python likewise drops unparseable posts, but the F3a
/// contract asks adapters to surface malformed provider payloads).
pub fn parse_ws_event(
    event: &Value,
    bot_user_id: Option<&str>,
) -> Result<Option<InboundMessage>, AdapterError> {
    if event.get("event").and_then(Value::as_str) != Some("posted") {
        return Ok(None);
    }
    let data = event.get("data").cloned().unwrap_or(Value::Null);
    let post_raw = data
        .get("post")
        .and_then(Value::as_str)
        .ok_or_else(|| malformed(PLATFORM, "posted event missing data.post string"))?;
    let post: Value = serde_json::from_str(post_raw)
        .map_err(|e| malformed(PLATFORM, format!("posted event post is not JSON: {e}")))?;
    let sender_id = json_str(&post, "user_id");
    if let Some(bot) = bot_user_id
        && !bot.is_empty()
        && sender_id == bot
    {
        return Ok(None);
    }
    if post
        .get("type")
        .and_then(Value::as_str)
        .is_some_and(|t| !t.is_empty())
    {
        return Ok(None); // system post
    }
    let channel_id = json_str_nonempty(&post, "channel_id")
        .ok_or_else(|| malformed(PLATFORM, "posted event missing channel_id"))?;
    let post_id = json_str_nonempty(&post, "id");
    let text = json_str(&post, "message").to_owned();
    Ok(Some(InboundMessage {
        platform: PLATFORM.to_owned(),
        chat_id: channel_id,
        user_id: sender_id.to_owned(),
        text,
        message_id: post_id,
        timestamp: now_unix_secs(),
    }))
}

/// Mattermost adapter implementing the frozen F3a contract.
pub struct MattermostAdapter {
    transport: Arc<dyn HttpTransport>,
    config: MattermostConfig,
    bot_user_id: Option<String>,
    inbox: Arc<Inbox>,
    closed: AtomicBool,
}

impl MattermostAdapter {
    /// Adapter over the given transport and config.
    pub fn new(transport: Arc<dyn HttpTransport>, config: MattermostConfig) -> Self {
        Self {
            transport,
            config,
            bot_user_id: None,
            inbox: Arc::new(Inbox::default()),
            closed: AtomicBool::new(false),
        }
    }

    /// Set the bot's own user id so its posts are filtered from inbound.
    pub fn with_bot_user_id(mut self, bot_user_id: &str) -> Self {
        self.bot_user_id = Some(bot_user_id.to_owned());
        self
    }

    /// Shared inbox handle.
    pub fn inbox(&self) -> Arc<Inbox> {
        self.inbox.clone()
    }

    /// Normalise one WebSocket event and queue it when dispatchable.
    pub fn ingest_ws_event(&self, event: &Value) -> Result<Option<InboundMessage>, AdapterError> {
        let parsed = parse_ws_event(event, self.bot_user_id.as_deref())?;
        if let Some(msg) = &parsed {
            self.inbox.push(msg.clone());
        }
        Ok(parsed)
    }

    fn posts_url(&self) -> String {
        format!("{}/api/v4/posts", self.config.base_url())
    }
}

#[async_trait::async_trait]
impl PlatformAdapter for MattermostAdapter {
    fn platform(&self) -> &str {
        PLATFORM
    }

    async fn send(&self, msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
        if self.closed.load(Ordering::Relaxed) {
            return Err(AdapterError::Unavailable(
                "mattermost adapter shut down".to_owned(),
            ));
        }
        if let Some(reason) = self.config.unavailable_reason() {
            return Err(AdapterError::Unavailable(reason));
        }
        if msg.text.is_empty() {
            return Ok(String::new());
        }
        let root_id = if self.config.thread_mode {
            msg.reply_to.as_deref()
        } else {
            None
        };
        let mut last_id = String::new();
        for chunk in chunk_text(&msg.text, MAX_POST_LENGTH) {
            let payload = build_post_payload(&msg.chat_id, &chunk, root_id, None);
            let req = HttpRequest::new("POST", self.posts_url())
                .header("Authorization", bearer_header(&self.config.token()))
                .json(&payload);
            let resp = self
                .transport
                .request(req)
                .await
                .map_err(|e| transport_error(PLATFORM, &e))?;
            let resp = ensure_success(PLATFORM, resp)?;
            let data: Value = resp
                .json_value()
                .map_err(|e| malformed(PLATFORM, format!("invalid post response: {e}")))?;
            last_id = data
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            if last_id.is_empty() {
                return Err(malformed(PLATFORM, "post response missing id"));
            }
        }
        Ok(last_id)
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

    fn cfg() -> MattermostConfig {
        MattermostConfig {
            base_url: Some("https://mm.test".to_owned()),
            token: Some("bot-token".to_owned()),
            thread_mode: false,
        }
    }

    fn outbound(text: &str) -> OutboundMessage {
        OutboundMessage {
            chat_id: "chan1".to_owned(),
            text: text.to_owned(),
            reply_to: None,
        }
    }

    #[tokio::test]
    async fn send_posts_mentions_disabled_payload_and_returns_id() {
        let fake = Arc::new(FakeTransport::from_responses(vec![HttpResponse::json(
            201,
            &json!({"id": "post123"}),
        )]));
        let adapter = MattermostAdapter::new(fake.clone(), cfg());
        let receipt = adapter
            .send(&outbound("hello team"))
            .await
            .expect("send ok");
        assert_eq!(receipt, "post123");
        let reqs = fake.requests();
        assert_eq!(reqs[0].url, "https://mm.test/api/v4/posts");
        assert_eq!(
            reqs[0].header_value("Authorization"),
            Some("Bearer bot-token")
        );
        let body = reqs[0].body_json().expect("json");
        assert_eq!(body["channel_id"], "chan1");
        assert_eq!(body["message"], "hello team");
        assert_eq!(body["props"]["disable_mentions"], true);
        assert!(body.get("root_id").is_none());
    }

    #[tokio::test]
    async fn thread_mode_sends_root_id_from_reply_to() {
        let fake = Arc::new(FakeTransport::with_handler(|_| {
            HttpResponse::json(201, &json!({"id": "p2"}))
        }));
        let mut config = cfg();
        config.thread_mode = true;
        let adapter = MattermostAdapter::new(fake.clone(), config);
        let msg = OutboundMessage {
            chat_id: "chan1".to_owned(),
            text: "threaded".to_owned(),
            reply_to: Some("rootpost".to_owned()),
        };
        adapter.send(&msg).await.expect("ok");
        let body = fake.requests()[0].body_json().expect("json");
        assert_eq!(body["root_id"], "rootpost");
    }

    #[tokio::test]
    async fn http_and_shape_errors_map_without_panic() {
        let fake = Arc::new(FakeTransport::from_responses(vec![
            HttpResponse::json(400, &json!({"id": "error", "message": "bad channel"})),
            HttpResponse::json(201, &json!({"no_id_here": true})),
            HttpResponse::text(200, "not json at all"),
        ]));
        let adapter = MattermostAdapter::new(fake.clone(), cfg());
        let e1 = adapter.send(&outbound("x")).await.expect_err("400 fails");
        assert!(
            matches!(e1, AdapterError::Platform { .. }) && e1.to_string().contains("bad channel")
        );
        let e2 = adapter
            .send(&outbound("x"))
            .await
            .expect_err("missing id fails");
        assert!(matches!(e2, AdapterError::Malformed { .. }));
        let e3 = adapter
            .send(&outbound("x"))
            .await
            .expect_err("bad json fails");
        assert!(matches!(e3, AdapterError::Malformed { .. }));
    }

    #[tokio::test]
    async fn unconfigured_and_empty_send() {
        let fake = Arc::new(FakeTransport::with_handler(|_| {
            HttpResponse::text(200, "{}")
        }));
        let bare = MattermostAdapter::new(fake.clone(), MattermostConfig::default());
        assert!(matches!(
            bare.send(&outbound("x")).await,
            Err(AdapterError::Unavailable(_))
        ));
        assert_eq!(fake.request_count(), 0);
        let ready = MattermostAdapter::new(fake.clone(), cfg());
        assert_eq!(ready.send(&outbound("")).await.expect("empty ok"), "");
        assert_eq!(fake.request_count(), 0);
    }

    fn posted_event(post: Value) -> Value {
        json!({
            "event": "posted",
            "data": {
                "post": post.to_string(),
                "channel_type": "O",
                "sender_name": "alice"
            }
        })
    }

    #[test]
    fn parse_ws_event_happy_and_filtered() {
        let msg = parse_ws_event(
            &posted_event(
                json!({"id":"p1","user_id":"u1","channel_id":"chan1","message":"hi all"}),
            ),
            Some("bot1"),
        )
        .expect("ok")
        .expect("dispatchable");
        assert_eq!(msg.platform, "mattermost");
        assert_eq!(msg.chat_id, "chan1");
        assert_eq!(msg.user_id, "u1");
        assert_eq!(msg.text, "hi all");
        assert_eq!(msg.message_id.as_deref(), Some("p1"));

        // Non-posted, system, and own posts are filtered.
        assert!(
            parse_ws_event(&json!({"event":"typing"}), None)
                .expect("ok")
                .is_none()
        );
        assert!(
            parse_ws_event(
                &posted_event(
                    json!({"id":"p2","user_id":"u1","channel_id":"c","type":"system_join_channel"})
                ),
                None,
            )
            .expect("ok")
            .is_none()
        );
        assert!(
            parse_ws_event(
                &posted_event(
                    json!({"id":"p3","user_id":"bot1","channel_id":"c","message":"mine"})
                ),
                Some("bot1"),
            )
            .expect("ok")
            .is_none()
        );
    }

    #[test]
    fn parse_ws_event_malformed_never_panics() {
        // post is not JSON.
        let bad = json!({"event":"posted","data":{"post":"{not json"}});
        assert!(matches!(
            parse_ws_event(&bad, None),
            Err(AdapterError::Malformed { .. })
        ));
        // post missing entirely / wrong types.
        let missing = json!({"event":"posted","data":{}});
        assert!(matches!(
            parse_ws_event(&missing, None),
            Err(AdapterError::Malformed { .. })
        ));
        let wrong_types = json!({"event":"posted","data":{"post": 42}});
        assert!(matches!(
            parse_ws_event(&wrong_types, None),
            Err(AdapterError::Malformed { .. })
        ));
        // Valid JSON but missing channel_id.
        let no_channel = posted_event(json!({"id":"p","user_id":"u","message":"x"}));
        assert!(matches!(
            parse_ws_event(&no_channel, None),
            Err(AdapterError::Malformed { .. })
        ));
        // Completely alien payloads.
        assert!(parse_ws_event(&Value::Null, None).expect("ok").is_none());
        assert!(
            parse_ws_event(&json!("posted"), None)
                .expect("ok")
                .is_none()
        );
    }

    #[tokio::test]
    async fn ingest_queues_inbound() {
        let fake = Arc::new(FakeTransport::with_handler(|_| {
            HttpResponse::text(200, "{}")
        }));
        let adapter = MattermostAdapter::new(fake, cfg()).with_bot_user_id("bot1");
        let queued = adapter
            .ingest_ws_event(&posted_event(
                json!({"id":"p9","user_id":"u9","channel_id":"chan1","message":"queued"}),
            ))
            .expect("ok")
            .expect("queued");
        assert_eq!(queued.text, "queued");
        assert_eq!(
            adapter.next_inbound().await.expect("inbound").text,
            "queued"
        );
        assert!(adapter.next_inbound().await.is_none());
    }

    #[test]
    fn payload_builder_variants() {
        let plain = build_post_payload("c", "m", None, None);
        assert!(plain.get("file_ids").is_none());
        let with_files = build_post_payload("c", "m", Some("root"), Some(&["f1".to_owned()]));
        assert_eq!(with_files["root_id"], "root");
        assert_eq!(with_files["file_ids"], json!(["f1"]));
        assert_eq!(with_files["props"]["disable_mentions"], true);
    }
}
