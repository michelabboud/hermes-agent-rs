//! Signed Slack Events API HTTP ingress (S3).
//!
//! The gateway mounts [`events_router`] at the literal profile webhook
//! path (wired by the later G3 task, which owns the path itself). This
//! module owns only the request wire: raw-byte HMAC verification,
//! timestamp skew, team binding via [`SlackAdapter::offer_payload`]
//! and settlement-gated responses. Socket Mode never mounts this
//! URL. S4 adds form bodies without changing raw byte verification.

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::{
    Json, Router,
    body::Bytes,
    extract::{DefaultBodyLimit, State},
    http::{HeaderMap, StatusCode, header::CONTENT_TYPE},
    response::{IntoResponse, Response},
    routing::post,
};
use hmac::{Hmac, KeyInit, Mac};
use serde_json::{Value, json};
use sha2::Sha256;

use crate::adapter::{SlackAdapter, SlackIngressError};

/// Raw body cap: larger deliveries are rejected before parsing.
pub const MAX_BODY_BYTES: usize = 1_048_576;
/// Absolute timestamp skew tolerated in either direction, in seconds.
pub const MAX_SKEW_SECS: i64 = 300;
/// Longest accepted `url_verification` challenge, in bytes.
pub const MAX_CHALLENGE_BYTES: usize = 1_024;
/// How long a verified callback waits for durable settlement before
/// Slack is asked to retry.
pub const SETTLE_TIMEOUT: Duration = Duration::from_millis(2_500);

/// Signing secret held in HTTP state. `Debug` never renders it and it
/// is never logged; only the HMAC of request material leaves it.
#[derive(Clone)]
pub struct SigningSecret(Vec<u8>);

impl std::fmt::Debug for SigningSecret {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("[REDACTED]")
    }
}

impl From<String> for SigningSecret {
    fn from(secret: String) -> Self {
        Self(secret.into_bytes())
    }
}

impl<'a> From<&'a str> for SigningSecret {
    fn from(secret: &'a str) -> Self {
        Self(secret.as_bytes().to_vec())
    }
}

impl SigningSecret {
    pub(crate) fn expose(&self) -> &[u8] {
        &self.0
    }
}

/// Shared HTTP state: the profile-bound adapter (route registration
/// selects the profile, never the body or a caller-supplied path)
/// plus the signing secret with redacted `Debug`.
#[derive(Clone)]
pub struct EventsState {
    pub(crate) adapter: SlackAdapter,
    pub(crate) secret: SigningSecret,
}

impl std::fmt::Debug for EventsState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EventsState")
            .field("adapter", &"SlackAdapter(..)")
            .field("secret", &"[REDACTED]")
            .finish()
    }
}

/// Mount the signed ingress at one literal `path`. Only `POST` is
/// accepted there; the body cap is enforced in [`handle_request`] so
/// oversized deliveries answer with the `{"ok":false}` shape.
pub fn events_router(path: &str, adapter: SlackAdapter, signing_secret: String) -> Router {
    let state = EventsState {
        adapter,
        secret: SigningSecret::from(signing_secret),
    };
    Router::new()
        .route(path, post(handle_events))
        .layer(DefaultBodyLimit::disable())
        .with_state(state)
}

async fn handle_events(
    State(state): State<EventsState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let (status, value) = handle_request(&state, &headers, &body, now_unix()).await;
    (status, Json(value)).into_response()
}

fn now_unix() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs() as i64)
        .unwrap_or(0)
}

fn ok() -> Value {
    json!({"ok": true})
}

fn fail() -> Value {
    json!({"ok": false})
}

/// Exactly one header value, parsed as visible text.
fn single_header<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    let mut values = headers.get_all(name).iter();
    let value = values.next()?;
    if values.next().is_some() {
        return None;
    }
    value.to_str().ok()
}

/// Decimal request timestamp; the raw header text (not this parsed
/// value) feeds the signed base string.
pub fn parse_slack_timestamp(raw: &str) -> Option<i64> {
    if raw.is_empty() || !raw.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    raw.parse::<i64>().ok()
}

/// Absolute skew within [`MAX_SKEW_SECS`] in both directions.
pub fn timestamp_within_skew(ts: i64, now_unix: i64) -> bool {
    ts.abs_diff(now_unix) <= MAX_SKEW_SECS as u64
}

fn hex_val(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        _ => None,
    }
}

/// `64 lowercase hex digits` → 32 bytes. Uppercase and `0x` shapes
/// fail: the wire contract names lowercase only.
fn decode_64_lower_hex(hex: &str) -> Option<[u8; 32]> {
    let bytes = hex.as_bytes();
    if bytes.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    for (i, pair) in bytes.chunks_exact(2).enumerate() {
        out[i] = (hex_val(pair[0])? << 4) | hex_val(pair[1])?;
    }
    Some(out)
}

/// Constant-time HMAC-SHA256 check over the raw body. The base string
/// is `v0:<timestamp as presented>:<raw body>`; the header must read
/// `v0=<64 lowercase hex digits>`.
pub fn verify_slack_signature(secret: &[u8], ts_raw: &str, body: &[u8], signature: &str) -> bool {
    let hex = match signature.strip_prefix("v0=") {
        Some(hex) => hex,
        None => return false,
    };
    let expected = match decode_64_lower_hex(hex) {
        Some(expected) => expected,
        None => return false,
    };
    let Ok(mut mac) = Hmac::<Sha256>::new_from_slice(secret) else {
        return false;
    };
    mac.update(b"v0:");
    mac.update(ts_raw.as_bytes());
    mac.update(b":");
    mac.update(body);
    mac.verify_slice(&expected).is_ok()
}

fn is_json_content(headers: &HeaderMap) -> bool {
    headers
        .get(CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| {
            value
                .split(';')
                .next()
                .is_some_and(|mime| mime.trim().eq_ignore_ascii_case("application/json"))
        })
}

/// The testable request core: raw bytes are length-capped, then the
/// HMAC is verified over the untouched bytes before any JSON parsing.
/// Returns the status and the exact JSON body to answer with.
pub(crate) async fn handle_request(
    state: &EventsState,
    headers: &HeaderMap,
    body: &[u8],
    now_unix: i64,
) -> (StatusCode, Value) {
    if body.len() > MAX_BODY_BYTES {
        return (StatusCode::PAYLOAD_TOO_LARGE, fail());
    }
    let Some(ts_raw) = single_header(headers, "x-slack-request-timestamp") else {
        return (StatusCode::BAD_REQUEST, fail());
    };
    let Some(signature) = single_header(headers, "x-slack-signature") else {
        return (StatusCode::BAD_REQUEST, fail());
    };
    let Some(ts) = parse_slack_timestamp(ts_raw) else {
        return (StatusCode::BAD_REQUEST, fail());
    };
    if !timestamp_within_skew(ts, now_unix) {
        return (StatusCode::UNAUTHORIZED, fail());
    }
    if !verify_slack_signature(state.secret.expose(), ts_raw, body, signature) {
        return (StatusCode::UNAUTHORIZED, fail());
    }
    if !is_json_content(headers) {
        return (StatusCode::BAD_REQUEST, fail());
    }
    // `from_slice` rejects trailing data past the JSON value.
    let payload: Value = match serde_json::from_slice(body) {
        Ok(value) => value,
        Err(_) => return (StatusCode::BAD_REQUEST, fail()),
    };
    if !payload.is_object() {
        return (StatusCode::BAD_REQUEST, fail());
    }
    match payload.get("type").and_then(Value::as_str) {
        // The accepted challenge echo answers only verified requests.
        Some("url_verification") => match payload.get("challenge") {
            Some(Value::String(challenge)) if challenge.len() <= MAX_CHALLENGE_BYTES => {
                (StatusCode::OK, json!({"challenge": challenge}))
            }
            _ => (StatusCode::BAD_REQUEST, fail()),
        },
        Some("event_callback") => match state.adapter.offer_payload(&payload) {
            Ok(None) => (StatusCode::OK, ok()),
            Ok(Some(settled)) => match tokio::time::timeout(SETTLE_TIMEOUT, settled).await {
                Ok(Ok(true)) => (StatusCode::OK, ok()),
                _ => (StatusCode::SERVICE_UNAVAILABLE, fail()),
            },
            Err(SlackIngressError::Invalid) => (StatusCode::BAD_REQUEST, fail()),
            Err(SlackIngressError::ForeignTeam) => (StatusCode::FORBIDDEN, fail()),
            Err(SlackIngressError::Unavailable) => (StatusCode::SERVICE_UNAVAILABLE, fail()),
        },
        // Verified but unhandled envelopes are acknowledged without
        // enqueue, like Socket Mode's catch-all ack.
        _ => (StatusCode::OK, ok()),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::{SystemTime, UNIX_EPOCH};

    use axum::http::{HeaderMap, StatusCode};
    use hmac::{Hmac, KeyInit, Mac};
    use serde_json::json;
    use sha2::Sha256;

    use super::*;
    use crate::adapter::{SlackConfig, SlackLive, SlackMode};

    fn now_unix() -> i64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock before epoch")
            .as_secs() as i64
    }

    fn live(team: &str) -> SlackLive {
        SlackLive {
            mode: SlackMode::Events,
            team: team.to_owned(),
            checkpoint: std::path::PathBuf::from("slack-test.json"),
            require_mention: false,
            thread_require_mention: false,
            strict_mention: false,
            ignore_other_user_mentions: false,
            thread_followup_silence: false,
            disable_dms: false,
            reply_in_thread: true,
            dm_top_level_threads_as_sessions: true,
            allowed_channels: Vec::new(),
            ignored_channels: Vec::new(),
            free_response_channels: Vec::new(),
            require_mention_channels: Vec::new(),
            commands: Vec::new(),
        }
    }

    fn adapter_for(team: &str) -> SlackAdapter {
        let fake: Arc<dyn crate::transport::SlackTransport> =
            Arc::new(crate::transport::FakeTransport::new());
        let adapter = SlackAdapter::new(SlackConfig::for_test(), fake).with_live(live(team));
        adapter.set_bot_user_id("B0");
        adapter
    }

    fn state_for(team: &str, secret: &str) -> EventsState {
        EventsState {
            adapter: adapter_for(team),
            secret: SigningSecret::from(secret),
        }
    }

    fn sign(secret: &str, ts_raw: &str, body: &[u8]) -> String {
        let mut mac =
            Hmac::<Sha256>::new_from_slice(secret.as_bytes()).expect("hmac key accepts any length");
        mac.update(format!("v0:{ts_raw}:").as_bytes());
        mac.update(body);
        let bytes = mac.finalize().into_bytes();
        let mut out = String::with_capacity(67);
        out.push_str("v0=");
        for b in bytes {
            out.push_str(&format!("{b:02x}"));
        }
        out
    }

    fn headers(ts_raw: &str, signature: &str) -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert(
            "x-slack-request-timestamp",
            ts_raw.parse().expect("timestamp header value"),
        );
        headers.insert(
            "x-slack-signature",
            signature.parse().expect("signature header value"),
        );
        headers.insert("content-type", "application/json".parse().unwrap());
        headers
    }

    fn event_body(team: &str, ts: &str) -> Vec<u8> {
        serde_json::to_vec(&json!({
            "type": "event_callback",
            "team_id": team,
            "event_id": format!("Ev{ts}"),
            "event": {
                "type": "message",
                "channel": "C1",
                "user": "U1",
                "text": "hi",
                "ts": ts,
            },
        }))
        .expect("event body serializes")
    }

    #[tokio::test]
    async fn signed_challenge_checks_raw_bytes() {
        let state = state_for("T1", "fake-secret");
        let now = now_unix();
        let ts_raw = now.to_string();
        let body = serde_json::to_vec(&json!({
            "type": "url_verification",
            "challenge": "example",
        }))
        .expect("challenge body serializes");
        let signature = sign("fake-secret", &ts_raw, &body);

        let (status, value) =
            handle_request(&state, &headers(&ts_raw, &signature), &body, now).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(value, json!({"challenge": "example"}));

        let mut tampered = body.clone();
        tampered.push(b' ');
        let (status, value) =
            handle_request(&state, &headers(&ts_raw, &signature), &tampered, now).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        assert_eq!(value, json!({"ok": false}));
    }

    #[tokio::test]
    async fn stale_and_foreign_are_rejected() {
        let state = state_for("T1", "fake-secret");
        let now = now_unix();
        let body = serde_json::to_vec(&json!({
            "type": "url_verification",
            "challenge": "example",
        }))
        .expect("challenge body serializes");

        for skew in [-301, 301] {
            let ts_raw = (now + skew).to_string();
            let signature = sign("fake-secret", &ts_raw, &body);
            let (status, value) =
                handle_request(&state, &headers(&ts_raw, &signature), &body, now).await;
            assert_eq!(status, StatusCode::UNAUTHORIZED, "skew {skew}");
            assert_eq!(value, json!({"ok": false}), "skew {skew}");
        }

        let ts_raw = now.to_string();
        let foreign = event_body("T2", "1.000001");
        let signature = sign("fake-secret", &ts_raw, &foreign);
        let (status, value) =
            handle_request(&state, &headers(&ts_raw, &signature), &foreign, now).await;
        assert_eq!(status, StatusCode::FORBIDDEN);
        assert_eq!(value, json!({"ok": false}));
    }

    #[tokio::test]
    async fn full_ingress_retries() {
        let state = state_for("T1", "fake-secret");
        let now = now_unix();
        let mut held = Vec::new();
        for i in 1..=256 {
            let ts = format!("1.{i:06}");
            let payload: Value = serde_json::from_slice(&event_body("T1", &ts)).unwrap();
            match state.adapter.offer_payload(&payload) {
                Ok(Some(rx)) => held.push(rx),
                other => panic!("fill {i} must admit, got {}", other.is_ok()),
            }
        }
        let ts_raw = now.to_string();
        let body = event_body("T1", "2.000001");
        let signature = sign("fake-secret", &ts_raw, &body);
        let (status, value) =
            handle_request(&state, &headers(&ts_raw, &signature), &body, now).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(value, json!({"ok": false}));
        drop(held);
    }
}
