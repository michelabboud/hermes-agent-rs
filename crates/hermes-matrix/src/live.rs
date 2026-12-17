//! Live homeserver client (Cargo feature `live`): the Matrix
//! Client-Server API over `reqwest`.
//!
//! `connect` validates the homeserver and token, then resolves the
//! account via `GET /_matrix/client/v3/account/whoami` (the same
//! token-identity resolution the Python adapter performs). Sending is
//! `PUT /_matrix/client/v3/rooms/{roomId}/send/m.room.message/{txnId}`
//! with `m.relates_to` reply metadata and `m.mentions`, returning the
//! server's `event_id` as the receipt. Permanent-auth classification
//! ports Python `adapter_sync.py`: errcodes `m_unknown_token` /
//! `m_missing_token` / `m_forbidden`, or HTTP 401/403, are permanent;
//! everything else (5xx, timeouts, garbled bodies) is transient.
//!
//! Why not `matrix-sdk`? Verified at implementation time (latest stable
//! 0.20.0 on crates.io): adding it to this graph fails resolution with
//! `libsqlite3-sys` `links = "sqlite3"` conflicts — matrix-sdk-sqlite
//! needs libsqlite3-sys 0.39 (rusqlite 0.41) while hermes-store pins
//! rusqlite 0.43 (libsqlite3-sys 0.40), and Cargo allows only one
//! `links` version per graph. Consequences, stated plainly:
//! - No vodozemac E2EE: this client sends plaintext events only. Encrypted
//!   rooms will show as undecryptable placeholders to other clients.
//! - No sync loop: inbound sync/pickling is caller/integrator work.
//!
//! Swapping this module for a matrix-sdk implementation behind the same
//! [`MatrixClient`] seam is the follow-up once the root aligns rusqlite.
//!
//! The access token is never logged, Debug-formatted, or included in
//! error strings (error bodies are scrubbed of it defensively).

use crate::client::{MatrixClient, MatrixClientError, SendRequest};
use crate::config::validate_homeserver_url;
use async_trait::async_trait;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// Errcodes that permanently require re-authentication (Python
/// `_MATRIX_PERMANENT_ERRCODES` in `adapter_sync.py`).
const PERMANENT_AUTH_ERRCODES: &[&str] = &["m_unknown_token", "m_missing_token", "m_forbidden"];

/// Connect-time failure (validation or whoami). Messages never contain
/// credentials.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum LiveConnectError {
    /// Homeserver URL failed validation.
    #[error("invalid homeserver URL: {0}")]
    InvalidHomeserver(String),
    /// Access token was empty.
    #[error("empty matrix access token")]
    EmptyToken,
    /// whoami failed (permanent auth failures say so explicitly).
    #[error("cannot resolve matrix identity: {0}")]
    Whoami(String),
    /// whoami response did not contain a usable `user_id`.
    #[error("malformed whoami response: {0}")]
    MalformedWhoami(String),
    /// Transport failure before any HTTP response.
    #[error("transport error: {0}")]
    Transport(String),
}

/// [`MatrixClient`] backed by a live homeserver over HTTPS.
pub struct LiveMatrixClient {
    http: reqwest::Client,
    homeserver_url: String,
    access_token: String,
    own_user_id: String,
    txn_counter: AtomicU64,
}

impl std::fmt::Debug for LiveMatrixClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LiveMatrixClient")
            .field("homeserver_url", &self.homeserver_url)
            .field("own_user_id", &self.own_user_id)
            .field("access_token", &"[redacted]")
            .finish_non_exhaustive()
    }
}

impl LiveMatrixClient {
    /// Validate inputs and resolve the token's identity via whoami.
    /// No request is made when validation fails.
    pub async fn connect(
        homeserver_url: &str,
        access_token: &str,
    ) -> Result<Self, LiveConnectError> {
        let homeserver_url = validate_homeserver_url(homeserver_url)
            .map_err(|_| LiveConnectError::InvalidHomeserver(homeserver_url.to_owned()))?;
        if access_token.trim().is_empty() {
            return Err(LiveConnectError::EmptyToken);
        }
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(30))
            .build()
            .map_err(|e| LiveConnectError::Transport(e.to_string()))?;

        let url = format!("{homeserver_url}/_matrix/client/v3/account/whoami");
        let response = http
            .get(&url)
            .bearer_auth(access_token)
            .send()
            .await
            .map_err(|e| LiveConnectError::Transport(redact(&e.to_string(), access_token)))?;
        let status = response.status();
        let body_text = response.text().await.unwrap_or_default();
        if !status.is_success() {
            let errcode = parse_errcode(&body_text);
            let detail = if is_permanent_auth(status.as_u16(), errcode.as_deref()) {
                format!(
                    "permanent authentication failure (HTTP {status}): {}",
                    errcode.as_deref().unwrap_or("no errcode")
                )
            } else {
                format!(
                    "homeserver returned HTTP {status}: {}",
                    truncate(&redact(&body_text, access_token), 300)
                )
            };
            return Err(LiveConnectError::Whoami(detail));
        }
        let body: serde_json::Value = serde_json::from_str(&body_text)
            .map_err(|e| LiveConnectError::MalformedWhoami(e.to_string()))?;
        let own_user_id = parse_whoami_user_id(&body)
            .ok_or_else(|| LiveConnectError::MalformedWhoami("missing user_id".to_owned()))?;

        Ok(Self {
            http,
            homeserver_url,
            access_token: access_token.to_owned(),
            own_user_id,
            txn_counter: AtomicU64::new(1),
        })
    }

    /// The user id resolved from the access token at connect time.
    pub fn own_user_id(&self) -> &str {
        &self.own_user_id
    }

    /// Homeserver base URL in use (never contains credentials).
    pub fn homeserver_url(&self) -> &str {
        &self.homeserver_url
    }

    fn next_txn_id(&self) -> String {
        let n = self.txn_counter.fetch_add(1, Ordering::SeqCst);
        let millis = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        format!("hermes-{}-{millis}-{n}", self.own_user_id)
    }
}

/// Serialized `m.room.message` content for an ordinary send:
/// plain `m.in_reply_to` relation only when the request carries an
/// explicit reply anchor.
pub(crate) fn room_message_content(request: &SendRequest) -> serde_json::Value {
    let mut content = serde_json::json!({
        "msgtype": "m.text",
        "body": request.body,
    });
    if let Some(formatted) = &request.formatted_html {
        content["format"] = serde_json::json!("org.matrix.custom.html");
        content["formatted_body"] = serde_json::json!(formatted);
    }
    if let Some(reply_to) = &request.reply_to_event_id {
        content["m.relates_to"] = serde_json::json!({
            "m.in_reply_to": { "event_id": reply_to }
        });
    }
    if !request.mentions.is_empty() {
        content["m.mentions"] = serde_json::json!({
            "user_ids": request.mentions
        });
    }
    content
}

/// Serialized `m.room.message` content for a thread send. The
/// `m.thread` root and the `m.in_reply_to` anchor stay distinct:
/// the anchor is the request's explicit reply when present,
/// otherwise the thread root itself (Plan 02 M1).
pub(crate) fn thread_message_content(request: &SendRequest, root: &str) -> serde_json::Value {
    let mut content = room_message_content(request);
    let anchor = request.reply_to_event_id.as_deref().unwrap_or(root);
    content["m.relates_to"] = serde_json::json!({
        "rel_type": "m.thread",
        "event_id": root,
        "is_falling_back": true,
        "m.in_reply_to": { "event_id": anchor },
    });
    content
}

#[async_trait]
impl MatrixClient for LiveMatrixClient {
    async fn send_room_message(&self, request: &SendRequest) -> Result<String, MatrixClientError> {
        // Validate with the port's own id parser first: malformed ids are
        // a client-input problem, reported without any network call.
        crate::ids::RoomId::parse_room_id(&request.room_id)
            .map_err(|e| MatrixClientError::Transport(format!("invalid room id: {e}")))?;
        self.send_message_content(&request.room_id, room_message_content(request))
            .await
    }

    async fn send_thread_message(
        &self,
        request: &SendRequest,
        root: &str,
    ) -> Result<String, MatrixClientError> {
        crate::ids::RoomId::parse_room_id(&request.room_id)
            .map_err(|e| MatrixClientError::Transport(format!("invalid room id: {e}")))?;
        crate::ids::EventId::parse(root)
            .map_err(|e| MatrixClientError::Transport(format!("invalid thread root id: {e}")))?;
        if let Some(anchor) = &request.reply_to_event_id {
            crate::ids::EventId::parse(anchor).map_err(|e| {
                MatrixClientError::Transport(format!("invalid reply anchor id: {e}"))
            })?;
        }
        self.send_message_content(&request.room_id, thread_message_content(request, root))
            .await
    }
}

impl LiveMatrixClient {
    async fn send_message_content(
        &self,
        room_id: &str,
        content: serde_json::Value,
    ) -> Result<String, MatrixClientError> {
        let url = format!(
            "{}/_matrix/client/v3/rooms/{}/send/m.room.message/{}",
            self.homeserver_url,
            percent_encode_path_segment(room_id),
            percent_encode_path_segment(&self.next_txn_id())
        );
        let response = self
            .http
            .put(&url)
            .bearer_auth(&self.access_token)
            .json(&content)
            .send()
            .await
            .map_err(|e| {
                MatrixClientError::Transport(redact(&e.to_string(), &self.access_token))
            })?;
        let status = response.status();
        let body_text = response.text().await.unwrap_or_default();
        if !status.is_success() {
            return Err(map_http_error(
                status.as_u16(),
                &body_text,
                room_id,
                &self.access_token,
            ));
        }
        let body: serde_json::Value = serde_json::from_str(&body_text)
            .map_err(|e| MatrixClientError::Transport(format!("malformed send response: {e}")))?;
        body.get("event_id")
            .and_then(serde_json::Value::as_str)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .ok_or_else(|| {
                MatrixClientError::Transport("send response missing event_id".to_owned())
            })
    }
}

/// Map a non-2xx homeserver response onto a [`MatrixClientError`],
/// porting the Python permanent-auth classification.
fn map_http_error(status: u16, body: &str, room_id: &str, access_token: &str) -> MatrixClientError {
    let errcode = parse_errcode(body);
    if is_permanent_auth(status, errcode.as_deref()) {
        return MatrixClientError::Unavailable(format!(
            "permanent authentication failure (HTTP {status}): {}",
            errcode.as_deref().unwrap_or("no errcode")
        ));
    }
    match status {
        404 => MatrixClientError::UnknownRoom(room_id.to_owned()),
        403 => MatrixClientError::RoomNotJoined(room_id.to_owned()),
        _ => MatrixClientError::Transport(format!(
            "homeserver returned HTTP {status}: {}",
            truncate(&redact(body, access_token), 300)
        )),
    }
}

/// Permanent auth iff errcode is a known token errcode or status is
/// 401/403 — classified on structured signals only, never substrings of
/// an error body (Python `adapter_sync.py` rationale).
fn is_permanent_auth(status: u16, errcode: Option<&str>) -> bool {
    if matches!(status, 401 | 403) {
        return true;
    }
    errcode.is_some_and(|code| {
        PERMANENT_AUTH_ERRCODES
            .iter()
            .any(|known| known.eq_ignore_ascii_case(code))
    })
}

/// Extract `errcode` from a Matrix error JSON body, if present.
fn parse_errcode(body: &str) -> Option<String> {
    serde_json::from_str::<serde_json::Value>(body)
        .ok()?
        .get("errcode")?
        .as_str()
        .map(ToOwned::to_owned)
}

/// Extract `user_id` from a whoami response body.
fn parse_whoami_user_id(body: &serde_json::Value) -> Option<String> {
    body.get("user_id")
        .and_then(serde_json::Value::as_str)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
}

/// Percent-encode one URL path segment (everything except RFC 3986
/// unreserved characters), as Matrix room/event ids require (`!`, `:`, `$`).
fn percent_encode_path_segment(segment: &str) -> String {
    let mut out = String::with_capacity(segment.len());
    for byte in segment.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' => {
                out.push(byte as char)
            }
            _ => out.push_str(&format!("%{byte:02X}")),
        }
    }
    out
}

/// Scrub a credential if a downstream error echoes it.
fn redact(message: &str, secret: &str) -> String {
    if secret.is_empty() {
        message.to_owned()
    } else {
        message.replace(secret, "[redacted]")
    }
}

fn truncate(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        s.to_owned()
    } else {
        let mut out: String = s.chars().take(max_chars).collect();
        out.push('…');
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn path_segment_encoding() {
        assert_eq!(
            percent_encode_path_segment("!room:hs.example"),
            "%21room%3Ahs.example"
        );
        assert_eq!(percent_encode_path_segment("$ev-1:x"), "%24ev-1%3Ax");
        assert_eq!(percent_encode_path_segment("plain-._~1"), "plain-._~1");
        assert_eq!(percent_encode_path_segment("a b/c"), "a%20b%2Fc");
        assert_eq!(percent_encode_path_segment("é"), "%C3%A9");
    }

    #[test]
    fn permanent_auth_classification() {
        // Structured errcode signals.
        assert!(is_permanent_auth(401, None));
        assert!(is_permanent_auth(403, None));
        assert!(is_permanent_auth(400, Some("m_unknown_token")));
        assert!(is_permanent_auth(401, Some("M_MISSING_TOKEN")));
        assert!(is_permanent_auth(403, Some("m_forbidden")));
        // Transient: 5xx and unrelated errcodes, even if digits appear in
        // an HTML error page (the Python adapter_sync cautionary case).
        assert!(!is_permanent_auth(502, None));
        assert!(!is_permanent_auth(503, Some("m_limit_exceeded")));
        assert!(!is_permanent_auth(429, Some("m_throttled")));
        assert!(!is_permanent_auth(404, Some("m_not_found")));
    }

    #[test]
    fn http_error_mapping() {
        let e = map_http_error(401, r#"{"errcode":"m_unknown_token"}"#, "!r:x", "tok");
        assert!(matches!(e, MatrixClientError::Unavailable(_)), "{e}");
        let e = map_http_error(404, r#"{"errcode":"m_not_found"}"#, "!r:x", "tok");
        assert_eq!(e, MatrixClientError::UnknownRoom("!r:x".to_owned()));
        let e = map_http_error(500, "<html>1403.2 svg</html>", "!r:x", "tok");
        assert!(matches!(e, MatrixClientError::Transport(_)), "{e}");
        // Token echoed by a hostile/buggy homeserver body is scrubbed.
        let e = map_http_error(500, "your token tok was rejected", "!r:x", "tok");
        match &e {
            MatrixClientError::Transport(m) => {
                assert!(!m.contains(" tok "), "{m}");
                assert!(m.contains("[redacted]"), "{m}");
            }
            other => panic!("expected Transport, got {other:?}"),
        }
    }

    #[test]
    fn errcode_and_whoami_parsing() {
        assert_eq!(
            parse_errcode(r#"{"errcode":"m_rate_limited","error":"x"}"#).as_deref(),
            Some("m_rate_limited")
        );
        assert_eq!(parse_errcode("not json"), None);
        assert_eq!(parse_errcode("{}"), None);
        let whoami: serde_json::Value =
            serde_json::from_str(r#"{"user_id":"@bot:hs.example","device_id":"DEV"}"#).unwrap();
        assert_eq!(
            parse_whoami_user_id(&whoami).as_deref(),
            Some("@bot:hs.example")
        );
        assert_eq!(parse_whoami_user_id(&serde_json::json!({})), None);
        assert_eq!(
            parse_whoami_user_id(&serde_json::json!({"user_id":""})),
            None
        );
    }

    #[tokio::test]
    async fn connect_validates_before_network() {
        // Bad URL and empty token fail locally, in that order, offline.
        assert!(matches!(
            LiveMatrixClient::connect("not a url", "tok").await,
            Err(LiveConnectError::InvalidHomeserver(_))
        ));
        assert!(matches!(
            LiveMatrixClient::connect("https://hs.example", "").await,
            Err(LiveConnectError::EmptyToken)
        ));
        assert!(matches!(
            LiveMatrixClient::connect("https://hs.example", "  ").await,
            Err(LiveConnectError::EmptyToken)
        ));
    }

    fn thread_request(reply_to: Option<&str>) -> SendRequest {
        SendRequest {
            room_id: "!room:hs.example".to_owned(),
            body: "hello".to_owned(),
            formatted_html: Some("hello".to_owned()),
            reply_to_event_id: reply_to.map(ToOwned::to_owned),
            mentions: vec![],
        }
    }

    #[test]
    fn thread_root_and_reply_anchor_are_distinct() {
        let content = thread_message_content(&thread_request(Some("$m:x")), "$r:x");
        assert_eq!(content["msgtype"], "m.text");
        assert_eq!(content["m.relates_to"]["rel_type"], "m.thread");
        assert_eq!(content["m.relates_to"]["event_id"], "$r:x");
        assert_eq!(content["m.relates_to"]["is_falling_back"], true);
        assert_eq!(content["m.relates_to"]["m.in_reply_to"]["event_id"], "$m:x");
        assert!(content.get("m.mentions").is_none());
    }

    #[test]
    fn thread_anchor_defaults_to_root_when_no_explicit_reply() {
        let content = thread_message_content(&thread_request(None), "$r:x");
        assert_eq!(content["m.relates_to"]["m.in_reply_to"]["event_id"], "$r:x");
        assert_eq!(content["m.relates_to"]["event_id"], "$r:x");
    }

    #[test]
    fn room_message_content_keeps_legacy_shape() {
        let mut req = thread_request(Some("$m:x"));
        req.mentions = vec!["@alice:example.org".to_owned()];
        let content = room_message_content(&req);
        assert_eq!(
            content["m.relates_to"],
            serde_json::json!({"m.in_reply_to": {"event_id": "$m:x"}})
        );
        assert_eq!(
            content["m.mentions"],
            serde_json::json!({"user_ids": ["@alice:example.org"]})
        );
        let plain = room_message_content(&thread_request(None));
        assert!(plain.get("m.relates_to").is_none());
        assert!(plain.get("m.mentions").is_none());
    }

    #[test]
    fn redact_scrubs_secrets() {
        assert_eq!(
            redact("a SECRET b SECRET", "SECRET"),
            "a [redacted] b [redacted]"
        );
        assert_eq!(redact("clean", ""), "clean");
    }
}
