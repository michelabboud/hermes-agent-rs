//! WhatsApp (Baileys) bridge *client*, a port of the client side of
//! upstream `plugins/platforms/whatsapp/adapter.py`.
//!
//! The WhatsApp Web session itself lives in the operator-run Node.js
//! bridge (`scripts/whatsapp-bridge/bridge.js` upstream); this module
//! is the Rust client for its local HTTP API, exactly like the Signal
//! adapter is the client for signal-cli:
//!
//! - `GET /auth-proof` (`X-Hermes-Bridge-Challenge` →
//!   `authProof = HMAC-SHA256(token, challenge)`) proves the listener
//!   holds the per-session bridge token before the token is sent.
//! - `GET /health` with `Authorization: Bearer <token>`.
//! - `POST /send {chatId, message, replyTo?}` → `{messageId}`;
//!   `POST /send-media`, `/send-poll`, `/send-location`, `/edit`,
//!   `/typing`, `/read` follow the same shape.
//! - `GET /messages` drains queued inbound bridge messages
//!   (`{chatId, body, senderId, senderName, messageId, isGroup,
//!   mediaType, hasMedia, …}` plus `session_health` /
//!   `delivery_status` control events, which are skipped here).
//!
//! Named refusals (never silently faked):
//! - Bridge *provisioning* (installing `node_modules`, spawning or
//!   adopting the Node process, pidfile/port ownership, QR pairing)
//!   is operator-run upstream and is NOT ported. See
//!   [`BRIDGE_PROVISIONING_REFUSAL`]. Without a running bridge at the
//!   configured URL, every call fails loudly with the transport error.
//! - Inbound media download/quoted-media resolution, text-debounce
//!   batching, and the spoken-mention STT gate are gateway concerns
//!   with no F3a field; media messages surface with their body text.
//! - Session-desync degradation lifecycle (`session_health` events)
//!   is skipped, not hidden: those control events never enter the
//!   inbox as chat messages.

use crate::common::{
    Inbox, bearer_header, chunk_text, constant_time_eq, json_str, malformed, now_unix_secs,
    trim_base_url,
};
use crate::transport::{
    HttpRequest, HttpResponse, HttpTransport, TransportError, ensure_success_with_token,
    scrub_text_credentials, transport_error,
};
use hermes_gateway::{
    AdapterError, InboundMessage, OutboundMessage, PlatformAdapter, ReceiptId, sign_hmac_sha256_hex,
};
use serde_json::{Value, json};
use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// Platform id for this adapter (upstream plugin name).
pub const PLATFORM: &str = "whatsapp";

/// Upstream default bridge port (used only when the operator pins
/// `bridge_port` in config; never assumed silently — see
/// [`WhatsAppConfig::unavailable_reason`]).
pub const DEFAULT_BRIDGE_PORT: u16 = 3000;

/// Header carrying the verified bridge proof (HMAC-SHA256 of the
/// fresh challenge) on every authenticated request that follows a
/// successful [`WhatsAppAdapter::prove_bridge`], binding that request
/// to the challenge just proven; the follow-up is also pinned to the
/// addresses resolved for that proof cycle. The external Node bridge
/// does not verify this header (its protocol is fixed upstream), so
/// it is not a substitute for the proof-before-token check — see the
/// residual note on [`WhatsAppAdapter::prove_bridge`].
pub const PROOF_HEADER: &str = "X-Hermes-Bridge-Proof";

/// Bound on the replay seen-set of ingested bridge message ids
/// (FIFO eviction; see [`WhatsAppAdapter::ingest_bridge_message`]).
pub const MAX_SEEN_BRIDGE_IDS: usize = 1024;

/// Bounded FIFO seen-set of bridge message ids already ingested, so a
/// replayed or repeated `GET /messages` batch cannot queue the same
/// inbound message twice within the bound.
#[derive(Default)]
struct SeenBridgeIds {
    order: VecDeque<String>,
    set: HashSet<String>,
}

impl SeenBridgeIds {
    /// Record `id`; returns `true` when it was not already present.
    fn remember(&mut self, id: &str) -> bool {
        if !self.set.insert(id.to_owned()) {
            return false;
        }
        self.order.push_back(id.to_owned());
        while self.order.len() > MAX_SEEN_BRIDGE_IDS {
            if let Some(oldest) = self.order.pop_front() {
                self.set.remove(&oldest);
            }
        }
        true
    }
}

/// Named refusal: the Node bridge is operator-provisioned.
pub const BRIDGE_PROVISIONING_REFUSAL: &str = "whatsapp_bridge_not_provisioned: \
    the Node.js Baileys bridge (scripts/whatsapp-bridge/bridge.js upstream) \
    is operator-run and is not spawned by this adapter; start it yourself \
    (the upstream `hermes whatsapp` pairing flow) and point bridge_url / \
    bridge_port + bridge_token at it via WhatsAppConfig";

fn nonempty(value: &Option<String>) -> Option<String> {
    value
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
}

/// Refuse a configured bridge origin that would expose the bearer
/// token in cleartext to a non-loopback listener, or that smuggles
/// credentials/query/fragment in the URL itself. The refusal text
/// never echoes the configured URL (it may carry credentials).
/// Allowed: `https` (any host), or `http` on a loopback host
/// (`127.0.0.0/8`, `::1`, `localhost`).
fn bridge_origin_refusal(base_url: &str) -> Option<String> {
    let refuse = |why: &str| {
        Some(format!(
            "whatsapp bridge_url refused ({why}): use https, or http on a \
             loopback host (127.0.0.0/8, ::1, localhost); credentials, \
             query, or fragment in the bridge URL are refused"
        ))
    };
    if base_url.contains('?') || base_url.contains('#') {
        return refuse("query or fragment present");
    }
    let Some((scheme, authority)) = base_url.split_once("://") else {
        return refuse("missing scheme");
    };
    let authority = authority.split('/').next().unwrap_or("");
    if authority.is_empty() {
        return refuse("missing host");
    }
    if authority.contains('@') {
        return refuse("credentials in URL");
    }
    let scheme = scheme.to_ascii_lowercase();
    if scheme == "https" {
        return None;
    }
    if scheme != "http" {
        return refuse("scheme is neither https nor http");
    }
    let host = match authority.strip_prefix('[') {
        Some(rest) => rest.split(']').next().unwrap_or(""),
        None => authority.split(':').next().unwrap_or(""),
    };
    let loopback = host.eq_ignore_ascii_case("localhost")
        || host
            .parse::<std::net::IpAddr>()
            .map(|ip| ip.is_loopback())
            .unwrap_or(false);
    if loopback {
        None
    } else {
        refuse("http bridge origin is not loopback")
    }
}

/// Fresh bridge challenge: 24 CSPRNG bytes, base64url-no-pad — the
/// exact shape of upstream `secrets.token_urlsafe(24)`. Fails closed:
/// no fallback to a time-derived nonce when the OS RNG is unavailable.
fn bridge_challenge() -> Result<String, AdapterError> {
    use base64::Engine as _;
    let mut bytes = [0u8; 24];
    getrandom::fill(&mut bytes).map_err(|e| {
        AdapterError::Unavailable(format!(
            "whatsapp bridge challenge generation failed ({e}); refusing to \
             contact the bridge without a cryptographically random challenge"
        ))
    })?;
    Ok(base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(bytes))
}

/// DNS resolution seam for the bridge host: given the configured
/// host and port, return the candidate socket addresses. The
/// production default is std DNS (`ToSocketAddrs`); tests inject a
/// stub that flips its answer between calls to prove the
/// authenticated follow-up never re-resolves (see
/// [`WhatsAppAdapter::prove_bridge`]).
pub type BridgeResolver =
    Arc<dyn Fn(&str, u16) -> std::io::Result<Vec<std::net::SocketAddr>> + Send + Sync>;

/// Production resolver: std DNS, exactly once per proof cycle.
fn std_bridge_resolver() -> BridgeResolver {
    Arc::new(|host, port| {
        use std::net::ToSocketAddrs as _;
        (host, port).to_socket_addrs().map(|iter| iter.collect())
    })
}

/// A successful bridge proof plus the addresses resolved for that
/// proof cycle. The authenticated follow-up is pinned to `addrs`
/// (see [`HttpRequest::connect_addrs`]); a new cycle re-proofs and
/// re-resolves.
struct ProvenBridge {
    proof: String,
    addrs: Vec<std::net::SocketAddr>,
}

/// Host and port of the configured bridge base URL (already
/// origin-checked by [`WhatsAppConfig::unavailable_reason`]: no
/// credentials, query, or fragment). Scheme-default ports apply
/// when the URL omits one.
fn bridge_host_port(base_url: &str) -> Option<(String, u16)> {
    let url = reqwest::Url::parse(base_url).ok()?;
    let raw_host = url.host_str().filter(|h| !h.is_empty())?;
    let host = raw_host
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(raw_host)
        .to_owned();
    let port = url.port_or_known_default()?;
    Some((host, port))
}

/// WhatsApp bridge client configuration. The base URL and per-session
/// bridge token arrive here from the integration stage; nothing is
/// read from the environment.
#[derive(Debug, Clone, Default)]
pub struct WhatsAppConfig {
    /// Full bridge base URL, e.g. `http://127.0.0.1:3000`.
    pub bridge_url: Option<String>,
    /// Bridge port on loopback (upstream default
    /// [`DEFAULT_BRIDGE_PORT`]); used when `bridge_url` is unset.
    pub bridge_port: Option<u16>,
    /// Per-session bridge token (the `.bridge-token` file beside the
    /// bridge session upstream), injected by the integration stage.
    pub bridge_token: Option<String>,
}

impl WhatsAppConfig {
    /// `bridge_url` verbatim, else `http://127.0.0.1:<bridge_port>`,
    /// else empty (adapter reports unavailable).
    pub fn resolved_base_url(&self) -> String {
        if let Some(url) = nonempty(&self.bridge_url) {
            return trim_base_url(&url);
        }
        match self.bridge_port {
            Some(port) => format!("http://127.0.0.1:{port}"),
            None => String::new(),
        }
    }

    /// Human-readable reason the adapter cannot operate, if any.
    pub fn unavailable_reason(&self) -> Option<String> {
        if self.resolved_base_url().is_empty() {
            return Some(
                "whatsapp bridge_url/bridge_port is not set; no bridge \
                 address configured (and the bridge is never spawned here — \
                 see BRIDGE_PROVISIONING_REFUSAL)"
                    .to_owned(),
            );
        }
        if let Some(reason) = bridge_origin_refusal(&self.resolved_base_url()) {
            return Some(reason);
        }
        if nonempty(&self.bridge_token).is_none() {
            return Some(
                "whatsapp bridge_token is not set; inject the per-session \
                 bridge token via WhatsAppConfig.bridge_token"
                    .to_owned(),
            );
        }
        None
    }
}

/// Normalize an outbound target to a bridge-safe JID (port of
/// `gateway/whatsapp_identity.py::to_whatsapp_jid`): bare phones become
/// `<digits>@s.whatsapp.net`, `user:device@domain` collapses to
/// `user@domain`, anything else passes through unchanged so the bridge
/// surfaces a real error. Empty stays empty.
pub fn to_whatsapp_jid(value: &str) -> String {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let mut normalized = trimmed.to_owned();
    if normalized.contains(':') && normalized.contains('@') {
        let (prefix, domain) = normalized.split_once('@').expect("contains @");
        let user = prefix.split(':').next().unwrap_or(prefix);
        normalized = format!("{user}@{domain}");
    }
    if normalized.contains('@') {
        return normalized;
    }
    if is_bare_phone(&normalized) {
        let digits: String = normalized.chars().filter(|c| c.is_ascii_digit()).collect();
        if !digits.is_empty() {
            return format!("{digits}@s.whatsapp.net");
        }
    }
    normalized
}

fn is_bare_phone(value: &str) -> bool {
    // Upstream: ^\+?[\d\s().-]+$
    let rest = value.strip_prefix('+').unwrap_or(value);
    !rest.is_empty()
        && rest
            .chars()
            .all(|c| c.is_ascii_digit() || c.is_whitespace() || matches!(c, '(' | ')' | '.' | '-'))
}

/// Build a `/send` payload (upstream `send` per-chunk shape).
pub fn build_send_payload(chat_jid: &str, message: &str, reply_to: Option<&str>) -> Value {
    let mut payload = json!({ "chatId": chat_jid, "message": message });
    if let Some(reply_to) = reply_to.filter(|s| !s.trim().is_empty()) {
        payload["replyTo"] = json!(reply_to);
    }
    payload
}

/// Pure inbound normalisation for one drained bridge message
/// (upstream `_build_message_event` text path, minus media caching).
/// `session_health` / `delivery_status` control events and
/// senderless/contentless messages return `Ok(None)`; a missing
/// `chatId` also yields `None` (nothing dispatchable). Media-bearing
/// messages keep their body text (named refusal in the module docs).
pub fn parse_bridge_message(data: &Value) -> Result<Option<InboundMessage>, AdapterError> {
    let event = json_str(data, "event");
    if event == "session_health" || event == "delivery_status" {
        return Ok(None);
    }
    let chat_id = json_str(data, "chatId").trim().to_owned();
    if chat_id.is_empty() {
        return Ok(None);
    }
    let has_media = data
        .get("hasMedia")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let body = json_str(data, "body").to_owned();
    if body.trim().is_empty() && !has_media {
        return Ok(None);
    }
    let sender = {
        let raw = json_str(data, "senderId").trim().to_owned();
        if raw.is_empty() { chat_id.clone() } else { raw }
    };
    let timestamp = match data.get("timestamp") {
        Some(Value::Number(n)) => n.as_f64().unwrap_or(0.0),
        Some(Value::String(s)) => s.trim().parse::<f64>().unwrap_or(0.0),
        _ => 0.0,
    };
    let message_id = {
        let id = json_str(data, "messageId").trim().to_owned();
        if id.is_empty() { None } else { Some(id) }
    };
    Ok(Some(InboundMessage {
        platform: PLATFORM.to_owned(),
        chat_id,
        user_id: sender,
        text: body,
        message_id,
        timestamp: if timestamp > 0.0 {
            timestamp
        } else {
            now_unix_secs()
        },
    }))
}

/// WhatsApp bridge client over an injected [`HttpTransport`].
/// Inbound messages are queued via
/// [`WhatsAppAdapter::ingest_bridge_message`] or drained with
/// [`WhatsAppAdapter::poll_once`]; a background poll loop belongs to
/// gateway wiring, like Signal's SSE reader.
pub struct WhatsAppAdapter {
    transport: Arc<dyn HttpTransport>,
    config: WhatsAppConfig,
    resolver: BridgeResolver,
    inbox: Arc<Inbox>,
    closed: AtomicBool,
    seen_ids: Mutex<SeenBridgeIds>,
}

impl WhatsAppAdapter {
    /// Adapter over the given transport and config, resolving the
    /// bridge host with std DNS once per proof cycle.
    pub fn new(transport: Arc<dyn HttpTransport>, config: WhatsAppConfig) -> Self {
        Self::with_resolver(transport, config, std_bridge_resolver())
    }

    /// Adapter with an injected bridge-host resolver (the seam
    /// tests use to flip DNS answers between proof and send).
    pub fn with_resolver(
        transport: Arc<dyn HttpTransport>,
        config: WhatsAppConfig,
        resolver: BridgeResolver,
    ) -> Self {
        Self {
            transport,
            config,
            resolver,
            inbox: Arc::new(Inbox::default()),
            closed: AtomicBool::new(false),
            seen_ids: Mutex::new(SeenBridgeIds::default()),
        }
    }

    /// Shared inbox handle (for a future poll-loop task).
    pub fn inbox(&self) -> Arc<Inbox> {
        self.inbox.clone()
    }

    fn bridge_url(&self, path: &str) -> String {
        format!(
            "{}/{}",
            self.config.resolved_base_url(),
            path.trim_start_matches('/')
        )
    }

    fn token(&self) -> String {
        nonempty(&self.config.bridge_token).unwrap_or_default()
    }

    /// Authenticated request bound to the proof just verified: the
    /// bearer token plus [`PROOF_HEADER`] carrying that proof, so the
    /// follow-up request is tied to the challenge the listener
    /// answered, and pinned to the addresses resolved for that proof
    /// cycle so it dials the proven listener and no other (see
    /// [`WhatsAppAdapter::prove_bridge`] for the residual the fixed
    /// external bridge protocol leaves open).
    fn authed(&self, req: HttpRequest, proven: &ProvenBridge) -> HttpRequest {
        req.header("Authorization", bearer_header(&self.token()))
            .header(PROOF_HEADER, &proven.proof)
            .pinned(proven.addrs.clone())
    }

    /// Resolve the configured bridge host once for a proof cycle.
    /// Failure or an empty answer refuses the cycle before any
    /// request (proof included) leaves this process: without a
    /// pinned address there is nothing safe to dial.
    fn resolve_bridge_addrs(
        &self,
        host: &str,
        port: u16,
    ) -> Result<Vec<std::net::SocketAddr>, AdapterError> {
        match (self.resolver)(host, port) {
            Ok(addrs) if !addrs.is_empty() => Ok(addrs),
            Ok(_) => Err(AdapterError::Unavailable(
                "whatsapp bridge address resolution returned no addresses; \
                 refusing to contact the bridge without a pinned address \
                 (re-proof required)"
                    .to_owned(),
            )),
            Err(e) => Err(AdapterError::Unavailable(format!(
                "whatsapp bridge address resolution failed ({e}); refusing \
                 to contact the bridge without a pinned address \
                 (re-proof required)"
            ))),
        }
    }

    /// Scrub this adapter's bridge token (raw, percent-encoded, and
    /// URL-embedded forms) out of a surfaced error string. Applied
    /// to every transport/provider error this adapter returns, so a
    /// bridge echoing the token back cannot leak it into logs or
    /// print paths.
    fn scrub_adapter_error(&self, err: AdapterError) -> AdapterError {
        let token = self.token();
        if token.is_empty() {
            return err;
        }
        match err {
            AdapterError::Platform { platform, message } => AdapterError::Platform {
                platform,
                message: scrub_text_credentials(&message, &token),
            },
            AdapterError::Unavailable(reason) => {
                AdapterError::Unavailable(scrub_text_credentials(&reason, &token))
            }
            AdapterError::Malformed { platform, detail } => AdapterError::Malformed {
                platform,
                detail: scrub_text_credentials(&detail, &token),
            },
            other => other,
        }
    }

    /// Map a transport failure, scrubbed of this adapter's token.
    fn tx_err(&self, err: &TransportError) -> AdapterError {
        self.scrub_adapter_error(transport_error(PLATFORM, err))
    }

    /// [`ensure_success`] with this adapter's token scrubbed from
    /// any surfaced provider detail.
    fn ensure_ok(&self, resp: HttpResponse) -> Result<HttpResponse, AdapterError> {
        ensure_success_with_token(PLATFORM, resp, &self.token())
            .map_err(|e| self.scrub_adapter_error(e))
    }

    /// Normalise one drained bridge message and queue it when
    /// dispatchable. Returns the queued message. Replay protection:
    /// a message whose bridge `messageId` was already ingested
    /// (within the [`MAX_SEEN_BRIDGE_IDS`] FIFO bound) is dropped and
    /// returns `Ok(None)` instead of queueing a second copy.
    /// Messages without an id cannot be deduplicated and queue as
    /// before.
    pub fn ingest_bridge_message(
        &self,
        data: &Value,
    ) -> Result<Option<InboundMessage>, AdapterError> {
        let parsed = parse_bridge_message(data)?;
        if let Some(msg) = &parsed {
            if let Some(id) = &msg.message_id
                && !self.seen_ids.lock().expect("seen-ids lock").remember(id)
            {
                return Ok(None);
            }
            self.inbox.push(msg.clone());
        }
        Ok(parsed)
    }

    /// Prove the listener holds this session's bridge token
    /// (upstream `_authenticated_bridge_health`, proof half):
    /// `GET /auth-proof` carries only a fresh CSPRNG
    /// `X-Hermes-Bridge-Challenge` — never an `Authorization` header —
    /// and the reply's `authProof` must equal HMAC-SHA256(token,
    /// challenge) under an exact constant-time byte compare (upstream
    /// `hmac.compare_digest`; no case folding). Called before every
    /// authenticated request (`verify_bridge`, `post_bridge`,
    /// `poll_once`), so a replacement listener that bound the port
    /// first never receives the token. Upstream polls/sends carry no
    /// per-message sequence or nonce beyond this challenge, and
    /// neither does this client.
    ///
    /// Address pinning (H8): the bridge host is resolved exactly
    /// once per proof cycle, before the proof request, and both the
    /// proof and the authenticated follow-up dial only those captured
    /// addresses (see [`HttpRequest::connect_addrs`]; the production
    /// transport pins via `resolve_to_addrs` with proxies disabled,
    /// keeping the original host for `Host`/TLS SNI). A DNS answer
    /// that flips between proof and send therefore cannot redirect
    /// the bearer token: the follow-up either reaches the proven
    /// listener at the pinned address or fails. The next cycle
    /// re-proofs and re-resolves; a resolution that fails or comes
    /// back empty refuses the cycle before anything is sent.
    ///
    /// On success returns the verified proof (`authProof`, equal to
    /// HMAC-SHA256(token, challenge)) and the pinned addresses, so
    /// the caller can bind the follow-up authenticated request to
    /// this challenge via [`PROOF_HEADER`] and this address set
    /// (see [`WhatsAppAdapter::authed`]).
    ///
    /// Residual (honest bound): the external bridge
    /// (`scripts/whatsapp-bridge/bridge.js` upstream, not this repo)
    /// ignores [`PROOF_HEADER`], so it does not server-verify the
    /// one-time proof. Pinning closes the DNS-rebind gap between
    /// proof and authenticated request, but a replacement listener
    /// at the pinned address that answers the proof correctly
    /// (i.e. holds the token) is indistinguishable by construction.
    /// Eliminating the TOCTOU entirely needs bridge-side adoption
    /// upstream (verify `X-Hermes-Bridge-Proof` server-side) — named
    /// here, not claimed fixed.
    async fn prove_bridge(&self) -> Result<ProvenBridge, AdapterError> {
        if let Some(reason) = self.config.unavailable_reason() {
            return Err(AdapterError::Unavailable(reason));
        }
        let Some((host, port)) = bridge_host_port(&self.config.resolved_base_url()) else {
            return Err(AdapterError::Unavailable(
                "whatsapp bridge address resolution: could not parse the \
                 configured bridge host; refusing to contact the bridge \
                 without a pinned address (re-proof required)"
                    .to_owned(),
            ));
        };
        let addrs = self.resolve_bridge_addrs(&host, port)?;
        let challenge = bridge_challenge()?;
        let proof_req = HttpRequest::new("GET", self.bridge_url("auth-proof"))
            .header("X-Hermes-Bridge-Challenge", challenge.clone())
            .pinned(addrs.clone());
        let resp = self
            .transport
            .request(proof_req)
            .await
            .map_err(|e| self.tx_err(&e))?;
        if resp.status != 200 {
            return Err(AdapterError::Unavailable(format!(
                "whatsapp bridge auth-proof refused with HTTP {}; {BRIDGE_PROVISIONING_REFUSAL}",
                resp.status
            )));
        }
        let proof_body: Value = resp
            .json_value()
            .map_err(|e| malformed(PLATFORM, format!("auth-proof response is not JSON: {e}")))?;
        let proof = proof_body
            .get("authProof")
            .and_then(Value::as_str)
            .unwrap_or("");
        let expected = sign_hmac_sha256_hex(self.token().as_bytes(), challenge.as_bytes());
        if proof.is_empty() || !constant_time_eq(proof, &expected) {
            return Err(AdapterError::Unavailable(
                "whatsapp bridge auth-proof mismatch: listener does not hold this \
                 session's bridge token; refusing to send it"
                    .to_owned(),
            ));
        }
        Ok(ProvenBridge {
            proof: expected,
            addrs,
        })
    }

    /// Prove the listener first ([`WhatsAppAdapter::prove_bridge`]),
    /// then fetch `GET /health` with the bearer token. Returns the
    /// health JSON object on success.
    pub async fn verify_bridge(&self) -> Result<Value, AdapterError> {
        let proven = self.prove_bridge().await?;
        let health_req = self.authed(HttpRequest::new("GET", self.bridge_url("health")), &proven);
        let resp = self
            .transport
            .request(health_req)
            .await
            .map_err(|e| self.tx_err(&e))?;
        if resp.status != 200 {
            return Err(AdapterError::Unavailable(format!(
                "whatsapp bridge /health refused with HTTP {}",
                resp.status
            )));
        }
        Ok(resp.json_value().unwrap_or(Value::Null))
    }

    async fn post_bridge(&self, path: &str, payload: &Value) -> Result<ReceiptId, AdapterError> {
        // Prove the listener holds the token before any bearer POST.
        let proven = self.prove_bridge().await?;
        let req = self.authed(
            HttpRequest::new("POST", self.bridge_url(path)).json(payload),
            &proven,
        );
        let resp = self
            .transport
            .request(req)
            .await
            .map_err(|e| self.tx_err(&e))?;
        let resp = self.ensure_ok(resp)?;
        let data: Value = resp.json_value().unwrap_or(Value::Null);
        // Every `post_bridge` op (`send`, `send-media`, `send-poll`,
        // `send-location`) is receipt-bearing: the bridge ack must
        // carry `messageId`. A missing/blank id is a malformed ack —
        // never synthesize a timestamp receipt the bridge did not
        // issue.
        match data
            .get("messageId")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
        {
            Some(id) => Ok(id.trim().to_owned()),
            None => Err(malformed(
                PLATFORM,
                format!(
                    "bridge {path} acknowledgement missing messageId; \
                     refusing to synthesize a receipt the bridge did not issue"
                ),
            )),
        }
    }

    /// Send a media file natively through the bridge (`/send-media`).
    /// `file_path` is interpreted by the bridge host (upstream sends
    /// the local path verbatim).
    pub async fn send_media(
        &self,
        chat_id: &str,
        file_path: &str,
        media_type: &str,
        caption: Option<&str>,
        file_name: Option<&str>,
    ) -> Result<ReceiptId, AdapterError> {
        let mut payload = json!({
            "chatId": to_whatsapp_jid(chat_id),
            "filePath": file_path,
            "mediaType": media_type,
        });
        if let Some(caption) = caption.filter(|s| !s.trim().is_empty()) {
            payload["caption"] = json!(caption);
        }
        if let Some(file_name) = file_name.filter(|s| !s.trim().is_empty()) {
            payload["fileName"] = json!(file_name);
        }
        self.post_bridge("send-media", &payload).await
    }

    /// Send a native poll (`/send-poll`, upstream WhatsApp poll).
    pub async fn send_poll(
        &self,
        chat_id: &str,
        question: &str,
        options: &[String],
        selectable_count: usize,
    ) -> Result<ReceiptId, AdapterError> {
        let payload = json!({
            "chatId": to_whatsapp_jid(chat_id),
            "question": question,
            "options": options,
            "selectableCount": selectable_count,
        });
        self.post_bridge("send-poll", &payload).await
    }

    /// Send a location pin (`/send-location`).
    pub async fn send_location(
        &self,
        chat_id: &str,
        latitude: f64,
        longitude: f64,
        name: Option<&str>,
        address: Option<&str>,
    ) -> Result<ReceiptId, AdapterError> {
        let mut payload = json!({
            "chatId": to_whatsapp_jid(chat_id),
            "latitude": latitude,
            "longitude": longitude,
        });
        if let Some(name) = name.filter(|s| !s.trim().is_empty()) {
            payload["name"] = json!(name);
        }
        if let Some(address) = address.filter(|s| !s.trim().is_empty()) {
            payload["address"] = json!(address);
        }
        self.post_bridge("send-location", &payload).await
    }

    /// Drain one `GET /messages` batch from the bridge and queue every
    /// dispatchable message. Returns how many were queued. Control
    /// events (`session_health`, `delivery_status`) are counted out,
    /// never queued as chat text. The listener is proven first
    /// ([`WhatsAppAdapter::prove_bridge`]); on proof failure nothing
    /// polls and the token is never sent.
    pub async fn poll_once(&self) -> Result<usize, AdapterError> {
        let proven = self.prove_bridge().await?;
        let req = self.authed(
            HttpRequest::new("GET", self.bridge_url("messages")),
            &proven,
        );
        let resp = self
            .transport
            .request(req)
            .await
            .map_err(|e| self.tx_err(&e))?;
        let resp = self.ensure_ok(resp)?;
        let batch: Value = resp
            .json_value()
            .map_err(|e| malformed(PLATFORM, format!("/messages response is not JSON: {e}")))?;
        let Some(items) = batch.as_array() else {
            return Err(malformed(PLATFORM, "/messages response is not an array"));
        };
        let mut queued = 0usize;
        for item in items {
            if self.ingest_bridge_message(item)?.is_some() {
                queued += 1;
            }
        }
        Ok(queued)
    }
}

#[async_trait::async_trait]
impl PlatformAdapter for WhatsAppAdapter {
    fn platform(&self) -> &str {
        PLATFORM
    }

    async fn send(&self, msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
        if self.closed.load(Ordering::Relaxed) {
            return Err(AdapterError::Unavailable(
                "whatsapp adapter shut down".to_owned(),
            ));
        }
        if let Some(reason) = self.config.unavailable_reason() {
            return Err(AdapterError::Unavailable(reason));
        }
        if msg.text.trim().is_empty() {
            // Upstream returns success with no message id.
            return Ok(String::new());
        }
        let chat_jid = to_whatsapp_jid(&msg.chat_id);
        let mut last_receipt = String::new();
        for (idx, chunk) in chunk_text(&msg.text, 4096).into_iter().enumerate() {
            // Reply-to rides on the first chunk only (upstream).
            let reply_to = if idx == 0 {
                msg.reply_to.as_deref()
            } else {
                None
            };
            let payload = build_send_payload(&chat_jid, &chunk, reply_to);
            last_receipt = self.post_bridge("send", &payload).await?;
        }
        Ok(last_receipt)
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
    use crate::transport::{FakeTransport, HttpRequest, HttpResponse, ReqwestTransport};
    use hermes_gateway::sign_hmac_sha256_hex;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    const TOKEN: &str = "bridge-token-test";

    fn cfg() -> WhatsAppConfig {
        WhatsAppConfig {
            bridge_url: Some("http://127.0.0.1:3000".to_owned()),
            bridge_port: None,
            bridge_token: Some(TOKEN.to_owned()),
        }
    }

    fn is_auth_proof(req: &HttpRequest) -> bool {
        req.url.ends_with("/auth-proof")
    }

    fn correct_proof_response(req: &HttpRequest) -> HttpResponse {
        let challenge = req
            .header_value("x-hermes-bridge-challenge")
            .expect("challenge header present");
        let proof = sign_hmac_sha256_hex(TOKEN.as_bytes(), challenge.as_bytes());
        HttpResponse::json(200, &json!({"authProof": proof}))
    }

    fn outbound(chat: &str, text: &str, reply_to: Option<&str>) -> OutboundMessage {
        OutboundMessage {
            chat_id: chat.to_owned(),
            text: text.to_owned(),
            reply_to: reply_to.map(ToOwned::to_owned),
        }
    }

    #[test]
    fn jid_normalization_matches_upstream() {
        assert_eq!(
            to_whatsapp_jid("+1 (555) 010-2030"),
            "15550102030@s.whatsapp.net"
        );
        assert_eq!(
            to_whatsapp_jid("6012:47@s.whatsapp.net"),
            "6012@s.whatsapp.net"
        );
        assert_eq!(to_whatsapp_jid("12345@lid"), "12345@lid");
        assert_eq!(to_whatsapp_jid(""), "");
        assert_eq!(to_whatsapp_jid("  1555  "), "1555@s.whatsapp.net");
        assert_eq!(to_whatsapp_jid("weird-target"), "weird-target");
    }

    #[tokio::test]
    async fn send_posts_bridge_payload_with_jid_and_reply() {
        let fake = Arc::new(FakeTransport::with_handler(|req| {
            if is_auth_proof(req) {
                correct_proof_response(req)
            } else {
                HttpResponse::json(200, &json!({"messageId": "BAE5ABC"}))
            }
        }));
        let adapter = WhatsAppAdapter::new(fake.clone(), cfg());
        let receipt = adapter
            .send(&outbound(
                "+1 555 010 2030",
                "hello bridge",
                Some("wamid.in1"),
            ))
            .await
            .expect("send ok");
        assert_eq!(receipt, "BAE5ABC");
        let reqs = fake.requests();
        assert_eq!(reqs.len(), 2, "proof first, then the authed POST");
        assert!(is_auth_proof(&reqs[0]), "{}", reqs[0].url);
        assert!(
            reqs[0].header_value("authorization").is_none(),
            "token must never precede the proof"
        );
        assert_eq!(reqs[1].method, "POST");
        assert_eq!(reqs[1].url, "http://127.0.0.1:3000/send");
        assert_eq!(
            reqs[1].header_value("authorization"),
            Some("Bearer bridge-token-test")
        );
        let body = reqs[1].body_json().expect("json body");
        assert_eq!(body["chatId"], "15550102030@s.whatsapp.net");
        assert_eq!(body["message"], "hello bridge");
        assert_eq!(body["replyTo"], "wamid.in1");
    }

    #[tokio::test]
    async fn ack_without_message_id_is_malformed_not_a_synthesized_receipt() {
        for ack in [json!({}), json!({"messageId": "  "}), Value::Null] {
            let ack = ack.clone();
            let fake = Arc::new(FakeTransport::with_handler(move |req| {
                if is_auth_proof(req) {
                    correct_proof_response(req)
                } else {
                    HttpResponse::json(200, &ack)
                }
            }));
            let adapter = WhatsAppAdapter::new(fake, cfg());
            match adapter.send(&outbound("1555", "hi", None)).await {
                Err(AdapterError::Malformed { platform, detail }) => {
                    assert_eq!(platform, "whatsapp");
                    assert!(detail.contains("missing messageId"), "{detail}");
                }
                other => panic!("expected named malformed-ack error, got {other:?}"),
            }
        }
        // `send-media` rides the same receipt-bearing path.
        let fake = Arc::new(FakeTransport::with_handler(|req| {
            if is_auth_proof(req) {
                correct_proof_response(req)
            } else {
                HttpResponse::json(200, &json!({"ok": true}))
            }
        }));
        let adapter = WhatsAppAdapter::new(fake, cfg());
        match adapter
            .send_media("1555", "/tmp/x.png", "image", None, None)
            .await
        {
            Err(AdapterError::Malformed { detail, .. }) => {
                assert!(detail.contains("send-media"), "{detail}");
                assert!(detail.contains("missing messageId"), "{detail}");
            }
            other => panic!("expected malformed ack for send-media, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn proof_header_binds_authed_request_to_the_proven_challenge() {
        let fake = Arc::new(FakeTransport::with_handler(|req| {
            if is_auth_proof(req) {
                correct_proof_response(req)
            } else {
                HttpResponse::json(200, &json!({"messageId": "m-proof"}))
            }
        }));
        let adapter = WhatsAppAdapter::new(fake.clone(), cfg());
        adapter
            .send(&outbound("1555", "bound", None))
            .await
            .expect("send ok");
        let reqs = fake.requests();
        assert_eq!(reqs.len(), 2);
        let challenge = reqs[0]
            .header_value("x-hermes-bridge-challenge")
            .expect("challenge on proof request");
        let expected = sign_hmac_sha256_hex(TOKEN.as_bytes(), challenge.as_bytes());
        assert_eq!(
            reqs[1].header_value(PROOF_HEADER),
            Some(expected.as_str()),
            "authed request must carry the proof for the just-proven challenge"
        );
        assert!(
            reqs[0].header_value(PROOF_HEADER).is_none(),
            "proof header only follows a successful proof"
        );
    }

    #[tokio::test]
    async fn ingested_bridge_message_ids_are_deduplicated_replay_safe() {
        let fake = Arc::new(FakeTransport::with_handler(|req| {
            if is_auth_proof(req) {
                correct_proof_response(req)
            } else {
                HttpResponse::json(
                    200,
                    &json!([
                        {"chatId": "1555@s.whatsapp.net", "body": "once", "messageId": "dup-1"},
                        {"chatId": "1555@s.whatsapp.net", "body": "once replayed", "messageId": "dup-1"},
                        {"chatId": "1555@s.whatsapp.net", "body": "twice", "messageId": "dup-2"}
                    ]),
                )
            }
        }));
        let adapter = WhatsAppAdapter::new(fake, cfg());
        // Direct ingest of the same id twice queues only the first.
        let first =
            json!({"chatId": "1555@s.whatsapp.net", "body": "direct", "messageId": "direct-1"});
        assert!(adapter.ingest_bridge_message(&first).expect("ok").is_some());
        assert!(
            adapter.ingest_bridge_message(&first).expect("ok").is_none(),
            "replayed id must be dropped, not queued twice"
        );
        // A poll batch containing an in-batch replay queues it once;
        // the already-ingested direct id is also recognised across polls.
        assert_eq!(adapter.poll_once().await.expect("poll ok"), 2);
        assert_eq!(adapter.poll_once().await.expect("replay poll ok"), 0);
        assert_eq!(adapter.next_inbound().await.expect("first").text, "direct");
        assert_eq!(adapter.next_inbound().await.expect("second").text, "once");
        assert_eq!(adapter.next_inbound().await.expect("third").text, "twice");
        assert!(adapter.next_inbound().await.is_none());
    }

    #[tokio::test]
    async fn media_poll_location_payloads() {
        let fake = Arc::new(FakeTransport::with_handler(|req| {
            if is_auth_proof(req) {
                correct_proof_response(req)
            } else {
                HttpResponse::json(200, &json!({"messageId": "mid-1"}))
            }
        }));
        let adapter = WhatsAppAdapter::new(fake.clone(), cfg());
        adapter
            .send_media(
                "1555",
                "/tmp/chart.png",
                "image",
                Some("chart"),
                Some("chart.png"),
            )
            .await
            .expect("media ok");
        adapter
            .send_poll("1555", "Pick one", &["a".to_owned(), "b".to_owned()], 1)
            .await
            .expect("poll ok");
        adapter
            .send_location("1555", 37.42, -122.08, Some("HQ"), None)
            .await
            .expect("location ok");
        let reqs = fake.requests();
        assert_eq!(reqs.len(), 6, "each POST is preceded by its proof");
        for proof in [&reqs[0], &reqs[2], &reqs[4]] {
            assert!(is_auth_proof(proof), "{}", proof.url);
            assert!(proof.header_value("authorization").is_none());
        }
        assert!(reqs[1].url.ends_with("/send-media"), "{}", reqs[1].url);
        assert_eq!(
            reqs[1].header_value("authorization"),
            Some("Bearer bridge-token-test")
        );
        let media = reqs[1].body_json().expect("media json");
        assert_eq!(media["chatId"], "1555@s.whatsapp.net");
        assert_eq!(media["filePath"], "/tmp/chart.png");
        assert_eq!(media["mediaType"], "image");
        assert_eq!(media["caption"], "chart");
        assert_eq!(media["fileName"], "chart.png");
        assert!(reqs[3].url.ends_with("/send-poll"), "{}", reqs[3].url);
        let poll = reqs[3].body_json().expect("poll json");
        assert_eq!(poll["question"], "Pick one");
        assert_eq!(poll["options"], json!(["a", "b"]));
        assert_eq!(poll["selectableCount"], 1);
        assert!(reqs[5].url.ends_with("/send-location"), "{}", reqs[5].url);
        let loc = reqs[5].body_json().expect("loc json");
        assert_eq!(loc["latitude"], 37.42);
        assert_eq!(loc["name"], "HQ");
        assert!(loc.get("address").is_none());
    }

    #[tokio::test]
    async fn unconfigured_is_named_and_bridge_errors_map() {
        let fake = Arc::new(FakeTransport::with_handler(|req| {
            if is_auth_proof(req) {
                correct_proof_response(req)
            } else {
                HttpResponse::text(500, "bridge exploded")
            }
        }));
        let no_addr = WhatsAppAdapter::new(
            fake.clone(),
            WhatsAppConfig {
                bridge_url: None,
                ..cfg()
            },
        );
        match no_addr.send(&outbound("1555", "hi", None)).await {
            Err(AdapterError::Unavailable(reason)) => {
                assert!(reason.contains("bridge_url/bridge_port"), "{reason}");
                assert!(reason.contains("never spawned"), "{reason}");
            }
            other => panic!("expected Unavailable, got {other:?}"),
        }
        let no_token = WhatsAppAdapter::new(
            fake.clone(),
            WhatsAppConfig {
                bridge_token: None,
                ..cfg()
            },
        );
        match no_token.send(&outbound("1555", "hi", None)).await {
            Err(AdapterError::Unavailable(reason)) => assert!(reason.contains("bridge_token")),
            other => panic!("expected Unavailable, got {other:?}"),
        }
        assert_eq!(fake.request_count(), 0);

        let adapter = WhatsAppAdapter::new(fake.clone(), cfg());
        let err = adapter
            .send(&outbound("1555", "hi", None))
            .await
            .expect_err("500");
        assert!(err.to_string().contains("bridge exploded"), "{err}");
    }

    #[test]
    fn parse_bridge_message_filters_control_and_contentless() {
        let text = parse_bridge_message(&json!({
            "chatId": "15550102030@s.whatsapp.net",
            "body": "hi from bridge",
            "senderId": "15550102030@s.whatsapp.net",
            "senderName": "Ada",
            "messageId": "BAE5IN1",
            "timestamp": 1767000000_i64
        }))
        .expect("parse ok")
        .expect("dispatchable");
        assert_eq!(text.platform, "whatsapp");
        assert_eq!(text.chat_id, "15550102030@s.whatsapp.net");
        assert_eq!(text.user_id, "15550102030@s.whatsapp.net");
        assert_eq!(text.text, "hi from bridge");
        assert_eq!(text.message_id.as_deref(), Some("BAE5IN1"));
        assert_eq!(text.timestamp, 1767000000.0);

        assert!(
            parse_bridge_message(&json!({"event": "session_health", "state": "ok"}))
                .expect("ok")
                .is_none()
        );
        assert!(
            parse_bridge_message(&json!({"event": "delivery_status", "messageId": "BAE5"}))
                .expect("ok")
                .is_none()
        );
        assert!(
            parse_bridge_message(&json!({"chatId": "1@s.whatsapp.net", "body": "  "}))
                .expect("ok")
                .is_none()
        );
        assert!(
            parse_bridge_message(&json!({"body": "no chat"}))
                .expect("ok")
                .is_none()
        );

        let media = parse_bridge_message(&json!({
            "chatId": "1555@s.whatsapp.net", "body": "", "hasMedia": true, "mediaType": "ptt"
        }))
        .expect("parse ok")
        .expect("media dispatchable with empty body");
        assert_eq!(media.text, "");
    }

    #[tokio::test]
    async fn poll_once_drains_batch_and_skips_control_events() {
        let fake = Arc::new(FakeTransport::with_handler(|req| {
            if is_auth_proof(req) {
                correct_proof_response(req)
            } else {
                HttpResponse::json(
                    200,
                    &json!([
                        {"chatId": "1555@s.whatsapp.net", "body": "first", "senderId": "1555@s.whatsapp.net", "messageId": "m1"},
                        {"event": "session_health", "state": "ok"},
                        {"event": "delivery_status", "messageId": "m-out", "status": "read"},
                        {"chatId": "1555@s.whatsapp.net", "body": "second", "messageId": "m2"}
                    ]),
                )
            }
        }));
        let adapter = WhatsAppAdapter::new(fake.clone(), cfg());
        assert_eq!(adapter.poll_once().await.expect("poll ok"), 2);
        let reqs = fake.requests();
        assert_eq!(reqs.len(), 2, "proof first, then the authed poll");
        assert!(is_auth_proof(&reqs[0]), "{}", reqs[0].url);
        assert!(
            reqs[0].header_value("authorization").is_none(),
            "token must never precede the proof"
        );
        let req = &reqs[1];
        assert_eq!(req.method, "GET");
        assert_eq!(req.url, "http://127.0.0.1:3000/messages");
        assert_eq!(
            req.header_value("authorization"),
            Some("Bearer bridge-token-test")
        );
        assert_eq!(adapter.next_inbound().await.expect("first").text, "first");
        assert_eq!(adapter.next_inbound().await.expect("second").text, "second");
        assert!(adapter.next_inbound().await.is_none());
    }

    #[tokio::test]
    async fn auth_proof_verified_before_health_and_wrong_proof_refused() {
        let fake = Arc::new(FakeTransport::with_handler(|req| {
            if req.url.ends_with("/auth-proof") {
                let challenge = req
                    .header_value("x-hermes-bridge-challenge")
                    .expect("challenge header")
                    .to_owned();
                let proof = sign_hmac_sha256_hex(TOKEN.as_bytes(), challenge.as_bytes());
                HttpResponse::json(200, &json!({"authProof": proof}))
            } else {
                HttpResponse::json(200, &json!({"status": "ok", "connected": true}))
            }
        }));
        let adapter = WhatsAppAdapter::new(fake.clone(), cfg());
        let health = adapter.verify_bridge().await.expect("verify ok");
        assert_eq!(health["connected"], true);
        let reqs = fake.requests();
        assert_eq!(reqs.len(), 2);
        assert!(reqs[0].url.ends_with("/auth-proof"), "{}", reqs[0].url);
        assert!(
            reqs[0].header_value("authorization").is_none(),
            "token not sent before proof"
        );
        assert_eq!(
            reqs[1].header_value("authorization"),
            Some("Bearer bridge-token-test")
        );

        let impostor = Arc::new(FakeTransport::with_handler(|_| {
            HttpResponse::json(200, &json!({"authProof": "deadbeef"}))
        }));
        let adapter = WhatsAppAdapter::new(impostor.clone(), cfg());
        match adapter.verify_bridge().await {
            Err(AdapterError::Unavailable(reason)) => {
                assert!(reason.contains("auth-proof mismatch"), "{reason}")
            }
            other => panic!("expected Unavailable mismatch, got {other:?}"),
        }
        let seen = impostor.requests();
        assert_eq!(seen.len(), 1, "only the credential-free proof may be sent");
        assert!(is_auth_proof(&seen[0]), "{}", seen[0].url);
        assert!(seen[0].header_value("authorization").is_none());
    }

    #[tokio::test]
    async fn challenges_are_fresh_random_urlsafe_nonces() {
        let challenges = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let recorded = challenges.clone();
        let fake = Arc::new(FakeTransport::with_handler(move |req| {
            if is_auth_proof(req) {
                recorded.lock().expect("lock").push(
                    req.header_value("x-hermes-bridge-challenge")
                        .expect("challenge header")
                        .to_owned(),
                );
                correct_proof_response(req)
            } else {
                HttpResponse::json(200, &json!({"status": "ok"}))
            }
        }));
        let adapter = WhatsAppAdapter::new(fake, cfg());
        adapter.verify_bridge().await.expect("verify 1");
        adapter.verify_bridge().await.expect("verify 2");
        let seen = challenges.lock().expect("lock").clone();
        assert_eq!(seen.len(), 2);
        assert_ne!(seen[0], seen[1], "challenges must be fresh per proof");
        for challenge in &seen {
            assert_eq!(challenge.len(), 32, "24 bytes, base64url-no-pad");
            assert!(
                challenge
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_'),
                "urlsafe alphabet only"
            );
        }
    }

    #[tokio::test]
    async fn bridge_origin_policy_refuses_cleartext_nonloopback_and_url_credentials() {
        for ok in [
            "http://127.0.0.1:3000",
            "http://127.5.0.9:3000",
            "http://[::1]:3000",
            "http://localhost:3000",
            "https://bridge.example:8443",
            "https://192.0.2.10",
        ] {
            assert!(bridge_origin_refusal(ok).is_none(), "allowed: {ok}");
        }
        let credentialed = format!("https://user:{TOKEN}@bridge.example");
        for bad in [
            "http://192.0.2.10:3000",
            "http://bridge.example:3000",
            credentialed.as_str(),
            "http://127.0.0.1:3000?x=1",
            "ftp://127.0.0.1:3000",
            "127.0.0.1:3000",
        ] {
            let refusal = bridge_origin_refusal(bad).expect("must refuse");
            assert!(!refusal.contains(TOKEN), "refusal must not echo secrets");
        }

        let fake = Arc::new(FakeTransport::with_handler(|_| {
            HttpResponse::json(200, &json!({"authProof": "00"}))
        }));
        let adapter = WhatsAppAdapter::new(
            fake.clone(),
            WhatsAppConfig {
                bridge_url: Some("http://192.0.2.10:3000".to_owned()),
                bridge_port: None,
                bridge_token: Some(TOKEN.to_owned()),
            },
        );
        for reason in [
            match adapter.verify_bridge().await {
                Err(AdapterError::Unavailable(r)) => r,
                other => panic!("verify must refuse, got {other:?}"),
            },
            match adapter.poll_once().await {
                Err(AdapterError::Unavailable(r)) => r,
                other => panic!("poll must refuse, got {other:?}"),
            },
            match adapter.send(&outbound("1555", "hi", None)).await {
                Err(AdapterError::Unavailable(r)) => r,
                other => panic!("send must refuse, got {other:?}"),
            },
        ] {
            assert!(reason.contains("loopback"), "{reason}");
            assert!(!reason.contains(TOKEN), "{reason}");
        }
        assert_eq!(fake.request_count(), 0, "no request may reach the wire");
    }

    #[tokio::test]
    async fn wrong_proof_loopback_listener_never_receives_bearer_token() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback");
        let port = listener.local_addr().expect("addr").port();
        let seen = Arc::new(std::sync::Mutex::new(Vec::<(String, String)>::new()));
        let recorded = seen.clone();
        tokio::spawn(async move {
            loop {
                let (mut stream, _) = match listener.accept().await {
                    Ok(pair) => pair,
                    Err(_) => continue,
                };
                let recorded = recorded.clone();
                tokio::spawn(async move {
                    let (head, _body) = read_http_request(&mut stream).await;
                    let path = head
                        .split_whitespace()
                        .nth(1)
                        .unwrap_or("/")
                        .split('?')
                        .next()
                        .unwrap_or("/")
                        .to_owned();
                    recorded
                        .lock()
                        .expect("lock")
                        .push((path.clone(), header_value(&head, "authorization")));
                    let json_body = match path.as_str() {
                        "/auth-proof" => {
                            r#"{"authProof":"0000000000000000000000000000000000000000000000000000000000000000"}"#
                                .to_owned()
                        }
                        "/messages" => "[]".to_owned(),
                        _ => "{}".to_owned(),
                    };
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        json_body.len(),
                        json_body
                    );
                    let _ = stream.write_all(resp.as_bytes()).await;
                    let _ = stream.shutdown().await;
                });
            }
        });

        let transport: Arc<dyn crate::transport::HttpTransport> =
            Arc::new(ReqwestTransport::new().expect("reqwest transport"));
        let adapter = WhatsAppAdapter::new(
            transport,
            WhatsAppConfig {
                bridge_url: Some(format!("http://127.0.0.1:{port}")),
                bridge_port: None,
                bridge_token: Some(TOKEN.to_owned()),
            },
        );
        let poll_err = adapter.poll_once().await.expect_err("poll must refuse");
        assert!(
            matches!(&poll_err, AdapterError::Unavailable(r) if r.contains("auth-proof mismatch")),
            "{poll_err:?}"
        );
        let send_err = adapter
            .send(&outbound("1555", "hi", None))
            .await
            .expect_err("send must refuse");
        assert!(
            matches!(&send_err, AdapterError::Unavailable(r) if r.contains("auth-proof mismatch")),
            "{send_err:?}"
        );
        let verify_err = adapter
            .verify_bridge()
            .await
            .expect_err("verify must refuse");
        assert!(
            matches!(&verify_err, AdapterError::Unavailable(r) if r.contains("auth-proof mismatch")),
            "{verify_err:?}"
        );

        let seen = seen.lock().expect("lock").clone();
        assert_eq!(seen.len(), 3, "proof attempts only");
        assert!(
            seen.iter()
                .all(|(path, auth)| path == "/auth-proof" && auth.is_empty()),
            "only credential-free proofs; paths: {:?}",
            seen.iter().map(|(p, _)| p).collect::<Vec<_>>()
        );
        assert!(seen.iter().all(|(_, auth)| !auth.contains(TOKEN)));
    }

    async fn read_http_request(stream: &mut tokio::net::TcpStream) -> (String, Vec<u8>) {
        let mut buf: Vec<u8> = Vec::new();
        let mut chunk = [0u8; 4096];
        let header_end = loop {
            let n = stream.read(&mut chunk).await.expect("read request");
            assert!(n > 0, "clientclosed early");
            buf.extend_from_slice(&chunk[..n]);
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                break pos + 4;
            }
        };
        let head = String::from_utf8_lossy(&buf[..header_end]).into_owned();
        let content_len: usize = head
            .lines()
            .find_map(|l| {
                l.to_ascii_lowercase()
                    .strip_prefix("content-length:")
                    .map(|v| v.trim().parse().unwrap_or(0))
            })
            .unwrap_or(0);
        while buf.len() < header_end + content_len {
            let n = stream.read(&mut chunk).await.expect("read body");
            assert!(n > 0, "client closed during body");
            buf.extend_from_slice(&chunk[..n]);
        }
        (head, buf[header_end..header_end + content_len].to_vec())
    }

    fn header_value(head: &str, name: &str) -> String {
        head.lines()
            .find_map(|l| {
                let (k, v) = l.split_once(':')?;
                if k.trim().eq_ignore_ascii_case(name) {
                    Some(v.trim().to_owned())
                } else {
                    None
                }
            })
            .unwrap_or_default()
    }

    #[tokio::test]
    async fn loopback_bridge_end_to_end_auth_health_send_poll() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback");
        let port = listener.local_addr().expect("addr").port();
        tokio::spawn(async move {
            loop {
                let (mut stream, _) = match listener.accept().await {
                    Ok(pair) => pair,
                    Err(_) => continue,
                };
                tokio::spawn(async move {
                    let (head, _body) = read_http_request(&mut stream).await;
                    let path = head
                        .split_whitespace()
                        .nth(1)
                        .unwrap_or("/")
                        .split('?')
                        .next()
                        .unwrap_or("/")
                        .to_owned();
                    let json_body: String = match path.as_str() {
                        "/auth-proof" => {
                            let challenge = header_value(&head, "x-hermes-bridge-challenge");
                            let proof =
                                sign_hmac_sha256_hex(TOKEN.as_bytes(), challenge.as_bytes());
                            format!(r#"{{"authProof":"{proof}"}}"#)
                        }
                        "/health" => {
                            assert_eq!(header_value(&head, "authorization"), "Bearer bridge-token-test");
                            r#"{"status":"ok","connected":true}"#.to_owned()
                        }
                        "/send" => {
                            assert_eq!(header_value(&head, "authorization"), "Bearer bridge-token-test");
                            r#"{"messageId":"BAE5LOOP1"}"#.to_owned()
                        }
                        "/messages" => {
                            r#"[{"chatId":"1555@s.whatsapp.net","body":"loopback hello","messageId":"m9"},{"event":"session_health","state":"ok"}]"#.to_owned()
                        }
                        other => {
                            let _ = other;
                            r#"{}"#.to_owned()
                        }
                    };
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        json_body.len(),
                        json_body
                    );
                    let _ = stream.write_all(resp.as_bytes()).await;
                    let _ = stream.shutdown().await;
                });
            }
        });

        let transport: Arc<dyn crate::transport::HttpTransport> =
            Arc::new(ReqwestTransport::new().expect("reqwest transport"));
        let adapter = WhatsAppAdapter::new(
            transport,
            WhatsAppConfig {
                bridge_url: Some(format!("http://127.0.0.1:{port}")),
                bridge_port: None,
                bridge_token: Some(TOKEN.to_owned()),
            },
        );
        let health = adapter.verify_bridge().await.expect("loopback verify ok");
        assert_eq!(health["connected"], true);
        let receipt = adapter
            .send(&outbound("1555", "over loopback", None))
            .await
            .expect("loopback send ok");
        assert_eq!(receipt, "BAE5LOOP1");
        assert_eq!(adapter.poll_once().await.expect("loopback poll ok"), 1);
        let inbound = adapter.next_inbound().await.expect("loopback inbound");
        assert_eq!(inbound.text, "loopback hello");
        assert_eq!(inbound.message_id.as_deref(), Some("m9"));
    }

    #[tokio::test]
    async fn authed_send_dials_pinned_addr_despite_dns_flip() {
        use std::sync::atomic::AtomicUsize;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback");
        let port = listener.local_addr().expect("addr").port();
        let seen = Arc::new(std::sync::Mutex::new(Vec::<(String, String)>::new()));
        let recorded = seen.clone();
        tokio::spawn(async move {
            loop {
                let (mut stream, _) = match listener.accept().await {
                    Ok(pair) => pair,
                    Err(_) => continue,
                };
                let recorded = recorded.clone();
                tokio::spawn(async move {
                    let (head, _body) = read_http_request(&mut stream).await;
                    let path = head
                        .split_whitespace()
                        .nth(1)
                        .unwrap_or("/")
                        .split('?')
                        .next()
                        .unwrap_or("/")
                        .to_owned();
                    recorded
                        .lock()
                        .expect("lock")
                        .push((path.clone(), header_value(&head, "authorization")));
                    let json_body: String = match path.as_str() {
                        "/auth-proof" => {
                            let challenge = header_value(&head, "x-hermes-bridge-challenge");
                            let proof =
                                sign_hmac_sha256_hex(TOKEN.as_bytes(), challenge.as_bytes());
                            format!(r#"{{"authProof":"{proof}"}}"#)
                        }
                        "/send" => r#"{"messageId":"m-pinned"}"#.to_owned(),
                        _ => "{}".to_owned(),
                    };
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        json_body.len(),
                        json_body
                    );
                    let _ = stream.write_all(resp.as_bytes()).await;
                    let _ = stream.shutdown().await;
                });
            }
        });

        // Resolver stub: first answer is the real listener; every
        // later answer flips to 127.0.0.2 (nothing listens there),
        // so a re-resolving authed request would fail outright.
        let calls = Arc::new(AtomicUsize::new(0));
        let resolver_calls = calls.clone();
        let resolver: BridgeResolver = Arc::new(move |host, resolved_port| {
            // Hostname (not an IP literal) from the configured URL;
            // `localhost` because the pre-existing origin policy
            // refuses cleartext http to any non-loopback hostname.
            assert_eq!(host, "localhost");
            assert_eq!(resolved_port, port);
            let n = resolver_calls.fetch_add(1, Ordering::SeqCst);
            let ip: [u8; 4] = if n == 0 {
                [127, 0, 0, 1]
            } else {
                [127, 0, 0, 2]
            };
            Ok(vec![std::net::SocketAddr::from((ip, port))])
        });

        let transport: Arc<dyn crate::transport::HttpTransport> =
            Arc::new(ReqwestTransport::new().expect("reqwest transport"));
        let adapter = WhatsAppAdapter::with_resolver(
            transport,
            WhatsAppConfig {
                bridge_url: Some(format!("http://localhost:{port}")),
                bridge_port: None,
                bridge_token: Some(TOKEN.to_owned()),
            },
            resolver,
        );
        let receipt = adapter
            .send(&outbound("1555", "pinned hello", None))
            .await
            .expect("pinned send reaches the proven listener");
        assert_eq!(receipt, "m-pinned");
        assert_eq!(
            calls.load(Ordering::SeqCst),
            1,
            "exactly one resolution per proof cycle; the authed call must not re-resolve"
        );
        let seen = seen.lock().expect("lock").clone();
        assert_eq!(seen.len(), 2, "proof then pinned send: {seen:?}");
        assert_eq!(seen[0].0, "/auth-proof");
        assert!(seen[0].1.is_empty(), "no token before proof");
        assert_eq!(seen[1].0, "/send");
        assert!(
            seen[1].1 == format!("Bearer {TOKEN}"),
            "auth header mismatch: got {} bytes, want {} bytes",
            seen[1].1.len(),
            TOKEN.len() + 7
        );
    }

    #[tokio::test]
    async fn resolution_failure_refuses_before_any_request() {
        // Empty answer.
        let fake = Arc::new(FakeTransport::with_handler(|req| {
            if is_auth_proof(req) {
                correct_proof_response(req)
            } else {
                HttpResponse::json(200, &json!({"messageId": "never"}))
            }
        }));
        let adapter =
            WhatsAppAdapter::with_resolver(fake.clone(), cfg(), Arc::new(|_, _| Ok(Vec::new())));
        match adapter.send(&outbound("1555", "hi", None)).await {
            Err(AdapterError::Unavailable(reason)) => {
                assert!(reason.contains("no addresses"), "{reason}");
                assert!(!reason.contains(TOKEN), "{reason}");
            }
            other => panic!("expected Unavailable, got {other:?}"),
        }
        assert_eq!(fake.request_count(), 0, "nothing may be sent unpinned");

        // Resolution error.
        let adapter = WhatsAppAdapter::with_resolver(
            fake.clone(),
            cfg(),
            Arc::new(|_, _| {
                Err(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    "no such host",
                ))
            }),
        );
        match adapter.poll_once().await {
            Err(AdapterError::Unavailable(reason)) => {
                assert!(reason.contains("resolution failed"), "{reason}");
                assert!(!reason.contains(TOKEN), "{reason}");
            }
            other => panic!("expected Unavailable, got {other:?}"),
        }
        assert_eq!(fake.request_count(), 0, "nothing may be sent unpinned");
    }

    #[tokio::test]
    async fn provider_error_token_absent_from_surfaced_send_errors() {
        // URL-embedded token in a provider 500 body: status only.
        let fake = Arc::new(FakeTransport::with_handler(|req| {
            if is_auth_proof(req) {
                correct_proof_response(req)
            } else {
                HttpResponse::text(
                    500,
                    format!("bridge rejected https://user:{TOKEN}@bridge.example/send?k={TOKEN}"),
                )
            }
        }));
        let adapter = WhatsAppAdapter::new(fake.clone(), cfg());
        let err = adapter
            .send(&outbound("1555", "hi", None))
            .await
            .expect_err("500 must fail");
        let text = err.to_string();
        assert!(!text.contains(TOKEN), "{text}");
        assert!(!text.contains("user:"), "{text}");
        assert!(text.contains("500"), "{text}");
        // Default-resolver pin captured at proof time rides both requests.
        let reqs = fake.requests();
        assert_eq!(reqs.len(), 2);
        let pinned: Vec<std::net::SocketAddr> =
            vec![std::net::SocketAddr::from(([127, 0, 0, 1], 3000))];
        assert_eq!(reqs[0].connect_addrs, pinned, "proof request pinned");
        assert_eq!(reqs[1].connect_addrs, pinned, "authed request pinned");

        // Bare token echoed in a provider 500 body: token-layer scrub.
        let fake = Arc::new(FakeTransport::with_handler(|req| {
            if is_auth_proof(req) {
                correct_proof_response(req)
            } else {
                HttpResponse::text(500, format!("Bearer {TOKEN} refused by bridge"))
            }
        }));
        let adapter = WhatsAppAdapter::new(fake, cfg());
        let err = adapter
            .send(&outbound("1555", "hi", None))
            .await
            .expect_err("500 must fail");
        let text = err.to_string();
        assert!(!text.contains(TOKEN), "{text}");
        assert!(text.contains("***"), "{text}");
        assert!(text.contains("refused"), "{text}");

        // Transport-layer detail carrying the token in a URL.
        let fake = Arc::new(FakeTransport::failing(&format!(
            "dial https://user:{TOKEN}@bridge.example/send failed"
        )));
        let adapter = WhatsAppAdapter::new(fake, cfg());
        let err = adapter
            .send(&outbound("1555", "hi", None))
            .await
            .expect_err("transport must fail");
        let text = err.to_string();
        assert!(!text.contains(TOKEN), "{text}");
        assert!(text.contains("transport failure"), "{text}");
    }

    #[test]
    fn bridge_host_port_parses_strictly_and_rejects_malformed_urls() {
        assert_eq!(
            bridge_host_port("http://127.0.0.1:3000/x"),
            Some(("127.0.0.1".to_owned(), 3000))
        );
        assert_eq!(
            bridge_host_port("http://[::1]:3000/x"),
            Some(("::1".to_owned(), 3000))
        );
        assert_eq!(
            bridge_host_port("https://bridge.example"),
            Some(("bridge.example".to_owned(), 443))
        );
        assert_eq!(bridge_host_port("https://:3000"), None);
        assert_eq!(bridge_host_port("https://bridge.example:notaport"), None);
    }
}
