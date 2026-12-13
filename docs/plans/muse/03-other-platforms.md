# Other messaging platforms

Dev mode: not set by the owner yet; written to the strictest level (sensitive). The coordinator starts the next eligible task after its dependencies pass review.

**Goal** — An authorized sender on each of the 17 configured platforms receives a gateway reply in the originating
conversation. One daemon owns ingress and replies. Confirm through the normal gateway entry point.

**State today** — In `crates/hermes-daemon/src/serve.rs`, `register_wave113_platforms` builds only WhatsApp,
WhatsApp Cloud and Google Chat. `WhatsAppBridgeAdapter` polls the bridge. Cloud and Chat have parsers but no mounted
ingress. The other modules in `crates/hermes-platforms/src/lib.rs` expose adapter primitives.

**Upstream reference** — The Python source uses `plugins/platforms/<platform>/adapter.py`; the tasks name its entry
points. Plan 01 supplies the shared inbound pipeline, route model and adapter registry.

**Threat sketch**
- Internet clients can submit webhook bodies that would otherwise trigger tools or spend model quota.
- Authenticate exact request bytes or provider identity before parsing messages. Apply Plan 01 sender policy afterwards.
- Keep platform credentials and service-account keys in boot configuration. Keep them out of errors and tracing.
- Bound ingress and streamed peer responses. Treat configured endpoints as trusted and payload URLs as untrusted.
- Use verified TLS for authenticated remote connections, stable delivery IDs where available, and cancellable workers.

**Decisions**
- Use one daemon webhook router and provider verifiers. Separate Python-style listeners would duplicate ports and limits.
- Use the same adapter instance for inbound enqueue and replies. A separate outbound instance loses conversation state.
- Keep operator-owned sidecars external. The gateway owns its connections and avoids starting or replacing external services.
- Use Plan 01 for sender policy and dispatch. Per-adapter turn handlers would bypass shared routing and authorization.

**Interfaces**

Plan 01 supplies the inbound event, route and registry contracts. Provider routes use their own credentials.
Per-provider authentication is mandatory. No SQL schema change beyond Plan 01.

Paths in this plan use `D = crates/hermes-daemon/src` and `P = crates/hermes-platforms/src`.
`D/platforms/<id>.rs` implements Plan 01's exact `build(&Boot<'_>) -> Result<Option<Binding>, &'static str>` signature.
Add its factory to `D/platforms.rs::FACTORIES`. Config paths below are relative to `platforms.<id>.extra`
unless marked absolute. `key/ENV` means config key and profile secret name. Read neither the process environment
nor other profiles in an adapter. Nonblank scoped env wins unless the task calls out a compatibility exception.
Explicit `platforms.<id>.enabled=false` wins. No keys and no explicit enable means absent. Partial config or explicit
enable without required keys returns a fixed diagnostic. Keep explicit false, zero and empty lists distinct from missing.
Plan 01 owns admission, home routes and sessions. Sender allowlists default empty and allow-all defaults false.
Provider webhook identity never grants sender access by itself. A2A and Raft explicitly bind service principals.

```rust
// D/platforms/other.rs. Provider handlers capture Arc<ConcreteAdapter> also used in Binding.adapter.
pub(super) fn setting(boot: &Boot<'_>, id: &str, key: &str, env: &str) -> Option<String>;
pub(super) fn enabled(boot: &Boot<'_>, id: &str) -> Option<bool>;
pub(super) fn transport() -> Result<Arc<dyn hermes_platforms::transport::HttpTransport>, &'static str>;
pub(super) fn hook_path(boot: &Boot<'_>, id: &str) -> Result<String, &'static str>;
pub(super) fn guard_routes(router: axum::Router, max_bytes: usize) -> axum::Router;
// P/common.rs, additional Inbox methods
pub async fn next(&self) -> Option<InboundMessage>;
pub fn available(&self) -> usize;
```

POST hooks are `/webhooks/<platform>/<profile>`, with default profile segment `default`. Fixed suffixes are listed below.
No provider listener host or port is read. Existing externally configured callback URLs must point to these paths through
the reverse proxy. Apply route body caps to actual bytes, including chunked bodies. Default cap is 1 MiB.
Oversize returns 413, draining or capacity exhausted returns 503, malformed authenticated payload returns 400.
Use provider success bodies and auth status below. HTTP responses and errors contain no submitted signatures or secrets.
Use the provider-specific limits below. A 2xx for a supported event follows Plan 01 settlement, never the model reply.
Authenticated, intentionally ignored events can return 2xx immediately. Return 503 if the batch cannot fit or settlement
times out. Serialize ingress for each binding with a nonblocking permit. Except A2A, webhook tasks use P03-01b's
intake in the concrete adapter. Their tests poll and settle the event concurrently with awaiting the HTTP response.
Never mark provider ids locally seen before positive settlement. On retry let Plan 01 discard already durable events.

Network workers own one connection or poll operation at a time per adapter. On EOF or transient errors reconnect after
1 s, double up to 30 s, reset after one usable response. Skip malformed individual stream events without ending the
connection. End on shutdown or permanent configuration errors. Keep partial frames bounded. Use cancel-safe read
state and stop pending work when quiescing. Do not treat an empty queue as a disconnected adapter.

### Shared transport types

In these signatures `HttpRequest`, `HttpTransport` and `TransportError` come from `P/transport.rs`.
`AdapterError` is from hermes-gateway. `Event` is Plan 01's `hermes_gateway::messaging::Event`.
`Value` denotes `serde_json::Value`; `Duration` denotes `std::time::Duration`.

```rust
// D/platforms/other.rs
pub(super) type WorkerFuture = Pin<Box<dyn Future<Output = ()> + Send + 'static>>;
pub(super) struct WorkerAdapter<A> { /* shared inner Arc and lifecycle state */ }
impl<A: PlatformAdapter + 'static> WorkerAdapter<A> {
    pub(super) fn new(inner: Arc<A>, run: impl FnOnce(Arc<A>) -> WorkerFuture + Send + 'static) -> Self;
}
// P/transport/lines.rs
pub struct Lines { /* streaming response and partial buffer */ }
pub async fn open(request: HttpRequest, idle: Duration, max_line: usize) -> Result<Lines, TransportError>;
pub fn trusted_stream_url(raw: &str) -> Result<reqwest::Url, &'static str>;
impl Lines {
    pub fn status(&self) -> u16;
    pub async fn next(&mut self) -> Result<Option<Vec<u8>>, TransportError>;
}
// P/transport/ws.rs
pub type Socket = WebSocketStream<MaybeTlsStream<TcpStream>>;
pub async fn connect(url: &str) -> Result<Socket, TransportError>;
```

### Acknowledged webhook intake — P/common/intake.rs

```rust
pub enum IntakeError { Full, Closed, Retry }
pub struct WebhookIntake { /* bounded event channel plus the in-flight settlement map */ }
impl WebhookIntake {
    pub fn new(capacity: usize) -> Self;
    pub async fn submit(&self, events: Vec<Event>) -> Result<(), IntakeError>;
    pub async fn next(&self) -> Option<Event>;
    pub fn settled(&self, id: &str, accepted: bool);
    pub fn close(&self);
}
```

### OAuth and token verification — P/google_chat/auth.rs

```rust
// P/google_chat/auth.rs
pub struct ServiceAccountTokens { /* secret signing key, transport, and Mutex<Option<CachedToken>> */ }
impl ServiceAccountTokens {
    pub fn from_setting(value: &str, http: Arc<dyn HttpTransport>) -> Result<Self, &'static str>;
    pub async fn access_token(&self) -> Result<String, AdapterError>;
}
pub struct GoogleIdTokens { /* transport and Mutex<Option<CachedKeys>> */ }
impl GoogleIdTokens {
    pub fn new(http: Arc<dyn HttpTransport>) -> Self;
    pub async fn email(&self, token: &str, aud: &str) -> Result<String, &'static str>;
}
pub fn verified_rs256(token: &str, jwks: &Value, issuers: &[&str], audience: &str, now: u64)
    -> Result<Value, &'static str>;
```

### IMAP — P/email/imap.rs

```rust
pub struct Mailbox { /* one IMAP session and selected UIDVALIDITY */ }
impl Mailbox {
    pub async fn connect(host: &str, port: u16, security: ImapSecurity, user: &str, password: &str)
        -> Result<Self, AdapterError>;
    pub fn uid_validity(&self) -> u32;
    pub async fn unseen(&mut self) -> Result<Vec<u32>, AdapterError>;
    pub async fn headers(&mut self, uid: u32) -> Result<Option<Vec<u8>>, AdapterError>;
    pub async fn message(&mut self, uid: u32) -> Result<Option<Vec<u8>>, AdapterError>;
    pub async fn mark_seen(&mut self, uid: u32) -> Result<(), AdapterError>;
}
pub enum ImapSecurity { Tls, StartTls }
```

### A2A replies — P/a2a.rs

```rust
pub struct PeerReply { pub task_id: String, pub context_id: String /* plus private wait state */ }
impl PeerReply {
    pub async fn wait(self, timeout: std::time::Duration) -> Result<String, AdapterError>;
}
impl A2aAdapter {
    pub fn start_peer_message(self: &Arc<Self>, peer: &str, params: &Value) -> Result<PeerReply, AdapterError>;
}
```

**Tasks**

| ID | Title | Size | Depends on | HOT files |
| --- | --- | --- | --- | --- |
| P03-01 | Shared webhook receiver and boot wiring | M | Plan 01 | daemon serve, platform boot |
| P03-01a | Cancellable adapter workers | M | P03-01 | platform helpers |
| P03-01b | Acknowledged webhook intake | M | P03-01 | platform Inbox |
| P03-02 | Google OAuth and identity verification | M | P03-01 | platforms manifest |
| P03-03 | WhatsApp bridge | M | P03-01a | platform boot |
| P03-04 | WhatsApp Cloud | M | P03-01b | platform boot |
| P03-05 | Google Chat | M | P03-02, P03-01b | platform boot |
| P03-05a | Google Pub/Sub pull | M | P03-05, P03-01a | Google Chat factory |
| P03-06a | Bounded streaming HTTP input | M | P03-01 | HTTP transport |
| P03-06 | Signal | M | P03-06a, P03-01a | platform boot |
| P03-07a | IMAP transport | M | P03-02 | platforms manifest, lock |
| P03-07b | Email sender authentication and MIME | M | P03-07a | platforms manifest, lock |
| P03-07 | Email | M | P03-07b, P03-01a | platform boot |
| P03-08 | SMS | M | P03-01b | platform boot |
| P03-09a | Bounded WebSocket client and IRC TLS feature | M | P03-07b, P03-06a | platforms manifest, lock, HTTP transport |
| P03-09 | IRC | M | P03-09a, P03-01a | platform boot |
| P03-10 | LINE | M | P03-01b | platform boot |
| P03-11 | Mattermost | M | P03-09a, P03-01a | platform boot |
| P03-12 | ntfy | M | P03-06a, P03-01a | platform boot |
| P03-13 | Teams | M | P03-02, P03-01b | platform boot |
| P03-14 | BlueBubbles | M | P03-01b | platform boot |
| P03-15a | Scoped and bounded Buzz CLI transport | S | P03-01 | — |
| P03-15 | Buzz | M | P03-15a, P03-01a | platform boot |
| P03-16 | Photon | M | P03-06a, P03-01a | platform boot |
| P03-17 | Raft | M | P03-01b | platform boot |
| P03-18 | SimpleX | M | P03-09a, P03-01a | platform boot |
| P03-19a | A2A request and reply correlation | M | P03-01 | — |
| P03-19 | A2A | M | P03-19a | platform boot |
| P03-20a | Retire legacy bridge registration | M | P03-03 | daemon serve |
| P03-20b | Retire legacy Chat registration | S | P03-05, P03-20a | daemon serve |
| P03-20 | Cut over legacy boot and verify gateway replies | M | All other tasks | daemon serve, platform boot |

### P03-01 Shared webhook receiver and boot wiring — M **STRONG**

**Files** — Existing `D/platforms.rs` from Plan 01 (`FACTORIES`), new `D/platforms/other.rs`,
existing `D/serve.rs` (`serve_daemon_with`, `register_wave113_platforms`), existing `P/common.rs` (`Inbox`).

**Read first** — Plan 01's `Boot`, `Binding`, `FACTORIES`, `PlatformAdapter::next_event`; current
`serve::platform_enabled`, `secret_or_cfg`, `InboxPollAdapter::next_inbound`, `http::gateway_router_with_api_server`,
`Inbox::{push,pop,close}`; Python `whatsapp_cloud/adapter.py::WhatsAppCloudAdapter._handle_webhook`.

**Tests first**

- `Inbox::next`, test `inbox_waits_drains_and_closes` in `common.rs`. With a pending read, push one message, read it,
  close, get None; also close with an item queued and drain it first. APIs are missing.
- `other::tests::hook_caps_chunked_and_preserves_bytes`. A 4-byte cap accepts three bytes including CR/LF exactly;
  reject two 3-byte chunks with 413 without executing ingest. Guard is missing.
- `other::tests::paths_require_literal_profile`. `default` yields exact path; `x/{y}` and `a/b` are rejected.

**Do**

1. Implement the header helpers under `platforms::other`. Use the scoped config snapshot and Plan 01's profile field.
   Permit only ASCII letters, digits, underscore and dash in the profile segment (1..64 bytes). No dynamic matcher.
   Use `axum::extract::DefaultBodyLimit::max` for Bytes handlers and a route-layer nonblocking per-binding permit
   acquired before extraction. Exempt only the long-held A2A handler from the single-request permit since it reserves
   separate bounded slots before enqueue. Do not attach a fallback to provider routers.
2. In `common::resolve_setting`, use an explicit `Some("")` as the passed default, without looking at process env.
   Only `None` permits the legacy env fallback. Factories pass explicit Some for option strings resolved by that helper,
   even for unset optional fields. Do not change legacy `from_env` constructors. Add a test using the helper and defaults.
   Add a `Notify` to Inbox. Register the waiter before reading queue/closed state, hold the queue mutex while
   checking/setting closed, notify on push and notify waiters on close. Preserve legacy push and pop semantics;
   the callers that need backpressure count available slots before ingest. Do not hold a blocking guard across await.
3. Use Plan 01's one merge of each state-bound `Binding.webhook` on the gateway listener. If it already merges, keep
   it and test it. Start adapters after binding the socket. Suppress each branch of `register_wave113_platforms`
   when its id is listed in `FACTORIES`. Pass the factory slice explicitly so legacy tests can pass an empty one.
   Until listed, keep that branch available for the default profile. Never run both paths for one provider.

**Accept** — `cargo test -p hermes-platforms inbox_waits_drains_and_closes` and
`cargo test -p hermes-daemon platforms::other::tests` pass. A disabled binding adds no path.

**If** — If Plan 01 renamed the referenced seams, use its accepted equivalents after the coordinator updates this plan.
Do not start another server or add a switch to `Supervisor`.

### P03-01a Cancellable adapter workers — M **STRONG**

**Files** — Existing `D/platforms/other.rs` (add `WorkerAdapter`), read its route helpers.

**Read first** — `serve::WhatsAppBridgeAdapter`, `supervisor::Supervisor::run`, Plan 01 `PlatformAdapter`
lifecycle methods; Python `SignalAdapter._sse_listener` and `disconnect`.

**Tests first** — `worker_starts_once_and_quiesce_joins`. A fake counts starts, owns a guard dropped on cancellation,
and waits without input. Concurrent starts produce one worker. Quiesce returns after the guard drops. The wrapper is missing.

**Do**

1. Add WorkerAdapter and WorkerFuture with the header signatures. Store the one-shot worker factory so it can
   capture owned settings while the worker itself holds the same inner Arc as the outbound paths.
   Delegate all existing and Plan 01 verbs, including `settled`, to the same inner Arc.
2. On `start`, call inner.start once and spawn owned work. Keep state under an async mutex with explicit
   initial/running/stopped states. On `quiesce`, detach the handle from state, abort and await the task, and then
   quiesce inner. On `shutdown` also call inner.shutdown. Terminal producer initialization errors must close its
   input inbox; do not silently show a closed connection as active. Do not run workers from `next_event`.
3. With this wrapper, a producer uses the configured timeouts and reconnect schedule directly. Never briefly put a
   half-initialized connection in shared adapter state. For two-way sockets, close the owned writer on worker exit.

**Accept** — `cargo test -p hermes-daemon worker_starts_once_and_quiesce_joins` passes.

**If** — If Plan 01 already owns background task cancellation, use its lifecycle hook and keep the delegation tests.

### P03-01b Acknowledged webhook intake — M **STRONG**

**Files** — Existing `P/common.rs` (declare `pub mod intake`), new `P/common/intake.rs`.

**Read first** — `Inbox::{push,pop,close}` and Plan 01 `PlatformAdapter::{next_event,settled}`; Python
`WhatsAppCloudAdapter._handle_webhook` and `GoogleChatAdapter._handle_pubsub_message`.


**Tests first** — `batch_stays_pending_until_settled` verifies two events, ordered, 2xx eligibility only after both
acks, and false settlement returns Retry. `full_batch_never_partially_enqueues` fills queue to leave one slot,
then submits two events and checks both are absent. `timed_out_sender_does_not_lose_durable_ack` admits after
HTTP timeout, then resubmits same id for core dedup. The legacy Inbox evicts oldest and has no acknowledgment.

**Do**

1. Use a bounded Tokio channel of (Event, oneshot sender). Use `try_reserve_many` for whole callback batch.
   Empty batch succeeds. One Tokio receiver mutex is safe: the supervisor polls each adapter serially.
   Close sets an explicit state and wakes pending reads and writes. Never hold an OS mutex over await.
2. On dequeue install the exact event id and sender under the synchronous lock before returning the event.
   Plan 01 ensures one outstanding admission per adapter. Match settled on id before completing it. A single
   wall-clock 10 s timeout covers all acks, even on a large batch. Stop on negative or dropped acknowledgment.
   A timeout can precede a commit; the next retry is duty of the same id and durable mailbox.
3. Callback adapters keep their legacy parse/ingest API. Their live path applies the same verified parser and
   directly submits Event. Move provider-native transient metadata (e.g. LINE reply token) beside the event only
   after authentication, using native id to correlate. Clean it on rejected or expired intake.
   Translate `IntakeError` to 503 using provider response shape. Close this intake on quiesce.

**Accept** — `cargo test -p hermes-platforms common::intake` passes.

**If** — For a provider without a native id, derive a stable id from authenticated raw event bytes plus batch index
using existing SHA-256, unless that provider explicitly has no replay guarantee. Never key retries on current time.

### P03-02 Google credential exchange and shared JWT primitives — M **STRONG**

**Files** — Existing `crates/hermes-platforms/Cargo.toml`, `Cargo.lock`, `P/google_chat.rs`;
new `P/google_chat/auth.rs` (declared as `pub mod auth` in `google_chat.rs`).

**Read first** — `transport::{HttpRequest,HttpTransport,FakeTransport,ReqwestTransport::new}`,
`common::{form_encode,now_unix_secs}`, `google_chat::{IdTokenVerifier,verify_http_event_request}`;
Python `google_chat/adapter.py::_load_sa_credentials_from`, `_CHAT_SCOPES`, `_CachedGoogleAuthRequest`,
`GoogleChatAdapter.verify_http_event_request`.


**Tests first** — In `auth.rs`, `assertion_and_refresh_are_profile_local` decodes a locally signed assertion, checks
claims and two simultaneous calls produce one fake request. `id_claims_require_key_issuer_audience_and_time` checks a
signed fixture and rejects wrong audience, expired token, unknown key and altered bytes. Both APIs are missing.

**Do**

1. Promote `ring = "0.17.14"` already in Cargo.lock. Use `ring::signature::RsaKeyPair` and RSA PKCS#1 SHA-256.
   Parse inline service-account JSON or a bounded 64 KiB file (optional UTF-8 BOM). Require `type=service_account`,
   nonblank `client_email`, PKCS#8 `private_key`, and `token_uri=https://oauth2.googleapis.com/token`.
   Reject other credential types or endpoints. An optional `private_key_id` sets `kid`. No ambient ADC lookup.
2. JWT header `{"alg":"RS256","typ":"JWT"}`. Assertion claims `iss=client_email`, `aud=token_uri`, UTC integer
   `iat`, `exp=iat+3600`, and space-separated scope
   `https://www.googleapis.com/auth/chat.bot https://www.googleapis.com/auth/pubsub`. JWS uses unpadded base64url.
   POST form keys `grant_type=urn:ietf:params:oauth:grant-type:jwt-bearer` and `assertion`.
   Require 2xx and JSON `{"access_token":"…","token_type":"Bearer","expires_in":3600}` with positive expiry.
   Refresh 60 s early; use a per-instance Tokio mutex for a single in-flight refresh. Return a fixed error on failure.
3. `verified_rs256` limits token size to 16 KiB and checks three segments, RS256 and nonempty kid. Select a unique
   `kty=RSA` key matching kid, with optional `use=sig` and `alg=RS256`. Use ring RSA modulus/exponent verification.
   After verifying signature require exact issuer, exact string audience, integer `exp>now`, `iat<=now+60`, and
   optional `nbf<=now+60`. Ignore token URLs and supplied certs. Reject duplicate matching keys.
4. Fetch keys at fixed `https://www.googleapis.com/oauth2/v3/certs`. Cache valid sets for 300 s and coalesce refresh.
   Unknown kid fails closed until next scheduled refresh. Require issuer `https://accounts.google.com` or
   `accounts.google.com`, verified boolean email and nonblank email. P03-05 applies its exact email allowlist.

**Accept** — `cargo test -p hermes-platforms google_chat::auth` passes using local key fixtures and HTTP fakes.

**If** — Use the pre-existing base64 engine and no-redirect transport. If a local source lacks the locked ring
implementation, report the missing package to the coordinator. Keep account and OAuth errors free of raw bodies.

### P03-03 WhatsApp bridge — M

**Files** — Existing `D/platforms.rs` (`FACTORIES`), new `D/platforms/whatsapp.rs` (`build`),
existing `P/whatsapp.rs` (`PlatformAdapter for WhatsAppAdapter`).

**Read first** — `WhatsAppConfig::configured_bridge`, `WhatsAppAdapter::{verify_bridge,poll_once,send}`,
`serve::WhatsAppBridgeAdapter::next_inbound`; Python `WhatsAppAdapter._poll_messages`, `_read_bridge_token`.

**Tests first** — `bridge_binding_drives_poll_and_reply` in the factory. Build with port and profile token fixture,
run one loopback proof, poll and reply via the same adapter. Expect one inbound stanza and a quoted reply.
`bridge_disabled_does_not_poll` has valid settings plus `enabled=false`. The factory does not exist.

**Do**

1. Keep config-first precedence for `bridge_url/WHATSAPP_BRIDGE_URL`, `bridge_port/WHATSAPP_BRIDGE_PORT` and
   `bridge_token/WHATSAPP_BRIDGE_TOKEN` as in `register_wave113_platforms`. A port must be 1..65535.
   Require explicit URL or port and a token. Read scoped file `<profile.home>/whatsapp/session/.bridge-token`
   or `<profile.home>/platforms/whatsapp/session/.bridge-token` per Python `_session_dir` (prefer the latter),
   or use `session_path` if configured. Then try the Rust legacy `<profile.home>/.bridge-token`.
   Read at most 4 KiB. Treat unreadable, oversized or empty as absent.
2. Keep `poll_once`'s proof and address pinning. Add `next_event` in the concrete adapter using the current bridge
   queue pattern. Use P03-01a for the single polling worker so a supervisor timeout cannot cancel a destructive drain.
   Wait with `Inbox::next`. Poll every 500 ms while healthy. Emit one stable event per wamid. Wrap with
   `Event::legacy` and classify `@g.us` as group. Share the instance for all verbs and close on quiesce.
3. Use `allow_from/WHATSAPP_ALLOWED_USERS` with `WHATSAPP_ALLOW_FROM` alias,
   `group_allow_from/WHATSAPP_GROUP_ALLOWED_USERS` with `WHATSAPP_GROUP_ALLOW_FROM` alias,
   `require_mention/WHATSAPP_REQUIRE_MENTION` default false. Preserve Plan 01's group policy and native targeting.
   Account is validated bridge origin. Add the factory entry, with `webhook=None`.

**Accept** — `cargo test -p hermes-daemon bridge_binding` and `cargo test -p hermes-platforms whatsapp::tests` pass.

**If** — Reuse the current 500 ms wait/shutdown shim if Plan 01 already migrated it to persistent work. Keep the
bridge proof and never retry with an unpinned, authenticated request.

### P03-04 WhatsApp Cloud — M

**Files** — Existing `D/platforms.rs` (`FACTORIES`), new `D/platforms/whatsapp_cloud.rs` (`build`, GET, POST),
existing `P/whatsapp_cloud.rs` (`handle_webhook_body`, inbound wait).

**Read first** — `verify_handshake`, `verify_signature`, `parse_webhook_payload`, `webhook_identity_matches`,
`WhatsAppCloudAdapter::handle_webhook_body`; Python `WhatsAppCloudAdapter._handle_verify`, `_handle_webhook`,
`_dispatch_payload`.

**Tests first** — In the factory, `meta_handshake_and_signed_delivery` checks plain text challenge, 403 on wrong token,
401 on a changed signed byte, 200 and one queued text on valid send, 200 and zero on replay. Use
`object=whatsapp_business_account`, configured `entry.id`, `value.metadata.phone_number_id` and
`messages:[{id:"wamid.test",from:"15550001",type:"text",text:{body:"hi"}}]` under `entry[].changes[].value`.
`meta_wrong_account_is_ignored` signs an unconfigured phone id; expect 200 and no event. Routes are missing.

**Do**

1. Read `phone_number_id`, `access_token`, `app_secret`, `verify_token` as required; `app_id` and `waba_id` optional.
   Use matching `WHATSAPP_CLOUD_<UPPERCASE_KEY>` names. Preserve config-first precedence in existing registration.
   `api_base` defaults to `GRAPH_API_BASE`, `api_version` to `DEFAULT_API_VERSION=v20.0`.
   Account is phone number id. Sender config is `allow_from/WHATSAPP_CLOUD_ALLOW_FROM` with
   `WHATSAPP_CLOUD_ALLOWED_USERS` alias; `allow_all_users/WHATSAPP_CLOUD_ALLOW_ALL_USERS` defaults false.
2. GET decodes `hub.mode`, `hub.verify_token`, `hub.challenge`. Reuse `verify_handshake` exactly.
   POST accepts raw bytes up to `WEBHOOK_MAX_BODY_BYTES` (3 MiB) and `X-Hub-Signature-256`. Return 401 on
   signature mismatch, 400 on invalid authenticated JSON, 200 empty for valid deliveries, including status-only
   objects, authenticated wrong accounts and duplicates. Share verified normalization from `handle_webhook_body`
   with the live path. Submit the parsed batch through `WebhookIntake`. Delegate live `next_event` and `settled`
   to it, with DM text routes. Keep wamid typing metadata keyed by the original chat and message.
3. Register the same Arc as the outbound sender and route state. Preserve native `reply_to` wamid. Expect any
   valid accepted text promptly to queue, with outbound Graph POST already implemented by `send`.

**Accept** — `cargo test -p hermes-daemon platforms::whatsapp_cloud` and
`cargo test -p hermes-platforms whatsapp_cloud::tests` pass.

**If** — Register the configured public path on Meta's dashboard. A load balancer may rewrite the path but must preserve
the raw body and signature. The existing webhook parser handles media metadata; media retrieval is outside this text plan.

### P03-05 Google Chat HTTP events and replies — M **STRONG**

**Files** — Existing `D/platforms.rs` (`FACTORIES`), new `D/platforms/google_chat.rs` (`build`, POST),
existing `P/google_chat.rs` (`GoogleChatAdapter`, `parse_envelope`, `send`).

**Read first** — `GoogleChatConfig::{validate_config,http_events_audience}`, `verify_http_event_request`,
`extract_message_payload`, `thread_body`, `create_url`; Python `GoogleChatAdapter._build_message_event`,
`verify_http_event_request`, `dispatch_http_event`, and `gateway/platforms/api_server.py::_handle_platform_event_callback`.

**Tests first** — `chat_callback_checks_google_identity_and_preserves_thread` in the factory. Signed fake Google JWT,
expected email, direct event with `type:"MESSAGE"`, `space:{name:"spaces/s",type:"DM"}`, and
`message:{name:"spaces/s/messages/m",sender:{name:"users/u"},text:"hi",thread:{name:"spaces/s/threads/t"}}`.
Expect one Event, route thread name retained, outbound body `{"text":"ok","thread":{"name":"spaces/s/threads/t"}}`.
Wrong audience, expected email or JWT returns 401 with no queued event. No callback or thread routing exists today.

**Do**

1. Read `service_account_json/GOOGLE_CHAT_SERVICE_ACCOUNT_JSON`, then scoped `GOOGLE_APPLICATION_CREDENTIALS`.
   Keep explicit `access_token/GOOGLE_CHAT_ACCESS_TOKEN` as static override; otherwise use P03-02.
   `project_id/GOOGLE_CHAT_PROJECT_ID` aliases `GOOGLE_CLOUD_PROJECT` and
   `subscription_name/GOOGLE_CHAT_SUBSCRIPTION_NAME` aliases `GOOGLE_CHAT_SUBSCRIPTION`.
   `http_events_url/GOOGLE_CHAT_HTTP_EVENTS_URL` chooses HTTP; `api_base` defaults to `CHAT_API_BASE`.
   `http_events_audience/GOOGLE_CHAT_HTTP_EVENTS_AUDIENCE` defaults to `http_events_url`.
   Require nonempty CSV `http_events_service_account_email/GOOGLE_CHAT_HTTP_EVENTS_SERVICE_ACCOUNT_EMAIL` for HTTP.
   `allowed_users/GOOGLE_CHAT_ALLOWED_USERS` and `allow_all_users/GOOGLE_CHAT_ALLOW_ALL_USERS` go to Plan 01.
   Account is Chat project id if given, else normalized audience. An explicit subscription selects P03-05a.
2. POST Authorization Bearer verifies through P03-02 and the exact lowercased CSV allowlist, before JSON dispatch.
   Preserve failure codes from `verify_http_event_request`; return 401 `{"ok":false,"code":"<code>"}`.
   Request is the direct envelope above, normalized event supported by `extract_message_payload`, or Pub/Sub push
   `{"subscription":"projects/p/subscriptions/s","message":{"data":"<base64 JSON>","attributes":{"ce-type":"..."}}}`.
   Require the configured push subscription in `http_events_subscription` key; reject push if
   absent or different. Verify before decoding; ignore non-message event types and bots. Return 200 `{}`.
3. Add `GoogleChatAdapter::with_tokens(self, Arc<ServiceAccountTokens>) -> Self`; keep new and legacy send working.
   Submit the HTTP event through `WebhookIntake`. `next_event` keeps the space type and qualified thread name.
   Keep native message name as id and reply_to. Implement `send_to` through the common send implementation
   after validating the thread belongs to that space. Use `messageReplyOption=REPLY_MESSAGE_FALLBACK_TO_NEW_THREAD`.
   Resolve token once per send, before posting chunks. Use fixed or configured trusted API base only.

**Accept** — `cargo test -p hermes-daemon platforms::google_chat` and
`cargo test -p hermes-platforms google_chat::tests` pass.

**If** — Prefer the direct HTTP mode for initial live setup. Pub/Sub subscription-only config returns a named diagnostic
until P03-05a. If Plan 01 provides an ingress queue that also preserves Route, use it instead of an adapter side map.

### P03-05a Google Pub/Sub pull — M **STRONG**

**Files** — Existing `D/platforms/google_chat.rs` (`build`), existing `P/google_chat.rs` (`next_event`, `settled`),
new `P/google_chat/pull.rs`.

**Read first** — `GoogleChatConfig::validate_config`, `parse_pubsub_push`, `GoogleChatAdapter::ingest_pubsub_push`,
Plan 01 `PlatformAdapter::settled`; Python `GoogleChatAdapter._check_subscription`, `_on_pubsub_message`,
`_handle_pubsub_message`.

**Tests first** — `pull_acks_durable_acceptance_only` in `pull.rs`. Fake two deliveries, one ignored membership
and one text. Ack ignored event immediately; text only on `settled(id,true)`. Verify rejected text sends deadline 0.
Replay must not start a second turn. The pull worker is missing.

**Do**

1. Add one cancellable pull worker for explicit `subscription_name` and no webhook. Require
   `projects/<project>/subscriptions/<sub>` with URL-safe path segments and project match. Require P03-02 OAuth.
2. POST `https://pubsub.googleapis.com/v1/<subscription>:pull` body `{"maxMessages":10}`, capped by free inbox
   slots. Response `{"receivedMessages":[{"ackId":"a","message":{"data":"…","attributes":{"ce-type":"…"}}}]}`.
   Reuse the push decoder and Event normalization for each entry. Set request timeout 15 s and use backoff for
   429/5xx, 1 s on empty. Malformed or ignored events are acknowledged to avoid poison replay.
3. Track each accepted envelope's ack id until Plan 01 settlement. POST `:acknowledge` with `{"ackIds":["a"]}`
   on durable success (including dedup). POST `:modifyAckDeadline` with
   `{"ackIds":["a"],"ackDeadlineSeconds":0}` on retryable rejection. Limit in-flight ack ids to 20, include
   duplicates for the same event id, and let unsent/unsettled IDs expire on shutdown. Do not ack model completion.
4. Remove the subscription-only refusal. HTTP uses its own mode only when no pull subscription is selected.

**Accept** — `cargo test -p hermes-platforms google_chat::pull` passes with no Google account.

**If** — Ack endpoint unavailable means the provider can redeliver. Preserve event ids and Plan 01 dedup; never retry
a settled turn by starting it again in the worker.

### P03-06a Bounded streaming HTTP input — M **STRONG**

**Files** — Existing `P/transport.rs` (`ReqwestTransport`), new `P/transport/lines.rs`.

**Read first** — `ReqwestTransport::new`, `reqwest_error_kind`, `HttpRequest`; Python
`SignalAdapter._sse_listener`, `NtfyAdapter._consume_stream`; read Photon stream setup in P03-16.

**Tests first** — `stream_splits_chunks_and_stops_at_limit` in `lines.rs`. Loopback splits a newline, CRLF and a UTF-8
character across writes; send a line larger than the cap and a redirect to a second socket. Verify exact lines,
typed oversize error, and no redirect request. HTTP transport only exposes buffered requests today.

**Do**

1. Export `pub mod lines` under transport. Implement
   the `open`, `Lines::next` and `Lines::status` functions from Interfaces. Build a no-redirect reqwest client with 10 s
   connect and per-read
   idle timeout, but no total timeout. Reject request bodies or pinned addresses in this GET-only API.
2. Parse newline frames with a bounded partial buffer. Strip one trailing CR. Return the final complete or EOF
   terminated line once, then None. Refuse a line above the cap before growing the partial buffer.
   Return status to caller before consuming any non-success body. Use sanitized status/error categories.
3. Implement `pub fn trusted_stream_url(raw: &str) -> Result<reqwest::Url, &'static str>` accepting HTTPS or cleartext
   on literal loopback only, with no userinfo or fragments. A configured origin may have a base path. Build provider
   paths and queries through URL APIs. Never accept an origin from an event body.

**Accept** — `cargo test -p hermes-platforms transport::lines` passes.

**If** — Keep reconnect policy in the platform. Closing or cancelling a worker must drop its response and socket.

### P03-06 Signal — M

**Files** — Existing `D/platforms.rs` (`FACTORIES`), new `D/platforms/signal.rs` (`build`, worker),
existing `P/signal.rs` (`SignalAdapter`, `parse_envelope`).

**Read first** — `SignalAdapter::{ingest_envelope,rpc_url,send}`, `build_send_params`; Python
`SignalAdapter.connect`, `_sse_listener`, `_handle_sse_line`, `_handle_envelope`.

**Tests first** — `signal_sse_drives_same_adapter` in the factory. Scoped account `+15550100` leads to
`/api/v1/events?account=%2B15550100`. Feed comment, split `data: {"envelope":{"sourceNumber":"+15550101",
"dataMessage":{"message":"hi","timestamp":1000}}}` line, and malformed JSON. Expect one event, then a JSON-RPC
`send` with recipient `+15550101`. No production SSE connection today.

**Do**

1. Require `http_url/SIGNAL_HTTP_URL` (alias Rust `SIGNAL_SIDECAR_URL`) and `account/SIGNAL_ACCOUNT`. No URL
   means absent even though Python constructor has loopback fallback `http://127.0.0.1:8080`. Account is configured
   Signal account. Use `allowed_users/SIGNAL_ALLOWED_USERS` and `group_allow_from/SIGNAL_GROUP_ALLOWED_USERS`,
   groups disabled when empty, `require_mention/SIGNAL_REQUIRE_MENTION` false, `ignore_stories` true.
2. Install P03-01a worker. Probe `GET /api/v1/check` for 200, then P03-06a GET `/api/v1/events?account=…`
   with Accept text/event-stream and 256 KiB line cap. Skip comments, process each JSON `data:` line
   via `ingest_envelope`, ignore non-messages and wrong linked account if present.
   Retry in 2 to 60 s, with up to 20% jitter as upstream. Reconnect on idle read failure after 120 s.
3. Deliver a stable event id from native identity and timestamp; direct replies use source number or UUID
   and group replies use the parser's group routing. Preserve Note-to-Self and filter other self echoes.
   Apply group allowlist before the queue and carry mention addressing into Event. Register with no webhook.

**Accept** — `cargo test -p hermes-daemon signal_sse_drives_same_adapter` and
`cargo test -p hermes-platforms signal::tests` pass.

**If** — Require an operator-run signal-cli daemon in HTTP mode. Never attempt a second receive channel for the account.

### P03-07a IMAP transport — M **STRONG**

**Files** — Existing `crates/hermes-platforms/Cargo.toml`, `Cargo.lock`, `P/email.rs` (declare `pub mod imap`),
new `P/email/imap.rs`.

**Read first** — `email::{EmailConfig,ParsedEmail,EmailAdapter::ingest_message}`; Python
`EmailAdapter._connect_imap`, `_fetch_new_messages`, `_mark_uid_consumed`, and `_PREAUTH_FETCH`.
Read cached async-imap 0.12.0 `Client::login`, `Session::{select,uid_search,uid_fetch,uid_store}`, `Fetch::section`.


**Tests first** — `imap_select_and_fetch_do_not_set_seen` scripts an isolated loopback IMAP identity with a local
test TLS connector, UIDVALIDITY 9, UID 42. Capture commands; headers/body use PEEK and `mark_seen` sends STORE.
`imap_rejects_large_literal_and_invalid_certificate` verifies no unbounded literal or plaintext login. No IMAP client exists.

**Do**

1. Add `async-imap = { version = "0.12.0", default-features = false, features = ["runtime-tokio"] }` and use locked
   versions `tokio-rustls 0.26.6`, `webpki-roots 1.0.12`, `futures-util 0.3.34`. Use the same rustls provider as
   reqwest. The coordinator must supply vetted offline sources for async-imap and its dependency closure before this
   task. This lane found the async-imap source but no imap-proto cache entry.
2. Use verified hostname TLS before login. For STARTTLS, upgrade only after successful greeting and STARTTLS
   response. Reject extra buffered bytes before upgrading. Use 15 s command deadlines. Require a successful
   INBOX SELECT and nonzero UIDVALIDITY. Map failures to fixed adapter messages without origin credentials or raw mail.
3. `UID SEARCH UNSEEN` returns ascending ids, cap work to 50 per poll. Header fetch uses `BODY.PEEK[HEADER.FIELDS
   (FROM SUBJECT MESSAGE-ID IN-REPLY-TO DATE AUTHENTICATION-RESULTS)]<0.65537>`. Reject over 64 KiB.
   Message fetch uses `BODY.PEEK[]<0.1048577>`, reject over 1 MiB. Bound the underlying read budget per command
   as well so a misbehaving server cannot return an unbounded literal. Consume only the requested UID.
   Mark seen with `UID STORE <uid> +FLAGS.SILENT (\\Seen)`, never expunge.

**Accept** — `cargo test -p hermes-platforms email::imap` passes against the loopback fixture.

**If** — The executor never fetches dependencies remotely. If the coordinator cannot supply the vetted dependency
closure, the Mailbox API is a blocked prerequisite. Do not substitute a partial handwritten IMAP parser.

### P03-07b Email sender authentication and MIME — M **STRONG**

**Files** — Existing `crates/hermes-platforms/Cargo.toml`, `Cargo.lock`, `P/email.rs` (declare `pub mod incoming`),
new `P/email/incoming.rs`.

**Read first** — `email::{parse_email,extract_addr_spec,ParsedEmail}`; Python `_verify_sender_authentication`,
`_ar_clauses`, `_auth_props`, `_domains_aligned`, `EmailAdapter._parse_fetched_message`.

**Tests first** — `sender_auth_pins_first_header_and_aligned_clause` rejects a matching lower header, misaligned
pass, quoted fake property and missing pin; accepts receiver-pinned DMARC and exact aligned SPF/DKIM.
`mime_prefers_plain_body` decodes a two-part plain/HTML email without including attachment data. Both seams are missing.

**Do**

1. Add `mailparse = "0.16.1"` for MIME and header unfolding. Coordinator provisions vetted offline package closure
   before this task. Add `pub fn authenticated_sender(raw_headers: &[u8], pin: &str) -> Result<String, AdapterError>`.
   Parse exactly one From address with `mailparse::addrparse_header`. Only the first Authentication-Results can
   authorize, and its service id must equal the configured receiver's normalized id. Never trust `Received-SPF`.
   Scan clauses respecting quotes, escapes and nested comments. Reject duplicate DMARC, then allow passing DMARC
   matching optional header.from, one aligned SPF pass (smtp.mailfrom/smtp.from/envelope-from), or a DKIM
   pass with matching header.d (fallback header.from). Use exact ASCII lowercased domain equality. Python accepts
   some parent/subdomain pairs; strict equality avoids authorization drift at shared domains.
2. Add `pub fn parse_message(raw: &[u8], expected_from: &str) -> Result<ParsedEmail, AdapterError>`.
   Parse with `mailparse::parse_mail`, match the single From again, decode headers and charsets. Choose first
   non-attachment text/plain part, fall back to decoded literal text/html without loading links. Bound depth to 16, part
   count to 128 and
   decoded text to 64 KiB. Pass header fields through the `ParsedEmail` type. Never cache attachments in this task.

**Accept** — `cargo test -p hermes-platforms email::incoming` passes.

**If** — Requires a receiving mail server that removes inbound Authentication-Results claiming its own service id.
Reject unknown or mismatched From headers before issuing the full-body fetch.

### P03-07 Email — M **STRONG**

**Files** — Existing `D/platforms.rs` (`FACTORIES`), new `D/platforms/email.rs` (`build`, mail worker),
existing `P/email.rs` (`LettreSmtpTransport`, `EmailAdapter`).

**Read first** — `LettreSmtpTransport::new`, `EmailAdapter::{ingest_message,build_reply,record_thread}`,
`hermes_gateway::admission::PlatformAdmission`; Python `EmailAdapter._check_inbox`,
`_fetch_new_messages`, `_connect_smtp`, `_sender_accepted`.

**Tests first** — `email_fetches_authorized_body_then_replies_in_thread` in the factory: spoofed header requests no
body; a valid sender gives event `9:42`. SMTP capture has `Subject: Re: Hello` and
`In-Reply-To: <m@test.example>`. Before `settled` no STORE. Today the adapter only accepts injected messages.

**Do**

1. Require `address/EMAIL_ADDRESS`, scoped `EMAIL_PASSWORD`, `imap_host/EMAIL_IMAP_HOST` and
   `smtp_host/EMAIL_SMTP_HOST`. Ports `imap_port/EMAIL_IMAP_PORT=993` and `smtp_port/EMAIL_SMTP_PORT=587`.
   `imap_security/EMAIL_IMAP_SECURITY=tls`, `smtp_security/EMAIL_SMTP_SECURITY=starttls` unless port 465
   (`tls`). Support tls and starttls. Use lettre `relay` and `starttls_relay` respectively.
   `imap_tls_verify/EMAIL_IMAP_TLS_VERIFY` and `smtp_tls_verify/EMAIL_SMTP_TLS_VERIFY` default true.
   Refuse false, plain connections, `require_authenticated_sender=false` and `EMAIL_TRUST_FROM_HEADER=true`.
   These unsafe Python opt-outs are outside the gateway's sender trust model.
2. Require `authserv_id/EMAIL_AUTHSERV_ID`; `poll_interval/EMAIL_POLL_INTERVAL=15` seconds, minimum 1.
   `default_subject/EMAIL_DEFAULT_SUBJECT="Hermes Agent"`, account is canonical inbox address.
   Read `allowed_users/EMAIL_ALLOWED_USERS` and `allow_all_users/EMAIL_ALLOW_ALL_USERS`; apply exact normalized
   sender admission before body fetch, including admitted pairs from Plan 01 if supported by its preflight seam.
3. Worker uses P03-07a and P03-07b. Poll until shutdown, take only free queue slots, verify receiver stamp and
   sender before fetching. Mark denied or malformed stable messages seen; transient fetch faults leave them unseen.
   Bind pending UID to Event id `<UIDVALIDITY>:<UID>`. Keep native Message-ID for the reply header.
   On `settled(id,true)`, send UID to worker through a bounded channel to mark it seen only if UIDVALIDITY matches.
   On retryable rejection leave unseen. Use `OutboundMessage.reply_to` to look up per-message subject and avoid
   replacing reply context when the same sender has two open emails. A fresh route uses default subject.
4. Build one SMTP/IMAP account per profile via `FACTORIES`, without webhook.

**Accept** — `cargo test -p hermes-daemon email_fetches_authorized_body_then_replies_in_thread` and
`cargo test -p hermes-platforms email::tests` pass.

**If** — Email that cannot be safely preauthorized must not cause a body fetch. If Plan 01 lacks a pairing preflight,
use the configured email allowlist for preflight and the normal gateway authorization again on dispatch.

### P03-08 SMS — M

**Files** — Existing `D/platforms.rs` (`FACTORIES`), new `D/platforms/sms.rs` (`build`, POST),
existing `P/sms.rs` (`validate_webhook_signature`, `ingest_webhook`, `next_event`).

**Read first** — `twilio_signature`, `validate_twilio_signature`, `SmsConfig`, `parse_inbound_webhook`;
Python `SmsAdapter._handle_webhook`, `_twiml_response`.

**Tests first** — `twilio_signed_form_route` in factory. Form `From=%2B15550101&To=%2B15550100&Body=hi&MessageSid=SM1`;
sign it with a synthetic token and configured external HTTPS URL. A wrong Host header does not affect verification.
Changed Body returns 403. Send twice, enqueue one DM and return empty TwiML twice. Route is missing.

**Do**

1. Require `account_sid/TWILIO_ACCOUNT_SID`, `auth_token/TWILIO_AUTH_TOKEN`, `from_number/TWILIO_PHONE_NUMBER`,
   and explicit external `webhook_url/SMS_WEBHOOK_URL` (legacy Rust alias `TWILIO_WEBHOOK_URL`).
   Require HTTPS with no userinfo or fragment. `api_base/TWILIO_API_BASE_URL` defaults to `DEFAULT_API_BASE`.
   Use number as account id. Admission uses `allowed_users/SMS_ALLOWED_USERS` and `allow_all_users/SMS_ALLOW_ALL_USERS`.
2. POST accepts URL-encoded UTF-8 form up to 65,536 bytes. Reject duplicate keys or invalid encoding.
   Verify `X-Twilio-Signature` using the configured full public URL and decoded form fields. Do not build the URL
   from Host, forwarding headers or incoming query. Require To to match this account. Fail closed even if legacy
   Python disabled signature validation with an omitted URL. Invalid signature returns 403.
3. Return `application/xml` and `<?xml version="1.0" encoding="UTF-8"?><Response></Response>` on 200,
   400, 403 and 413. Drop empty text and own-number echoes. `MessageSid` is the event id. Keep 86,400 s
   replay dedup through durable core; do not record a SID if the queue is full. Keep SMS send at up to 1600
   characters per chunk plus the existing multipart numbering rules. Reply through REST after TwiML response.

**Accept** — `cargo test -p hermes-daemon twilio_signed_form_route` and `cargo test -p hermes-platforms sms::tests` pass.

**If** — Provider signs the exact configured public URL including query. Proxies can rewrite internal routing only.

### P03-09a Bounded WebSocket client and IRC TLS feature — M **STRONG**

**Files** — Existing `crates/hermes-platforms/Cargo.toml`, `Cargo.lock`, `P/transport.rs` (declare `pub mod ws`),
new `P/transport/ws.rs`.

**Read first** — `transport::ReqwestTransport::new`, P03-06a `trusted_stream_url` (reuse when present), existing
`irc::TcpIrcTransport::ensure_connected`; Python `MattermostAdapter._ws_connect_and_listen`,
`SimplexAdapter._ws_listener`. In the Cargo cache read `tokio_tungstenite::client_async_tls_with_config`,
`tungstenite::protocol::WebSocketConfig`, and `irc::client::Client::from_config`.

**Tests first** — `ws_refuses_redirect_and_oversize` in `ws.rs`. A loopback HTTP upgrade responds 307 with a
second loopback target. Never dial the second listener. With a valid upgrade, reject a frame larger than 1 MiB.

**Do**

1. Add `tokio-tungstenite = { version = "0.30.0", features = ["rustls-tls-webpki-roots"] }` and
   `futures-util = "0.3.34"` from the lock. Enable `tls-rust` on the existing irc 1.1.0 dependency.
   Use the workspace rustls provider, trusted roots, and hostname validation.
2. `pub type Socket = WebSocketStream<MaybeTlsStream<TcpStream>>`.
   `pub async fn connect(url: &str) -> Result<Socket, TransportError>` validates wss or ws on literal loopback,
   forbids userinfo or fragments, opens configured host:port with a 10 s deadline, and calls
   `client_async_tls_with_config` once on that stream (avoid automatic redirect handling).
   Set 1 MiB max message and frame, 2 MiB max write buffer and fixed external error messages.
3. The callers own cancellation and ping/pong, and never hold a blocking mutex across await.

**Accept** — `cargo test -p hermes-platforms transport::ws` passes with loopback sockets only.

**If** — If the extra IRC TLS feature's lock dependencies are absent from the executor cache, the coordinator must
prepare them offline before this task. Do not enable a native TLS backend that disables hostname validation.

### P03-09 IRC — M **STRONG**

**Files** — Existing `D/platforms.rs` (`FACTORIES`), new `D/platforms/irc.rs` (`build`, worker),
existing `P/irc.rs` (`IrcLineTransport`, `IrcAdapter`, add a production irc-client transport).

**Read first** — `IrcConfig::{from_env,tcp_transport}`, `IrcAdapter::{ingest_line,next_inbound,send}`,
`format_privmsg`, `split_message`; Python `IRCAdapter.connect`, `_handle_line`, `_handle_privmsg`.

**Tests first** — `irc_registers_joins_and_routes_privmsg` in factory. Script PASS/NICK/USER, 001 welcome, JOIN,
PING/PONG, one channel message and one DM. Expect reply to channel or sender respectively, then EOF/reconnect.
The TCP adapter has no registration, and direct replies currently use the bot nickname as destination.

**Do**

1. Read `server/IRC_SERVER`, `channel/IRC_CHANNEL` required; `nickname/IRC_NICKNAME=hermes-bot`,
   `port/IRC_PORT=6697`, `use_tls/IRC_USE_TLS=true`, `server_password/IRC_SERVER_PASSWORD`,
   `nickserv_password/IRC_NICKSERV_PASSWORD`, `max_message_length=450`. Keep old `IrcConfig::from_env`;
   new factory passes port explicitly. Account joins configured server, channel and nickname only.
2. Use the irc crate's configured TLS, identify and read stream, with a shared sender handle. Send registration
   and await 001 within 30 s before JOIN. Let crate handle PING/PONG, nick conflict fallback, optional NickServ
   identify and join. Honor server and NickServ passwords only over TLS. Allow plaintext for literal loopback tests.
   Reject whitespace or CR/LF/NUL in routing tokens. Use native PRIVMSG sender and target. A private target equal
   to the active nick routes to sender nick. Channel messages route only to the configured channel.
3. `allowed_users/IRC_ALLOWED_USERS` compares lowercased authenticated IRC account-tag, never an unauthenticated
   remote nickname; request account-tag capability. Fail closed for remote peers without account evidence, a security
   difference from Python's nickname checks. Only controlled loopback tests may use plain nick fixtures.
   Keep `split_message` and 510-byte wire-line budget. Retain 300 ms flood delay between chunks.
   For IRCv3 tag `msgid`, use it as stable event id. Otherwise synthesize a unique id for the live line only.
4. Register one worker, which drops connection on EOF and restarts with backoff, and no webhook.

**Accept** — `cargo test -p hermes-daemon irc_registers_joins_and_routes_privmsg` and
`cargo test -p hermes-platforms irc::tests` pass.

**If** — An IRC network with no authenticated account tags cannot provide sender admission by nickname.
Keep the failure explicit at startup or on missing capability.

### P03-10 LINE — M

**Files** — Existing `D/platforms.rs` (`FACTORIES`), new `D/platforms/line.rs` (`build`, POST),
existing `P/line.rs` (`ingest_event`, per-event reply token and inbound wait).

**Read first** — `verify_line_signature`, `parse_webhook_event`, `resolve_chat`, `event_reply_token`,
`LineAdapter::consume_reply_token`; Python `LineAdapter._handle_webhook`, `_dispatch_event`, `_consume_reply_token`.

**Tests first** — `line_authenticates_and_routes_reply_tokens` in factory. Send a signed
`{"events":[{"type":"message","webhookEventId":"e","source":{"type":"user","userId":"u"},
"message":{"type":"text","id":"m","text":"hi"},"replyToken":"t"}]}`. Expect 200 text `ok` and one DM
event, then outgoing reply with token t. Wrong HMAC returns 401 and a replay does not consume another token.
Today no webhook binds the adapter.

**Do**

1. Require `channel_access_token/LINE_CHANNEL_ACCESS_TOKEN` and `channel_secret/LINE_CHANNEL_SECRET`.
   `api_base` defaults to the existing LINE API base. Require `bot_user_id/LINE_BOT_USER_ID` as stable account id.
   Verify it with `GET /v2/bot/info` at adapter start. This added key supports profile collision checks.
   Keep `allowed_users/LINE_ALLOWED_USERS`,
   `allowed_groups/LINE_ALLOWED_GROUPS`, `allowed_rooms/LINE_ALLOWED_ROOMS` and
   `allow_all_users/LINE_ALLOW_ALL_USERS` false. Distinguish Group and Channel(room) sources.
2. Verify raw 1 MiB POST with `X-Line-Signature`. Return 401 `invalid signature`, 400 `bad json`,
   413 `payload too large`, or 200 `ok`. Require object and an array if events is present. Empty batch is a
   valid health probe. Use `webhookEventId` for replay and message id for quoting. Ignore bot and lifecycle
   events. Submit the authenticated batch through `WebhookIntake`.
3. Key the reply token by message id and timestamp. After `REPLY_TOKEN_TTL_SECS=50` s use the push fallback.
   Mark consumed atomically when sending. Do not use a later same-chat message's token for an earlier reply.
   `next_event` and `settled` delegate to the intake. Keep the native source kind.

**Accept** — `cargo test -p hermes-daemon line_authenticates_and_routes_reply_tokens` and
`cargo test -p hermes-platforms line::tests` pass.

**If** — Register the unified POST URL with LINE. Unhandled postbacks and rich-media fetches remain outside text delivery.

### P03-11 Mattermost — M

**Files** — Existing `D/platforms.rs` (`FACTORIES`), new `D/platforms/mattermost.rs` (`build`, worker),
existing `P/mattermost.rs` (`MattermostAdapter`, `parse_ws_event`, `send_to`).

**Read first** — `MattermostConfig`, `MattermostAdapter::{with_bot_user_id,ingest_ws_event,send}`,
`build_post_payload`; Python `MattermostAdapter.connect`, `_ws_connect_and_listen`, `_handle_ws_event`,
`_apply_channel_gating`.

**Tests first** — `mattermost_ws_challenge_and_thread_reply` in factory. Fake REST users/me returns bot and username,
WS sees authentication_challenge, sends own/system posts, then a mentioned post `id=p` with `root_id=r`.
Only the last queues; reply POST `/api/v4/posts` has channel and `root_id=r`. Before this task no socket reads.

**Do**

1. Require `url/MATTERMOST_URL` and `token/MATTERMOST_TOKEN`. Account is configured URL plus authenticated bot id
   if available at bind time. `reply_mode/MATTERMOST_REPLY_MODE=off`, accept `off` or `thread`.
   `require_mention/MATTERMOST_REQUIRE_MENTION=true`, `allowed_channels/MATTERMOST_ALLOWED_CHANNELS`,
   `free_response_channels/MATTERMOST_FREE_RESPONSE_CHANNELS`, and `allowed_users/MATTERMOST_ALLOWED_USERS`.
2. Before opening WS, authenticate `GET /api/v4/users/me` and remember bot id and username. Convert URL scheme
   to ws/wss and append `/api/v4/websocket`. Send
   `{"seq":1,"action":"authentication_challenge","data":{"token":"..."}}`.
   Accept provider success response or hello after challenge; do not ingest before authenticated handshake.
   Respond to ping. Read text or binary JSON and `event=posted`, then decode JSON string in `data.post`.
   Reject own posts, system posts, `props.from_bot=true` through Event.bot, and malformed or other events.
3. DM when `data.channel_type=D`; other channels are gated by configured allowlist and mention, except free
   response channels. Remove only bot's mention. Thread uses `post.root_id`, or top-level post id if thread mode
   and non-DM. `send_to` sends that root id instead of mistaking the last message id for the root.
   Use bounded inbox with `next_event`, stable post id and shared instance. No webhook.

**Accept** — `cargo test -p hermes-daemon mattermost_ws_challenge_and_thread_reply` and
`cargo test -p hermes-platforms mattermost::tests` pass.

**If** — If the provider delivers both hello and OK, either order should start exactly one subscription. A disconnected
connection drops local message state but shared durable dedup still owns retries.

### P03-12 ntfy — M

**Files** — Existing `D/platforms.rs` (`FACTORIES`), new `D/platforms/ntfy.rs` (`build`, worker),
existing `P/ntfy.rs` (`parse_stream_event`, `NtfyAdapter::next_event`, `send`).

**Read first** — `build_auth_header`, `publish_headers`, `parse_stream_event`, `NtfyAdapter::ingest_event`;
Python `NtfyAdapter._run_stream`, `_consume_stream`, `_fatal_status`, `_on_message`, `send`.

**Tests first** — `ntfy_https_stream_and_publish` in factory (loopback HTTP fixture). Mixed keepalive, echo-tag,
wrong-topic and valid `{"event":"message","id":"n","topic":"in","message":"hi","time":100}` lines yield one event.
Auth on GET and publish, and publish targets configured topic with `X-Tags: hermes-agent`.
`ntfy_public_publisher_not_an_identity` verifies opt-in and topic-only sender. No stream worker exists.

**Do**

1. Use config-first `server/NTFY_SERVER_URL=https://ntfy.sh`, require `topic/NTFY_TOPIC`,
   `publish_topic/NTFY_PUBLISH_TOPIC` defaults to subscription, `token/NTFY_TOKEN` required for remote servers,
   `markdown/NTFY_MARKDOWN=false`. `allowed_users/NTFY_ALLOWED_USERS` gives topic names, not people.
   Require new bool `private_topic` default false for non-loopback, an operator assertion that publish and subscribe
   are access-controlled server-side. A read token alone says nothing about who can publish.
2. Use P03-06a to GET `/<topic>/json?poll=false` with auth via `build_auth_header` (Basic for user:password,
   Bearer otherwise), timeout 90 s and line cap 64 KiB. Python retry sequence 2, 5, 10, 30, 60 s;
   401 stops with `ntfy_unauthorized`, 404 stops with `ntfy_topic_not_found`. Never take an URL or
   candidate sender from publisher-controlled fields. Require matching topic and use that topic as user and chat.
3. Pass messages through `ingest_event` excluding echo tags, empty and non-message events. Use the stable id,
   no webhook and lowercase `hermes-agent` tag on replies. Outbound text limit 4096 characters.
   Account is configured origin and subscription topic. Set a distinct publish topic to avoid confusing clients.

**Accept** — `cargo test -p hermes-daemon ntfy_` and `cargo test -p hermes-platforms ntfy::tests` pass.

**If** — No portable publisher identity exists on the ntfy event. Use a private topic ACL for the configured
publishers; public topic migration must explicitly change the provider setup.

### P03-13 Microsoft Teams — M **STRONG**

**Files** — Existing `D/platforms.rs` (`FACTORIES`), new `D/platforms/teams.rs` (`build`, POST),
existing `P/teams.rs` (`validate_service_url`, `TeamsAdapter::ingest_activity`, `send_to`, new `BotFrameworkTokens`).

**Read first** — `validate_service_url`, `token_request`, `is_valid_conversation_id`, `parse_activity`,
`TeamsAdapter::{bot_ids,access_token,send}`, P03-02 `verified_rs256`; Python
`TeamsAdapter.connect`, `_on_message`, `_activity_mentions_bot`, `_send_via_conv_ref`.
Python delegates auth to the Teams SDK. Verify key metadata and channel endorsements on a real bot before rollout.

**Tests first** — `teams_activity_binds_token_tenant_and_service` in factory. JWT from local fixture key, app1,
`channelId=msteams`, tenant1, recipient 28:app1, service URL matching signed claim, valid DM activity.
Expect 200 and one Event. Wrong tenant, audience, issuer, recipient, service or endorsement queues zero.
Outbound mock records `v3/conversations/c/activities`, plus native reply id when present. No HTTP receiver today.

**Do**

1. Require `client_id/TEAMS_CLIENT_ID`, `client_secret/TEAMS_CLIENT_SECRET`, `tenant_id/TEAMS_TENANT_ID`.
   Use configured `service_url/TEAMS_SERVICE_URL`, default `DEFAULT_SERVICE_URL`; `require_mention/TEAMS_REQUIRE_MENTION`
   false. Apply `allowed_users/TEAMS_ALLOWED_USERS` and `allow_all_users/TEAMS_ALLOW_ALL_USERS`.
   Account is tenant plus app id. Restrict tenant id to GUID or the current documented id charset before token URL use.
2. Implement `BotFrameworkTokens::new(http: Arc<dyn HttpTransport>) -> Self` and
   `async fn verify(&self, jwt: &str, client_id: &str) -> Result<Value, &'static str>`.
   Fetch keys from fixed commercial Bot Framework discovery
   `https://login.botframework.com/v1/.well-known/openidconfiguration`.
   Require issuer `https://api.botframework.com` and exact HTTPS
   `https://login.botframework.com/v1/.well-known/keys` JWKS URL. Reuse P03-02 RS256 and cache policy.
   Require key endorsement `msteams` when endorsements are present. Do not accept emulation or Azure user JWTs.
3. POST requires Authorization Bearer, `channelId=msteams`, tenant matches in all supplied tenant fields
   (`conversation.tenantId`, `channelData.tenant.id`), and recipient is configured app id or `28:<id>`.
   Require signed serviceurl claim to agree with Activity `serviceUrl`. Validate URL using parsed HTTPS origin,
   standard port, allowed hostname, no credentials/query/fragment. Refuse malformed JSON (400) or mismatches (401/403).
   Accept bot lifecycle messages as 200 empty; pass only user message activities to the normalizer.
4. Keep personal/groupChat/channel kinds and Azure object id when present. Native activity id is stable.
   Apply mention gate using matching entity id, or tag fallback if no mention entities, and an owned reply target.
   Preserve validated service URL for the same conversation and use it only there. Keep configured URL for
   proactive cron sends. Use the existing token cache and record sent ids for mention/reply routing.

**Accept** — `cargo test -p hermes-daemon teams_activity_binds_token_tenant_and_service` and
`cargo test -p hermes-platforms teams::tests` pass.

**If** — Commercial tenant only in this task. Sovereign metadata and SDK-specific Invoke or card response semantics
require their own verified contract. Never accept arbitrary activity-provided service URLs.

### P03-14 BlueBubbles — M

**Files** — Existing `D/platforms.rs` (`FACTORIES`), new `D/platforms/bluebubbles.rs` (`build`, POST),
existing `P/bluebubbles.rs` (`webhook_authorized`, `ingest_webhook`, inbound wait).

**Read first** — `webhook_authorized`, `extract_record`, `parse_webhook`, `BlueBubblesAdapter::send`; Python
`BlueBubblesAdapter._webhook_token`, `_parse_webhook_body`, `_handle_webhook`, `_register_webhook`.

**Tests first** — `bluebubbles_webhook_auth_and_chat_guid` in factory. Test accepted x-guid header,
password query alias, invalid credential, a form-wrapped JSON fixture and nested data.chats[0].guid.
From-me and reaction fixtures return 200 `ok` and add no event. Today the auth helper is unmounted.

**Do**

1. Require `server_url/BLUEBUBBLES_SERVER_URL` and `password/BLUEBUBBLES_PASSWORD`.
   `private_api_enabled` false, enable only if the server reports capability or explicit configured true.
   `require_mention/BLUEBUBBLES_REQUIRE_MENTION=false`, optional `mention_patterns/BLUEBUBBLES_MENTION_PATTERNS`,
   `allowed_users/BLUEBUBBLES_ALLOWED_USERS`, `home_channel/BLUEBUBBLES_HOME_CHANNEL`.
   Account is the server URL without password. Require HTTPS or loopback HTTP.
2. Authenticate in Python priority order query password, query guid, x-password, x-guid, x-bluebubbles-guid.
   First nonempty value wins. Reject duplicate auth fields or absent password. Use constant-time helper and return
   401 `{"error":"unauthorized"}`. Filter auth-bearing query and headers from request traces.
3. Accept JSON `{"type":"new-message","data":{"guid":"m","text":"hi","chats":[{"guid":"iMessage;-;chat"}],
   "handle":{"address":"alice@example.test"}}}` or form containing JSON in payload, data or message.
   Return 400 `{"error":"invalid payload"}` for malformed input and 200 text `ok` for valid or ignored.
   Skip own messages, tapbacks, and non-message events with existing parser. Use guid for stable event id
   and group when flag is set or guid contains `;+;`. Use configured mention rules before queue.
4. Use current outbound chat GUID handling and `WebhookIntake` through `next_event`. Set the callback in BlueBubbles
   so boot does not register a second route and shutdown does not remove a live registration.

**Accept** — `cargo test -p hermes-daemon bluebubbles_webhook_auth_and_chat_guid` and
`cargo test -p hermes-platforms bluebubbles::tests` pass.

**If** — Prefer a BlueBubbles callback header where the provider supports it. A password in callback query must be
redacted by the reverse proxy too.

### P03-15a Scoped and bounded Buzz CLI transport — S **STRONG**

**Files** — Existing `P/buzz.rs` (`CommandBuzzTransport`, `BuzzCliTransport::run`, `BuzzAdapter::send` errors).

**Read first** — `CommandBuzzTransport::{new,run}`, `build_send_args`, `parse_send_receipt`; Python `_exec_buzz`,
`_configured_cli_path`, `_resolve_private_key`, `_resolve_auth_tag`.

**Tests first** — `buzz_child_env_and_output_are_bounded` in buzz.rs. Run a disposable fixture binary with a dummy
scoped value. It receives the selected env, text via stdin and no unrelated marker env; outputs exceeding 1 MiB
return a fixed refusal. An aborted or timed-out child is reaped. Current subprocess inherits env and buffers output.

**Do**

1. Add `pub fn scoped(binary: String, relay: String, key: String, auth_tag: Option<String>) -> Self` on
   `CommandBuzzTransport`. Retain `new` for legacy callers. Gateway uses only scoped. For scoped transport set
   env_clear plus the PATH needed for a PATH-based binary and the scoped BUZZ_RELAY_URL, BUZZ_PRIVATE_KEY
   and optional BUZZ_AUTH_TAG. Supply plaintext input through piped stdin and no shell.
2. Set kill-on-drop and 30 s deadline including stdin/write/read. Read both output streams concurrently with
   one 1 MiB cap per stream. On overrun or timeout kill and reap owned child. Return typed success only for
   successful process completion. Redact provider detail in errors; never include stdout, stderr, key or argv
   containing user content. Preserve receipt parsing of `{"accepted":true,"event_id":"..."}`.

**Accept** — `cargo test -p hermes-platforms buzz_child_env_and_output_are_bounded` passes.

**If** — Legacy subprocess behavior is only for old callers. The gateway must not fall back to the ambient path
for credentials. Use an absolute configured executable when it needs a nonstandard installation.

### P03-15 Buzz — M

**Files** — Existing `D/platforms.rs` (`FACTORIES`), new `D/platforms/buzz.rs` (`build`, poll worker),
existing `P/buzz.rs` (`BuzzAdapter::ingest_event`, `next_event`).

**Read first** — `BuzzConfig`, `BuzzAdapter::{new,ingest_event,send}`, `parse_event`, `build_send_args`; Python
`BuzzAdapter.connect`, `_poll_channel`, `_seed_channel`, `_handle_events`, `_is_addressed`, and
`buzz_cursors.py::BuzzCursorMixin`.

**Tests first** — `buzz_polls_sends_and_persists_same_second_ids` in factory. Fake users get and channels list,
seed at second 100. Supply two new events at second 101 plus an echo and repeat one after restart. Two user events,
one reply with original id on `--reply-to`, and no replay. No worker today.

**Do**

1. Require `relay_url/BUZZ_RELAY_URL` (wss), profile secret `BUZZ_PRIVATE_KEY` (hex or nsec), optional
   scoped `BUZZ_AUTH_TAG`. `cli_path/BUZZ_CLI_PATH=buzz`, `channels/BUZZ_CHANNELS` empty means all joined,
   `home_channel/BUZZ_HOME_CHANNEL` optional, `poll_interval/BUZZ_POLL_INTERVAL=4` s, clamp minimum 1 s.
   `require_mention/BUZZ_REQUIRE_MENTION=true`, `allowed_users/BUZZ_ALLOWED_USERS` normalized hex pubkeys,
   `platforms.buzz.reply_to_mode/BUZZ_REPLY_TO_MODE` default `first` (accept `off`, `first`, `all`).
   `reply_in_thread/BUZZ_REPLY_IN_THREAD=false` explicitly overrides to off.
   `transport/BUZZ_TRANSPORT=auto` uses CLI polling, also accept `poll`; explicit `websocket` is unsupported.
   The Python WebSocket direct mode and npub aliases are outside this polling task.
2. Call `users get` to verify and learn pubkey, `channels list` to get channel ids and DM metadata. Poll
   `messages get --channel <id> --limit 50` and `--since <ts>` once seeded. Enforce strict
   64-hex sender pubkeys and event ids at the CLI boundary. The trusted CLI owns relay signature/identity validation.
   Accept kind 9, 45001 and 45003. Skip own events, reaction-only users, and unaddressed group messages;
   honor configured mentions and native p-tags. DMs route only in discovered DM channels.
3. Use ordered (created_at,id) batches, inclusive since, up to 500 seen ids per channel. Save a private
   profile-local cursor using `hermes_config::atomic_write_with_mode`, path `buzz-cursors-rs.json`, format
   `{"<channel>":{"last_ts":101,"seen":["<id>"]}}`. On a new channel seed history without delivering it, but on
   reconnect restore before polling. Update through durable settlement only, for a contiguous accepted/ignored prefix.
   A full batch may have more data at the same timestamp; never silently skip it. Report the saturation and
   preserve its cursor until a later wider provider read or operator action.
4. Bind one scoped worker with live shared inbox. Keep reply anchor delivery using the existing CLI send parser.
   Use account id from configured relay and a nonsecret configured `self_pubkey/BUZZ_SELF_PUBKEY` or boot identity;
   use the discovered pubkey to filter echoes and reject a mismatch. No webhook.

**Accept** — `cargo test -p hermes-daemon buzz_polls_sends_and_persists_same_second_ids` and
`cargo test -p hermes-platforms buzz::tests` pass.

**If** — A real relay needs membership for the dedicated agent identity. No raw relay event bypasses the trusted CLI.

### P03-16 Photon — M

**Files** — Existing `D/platforms.rs` (`FACTORIES`), new `D/platforms/photon.rs` (`build`, worker),
existing `P/photon.rs` (`PhotonAdapter::ingest_event`, `next_event`, `send`).

**Read first** — `PhotonConfig`, `parse_inbound_event`, `record_sent`, `PhotonAdapter::post`;
Python `PhotonAdapter._sidecar_headers`, `_inbound_loop`, `_on_inbound_line`, `_dispatch_inbound`;
`photon/sidecar/index.mjs` `tokenOk`, `handleInbound`, and `/send` branch.

**Tests first** — `photon_inbound_and_send_share_sidecar_token` in factory. Fixture authenticates `GET /inbound`,
sends blank heartbeat, duplicate of one text event and read receipt, then closes. Expect one Event and an
authenticated POST `/send` for the same space. No NDJSON reader today.

**Do**

1. Require `sidecar_token/PHOTON_SIDECAR_TOKEN` and `sidecar_url/PHOTON_SIDECAR_URL`, or
   explicit `sidecar_port/PHOTON_SIDECAR_PORT` on loopback (upstream port 8789). Require trusted origin,
   use URL as account id. The operator configures `PHOTON_PROJECT_ID` and `PHOTON_PROJECT_SECRET` on sidecar.
   `markdown/PHOTON_MARKDOWN=true`, `require_mention/PHOTON_REQUIRE_MENTION=false`, `allowed_users/PHOTON_ALLOWED_USERS`,
   `allow_all_users/PHOTON_ALLOW_ALL_USERS` false, `home_channel/PHOTON_HOME_CHANNEL` optional.
2. Read GET `/inbound` NDJSON with `X-Hermes-Sidecar-Token` on the same configured origin as send.
   Use 1 MiB frame cap for this text plan. Ignore blank heartbeat, malformed frames, read receipts, and ids from
   `record_sent`. Copy upstream 1 s to 30 s reconnect delays. A 401 is a terminal credential refusal.
   Example frame `{"messageId":"m","space":{"id":"s","type":"dm"},"sender":{"id":"u"},
   "content":{"type":"text","text":"hi"}}`. Use space group type and existing parser; stable messageId feeds core.
3. Existing reply sends `{"spaceId":"s","text":"ok","format":"markdown"}` to POST `/send`, accepting provider
   receipt. Preserve text mode when selected. No webhook. Worker shutdown drops its client and does not stop sidecar.

**Accept** — `cargo test -p hermes-daemon photon_inbound_and_send_share_sidecar_token` and
`cargo test -p hermes-platforms photon::tests` pass.

**If** — The local sidecar is required in both directions; the gateway never creates a second Spectrum/gRPC client.

### P03-17 Raft — M

**Files** — Existing `D/platforms.rs` (`FACTORIES`), new `D/platforms/raft.rs` (`build`, wake/activity routes),
existing `P/raft.rs` (`content_field_present`, `RaftAdapter`, `ActivityQueue`).

**Read first** — `parse_wake_payload`, `extract_delivery_id`, `RaftAdapter::{ingest_wake_body,report_activity,send}`,
`ActivityQueue::drain`; Python `RaftAdapter._handle_wake`, `_handle_activity`, `_handle_activity_drain`,
`_has_content_field`, `_validate_activity_event`, `_spawn_bridge`, `send`.

**Tests first** — `raft_signed_wake_activity_and_drain` in factory. Missing token returns 401, mixed-case nested
content and oversized body return 400 and 413. A valid wake returns 202, queues one trusted WAKE_PROMPT with id.
Authenticated activity drains once with dropped counter. Existing wake scanner checks only top-level fields,
and routes do not exist.

**Do**

1. Require `bridge_token/RAFT_BRIDGE_TOKEN`, `runtime_session/RAFT_RUNTIME_SESSION=default`,
   `max_body_bytes=16384` (1..1 MiB), and scoped `RAFT_PROFILE` for real replies via operator-run Raft CLI.
   Use runtime session as chat and Raft profile as account. Admit `raft-bridge` as the sole Plan 01 principal.
   Current Rust sender id is raft. Change to Python's `raft-bridge` and update existing test expectations.
2. POST base path `/webhooks/raft/<profile>` accepts `{"eventId":"wake-1"}` or empty body. Validate
   `X-Raft-Bridge-Token` in constant time before deserialize. Recursively reject keys body, content, message,
   messages, preview, snippet, text, case-insensitively even with null value. Use upstream priority in
   `WAKE_ID_KEYS`. Success 202 `{"ok":true,"runtimeSession":"default"}`. 400 errors use
   `{"ok":false,"error":"invalid_json"}`, `invalid_payload` or `content_not_allowed`.
   401 uses `unauthorized`, 413 `payload_too_large`, 503 `not_ready` with runtimeSession.
3. POST suffix `/activity` requires same auth and validates `raft-activity.v1`, safe scalar keys eventId,
   sessionId, hookEventName, occurredAt, status ok/error and upstream optional allowlist. Cap toolInput/toolOutput
   at 4096 characters. Return 202 `{"ok":true}`. GET suffix `/activity/drain?max=200` authenticates and
   returns `{"schema":"raft-activity-drain.v1","events":[],"dropped":0}`. Clamp max 1..500, queue cap 500.
   Count dropped oldest entries since last drain. Return an error for invalid events instead of logging submitted data.
4. Use `WebhookIntake` for the wake turn and await settlement before 202. Preserve upstream wake-only behavior.
   The agent uses the scoped Raft CLI to fetch and reply after WAKE_PROMPT. Verify actual tool and provider delivery
   in the account test because the adapter receipt covers only the wake. Never use wake fields as tool arguments.

**Accept** — `cargo test -p hermes-daemon raft_signed_wake_activity_and_drain` and
`cargo test -p hermes-platforms raft::tests` pass.

**If** — Run the bridge with the configured `RAFT_PROFILE`, `RAFT_CHANNEL_TOKEN` equal to the webhook token,
and `raft --profile <profile> agent bridge --wake-adapter wake-channel --wake-channel-endpoint <wake URL>`.
Real end-to-end requires the profile's terminal tool and Raft CLI login. Keep body-bearing Raft traffic on that
Raft channel. No activity-log entry substitutes for a delivered reply.

### P03-18 SimpleX — M **STRONG**

**Files** — Existing `D/platforms.rs` (`FACTORIES`), new `D/platforms/simplex.rs` (`build`, worker),
existing `P/simplex.rs` (`SimplexTransport`, `SimplexAdapter::ingest_chat_item`, `parse_chat_item`).

**Read first** — `send_cmd`, `make_corr_id`, `SimplexAdapter::send`, `UnconfiguredSimplexTransport`;
Python `SimplexAdapter._ws_listener`, `_handle_event`, `_on_new_chat_items`, `_on_new_chat_item`,
`_send_ws`, `_send_command`, `_send_cmd`.

**Tests first** — `simplex_websocket_receives_and_writes_to_numeric_chat` in factory. Fixture opens one websocket,
sends a newChatItems batch with contact 5, meta.itemId 12, message hi and an own echo. Expect one Event and frame
`{"corrId":"hermes-...","cmd":"/_send @5 json [{...}]"}`. Close connection while a send is pending; the
send returns unavailable rather than hanging. No live transport exists.

**Do**

1. Require explicit `ws_url/SIMPLEX_WS_URL`; upstream conventional `ws://127.0.0.1:5225` is the documented
   endpoint, not ambient opt-in. Accept wss or literal loopback ws. Account is daemon URL; when remote,
   protect access using an operator-managed authenticated tunnel. `group_allowed/SIMPLEX_GROUP_ALLOWED`
   default empty (no groups), `allowed_users/SIMPLEX_ALLOWED_USERS` numeric contact ids,
   `allow_all_users/SIMPLEX_ALLOW_ALL_USERS=false`. Do not mutate contacts on the daemon as part of this text task.
   If `auto_accept/SIMPLEX_AUTO_ACCEPT=true` is explicitly configured, fail with a named unsupported setting.
2. Add a production implementation of `SimplexTransport` with bounded mpsc (32) commands and a oneshot for
   local write completion. One task owns socket read/write, uses P03-09a and retries after 2 to 60 s.
   Ping every 20 s, require pong in 20 s; do not reconnect merely on application idle. At EOF fail all
   outstanding send and call waiters, never replay commands. `call` correlates unique corrId with 30 s timeout;
   `send_ws` completes after writing, even when daemon omits the response.
3. Parse a top-level response or `resp` object. Correlated replies do not enter the inbox. `newChatItem` is
   the item envelope; `newChatItems.chatItems` can be an array or object. Keep direct and group routing using
   `parse_chat_item` and `ingest_chat_item`. Set native id from `chatItem.meta.itemId` and use only
   unsigned decimal chat/contact/group ids in outgoing commands. Group routes use `group:<id>`.
   Keep the 8000 character upstream text budget. No webhook.

**Accept** — `cargo test -p hermes-daemon simplex_websocket_receives_and_writes_to_numeric_chat` and
`cargo test -p hermes-platforms simplex::tests` pass.

**If** — Use an operator-run SimpleX daemon with joined contacts and groups. The adapter never runs arbitrary
chat commands extracted from incoming text.

### P03-19a A2A request and reply correlation — M **STRONG**

**Files** — Existing `P/a2a.rs` (`A2aAdapter`, `PendingReplies`, `send`), new `P/a2a/peer.rs` (declare `mod peer`).

**Read first** — `message_context_id`, `extract_context_id`, `extract_message_id`, `extract_text`,
`ingest_message_send`, `take_reply`; Python `A2AAdapter._prepare_task`, `_finalize_task`,
`_await_reply`, `security.wrap_inbound`.


**Tests first** — `peer_replies_isolate_equal_context_and_message_ids`. Same params from two peers, two independent
routes. Reverse reply order, verify both get their own text. `late_reply_cannot_complete_next_task`: timeout first,
then queue second on same context and observe late first send rejected. Legacy FIFO lacks authenticated task waits.

**Do**

1. Derive internal route from adapter namespace, authenticated peer and validated external context. Use existing
   SHA-256 helper model with a serialized tuple to prevent delimiter collisions. Return upstream `ctx-…` when
   context absent, stable for a retry using authenticated peer and message id. Task identity scoped to peer,
   context and stable message id. Require nonempty `messageId`, at most 128 opaque ASCII bytes, same bound
   on optional context. User identity is the verified peer, never role, metadata or forwarding header.
2. Frame all text as external peer input before creating Event, including leading slash. Use exact upstream
   PRIVACY_PREFIX and safe quoting for the configured peer name. Do not extract file data/URLs, embedded tool
   instructions, push target, or transport settings. Use a bounded waiter map (32 active) keyed by internal
   chat plus event id. Atomically reserve before enqueue. Return the same pending or cached outcome on replay,
   conflict if params for the id changed. Retain up to 500 completed results for 10 minutes in memory.
3. Match managed replies by internal chat and `OutboundMessage.reply_to`, which Plan 01 sets to native message id.
   Never use `take_reply` FIFO for managed callers. Notify all waiters on completion/rejection; waiter timeout or
   disconnect releases that HTTP waiter without allowing it to claim a subsequent result. Quiesce wakes all with
   `[agent shutting down]`. Use `Inbox::next`; keep existing legacy methods and tests operational.
4. Reject stale sends with a fixed error. Prevent a managed first chunk from completing a turn that is still
   streaming. Set adapter capabilities to final-text only for managed replies and give it a 64 KiB text budget.
   In Plan 01 delivery, a full final reply is one operation or a bounded error, never a partial successful task.

**Accept** — `cargo test -p hermes-platforms a2a::peer` and legacy `cargo test -p hermes-platforms a2a::tests` pass.

**If** — If Plan 01 does not provide the original message id to final `send_to`, fix that contract before
enabling A2A. Matching by oldest context waiter would leak replies across peer or task boundaries.

### P03-19 A2A — M **STRONG**

**Files** — Existing `D/platforms.rs` (`FACTORIES`), new `D/platforms/a2a.rs` (`build`, Agent Card and POST),
existing `P/a2a.rs` (`agent_card`, `build_agent_card`).

**Read first** — `AgentCardOptions`, `jsonrpc_result`, `jsonrpc_error`, `build_task`, `send_message_response`;
Python `A2ARequestHandler.do_GET`, `do_POST`, `A2AAdapter._rpc_message_send`, and
`security.A2ASecurityContext.capture`, `wrap_inbound`, `redact_outbound`.

**Tests first** — `a2a_routes_verified_peer_and_returns_task` in factory. Send JSON-RPC with a peer token and
a valid text part, assert ROLE_AGENT reply Task for that context. Missing token, untrusted token, or unknown method
take the correct status/code with no queued event. `a2a_card_advertises_authenticated_unary_only` checks URL and
auth scheme. HTTP layer is missing today.

**Do**

1. Read `agent_name/A2A_AGENT_NAME="Hermes Agent"`,
   `agent_description/A2A_AGENT_DESCRIPTION="Hermes Agent — a general-purpose agent reachable over A2A."`,
   required HTTPS `public_url/A2A_PUBLIC_URL` (full POST URL), and `reply_timeout/A2A_REPLY_TIMEOUT=300` seconds
   in 1..300. Require scoped `A2A_PEER_TOKENS` CSV of name:token or `A2A_BEARER_TOKEN` for a single peer
   called `shared`. Reject duplicates and invalid names. Trusted names from `A2A_TRUSTED_PEERS` or
   `a2a.trusted_peers`. Empty means deny all unless explicit `A2A_ALLOW_ALL_USERS=true`, which still requires
   valid peer credentials. Use exact principal names for Plan 01 admission, never client-supplied IP hints.
2. Mount GET suffix `/.well-known/agent-card.json` and legacy `/.well-known/agent.json` under the same peer
   authentication. Python serves a public card; require credentials on the shared listener. Return name, description,
   URL and default empty skills, streaming=false and pushNotifications=false. Set auth_required=true.
3. POST requires Authorization Bearer matching one scoped token, JSON Content-Type, 1 MiB body cap and
   `jsonrpc="2.0"` with scalar id. Use 401/-32050 unauthorized, 403/-32052 untrusted peer,
   400/-32700 bad JSON, 200/-32602 bad params, 200/-32601 method not found, 429/-32051 rate limited
   (60 starts/minute per peer), and 503 when draining/full. Only `SendMessage` and `message/send` supported.
   Request for both `{"jsonrpc":"2.0","id":1,"method":"SendMessage","params":{"message":{"role":"ROLE_USER",
   "messageId":"msg1","parts":[{"text":"hi"}]}}}`. Reject non-text parts for this interface.
4. Await P03-19a correlated final text after authorizing sender. Bound in-flight requests. Format
   `{"jsonrpc":"2.0","id":1,"result":{"task":{"id":"task-…","contextId":"ctx-…","status":{
   "state":"TASK_STATE_COMPLETED","message":{"role":"ROLE_AGENT","parts":[{"text":"ok","mediaType":"text/plain"}]}}}}}`
   using existing builders (including timestamp and artifact fields). Legacy method result is the task directly.
   Timeout returns TASK_STATE_FAILED and `[agent did not reply in time]`. Leading `[INPUT_REQUIRED]` produces
   TASK_STATE_INPUT_REQUIRED with marker removed. Apply the gateway's credential egress scrub and redact email
   addresses before the terminal task is stored or returned. Use `hermes_security::SecretScanner::redact_text` on
   `RegexSecretScanner`. Mask ASCII email addresses with [EMAIL] using an ASCII scanner over UTF-8 boundaries. Approved
   peers use the configured profile,
   subject to the same external-message tool policy as other platform senders.

**Accept** — `cargo test -p hermes-daemon a2a_` and `cargo test -p hermes-platforms a2a::tests` pass.

**If** — No tokenless A2A on the shared listener. Deploy path rewrite for clients that expect a root well-known URL.
Reject task methods, push configuration and streaming with method-not-found, matching Agent Card capabilities.

### P03-20a Retire legacy bridge registration — M

**Files** — Existing `D/serve.rs` (`WhatsAppBridgeAdapter`, `register_wave113_platforms` and tests).

**Read first** — `WhatsAppBridgeAdapter::next_inbound`, `platform_registration_constructs_configured_adapters`,
new `platforms::whatsapp::build`; Python `WhatsAppAdapter._poll_messages`.

**Tests first** — `legacy_boot_omits_whatsapp_bridge` builds the legacy path with valid bridge settings.
Assert it never creates a bridge instance, even if the factory table is empty. Before removal, the old branch
builds under that test-only condition. Keep the production factory test from P03-03.

**Do**

1. Remove the legacy WhatsApp branch and its `WhatsAppBridgeAdapter` type and implementations. Keep Cloud and Chat
   behavior and the remaining legacy configuration test. Remove obsolete assertions referring to a legacy bridge.
2. Run the P03-03 factory test to verify the active registration still uses the account identity, proof and polling.

**Accept** — `cargo test --offline -p hermes-daemon legacy_boot_omits_whatsapp_bridge` and
`cargo test --offline -p hermes-daemon bridge_binding` pass.

**If** — If Plan 01 already deleted the definitions, verify the new factory and omit the duplicate removal.

### P03-20b Retire legacy Chat registration — S

**Files** — Existing `D/serve.rs` (`register_wave113_platforms` and tests).

**Read first** — legacy Google branch in `register_wave113_platforms`,
`platform_registration_constructs_configured_adapters`, new `platforms::google_chat::build`;
Python `GoogleChatAdapter.verify_http_event_request`.

**Tests first** — Add `legacy_boot_omits_google_chat` with valid legacy Chat settings; demonstrate that the old
constructor builds a sender-only instance with the test-only empty factory table from P03-20a.

**Do**

1. Remove the Google legacy branch, remove any old auth/refusal test that calls that constructor directly, and
   keep the Cloud branch and the legacy empty-config test intact until P03-20.
2. Run the new callback test to prove the remaining factory mounts a working HTTP event route.

**Accept** — `cargo test --offline -p hermes-daemon legacy_boot_omits_google_chat` and
`cargo test --offline -p hermes-daemon chat_callback_checks_google_identity_and_preserves_thread` pass.

**If** — If Plan 01 already deleted the definitions, verify the new factory and omit the duplicate removal.

### P03-20 Cut over legacy boot and verify gateway replies — M **STRONG**

**Files** — Existing `D/serve.rs` (`serve_daemon_with`, legacy `register_wave113_platforms` call and tests),
`D/platforms.rs` (catalog tests), new `crates/hermes-daemon/tests/other_platforms_gateway.rs`.

**Read first** — `serve_daemon_with`, `platform_registration_constructs_configured_adapters`,
`http::gateway_router_with_api_server`, `supervisor::Supervisor::run`, Plan 01 `Catalog` and `ChatHandler`;
Python `gateway/platforms/api_server.py::_handle_platform_event_callback`.

**Tests first**

- `gateway_other_platform_catalog` confirms all 17 ids appear exactly once, a disabled known factory is absent,
  and duplicate accounts across profiles fail catalog validation. Verify Telegram and the other primary adapters
  still have their paths or workers when configured. Today only three of the 17 boot.
- `gateway_other_platforms_round_trip` in the integration test boots with local provider fixtures, fixed turn answer
  `pong`, and isolated temporary profile stores. Run one accepted, rejected, and replayed delivery for SMS and one
  WhatsApp polling delivery. Check native conversation targets, exact reply counts, and health. Verify the SMS
  webhook exists on the gateway router only. The old serve path cannot deliver a reply through the registry.

**Do**

1. Confirm `serve_daemon_with` uses Plan 01 profile Catalog and real ChatHandler for all 17. If Plan 01 has not
   wired that live entry point, wire it here with its per-profile supervisor, frozen shared registry and normal
   shutdown channel. Use the same listener and state-bound merge for A2A, WhatsApp Cloud, Chat, SMS, LINE, Teams,
   BlueBubbles and Raft. Keep /api/status, /health/detailed and the API server fallback.
2. Remove the remaining Cloud registration branch, `register_wave113_platforms`, `InboxPollAdapter`,
   and their legacy call and tests. Keep `read_profile_doc`, `cfg_str` and `cfg_bool` where other callers remain.
   Replace obsolete module comments with the actual factory behavior.
3. For tests inject the normal Plan 01 turn runner seam and loopback provider HTTP responses only at the network
   edge. Authenticate, enqueue, wait for durable claim, reply, and settle through the real binding and supervisor.
   Run both fixtures in a named secondary profile and ensure default registry is untouched.
   Assert exactly one turn for a duplicate stable id; health shows the two active ids and no secret/account value.

**Accept** — `cargo test --offline -p hermes-daemon gateway_other_platform` passes both tests, and
`cargo test --offline -p hermes-platforms` passes adapter tests.

**If** — If Plan 01 lacks a production boot or test seam, its coordinator must land that seam before this task.
Do not wire adapters into `LoggingHandler` or count a returned webhook acknowledgment as a successful agent reply.

## Out of scope

Rich media retrieval, new native tools, provider setup UIs, sidecar provisioning, transport modes expressly excluded
above and additional provider surfaces. Google ambient credentials, Teams sovereign tenant metadata, direct Buzz
relay WebSocket, SimpleX contact enrollment, and A2A task management/SSE/push remain separate. Raft keeps its
wake-only transport and verifies replies in Raft itself through the upstream CLI workflow.

## Order and parallel work

After Plan 01 accepts its registry, admission and lifecycle contracts, start P03-01. Then start P03-01a, P03-01b and P03-02.
Independent transport work can overlap platform work while files are disjoint. Apply platform registration tasks
one at a time because they all edit `D/platforms.rs`. Keep P03-02, P03-07a, P03-07b and P03-09a sequential on
the manifest and lock. P03-06a and P03-09a share transport.rs. P03-05a waits for the Chat factory. P03-20 runs last.
HOT paths are `D/serve.rs`, `D/platforms.rs`, `D/platforms/other.rs`, `P/common.rs`, `P/transport.rs`,
`crates/hermes-platforms/Cargo.toml`, `Cargo.lock` and `D/platforms/google_chat.rs`.
Coordinator provisions offline dependency sources before assigning dependent work. Send only this plan's header and
the assigned task to the executor, with accepted prerequisite revisions. Relay the test report and changed paths.

## Final check

Run from the repository root after all tasks land. The tests use ephemeral providers and a fake turn runner.

```sh
set -eu
export CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=4
cargo test --offline -p hermes-platforms
cargo test --offline -p hermes-daemon gateway_other_platform -- --nocapture
git diff --exit-code -- .gitignore
```

Expected: all platform crate tests pass. Gateway test runner reports both gateway catalog and round-trip tests as ok.
Round trip proves one reply in the original conversation, zero for unauthorized traffic, zero extra for replay,
and no gateway webhook on the dashboard. The final command produces no diff.

Live smoke: Send unique text through each of the configured accounts, request a fixed echo, and check one matching reply
at the originating target. Test Chat and Mattermost in an existing thread, both IRC channel and DM, Google pull and HTTP
separately, and Google after a token refresh. Meta handshake, Twilio signature/proxy URL, Google bearer audience,
Teams channel endorsements, and native reply tokens need provider credentials or a real test account.
Signal, BlueBubbles, Photon, SimpleX, Buzz, IRC, ntfy and WhatsApp require their real upstream service or sidecar.
Email needs test IMAP and SMTP accounts with the receiving MTA stamp. For A2A use two separately configured peers
and repeat one messageId, then assert independent task replies. For Raft send a real inbox message and verify the
gateway-owned wake runs the profile's CLI workflow and the reply arrives on the real Raft conversation.
Record one receipt per platform with synthetic or operator-approved test account messages only.
