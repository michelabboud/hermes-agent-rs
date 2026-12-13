# Dashboard login, webapp windows, and provider token renewal

**Goal** Sign in through a protected dashboard, open a second dashboard window, and chat with a dashboard-connected
provider. Confirm identity, logout, child-window redemption and credential renewal through the existing console.

**State today** Checked at Rust `2c2ff29`. `dashboard_api::status_json` reports auth off.
`dashboard_api::auth_me` returns loopback identity. `dashboard_api_chat::post_ws_ticket` mints loopback tickets.
`http::dashboard_guard` accepts loopback Host and gates writes. `dashboard_api_stubs::routes` returns 501 for
window-ticket and the SPA fallback serves generic HTML at `/webapp/window`. `BindConfig::validate_loopback`
refuses remote socket binds. `dashboard_api_oauth::start_anthropic` starts manual PKCE, and
`save_anthropic_pkce_credentials` writes the profile singleton. `turn_factory::hydrated_pool_credentials_at`
ignores the singleton, and `make_transport_with_provider` lacks native routes for Nous, xAI OAuth and Qwen OAuth.

**Upstream reference** Current Python `hermes_cli/dashboard_auth/routes.py` registers 11 HTTP methods including
native authorize/token/refresh. The window-handoff trio is in `hermes_cli/web_routers/webapp.py`. Model sign-in,
OAuth refresh and Anthropic pool references are listed by exact symbol in the tasks. The route counts in the gap
summary predate additions.

**Threat sketch**

- Dev mode: not set by the owner yet; written to the strictest level (sensitive). Dashboard control can expose profile data and start agent tools.
- A remote anonymous client or foreign browser origin must never reach dashboard data, mutations or usable sockets.
- Require one authenticated owner over a configured HTTPS origin. Keep upstream IdP and inference authorities pinned.
- Keep replayable credentials out of URLs/logs. Bound ticket/PKCE state and consume one-use grants atomically.
- Provider refresh races login and disconnect. Compare the stored grant before updating and preserve unrelated rows.

**Decisions**

- Serve remote dashboards through an HTTPS proxy on a dedicated origin, with both daemon listeners bound to loopback.
  Exact Host/Origin checks and full auth run inside the daemon. Direct LAN HTTP would expose bearer credentials.
- Keep the built-in anonymous loopback mode for existing local users. When auth is configured, gate all data
  and action routes, including loopback requests. A proxy in front of anonymous mode alone offers no app auth.
- Support Basic, Nous Dashboard OAuth, self-hosted OIDC with pinned owner subject, and the provisioned bearer.
  Support one interactive owner at a time. Provider model tokens cannot grant dashboard access.
- Keep sessions opaque, per daemon and revocable. Avoid shared signing keys, persistent revocation state and
  multi-worker semantics for this daemon. Re-login after restart. Use existing profile files for LLM credentials.
- Give no bundled model provider a loopback dashboard PKCE start. No upstream bundled profile registers the hook.
  Keep the named device flows and external cards. Avoid guessing which provider registered which callback.
- **OWNER** Retain Rust's already shipped manual Anthropic dashboard sign-in while adding its chat consumer.
  Current Python treats Anthropic as external in the dashboard. If the owner requires Python's exact policy, hide
  the dashboard start/submit and keep the singleton reader for CLI-created files. Use the shipped Rust flow by default.
- Attempt legacy Qwen refresh only for an explicitly selected legacy route. A refused grant reports discontinued
  sign-in with current alternatives. Avoid advertising new Qwen OAuth as available.

**Interfaces**

- Listener state and auth routes belong to `hermes-daemon`. See D1–D9b for Rust interfaces, exact wire payloads
  and error responses. `dashboard.public_url` defaults to empty. For public use set an exact HTTPS origin and
  configure Basic, Nous Dashboard OAuth, self-hosted OIDC or the deployment token as specified in D3.
- Browser auth uses `hermes_session_at`, `hermes_session_rt` and optional `hermes_session_pkce`.
  Native desktop uses the authorization-code handoff and Bearer JSON. Sockets use short-lived query tickets
  minted by `POST /api/auth/ws-ticket`. These are independent of `POST /api/providers/oauth/{provider_id}/start`.
- `hermes-llm` validates and exchanges the provider grant and builds vendor-scoped transports. `hermes-agent`
  owns credential resolution, persistence and chat routing. `hermes-store` owns the auth.json read/write policy.
  Files are `<profile>/.anthropic_oauth.json`, `<profile>/auth.json`, and legacy `~/.qwen/oauth_creds.json`.
  The plan adds no SQL, schema, database, or second credential store.
- Webapp handoff is `POST /api/webapp/window-ticket`, `POST /webapp/window-session`, `GET /webapp/window`.
  W1/W2 specify both wire modes. Local return shape preserves the existing SPA credential format. Public
  handoff uses the authenticated browser cookie family and returns no raw dashboard token.

### Shared Rust contracts

Read the named symbols in dependency files on the executor's checkout. The interfaces below are available after their
implementing dependencies land. `Path`, `Value`, `Response`, `HttpState`, `Transport` and `TransportError` are the
existing crate types. An empty/absent optional config setting uses the defaults in this header or its declaring task.

| Owner and module | Cross-task interface |
| --- | --- |
| llm `anthropic` | `AnthropicTransport::with_native_oauth(AnthropicConfig) -> Result<Self, TransportError>` |
| llm `oauth_refresh` | `RefreshReply { access_token: String, refresh_token: Option<String>, fields: Value }` |
| llm `oauth_refresh` | `refresh_xai(refresh: &str, cached_endpoint: Option<&str>) -> RefreshResult` |
| llm `oauth_refresh` | `refresh_nous(refresh: &str, scope: Option<&str>) -> Result<RefreshReply, RefreshError>` |
| llm `oauth_refresh` | `refresh_qwen(refresh: &str) -> Result<RefreshReply, RefreshError>` |
| llm `oauth_refresh` | `validate_xai_endpoint(url: &str) -> Result<(), RefreshError>` |
| llm `oauth_refresh` | `nous_inference_base(candidate: Option<&str>) -> &'static str` |
| agent `provider_refresh` | `Provider::{Nous, Xai, Qwen}`; slugs `nous`, `xai-oauth`, `qwen-oauth` |
| agent `provider_refresh` | `UsableCredential { access: String, base: String }` |
| agent `provider_refresh` | `initial_base(home: &Path, provider: Provider) -> Result<String, String>` |
| daemon `dashboard_auth` | `Channel::{Browser, Native}`; `AuthError::{Invalid, Expired, Capacity, Unavailable}` |
| daemon `dashboard_auth` | `Identity { user_id, email, display_name, org_id, provider }` (owned strings) |
| daemon `dashboard_auth` | `DashboardAuth::required(&self) -> bool`; `origin(&self) -> Option<&reqwest::Url>` |
| daemon `state` | `RuntimeState::dashboard_auth(&self) -> &DashboardAuth` |
| daemon `dashboard_auth_routes` | `routes() -> Router<HttpState>`; `is_public(method: &Method, path: &str) -> bool` |

The provider HTTP functions above are async. `RefreshResult` denotes `Result<RefreshReply, RefreshError>`.
Shared trait and state seams:

```rust
// hermes-agent::provider_refresh
async fn current(
    home: &Path, qwen_file: Option<&Path>, provider: Provider, rejected_access: Option<&str>,
) -> Result<UsableCredential, TransportError>;
fn build(home: &Path, provider: Provider, model: &str) -> Result<Arc<dyn Transport>, String>;
// build is in hermes-agent::provider_refresh_transport.

// hermes-daemon::dashboard_auth
struct SessionGrant {
    access_token: String, refresh_token: String, expires_at: u64, refresh_expires_at: u64,
    family: String, identity: Identity,
}
fn mint(&self, identity: Identity, channel: Channel, hard_expiry: Option<u64>) -> Result<SessionGrant, AuthError>;
fn verify(&self, token: &str, channel: Channel) -> Option<SessionGrant>;
fn revoke(&self, access: Option<&str>, refresh: Option<&str>, channel: Channel);
fn family_active(&self, id: &str) -> bool;
async fn renew(
    &self, token: &str, channel: Channel, provider: Option<&str>,
) -> Result<SessionGrant, AuthError>;

// hermes-daemon::dashboard_auth_routes
struct VerifiedDashboard {
    identity: Identity, expires_at: u64, family: Option<String>, channel: Option<Channel>,
}
// With provider=session-token, channel and family are absent.
```

### HTTP contracts at a glance

| Method and path | Input and success response |
| --- | --- |
| GET `/login` | Optional `next`; no-store HTML login form or identity-provider link |
| GET `/api/auth/providers` | `{providers:[{name,display_name,supports_password}]}` |
| GET `/auth/login` | `provider`, optional `next`; 302 to form or IdP |
| GET `/auth/callback` | `code,state` or IdP error; valid exchange sets session cookies and 302 |
| POST `/auth/password-login` | `{provider,username,password,next?}` → `{ok:true,next}` |
| POST `/auth/logout` | Browser cookies or native Bearer; clears session and 302 to `/login` |
| GET `/api/auth/me` | `{user_id,email,display_name,org_id,provider,expires_at}` |
| GET `/api/status` | Anonymous gated callers see only `{version,auth_required,auth_providers,auth_flows}` |
| POST `/api/auth/ws-ticket` | No body; `{ticket,ttl_seconds:30}` |
| GET `/auth/native/authorize` | `provider?,code_challenge,code_challenge_method,redirect_uri,state`; 302 |
| POST `/auth/native/token` | `{code,code_verifier}` → native bearer JSON |
| POST `/auth/native/refresh` | `{refresh_token,provider?}` → native bearer JSON |
| POST `/api/webapp/window-ticket` | No body; `{ticket}` |
| POST `/webapp/window-session` | `X-Hermes-Window-Ticket` header; local `{token}` or gated `{ok:true}` |
| GET `/webapp/window` | No-store handoff page, optional channel in the fragment |

Native bearer JSON is `{access_token,refresh_token,token_type:"Bearer",expires_at,provider,user_id}`. Expiry is UTC
Unix seconds. Other string fields use UTF-8. Credential files retain their existing shapes. Anthropic `expiresAt`
and Qwen `expiry_date` use Unix milliseconds. Nous and xAI auth store timestamps are ISO UTC.

**Tasks**

| ID | Title | Size | Depends on | HOT files |
| --- | --- | --- | --- | --- |
| A1 | Anthropic bearer transport | S | — | anthropic.rs |
| A2 | Profile-local Anthropic credentials | M | A1 | turn_factory.rs |
| P1 | Bundled loopback policy | S | — | dashboard_api_oauth.rs |
| P2 | Refresh HTTP boundary and xAI exchange | M | — | client.rs, oauth_refresh.rs |
| P3 | Nous and Qwen exchanges | M | P2 | oauth_refresh.rs |
| P3b | Fence device-grant endpoints | S | P1, P3 | dashboard_api_oauth.rs, oauth_refresh.rs |
| P4 | Refresh state mapping | M | P3 | provider_refresh.rs |
| P5 | Refresh rotation and expiry | M | P4 | provider_refresh.rs |
| P6 | Scoped inference transports | M | P3 | oauth_refresh.rs |
| P7a | Refresh transport | M | P5, P6 | provider_refresh.rs |
| P7b | Chat and fallback routing | M | A2, P7a | turn_factory.rs |
| D1 | Password and session primitives | M | — | dashboard_auth.rs, Cargo.lock |
| D2 | Listener sessions | M | D1 | dashboard_auth.rs, state.rs |
| D3 | Auth/proxy startup config | M | D2 | dashboard_auth.rs, serve.rs |
| D4 | Browser login routes | M | D3 | dashboard_auth.rs, dashboard_auth_routes.rs |
| D5 | Dashboard guard | M | D4 | http.rs, dashboard_api.rs, serve.rs |
| D6 | JWT verification | M | D3 | lib.rs |
| D7a | IdP exchange | M | D6 | lib.rs |
| D7b | Browser OAuth round trip | M | D5, D7a | dashboard_auth.rs, dashboard_auth_routes.rs |
| D7c | IdP-backed renewal | M | D7b | dashboard_auth.rs, http.rs, serve.rs |
| D8a | Native code broker | M | D7b | dashboard_auth.rs, dashboard_auth_routes.rs |
| D8b | Native HTTP endpoints | M | D8a, D7c | dashboard_auth.rs, dashboard_auth_routes.rs |
| D9a | Socket ticket issuance | M | D5 | dashboard_auth.rs, dashboard_api_chat.rs |
| D9b | Live socket revocation | M | D9a | dashboard_auth.rs, dashboard_api_chat.rs, http.rs |
| W1 | Window grant and redemption | M | D5 | dashboard_auth.rs, dashboard_auth_routes.rs |
| W2 | Child window and action | M | W1 | dashboard_auth_routes.rs, http.rs |
| W3 | HTTPS proxy walkthrough | M | P3b, P7b, D8b, D9b, W2 | http.rs, RUNBOOK.md |

### A1 — Anthropic bearer transport (S)

**Files** Existing `crates/hermes-llm/src/anthropic.rs` (`AnthropicTransport::new`, `build_body`, `post` and module
tests).

**Read first** Rust `AnthropicConfig::new`, `AnthropicTransport::build_body`; Python
`agent/anthropic_adapter.py::build_anthropic_client`, `_auth_style`, `_common_betas_for_base_url`.

**Tests first**

- `anthropic_oauth_request_uses_bearer` in the existing test module. Build a request with the new constructor,
  a synthetic token and native HTTPS base. Inspect `RequestBuilder::build()`. Expect Bearer, no `x-api-key`,
  `x-app: cli`, and all OAuth betas plus the fast beta when speed is fast. The current constructor sends `x-api-key`.
- `anthropic_pkce_refuses_non_native_endpoint` in the same module. Test HTTP, userinfo, a foreign host, and port 444.
  Also test uppercase host and default HTTPS port. Current transport accepts arbitrary endpoint URLs.

**Do**

1. Add private `oauth: bool` to `AnthropicTransport`, default false in `new`. Add
   `pub fn with_native_oauth(config: AnthropicConfig) -> Result<Self, TransportError>`.
   Parse `config.endpoint()` with `reqwest::Url`; allow HTTPS, exact `api.anthropic.com`, port 443,
   no userinfo/query/fragment, exact path `/v1/messages`, and a nonempty token. Return
   `TransportError::InvalidResponse("Anthropic OAuth requires the native Anthropic endpoint".to_owned())`.
2. Build the OAuth client with redirects disabled and the same transport timeouts as `new`. In `post`, set
   Bearer from `config.api_key`, `x-app: cli`, and `user-agent: claude-code/2.1.332 (external, cli)`.
   Send one comma-joined beta header with `interleaved-thinking-2025-05-14,fine-grained-tool-streaming-2025-05-14,`
   `claude-code-20250219,oauth-2025-04-20`, plus `fast-mode-2026-02-01` for fast requests. Keep
   normal Anthropic requests on their existing API-key path. Default the flag to false in `with_client` too.
3. For OAuth only, prepend Python's `_CLAUDE_CODE_SYSTEM_PREFIX` text block in `build_body`. Preserve caller
   system blocks and normal tool names and history. Extend the bearer test to assert both system blocks.

**Accept** `cargo test -p hermes-llm --lib anthropic_oauth` and `cargo test -p hermes-llm --lib anthropic_pkce` pass.
**If** An existing helper hardcodes the client, pass a redirect policy into its construction. Preserve its other options.

### A2 — Consume the profile Anthropic singleton (M)

**Files** Existing `crates/hermes-agent/src/turn_factory.rs` (`hydrated_pool_credentials_at`,
`pool_candidates_at`, `make_transport_with_provider`, `append_fallback_rungs`, module tests).

**Read first** Rust `env_seeded_credentials`, `sort_pool_credentials`, daemon
`dashboard_api_oauth::save_anthropic_pkce_credentials`; Python `agent/credential_pool.py::_seed_anthropic_singletons`
and `agent/anthropic_credentials.py::read_hermes_oauth_credentials`.

**Tests first**

- `anthropic_pkce_profile_pool_uses_current_singleton`: write a temp profile singleton with string `accessToken`,
  nullable `refreshToken` and future numeric `expiresAt` in milliseconds. Expect a `hermes_pkce` candidate and
  successful `make_transport_with_provider` construction with provider `anthropic`. Change then remove the file.
  Expect replacement then absence, even if an old `auth.json` row of source `hermes_pkce` exists. Today no file is read.
- `anthropic_pkce_keeps_api_key_and_profile_boundaries`: a second temp profile, an expired/malformed file, and
  API-key-only profile secrets each produce zero singleton candidates. With OAuth env and manual disk rows,
  expect manual first and OAuth env ahead of the singleton for default priorities. Check a nonnative base cannot
  make the singleton serve. The baseline already checks some precedence; the positive singleton case fails today.

**Do**

1. Add `fn anthropic_pkce_candidate(home: &Path, now_ms: u64) -> Option<PoolCredential>`. Read only the selected
   home's `.anthropic_oauth.json` with a 64 KiB bounded read. Require a nonblank string `accessToken` and
   positive numeric `expiresAt` strictly after `now_ms`. Missing/invalid/expired yields no candidate.
2. In `hydrated_pool_credentials_at`, discard disk rows sourced `hermes_pkce`. For the `anthropic` slug, append
   the candidate unless `ANTHROPIC_API_KEY` is present and both OAuth env values are blank. Use the ephemeral
   constructor shape from `env_seeded_credentials`: source/id/label `hermes_pkce`, priority 0, no disk index or
   persisted baseline, normal status. This source is already ranked. Never persist a mirrored secret in auth.json.
3. In both primary and fallback rung assembly, carry the source flag with the secret. For `hermes_pkce`, call
   `AnthropicTransport::with_native_oauth(AnthropicConfig::new(...))`; exclude the rung if the endpoint is refused.
   Apply the same exclusion when choosing `effective_primary_endpoint_digest`. Preserve the native API-key constructor.
4. A chat explicitly resolved to Anthropic can use the dashboard login, including a bare Claude model on that route.
   Unlike Python, the reader never adopts the root or Claude Code file. Require re-login on singleton expiry.
   The profile-owned file is authoritative even when an older Python-written pool mirror survives disconnect.

**Accept** `cargo test -p hermes-agent --lib anthropic_pkce` passes. Running primary or fallback setup makes no HTTP call.
**If** A manual row shares the token bytes, preserve its priority. Validity of this row continues to follow its own source.

### P1 — Declare the bundled loopback policy (S)

**Files** Existing `crates/hermes-daemon/src/dashboard_api_oauth.rs` (`curated_catalog`, `registry_catalog`,
`start_oauth_login`, `start_anthropic`, module tests).

**Read first** Python `providers/base.py::ProviderProfile.start_pkce_login` (field, default None),
`hermes_cli/web_routers/oauth_pkce.py::pkce_login_profile`, and `web_routers/oauth.py::_DEVICE_CODE_STARTERS`.
Rust `hermes_providers::oauth_pkce::PkceSession::start`, `begin_pkce_manual`, `anthropic_pkce_configured`.

**Tests first** `bundled_oauth_never_selects_loopback_pkce` in the existing test module. Assert registry profiles
with manual PKCE alone cannot be advertised as generic PKCE. Assert Anthropic alone advertises existing manual
`pkce`; assert Nous, Codex, MiniMax and xAI select device code and Qwen and Claude Code select external.
The catalog currently treats any registry PKCE config as a runnable start.

**Do**

1. Keep the four existing device starters and their route payloads. Keep Anthropic manual, with fixed vendor
   redirect and pasted code/state. Keep Qwen and Claude Code external. Start no bundled loopback handler.
   OpenRouter's `hermes_cli/auth_openrouter.py::_openrouter_loopback_code` is a CLI API-key flow.
   It has no dashboard profile completion hook.
2. Change `registry_catalog` to advertise an OAuthPKCE profile with no wired completion path as `external`.
   Keep named refusals for unsupported flows and the existing Anthropic manual submit/cancel/TTL logic.
3. Preserve Anthropic's start response `{session_id,flow:"pkce",auth_url,expires_in,poll_interval:2}`. Its
   `POST /api/providers/oauth/anthropic/submit?profile=NAME` uses the existing `{session_id,code}` shape.
   The loopback engine stays available to a future provider that supplies a real upstream start and completion hook.

**Accept** `cargo test -p hermes-daemon --lib bundled_oauth_never_selects_loopback_pkce` and the existing
`start_unknown_external_and_anthropic_pkce` test pass.
**If** A fixture profile advertises PKCE but lacks a writer, it must be external. Never guess a registered redirect.

### P2 — Refresh HTTP boundary and xAI adapter (M, STRONG)

**Files** Existing `crates/hermes-llm/src/client.rs` (`form_urlencode_value` visibility),
`crates/hermes-llm/src/lib.rs` (module export); new `crates/hermes-llm/src/oauth_refresh.rs` (wire and tests).

**Read first** Rust `client::post_codex_refresh_token`; Python `hermes_cli/auth_xai.py::refresh_xai_oauth_pure`,
`_xai_resolve_token_endpoint`, `_xai_oauth_discovery` and `_xai_url_problem`.

**Tests first**

- `xai_refresh_request_rejects_foreign_and_rediscovers_retired`: validate request planning with a fake transport.
  A cached `https://x.ai.invalid/token` must never send anything. A missing/retired endpoint first reads discovery.
- `xai_refresh_wire_and_errors`: fake captures `grant_type=refresh_token`, `client_id`, `refresh_token`;
  return 200 with access only, 403, 429 and an oversized response in turn. Expect optional rotation, entitlement,
  temporary and invalid-payload respectively. Rust has no xAI refresh adapter today.

**Do**

1. Export `pub mod oauth_refresh` from hermes-llm. Define the exact public interface:
   `pub struct RefreshReply { pub access_token: String, pub refresh_token: Option<String>, pub fields: Value }`.
   Define `pub enum RefreshError { MissingGrant, Endpoint, Temporary, Entitlement, Rejected, InvalidPayload }`.
   Display only fixed strings. Include no response bodies, URLs or tokens in errors and no Debug on `RefreshReply`.
2. Define internal async `send_json(request: reqwest::RequestBuilder) -> Result<(u16, bool, Value), RefreshError>`.
   Create clients with redirect policy none and per-provider timeout. Stream chunks into a maximum 64 KiB
   buffer. Return status, presence of `x-vercel-mitigated`, and JSON or null for a non-JSON error. Encode each form
   value via `client::form_urlencode_value`. Use an injected request executor in unit tests.
3. Add `pub async fn refresh_xai(refresh: &str, cached_endpoint: Option<&str>)`
   `-> Result<RefreshReply, RefreshError>`. Discover via `https://auth.x.ai/.well-known/openid-configuration`
   when missing, unparseable or retired (`https://auth.x.ai/oauth/token`, optional trailing slash).
   Accept only HTTPS, effective port 443, apex `x.ai` or a `.x.ai` host, no userinfo, backslash or fragment.
   Strict 443 and zero redirects are Rust restrictions. Reject an off-origin cached endpoint before any request.
4. Use 20 seconds per exchange and discovery. POST form with `grant_type=refresh_token`,
   `client_id=b1a00492-073a-47ea-816f-4c329264a828`, and `refresh_token`. 200 requires nonblank string access.
   Keep optional `refresh_token`, `id_token`, `expires_in` and `token_type` (default `Bearer`) in reply.
   Map 403 to `Entitlement`, 408/429/5xx to `Temporary`, 400/401 to `Rejected`, other errors to `InvalidPayload`.

**Accept** `cargo test -p hermes-llm --lib xai_refresh` passes.
**If** Test servers use HTTP. Keep fakes behind the request executor and retain production URL validation.

### P3 — Nous and legacy Qwen refresh exchanges (M, STRONG)

**Files** Existing `crates/hermes-llm/src/oauth_refresh.rs` (extend public module and tests).

**Read first** Rust `dashboard_api_oauth::nous_worker`, `qwen_status`; Python
`hermes_cli/auth_nous.py::_refresh_access_token`, `nous_refresh_scope`, `_apply_nous_refreshed_tokens`,
`_healed_nous_inference_url`; `hermes_cli/auth_qwen.py::_refresh_qwen_cli_tokens`.

**Tests first** In the existing module, `nous_refresh_places_grant_in_header` captures a request to the canonical
Portal with the grant only in the header and a second request without scope on explicit `invalid_scope`.
`nous_refresh_drops_untrusted_inference_endpoint` checks a foreign URL heals to production.
`qwen_refresh_preserves_optional_fields` checks form contents plus success with only access, 429, and vendor 400.
Both provider adapters are absent in the baseline.

**Do**

1. Add `pub async fn refresh_nous(refresh: &str, scope: Option<&str>) -> Result<RefreshReply, RefreshError>`.
   POST `https://portal.nousresearch.com/api/oauth/token`, 15 seconds. Send `x-nous-refresh-token`,
   `grant_type=refresh_token`, `client_id=hermes-cli`, and optional scope. On 400 `invalid_scope` retry once without
   scope. Treat 403/429 with `x-vercel-mitigated`, and 408/429/5xx as temporary. Map an explicit grant-dead code,
   (`invalid_grant`, `invalid_token`, `refresh_token_reused`), or a 401/403 without a code or mitigation,
   to `Rejected`. Treat other errors as invalid responses.
2. Export `pub fn nous_inference_base(candidate: Option<&str>) -> &'static str`. Return the matching literal
   `https://inference-api.nousresearch.com/v1` or `https://welcome-api.nousresearch.com/v1` for exact HTTPS host
   and effective port 443 with no userinfo/query/fragment and path empty, `/`, `/v1` or `/v1/`.
   Otherwise return the paid URL. Normalize response `inference_base_url` with this function at the store adapter.
   Rust scope is production inference with an existing grant. Custom Portal deployments and Cloud grant widening
   require their own provenance/configuration feature. A noncanonical stored Portal will be refused at load.
3. Add `pub async fn refresh_qwen(refresh: &str) -> Result<RefreshReply, RefreshError>`. POST form to
   `https://chat.qwen.ai/api/v1/oauth2/token` (20 seconds), client ID `f0304373b74a44d2b584a3fb70ca9e56`.
   Use `grant_type=refresh_token`, `refresh_token`, `client_id`. For HTTP >=400, a 408/429/5xx is temporary,
   other 4xx rejected. Require a nonblank access string. Include `expires_in`, `resource_url`, `token_type` when
   supplied. Default/clamp and retain old resource metadata in the store layer. No new OAuth signup for Qwen.

**Accept** `cargo test -p hermes-llm --lib nous_refresh` and `cargo test -p hermes-llm --lib qwen_refresh` pass.
**If** A 3xx carries an access token, treat it as invalid. Neither adapter follows redirects.

### P3b — Fence dashboard device-grant endpoints (S, STRONG)

**Files** Existing `crates/hermes-llm/src/oauth_refresh.rs` (xAI endpoint validator visibility), and
`crates/hermes-daemon/src/dashboard_api_oauth.rs` (`oauth_http_client`, `xai_discovery`,
`poll_device_token_generic`, `nous_worker`, tests).

**Read first** Rust `oauth_http_client`, `xai_discovery`, `nous_worker`; Python
`hermes_cli/auth_xai.py::_xai_validate_oauth_endpoint` and `hermes_cli/auth_nous.py::_healed_nous_inference_url`.

**Tests first** In the daemon module, `dashboard_device_grants_refuse_untrusted_provenance` supplies foreign
HTTPS xAI discovery links and a foreign Nous inference URL. Expect refusal/fixed fallback. A fake token URL
returning a redirect must never observe a second request. Today xAI only checks the string prefix and the
shared client enables redirects by default.

**Do**

1. Export P2's exact xAI endpoint check as `pub fn validate_xai_endpoint(url: &str) -> Result<(), RefreshError>`.
   Apply it to both discovery endpoints used by `start_xai`, with a fixed failure message. Make the validation
   helper pure so fixtures need no live discovery. Never echo the suspect URL.
2. Add `reqwest::redirect::Policy::none()` to `oauth_http_client`. Preserve timeout. Treat vendor responses that
   redirect a credential-bearing request as errors. Preserve manual and device login success payloads.
3. In `poll_device_token_generic`, report known OAuth reason codes and numeric status only. Preserve
   `authorization_pending`, `slow_down` and expiry handling. Never include arbitrary vendor error payloads in
   status/error JSON. Extend the test with an opaque fixture marker in an error response and assert it is absent.
4. Replace the arbitrary HTTPS candidate test in `nous_worker` with P3's `nous_inference_base` so the initial
   login and refresh use the same two trusted inference origins. Keep operator-supplied portal config independent
   of vendor response fields and never use a saved grant on a foreign portal.

**Accept** `cargo test -p hermes-daemon --lib dashboard_device_grants` passes.
**If** A fixture depended on following a redirect, point it directly at its own final local path.

### P4 — Map refresh state to existing credential files (M)

**Files** New `crates/hermes-agent/src/provider_refresh.rs` (file mapping and tests), existing
`crates/hermes-agent/src/lib.rs` (module declaration).

**Read first** Rust `hermes_store::auth_store::read_for_update`, daemon `save_xai_tokens`, `nous_worker`, `qwen_status`;
Python `auth_nous.py::_apply_nous_refreshed_tokens`, `auth_xai.py::_refresh_xai_oauth_tokens`,
`auth_qwen.py::_refresh_qwen_cli_tokens`. Python paths in this and later tasks are under `hermes_cli/`.

**Tests first** In the new module, `oauth_provider_state_roundtrip` uses three temp fixtures with unknown metadata.
Expect rotated fields and unchanged unrelated keys. `oauth_state_missing_grant_never_rebuilds_auth` uses malformed
JSON, no provider, and a removed grant. Expect a read/refusal result and byte-identical files. No adapter exists today.

**Do**

1. Declare `pub(crate) mod provider_refresh`. Add `#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]`
   `pub(crate) enum Provider { Nous, Xai, Qwen }` with `fn slug(self) -> &'static str` yielding `nous`,
   `xai-oauth`, `qwen-oauth`. Add private
   `struct Snapshot { access: String, grant: Option<String>, row: Value }` with no Debug.
2. Add `fn load(home: &Path, qwen_file: Option<&Path>, provider: Provider) -> io::Result<Option<Snapshot>>`.
   Read Nous from `auth.json.providers.nous`, xAI from `providers["xai-oauth"].tokens`. Accept
   `access_token`/`accessToken`, `refresh_token`/`refreshToken` with nonblank nested values first. For legacy xAI
   read top-level aliases only when no `tokens` object exists. Qwen is the supplied user's legacy file, which is
   resolved from the OS home as `.qwen/oauth_creds.json` by P7a. Never search another Hermes profile.
3. Add `fn install(home: &Path, qwen_file: Option<&Path>, provider: Provider, expected: &Snapshot,`
   `reply: RefreshReply, now: u64) -> io::Result<Option<Snapshot>>`. Caller holds the normal store write lock.
   Re-read, compare old grant and access, and merge on match. A different grant or missing provider wins.
   If only access changed for the same grant, commit a real rotation but keep the newer access and its expiry.
   If neither changed and reply omits rotation, retain the old grant. Never set `active_provider`.
4. Nous sets access and refresh, scope and token type, integer `expires_in` (default 0), ISO UTC `obtained_at`
   and `expires_at`, plus optional ISO `refresh_expires_at` from positive `refresh_token_expires_in` <=316224000.
   Use P3's normalized inference base. Preserve `grant_obtained_at`, original client ID, TLS and unrelated keys.
   xAI merges token fields, stamps ISO UTC `last_refresh` at provider level, and preserves discovery, auth mode
   and existing ID token when omitted. Update only same-old-grant singleton mirror pool rows (see
   `write_codex_tokens`); preserve IDs, labels, order, and rows for other grants. Clear stale auth bench on rotation.
5. Qwen sets `expiry_date=(now+max(1,expires_in))*1000` with fallback six hours, saturating arithmetic.
   Default resource to `portal.qwen.ai` and token type to `Bearer` when old and new values are absent.
   Preserve unknown JSON keys. Atomic save via `hermes_config::atomic_write_with_mode(..., 0o600)`.
   Use `read_for_update` on refresh. Corrupt/malformed stores stay intact and require re-login or operator repair.
   Reuse `turn_factory::iso_from_unix_local` for ISO writes and `hermes_store::portability::parse_iso8601_epoch`
   for reads. For JWT claim decoding, reuse `turn_factory::base64url_decode` with a 16 KiB input cap.

**Accept** `cargo test -p hermes-agent --lib oauth_provider_state` and `cargo test -p hermes-agent --lib oauth_state` pass.
**If** A lock protects only Hermes writers. The legacy Qwen CLI is discontinued. Compare again before its file
replacement and document that simultaneous writes by old Qwen binaries are unsupported.

### P5 — Own refresh rotation and expiry checks (M, STRONG)

**Files** Existing `crates/hermes-agent/src/provider_refresh.rs` (coordination and tests),
`crates/hermes-agent/Cargo.toml` (normal Tokio dependency, already locked).

**Read first** Rust `turn_factory::refresh_codex_judge_key_with`, `install_refreshed_codex_tokens`,
`hermes_config::ConfigWriteLock::acquire_with_timeout`; Python `auth_xai.py::_xai_proactive_refresh_skew_seconds`,
`auth_nous.py::_nous_invoke_jwt_status`, and `auth_qwen.py::_qwen_access_token_is_expiring`.

**Tests first** `oauth_refresh_singleflight_survives_drop` gates a fake exchange, starts two calls, drops the first
waiter and expects one exchange and a committed rotation. `oauth_refresh_does_not_restore_disconnect` removes the
provider during exchange and expects absence after settle. `oauth_refresh_expiry_boundaries` covers Nous 120 s,
xAI short JWT (120 s at remaining <=2700 s, otherwise 3600 s), and Qwen 120 s. These paths are absent today.

**Do**

1. Add normal `tokio = { version = "1.54.1", features = ["rt"] }` alongside the existing dev declaration.
   Export `pub(crate) struct UsableCredential { pub access: String, pub base: String }` without Debug, and
   `pub(crate) async fn current(home: &Path, qwen_file: Option<&Path>, provider: Provider,`
   `rejected_access: Option<&str>) -> Result<UsableCredential, hermes_llm::TransportError>`.
2. Use `tokio::spawn` to own the sequence beyond the waiter. Hold a per-provider cross-process advisory lock
   in a private, stable subdirectory `<profile>/oauth-refresh/<slug>` (Qwen: under `.qwen/oauth-refresh/qwen-oauth`).
   Use `ConfigWriteLock` there, with 90 s maximum wait. Acquire and do file IO on blocking threads. Drop the
   normal profile lock after the snapshot, before any network call, and reacquire it only to install.
   The dedicated refresh lock spans read/exchange/install. Compare/re-read instead of spending a stale grant.
   Use canonical profile or Qwen path so alias paths cannot run independent refreshes.
3. Validate the existing Nous JWT's `inference:invoke` scope (state or `scope`/`scp` claims). Use observed
   `obtained_at` plus positive `exp-iat` if possible, otherwise JWT `exp`, then store ISO expiry. Refresh when
   missing or within 120 s. Treat a bad usable-token check *after* writing a real rotation as an error for serving.
   For xAI, use JWT `exp` only for proactive refresh. Without a valid exp, try the token first. For Qwen, compare
   `expiry_date` ms against `(now+120)*1000`, with missing/invalid expiry due immediately. JWT decoding here
   schedules refresh and checks scope. It grants no dashboard access.
4. On a 401 retry, if another writer already changed the access token, serve that usable token or refresh it
   only if independently due. Otherwise force one exchange. On temporary failures, keep files and return the
   old token only for proactive refresh when it is still usable past now. Do not delete a grant on any failure.
   Use fixed errors, including `xAI OAuth account is not authorized for API access` for tier denial and
   `QWEN_OAUTH_DISCONTINUED` from `hermes_cli/auth_qwen.py` on a rejected legacy grant. The message names
   April 15, 2026 and points to Alibaba Cloud (Token Plan), Alibaba Cloud (Coding Plan), or Qwen Cloud.
5. Expose a private injected exchange seam for tests. If auth storage changes during exchange, honor the replacement
   or missing row. Use the private refresh lock across installation and the existing Codex locked-settle pattern for
   a rotated grant after ordinary lock patience runs out. Warn generically on a genuine disk failure.

**Accept** `cargo test -p hermes-agent --lib oauth_refresh` passes. Same-profile callers share the rotated result.
**If** The stored Nous Portal is neither empty nor canonical HTTPS, refuse before sending a grant. A test may use
a fake exchange function, never weaken production checks to point secrets to an arbitrary URL.

### P6 — Provider inference transport factory (M, STRONG)

**Files** Existing `crates/hermes-llm/src/oauth_refresh.rs` (factory and tests).
Reuse `client::OpenAiChatTransport::with_client` and `codex::CodexTransport::with_client`.

**Read first** Rust `OpenAiChatConfig::into_transport`; Python `hermes_cli/runtime_provider.py::_OAUTH_RUNTIME_PROVIDERS`,
`hermes_cli/providers.py::nous_api_mode`, `hermes_cli/auth_xai.py::XAI_GROK_PROXY_REQUIRED_HEADERS`.

**Tests first** In `oauth_refresh.rs`, `oauth_inference_never_sends_to_relay` expects rejection for HTTP, foreign
origins, userinfo, extra path and unexpected port. `xai_oauth_inference_sets_grok_headers` asserts the five headers
and bearer, while Qwen and Nous receive bearer without Grok headers. Today there is no pinned authenticated factory.

**Do**

1. Add `pub fn oauth_chat_transport(provider: &str, base: &str, access: String, model: &str)`
   `-> Result<Arc<dyn Transport>, TransportError>` to `oauth_refresh.rs`. Accept only the two canonical P3 Nous
   bases, `https://cli-chat-proxy.grok.com/v1` for xAI, and `https://portal.qwen.ai/v1` for Qwen. Normalize optional
   trailing slash and default HTTPS port. Refuse other bases with `OAuth credentials require a provider endpoint`.
2. Use OpenAI Chat Completions for Nous and Qwen. Use the existing Codex Responses wire for xAI, matching
   `_OAUTH_RUNTIME_PROVIDERS`. Build with the appropriate `with_client` constructor. Use a redirect-disabled client
   with header defaults on OAuth routes only. Set xAI
   `X-XAI-Token-Auth: xai-grok-cli`, `x-authenticateresponse: authenticate-response`, `x-grok-client-mode: headless`,
   `x-grok-client-version: 1.0.67`, `x-grok-client-identifier: grok-shell`. Keep the key only in the bearer field.
3. Pass the model unchanged as the default here. P7a strips Rust routing prefixes on outbound requests
   for xAI and Qwen. Preserve Nous IDs such as `nous/welcome` and `anthropic/claude-opus-4.8`.

**Accept** `cargo test -p hermes-llm --lib oauth_inference` passes.
**If** Provider config carries a relay URL, fail before borrowing the vendor token. API-key relays remain a separate route.

### P7a — Refreshing provider transport (M)

**Files** New `crates/hermes-agent/src/provider_refresh_transport.rs` (transport/tests), existing
`crates/hermes-agent/src/lib.rs` (module declaration) and `crates/hermes-agent/src/provider_refresh.rs` (snapshot
helpers).

**Read first** Rust `CodexRefreshingTransport::stream_observed`, `is_codex_auth_failure`, `CountingObserver`,
`make_transport_with_provider`; Python `hermes_cli/runtime_provider.py::_OAUTH_RUNTIME_PROVIDERS`.

**Tests first** In the new module, `oauth_chat_retries_only_before_delivery` injects 401 then success, or one
observed event then 401. Assert respectively two requests or one, and that each event is delivered once.
`oauth_chat_does_not_spend_grant_on_403` checks entitlement failure is returned directly. No wrapper exists today.

**Do**

1. Add a private transport implementing all `Transport` methods, with a
   `pub(crate) fn build(home: &Path, provider: Provider, model: &str) -> Result<Arc<dyn Transport>, String>`.
   Resolve optional Qwen path via `std::env::home_dir()` and fixed `.qwen/oauth_creds.json` suffix.
   Add `pub(crate) fn initial_base(home: &Path, provider: Provider) -> Result<String, String>` in
   `provider_refresh.rs`. Reuse its snapshot reader to refuse missing auth at construction and supply a validated
   canonical base. The constructor makes no network call. `current` in P5 checks auth again before each request.
2. Build the actual transport with P6 after P5 resolves the credential. Strip one leading `xai-oauth/` or
   `qwen-oauth/` routing prefix from the actual request or default model on those routes. Keep Nous catalog prefixes.
   Forward streaming and response metadata through a counting observer. Pass it even with no downstream observer.
3. On leading `HTTP 401:` or `HTTP 401 ` before any event or metadata, try once with `current(...,Some(old_access))`.
   Return the second result or the sanitized first error if renewal fails. Never retry after any output or on 403.
   Expose a private injected credential resolver and transport factory for the tests.

**Accept** `cargo test -p hermes-agent --lib oauth_chat` passes.
**If** In-flight requests use an already rotated token, P5 reuses the winning credential rather than rotating again.

### P7b — Route chat and configured fallbacks to renewable logins (M)

**Files** Existing `crates/hermes-agent/src/turn_factory.rs` (`chat_route_at`, `make_transport_with_provider`,
`append_fallback_rungs`, `resolved_route_provider_at`, `effective_primary_endpoint_digest`, tests).

**Read first** Rust `chat_wire_for_at`, `make_transport_with_provider`, `append_fallback_rungs`,
`fallback_base_for`, `ChatRoute`; Python `hermes_cli/runtime_provider.py::_OAUTH_RUNTIME_PROVIDERS`.

**Tests first** In `turn_factory.rs` add `oauth_runtime_routes_by_slug`: temp profile auth fixture, explicit
override over conflicting model prefix, OAuth prefix over YAML, YAML provider on a bare model, and usable
configured fallback. Assert canonical profile/oauth base digest and absence of use on an unrelated provider.
`oauth_runtime_refuses_missing_or_foreign_base` expects preflight refusal for a missing Qwen file or pinned foreign base.
The baseline rejects the three named providers.

**Do**

1. Add provider-aware route selection using explicit provider, then matching model prefix, then configured
   provider. For each tier a real non-OAuth provider selection ends OAuth resolution. Empty or `auto` abstains.
   Normalize only the three exact OAuth slugs. Branch into P7a after route selection in `make_transport_with_provider`.
2. Take the base from the canonical resolver and refuse a user-pinned foreign override. Do not borrow another
   configured provider's base. Add the same provider-aware branch in `append_fallback_rungs`. Preserve model ID,
   order, failure policy and the existing cross-provider ladder in both directions. An OAuth rung owns a single
   canonical credential, separate from the OpenAI/manual pool. If no OAuth login exists, use normal fallback
   behavior and propagate the missing-login error if no rung can serve.
3. Update the route identity helpers to return the selected provider and digest from the same canonical resolver.
   Preflight entry points that use only `chat_wire_for_at` can map these three providers to `JudgeWire::OpenAi`
   only after the provider-aware constructor owns the real endpoint and wire. No automatic provider selection
   from a legacy Qwen file. Chat config must select it explicitly through the route precedence.

**Accept** `cargo test -p hermes-agent --lib oauth_runtime` passes.
**If** A fallback currently takes the primary wire's secret, split the resolving branch for OAuth before ordinary
pool construction. Provider credentials must not leave their vendor-origin binding.

### D1 — Verify the dashboard password and build session primitives (M, STRONG)

**Files** New `crates/hermes-daemon/src/dashboard_auth.rs` (password, opaque credential primitives, tests);
existing `crates/hermes-daemon/src/lib.rs`, `crates/hermes-daemon/Cargo.toml`, `Cargo.lock`.

**Read first** Rust `dashboard_api_chat::post_ws_ticket`, `state::generate_dashboard_token`; Python
`plugins/dashboard_auth/basic/__init__.py::_settings`, `hash_password`, `_parse_password_hash`, `complete_password_login`.

**Tests first** In the new module, `basic_password_accepts_python_scrypt` uses deterministic scrypt salt and the
Python fixture format. Correct password matches; wrong username/password, excessive work and malformed digests
refuse. `dashboard_nonce_is_urlsafe` requires 43 unpadded base64url characters from 32 random bytes.
The baseline has no password verifier or fallible CSPRNG abstraction suitable for shared auth.

**Do**

1. Put `pub(crate) mod dashboard_auth;` in lib. Add direct `ring = "0.17.14"`, already locked, for
   `ring::rand::SystemRandom` and later JWT verification. Add `scrypt = { version = "0.12.0", default-features = false }`
   for the Python hash format. Both are cached locally. Regenerate only necessary lock entries through offline
   Cargo. Never implement the password KDF by hand. Review the new scrypt dependency before admitting the task.
2. Add `pub(crate) fn nonce() -> Result<String, AuthError>`. Use `SecureRandom::fill`, fail closed on failure.
   Add `pub(crate) enum AuthError { Invalid, Expired, Capacity, Unavailable }` with fixed messages.
   `pub(crate) fn token_digest(value: &str) -> [u8; 32]` uses SHA-256. Keep raw opaque tokens out of indexes and logs.
3. Define private `PasswordVerifier`, with `fn from_config(hash: &str, plaintext: &str) -> Result<Self, AuthError>`
   and `fn verify(&self, supplied: &str) -> bool`. Rust accepts canonical Python
   `scrypt$16384$8$1$<standard-base64 16-byte salt>$<standard-base64 32-byte digest>` only. Unknown cost profiles
   refuse at startup. If plaintext is selected, salt/hash in memory with the same KDF, then drop plaintext.
   Use ring HMAC constant-time verification for the digest and username comparisons. Run one KDF for every
   allowed attempt, including the wrong username.
   Actual login invokes this on a blocking thread with concurrency cap in D4.

**Accept** `cargo test -p hermes-daemon --lib basic_password` and `cargo test -p hermes-daemon --lib dashboard_nonce` pass.
**If** Python's nondefault hash cost fails intentionally. Operators can regenerate it with upstream `hash_password`.

### D2 — Hold login sessions in the listener (M, STRONG)

**Files** Existing `crates/hermes-daemon/src/dashboard_auth.rs` (types and tests) and
`crates/hermes-daemon/src/state.rs` (`RuntimeState` and its constructor).

**Read first** Rust `RuntimeState::new` and `env_snapshot`; Python `dashboard_auth/base.py::Session`,
`plugins/dashboard_auth/basic/__init__.py::BasicAuthProvider` refresh and revoke.

**Tests first** In the auth module `dashboard_session_separates_browser_native_and_replay` mints each channel,
rotates native refresh once, proves a browser refresh cannot be redeemed as native, and checks logout invalidates
the family. `dashboard_session_bounds_expiry_and_capacity` expires rows using a fake clock and rejects allocation
when all 256 families are live. The legacy dashboard token has none of these semantics.

**Do**

1. Add `pub(crate) struct DashboardAuth` with a mutex-protected session ledger and immutable policy. Add
   `pub(crate) enum Channel { Browser, Native }`, `pub(crate) struct Identity` with owned strings
   `user_id, email, display_name, org_id, provider`. Add `pub(crate) struct SessionGrant` containing
   `access_token: String, refresh_token: String, expires_at: u64, refresh_expires_at: u64,`
   `family: String, identity: Identity`.
   Keep auth material out of Debug, URL and tracing. Use random family IDs. Index token digests by kind and channel.
2. Add `mint(&self, identity: Identity, channel: Channel, hard_expiry: Option<u64>)`
   `-> Result<SessionGrant, AuthError>`, `verify(&self, token: &str, channel: Channel) -> Option<SessionGrant>`,
   `rotate(&self, token: &str, channel: Channel, provider: Option<&str>) -> Result<SessionGrant, AuthError>`,
   `revoke(&self, access: Option<&str>, refresh: Option<&str>, channel: Channel)`,
   `family_active(&self, id: &str) -> bool`. Signatures are `pub(crate)`. Verification returns an identity view
   using `SessionGrant` with both token fields empty. Keep only digests in stored records.
3. Access lasts 43200 s by default, configured between 60 and 43200 s. Basic refresh family lasts 2592000 s
   from initial sign-in. Optional upstream hard expiry caps access and, until D7c, refresh. Rotation atomically
   invalidates the prior access and refresh. Logout accepts either valid token and drops the family.
   Keep lookup for the current refresh even when access expired. Use an injectable clock in tests and purge
   expired records before allocations.
   One Mutex owns indexes and transitions. Capacity 256 families, 503 when full. No eviction of live sessions.
4. Add `dashboard_auth: DashboardAuth` to `RuntimeState`, initialize off in `new` and provide
   `pub(crate) fn dashboard_auth(&self) -> &DashboardAuth`. Add `pub(crate) fn with_dashboard_auth(mut self,`
   `auth: DashboardAuth) -> Self` for explicit startup installation.

**Accept** `cargo test -p hermes-daemon --lib dashboard_session` passes.
**If** An upstream OIDC token expires earlier than the local default, issue the shorter local lifetime.

### D3 — Load auth and proxy configuration before listening (M, STRONG)

**Files** Existing `crates/hermes-daemon/src/dashboard_auth.rs` (`DashboardAuth`, config types/tests),
`crates/hermes-daemon/src/serve.rs` (`serve_daemon_with`), `crates/hermes-daemon/src/error.rs` (`DaemonError`).

**Read first** Rust `dashboard_api::merged_config`, `BindConfig::validate_loopback`; Python
`hermes_cli/web_server.py::should_require_dashboard_auth`, `dashboard_auth/prefix.py::resolve_public_url`,
`plugins/dashboard_auth/{basic,nous,self_hosted,session_token}/__init__.py::_settings`.

**Tests first** In the auth module, `dashboard_auth_settings_default_and_fail_closed` tests empty settings, URL alone,
a malformed URL, and partial basic/OIDC data. `dashboard_auth_settings_env_wins` supplies fake environment values
and checks overriding config without logging values. Today these settings do not configure the Rust listener.

**Do**

1. Add `pub(crate) fn load_dashboard_auth(home: &Path) -> Result<DashboardAuth, DaemonError>` and private pure
   `fn settings(cfg: &Value, env: impl Fn(&str) -> Option<String>) -> Result<AuthSettings, AuthError>`.
   Use `hermes_config::FileConfigStore::new(json!({}), home.join("config.yaml"))` and `ConfigStore::load_merged`.
   Read process env once at startup; precedence is nonblank env, then YAML, then default. Never format a
   `ConfigError` containing raw values. Return a new `DaemonError::DashboardAuthConfig(&'static str)`.
2. Auth off when all authorization settings are absent. Configuring any provider or public URL is intent to gate.
   In gated mode require one exact HTTPS origin via `dashboard.public_url` (default `""`) or
   `HERMES_DASHBOARD_PUBLIC_URL`. Require a DNS name or IP, optional port, empty path or slash only, no query,
   fragment, userinfo, backslash or whitespace. Normalize default port. Deploy at the root of a dedicated
   HTTPS virtual host. Keep both listeners on loopback. The proxy must preserve the public Host and route
   only to the dashboard port. The app ignores all forwarding headers.
3. Config `dashboard.basic_auth.{username,password_hash,password,session_ttl_seconds}` defaults to
   empty strings and 43200 s (zero means default). Env prefix `HERMES_DASHBOARD_BASIC_AUTH_` plus
   `USERNAME,PASSWORD_HASH,PASSWORD,TTL_SECONDS`. Nonblank env password overrides even a configured hash;
   otherwise env/YAML hash wins over YAML plaintext. D1 verifies. `basic_auth.secret` is unused because
   sessions are process-local. For a token-only deployment, support `HERMES_DASHBOARD_SESSION_TOKEN`
   as a literal or `file:<absolute-path>` (bounded 4 KiB, UTF-8/BOM-trimmed). Require at least 32 bytes.
   Store its digest. `dashboard.session_token_auth.enabled` boolean defaults true. Token-only gives no browser form.
4. Nous config `dashboard.oauth.{client_id,portal_url}` defaults to empty/`https://portal.nousresearch.com`.
   Env names `HERMES_DASHBOARD_OAUTH_CLIENT_ID`, `HERMES_DASHBOARD_PORTAL_URL`. Require `agent:` plus
   nonempty instance ID and a trusted same-origin HTTPS Portal URL. For self-hosted, read
   `dashboard.oauth.self_hosted.{issuer,client_id,scopes,client_secret,id_token_leeway,subject}`.
   Env names `HERMES_DASHBOARD_OIDC_{ISSUER,CLIENT_ID,SCOPES,CLIENT_SECRET,SUBJECT}`. Default values are
   empty except scopes `openid profile email` and leeway 60 (0..=60 s). Require `openid` and a configured exact
   owner subject. No first-visitor enrollment. Support one interactive provider at a time and an optional
   provisioned token. Invalid or incomplete configured auth refuses listening.
5. Add `pub(crate) fn required(&self) -> bool`, `origin(&self) -> Option<&reqwest::Url>` and
   `interactive(&self) -> Option<(&'static str, &'static str, bool)>` on DashboardAuth. Provider IDs and labels:
   `basic` / `Username & Password` / true, `nous` / `Nous Research` / false,
   `self-hosted` / `Self-Hosted OIDC` / false. Define `OAuthSettings` with the OAuth fields above and
   `pub(crate) fn oauth(&self) -> Option<&OAuthSettings>`. Add config to `serve_daemon_with` before PID
   acquisition, but until D5 guards every route, refuse startup if loaded auth is required.

**Accept** `cargo test -p hermes-daemon --lib dashboard_auth_settings` passes. Default startup remains loopback.
**If** Auth config comes from a profile, read only the daemon's serving home. Profile switch must never swap the gate.

### D4 — Implement password login and browser session routes (M)

**Files** New `crates/hermes-daemon/src/dashboard_auth_routes.rs` (handlers and tests),
existing `crates/hermes-daemon/src/lib.rs` (module declaration) and `crates/hermes-daemon/src/dashboard_auth.rs`
(password and limiter entry).

**Read first** Rust `dashboard_api::parse_query` and `http::guard_refusal`; Python
`dashboard_auth/routes.py::{login_page,api_auth_providers,auth_login,auth_password_login,auth_logout,api_auth_me}`,
`_password_rate_limited`, `_validate_post_login_target`; `dashboard_auth/cookies.py::set_session_cookies`.

**Tests first** In the new module `dashboard_password_login_contract` exercises form payload, cookies, safe/unsafe
redirect and wrong credentials. `dashboard_password_is_rate_limited` rejects attempt 11 inside 60 s.
`dashboard_logout_revokes_family` checks logout invalidates old cookies. The POST routes are absent today.

**Do**

1. Export `pub(crate) fn routes() -> Router<HttpState>` from `dashboard_auth_routes.rs`. Register the routes
   below except `/api/auth/me`, which stays in `dashboard_api::dashboard_api_routes`. D5 mounts the router.
   Define `pub(crate) struct VerifiedDashboard { pub identity: Identity, pub expires_at: u64,`
   `pub family: Option<String>, pub channel: Option<Channel> }` here. Add
   `pub(crate) fn is_public(method: &Method, path: &str) -> bool` for the exact public routes, extended by
   D7b, D8b and W1/W2. Apply a 64 KiB auth JSON cap via `DefaultBodyLimit`. Use `Cache-Control:
   no-store` on all responses, including errors, and `Referrer-Policy: no-referrer` on login HTML.
2. `GET /login?next=<path>`: return an HTML username/password form for Basic, or link via `/auth/login` for OAuth.
   Show provider display and server error via text nodes. A no-provider login renders an access explanation.
   `GET /api/auth/providers`: status 200 and `{"providers":[{"name":"basic","display_name":"Username & Password",`
   `"supports_password":true}]}` for Basic, analogous for OAuth, empty array for token-only or off. `GET /auth/login`
   queries `provider,next`; Basic returns 302 to `/login` with encoded safe next, unknown provider returns 404.
   D7b adds the OAuth arm. Until D7c, keep OAuth auth startup refused even after D5.
3. `POST /auth/password-login`: JSON `{provider,username,password,next?}`. Require same-origin browser write
   (guard in D5). Limit provider 128 bytes, username 256 bytes, password 4096 bytes and next 2048 bytes.
   Unsupported provider 404 `{"detail":"Unknown provider"}`. Bad credentials 401
   `{"detail":"Invalid credentials"}`. Permit 10 attempts in a 60 s sliding window, then 429
   `{"detail":"Too many login attempts. Try again shortly."}`. Use the shared proxy-peer bucket until a trusted
   proxy identity scheme exists. Do not trust X-Forwarded-For. Use a semaphore of 2 blocking KDF jobs, return 503
   `{"detail":"Authentication temporarily unavailable"}` when saturated. Keep the permit inside the blocking job.
4. On success return `{"ok":true,"next":"/"}` (or validated path), set `hermes_session_at` and `hermes_session_rt`
   with expirations from D2, `HttpOnly; Secure; SameSite=Lax; Path=/`, no Domain. Set Basic identity
   user_id/display_name to the configured username, email/org_id empty and provider `basic`. Apply a safe-path policy
   to `next`: one leading slash, no second slash/backslash/control, no userinfo or external scheme, reject nested
   encodings that would introduce those delimiters. Fallback `/`. Escape all HTML and only insert encoded next.
5. `POST /auth/logout` revokes the verified family or uses the presented browser access/refresh cookies.
   Expire all session and PKCE cookies at their exact paths, then 302 to `/login`. Do not refresh during logout.
   The existing `GET /api/auth/me` remains in place during this task.
6. Add private `password_login` to DashboardAuth, returning `Result<Identity, AuthError>` after limiter and
   KDF. D8b will convert an active native broker into a loopback code instead of setting cookies in step 4.

**Accept** `cargo test -p hermes-daemon --lib dashboard_password` and `cargo test -p hermes-daemon --lib dashboard_logout`
pass against the new router using a test middleware or explicit extensions.
**If** Header, HTML or cookie parsing fails, answer a generic 400. Never echo a credential value into a template.

### D5 — Gate the full dashboard listener (M, STRONG)

**Files** Existing `crates/hermes-daemon/src/http.rs` (`dashboard_guard`, `dashboard_router`,
`dashboard_index_response`),
`crates/hermes-daemon/src/dashboard_auth_routes.rs` (guard helpers), `crates/hermes-daemon/src/dashboard_api.rs`
(`status_json`, `get_status`, `auth_me`), and `crates/hermes-daemon/src/serve.rs` (`serve_daemon_with` activation).

**Read first** Rust `request_token_matches`, `browser_request_refusal`, `dashboard_spa`, and
`dashboard_api_chat::authenticate_subject`; Python `hermes_cli/web_server.py::should_require_dashboard_auth`,
`dashboard_auth/middleware.py` request authentication and `web_server_dashboard.py::_serve_index`.

**Tests first** In `http.rs`, `public_dashboard_requires_login_for_every_data_route` calls config, fallback, plugins,
the four socket/SSE paths and a mutation. Expect 401 with correct Host, 302 on protected HTML navigation, and
403 with untrusted Host. Legacy tokens and forged forwarding headers grant no access. An anonymous status request
returns only auth discovery metadata. Profile queries never expose authenticated status.
`public_dashboard_origin_is_exact`
checks foreign/malformed/multiple Origins, then legitimate cookie and native bearer. `gated_index_has_no_boot_token`
checks an authenticated body and all Set-Cookie values. Current loopback guard either rejects public Host or
allows anonymous reads on loopback. Existing tests still cover off mode.

**Do**

1. Merge D4 routes before attaching `dashboard_guard`. For gated auth, require exactly one Host matching configured
   URL authority, including effective port and bracketed IPv6. Never trust X-Forwarded-Host/Proto/Prefix or
   accept a loopback alias for the gated virtual host. In off mode retain current Host/Origin behavior.
2. In gated mode refuse duplicate/invalid Origin, any present origin that differs from configured scheme/authority,
   and a present same-site/cross-site fetch site for writes and upgrades. For browser-cookie writes and public
   password login require an exact Origin. Native token/refresh without cookies may omit Origin. Permit cross-site
   top-level GET redirects for IdP callback and login navigation, with pending state checks in D7b.
3. Exact public paths in gated mode are `GET /login`, `GET /api/auth/providers`, `GET /auth/login` and
   the loaded static assets (`WebAssets::get` under `/assets/`, fonts and favicons). Use D4's exact `is_public`.
   Permit D4's password POST under
   the origin check. D7b/D8b extend the allowlist by exact method and path. Require identity for health,
   API data reads/writes, unknown paths and SPA HTML. `GET /api/status` may carry optional verified identity.
   In gated/anonymous mode `get_status` returns only version, auth_required, auth_providers and auth_flows.
   Build these four values directly. Skip profile lookup, database calls and other status probes on this branch.
   For protected HTML GET return 302 `/login?next=<encoded safe path>`;
   API 401 uses `{"error":"unauthorized","detail":"Unauthorized"}`. Never allowlist an entire API/auth prefix.
4. Verify browser cookies on channel Browser, native bearer on Native, and a provisioned bearer by constant-time
   digest comparison. No reading the legacy dashboard secret from query/cookie/headers in gated mode. Attach
   D4's identity extension. A valid browser refresh can rotate, attach identity and send replacement cookies.
   Use a single in-flight rotation per browser family or allow a short identical-result window for parallel requests.
   Concurrent refresh responses must never clear cookies written by a winner. Native refresh stays explicit.
   In off mode keep `auth_me_response` and its loopback peer checks. In gated mode, `auth_me` returns the
   verified extension's five identity fields and `expires_at`; otherwise 401 `{"detail":"Unauthorized"}`.
   For logout allow an already expired or absent access cookie through the exact-Origin path so the handler
   can revoke a valid refresh cookie. Use one fixed logout response for missing and valid credentials.
5. Gated `dashboard_index_response` sets `__HERMES_AUTH_REQUIRED__=true`, empty `__HERMES_SESSION_TOKEN__`,
   `Cache-Control: no-store`, and omits the legacy cookie. Leave bootstrap and cookie as before in off mode.
   In gated `status_json`, emit `auth_required:true`, `auth_providers` as registered ID strings (including
   `session-token` when provisioned), and `auth_flows:["cookie"]`. D8b adds `native_pkce` when
   `dashboard_auth_routes::native_enabled(&DashboardAuth)` is true. Define that helper here returning false.
   Leave the loopback metadata and other status keys unchanged.
6. Refuse gated sockets and gated `/api/auth/ws-ticket` until D9b wires verified subjects. D9b removes this
   temporary safety refusal. Activate only Basic or provisioned-token auth in `serve_daemon_with` for now.

**Accept** `cargo test -p hermes-daemon --lib public_dashboard` and `cargo test -p hermes-daemon --lib gated_index` pass.
**If** TLS terminates at a proxy, the configured origin is the one authority for cookies, redirect and comparison.
A test can set the public HTTPS Host and Origin on an ephemeral loopback HTTP transport.

### D6 — Verify dashboard IdP JWTs (M, STRONG)

**Files** New `crates/hermes-daemon/src/dashboard_auth_jwt.rs` (validation and tests), existing
`crates/hermes-daemon/src/lib.rs` (module declaration).

**Read first** Rust `dashboard_auth::Identity`; Python `plugins/dashboard_auth/nous/__init__.py::_agent_claims`,
`_claims_for`, `plugins/dashboard_auth/self_hosted/__init__.py::_verify_id_token`, `_session`.

**Tests first** In the new module `dashboard_jwt_checks_algorithm_key_claims_and_owner` signs a synthetic JWT
with an ephemeral fixture key. Assert valid identity, then reject wrong issuer/audience, expired, future nbf,
incorrect nonce, wrong subject, missing Nous scope, key selection ambiguity, altered signature and unsupported alg.
There is no dashboard JWT validator today.

**Do**

1. Add `pub(crate) fn verify_jwt(raw: &str, jwks: &Value, policy: &JwtPolicy<'_>, now: u64)`
   `-> Result<(Identity, u64), AuthError>`. `JwtPolicy<'a>` fields are borrowed `issuer, client_id: &'a str`,
   `owner, nonce: Option<&'a str>`, `leeway: u64`, `nous: bool`. Parse three compact segments, total <=16 KiB.
   Decode base64url without padding. Exact `kid` must select one key. If absent allow only one compatible key.
2. Verify the raw signed prefix with ring and a matching JWK `kty`/curve and optional `alg`, `use` (sig),
   `key_ops` (verify). For Nous use RS256 only. Self-hosted allow RS256/384/512, ES256/384.
   RSA requires >=2048 bits; EC point uses uncompressed 0x04 plus fixed-width x/y, raw fixed-width signature.
   Refuse symmetric algorithms, missing signatures, `jku`, `x5u`, and any critical header.
   Use only keys obtained from the configured IdP. Self-hosted ES512 is outside this first supported set.
3. Check exact issuer, nonempty bounded sub, audience membership (string or array), `azp` equals client for
   multiple audiences (and if present), required finite integer `exp`, optional integer `iat`/`nbf` with leeway.
   The local session never outlives the unadjusted exp unless renewed via D7c. For self-hosted code exchange,
   require the nonce sent in the authorize request. Apply the configured subject check on initial and renewed tokens.
4. For Nous also require `agent_dashboard:access` in the space-separated `scope`. If present,
   `agent_instance_id` must match the `agent:` suffix. Missing contract version is valid; explicit version
   other than 1 is `Unavailable`. No email/display name for Nous. Self-hosted maps email, name/preferred_username/
   nickname/email display order, and org_id/organization/group names as in Python. Return only normalized identity
   plus expiry, never echo the token or untrusted claim bodies in errors.

**Accept** `cargo test -p hermes-daemon --lib dashboard_jwt` passes.
**If** A test uses RSA private material, generate a disposable test fixture or use a test-only EC fixture key. Never use
a real issuer key or contact an issuer.

### D7a — Dashboard IdP exchange and endpoint validation (M, STRONG)

**Files** New `crates/hermes-daemon/src/dashboard_auth_oidc.rs` (provider network/fixtures), existing
`crates/hermes-daemon/src/lib.rs` (module declaration).

**Read first** Rust D3 `OAuthSettings`, D6 `verify_jwt` and existing `dashboard_api_oauth::xai_discovery`.
Python `plugins/dashboard_auth/{nous,self_hosted}/__init__.py::start_login`, `_grant` and self-hosted
`_fetch_discovery`, `_token_endpoint_auth`.

**Tests first** In the new module `dashboard_oidc_endpoints_are_pinned` rejects foreign JWKS/token URLs,
redirects, userinfo and oversized payloads. `dashboard_oidc_exchange_shape` captures the exact requests and
asserts the expected token field and confidential-client auth mode. Dashboard IdP exchange is absent today.

**Do**

1. Add `pub(crate) struct Endpoints` holding verified issuer, authorization endpoint, token endpoint and JWKS URI,
   plus advertised client authentication methods. `pub(crate) async fn endpoints(cfg: &OAuthSettings)`
   `-> Result<Endpoints, AuthError>` returns the Nous Portal paths `/oauth/authorize`, `/api/oauth/token`,
   `/.well-known/jwks.json`, or loads self-hosted `<issuer>/.well-known/openid-configuration`.
   Self-hosted metadata requires same configured issuer (trailing slash normalized) and all three HTTPS endpoints
   with same scheme/host/port, no userinfo, fragment or backslash. Use redirect policy none, 10 s per call,
   maximum 64 KiB response, JSON map required. Keep endpoints and provider responses out of logs and errors.
2. Add `pub(crate) fn authorize_url(cfg: &OAuthSettings, ep: &Endpoints, redirect: &str, state: &str,`
   `challenge: &str, nonce: &str) -> Result<reqwest::Url, AuthError>`. Encode `response_type=code,client_id,`
   `redirect_uri,scope,state,code_challenge,code_challenge_method=S256`. Scope `agent_dashboard:access`
   for Nous, configured scopes for self-hosted. Send `nonce` for self-hosted only.
3. Add `pub(crate) struct UpstreamGrant` with private provider and refresh token fields, no Debug.
   `pub(crate) struct LoginProof` has `identity: Identity`, `expiry: u64`, and `upstream: Option<UpstreamGrant>`.
   Add `pub(crate) async fn exchange_code(cfg: &OAuthSettings, ep: &Endpoints, code: &str,`
   `verifier: &str, redirect: &str, nonce: &str) -> Result<LoginProof, AuthError>`.
   POST form `grant_type=authorization_code,client_id,code,code_verifier,redirect_uri`. Self-hosted confidential
   auth defaults to client_secret_basic. Use client_secret_post if advertised without Basic. In Basic mode use
   form encoding for each client credential before joining with colon and base64. If advertised methods support
   neither, refuse without sending. Select `access_token` (Nous) or `id_token` (self-hosted) and a nonblank
   optional `refresh_token`. Validate with D6 and a bounded JWKS fetch. Return only the normalized proof.
4. Use a private injected HTTP executor in tests. Parse a fake IdP denial to fixed Invalid and outages/429/5xx
   to Unavailable. Never report grant, password or body strings in HTTP errors.

**Accept** `cargo test -p hermes-daemon --lib dashboard_oidc_endpoints` and
`cargo test -p hermes-daemon --lib dashboard_oidc_exchange` pass.
**If** An IdP publishes cross-origin token/JWKS endpoints, Rust refuses that deployment. Same-origin pinning is
a stricter policy than Python's endpoint scheme check.

### D7b — Dashboard browser authorization and callback state (M, STRONG)

**Files** New `crates/hermes-daemon/src/dashboard_auth_oauth.rs` (state/routes/tests), existing
`crates/hermes-daemon/src/dashboard_auth.rs` (per-listener state and mint),
`crates/hermes-daemon/src/dashboard_auth_routes.rs`
(route dispatch, allowlist and module declaration).

**Read first** Python `dashboard_auth/routes.py::_start_upstream_login`, `auth_callback`, and `_complete_login`.
Rust D7a `authorize_url`, `exchange_code`, and `http::dashboard_guard` public-path handoff.

**Tests first** In the new module `dashboard_oidc_roundtrip_state_is_bound_and_consumed` uses fake exchange
with state, cookie, verifier and nonce. Valid pair gives a local session. Wrong/repeated pairs,
missing cookie and a changed provider never mint a session. No callback exists in Rust today.

**Do**

1. Declare `#[path = "dashboard_auth_oauth.rs"] pub(crate) mod oauth;` in the routes module. Put a per-listener
   `OAuthPending` store inside DashboardAuth, 256 live entries, TTL 600 s. Allocate independent state,
   verifier, cookie handle and OIDC nonce from D1. Use SHA-256 and unpadded base64url for the challenge.
   Store selected provider, safe next, callback URL, pinned endpoints and optional native handle server-side.
2. Export `pub(crate) async fn start(state: &HttpState, next: String, native: Option<String>) -> Response`.
   Read the pinned OAuth settings, acquire endpoints before allocating state, then return 302 to D7a's URL.
   Set `hermes_session_pkce=<handle>; HttpOnly; Secure; SameSite=Lax; Path=/; Max-Age=600`.
   Callback URL is configured origin plus `/auth/callback`. Use the OAuth arm in `auth_login`.
3. Register the public `GET /auth/callback?code=&state=&error=&error_description=`. Absent cookie returns 400
   `{"detail":"Missing PKCE state cookie"}`. If state fails constant-time comparison, return 400
   `{"detail":"OAuth state mismatch (CSRF check failed)"}`. Atomically consume a matching pending row once.
   No outgoing request for missing code or IdP error. Clear PKCE cookie on settlement. Expired/replayed/denied
   callbacks return generic 400. Refuse duplicate query keys and oversized code/state/cookie values.
4. Exchange via D7a, mint a Browser session with `mint_oauth(&self, proof: LoginProof, channel: Channel)`
   `-> Result<SessionGrant, AuthError>`, set D4's cookies and return 302 to stored next. Add the optional
   grant to the family with access capped at proof expiry. D7c adds renewal. D8b completes the native handoff.
   Until then reject a native handle. Keep OAuth listener activation blocked until D7c.

**Accept** `cargo test -p hermes-daemon --lib dashboard_oidc_roundtrip` passes.
**If** A callback was cancelled after an exchange, its code remains spent. The caller starts a fresh sign-in.

### D7c — Renew provider-backed dashboard sessions (M, STRONG)

**Files** Existing `crates/hermes-daemon/src/dashboard_auth.rs` (session renewal),
`crates/hermes-daemon/src/dashboard_auth_oidc.rs` (refresh exchange), `crates/hermes-daemon/src/http.rs` (cookie path)
and `crates/hermes-daemon/src/serve.rs` (OAuth activation).

**Read first** Rust D2 `DashboardAuth::rotate`, D7b `callback`; Python
`dashboard_auth/refresh_singleflight.py::refresh_session_coalesced`, `dashboard_auth/middleware.py::_serve_refreshed`,
`plugins/dashboard_auth/nous/__init__.py::_refresh_request`, self-hosted `_grant`.

**Tests first** In the auth module `oidc_refresh_singleflight_does_not_revive_logged_out_family` runs two waiters
with a held fake exchange then revokes. Assert one grant exchange, no cookies/session installed, and replay
refused. `oidc_refresh_keeps_unrotated_grant_and_subject` renews valid expiry and rejects changed identity.
The baseline OAuth local access expires without provider exchange.

**Do**

1. Use the D7b family grant, separate from local access/refresh digests. Cap access expiry at provider exp.
   When a provider refresh token exists, retain the local refresh handle up to the earlier of family max and
   86400 s for Nous or 2592000 s for self-hosted. Without a grant the upstream JWT exp caps both.
   Never send the provider grant to the browser.
2. Add `async fn refresh_oauth(settings: &OAuthSettings, grant: &UpstreamGrant)`
   `-> Result<(Identity, u64, UpstreamGrant), AuthError>`. Nous sends grant in both form `refresh_token` and
   header `x-nous-refresh-token`, with `grant_type=refresh_token,client_id`; self-hosted sends
   `grant_type=refresh_token, refresh_token, client_id` plus the same confidential auth as D7a. Use D6 again.
   Self-hosted keeps the old provider grant if omitted. A 400/401 rejection expires that family, 429/5xx/outage
   yields 503 and keeps it. Never retry a possibly spent grant on ambiguous transport outcome in the same call.
3. Add `pub(crate) async fn renew(self: &DashboardAuth, token: &str, channel: Channel,`
   `provider: Option<&str>) -> Result<SessionGrant, AuthError>`. Own an Arc to the session store, start a
   cancellation-safe worker per family and keep an in-flight result for other waiters. No lock held over HTTP.
   Rekey local tokens once on success. Let concurrent browser waiters receive identical results for <=2 s.
   Native caller replays are refused after the one successful rotation. Verify family still exists and subject
   and provider match when committing. Logout drops a family even during renewal, and no result may recreate it.
4. Change D5 browser refresh path to use `renew` and remove the OAuth startup refusal. D8b uses the same path
   for native clients. Never refresh auth for public static resources. Record provider, method and outcome in
   existing tracing logs with no fields from bearer/cookie/query and no raw URLs.

**Accept** `cargo test -p hermes-daemon --lib oidc_refresh` passes.
**If** Logout races an IdP refresh that already rotated there, discard the new grant after checking the local family.
Rust uses local revocation and never treats the remote token as a dashboard bearer.

### D8a — One-use native dashboard broker (M, STRONG)

**Files** New `crates/hermes-daemon/src/dashboard_auth_native.rs` (broker and tests),
existing `crates/hermes-daemon/src/dashboard_auth.rs` (per-listener broker) and
`crates/hermes-daemon/src/dashboard_auth_routes.rs` (module declaration).

**Read first** Rust D1 `nonce`; Python `dashboard_auth/routes.py::_validate_loopback_redirect_uri`,
`_finish_native_login`, and `dashboard_auth/native_flow.py::redeem_code`.

**Tests first** `native_broker_requires_loopback_and_s256` tests DNS host, userinfo, encoded/backslash host,
fragment, duplicate code/state and missing S256. `native_broker_wrong_verifier_spends_code` redeems wrong then
correct verifier; both return Invalid. `native_broker_expires_both_stages` checks 600 s and 120 s limits
with a fake clock. Rust has no dashboard broker today.

**Do**

1. Declare `#[path = "dashboard_auth_native.rs"] pub(crate) mod native;` in the routes module.
   Attach a `NativeBroker` instance to each DashboardAuth. Add
   `fn begin(&self, provider: &str, challenge: &str, method: &str, redirect: &str, state: &str)`
   `-> Result<String, AuthError>` returning a handle. Require 43 base64url challenge characters, S256,
   and state <=512 bytes. Require canonical HTTP loopback IP literal `127.0.0.1` or `[::1]`, explicit
   nonzero port, and reject fragment, controls, backslash, userinfo and existing `code`/`state` query keys.
   Exact raw authority must match the canonical literal and port. Canonicalize empty path to slash.
2. Keep pending 600 s and issued codes 120 s with one shared cap of 256. Limit 8 pending per listener proxy peer
   (one bucket until proxy IP is verified). Use random handles and codes. Store the original state server-side.
3. Add `fn complete(&self, handle: &str, provider: &str, proof: NativeProof)`
   `-> Result<String, AuthError>`. `pub(crate) enum NativeProof { Password(Identity), OAuth(LoginProof) }`.
   Consume matching-provider pending once, bind one code to the proof and challenge, append encoded code and
   original state to the validated loopback URL. No tokens in the redirect.
4. Add `fn redeem(&self, code: &str, verifier: &str) -> Result<NativeProof, AuthError>`. Take code before
   checking verifier. Validate 43..=128 RFC 7636 unreserved verifier characters and compare S256 digest
   in constant time. All failures share one result. Export broker methods with `pub(crate)`.

**Accept** `cargo test -p hermes-daemon --lib native_broker` passes.
**If** A URL parser normalizes an unusual IP authority before validation, use a separate raw authority compare.

### D8b — Native dashboard HTTP routes (M, STRONG)

**Files** Existing `crates/hermes-daemon/src/dashboard_auth_native.rs` (handlers/tests),
`crates/hermes-daemon/src/dashboard_auth.rs` (advertise native capability),
`crates/hermes-daemon/src/dashboard_auth_routes.rs` (dispatch), and
`crates/hermes-daemon/src/dashboard_auth_oauth.rs` (callback completion).

**Read first** Rust D4 `auth_password_login`, D7b `start`/`callback`, D7c `renew`; Python
`dashboard_auth/routes.py::auth_native_authorize`, `auth_native_token`, `auth_native_refresh`.

**Tests first** In the native module `native_broker_http_roundtrip` starts native authorize, uses a password
with pending state, redeems the returned code and verifies bearer on auth/me. Assert no session cookies.
`native_broker_refresh_requires_native_grant` verifies refresh returns new tokens, old and browser grants refuse.
These three HTTP routes are absent today.

**Do**

1. Register exact public `GET /auth/native/authorize?provider=&code_challenge=&code_challenge_method=S256&`
   `redirect_uri=&state=`. Omitted provider selects the configured interactive provider, unknown returns 404.
   Missing/wrong method returns 400 `{"detail":"code_challenge_method must be S256"}`.
   Store the broker handle in `hermes_native_broker` (Secure, HttpOnly, SameSite=Lax, Path=/, Max-Age=600)
   for Basic, return 302 to `/login`. For OAuth call D7b `start` with the handle. No login token in this cookie.
2. After password or OAuth success with a matching broker, call `NativeBroker::complete`. Return its loopback
   URL in Basic JSON `next` or as the OAuth 302 location. Clear broker and PKCE cookies. Never issue a Browser
   session or revert an expired broker into a browser login.
3. `POST /auth/native/token` JSON `{code,code_verifier}`: no cookie side effects. Use D8a redeem and mint Native
   on success. Generic 400 `{"detail":"Invalid or expired authorization code."}` on any failed redemption.
   Success returns `{access_token,refresh_token,token_type:"Bearer",expires_at,provider,user_id}`.
4. `POST /auth/native/refresh` JSON `{refresh_token,provider?}` calls D7c `renew` on Native only. Empty
   token returns 400 `{"detail":"refresh_token required"}`; rejected/expired returns 401
   `{"error":"session_expired","detail":"Refresh token expired or invalid; start a new sign-in."}`.
   Capacity/outage is 503. Success uses the token response shape and sets no cookies.
5. Add all three methods to the exact allowlist, cap bodies at 64 KiB, and return true from
   `dashboard_auth_routes::native_enabled` only for an interactive provider on a gated listener. D5's `status_json`
   uses this method, so `auth_flows` now advertises `native_pkce`.

**Accept** `cargo test -p hermes-daemon --lib native_broker` passes.
**If** The peer offered a Bearer but no browser cookie, the native token endpoint still requires its one-use code.

### D9a — Mint and bind gated socket tickets (M, STRONG)

**Files** New `crates/hermes-daemon/src/dashboard_socket_auth.rs` (gated ticket store/tests), existing
`crates/hermes-daemon/src/lib.rs`, `crates/hermes-daemon/src/dashboard_auth.rs` (per-listener store) and
`crates/hermes-daemon/src/dashboard_api_chat.rs`
(`post_ws_ticket`, `authenticate_subject` and route contracts).

**Read first** Rust `issue_ticket_with`, `verify_ticket_with`, `ws_with_upstream`, `pub_events_key`; Python
`dashboard_auth/routes.py::api_auth_ws_ticket`, `dashboard_auth/ws_tickets.py::mint_ticket` and
`web_routers/webapp.py::mint_socket_ticket`. Embedded `web-dist/assets/api-ESd4d_AR.js` uses `/api/auth/ws-ticket`.

**Tests first** In the new module `gated_ws_ticket_one_use_expiry_and_logout` redeems a ticket twice and after
expiry/logout, and checks it resolves the verified identity only once. In chat module `gated_ws_rejects_legacy`
uses old signed ticket and daemon token against gated state. The current handler mints a loopback subject only.

**Do**

1. Add `pub(crate) struct SocketTickets` and per-daemon field with 30 s TTL and 256 outstanding tickets.
   Under one mutex, purge expired, mint random digest-indexed one-time ticket, and pop during redemption. Bind
   to verified session family and stable identity. Capacity refusal returns 503. Use a typed
   `SocketGrant { subject: String, family: Option<String>, expires_at: u64 }` from the verifying function.
2. Change `post_ws_ticket` to extract optional `VerifiedDashboard` from request extensions. Gated requires
   that identity and returns `{ticket,ttl_seconds:30}` no-store. For a provisioned bearer use a process-scoped
   subject and cap the socket at 24 hours. Avoid creating a new Browser/Native session per dial.
   Off mode still uses the legacy issuer and verifier with existing lifetime.
3. For gated chat, reject legacy query tokens and signed tickets. A new ticket must resolve to an active family.
   Use a subject scoped to identity and session family for attach replay and event fan-out. Session logout and
   expiry must block outstanding ticket redemption. Pass through old loopback subject and semantics in off mode.
4. Change the call sites to use the verified grant. Do not expose a gated socket yet. D9b ties live socket
   lifetime to the family and removes the guard's temporary refusal. Keep the existing unscoped shape for
   `/api/auth/ws-ticket` since the shipped SPA uses one for each dial. All mounted sockets share the dashboard owner.

**Accept** `cargo test -p hermes-daemon --lib gated_ws` passes.
**If** A bad or duplicate query credential is present, reject instead of trying an alternate credential.

### D9b — Guard and revoke open dashboard sockets (M, STRONG)

**Files** Existing `crates/hermes-daemon/src/dashboard_api_chat.rs` (`ws_with_upstream`, `proxy_socket`,
`handle_pty_socket`, `pub_events_key`, `get_pub_ws`, `get_events`), `crates/hermes-daemon/src/http.rs`
(`dashboard_guard`),
`crates/hermes-daemon/src/dashboard_socket_auth.rs` (revocation lease), and `crates/hermes-daemon/src/dashboard_auth.rs`
(family expiry notification).

**Read first** Rust `proxy_socket`, `EventsStreamState::drop`, `handle_pty_socket` teardown;
Python `dashboard_auth/middleware.py::gated_auth_middleware`, `webapp_sign_in.py` socket revocation binding.

**Tests first** In the chat module add `gated_live_ws_and_events_close_on_logout`: subscribe with a fresh ticket,
logout, wait on socket or SSE termination and confirm a new subscription fails. Add
`gated_socket_origin_refuses_before_upgrade`: mismatched Origin, wrong Host and invalid query each fail.
The baseline keeps connected sockets alive and ignores gated family state.

**Do**

1. Provide `pub(crate) fn subscribe_family(&self, id: &str) -> Option<tokio::sync::watch::Receiver<bool>>`
   for live families. Registration checks liveness and subscribes under the same lock as revocation. Logout
   or terminal refresh failure sends false. Track session/family expiry and cap every live lease at verified
   access expiry. No background per-ticket task.
2. For chat proxy, PTY, pub and events, thread the lease into the actual loop and close on cancellation or expiry.
   Use existing cleanup paths for PTY child kill, attachment fence release and bus unsubscribe. Do not bypass
   the teardown tail by dropping the whole future after spawn. For socket close use 4401 and `Unauthorized`
   where a close can be sent. For SSE end the stream. Check liveness before any pump setup and before replay.
3. Remove D5's blanket gated socket refusal. Only exact `GET /api/ws`, `/api/pty`, `/api/pub`, `/api/events`
   may proceed from guard to query ticket authentication after Host and Origin checks. Keep
   `POST /api/auth/ws-ticket` behind verified auth. For gated `POST /api/pub` use the verified extension,
   then enforce the same channel/profile checks as the established browser flow.

**Accept** `cargo test -p hermes-daemon --lib gated_live_ws` and
`cargo test -p hermes-daemon --lib gated_socket_origin` pass.
**If** The PTY test environment lacks the executable, use its existing fake-program seam and assert teardown
through a test-owned child or pipe. Browser-facing auth failure never starts a child.

### W1 — Window-ticket mint and redemption (M, STRONG)

**Files** New `crates/hermes-daemon/src/dashboard_webapp.rs` (handlers, per-listener store/tests), existing
`crates/hermes-daemon/src/dashboard_auth.rs` (store), `crates/hermes-daemon/src/dashboard_auth_routes.rs`
(mount/allowlist), and
`crates/hermes-daemon/src/dashboard_api_stubs.rs` (`stubbed_routes_over_http_501_and_leave_store_unchanged`).

**Read first** Rust `http::request_token_matches`, `dashboard_auth::DashboardAuth::family_active`, D4 verified
identity helper. Python `hermes_cli/web_routers/webapp.py::_mint_handoff_ticket`, `issue_window_ticket`,
`redeem_window_ticket` and `child_window_page`.

**Tests first** In the new module, `webapp_window_ticket_is_owner_bound_and_single_use` issues a ticket, tries
wrong origin and wrong family, then correct origin/family and replay. Expect 403, 403, 200 and 403.
`webapp_window_ticket_expiry_and_capacity` checks 128 entries, 30 s and expired cleanup. These endpoints are absent.

**Do**

1. Add `pub(crate) struct WindowTickets` to DashboardAuth, default empty. Use one lock, digest-indexed 32-byte
   opaque tokens and a testable monotonic clock. Lifetime 30 s, max 128, evict the oldest after pruning expired
   entries (same upstream cap policy). Each entry binds exact origin and local credential generation or browser family.
2. `POST /api/webapp/window-ticket` has no request body. Require the loopback dashboard token or a verified
   Browser session. Native/provisioned callers lack a browser session and receive 403. Return `{"ticket":"..."}`
   with no-store. Bind local tickets to a digest of the legacy dashboard credential. Use the configured origin
   when gated. For loopback bind to the validated HTTP Origin from this request.
3. `POST /webapp/window-session` has no body; require exactly one `Origin` and one
   `X-Hermes-Window-Ticket` header. Compare the normalized exact origin, with real HTTP scheme in off mode and
   configured HTTPS scheme in gated mode. Wrong/missing origin gives 403
   `{"detail":"Webapp window handoff requires a same-origin request"}`. Never take a ticket from a URL query.
4. Take a valid ticket once under the lock. In off mode require its local credential generation still matches
   and return `{"token":"..."}`. In gated mode require a matching live Browser family (cookies are shared between
   its windows), then return `{"ok":true}` with no bearer and no cookie changes. Missing, expired, already used,
   and wrong-family attempts return 403
   `{"detail":"Webapp window link expired or was already used; open a new window"}`.
   Do origin/family validation before consuming a usable ticket. Logout invalidates remaining tickets by family.
5. Mount exact paths through the existing auth router. Delegate only `POST /webapp/window-session` to this
   ticket-aware guard. Declare the module in `dashboard_auth_routes.rs` with
   `#[path = "dashboard_webapp.rs"] pub(crate) mod webapp;`. Keep the fallback wildcard for other paths and
   change the 501 test fixture from `window-ticket` to `socket-ticket`. W2 adds the child GET separately.

**Accept** `cargo test -p hermes-daemon --lib webapp_window_ticket` passes.
**If** A browser tries a modifying request without Origin, refuse it. Test clients can supply the exact test origin.

### W2 — Child window and dashboard launch control (M)

**Files** Existing `crates/hermes-daemon/src/dashboard_webapp.rs` (child HTML/tests),
`crates/hermes-daemon/src/http.rs` (`dashboard_index_response`/asset registration),
`crates/hermes-daemon/src/dashboard_auth_routes.rs` (exact GET allowlist); new
`crates/hermes-daemon/assets/dashboard-window.js` (launcher and child script).

**Read first** Rust `http::dashboard_spa` and `dashboard_index_response`; Python
`hermes_cli/web_routers/webapp.py::child_window_page`, `_handoff_page`, `_WINDOW_SCRIPT`.

**Tests first** In the webapp module `webapp_window_page_exposes_no_secret` requests the child URL and checks
no token, cache no-store, CSP and no-referrer, and no query interpolation. In `http.rs`
`dashboard_index_loads_window_control` checks the script tag and no duplicate scripts. Neither exists now.

**Do**

1. Add exact `GET /webapp/window` anonymous HTML shell. Text `Opening Hermes` and
   `Authorizing this Hermes window…`. Set `Cache-Control: no-store`, `Referrer-Policy: no-referrer`,
   `Content-Security-Policy: default-src 'none'; script-src 'self'; connect-src 'self'; frame-ancestors 'none';`
   `base-uri 'none'; form-action 'none'`. Link the external self-hosted JS asset. No HTML interpolation of request input.
2. Use an explicit `GET /assets/dashboard-window.js` route with JS content type. Load it deferred in the index.
   Render a small `Open in new window` button when the dashboard is in Browser/off mode. Open a child synchronously
   from the click with `noopener` and `#channel=<crypto.randomUUID()>`. Use
   `BroadcastChannel("hermes.webapp.window:" + id)`. After child sends `{type:"ready"}`, POST window-ticket
   with same-origin credentials, then send the 43-char ticket through the channel only. Time out after 30 s and
   close channels. With `noopener` the opener can get a null return even when a window opened. Rely on the
   ready message/timeout to determine success. The parent passes current path/search/hash, restricted to
   same-origin paths. No credential in a window name, history or URL.
3. Child immediately clears its fragment with `history.replaceState`. Match the UUID form. After one valid message
   POST `/webapp/window-session` with `X-Hermes-Window-Ticket` and same-origin credentials.
   Off mode stores returned token in `sessionStorage` under
   `hermes.webapp.session.v1:${JSON.stringify([location.origin,""])}` (same upstream key). Gated mode expects
   `ok:true`, leaves credentials in cookies. Use `location.replace` only to an origin-equal URL with single
   leading slash and no credentials. Send `{type:"done"}` (or `{type:"error"}`) before closing channel.
4. Show Python's timeout text `This window link expired. Open a new window from the original tab.` and
   `Open this window from an authorized Hermes Webapp tab.` for invalid channel. Keep the child in a readable
   error state if popup/storage is unavailable. The main dashboard stays usable if opening a child fails.

**Accept** `cargo test -p hermes-daemon --lib webapp_window_page`,
`cargo test -p hermes-daemon --lib dashboard_index_loads_window` and
`node --check crates/hermes-daemon/assets/dashboard-window.js` pass. Browser click opens a second authorized window.
**If** The upstream embedded SPA does not import the script itself, inject the deferred URL from `dashboard_index_response`.
Do not hand-edit a minified hashed bundle.

### W3 — Verify and document the HTTPS proxy deployment (M)

**Files** Existing `crates/hermes-daemon/src/http.rs` (socket-backed smoke in module tests),
`RUNBOOK.md` (dashboard section). This is execution work. The planner writes only this plan.

**Read first** Rust `dashboard_router`, `dashboard_bind_env`, `BindConfig::validate_loopback`,
`dashboard_api_oauth::start_oauth_login`; Python `hermes_cli/web_server.py::should_require_dashboard_auth`.

**Tests first** In `http.rs` add `dashboard_https_proxy_contract` against a loopback fixture. Cover exact
public Host/Origin, 302 login, 401 anonymous config, successful login and identity, authenticated status, one-shot
window ticket, and post-logout 401 for the old cookie. Baseline has no end-to-end gated deployment.

**Do**

1. Add runbook example with `hermes serve --host 127.0.0.1 --port 8080` and a same-host TLS reverse proxy
   virtual host, `dashboard.public_url: https://dashboard.example.test`. Proxy only to the dashboard port,
   preserve public Host and upgrade headers, disable buffering for SSE, and keep query/cookie/bearer out of access logs.
   Redirect HTTP to HTTPS at the proxy. Include exact auth setting examples, with placeholder values only.
2. Specify loopback-only as the default. Direct remote binds and `--insecure` still refuse. Remote clients
   use the HTTPS origin even when an SSH tunnel is present, and the backend never trusts forwarding headers.
   Record dedicated hostname/root mount and the need to sign in again after daemon restart.
3. List browser window/auth and live provider checks below. Preserve the operator's credential files.
   Make the Qwen discontinued-login path explicit and note xAI entitlement failures.

**Accept** `cargo test -p hermes-daemon --lib dashboard_https_proxy_contract` passes.
**If** The test loader would read process env, use D3's injected lookup with an empty map and temp config.
Use the existing `http.rs` ephemeral listener helper and a client with redirects disabled.

**Out of scope**

- The upstream gateway Webapp's newer `/api/webapp/socket-ticket` and `/webapp/launch` surfaces, OS-UID launch
  links, relay/plugin/audio socket scopes and peer pass. The Rust embedded console uses `/api/auth/ws-ticket`.
  The three window-handoff routes in this plan are `window-ticket`, `window-session`, and `window`.
- Direct non-loopback daemon listeners, subpath proxy deployments, multi-owner enrollment and session persistence
  across restarts. The supported remote deployment uses a dedicated HTTPS origin and the existing loopback binds.
- New Qwen OAuth signup, external credential import, paid-plan workarounds, other provider OAuth refresh,
  and Anthropic singleton refresh. Existing CLI and API-key routes retain their supported behavior.

**Order and parallel work**

The coordinator admits the next ready task after acceptance. Use plan IDs as the handoff. Each result includes
the tested checkout and decisive outputs. Only task-level file ownership is granted. No two tasks share a HOT file.
A1, P1, P2 and D1 have independent code ownership except for crate exports listed in their tasks. P4/P5 can run
with P6 once P3 is accepted and P3b releases `oauth_refresh.rs`. D6/D7a can run alongside D4/D5 after D3.
D8a and D9a can run against their accepted prerequisites when their files are free. W3 runs on the combined candidate.

**Final check**

Run from the repository root in the executor environment. Fixture servers use loopback and test-owned credentials.
Each command must exit 0 and report that the named tests passed. The socket-backed smoke must observe
`302 /login`, `401 Unauthorized`, a verified identity, `200` on window redemption, then `403` on replay.
The same credential after logout must receive `401`. Observe one vendor refresh and one replay on a synthetic 401.

```sh
set -eu
export CARGO_PROFILE_DEV_DEBUG=0 CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=4
cargo test --offline -p hermes-daemon --test dashboard_surface dashboard_https_proxy_contract
cargo test --offline -p hermes-daemon --lib native_broker
cargo test --offline -p hermes-daemon --lib gated_live_ws
cargo test --offline -p hermes-agent --lib oauth_
cargo test --offline -p hermes-agent --lib anthropic_pkce
node --check crates/hermes-daemon/assets/dashboard-window.js
```

At a real dedicated HTTPS origin, open the dashboard in a fresh browser, sign in, and click
`Open in new window`. Both tabs load the same profile. Log out in one and confirm the other requires login on
its next request and the chat stream closes. Test Basic, one provisioned Nous dashboard client, and a configured
OIDC issuer with its owner subject. Complete a native callback on a separate loopback port and redeem once.

Provider checks require a real Anthropic account and permitted vendor use, a Nous Portal login, xAI OAuth with
Grok API entitlement, and any surviving legacy Qwen grant. Connect Anthropic on the dashboard, select it for chat,
and make one real Messages turn on the same profile. For each renewable provider, observe success before and after
natural expiry or vendor-supported test expiry. Confirm disconnect/rotation across profiles with test fixtures.
If Qwen refuses a legacy grant, verify the discontinuation error and state it as vendor-unverified live renewal.
