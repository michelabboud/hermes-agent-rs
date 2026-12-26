//! Google Chat platform factory (HTTP events callback, Pub/Sub pull, and OAuth replies).
//!
//! **Inputs.** Only the profile's `config.yaml` (`platforms.google_chat`)
//! and its isolated secrets are read — never the process environment or
//! another profile.
//!
//! **Auth.** Outbound requests use a static `access_token` when configured,
//! or exchange a service-account credential (`GOOGLE_CHAT_SERVICE_ACCOUNT_JSON`
//! / `service_account_json`, falling back to scoped
//! `GOOGLE_APPLICATION_CREDENTIALS`) via [`ServiceAccountTokens`].
//!
//! **HTTP callback.** Mounted at `/webhooks/google_chat/{profile}` behind
//! [`guard_routes`]. Every POST verifies the `Authorization: Bearer` Google
//! ID token via [`GoogleIdTokens`] and the lowercased CSV allowlist before
//! dispatching JSON, preserving upstream refusal codes in
//! `{"ok":false,"code":"<code>"}`. Pub/Sub push envelopes require an exact
//! match against `http_events_subscription`.

use std::collections::HashSet;
use std::sync::Arc;

use axum::Router;
use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Json, Response};
use axum::routing::post;
use hermes_gateway::PlatformAdapter;
use hermes_gateway::admission::{PlatformAdmission, parse_allowlist};
use hermes_platforms::google_chat::auth::{GoogleIdTokens, ServiceAccountTokens};
use hermes_platforms::google_chat::{
    GoogleChatAdapter, GoogleChatConfig, PLATFORM, parse_pubsub_push_event, pull,
};
use hermes_platforms::transport::HttpTransport;
use serde_json::{Value, json};

use super::other::{
    DEFAULT_BODY_LIMIT, WorkerAdapter, enabled, guard_routes, hook_path, setting, transport,
};
use super::{Binding, Boot, ReplyMode, dm_rule};

/// The profile name is not a valid literal segment.
pub const ERR_PROFILE: &str = "google_chat: profile name is invalid";
/// HTTP callback mode requires URL/audience, expected emails, and credentials.
pub const ERR_NOT_CONFIGURED: &str =
    "google_chat: configure http_events_url, http_events_service_account_email, and credentials";
/// Service-account JSON or file path was refused.
pub const ERR_CREDENTIALS: &str = "google_chat: service account credential is invalid";
/// Pub/Sub pull subscription name is malformed or does not match `project_id`.
pub const ERR_SUBSCRIPTION: &str = "google_chat: subscription_name must match projects/<project>/subscriptions/<sub> and match project_id";
/// Pub/Sub pull mode requires service-account OAuth credentials.
pub const ERR_PULL_CREDENTIALS: &str = "google_chat: Pub/Sub pull mode requires service_account_json or GOOGLE_APPLICATION_CREDENTIALS";
/// `allow_all_users` / `GOOGLE_CHAT_ALLOW_ALL_USERS` is not a boolean.
pub const ERR_ALLOW_ALL: &str =
    "google_chat: allow_all_users or GOOGLE_CHAT_ALLOW_ALL_USERS must be true or false";

#[derive(Clone)]
struct HookState {
    adapter: Arc<GoogleChatAdapter>,
    verifier: Arc<GoogleIdTokens>,
    audience: String,
    expected_emails: Vec<String>,
    http_events_subscription: Option<String>,
}

/// The registered [`super::Factory`]: build the Google Chat adapter and its
/// verified HTTP events route on the same `Arc`.
pub fn build(boot: &Boot<'_>) -> Result<Option<Binding>, &'static str> {
    if hermes_home::validate_profile_name(boot.profile.name.as_str()).is_err() {
        return Err(ERR_PROFILE);
    }
    if enabled(boot, PLATFORM) == Some(false) {
        return Ok(None);
    }
    build_inner(boot, None)
}

#[cfg(test)]
fn build_with_transport(
    boot: &Boot<'_>,
    http: Arc<dyn HttpTransport>,
) -> Result<Option<Binding>, &'static str> {
    if hermes_home::validate_profile_name(boot.profile.name.as_str()).is_err() {
        return Err(ERR_PROFILE);
    }
    if enabled(boot, PLATFORM) == Some(false) {
        return Ok(None);
    }
    build_inner(boot, Some(http))
}

fn build_inner(
    boot: &Boot<'_>,
    injected_http: Option<Arc<dyn HttpTransport>>,
) -> Result<Option<Binding>, &'static str> {
    let api_base = setting(boot, PLATFORM, "api_base", "GOOGLE_CHAT_API_BASE");
    let access_token = setting(boot, PLATFORM, "access_token", "GOOGLE_CHAT_ACCESS_TOKEN");
    let sa_setting = setting(
        boot,
        PLATFORM,
        "service_account_json",
        "GOOGLE_CHAT_SERVICE_ACCOUNT_JSON",
    )
    .or_else(|| {
        boot.secrets
            .get("GOOGLE_APPLICATION_CREDENTIALS")
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .map(ToOwned::to_owned)
    });
    let project_id =
        setting(boot, PLATFORM, "project_id", "GOOGLE_CHAT_PROJECT_ID").or_else(|| {
            boot.secrets
                .get("GOOGLE_CLOUD_PROJECT")
                .map(str::trim)
                .filter(|v| !v.is_empty())
                .map(ToOwned::to_owned)
        });
    let subscription_name = setting(
        boot,
        PLATFORM,
        "subscription_name",
        "GOOGLE_CHAT_SUBSCRIPTION_NAME",
    )
    .or_else(|| {
        boot.secrets
            .get("GOOGLE_CHAT_SUBSCRIPTION")
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .map(ToOwned::to_owned)
    });
    let http_events_url = setting(
        boot,
        PLATFORM,
        "http_events_url",
        "GOOGLE_CHAT_HTTP_EVENTS_URL",
    );
    let http_events_audience = setting(
        boot,
        PLATFORM,
        "http_events_audience",
        "GOOGLE_CHAT_HTTP_EVENTS_AUDIENCE",
    );
    let http_events_email = setting(
        boot,
        PLATFORM,
        "http_events_service_account_email",
        "GOOGLE_CHAT_HTTP_EVENTS_SERVICE_ACCOUNT_EMAIL",
    );
    let http_events_subscription = setting(
        boot,
        PLATFORM,
        "http_events_subscription",
        "GOOGLE_CHAT_HTTP_EVENTS_SUBSCRIPTION",
    );

    let any_configured = access_token.is_some()
        || sa_setting.is_some()
        || project_id.is_some()
        || subscription_name.is_some()
        || http_events_url.is_some()
        || http_events_audience.is_some()
        || http_events_email.is_some();
    if !any_configured {
        return match enabled(boot, PLATFORM) {
            Some(true) => Err(ERR_NOT_CONFIGURED),
            _ => Ok(None),
        };
    }

    if let Some(sub_raw) = subscription_name.as_deref()
        && http_events_url.is_none()
    {
        let (resolved_project, normalized_sub) =
            pull::validate_subscription(sub_raw, project_id.as_deref())
                .map_err(|_| ERR_SUBSCRIPTION)?;
        let sa_value = sa_setting.as_deref().ok_or(ERR_PULL_CREDENTIALS)?;
        let http = match injected_http {
            Some(http) => http,
            None => transport()?,
        };
        let tokens = Arc::new(
            ServiceAccountTokens::from_setting(sa_value, Arc::clone(&http))
                .map_err(|_| ERR_CREDENTIALS)?,
        );
        let config = GoogleChatConfig {
            api_base,
            access_token,
            project_id: Some(resolved_project.clone()),
            subscription_name: Some(normalized_sub.clone()),
            http_events_url: None,
            http_events_audience: None,
            http_events_service_account_email: None,
        };
        let pull_handle = pull::PullHandle::new();
        let pull_state = pull_handle.state();
        let adapter = Arc::new(
            GoogleChatAdapter::new(Arc::clone(&http), config)
                .with_tokens(Arc::clone(&tokens))
                .with_pull(Arc::clone(&pull_state)),
        );
        let pull_config = pull::PullConfig::new(normalized_sub, tokens);
        let worker = Arc::new(WorkerAdapter::new(Arc::clone(&adapter), move |_inner| {
            Box::pin(async move {
                pull::run_pull_loop(pull_config, http, pull_state).await;
            })
        }));

        let allowed_users = allowlist(boot);
        let allow_all_users = allow_all(boot)?;
        let has_allowlist = !allowed_users.is_empty()
            || allow_all_users
            || boot
                .secrets
                .get("GATEWAY_ALLOWED_USERS")
                .is_some_and(|v| !v.trim().is_empty());
        let dm = dm_rule(boot.config, PLATFORM, has_allowlist)?;

        return Ok(Some(Binding {
            adapter: worker as Arc<dyn PlatformAdapter>,
            account: resolved_project,
            webhook: None,
            admission: PlatformAdmission {
                allowed_users,
                allowed_chats: HashSet::new(),
                allow_all_users,
            },
            home: None,
            require_mention: false,
            group_users: HashSet::new(),
            dm,
            reply: ReplyMode::First,
        }));
    }

    let config = GoogleChatConfig {
        api_base,
        access_token: access_token.clone(),
        project_id: project_id.clone(),
        subscription_name,
        http_events_url,
        http_events_audience,
        http_events_service_account_email: http_events_email.clone(),
    };
    let audience = config.http_events_audience().ok_or(ERR_NOT_CONFIGURED)?;
    let expected_emails: Vec<String> = http_events_email
        .as_deref()
        .unwrap_or("")
        .split(',')
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    if expected_emails.is_empty() {
        return Err(ERR_NOT_CONFIGURED);
    }
    if access_token.is_none() && sa_setting.is_none() {
        return Err(ERR_NOT_CONFIGURED);
    }

    let http = match injected_http {
        Some(http) => http,
        None => transport()?,
    };
    let mut adapter = GoogleChatAdapter::new(Arc::clone(&http), config);
    if access_token.is_none()
        && let Some(sa_value) = sa_setting.as_deref()
    {
        let tokens = ServiceAccountTokens::from_setting(sa_value, Arc::clone(&http))
            .map_err(|_| ERR_CREDENTIALS)?;
        adapter = adapter.with_tokens(Arc::new(tokens));
    }
    let adapter = Arc::new(adapter);

    let allowed_users = allowlist(boot);
    let allow_all_users = allow_all(boot)?;
    let has_allowlist = !allowed_users.is_empty()
        || allow_all_users
        || boot
            .secrets
            .get("GATEWAY_ALLOWED_USERS")
            .is_some_and(|v| !v.trim().is_empty());
    let dm = dm_rule(boot.config, PLATFORM, has_allowlist)?;

    let account = project_id
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| audience.trim_end_matches('/').to_owned());
    let state = HookState {
        adapter: Arc::clone(&adapter),
        verifier: Arc::new(GoogleIdTokens::new(http)),
        audience,
        expected_emails,
        http_events_subscription,
    };
    let path = hook_path(boot, PLATFORM)?;
    let router = Router::new()
        .route(&path, post(handle_event))
        .with_state(state);
    let webhook = guard_routes(router, DEFAULT_BODY_LIMIT);

    Ok(Some(Binding {
        adapter: adapter as Arc<dyn PlatformAdapter>,
        account,
        webhook: Some(webhook),
        admission: PlatformAdmission {
            allowed_users,
            allowed_chats: HashSet::new(),
            allow_all_users,
        },
        home: None,
        require_mention: false,
        group_users: HashSet::new(),
        dm,
        reply: ReplyMode::First,
    }))
}

fn error_json(status: StatusCode, code: &'static str) -> Response {
    (status, Json(json!({ "ok": false, "code": code }))).into_response()
}

async fn handle_event(State(state): State<HookState>, headers: HeaderMap, body: Bytes) -> Response {
    let auth_header = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let token = match auth_header.strip_prefix("Bearer ") {
        Some(rest) => rest.trim(),
        None => "",
    };
    if token.is_empty() {
        return error_json(StatusCode::UNAUTHORIZED, "missing_google_bearer");
    }
    let email = match state.verifier.email(token, &state.audience).await {
        Ok(email) => email,
        Err(_) => return error_json(StatusCode::UNAUTHORIZED, "invalid_google_bearer"),
    };
    if !state
        .expected_emails
        .contains(&email.trim().to_ascii_lowercase())
    {
        return error_json(
            StatusCode::UNAUTHORIZED,
            "unexpected_google_bearer_identity",
        );
    }

    let payload: Value = match serde_json::from_slice::<Value>(&body) {
        Ok(val) if val.is_object() => val,
        _ => return error_json(StatusCode::BAD_REQUEST, "invalid_json"),
    };

    let is_pubsub_push = payload.get("subscription").is_some()
        || payload
            .get("message")
            .and_then(Value::as_object)
            .is_some_and(|m| m.get("data").is_some());
    let submitted = if is_pubsub_push {
        let Some(expected_sub) = state.http_events_subscription.as_deref() else {
            return error_json(StatusCode::FORBIDDEN, "unexpected_pubsub_subscription");
        };
        let incoming_sub = payload
            .get("subscription")
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or("");
        if incoming_sub != expected_sub {
            return error_json(StatusCode::FORBIDDEN, "unexpected_pubsub_subscription");
        }
        match parse_pubsub_push_event(&payload) {
            Ok(Some(event)) => state.adapter.submit_event(event).await,
            Ok(None) => Ok(false),
            Err(_) => return error_json(StatusCode::BAD_REQUEST, "invalid_pubsub_push"),
        }
    } else {
        state.adapter.submit_http_event(&payload).await
    };

    match submitted {
        Ok(_) => (StatusCode::OK, Json(json!({}))).into_response(),
        Err(_) => error_json(StatusCode::SERVICE_UNAVAILABLE, "intake_unavailable"),
    }
}

fn allowlist(boot: &Boot<'_>) -> HashSet<String> {
    if let Some(raw) = boot
        .secrets
        .get("GOOGLE_CHAT_ALLOWED_USERS")
        .map(str::trim)
        .filter(|v| !v.is_empty())
    {
        return parse_allowlist(raw);
    }
    match boot
        .config
        .get("platforms")
        .and_then(|p| p.get(PLATFORM))
        .and_then(|p| p.get("extra"))
        .and_then(|e| e.get("allowed_users"))
    {
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(|item| match item {
                Value::String(id) => Some(id.trim().to_owned()),
                Value::Number(id) => Some(id.to_string()),
                _ => None,
            })
            .filter(|id| !id.is_empty())
            .collect(),
        Some(Value::String(text)) => parse_allowlist(text),
        _ => HashSet::new(),
    }
}

fn allow_all(boot: &Boot<'_>) -> Result<bool, &'static str> {
    if let Some(raw) = boot
        .secrets
        .get("GOOGLE_CHAT_ALLOW_ALL_USERS")
        .map(str::trim)
        .filter(|v| !v.is_empty())
    {
        return parse_flag(raw).ok_or(ERR_ALLOW_ALL);
    }
    match boot
        .config
        .get("platforms")
        .and_then(|p| p.get(PLATFORM))
        .and_then(|p| p.get("extra"))
        .and_then(|e| e.get("allow_all_users"))
    {
        None | Some(Value::Null) => Ok(false),
        Some(Value::Bool(on)) => Ok(*on),
        Some(Value::String(raw)) => parse_flag(raw).ok_or(ERR_ALLOW_ALL),
        Some(_) => Err(ERR_ALLOW_ALL),
    }
}

fn parse_flag(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Some(true),
        "false" | "0" | "no" | "off" => Some(false),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::Arc;
    use std::time::{Duration, SystemTime, UNIX_EPOCH};

    use base64::Engine as _;
    use hermes_agent::turn_factory::{ProcessEnvSnapshot, ProfileSecrets};
    use hermes_gateway::{Kind, OutboundMessage};
    use hermes_platforms::transport::{FakeTransport, HttpResponse};
    use reqwest::StatusCode;
    use ring::signature::RsaKeyPair;
    use serde_json::{Value, json};

    use super::{ERR_PULL_CREDENTIALS, ERR_SUBSCRIPTION, build_with_transport};
    use crate::cron_ticker::ProfileInfo;
    use crate::platforms::Boot;

    const HOOK_PATH: &str = "/webhooks/google_chat/default";
    const AUDIENCE: &str = "https://hooks.example.test/google_chat";
    const EXPECTED_EMAIL: &str = "chat-events@proj-1.iam.gserviceaccount.com";
    const KID: &str = "fixture-key-1";

    /// Same throwaway 2048-bit RSA PKCS#8 test fixture used in `google_chat::auth`.
    const FIXTURE_PKCS8_B64: &[&str] = &[
        "MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQCitDY8YeYjlKyC",
        "dcJ3wu41VYoLCgCyXIMW1BC4PUUqz9WzEgOPK+bS2Bkz87Brc06ub+Usy3ubpC+I",
        "7T4t6WYYRqlZ8YHXu41q+5aA38Rb9Fknh6q/Ws1woTUqnQ7bXlgJZDqGxUsWwkyU",
        "aGMikxC1tNYnR8yHz8odTjjEAm0HsE3hLKPo0vWmH0vY/UZ+a3ufyDbtH4haAV8N",
        "juvAV5oWSU9L2MfagOWWpy8wnOvuKM7AtTQyx/8Ph3uZ5ZoBd14aZd9FJ7q+0nSG",
        "d+1XbuIxmeXKBlbuRG7oyurZfzAFnyh+dAeWueyOcGVUPeNCYRBCiBfEO9qR2xVP",
        "k2Y/PV4ZAgMBAAECggEAH5X6IHNF9PrYGZSIXe0RBvgV7ioxM+8LQNuG6ml0m8jQ",
        "vOx+leUJML3keKYyhc2TBQCyfiV7l93CH6Qk6c9Rc12GY3Bjy1B89fuk/lxSd6KC",
        "S08GWhMj5l1ZX64xU+tnDl2vkfnLp72tFbOFKVFhEVFrsKD65xOy8kj88qpg5bin",
        "wbeUKH3/8GTaaD+nNSERS4DMGR5X6gN/rnYfAgsf0uNbCMYNqvAPR5mDF8ib7aqk",
        "ZH32ZQGnogMbeQK0f9/vt8zKmFp9lIDYneOwCYnJy8X1UYSitgxrjYV6olzPs9sA",
        "saK7hs2Mv14KO1Cer0kzDfvWwcpbJaFb+bvlvodaPQKBgQDlXLUq+OFIfk662qyZ",
        "PNvmI5aASGzLp4sHrMinemib+7ef9eH00QfmV+0eZmJXhC7s2UmPINTLw8W99Ftt",
        "S+6cUOfqS2FehFbGVJVKyKJjTY+us1fhqVuEhRqS7NjdorbIE1NtSwb4ytcMTLYL",
        "ALcmKeeb6pPxYQiPnIuDB45x3QKBgQC1macgpJsw2PFflAHh0pxbh2j4S9fV2MUs",
        "VYP2TzJjEWAAaZsfQdaY/BQpFKTWNzAshYmjWbEmIhXjkruRSh9LK+aXK/In6a/e",
        "Nb4TaMxHFS5v3JjK8UrlFq2t5DMlObhUp5qTWmQj+1HN08QmEWegqMn/4SOIgeqp",
        "K+r9FH+/bQKBgQDVKlViK87M3j7zoHqbLJm/CUI91ZHvsLYhGu+d38FLfyWI8C/h",
        "pUgvR3akM0mgxsQJ8mRQNpYvDrNAONOj/9cyxmrUMNy8yEgRqdjamR97JUGtfxbl",
        "Ls5UmpQ5CxD+49P2nSeDQyCmp3Y4Ay+JiE+vk3CjUt/OjX00Y6yxyZsUrQKBgHz+",
        "vrdMNXmAyVrlMAp0gaTKZmkJIw2RP94NGmCOEHt5+R8vkVMJaSEx2NqR2AeOQv1S",
        "CPPDh5hcu75BQBN39mQyWmxRFkN8qM2FJkiLyJdgr+7U4uJFBSz72B2pxb5opUS3",
        "fEDSZb0SfjLzAL7HGhHOPAOAvol2CsPYc80wr+FdAoGAWCWRvkU4PoP+FjSKU5p1",
        "FMdGBt5HG6vWX3diucLgGuxf6It7r5ZosEMPKlb51xa1Yh7UZWmlvAELVZCmOfs/",
        "YAHwknRGV+I9ZYOzq9eoJAeMb4+HqqXYiXaypj8PfkQY9FEvSjXKGPdIEaTZ0FnI",
        "cFagVXxQsvhlcOkKNZrp68w=",
    ];
    const FIXTURE_N_B64URL: &[&str] = &[
        "orQ2PGHmI5SsgnXCd8LuNVWKCwoAslyDFtQQuD1FKs_VsxIDjyvm0tgZM_Owa3NOrm_lLMt7m6QviO0-",
        "LelmGEapWfGB17uNavuWgN_EW_RZJ4eqv1rNcKE1Kp0O215YCWQ6hsVLFsJMlGhjIpMQtbTWJ0fMh8_",
        "KHU44xAJtB7BN4Syj6NL1ph9L2P1Gfmt7n8g27R-IWgFfDY7rwFeaFklPS9jH2oDllqcvMJzr7ijOwLU0Msf_D4d7meWaAXdeGmXfRSe6vtJ0hnftV27iMZnlygZW7kRu6Mrq2X8wBZ8ofnQHlrnsjnBlVD3jQmEQQogXxDvakdsVT5NmPz1eGQ",
    ];

    fn b64url(bytes: &[u8]) -> String {
        base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(bytes)
    }

    fn sign_jwt(aud: &str, email: &str) -> String {
        let der = base64::engine::general_purpose::STANDARD
            .decode(FIXTURE_PKCS8_B64.concat())
            .expect("der");
        let key = RsaKeyPair::from_pkcs8(&der).expect("keypair");
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_secs();
        let header = json!({ "alg": "RS256", "kid": KID });
        let claims = json!({
            "iss": "https://accounts.google.com",
            "aud": aud,
            "email": email,
            "email_verified": true,
            "iat": now.saturating_sub(10),
            "exp": now.saturating_add(300),
        });
        let input = format!(
            "{}.{}",
            b64url(&serde_json::to_vec(&header).expect("hdr")),
            b64url(&serde_json::to_vec(&claims).expect("claims"))
        );
        let rng = ring::rand::SystemRandom::new();
        let mut sig = vec![0u8; key.public().modulus_len()];
        key.sign(
            &ring::signature::RSA_PKCS1_SHA256,
            &rng,
            input.as_bytes(),
            &mut sig,
        )
        .expect("sign");
        format!("{input}.{}", b64url(&sig))
    }

    fn jwks_body() -> Value {
        json!({
            "keys": [{
                "kty": "RSA",
                "kid": KID,
                "use": "sig",
                "alg": "RS256",
                "n": FIXTURE_N_B64URL.concat(),
                "e": "AQAB",
            }]
        })
    }

    async fn serve(router: axum::Router) -> (String, tokio::task::JoinHandle<()>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("addr");
        let task = tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        (format!("http://{addr}"), task)
    }

    fn profile(home: &Path) -> ProfileInfo {
        ProfileInfo {
            name: "default".to_owned(),
            home: home.to_path_buf(),
            root: home.to_path_buf(),
            python_root: None,
        }
    }

    #[tokio::test]
    async fn chat_callback_checks_google_identity_and_preserves_thread() {
        let fake = Arc::new(FakeTransport::with_handler(|req| {
            if req.method == "GET" {
                HttpResponse::json(200, &jwks_body())
            } else {
                HttpResponse::json(200, &json!({ "name": "spaces/s/messages/reply1" }))
            }
        }));
        let home = tempfile::tempdir().expect("tempdir");
        let prof = profile(home.path());
        let static_access: String = ["tok", "en-chat-static"].concat();
        let cfg = json!({
            "platforms": {
                "google_chat": {
                    "extra": {
                        "access_token": static_access,
                        "project_id": "proj-1",
                        "http_events_url": AUDIENCE,
                        "http_events_service_account_email": EXPECTED_EMAIL,
                    }
                }
            }
        });
        let secrets = ProfileSecrets::load(&ProcessEnvSnapshot::default(), home.path(), None);
        let binding = build_with_transport(
            &Boot {
                profile: &prof,
                config: &cfg,
                secrets: &secrets,
            },
            fake.clone(),
        )
        .expect("factory ok")
        .expect("binding present");
        assert_eq!(binding.account, "proj-1");
        let (base, server) = serve(binding.webhook.expect("webhook router")).await;
        let client = reqwest::Client::new();

        let event_body = json!({
            "type": "MESSAGE",
            "space": { "name": "spaces/s", "type": "DM" },
            "message": {
                "name": "spaces/s/messages/m",
                "sender": { "name": "users/u" },
                "text": "hi",
                "thread": { "name": "spaces/s/threads/t" }
            }
        });

        // Wrong audience -> 401.
        let bad_aud = sign_jwt("https://wrong.example.test/", EXPECTED_EMAIL);
        let resp = client
            .post(format!("{base}{HOOK_PATH}"))
            .header("authorization", format!("{} {bad_aud}", "Bearer"))
            .json(&event_body)
            .send()
            .await
            .expect("resp");
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

        // Wrong email -> 401.
        let bad_email = sign_jwt(AUDIENCE, "intruder@other.example");
        let resp = client
            .post(format!("{base}{HOOK_PATH}"))
            .header("authorization", format!("{} {bad_email}", "Bearer"))
            .json(&event_body)
            .send()
            .await
            .expect("resp");
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

        // Bad JWT -> 401.
        let resp = client
            .post(format!("{base}{HOOK_PATH}"))
            .header("authorization", format!("{} not-a-jwt", "Bearer"))
            .json(&event_body)
            .send()
            .await
            .expect("resp");
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

        assert!(
            tokio::time::timeout(Duration::from_millis(60), binding.adapter.next_event())
                .await
                .is_err(),
            "rejected callbacks must not queue any event"
        );

        // Valid JWT -> 200 {}, one Event with thread preserved.
        let good = sign_jwt(AUDIENCE, EXPECTED_EMAIL);
        let adapter = binding.adapter.clone();
        let consumer = tokio::spawn(async move {
            let ev = tokio::time::timeout(Duration::from_secs(5), adapter.next_event())
                .await
                .expect("event in time")
                .expect("one event");
            adapter.settled(&ev.event_id, true).await;
            ev
        });
        let resp = client
            .post(format!("{base}{HOOK_PATH}"))
            .header("authorization", format!("{} {good}", "Bearer"))
            .json(&event_body)
            .send()
            .await
            .expect("resp");
        assert_eq!(resp.status(), StatusCode::OK);
        let event = consumer.await.expect("join");
        assert_eq!(event.route.kind, Kind::Dm);
        assert_eq!(event.route.chat, "spaces/s");
        assert_eq!(event.route.thread.as_deref(), Some("spaces/s/threads/t"));
        assert_eq!(event.event_id, "spaces/s/messages/m");

        // Outbound send_to preserves thread name and reply fallback option.
        binding
            .adapter
            .send_to(
                &event.route,
                &OutboundMessage {
                    chat_id: "spaces/s".to_owned(),
                    text: "ok".to_owned(),
                    reply_to: Some("spaces/s/messages/m".to_owned()),
                },
            )
            .await
            .expect("send_to ok");
        let posts: Vec<_> = fake
            .requests()
            .into_iter()
            .filter(|r| r.method == "POST")
            .collect();
        assert_eq!(posts.len(), 1);
        assert_eq!(
            posts[0].url,
            "https://chat.googleapis.com/v1/spaces/s/messages?messageReplyOption=REPLY_MESSAGE_FALLBACK_TO_NEW_THREAD"
        );
        assert_eq!(
            posts[0].body_json().expect("json"),
            json!({
                "text": "ok",
                "thread": { "name": "spaces/s/threads/t" }
            })
        );
        server.abort();
    }

    fn fixture_sa_json() -> String {
        let b64 = FIXTURE_PKCS8_B64.concat();
        let mut pem = String::from("-----BEGIN PRIVATE KEY-----\n");
        let mut i = 0;
        while i < b64.len() {
            let end = (i + 64).min(b64.len());
            pem.push_str(&b64[i..end]);
            pem.push('\n');
            i = end;
        }
        pem.push_str("-----END PRIVATE KEY-----\n");
        json!({
            "type": "service_account",
            "project_id": "proj-1",
            "private_key_id": KID,
            "private_key": pem,
            "client_email": EXPECTED_EMAIL,
            "client_id": "1234567890",
            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": "https://oauth2.googleapis.com/token",
        })
        .to_string()
    }

    #[tokio::test]
    async fn pull_mode_validates_subscription_and_requires_sa_credentials() {
        let issued: String = ["tok", "en-pull-oauth"].concat();
        let issued_handler = issued.clone();
        let fake = Arc::new(FakeTransport::with_handler(move |req| {
            if req.url == "https://oauth2.googleapis.com/token" {
                HttpResponse::json(
                    200,
                    &json!({
                        "access_token": issued_handler,
                        "token_type": "Bearer",
                        "expires_in": 3600,
                    }),
                )
            } else {
                HttpResponse::json(200, &json!({ "receivedMessages": [] }))
            }
        }));
        let home = tempfile::tempdir().expect("tempdir");
        let prof = profile(home.path());
        let secrets = ProfileSecrets::load(&ProcessEnvSnapshot::default(), home.path(), None);

        // Invalid subscription format refused.
        let bad_sub_cfg = json!({
            "platforms": {
                "google_chat": {
                    "extra": {
                        "subscription_name": "projects/../subscriptions/bad",
                        "service_account_json": fixture_sa_json(),
                    }
                }
            }
        });
        assert_eq!(
            build_with_transport(
                &Boot {
                    profile: &prof,
                    config: &bad_sub_cfg,
                    secrets: &secrets,
                },
                fake.clone(),
            )
            .err(),
            Some(ERR_SUBSCRIPTION)
        );

        // Project mismatch refused.
        let mismatch_cfg = json!({
            "platforms": {
                "google_chat": {
                    "extra": {
                        "project_id": "other-proj",
                        "subscription_name": "projects/proj-1/subscriptions/sub-1",
                        "service_account_json": fixture_sa_json(),
                    }
                }
            }
        });
        assert_eq!(
            build_with_transport(
                &Boot {
                    profile: &prof,
                    config: &mismatch_cfg,
                    secrets: &secrets,
                },
                fake.clone(),
            )
            .err(),
            Some(ERR_SUBSCRIPTION)
        );

        // Static access_token alone does not satisfy pull mode OAuth requirement.
        let static_only: String = ["tok", "en-static-only"].concat();
        let no_sa_cfg = json!({
            "platforms": {
                "google_chat": {
                    "extra": {
                        "subscription_name": "projects/proj-1/subscriptions/sub-1",
                        "access_token": static_only,
                    }
                }
            }
        });
        assert_eq!(
            build_with_transport(
                &Boot {
                    profile: &prof,
                    config: &no_sa_cfg,
                    secrets: &secrets,
                },
                fake.clone(),
            )
            .err(),
            Some(ERR_PULL_CREDENTIALS)
        );

        // Valid subscription + service account builds a worker binding without webhook.
        let ok_cfg = json!({
            "platforms": {
                "google_chat": {
                    "extra": {
                        "subscription_name": "projects/proj-1/subscriptions/sub-1",
                        "service_account_json": fixture_sa_json(),
                    }
                }
            }
        });
        let binding = build_with_transport(
            &Boot {
                profile: &prof,
                config: &ok_cfg,
                secrets: &secrets,
            },
            fake.clone(),
        )
        .expect("pull factory ok")
        .expect("pull binding present");
        assert!(binding.webhook.is_none());
        assert_eq!(binding.account, "proj-1");

        binding.adapter.start().await.expect("worker starts");
        tokio::time::sleep(Duration::from_millis(50)).await;
        binding.adapter.quiesce().await.expect("quiesce ok");
        assert!(
            tokio::time::timeout(Duration::from_secs(2), binding.adapter.next_event())
                .await
                .expect("next_event finishes after quiesce")
                .is_none()
        );
        binding.adapter.shutdown().await;
    }
}
