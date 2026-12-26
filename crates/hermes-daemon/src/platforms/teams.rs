//! Microsoft Teams platform factory (Bot Framework webhook + REST replies).
//!
//! **Inputs.** Only the profile's `config.yaml` (`platforms.teams`) and its
//! isolated secrets are read — never the process environment or another
//! profile.
//!
//! **Precedence.** Scoped secrets win over `platforms.teams.extra.<key>` via
//! [`setting`].
//!
//! **Required keys.** `client_id` / `TEAMS_CLIENT_ID`, `client_secret` /
//! `TEAMS_CLIENT_SECRET`, and `tenant_id` / `TEAMS_TENANT_ID` (charset-checked
//! before token URL use). Optional: `service_url` / `TEAMS_SERVICE_URL`
//! (defaults to [`DEFAULT_SERVICE_URL`]), `require_mention` /
//! `TEAMS_REQUIRE_MENTION` (defaults to `false`), `allowed_users` /
//! `TEAMS_ALLOWED_USERS`, and `allow_all_users` / `TEAMS_ALLOW_ALL_USERS`.
//!
//! **Enablement.** Explicit `enabled: false` wins and omits the platform.
//! Absent `enabled` enables the platform when all three required keys are
//! present; `enabled: true` or partial configuration without all three
//! returns a fixed diagnostic that never echoes a configured value.
//!
//! **Webhook route.** Mounted at `/webhooks/teams/{profile}` behind
//! [`guard_routes`] with [`DEFAULT_BODY_LIMIT`]:
//! - `POST` verifies the commercial Bot Framework `Authorization: Bearer` JWT
//!   via [`BotFrameworkTokens`] (401 on failure), parses JSON (400 on
//!   malformed), validates `channelId`, tenant, recipient, and signed
//!   `serviceurl` vs Activity `serviceUrl` (403 on mismatch), accepts
//!   lifecycle activities as 200 empty, and submits user message activities
//!   through the adapter's acknowledged [`WebhookIntake`] (200 empty, 503 if
//!   unavailable).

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
use hermes_platforms::teams::{
    ActivitySubmitError, BotFrameworkTokens, DEFAULT_SERVICE_URL, PLATFORM, TeamsAdapter,
    TeamsConfig, is_valid_tenant_id, validate_activity_and_service_url, validate_service_url,
};
use hermes_platforms::transport::HttpTransport;
use serde_json::{Value, json};

use super::other::{DEFAULT_BODY_LIMIT, enabled, guard_routes, hook_path, setting, transport};
use super::{Binding, Boot, ReplyMode, dm_rule};

/// The profile name is not a valid literal segment.
pub const ERR_PROFILE: &str = "teams: profile name is invalid";
/// Enabled (or partially configured) without all three required settings.
pub const ERR_NOT_CONFIGURED: &str = "teams: configure client_id, client_secret, and tenant_id";
/// `tenant_id` / `TEAMS_TENANT_ID` contains characters outside the allowed set.
pub const ERR_TENANT_ID: &str = "teams: tenant_id contains invalid characters";
/// `service_url` / `TEAMS_SERVICE_URL` is not an allowed Bot Framework HTTPS URL.
pub const ERR_SERVICE_URL: &str = "teams: service_url is not on the Bot Framework allowlist";
/// `allow_all_users` / `TEAMS_ALLOW_ALL_USERS` is not a boolean.
pub const ERR_ALLOW_ALL: &str =
    "teams: allow_all_users or TEAMS_ALLOW_ALL_USERS must be true or false";
/// `require_mention` / `TEAMS_REQUIRE_MENTION` is not a boolean.
pub const ERR_REQUIRE_MENTION: &str =
    "teams: require_mention or TEAMS_REQUIRE_MENTION must be true or false";

#[derive(Clone)]
struct HookState {
    adapter: Arc<TeamsAdapter>,
    verifier: Arc<BotFrameworkTokens>,
    client_id: String,
    tenant_id: String,
}

/// The registered [`super::Factory`]: build the Teams adapter and its
/// verified POST webhook router on the same `Arc`.
pub fn build(boot: &Boot<'_>) -> Result<Option<Binding>, &'static str> {
    build_inner(boot, None)
}

#[cfg(test)]
fn build_with_transport(
    boot: &Boot<'_>,
    http: Arc<dyn HttpTransport>,
) -> Result<Option<Binding>, &'static str> {
    build_inner(boot, Some(http))
}

fn build_inner(
    boot: &Boot<'_>,
    injected_http: Option<Arc<dyn HttpTransport>>,
) -> Result<Option<Binding>, &'static str> {
    if hermes_home::validate_profile_name(boot.profile.name.as_str()).is_err() {
        return Err(ERR_PROFILE);
    }
    if enabled(boot, PLATFORM) == Some(false) {
        return Ok(None);
    }

    let client_id = setting(boot, PLATFORM, "client_id", "TEAMS_CLIENT_ID");
    let client_secret = setting(boot, PLATFORM, "client_secret", "TEAMS_CLIENT_SECRET");
    let tenant_id = setting(boot, PLATFORM, "tenant_id", "TEAMS_TENANT_ID");

    let required = [
        client_id.is_some(),
        client_secret.is_some(),
        tenant_id.is_some(),
    ];
    let present_count = required.iter().filter(|on| **on).count();
    if present_count < required.len() {
        return match enabled(boot, PLATFORM) {
            Some(true) => Err(ERR_NOT_CONFIGURED),
            _ if present_count > 0 => Err(ERR_NOT_CONFIGURED),
            _ => Ok(None),
        };
    }

    let client_id = client_id.ok_or(ERR_NOT_CONFIGURED)?;
    let client_secret = client_secret.ok_or(ERR_NOT_CONFIGURED)?;
    let tenant_id = tenant_id.ok_or(ERR_NOT_CONFIGURED)?;
    if !is_valid_tenant_id(&tenant_id) {
        return Err(ERR_TENANT_ID);
    }

    let service_url_raw = setting(boot, PLATFORM, "service_url", "TEAMS_SERVICE_URL")
        .unwrap_or_else(|| DEFAULT_SERVICE_URL.to_owned());
    let service_url = validate_service_url(&service_url_raw).ok_or(ERR_SERVICE_URL)?;

    let require_mention = bool_setting(
        boot,
        "require_mention",
        "TEAMS_REQUIRE_MENTION",
        ERR_REQUIRE_MENTION,
    )?;
    let allowed_users = allowlist(boot, "allowed_users", "TEAMS_ALLOWED_USERS");
    let allow_all_users = bool_setting(
        boot,
        "allow_all_users",
        "TEAMS_ALLOW_ALL_USERS",
        ERR_ALLOW_ALL,
    )?;
    let has_allowlist = !allowed_users.is_empty()
        || allow_all_users
        || boot
            .secrets
            .get("GATEWAY_ALLOWED_USERS")
            .is_some_and(|v| !v.trim().is_empty());
    let dm = dm_rule(boot.config, PLATFORM, has_allowlist)?;

    let http = match injected_http {
        Some(http) => http,
        None => transport()?,
    };
    let config = TeamsConfig {
        client_id: Some(client_id.clone()),
        client_secret: Some(client_secret),
        tenant_id: Some(tenant_id.clone()),
        service_url: Some(service_url),
    };
    let adapter = Arc::new(
        TeamsAdapter::new(Arc::clone(&http), config).with_require_mention(require_mention),
    );
    let state = HookState {
        adapter: Arc::clone(&adapter),
        verifier: Arc::new(BotFrameworkTokens::new(http)),
        client_id: client_id.clone(),
        tenant_id: tenant_id.clone(),
    };
    let path = hook_path(boot, PLATFORM)?;
    let router = Router::new()
        .route(&path, post(handle_activity))
        .with_state(state);
    let webhook = guard_routes(router, DEFAULT_BODY_LIMIT);

    Ok(Some(Binding {
        adapter: adapter as Arc<dyn PlatformAdapter>,
        account: format!("{tenant_id}:{client_id}"),
        webhook: Some(webhook),
        admission: PlatformAdmission {
            allowed_users,
            allowed_chats: HashSet::new(),
            allow_all_users,
        },
        home: None,
        require_mention,
        group_users: HashSet::new(),
        dm,
        reply: ReplyMode::First,
    }))
}

fn error_json(status: StatusCode, code: &'static str) -> Response {
    (status, Json(json!({ "ok": false, "code": code }))).into_response()
}

fn bearer_token(headers: &HeaderMap) -> Option<&str> {
    let raw = headers.get("authorization")?.to_str().ok()?;
    let (scheme, token) = raw.split_once(' ')?;
    if !scheme.eq_ignore_ascii_case("bearer") {
        return None;
    }
    let trimmed = token.trim();
    (!trimmed.is_empty()).then_some(trimmed)
}

async fn handle_activity(
    State(state): State<HookState>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let Some(token) = bearer_token(&headers) else {
        return error_json(StatusCode::UNAUTHORIZED, "missing_bearer");
    };
    let claims = match state.verifier.verify(token, &state.client_id).await {
        Ok(claims) => claims,
        Err(_) => return error_json(StatusCode::UNAUTHORIZED, "invalid_bearer"),
    };
    let activity = match serde_json::from_slice::<Value>(&body) {
        Ok(val) if val.is_object() => val,
        _ => return error_json(StatusCode::BAD_REQUEST, "invalid_json"),
    };
    let service_url = match validate_activity_and_service_url(
        &claims,
        &activity,
        &state.client_id,
        &state.tenant_id,
    ) {
        Ok(url) => url,
        Err(_) => return error_json(StatusCode::FORBIDDEN, "activity_binding_mismatch"),
    };
    match state
        .adapter
        .submit_activity(&activity, Some(&service_url))
        .await
    {
        Ok(_) => StatusCode::OK.into_response(),
        Err(ActivitySubmitError::Malformed) => {
            error_json(StatusCode::BAD_REQUEST, "invalid_activity")
        }
        Err(ActivitySubmitError::Unavailable(_)) => {
            error_json(StatusCode::SERVICE_UNAVAILABLE, "intake_unavailable")
        }
    }
}

fn allowlist(boot: &Boot<'_>, key: &str, env: &str) -> HashSet<String> {
    if let Some(raw) = boot
        .secrets
        .get(env)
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
        .and_then(|e| e.get(key))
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

fn bool_setting(
    boot: &Boot<'_>,
    key: &str,
    env: &str,
    err: &'static str,
) -> Result<bool, &'static str> {
    if let Some(raw) = boot
        .secrets
        .get(env)
        .map(str::trim)
        .filter(|v| !v.is_empty())
    {
        return parse_flag(raw).ok_or(err);
    }
    match boot
        .config
        .get("platforms")
        .and_then(|p| p.get(PLATFORM))
        .and_then(|p| p.get("extra"))
        .and_then(|e| e.get(key))
    {
        None | Some(Value::Null) => Ok(false),
        Some(Value::Bool(on)) => Ok(*on),
        Some(Value::String(raw)) => parse_flag(raw).ok_or(err),
        Some(_) => Err(err),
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
    use hermes_platforms::teams::{
        BF_ISSUER, BF_JWKS_URL, BF_OIDC_CONFIG_URL, DEFAULT_SERVICE_URL,
    };
    use hermes_platforms::transport::{FakeTransport, HttpResponse};
    use reqwest::StatusCode;
    use ring::signature::RsaKeyPair;
    use serde_json::{Value, json};

    use super::{ERR_TENANT_ID, build, build_with_transport};
    use crate::cron_ticker::ProfileInfo;
    use crate::platforms::Boot;

    const HOOK_PATH: &str = "/webhooks/teams/default";
    const APP_ID: &str = "app1";
    const TENANT_ID: &str = "tenant1";
    const CLIENT_SECRET: &str = "teams-fixture-secret";
    const KID: &str = "bf-fixture-key-1";
    const INBOUND_SERVICE_URL: &str = "https://smba.trafficmanager.net/emea/";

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

    fn sign_jwt(iss: &str, aud: &str, service_url: &str, tid: Option<&str>) -> String {
        let der = base64::engine::general_purpose::STANDARD
            .decode(FIXTURE_PKCS8_B64.concat())
            .expect("der");
        let key = RsaKeyPair::from_pkcs8(&der).expect("keypair");
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_secs();
        let header = json!({ "alg": "RS256", "kid": KID });
        let mut claims = json!({
            "iss": iss,
            "aud": aud,
            "serviceurl": service_url,
            "iat": now.saturating_sub(10),
            "exp": now.saturating_add(300),
        });
        if let Some(tid) = tid {
            claims["tid"] = json!(tid);
        }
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

    fn discovery_body() -> Value {
        json!({
            "issuer": BF_ISSUER,
            "jwks_uri": BF_JWKS_URL,
        })
    }

    fn jwks_body(endorsements: &[&str]) -> Value {
        json!({
            "keys": [{
                "kty": "RSA",
                "kid": KID,
                "use": "sig",
                "alg": "RS256",
                "n": FIXTURE_N_B64URL.concat(),
                "e": "AQAB",
                "endorsements": endorsements,
            }]
        })
    }

    fn auth_header(jwt: &str) -> String {
        format!("{} {jwt}", "Bearer")
    }

    fn fake_transport(endorsements: Vec<String>) -> Arc<FakeTransport> {
        let issued_access: String = ["tok", "-teams-out"].concat();
        Arc::new(FakeTransport::with_handler(move |req| {
            if req.method == "GET" && req.url == BF_OIDC_CONFIG_URL {
                HttpResponse::json(200, &discovery_body())
            } else if req.method == "GET" && req.url == BF_JWKS_URL {
                let refs: Vec<&str> = endorsements.iter().map(String::as_str).collect();
                HttpResponse::json(200, &jwks_body(&refs))
            } else if req.method == "POST" && req.url.contains("login.microsoftonline.com") {
                HttpResponse::json(
                    200,
                    &json!({ "access_token": issued_access, "expires_in": 3600 }),
                )
            } else {
                HttpResponse::json(200, &json!({ "id": "reply-1" }))
            }
        }))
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

    fn base_config(require_mention: bool) -> Value {
        json!({
            "platforms": {
                "teams": {
                    "extra": {
                        "client_id": APP_ID,
                        "client_secret": CLIENT_SECRET,
                        "tenant_id": TENANT_ID,
                        "service_url": DEFAULT_SERVICE_URL,
                        "require_mention": require_mention,
                    }
                }
            }
        })
    }

    fn dm_activity(
        id: &str,
        conv_tenant: &str,
        channel_tenant: Option<&str>,
        recipient: &str,
        service_url: &str,
        channel_id: &str,
    ) -> Value {
        let mut activity = json!({
            "type": "message",
            "id": id,
            "channelId": channel_id,
            "serviceUrl": service_url,
            "from": { "id": "29:user-raw", "aadObjectId": "aad-u1", "name": "Alice" },
            "recipient": { "id": recipient },
            "conversation": {
                "id": "c",
                "conversationType": "personal",
                "tenantId": conv_tenant,
            },
            "text": "hello teams",
        });
        if let Some(tid) = channel_tenant {
            activity["channelData"] = json!({ "tenant": { "id": tid } });
        }
        activity
    }

    #[tokio::test]
    async fn teams_activity_binds_token_tenant_and_service() {
        let fake = fake_transport(vec!["msteams".to_owned()]);
        let home = tempfile::tempdir().expect("tempdir");
        let prof = profile(home.path());
        let cfg = base_config(false);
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
        assert_eq!(binding.account, "tenant1:app1");
        assert_eq!(binding.adapter.platform(), "teams");
        let (base, server) = serve(binding.webhook.expect("webhook router")).await;
        let client = reqwest::Client::new();

        // Missing bearer -> 401.
        let valid_body = dm_activity(
            "act-1",
            TENANT_ID,
            Some(TENANT_ID),
            "28:app1",
            INBOUND_SERVICE_URL,
            "msteams",
        );
        let resp = client
            .post(format!("{base}{HOOK_PATH}"))
            .json(&valid_body)
            .send()
            .await
            .expect("resp");
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

        // Wrong audience -> 401.
        let bad_aud = sign_jwt(BF_ISSUER, "wrong-app", INBOUND_SERVICE_URL, None);
        let resp = client
            .post(format!("{base}{HOOK_PATH}"))
            .header("authorization", auth_header(&bad_aud))
            .json(&valid_body)
            .send()
            .await
            .expect("resp");
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

        // Wrong issuer (emulator / Azure user JWT) -> 401.
        let bad_iss = sign_jwt(
            "https://sts.windows.net/tenant1/",
            APP_ID,
            INBOUND_SERVICE_URL,
            Some(TENANT_ID),
        );
        let resp = client
            .post(format!("{base}{HOOK_PATH}"))
            .header("authorization", auth_header(&bad_iss))
            .json(&valid_body)
            .send()
            .await
            .expect("resp");
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);

        // Malformed JSON -> 400.
        let good_jwt = sign_jwt(
            BF_ISSUER,
            APP_ID,
            "https://smba.trafficmanager.net/emea",
            Some(TENANT_ID),
        );
        let resp = client
            .post(format!("{base}{HOOK_PATH}"))
            .header("authorization", auth_header(&good_jwt))
            .body("{not json")
            .send()
            .await
            .expect("resp");
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST);

        // Wrong tenant in conversation.tenantId -> 403.
        let bad_conv_tenant = dm_activity(
            "act-bad-t1",
            "other-tenant",
            Some(TENANT_ID),
            "28:app1",
            INBOUND_SERVICE_URL,
            "msteams",
        );
        let resp = client
            .post(format!("{base}{HOOK_PATH}"))
            .header("authorization", auth_header(&good_jwt))
            .json(&bad_conv_tenant)
            .send()
            .await
            .expect("resp");
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);

        // Disagreement in channelData.tenant.id -> 403.
        let bad_chan_tenant = dm_activity(
            "act-bad-t2",
            TENANT_ID,
            Some("other-tenant"),
            "28:app1",
            INBOUND_SERVICE_URL,
            "msteams",
        );
        let resp = client
            .post(format!("{base}{HOOK_PATH}"))
            .header("authorization", auth_header(&good_jwt))
            .json(&bad_chan_tenant)
            .send()
            .await
            .expect("resp");
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);

        // Wrong recipient -> 403.
        let bad_recipient = dm_activity(
            "act-bad-r",
            TENANT_ID,
            Some(TENANT_ID),
            "28:other-app",
            INBOUND_SERVICE_URL,
            "msteams",
        );
        let resp = client
            .post(format!("{base}{HOOK_PATH}"))
            .header("authorization", auth_header(&good_jwt))
            .json(&bad_recipient)
            .send()
            .await
            .expect("resp");
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);

        // Mismatched serviceUrl -> 403.
        let bad_service = dm_activity(
            "act-bad-s",
            TENANT_ID,
            Some(TENANT_ID),
            "28:app1",
            "https://smba.trafficmanager.net/teams/",
            "msteams",
        );
        let resp = client
            .post(format!("{base}{HOOK_PATH}"))
            .header("authorization", auth_header(&good_jwt))
            .json(&bad_service)
            .send()
            .await
            .expect("resp");
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);

        // Wrong channelId -> 403.
        let bad_channel = dm_activity(
            "act-bad-c",
            TENANT_ID,
            Some(TENANT_ID),
            "28:app1",
            INBOUND_SERVICE_URL,
            "directline",
        );
        let resp = client
            .post(format!("{base}{HOOK_PATH}"))
            .header("authorization", auth_header(&good_jwt))
            .json(&bad_channel)
            .send()
            .await
            .expect("resp");
        assert_eq!(resp.status(), StatusCode::FORBIDDEN);

        // Valid lifecycle activity -> 200 empty, zero events.
        let lifecycle = json!({
            "type": "conversationUpdate",
            "id": "life-1",
            "channelId": "msteams",
            "serviceUrl": INBOUND_SERVICE_URL,
            "recipient": { "id": "28:app1" },
            "conversation": { "id": "c", "tenantId": TENANT_ID },
        });
        let resp = client
            .post(format!("{base}{HOOK_PATH}"))
            .header("authorization", auth_header(&good_jwt))
            .json(&lifecycle)
            .send()
            .await
            .expect("resp");
        assert_eq!(resp.status(), StatusCode::OK);

        assert!(
            tokio::time::timeout(Duration::from_millis(60), binding.adapter.next_event())
                .await
                .is_err(),
            "rejected and lifecycle requests must queue zero events"
        );

        // Valid DM activity (JWT serviceurl omits trailing slash, activity has it) -> 200 and 1 Event.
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
            .header("authorization", auth_header(&good_jwt))
            .json(&valid_body)
            .send()
            .await
            .expect("resp");
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(resp.bytes().await.expect("bytes").is_empty());
        let event = consumer.await.expect("join");
        assert_eq!(event.event_id, "act-1");
        assert_eq!(event.route.kind, Kind::Dm);
        assert_eq!(event.route.chat, "c");
        assert_eq!(event.msg.user_id, "aad-u1");
        assert_eq!(event.msg.text, "hello teams");

        // Outbound send_to replies via conversation's validated serviceUrl with native replyToId.
        binding
            .adapter
            .send_to(
                &event.route,
                &OutboundMessage {
                    chat_id: "c".to_owned(),
                    text: "reply text".to_owned(),
                    reply_to: Some("act-1".to_owned()),
                },
            )
            .await
            .expect("send_to ok");
        // Proactive send uses the configured DEFAULT_SERVICE_URL, not the conversation override.
        binding
            .adapter
            .send(&OutboundMessage {
                chat_id: "c".to_owned(),
                text: "proactive text".to_owned(),
                reply_to: None,
            })
            .await
            .expect("proactive send ok");
        let activity_posts: Vec<_> = fake
            .requests()
            .into_iter()
            .filter(|r| r.method == "POST" && r.url.contains("/v3/conversations/c/activities"))
            .collect();
        assert_eq!(activity_posts.len(), 2);
        assert_eq!(
            activity_posts[0].url,
            "https://smba.trafficmanager.net/emea/v3/conversations/c/activities"
        );
        assert_eq!(
            activity_posts[0].body_json().expect("json"),
            json!({
                "type": "message",
                "text": "reply text",
                "textFormat": "markdown",
                "replyToId": "act-1",
            })
        );
        assert_eq!(
            activity_posts[1].url,
            "https://smba.trafficmanager.net/teams/v3/conversations/c/activities"
        );
        assert_eq!(
            activity_posts[1].body_json().expect("json"),
            json!({
                "type": "message",
                "text": "proactive text",
                "textFormat": "markdown",
            })
        );
        server.abort();

        // Wrong key endorsement -> 401 and zero queued events.
        let bad_endorse_fake = fake_transport(vec!["webchat".to_owned()]);
        let bad_endorse_binding = build_with_transport(
            &Boot {
                profile: &prof,
                config: &cfg,
                secrets: &secrets,
            },
            bad_endorse_fake,
        )
        .expect("factory ok")
        .expect("binding present");
        let (bad_base, bad_server) = serve(bad_endorse_binding.webhook.expect("router")).await;
        let resp = client
            .post(format!("{bad_base}{HOOK_PATH}"))
            .header("authorization", auth_header(&good_jwt))
            .json(&valid_body)
            .send()
            .await
            .expect("resp");
        assert_eq!(resp.status(), StatusCode::UNAUTHORIZED);
        assert!(
            tokio::time::timeout(
                Duration::from_millis(60),
                bad_endorse_binding.adapter.next_event()
            )
            .await
            .is_err(),
            "wrong endorsement must queue zero events"
        );
        bad_server.abort();

        // Invalid tenant_id rejected before building token URLs.
        let bad_tenant_cfg = json!({
            "platforms": {
                "teams": {
                    "extra": {
                        "client_id": APP_ID,
                        "client_secret": CLIENT_SECRET,
                        "tenant_id": "../evil",
                    }
                }
            }
        });
        let err = build(&Boot {
            profile: &prof,
            config: &bad_tenant_cfg,
            secrets: &secrets,
        })
        .err();
        assert_eq!(err, Some(ERR_TENANT_ID));
    }

    #[tokio::test]
    async fn teams_channel_kinds_and_mention_gate() {
        let fake = fake_transport(vec!["msteams".to_owned()]);
        let home = tempfile::tempdir().expect("tempdir");
        let prof = profile(home.path());
        let cfg = base_config(true);
        let secrets = ProfileSecrets::load(&ProcessEnvSnapshot::default(), home.path(), None);
        let binding = build_with_transport(
            &Boot {
                profile: &prof,
                config: &cfg,
                secrets: &secrets,
            },
            fake,
        )
        .expect("factory ok")
        .expect("binding present");
        let (base, server) = serve(binding.webhook.expect("router")).await;
        let client = reqwest::Client::new();
        let jwt = sign_jwt(BF_ISSUER, APP_ID, DEFAULT_SERVICE_URL, Some(TENANT_ID));

        // Channel message mentioning only another user -> dropped (200 empty, zero events).
        let other_mention = json!({
            "type": "message",
            "id": "m-other",
            "channelId": "msteams",
            "serviceUrl": DEFAULT_SERVICE_URL,
            "from": { "id": "u1" },
            "recipient": { "id": "28:app1" },
            "conversation": { "id": "19:chan@thread.tacv2", "conversationType": "channel", "tenantId": TENANT_ID },
            "entities": [{ "type": "mention", "mentioned": { "id": "29:someone-else" } }],
            "text": "<at>Bob</at> hi",
        });
        let resp = client
            .post(format!("{base}{HOOK_PATH}"))
            .header("authorization", auth_header(&jwt))
            .json(&other_mention)
            .send()
            .await
            .expect("resp");
        assert_eq!(resp.status(), StatusCode::OK);
        assert!(
            tokio::time::timeout(Duration::from_millis(60), binding.adapter.next_event())
                .await
                .is_err()
        );

        // Channel reply mentioning the bot -> admitted as Kind::Thread with thread = replyToId.
        let thread_msg = json!({
            "type": "message",
            "id": "m-thread",
            "replyToId": "root-42",
            "channelId": "msteams",
            "serviceUrl": DEFAULT_SERVICE_URL,
            "from": { "id": "u1" },
            "recipient": { "id": APP_ID },
            "conversation": { "id": "19:chan@thread.tacv2", "conversationType": "channel", "tenantId": TENANT_ID },
            "entities": [{ "type": "mention", "mentioned": { "id": "28:app1" } }],
            "text": "<at>Hermes</at> follow up",
        });
        let adapter = binding.adapter.clone();
        let consumer = tokio::spawn(async move {
            let ev = tokio::time::timeout(Duration::from_secs(5), adapter.next_event())
                .await
                .expect("event")
                .expect("some");
            adapter.settled(&ev.event_id, true).await;
            ev
        });
        let resp = client
            .post(format!("{base}{HOOK_PATH}"))
            .header("authorization", auth_header(&jwt))
            .json(&thread_msg)
            .send()
            .await
            .expect("resp");
        assert_eq!(resp.status(), StatusCode::OK);
        let ev = consumer.await.expect("join");
        assert_eq!(ev.route.kind, Kind::Thread);
        assert_eq!(ev.route.thread.as_deref(), Some("root-42"));
        assert_eq!(ev.msg.text, "follow up");

        // GroupChat message using <at> tag fallback when no mention entities exist -> Kind::Group.
        let group_msg = json!({
            "type": "message",
            "id": "m-group",
            "channelId": "msteams",
            "serviceUrl": DEFAULT_SERVICE_URL,
            "from": { "id": "u1" },
            "recipient": { "id": "28:app1" },
            "conversation": { "id": "19:grp@thread.v2", "conversationType": "groupChat", "tenantId": TENANT_ID },
            "text": "<at>Hermes</at> ping",
        });
        let adapter = binding.adapter.clone();
        let consumer = tokio::spawn(async move {
            let ev = tokio::time::timeout(Duration::from_secs(5), adapter.next_event())
                .await
                .expect("event")
                .expect("some");
            adapter.settled(&ev.event_id, true).await;
            ev
        });
        let resp = client
            .post(format!("{base}{HOOK_PATH}"))
            .header("authorization", auth_header(&jwt))
            .json(&group_msg)
            .send()
            .await
            .expect("resp");
        assert_eq!(resp.status(), StatusCode::OK);
        let ev = consumer.await.expect("join");
        assert_eq!(ev.route.kind, Kind::Group);
        assert_eq!(ev.msg.text, "ping");

        // Send a message (fake returns id "reply-1"), then verify replyToId == "reply-1" bypasses mention gate.
        binding
            .adapter
            .send_to(
                &ev.route,
                &OutboundMessage {
                    chat_id: "19:grp@thread.v2".to_owned(),
                    text: "pong".to_owned(),
                    reply_to: None,
                },
            )
            .await
            .expect("send_to");
        let reply_to_bot = json!({
            "type": "message",
            "id": "m-reply-bot",
            "replyToId": "reply-1",
            "channelId": "msteams",
            "serviceUrl": DEFAULT_SERVICE_URL,
            "from": { "id": "u1" },
            "recipient": { "id": "28:app1" },
            "conversation": { "id": "19:grp@thread.v2", "conversationType": "groupChat", "tenantId": TENANT_ID },
            "text": "thanks",
        });
        let adapter = binding.adapter.clone();
        let consumer = tokio::spawn(async move {
            let ev = tokio::time::timeout(Duration::from_secs(5), adapter.next_event())
                .await
                .expect("event")
                .expect("some");
            adapter.settled(&ev.event_id, true).await;
            ev
        });
        let resp = client
            .post(format!("{base}{HOOK_PATH}"))
            .header("authorization", auth_header(&jwt))
            .json(&reply_to_bot)
            .send()
            .await
            .expect("resp");
        assert_eq!(resp.status(), StatusCode::OK);
        let ev = consumer.await.expect("join");
        assert_eq!(ev.event_id, "m-reply-bot");
        assert_eq!(ev.msg.text, "thanks");

        server.abort();
    }
}
