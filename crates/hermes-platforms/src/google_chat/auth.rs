//! Google service-account token exchange and Google ID-token
//! (RS256/JWKS) verification primitives (Plan 03 P03-02).
//!
//! Secret discipline: service-account keys, assertions, access
//! tokens, and raw provider bodies never appear in errors or logs.
//! Every failure is a fixed diagnostic. No ambient ADC lookup: a
//! caller supplies inline service-account JSON or a bounded file
//! path via [`ServiceAccountTokens::from_setting`]; anything else
//! is rejected.

use base64::Engine as _;
use hermes_gateway::AdapterError;
use ring::signature::{
    RSA_PKCS1_2048_8192_SHA256, RSA_PKCS1_SHA256, RsaKeyPair, RsaPublicKeyComponents,
};
use serde_json::{Value, json};
use std::io::Read;
use std::sync::Arc;

use crate::common::{form_encode, now_unix_secs};
use crate::transport::{HttpRequest, HttpTransport};

use super::PLATFORM;

/// Fixed OAuth2 token endpoint required in service-account JSON.
pub const TOKEN_URI: &str = "https://oauth2.googleapis.com/token";
/// Fixed Google ID-token certificate (JWKS) endpoint.
pub const CERTS_URL: &str = "https://www.googleapis.com/oauth2/v3/certs";

const SCOPES: &str =
    "https://www.googleapis.com/auth/chat.bot https://www.googleapis.com/auth/pubsub";
const MAX_SA_BYTES: usize = 64 * 1024;
const MAX_TOKEN_BYTES: usize = 16 * 1024;
const TOKEN_LIFETIME_SECS: u64 = 3600;
const REFRESH_EARLY_SECS: u64 = 60;
const CERTS_TTL_SECS: u64 = 300;
const CLOCK_SKEW_SECS: u64 = 60;

const SA_INVALID: &str = "google_chat service account credentials invalid";
const SA_FILE_UNREADABLE: &str = "google_chat service account credentials file unreadable";
const TOKEN_EXCHANGE_FAILED: &str = "google_chat token exchange failed";
/// Fixed rejection for every ID-token verification failure.
pub const ID_TOKEN_INVALID: &str = "google_chat id token invalid";

const GOOGLE_ISSUERS: &[&str] = &["https://accounts.google.com", "accounts.google.com"];

fn now_secs() -> u64 {
    let secs = now_unix_secs();
    if secs <= 0.0 { 0 } else { secs as u64 }
}

fn b64url_encode(bytes: &[u8]) -> String {
    base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(bytes)
}

fn b64url_decode(segment: &str) -> Option<Vec<u8>> {
    base64::engine::general_purpose::URL_SAFE_NO_PAD
        .decode(segment)
        .ok()
}

fn exchange_error() -> AdapterError {
    AdapterError::Platform {
        platform: PLATFORM.to_owned(),
        message: TOKEN_EXCHANGE_FAILED.to_owned(),
    }
}

/// Decode the body of a PKCS#8 PEM (`BEGIN PRIVATE KEY`) block to DER.
fn pem_private_key_der(pem: &str) -> Option<Vec<u8>> {
    let begin = pem.find("-----BEGIN PRIVATE KEY-----")?;
    let rest = &pem[begin + "-----BEGIN PRIVATE KEY-----".len()..];
    let end = rest.find("-----END PRIVATE KEY-----")?;
    // Tolerate literal `\n`/`\r\n` escapes surviving JSON decoding.
    let unescaped = rest[..end]
        .replace("\\r\\n", "")
        .replace("\\n", "")
        .replace("\\r", "");
    let body: String = unescaped.chars().filter(|c| !c.is_whitespace()).collect();
    base64::engine::general_purpose::STANDARD.decode(body).ok()
}

/// Read a service-account file bounded to [`MAX_SA_BYTES`].
fn read_service_account_file(path: &str) -> Result<String, &'static str> {
    let mut file = std::fs::File::open(path).map_err(|_| SA_FILE_UNREADABLE)?;
    let mut bytes = Vec::new();
    file.by_ref()
        .take((MAX_SA_BYTES + 1) as u64)
        .read_to_end(&mut bytes)
        .map_err(|_| SA_FILE_UNREADABLE)?;
    if bytes.len() > MAX_SA_BYTES {
        return Err(SA_INVALID);
    }
    let text = String::from_utf8(bytes).map_err(|_| SA_INVALID)?;
    Ok(text.strip_prefix('\u{feff}').unwrap_or(&text).to_owned())
}

struct CachedToken {
    token: String,
    /// Epoch seconds at which the token is refreshed (60 s early).
    refresh_at: u64,
}

/// Service-account OAuth2 access tokens via the JWT-bearer grant:
/// signs an RS256 assertion with the service-account key and POSTs
/// it to the fixed token endpoint, caching the result per instance
/// behind a Tokio mutex so concurrent refreshes coalesce to one
/// in-flight request.
pub struct ServiceAccountTokens {
    key: RsaKeyPair,
    client_email: String,
    kid: Option<String>,
    http: Arc<dyn HttpTransport>,
    cache: tokio::sync::Mutex<Option<CachedToken>>,
}

impl ServiceAccountTokens {
    /// Parse `value` as inline service-account JSON (leading `{`
    /// after an optional BOM) or as a path to a bounded 64 KiB
    /// service-account file. Requires `type=service_account`, a
    /// nonblank `client_email`, a PKCS#8 `private_key`, and
    /// `token_uri` exactly [`TOKEN_URI`]; an optional
    /// `private_key_id` becomes the assertion `kid`. No ambient
    /// ADC lookup is ever attempted. Errors are fixed strings and
    /// never echo credential material.
    pub fn from_setting(value: &str, http: Arc<dyn HttpTransport>) -> Result<Self, &'static str> {
        let value = value.strip_prefix('\u{feff}').unwrap_or(value);
        let text = if value.trim_start().starts_with('{') {
            value.to_owned()
        } else {
            read_service_account_file(value.trim())?
        };
        let info: Value = serde_json::from_str(&text).map_err(|_| SA_INVALID)?;
        let obj = info.as_object().ok_or(SA_INVALID)?;
        if obj.get("type").and_then(Value::as_str) != Some("service_account") {
            return Err(SA_INVALID);
        }
        let client_email = obj
            .get("client_email")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or(SA_INVALID)?
            .to_owned();
        if obj.get("token_uri").and_then(Value::as_str) != Some(TOKEN_URI) {
            return Err(SA_INVALID);
        }
        let pem = obj
            .get("private_key")
            .and_then(Value::as_str)
            .ok_or(SA_INVALID)?;
        let der = pem_private_key_der(pem).ok_or(SA_INVALID)?;
        let key = RsaKeyPair::from_pkcs8(&der).map_err(|_| SA_INVALID)?;
        let kid = match obj.get("private_key_id") {
            None | Some(Value::Null) => None,
            Some(Value::String(raw)) => {
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    None
                } else {
                    Some(trimmed.to_owned())
                }
            }
            Some(_) => return Err(SA_INVALID),
        };
        Ok(Self {
            key,
            client_email,
            kid,
            http,
            cache: tokio::sync::Mutex::new(None),
        })
    }

    fn assertion(&self, iat: u64) -> Result<String, AdapterError> {
        let mut header = json!({"alg": "RS256", "typ": "JWT"});
        if let Some(kid) = &self.kid {
            header["kid"] = json!(kid);
        }
        let claims = json!({
            "iss": self.client_email,
            "aud": TOKEN_URI,
            "iat": iat,
            "exp": iat.saturating_add(TOKEN_LIFETIME_SECS),
            "scope": SCOPES,
        });
        let encode = |value: &Value| -> Result<String, AdapterError> {
            let bytes = serde_json::to_vec(value).map_err(|_| exchange_error())?;
            Ok(b64url_encode(&bytes))
        };
        let input = format!("{}.{}", encode(&header)?, encode(&claims)?);
        let rng = ring::rand::SystemRandom::new();
        let mut signature = vec![0u8; self.key.public().modulus_len()];
        self.key
            .sign(&RSA_PKCS1_SHA256, &rng, input.as_bytes(), &mut signature)
            .map_err(|_| exchange_error())?;
        Ok(format!("{input}.{}", b64url_encode(&signature)))
    }

    /// A currently valid access token, refreshing 60 s before the
    /// granted expiry. Concurrent callers coalesce onto one
    /// exchange request. Every failure returns the same fixed
    /// [`AdapterError`] with no provider body or credential echoed.
    pub async fn access_token(&self) -> Result<String, AdapterError> {
        let mut guard = self.cache.lock().await;
        if let Some(cached) = guard.as_ref()
            && now_secs() < cached.refresh_at
        {
            return Ok(cached.token.clone());
        }
        let assertion = self.assertion(now_secs())?;
        let body = form_encode(&[
            (
                "grant_type".to_owned(),
                "urn:ietf:params:oauth:grant-type:jwt-bearer".to_owned(),
            ),
            ("assertion".to_owned(), assertion),
        ]);
        let request = HttpRequest::new("POST", TOKEN_URI)
            .text_body("application/x-www-form-urlencoded", body);
        let resp = self
            .http
            .request(request)
            .await
            .map_err(|_| exchange_error())?;
        if !(200..300).contains(&resp.status) {
            return Err(exchange_error());
        }
        let parsed: Value = serde_json::from_slice(&resp.body).map_err(|_| exchange_error())?;
        let token = parsed
            .get("access_token")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(exchange_error)?
            .to_owned();
        if parsed.get("token_type").and_then(Value::as_str) != Some("Bearer") {
            return Err(exchange_error());
        }
        let expires_in = parsed
            .get("expires_in")
            .and_then(Value::as_u64)
            .filter(|e| *e > 0)
            .ok_or_else(exchange_error)?;
        let refresh_at = now_secs()
            .saturating_add(expires_in)
            .saturating_sub(REFRESH_EARLY_SECS);
        *guard = Some(CachedToken {
            token: token.clone(),
            refresh_at,
        });
        Ok(token)
    }
}

/// Verify a compact RS256 JWS against a JWKS value and return its
/// claims. Bounded to 16 KiB with exactly three nonempty segments;
/// header `alg` must be `RS256` with a nonempty `kid` selecting a
/// unique `kty=RSA` key (duplicate matching keys are rejected;
/// optional `use` must be `sig` and `alg` must be `RS256` when
/// present). The RSA PKCS#1 SHA-256 signature is verified with
/// ring before any claim is trusted; then issuer (exact membership
/// in `issuers`), audience (exact string), integer `exp > now`,
/// integer `iat <= now + 60`, and optional integer `nbf <= now + 60`
/// are required. Token-supplied URLs and certificates are ignored.
/// Every failure is [`ID_TOKEN_INVALID`].
pub fn verified_rs256(
    token: &str,
    jwks: &Value,
    issuers: &[&str],
    audience: &str,
    now: u64,
) -> Result<Value, &'static str> {
    if token.len() > MAX_TOKEN_BYTES {
        return Err(ID_TOKEN_INVALID);
    }
    let mut segments = token.split('.');
    let (Some(header_seg), Some(payload_seg), Some(signature_seg), None) = (
        segments.next(),
        segments.next(),
        segments.next(),
        segments.next(),
    ) else {
        return Err(ID_TOKEN_INVALID);
    };
    if header_seg.is_empty() || payload_seg.is_empty() || signature_seg.is_empty() {
        return Err(ID_TOKEN_INVALID);
    }
    let header_bytes = b64url_decode(header_seg).ok_or(ID_TOKEN_INVALID)?;
    let header: Value = serde_json::from_slice(&header_bytes).map_err(|_| ID_TOKEN_INVALID)?;
    if header.get("alg").and_then(Value::as_str) != Some("RS256") {
        return Err(ID_TOKEN_INVALID);
    }
    let kid = header
        .get("kid")
        .and_then(Value::as_str)
        .filter(|k| !k.trim().is_empty())
        .ok_or(ID_TOKEN_INVALID)?;
    let keys = jwks
        .get("keys")
        .and_then(Value::as_array)
        .ok_or(ID_TOKEN_INVALID)?;
    let mut matching = keys.iter().filter(|key| {
        key.get("kty").and_then(Value::as_str) == Some("RSA")
            && key.get("kid").and_then(Value::as_str) == Some(kid)
    });
    let key = matching.next().ok_or(ID_TOKEN_INVALID)?;
    if matching.next().is_some() {
        return Err(ID_TOKEN_INVALID);
    }
    if let Some(use_value) = key.get("use")
        && use_value.as_str() != Some("sig")
    {
        return Err(ID_TOKEN_INVALID);
    }
    if let Some(alg_value) = key.get("alg")
        && alg_value.as_str() != Some("RS256")
    {
        return Err(ID_TOKEN_INVALID);
    }
    let modulus = b64url_decode(
        key.get("n")
            .and_then(Value::as_str)
            .ok_or(ID_TOKEN_INVALID)?,
    )
    .ok_or(ID_TOKEN_INVALID)?;
    let exponent = b64url_decode(
        key.get("e")
            .and_then(Value::as_str)
            .ok_or(ID_TOKEN_INVALID)?,
    )
    .ok_or(ID_TOKEN_INVALID)?;
    let signature = b64url_decode(signature_seg).ok_or(ID_TOKEN_INVALID)?;
    let signing_input = format!("{header_seg}.{payload_seg}");
    RsaPublicKeyComponents {
        n: modulus.as_slice(),
        e: exponent.as_slice(),
    }
    .verify(
        &RSA_PKCS1_2048_8192_SHA256,
        signing_input.as_bytes(),
        &signature,
    )
    .map_err(|_| ID_TOKEN_INVALID)?;

    let payload_bytes = b64url_decode(payload_seg).ok_or(ID_TOKEN_INVALID)?;
    let claims: Value = serde_json::from_slice(&payload_bytes).map_err(|_| ID_TOKEN_INVALID)?;
    if !claims.is_object() {
        return Err(ID_TOKEN_INVALID);
    }
    let issuer = claims
        .get("iss")
        .and_then(Value::as_str)
        .ok_or(ID_TOKEN_INVALID)?;
    if !issuers.contains(&issuer) {
        return Err(ID_TOKEN_INVALID);
    }
    if claims.get("aud").and_then(Value::as_str) != Some(audience) {
        return Err(ID_TOKEN_INVALID);
    }
    let exp = claims
        .get("exp")
        .and_then(Value::as_u64)
        .ok_or(ID_TOKEN_INVALID)?;
    if exp <= now {
        return Err(ID_TOKEN_INVALID);
    }
    let iat = claims
        .get("iat")
        .and_then(Value::as_u64)
        .ok_or(ID_TOKEN_INVALID)?;
    if iat > now.saturating_add(CLOCK_SKEW_SECS) {
        return Err(ID_TOKEN_INVALID);
    }
    if let Some(nbf_value) = claims.get("nbf") {
        let nbf = nbf_value.as_u64().ok_or(ID_TOKEN_INVALID)?;
        if nbf > now.saturating_add(CLOCK_SKEW_SECS) {
            return Err(ID_TOKEN_INVALID);
        }
    }
    Ok(claims)
}

struct CachedKeys {
    jwks: Value,
    fetched_at: u64,
}

/// Google ID-token verifier: fetches signing keys from the fixed
/// certs endpoint, caches valid sets for 300 s behind a Tokio
/// mutex (coalesced refresh), and fails closed on unknown keys
/// until the next scheduled refresh. Requires a Google issuer, a
/// boolean verified email, and a nonblank email; any caller-side
/// sender allowlist is applied later by the caller.
pub struct GoogleIdTokens {
    http: Arc<dyn HttpTransport>,
    cache: tokio::sync::Mutex<Option<CachedKeys>>,
}

impl GoogleIdTokens {
    /// Verifier over the given transport (production:
    /// [`crate::transport::ReqwestTransport`]).
    pub fn new(http: Arc<dyn HttpTransport>) -> Self {
        Self {
            http,
            cache: tokio::sync::Mutex::new(None),
        }
    }

    /// Verify `token` for `audience` and return its email claim.
    pub async fn email(&self, token: &str, aud: &str) -> Result<String, &'static str> {
        let now = now_secs();
        let mut guard = self.cache.lock().await;
        let fresh = guard
            .as_ref()
            .is_some_and(|cached| now < cached.fetched_at.saturating_add(CERTS_TTL_SECS));
        if !fresh {
            let jwks = self.fetch_certs().await?;
            *guard = Some(CachedKeys {
                jwks,
                fetched_at: now_secs(),
            });
        }
        let cached = guard.as_ref().ok_or(ID_TOKEN_INVALID)?;
        let claims = verified_rs256(token, &cached.jwks, GOOGLE_ISSUERS, aud, now)?;
        if claims.get("email_verified").and_then(Value::as_bool) != Some(true) {
            return Err(ID_TOKEN_INVALID);
        }
        claims
            .get("email")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|email| !email.is_empty())
            .map(ToOwned::to_owned)
            .ok_or(ID_TOKEN_INVALID)
    }

    async fn fetch_certs(&self) -> Result<Value, &'static str> {
        let request = HttpRequest::new("GET", CERTS_URL);
        let resp = self
            .http
            .request(request)
            .await
            .map_err(|_| ID_TOKEN_INVALID)?;
        if !(200..300).contains(&resp.status) {
            return Err(ID_TOKEN_INVALID);
        }
        let parsed: Value = serde_json::from_slice(&resp.body).map_err(|_| ID_TOKEN_INVALID)?;
        let keys = parsed
            .get("keys")
            .and_then(Value::as_array)
            .ok_or(ID_TOKEN_INVALID)?;
        if keys.is_empty() {
            return Err(ID_TOKEN_INVALID);
        }
        Ok(parsed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::parse_form_urlencoded;
    use crate::transport::{FakeTransport, HttpResponse};
    use ring::signature::RsaKeyPair;
    use serde_json::{Value, json};
    use std::sync::Arc;

    /// Throwaway 2048-bit RSA PKCS#8 DER (base64) generated locally for
    /// these tests only; never a real credential. Ring 0.17 has no RSA
    /// key-generation API, so the fixture is embedded as fragments.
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
    /// Public modulus of the fixture key (base64url, unpadded), from
    /// the same throwaway key.
    const FIXTURE_N_B64URL: &[&str] = &[
        "orQ2PGHmI5SsgnXCd8LuNVWKCwoAslyDFtQQuD1FKs_VsxIDjyvm0tgZM_Owa3NOrm_lLMt7m6QviO0-",
        "LelmGEapWfGB17uNavuWgN_EW_RZJ4eqv1rNcKE1Kp0O215YCWQ6hsVLFsJMlGhjIpMQtbTWJ0fMh8_",
        "KHU44xAJtB7BN4Syj6NL1ph9L2P1Gfmt7n8g27R-IWgFfDY7rwFeaFklPS9jH2oDllqcvMJzr7ijOwLU0Msf_D4d7meWaAXdeGmXfRSe6vtJ0hnftV27iMZnlygZW7kRu6Mrq2X8wBZ8ofnQHlrnsjnBlVD3jQmEQQogXxDvakdsVT5NmPz1eGQ",
    ];

    const CLIENT_EMAIL: &str = "chat-bot@fixture-proj.iam.gserviceaccount.com";
    const KID: &str = "fixture-key-1";
    const TOKEN_URI: &str = "https://oauth2.googleapis.com/token";

    fn fixture_der() -> Vec<u8> {
        base64::engine::general_purpose::STANDARD
            .decode(FIXTURE_PKCS8_B64.concat())
            .expect("fixture base64 decodes")
    }

    fn fixture_pem() -> String {
        let b64 = FIXTURE_PKCS8_B64.concat();
        let mut out = String::from("-----BEGIN PRIVATE KEY-----\n");
        let mut i = 0;
        while i < b64.len() {
            let end = (i + 64).min(b64.len());
            out.push_str(&b64[i..end]);
            out.push('\n');
            i = end;
        }
        out.push_str("-----END PRIVATE KEY-----\n");
        out
    }

    fn fixture_keypair() -> RsaKeyPair {
        RsaKeyPair::from_pkcs8(&fixture_der()).expect("fixture keypair parses")
    }

    fn b64url(bytes: &[u8]) -> String {
        base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(bytes)
    }

    fn sign_token(header: &Value, claims: &Value) -> String {
        let key = fixture_keypair();
        let input = format!(
            "{}.{}",
            b64url(&serde_json::to_vec(header).expect("header json")),
            b64url(&serde_json::to_vec(claims).expect("claims json"))
        );
        let rng = ring::rand::SystemRandom::new();
        let mut sig = vec![0u8; key.public().modulus_len()];
        key.sign(
            &ring::signature::RSA_PKCS1_SHA256,
            &rng,
            input.as_bytes(),
            &mut sig,
        )
        .expect("fixture signing succeeds");
        format!("{input}.{}", b64url(&sig))
    }

    fn jwks_fixture(kid: &str) -> Value {
        json!({
            "keys": [{
                "kty": "RSA",
                "kid": kid,
                "use": "sig",
                "alg": "RS256",
                "n": FIXTURE_N_B64URL.concat(),
                "e": "AQAB",
            }]
        })
    }

    fn service_account_json() -> String {
        json!({
            "type": "service_account",
            "project_id": "fixture-proj",
            "private_key_id": KID,
            "private_key": fixture_pem(),
            "client_email": CLIENT_EMAIL,
            "client_id": "1234567890",
            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": TOKEN_URI,
        })
        .to_string()
    }

    fn decode_segment(segment: &str) -> Value {
        let bytes = base64::engine::general_purpose::URL_SAFE_NO_PAD
            .decode(segment)
            .expect("segment decodes");
        serde_json::from_slice(&bytes).expect("segment is JSON")
    }

    fn altered_signature(token: &str) -> String {
        let mut parts: Vec<&str> = token.split('.').collect();
        let mut sig = base64::engine::general_purpose::URL_SAFE_NO_PAD
            .decode(parts[2])
            .expect("signature decodes");
        sig[10] ^= 0x01;
        let reencoded = b64url(&sig);
        parts[2] = &reencoded;
        parts.join(".")
    }

    #[tokio::test]
    async fn assertion_and_refresh_are_profile_local() {
        let issued: String = ["tok", "en-fixture-1"].concat();
        let issued_in_handler = issued.clone();
        let fake = Arc::new(FakeTransport::with_handler(move |_req| {
            HttpResponse::json(
                200,
                &json!({
                    "access_token": issued_in_handler,
                    "token_type": "Bearer",
                    "expires_in": 3600,
                }),
            )
        }));
        let http: Arc<dyn crate::transport::HttpTransport> = fake.clone();
        let tokens = Arc::new(
            ServiceAccountTokens::from_setting(&service_account_json(), http)
                .expect("fixture service account parses"),
        );

        let (a, b) = tokio::join!(tokens.access_token(), tokens.access_token());
        assert_eq!(a.expect("first call succeeds"), issued);
        assert_eq!(b.expect("second call succeeds"), issued);
        assert_eq!(
            fake.request_count(),
            1,
            "two simultaneous calls coalesce to one exchange request"
        );

        let requests = fake.requests();
        let req = &requests[0];
        assert_eq!(req.method, "POST");
        assert_eq!(req.url, TOKEN_URI);
        let fields = parse_form_urlencoded(&req.body_text());
        let field = |key: &str| -> String {
            fields
                .iter()
                .find(|(k, _)| k == key)
                .map(|(_, v)| v.clone())
                .unwrap_or_default()
        };
        assert_eq!(
            field("grant_type"),
            "urn:ietf:params:oauth:grant-type:jwt-bearer"
        );
        let assertion = field("assertion");
        let segments: Vec<&str> = assertion.split('.').collect();
        assert_eq!(segments.len(), 3, "assertion is a compact JWS");
        let header = decode_segment(segments[0]);
        assert_eq!(header["alg"], "RS256");
        assert_eq!(header["typ"], "JWT");
        assert_eq!(header["kid"], KID);
        let claims = decode_segment(segments[1]);
        assert_eq!(claims["iss"], CLIENT_EMAIL);
        assert_eq!(claims["aud"], TOKEN_URI);
        assert_eq!(
            claims["scope"],
            "https://www.googleapis.com/auth/chat.bot https://www.googleapis.com/auth/pubsub"
        );
        let iat = claims["iat"].as_u64().expect("iat is an integer");
        let exp = claims["exp"].as_u64().expect("exp is an integer");
        assert_eq!(exp - iat, 3600);
        let now = crate::common::now_unix_secs() as u64;
        assert!(iat <= now + 60 && now <= iat + 120, "iat is fresh");
        // The assertion signature verifies against the fixture public key.
        verified_rs256(
            &assertion,
            &jwks_fixture(KID),
            &[CLIENT_EMAIL],
            TOKEN_URI,
            now,
        )
        .expect("assertion signature verifies");

        // A later call reuses the cached token: still one request.
        let c = tokens.access_token().await.expect("cached call succeeds");
        assert_eq!(c, issued);
        assert_eq!(fake.request_count(), 1);
    }

    #[tokio::test]
    async fn id_claims_require_key_issuer_audience_and_time() {
        let now: u64 = 1_700_000_000;
        let aud = "https://chat.example.test/http-events";
        let issuers: &[&str] = &["https://accounts.google.com", "accounts.google.com"];
        let header = json!({"alg": "RS256", "typ": "JWT", "kid": KID});
        let claims = json!({
            "iss": "https://accounts.google.com",
            "aud": aud,
            "exp": now + 3600,
            "iat": now,
            "email": CLIENT_EMAIL,
            "email_verified": true,
        });
        let token = sign_token(&header, &claims);
        let jwks = jwks_fixture(KID);

        let verified = verified_rs256(&token, &jwks, issuers, aud, now)
            .expect("correctly signed fixture verifies");
        assert_eq!(verified["email"], CLIENT_EMAIL);

        // Wrong audience.
        assert!(
            verified_rs256(
                &token,
                &jwks,
                issuers,
                "https://wrong.example.test/aud",
                now
            )
            .is_err()
        );
        // Expired (signature valid, exp in the past).
        let expired_claims = json!({
            "iss": "https://accounts.google.com",
            "aud": aud,
            "exp": now - 10,
            "iat": now - 3700,
            "email": CLIENT_EMAIL,
            "email_verified": true,
        });
        let expired = sign_token(&header, &expired_claims);
        assert!(verified_rs256(&expired, &jwks, issuers, aud, now).is_err());
        // Unknown kid.
        let unknown_header = json!({"alg": "RS256", "typ": "JWT", "kid": "unknown-key"});
        let unknown_kid = sign_token(&unknown_header, &claims);
        assert!(verified_rs256(&unknown_kid, &jwks, issuers, aud, now).is_err());
        // Altered bytes.
        let altered = altered_signature(&token);
        assert!(verified_rs256(&altered, &jwks, issuers, aud, now).is_err());

        // GoogleIdTokens::email over the fake certs endpoint, using
        // wall-clock claims (email() reads the real clock).
        let real_now = crate::common::now_unix_secs() as u64;
        let live_claims = json!({
            "iss": "https://accounts.google.com",
            "aud": aud,
            "exp": real_now + 3600,
            "iat": real_now,
            "email": CLIENT_EMAIL,
            "email_verified": true,
        });
        let live_token = sign_token(&header, &live_claims);
        let jwks_for_handler = jwks.clone();
        let fake = Arc::new(FakeTransport::with_handler(move |req| {
            assert_eq!(req.method, "GET");
            assert_eq!(req.url, "https://www.googleapis.com/oauth2/v3/certs");
            HttpResponse::json(200, &jwks_for_handler)
        }));
        let http: Arc<dyn crate::transport::HttpTransport> = fake.clone();
        let id_tokens = GoogleIdTokens::new(http);
        assert_eq!(
            id_tokens
                .email(&live_token, aud)
                .await
                .expect("live fixture verifies"),
            CLIENT_EMAIL
        );
        // Unknown kid fails closed from the fresh cache: no refetch.
        assert!(id_tokens.email(&unknown_kid, aud).await.is_err());
        assert_eq!(fake.request_count(), 1);
        // Wrong audience via email() also fails without a refetch.
        assert!(
            id_tokens
                .email(&live_token, "https://wrong.example.test/aud")
                .await
                .is_err()
        );
        assert_eq!(fake.request_count(), 1);
    }

    #[test]
    fn service_account_rejects_wrong_type_endpoint_and_blank_email() {
        let http: Arc<dyn crate::transport::HttpTransport> =
            Arc::new(FakeTransport::from_responses(vec![]));
        let wrong_type = json!({
            "type": "authorized_user",
            "private_key": fixture_pem(),
            "client_email": CLIENT_EMAIL,
            "token_uri": TOKEN_URI,
        })
        .to_string();
        assert!(ServiceAccountTokens::from_setting(&wrong_type, http.clone()).is_err());
        let wrong_uri = json!({
            "type": "service_account",
            "private_key": fixture_pem(),
            "client_email": CLIENT_EMAIL,
            "token_uri": "https://oauth2.example.test/token",
        })
        .to_string();
        assert!(ServiceAccountTokens::from_setting(&wrong_uri, http.clone()).is_err());
        let blank_email = json!({
            "type": "service_account",
            "private_key": fixture_pem(),
            "client_email": "   ",
            "token_uri": TOKEN_URI,
        })
        .to_string();
        assert!(ServiceAccountTokens::from_setting(&blank_email, http).is_err());
    }

    #[tokio::test]
    async fn token_exchange_failure_is_fixed_and_secret_free() {
        let fake = Arc::new(FakeTransport::with_handler(|_req| {
            HttpResponse::text(500, "provider failure detail xyz")
        }));
        let http: Arc<dyn crate::transport::HttpTransport> = fake.clone();
        let tokens = ServiceAccountTokens::from_setting(&service_account_json(), http)
            .expect("fixture service account parses");
        let err = tokens
            .access_token()
            .await
            .expect_err("exchange failure surfaces as an error");
        let rendered = err.to_string();
        assert!(
            !rendered.contains("provider failure detail"),
            "raw provider body must not leak: {rendered}"
        );
    }
}
