//! Dashboard IdP JWT verification (06-D6): compact-JWS checks
//! for the Nous portal (RS256 plus the Nous claim contract) and
//! self-hosted OIDC (RS256/384/512, ES256/384). Signatures verify
//! against the configured IdP's JWKS with ring; failures are
//! value-free [`AuthError`]s that never echo the token.

// D7a+ calls `verify_jwt`; until then tests exercise the module.
#![allow(dead_code)]

use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE_NO_PAD as BASE64_URL;
use serde_json::{Map, Value};

use crate::dashboard_auth::{AuthError, Identity};

/// Borrowed verification policy: expected issuer and client,
/// optional owner subject and nonce, clock leeway, and the Nous
/// flag selecting RS256-only plus the Nous claim contract.
#[derive(Debug, Clone, Copy)]
pub(crate) struct JwtPolicy<'a> {
    pub issuer: &'a str,
    pub client_id: &'a str,
    pub owner: Option<&'a str>,
    pub nonce: Option<&'a str>,
    pub leeway: u64,
    pub nous: bool,
}

/// Largest accepted compact JWT, bytes.
const MAX_JWT_BYTES: usize = 16 * 1024;
/// Longest accepted subject.
const MAX_SUBJECT_LEN: usize = 1024;
/// Nous dashboard scope inside the space-separated `scope` claim.
const NOUS_SCOPE: &str = "agent_dashboard:access";
/// Nous contract-version claim and its only valid value.
const NOUS_CONTRACT_CLAIM: &str = "contract_version";
const NOUS_CONTRACT_VERSION: u64 = 1;
/// `agent:` client prefix whose suffix the Nous instance ID matches.
const NOUS_AGENT_PREFIX: &str = "agent:";
/// Minimum RSA modulus, bits.
const RSA_MIN_BITS: u32 = 2048;

/// Verify one compact IdP JWT against the configured JWKS:
/// structure, header, key selection, ring signature, then
/// claims. Returns the normalized identity plus the unadjusted
/// expiry the local session must not outlive.
pub(crate) fn verify_jwt(
    raw: &str,
    jwks: &Value,
    policy: &JwtPolicy<'_>,
    now: u64,
) -> Result<(Identity, u64), AuthError> {
    if raw.len() > MAX_JWT_BYTES {
        return Err(AuthError::Invalid);
    }
    let (header_b64, payload_b64, signature_b64) = split_compact(raw)?;
    let header = parse_object(header_b64)?;
    let payload = parse_object(payload_b64)?;
    let alg = claim_str(&header, "alg").ok_or(AuthError::Invalid)?;
    check_alg(alg, policy.nous)?;
    check_header_extensions(&header)?;
    let key = select_key(jwks, &header, alg)?;
    let message = &raw.as_bytes()[..header_b64.len() + 1 + payload_b64.len()];
    verify_signature(alg, key, message, signature_b64)?;
    let expiry = check_claims(&payload, policy, now)?;
    let identity = build_identity(&payload, policy)?;
    Ok((identity, expiry))
}

/// Three compact segments, exactly. Empty segments fail later at
/// base64 or JSON parsing with the same fixed error.
fn split_compact(raw: &str) -> Result<(&str, &str, &str), AuthError> {
    let mut parts = raw.split('.');
    match (parts.next(), parts.next(), parts.next(), parts.next()) {
        (Some(header), Some(payload), Some(signature), None) => Ok((header, payload, signature)),
        _ => Err(AuthError::Invalid),
    }
}

fn decode_b64(value: &str) -> Result<Vec<u8>, AuthError> {
    BASE64_URL.decode(value).map_err(|_| AuthError::Invalid)
}

fn parse_object(segment: &str) -> Result<Map<String, Value>, AuthError> {
    let bytes = decode_b64(segment)?;
    serde_json::from_slice::<Value>(&bytes)
        .ok()
        .and_then(|value| match value {
            Value::Object(object) => Some(object),
            _ => None,
        })
        .ok_or(AuthError::Invalid)
}

/// Present string claim; null and mistyped count as absent.
fn claim_str<'a>(object: &'a Map<String, Value>, key: &str) -> Option<&'a str> {
    object.get(key)?.as_str()
}

/// Algorithm gate: Nous pins RS256; self-hosted takes RS/ES
/// except ES512. Symmetric, missing, and unknown algs refuse.
fn check_alg(alg: &str, nous: bool) -> Result<(), AuthError> {
    let allowed = if nous {
        alg == "RS256"
    } else {
        matches!(alg, "RS256" | "RS384" | "RS512" | "ES256" | "ES384")
    };
    if allowed {
        Ok(())
    } else {
        Err(AuthError::Invalid)
    }
}

/// Refuse key-confusion and critical extensions: `jku`, `x5u`,
/// and any `crit` entry. Only keys from the configured IdP's
/// JWKS ever verify. Null counts as absent.
fn check_header_extensions(header: &Map<String, Value>) -> Result<(), AuthError> {
    for key in ["jku", "x5u"] {
        if let Some(value) = header.get(key)
            && !value.is_null()
        {
            return Err(AuthError::Invalid);
        }
    }
    match header.get("crit") {
        None | Some(Value::Null) => Ok(()),
        Some(Value::Array(entries)) if entries.is_empty() => Ok(()),
        Some(_) => Err(AuthError::Invalid),
    }
}

/// Select the verification key: an exact `kid` names exactly one
/// key; without `kid` exactly one compatible key must exist.
/// Zero, ambiguous, and incompatible selections refuse.
fn select_key<'a>(
    jwks: &'a Value,
    header: &Map<String, Value>,
    alg: &str,
) -> Result<&'a Map<String, Value>, AuthError> {
    let keys = jwks
        .get("keys")
        .and_then(Value::as_array)
        .ok_or(AuthError::Invalid)?;
    match header.get("kid") {
        None | Some(Value::Null) => {
            let mut selected = None;
            for key in keys {
                let Some(key) = key.as_object() else {
                    continue;
                };
                if check_key_compat(key, alg).is_ok() {
                    if selected.is_some() {
                        return Err(AuthError::Invalid);
                    }
                    selected = Some(key);
                }
            }
            selected.ok_or(AuthError::Invalid)
        }
        Some(Value::String(kid)) => {
            let mut selected = None;
            for key in keys {
                let Some(key) = key.as_object() else {
                    continue;
                };
                if claim_str(key, "kid") == Some(kid.as_str()) {
                    if selected.is_some() {
                        return Err(AuthError::Invalid);
                    }
                    selected = Some(key);
                }
            }
            let key = selected.ok_or(AuthError::Invalid)?;
            check_key_compat(key, alg)?;
            Ok(key)
        }
        Some(_) => Err(AuthError::Invalid),
    }
}

/// Whether a JWK can verify `alg`: matching family and curve,
/// optional `alg`/`use`/`key_ops` all agreeing, parameters sound.
fn check_key_compat(key: &Map<String, Value>, alg: &str) -> Result<(), AuthError> {
    let kty = claim_str(key, "kty").ok_or(AuthError::Invalid)?;
    let rsa = alg.starts_with("RS");
    if rsa != (kty == "RSA") {
        return Err(AuthError::Invalid);
    }
    if !rsa && kty != "EC" {
        return Err(AuthError::Invalid);
    }
    optional_str_is(key, "alg", alg)?;
    optional_str_is(key, "use", "sig")?;
    if let Some(ops) = key.get("key_ops")
        && !ops.is_null()
    {
        let ops = ops.as_array().ok_or(AuthError::Invalid)?;
        if !ops.iter().any(|op| op.as_str() == Some("verify")) {
            return Err(AuthError::Invalid);
        }
    }
    if rsa {
        check_rsa_params(key)
    } else {
        check_ec_params(key, alg)
    }
}

/// Optional string field: absent, null, or exactly the want.
fn optional_str_is(object: &Map<String, Value>, key: &str, want: &str) -> Result<(), AuthError> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(()),
        Some(Value::String(value)) if value == want => Ok(()),
        Some(_) => Err(AuthError::Invalid),
    }
}

/// RSA soundness: decodable `n`/`e` with a >=2048-bit modulus.
fn check_rsa_params(key: &Map<String, Value>) -> Result<(), AuthError> {
    let n = claim_str(key, "n").ok_or(AuthError::Invalid)?;
    let e = claim_str(key, "e").ok_or(AuthError::Invalid)?;
    let n = decode_b64(n)?;
    let e = decode_b64(e)?;
    if e.is_empty() || bit_len(&n) < RSA_MIN_BITS {
        return Err(AuthError::Invalid);
    }
    Ok(())
}

/// True bit length: leading zeros stripped, then the top byte's
/// highest set bit.
fn bit_len(bytes: &[u8]) -> u32 {
    let start = bytes
        .iter()
        .position(|byte| *byte != 0)
        .unwrap_or(bytes.len());
    let significant = &bytes[start..];
    let Some((first, _)) = significant.split_first() else {
        return 0;
    };
    (significant.len() as u32 - 1) * 8 + (8 - first.leading_zeros())
}

/// EC soundness: the curve for `alg` with fixed-width `x`/`y`.
fn check_ec_params(key: &Map<String, Value>, alg: &str) -> Result<(), AuthError> {
    let (curve, size) = match alg {
        "ES256" => ("P-256", 32),
        "ES384" => ("P-384", 48),
        _ => return Err(AuthError::Invalid),
    };
    if claim_str(key, "crv") != Some(curve) {
        return Err(AuthError::Invalid);
    }
    for coord in ["x", "y"] {
        let raw = claim_str(key, coord).ok_or(AuthError::Invalid)?;
        if decode_b64(raw)?.len() != size {
            return Err(AuthError::Invalid);
        }
    }
    Ok(())
}

fn verify_signature(
    alg: &str,
    key: &Map<String, Value>,
    message: &[u8],
    signature_b64: &str,
) -> Result<(), AuthError> {
    let signature = decode_b64(signature_b64)?;
    if signature.is_empty() {
        return Err(AuthError::Invalid);
    }
    match alg {
        "RS256" | "RS384" | "RS512" => verify_rsa(alg, key, message, &signature),
        "ES256" | "ES384" => verify_ec(alg, key, message, &signature),
        _ => Err(AuthError::Invalid),
    }
}

fn verify_rsa(
    alg: &str,
    key: &Map<String, Value>,
    message: &[u8],
    signature: &[u8],
) -> Result<(), AuthError> {
    let params = match alg {
        "RS256" => &ring::signature::RSA_PKCS1_2048_8192_SHA256,
        "RS384" => &ring::signature::RSA_PKCS1_2048_8192_SHA384,
        "RS512" => &ring::signature::RSA_PKCS1_2048_8192_SHA512,
        _ => return Err(AuthError::Invalid),
    };
    // Soundness pinned these above; re-decode for the DER build.
    let n = decode_b64(claim_str(key, "n").ok_or(AuthError::Invalid)?)?;
    let e = decode_b64(claim_str(key, "e").ok_or(AuthError::Invalid)?)?;
    ring::signature::UnparsedPublicKey::new(params, rsa_pkcs1_der(&n, &e))
        .verify(message, signature)
        .map_err(|_| AuthError::Invalid)
}

/// DER PKCS#1 `RSAPublicKey` for `(n, e)`: ring verifies RSA
/// from the bare `SEQUENCE { n, e }`, not from an SPKI wrapper.
fn rsa_pkcs1_der(n: &[u8], e: &[u8]) -> Vec<u8> {
    fn der_len(out: &mut Vec<u8>, len: usize) {
        if len < 128 {
            out.push(len as u8);
        } else {
            let bytes = len.to_be_bytes();
            let start = bytes
                .iter()
                .position(|byte| *byte != 0)
                .unwrap_or(bytes.len() - 1);
            let body = &bytes[start..];
            out.push(0x80 | body.len() as u8);
            out.extend_from_slice(body);
        }
    }
    fn integer(bytes: &[u8]) -> Vec<u8> {
        let start = bytes
            .iter()
            .position(|byte| *byte != 0)
            .unwrap_or(bytes.len());
        let mut body = bytes[start..].to_vec();
        if body.first().is_some_and(|first| first & 0x80 != 0) {
            body.insert(0, 0);
        }
        if body.is_empty() {
            body.push(0);
        }
        let mut out = vec![0x02];
        der_len(&mut out, body.len());
        out.extend_from_slice(&body);
        out
    }
    let mut inner = integer(n);
    inner.extend_from_slice(&integer(e));
    let mut key = vec![0x30];
    der_len(&mut key, inner.len());
    key.extend_from_slice(&inner);
    key
}

fn verify_ec(
    alg: &str,
    key: &Map<String, Value>,
    message: &[u8],
    signature: &[u8],
) -> Result<(), AuthError> {
    let (params, size) = match alg {
        "ES256" => (&ring::signature::ECDSA_P256_SHA256_FIXED, 32),
        "ES384" => (&ring::signature::ECDSA_P384_SHA384_FIXED, 48),
        _ => return Err(AuthError::Invalid),
    };
    if signature.len() != 2 * size {
        return Err(AuthError::Invalid);
    }
    // Widths pinned above; re-decode for the point build.
    let x = decode_b64(claim_str(key, "x").ok_or(AuthError::Invalid)?)?;
    let y = decode_b64(claim_str(key, "y").ok_or(AuthError::Invalid)?)?;
    let mut point = Vec::with_capacity(1 + 2 * size);
    point.push(0x04);
    point.extend_from_slice(&x);
    point.extend_from_slice(&y);
    ring::signature::UnparsedPublicKey::new(params, point)
        .verify(message, signature)
        .map_err(|_| AuthError::Invalid)
}

/// Claim checks after a verified signature: issuer, subject and
/// owner, audience, times, nonce, and the Nous contract.
/// Returns the unadjusted expiry.
fn check_claims(
    payload: &Map<String, Value>,
    policy: &JwtPolicy<'_>,
    now: u64,
) -> Result<u64, AuthError> {
    if claim_str(payload, "iss") != Some(policy.issuer) {
        return Err(AuthError::Invalid);
    }
    let sub = claim_str(payload, "sub").ok_or(AuthError::Invalid)?;
    if sub.is_empty() || sub.len() > MAX_SUBJECT_LEN {
        return Err(AuthError::Invalid);
    }
    if let Some(owner) = policy.owner
        && sub != owner
    {
        return Err(AuthError::Invalid);
    }
    check_audience(payload, policy.client_id)?;
    let expiry = check_times(payload, policy.leeway, now)?;
    if let Some(expected) = policy.nonce
        && claim_str(payload, "nonce") != Some(expected)
    {
        return Err(AuthError::Invalid);
    }
    if policy.nous {
        check_nous_claims(payload, policy.client_id)?;
    }
    Ok(expiry)
}

/// Audience membership: a string equals the client, or an array
/// contains it. Multiple audiences require `azp` equal to the
/// client; a present `azp` must always equal it.
fn check_audience(payload: &Map<String, Value>, client_id: &str) -> Result<(), AuthError> {
    let multiple = match payload.get("aud") {
        Some(Value::String(aud)) => {
            if aud != client_id {
                return Err(AuthError::Invalid);
            }
            false
        }
        Some(Value::Array(members)) => {
            if !members
                .iter()
                .any(|member| member.as_str() == Some(client_id))
            {
                return Err(AuthError::Invalid);
            }
            members.len() > 1
        }
        Some(_) | None => return Err(AuthError::Invalid),
    };
    match payload.get("azp") {
        None | Some(Value::Null) if !multiple => Ok(()),
        Some(Value::String(azp)) if azp == client_id => Ok(()),
        Some(_) | None => Err(AuthError::Invalid),
    }
}

/// Integer seconds claim: JSON integers only, saturating huge values.
fn as_epoch(value: &Value) -> Option<i64> {
    if let Some(int) = value.as_i64() {
        return Some(int);
    }
    value.as_u64().map(|big| big.min(i64::MAX as u64) as i64)
}

/// Required finite integer `exp` with leeway; optional integer
/// `iat`/`nbf` inside leeway. Returns the unadjusted expiry: the
/// local session never outlives it.
fn check_times(payload: &Map<String, Value>, leeway: u64, now: u64) -> Result<u64, AuthError> {
    let exp = payload
        .get("exp")
        .and_then(as_epoch)
        .ok_or(AuthError::Invalid)?;
    let now = now as i128;
    let leeway = leeway as i128;
    if now > exp as i128 + leeway {
        return Err(AuthError::Expired);
    }
    for key in ["iat", "nbf"] {
        if let Some(value) = payload.get(key)
            && !value.is_null()
        {
            let at = as_epoch(value).ok_or(AuthError::Invalid)?;
            if at as i128 > now + leeway {
                return Err(AuthError::Expired);
            }
        }
    }
    u64::try_from(exp).map_err(|_| AuthError::Expired)
}

/// Nous contract: the dashboard scope, a matching instance ID
/// when present, and contract version 1 when explicit (any
/// other explicit version is unavailable, never invalid).
fn check_nous_claims(payload: &Map<String, Value>, client_id: &str) -> Result<(), AuthError> {
    let scope = claim_str(payload, "scope").ok_or(AuthError::Invalid)?;
    if !scope.split(' ').any(|entry| entry == NOUS_SCOPE) {
        return Err(AuthError::Invalid);
    }
    match payload.get("agent_instance_id") {
        None | Some(Value::Null) => {}
        Some(Value::String(instance)) => {
            let suffix = client_id
                .strip_prefix(NOUS_AGENT_PREFIX)
                .ok_or(AuthError::Invalid)?;
            if instance != suffix {
                return Err(AuthError::Invalid);
            }
        }
        Some(_) => return Err(AuthError::Invalid),
    }
    match payload.get(NOUS_CONTRACT_CLAIM) {
        None | Some(Value::Null) => Ok(()),
        Some(value) if as_epoch(value) == Some(NOUS_CONTRACT_VERSION as i64) => Ok(()),
        Some(_) => Err(AuthError::Unavailable),
    }
}

/// Normalized identity: Nous carries only subject and provider;
/// self-hosted maps email, display-name, and organization
/// fallbacks.
fn build_identity(
    payload: &Map<String, Value>,
    policy: &JwtPolicy<'_>,
) -> Result<Identity, AuthError> {
    let sub = claim_str(payload, "sub")
        .ok_or(AuthError::Invalid)?
        .to_owned();
    if policy.nous {
        return Ok(Identity {
            user_id: sub,
            email: String::new(),
            display_name: String::new(),
            org_id: String::new(),
            provider: "nous".to_owned(),
        });
    }
    let email = claim_str(payload, "email").unwrap_or("").to_owned();
    let display_name = ["name", "preferred_username", "nickname", "email"]
        .iter()
        .filter_map(|key| claim_str(payload, key))
        .find(|value| !value.is_empty())
        .unwrap_or("")
        .to_owned();
    let org_id = ["org_id", "organization"]
        .iter()
        .filter_map(|key| claim_str(payload, key))
        .find(|value| !value.is_empty())
        .map(str::to_owned)
        .or_else(|| {
            let groups = payload.get("groups")?.as_array()?;
            let names: Vec<&str> = groups
                .iter()
                .filter_map(Value::as_str)
                .filter(|name| !name.is_empty())
                .collect();
            (!names.is_empty()).then(|| names.join(","))
        })
        .unwrap_or_default();
    Ok(Identity {
        user_id: sub,
        email,
        display_name,
        org_id,
        provider: "self-hosted".to_owned(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const SELF_ISS: &str = "https://idp.example.com";
    const SELF_CLIENT: &str = "dash-client";
    const NOUS_ISS: &str = "https://portal.nousresearch.com";
    const NOUS_CLIENT: &str = "agent:inst-7";

    /// Disposable RS256 JWKS fixture (public half of a
    /// throwaway openssl key; the private half never enters
    /// the tree). `kid` is `nous-test-1`.
    const JWKS_RSA: &str = r#"{"keys": [{"kty": "RSA", "kid": "nous-test-1", "use": "sig", "n": "shglIEf_DLyBlG69ZkSWQ8xO1Uhfad-87oXhn0gSpYjfJBRQ87MzgLOPebOQBUERPAL7QAkBJypaFU6dY5nPZGUxRTG38Pni1ss5Ni6aD3bgqZjhdn3epECjSJK8dZ12TszZmBYCw2DL3Z1UO-ZcEHtpQBPTLjvg5PM4p8vkriC2jy8bXypLHZ7HKDVHEcVS43DgYbptxK-QcPbqs20ClJ_35474AWqfXXcZ6jL9bjc_dR5W4lsX0Bs09jFGrMU0683dX8zYGyiqV4LcgIW-nnSPSYMJd8jwAxlN-fc5n1F9WyKqy72bYFY2JboiwFBbi6N--sxYW0j4VJFAlVE44w", "e": "AQAB"}]}"#;
    const NOW: u64 = 1700000000;

    /// Compact RSA fixtures, split per segment: whole JWTs trip
    /// the secret redactor, so tests join the parts at runtime.
    const NOUS_VALID_H: &str =
        "eyJhbGciOiAiUlMyNTYiLCAia2lkIjogIm5vdXMtdGVzdC0xIiwgInR5cCI6ICJKV1QifQ";
    const NOUS_VALID_P: &str = "eyJpc3MiOiAiaHR0cHM6Ly9wb3J0YWwubm91c3Jlc2VhcmNoLmNvbSIsICJzdWIiOiAidXNlci0xMjMiLCAiYXVkIjogImFnZW50Omluc3QtNyIsICJleHAiOiAxNzAwMDAwMzAwLCAiaWF0IjogMTY5OTk5OTk5MCwgInNjb3BlIjogIm9wZW5pZCBhZ2VudF9kYXNoYm9hcmQ6YWNjZXNzIiwgImFnZW50X2luc3RhbmNlX2lkIjogImluc3QtNyJ9";
    const NOUS_VALID_S: &str = "Wk3EjLLDNUpnqOYgMg6gajrvMMn6bumwtkaKmflRSrlaGWsBcgKMMImXfSuvtVt-2rKydbjgLY9-WTA27tIkVP3BdCtQSzMNJRyLhfYTeffKxPFzNxZMA7bHNNDHhyoNmnIdc7_bdA9GUzrGer87jJUYxJPjcxf7PwSZeJLHcwA_5ql7a6_Sn9oiJIZFZ0GGvRN0qwC01IadBB45Vpys9W4DG894A0pznlFLPUbmwLk3iwjWzsCd-M1w9zXEslSWnvblMI_EQsz2ECaBMQYa9yXI7Jny9kBby3WKwdT45fayKpzFlDYJkJkn_nGKrfdiJ6-m5VfgCB70f-Q2DnfdtQ";
    const NOUS_VERSION_1_H: &str =
        "eyJhbGciOiAiUlMyNTYiLCAia2lkIjogIm5vdXMtdGVzdC0xIiwgInR5cCI6ICJKV1QifQ";
    const NOUS_VERSION_1_P: &str = "eyJpc3MiOiAiaHR0cHM6Ly9wb3J0YWwubm91c3Jlc2VhcmNoLmNvbSIsICJzdWIiOiAidXNlci0xMjMiLCAiYXVkIjogImFnZW50Omluc3QtNyIsICJleHAiOiAxNzAwMDAwMzAwLCAiaWF0IjogMTY5OTk5OTk5MCwgInNjb3BlIjogIm9wZW5pZCBhZ2VudF9kYXNoYm9hcmQ6YWNjZXNzIiwgImFnZW50X2luc3RhbmNlX2lkIjogImluc3QtNyIsICJjb250cmFjdF92ZXJzaW9uIjogMX0";
    const NOUS_VERSION_1_S: &str = "kGCV3AhjBd-VDxecgVjqMG4RLOimM1qFFXpEW8VP2Go8P1fAaphBQW9HxFN1z3nlrjYyfCIWHV7Qjx4nshSD_pV9fq4QKYiZrrW1z9A7MNwcnMP9Apop3XloakaEOZk4RYODUiMGtSxx7MizEKmvg8a1Em41TF9n8mRF20ZoGIlAlqgaxEen0gs0zT_IPgrfWWg__761JN4ozKj7UtV_z4o35PpgE0PznaBt-u3RfGHs5U8_SxPOIABA6mEqDWRywt2fanUGVWyj9IL171hq0Fg6DrUguE6I_JFGMfzKDKW4FDtIPtQ_eZsURYiOPC-V5Otfnj7kJyu2DEztiNpalA";
    const NOUS_NO_SCOPE_H: &str =
        "eyJhbGciOiAiUlMyNTYiLCAia2lkIjogIm5vdXMtdGVzdC0xIiwgInR5cCI6ICJKV1QifQ";
    const NOUS_NO_SCOPE_P: &str = "eyJpc3MiOiAiaHR0cHM6Ly9wb3J0YWwubm91c3Jlc2VhcmNoLmNvbSIsICJzdWIiOiAidXNlci0xMjMiLCAiYXVkIjogImFnZW50Omluc3QtNyIsICJleHAiOiAxNzAwMDAwMzAwLCAiaWF0IjogMTY5OTk5OTk5MCwgImFnZW50X2luc3RhbmNlX2lkIjogImluc3QtNyJ9";
    const NOUS_NO_SCOPE_S: &str = "DYKhxB9EORakqr4tak4AIEbAV3K_Hon5UysgbmghZIyOYtP_hu0NLQltdqa_cxdyXNjHYb1X9l6zi5EM2DBFWdagW779R8yOrEI-q-ki5YdIMnOkfAq5vl1ALhTTmoSYNMOj2_JjOEqX-LTJlYcmft7r26ynUtn1YshRmzlDUQMEnFr9JowzdrvT8065-gg0WO2BuzVI83mW38nEu7Kc4LUj2CLpQNOBx_RdKBwUf9yHmKQ00D5nxWn2wcnc3ykxwkqflW7OMkxWW5qQQeYJh8YxZ8YM4pp_nDtx2PZJV8-KS7O-OT-d1v2Zike4jFpC7DyQZcdpDZ49CtbPBDK7bg";
    const NOUS_BAD_VERSION_H: &str =
        "eyJhbGciOiAiUlMyNTYiLCAia2lkIjogIm5vdXMtdGVzdC0xIiwgInR5cCI6ICJKV1QifQ";
    const NOUS_BAD_VERSION_P: &str = "eyJpc3MiOiAiaHR0cHM6Ly9wb3J0YWwubm91c3Jlc2VhcmNoLmNvbSIsICJzdWIiOiAidXNlci0xMjMiLCAiYXVkIjogImFnZW50Omluc3QtNyIsICJleHAiOiAxNzAwMDAwMzAwLCAiaWF0IjogMTY5OTk5OTk5MCwgInNjb3BlIjogIm9wZW5pZCBhZ2VudF9kYXNoYm9hcmQ6YWNjZXNzIiwgImFnZW50X2luc3RhbmNlX2lkIjogImluc3QtNyIsICJjb250cmFjdF92ZXJzaW9uIjogMn0";
    const NOUS_BAD_VERSION_S: &str = "ZEc04T2PWo0budGGhP-HaaOXn5dyw-b7OJwo4KhNcA64GtMWuqNoUXB2HDa0USkk9BSJnfEq840fP9WOS1AVp9izSxg6UUnOF4QBHtM9xD8WczcX8NjYjdaHViisbd7XpQGehvHF2dyo4LJ2faZ8iT2Q4fhNo7EZTUh8svUAKefUu_cNPtbW0qpKtRv37u_Byzjn58kbDrBU8k3bxu89kRFeySF_wb-qKEmTtiAqVsuyNHMxRh2hVQ7YD2dDHjJhABi_ujZ6_TXimxhTRh1ixUhvTAOicRoLakruwBTb1LUSatA7IIXZhrHiulHfMUdWytEoJ-POYY7LWIcwI2MJXg";
    const NOUS_STRING_VERSION_H: &str =
        "eyJhbGciOiAiUlMyNTYiLCAia2lkIjogIm5vdXMtdGVzdC0xIiwgInR5cCI6ICJKV1QifQ";
    const NOUS_STRING_VERSION_P: &str = "eyJpc3MiOiAiaHR0cHM6Ly9wb3J0YWwubm91c3Jlc2VhcmNoLmNvbSIsICJzdWIiOiAidXNlci0xMjMiLCAiYXVkIjogImFnZW50Omluc3QtNyIsICJleHAiOiAxNzAwMDAwMzAwLCAiaWF0IjogMTY5OTk5OTk5MCwgInNjb3BlIjogIm9wZW5pZCBhZ2VudF9kYXNoYm9hcmQ6YWNjZXNzIiwgImFnZW50X2luc3RhbmNlX2lkIjogImluc3QtNyIsICJjb250cmFjdF92ZXJzaW9uIjogIjEifQ";
    const NOUS_STRING_VERSION_S: &str = "AS8Ht9IJ85VUMmAKap9CRJPq-fkrHiQWPESxFkco1oWPXpHXo30vQ2rUY3OXeoYDDvOr9935Xg3bHI0N8095KogQUk_xK7ze0Fw-g1ejVslEboh6bmhc7A722h9LyMoqVRVM4--oep66jy2Bs0iWOYOJcPnjn5BqOZRTahwx7hfj9kFiumKe23HXjCmXYkesSMEj1iiy2iayFRM6-iznJkAmJftkyRyy0GYoKZg_7uf_ljDSPURw9HCgCy_xP2LiykVOJeo7HHItIWShGVV15ptJKwk9LAqlNiMKO23N-hqoGy4xfxrgLIpqK22TzpnGF5EP0ph5-BSNtSgkUD9vUw";
    const NOUS_BAD_INSTANCE_H: &str =
        "eyJhbGciOiAiUlMyNTYiLCAia2lkIjogIm5vdXMtdGVzdC0xIiwgInR5cCI6ICJKV1QifQ";
    const NOUS_BAD_INSTANCE_P: &str = "eyJpc3MiOiAiaHR0cHM6Ly9wb3J0YWwubm91c3Jlc2VhcmNoLmNvbSIsICJzdWIiOiAidXNlci0xMjMiLCAiYXVkIjogImFnZW50Omluc3QtNyIsICJleHAiOiAxNzAwMDAwMzAwLCAiaWF0IjogMTY5OTk5OTk5MCwgInNjb3BlIjogIm9wZW5pZCBhZ2VudF9kYXNoYm9hcmQ6YWNjZXNzIiwgImFnZW50X2luc3RhbmNlX2lkIjogImluc3QtOSJ9";
    const NOUS_BAD_INSTANCE_S: &str = "R2RkDYO0s3qeyVEo0LMNdwphSW-N4KKHWJeU8OaJSGhKCIwjCAUDK2O0LAuxR-wX9iOq3K9ZhxZEBaGygb3sGKh101fkmL4cF2qk0NagDtUdv2Ftk-wl5JBuGowlxz6nsKpZOrxEJCBfn22QjfgzB_6KJh1-nwbwNUdHkqINAUp6qmMGuEJZuXlsZEkLbhzg_fT0aOtoK5Jbv7JePI6W9dnZrQ0Fwj5vM35VGSB6SA_uhSw-zqbWT9ClRpoR7WVfdGkuGQyLBcNt33E-LQyVAmpV0e5hTbAVgSaHyFXdfPZxvZeXaQH1QhCgtjilJJshrrEBkfBoIuRWFIEqdAlHeQ";
    const SELF_RS384_H: &str = "eyJhbGciOiAiUlMzODQiLCAia2lkIjogIm5vdXMtdGVzdC0xIn0";
    const SELF_RS384_P: &str = "eyJpc3MiOiAiaHR0cHM6Ly9pZHAuZXhhbXBsZS5jb20iLCAic3ViIjogInVzZXItOSIsICJhdWQiOiAiZGFzaC1jbGllbnQiLCAiZXhwIjogMTcwMDAwMDMwMCwgImlhdCI6IDE2OTk5OTk5OTAsICJlbWFpbCI6ICJvcEBleGFtcGxlLmNvbSIsICJwcmVmZXJyZWRfdXNlcm5hbWUiOiAib3AiLCAib3JnYW5pemF0aW9uIjogImFjbWUifQ";
    const SELF_RS384_S: &str = "l3UXFvbUw6Y8VgQt0557NWyUrBVx0LeIc9udP1McqpqUCFwRh7-Ws_Qj9I0qity8af1bKbYf8nt9K4K7ZhvmKhKh_8DNRRcWXt5FcEXuHB12X-8wnNT116Z2Vxb8iIVWeCL3B2LM5eN5CLarjOcNa9PzDdM7NVBUyU218rq78YrvYM8SY6cGYXMBy3mPspA169RaBtrGv9mu-AJ856a5b0g79-vHjFbBxbIaF7U_LcS-sNALt6xW-OsrxGKH4BZ-JmOlOS_cg2PVjr6FG58_44ULOvKIbdgepeagjdtnB882QkiloRWq5GbDBV6ThNC6OJra2Utx8dTak1NX4g6cAw";
    const SELF_RS512_H: &str = "eyJhbGciOiAiUlM1MTIiLCAia2lkIjogIm5vdXMtdGVzdC0xIn0";
    const SELF_RS512_P: &str = "eyJpc3MiOiAiaHR0cHM6Ly9pZHAuZXhhbXBsZS5jb20iLCAic3ViIjogInVzZXItOSIsICJhdWQiOiBbImRhc2gtY2xpZW50IiwgIm90aGVyIl0sICJhenAiOiAiZGFzaC1jbGllbnQiLCAiZXhwIjogMTcwMDAwMDMwMCwgImdyb3VwcyI6IFsiZW5nIiwgIm9wcyJdfQ";
    const SELF_RS512_S: &str = "LD889t2X3QxLMKZ8E-y15nkA6VpAXKhqM-OjbW8JZ5ToqSCyThy85hL1K6HphYFsV9-WOKvkEYa4pU0VK7lPP9mAEjWfM6aXMO3bP56JTpSsIWFVQXCjctZseSqMm7uzvikQvsd3Cm05jx5PolXYIqQZsf0Ugc3BZg5aIDkOevPo4Yh-PfmFIpsWhMTWooLyqDr-YLZJxPGGl29N33ahqmMvwINnvS7sFS1uxBVtVbIcn6UgrMh3rM3ZHtMuqmOYIvhpPH2OApRnXCQqD2zJ89nCt9_ZgOCY9bcJsjpM2YNuK2ffuKI2NZ-BkBRVrnvs6TJ1hTISJyZ6FWyxkraWkA";

    /// Joined compact fixtures for one test run.
    struct RsaTokens {
        nous_valid: String,
        nous_version_1: String,
        nous_no_scope: String,
        nous_bad_version: String,
        nous_string_version: String,
        nous_bad_instance: String,
        self_rs384: String,
        self_rs512: String,
    }

    fn rsa_tokens() -> RsaTokens {
        fn join(header: &str, payload: &str, signature: &str) -> String {
            format!("{header}.{payload}.{signature}")
        }
        RsaTokens {
            nous_valid: join(NOUS_VALID_H, NOUS_VALID_P, NOUS_VALID_S),
            nous_version_1: join(NOUS_VERSION_1_H, NOUS_VERSION_1_P, NOUS_VERSION_1_S),
            nous_no_scope: join(NOUS_NO_SCOPE_H, NOUS_NO_SCOPE_P, NOUS_NO_SCOPE_S),
            nous_bad_version: join(NOUS_BAD_VERSION_H, NOUS_BAD_VERSION_P, NOUS_BAD_VERSION_S),
            nous_string_version: join(
                NOUS_STRING_VERSION_H,
                NOUS_STRING_VERSION_P,
                NOUS_STRING_VERSION_S,
            ),
            nous_bad_instance: join(
                NOUS_BAD_INSTANCE_H,
                NOUS_BAD_INSTANCE_P,
                NOUS_BAD_INSTANCE_S,
            ),
            self_rs384: join(SELF_RS384_H, SELF_RS384_P, SELF_RS384_S),
            self_rs512: join(SELF_RS512_H, SELF_RS512_P, SELF_RS512_S),
        }
    }

    fn b64url(bytes: &[u8]) -> String {
        BASE64_URL.encode(bytes)
    }

    /// Uncompressed EC point out of ring's generated PKCS#8: the
    /// SEC1 `ECPrivateKey` inside always carries the `[1]`
    /// public-key BIT STRING. Test parsing only.
    fn ec_public_point(pkcs8: &[u8], coord_len: usize) -> Vec<u8> {
        fn take<'b>(input: &mut &'b [u8], len: usize) -> &'b [u8] {
            let (head, tail) = input.split_at(len);
            *input = tail;
            head
        }
        fn der_len(input: &mut &[u8]) -> usize {
            let first = take(input, 1)[0];
            if first < 0x80 {
                return first as usize;
            }
            let mut len = 0usize;
            for byte in take(input, (first & 0x7f) as usize) {
                len = (len << 8) | *byte as usize;
            }
            len
        }
        fn expect_tag(input: &mut &[u8], tag: u8) -> Vec<u8> {
            let actual = take(input, 1)[0];
            assert_eq!(actual, tag, "der tag");
            let len = der_len(input);
            take(input, len).to_vec()
        }
        let mut outer: &[u8] = pkcs8;
        let seq = expect_tag(&mut outer, 0x30);
        let mut seq = seq.as_slice();
        assert_eq!(expect_tag(&mut seq, 0x02), [0], "pkcs8 version");
        let _algorithm = expect_tag(&mut seq, 0x30);
        let private = expect_tag(&mut seq, 0x04);
        let mut ec = private.as_slice();
        let inner = expect_tag(&mut ec, 0x30);
        let mut inner = inner.as_slice();
        let _ec_version = expect_tag(&mut inner, 0x02);
        let _scalar = expect_tag(&mut inner, 0x04);
        if !inner.is_empty() && inner[0] == 0xa0 {
            let _params = expect_tag(&mut inner, 0xa0);
        }
        let public = expect_tag(&mut inner, 0xa1);
        let mut public = public.as_slice();
        let bits = expect_tag(&mut public, 0x03);
        assert_eq!(bits.len(), 2 + 2 * coord_len, "point width");
        assert_eq!(bits[0], 0, "bit string pad");
        assert_eq!(bits[1], 0x04, "uncompressed point");
        bits[1..].to_vec()
    }

    /// Ephemeral EC fixture: a fresh ring keypair plus its JWKS
    /// and a compact-JWS signer over it.
    struct EcFixture {
        jwks: Value,
        key: ring::signature::EcdsaKeyPair,
        alg: &'static str,
    }

    fn ec_fixture(
        signing: &'static ring::signature::EcdsaSigningAlgorithm,
        alg: &'static str,
        curve: &str,
        coord_len: usize,
    ) -> EcFixture {
        let rng = ring::rand::SystemRandom::new();
        let pkcs8 =
            ring::signature::EcdsaKeyPair::generate_pkcs8(signing, &rng).expect("ephemeral ec");
        let key = ring::signature::EcdsaKeyPair::from_pkcs8(signing, pkcs8.as_ref(), &rng)
            .expect("parse ec");
        let point = ec_public_point(pkcs8.as_ref(), coord_len);
        let (x, y) = point[1..].split_at(coord_len);
        let jwks = serde_json::json!({
            "keys": [{
                "kty": "EC",
                "crv": curve,
                "kid": "ec-test-1",
                "use": "sig",
                "x": b64url(x),
                "y": b64url(y),
            }]
        });
        EcFixture { jwks, key, alg }
    }

    fn ec_p256() -> EcFixture {
        ec_fixture(
            &ring::signature::ECDSA_P256_SHA256_FIXED_SIGNING,
            "ES256",
            "P-256",
            32,
        )
    }

    fn ec_p384() -> EcFixture {
        ec_fixture(
            &ring::signature::ECDSA_P384_SHA384_FIXED_SIGNING,
            "ES384",
            "P-384",
            48,
        )
    }

    impl EcFixture {
        fn sign(&self, header: &Value, payload: &Value) -> String {
            let input = format!(
                "{}.{}",
                b64url(&serde_json::to_vec(header).expect("header")),
                b64url(&serde_json::to_vec(payload).expect("payload")),
            );
            let rng = ring::rand::SystemRandom::new();
            let signature = self.key.sign(&rng, input.as_bytes()).expect("ec signs");
            format!("{input}.{}", b64url(signature.as_ref()))
        }

        fn header(&self) -> Value {
            serde_json::json!({"alg": self.alg, "kid": "ec-test-1", "typ": "JWT"})
        }

        fn payload(&self) -> Value {
            serde_json::json!({
                "iss": SELF_ISS,
                "sub": "user-9",
                "aud": SELF_CLIENT,
                "exp": NOW + 300,
                "iat": NOW - 10,
                "nbf": NOW - 10,
                "nonce": "n-123",
                "email": "op@example.com",
                "name": "Op",
                "org_id": "acme",
            })
        }

        fn policy(&self) -> JwtPolicy<'static> {
            JwtPolicy {
                issuer: SELF_ISS,
                client_id: SELF_CLIENT,
                owner: Some("user-9"),
                nonce: Some("n-123"),
                leeway: 30,
                nous: false,
            }
        }
    }

    fn nous_policy() -> JwtPolicy<'static> {
        JwtPolicy {
            issuer: NOUS_ISS,
            client_id: NOUS_CLIENT,
            owner: Some("user-123"),
            nonce: None,
            leeway: 30,
            nous: true,
        }
    }

    fn rsa_jwks() -> Value {
        serde_json::from_str(JWKS_RSA).expect("jwks parses")
    }

    /// Rejection probe: the `Ok` identity stays out of
    /// `assert_eq!` (it deliberately has no `Debug`).
    fn check(raw: &str, jwks: &Value, policy: &JwtPolicy<'_>, now: u64) -> Result<(), AuthError> {
        verify_jwt(raw, jwks, policy, now).map(|_| ())
    }

    /// `openssl rsa -RSAPublicKey_out -outform DER` for the
    /// fixture key: the PKCS#1 encoder must match byte for byte.
    const OPENSSL_PKCS1_HEX: &str = "3082010a0282010100b218252047ff0cbc81946ebd66449643cc4ed5485f69dfbcee85e19f4812a588df241450f3b33380b38f79b3900541113c02fb400901272a5a154e9d6399cf6465314531b7f0f9e2d6cb39362e9a0f76e0a998e1767ddea440a34892bc759d764eccd9981602c360cbdd9d543be65c107b694013d32e3be0e4f338a7cbe4ae20b68f2f1b5f2a4b1d9ec728354711c552e370e061ba6dc4af9070f6eab36d02949ff7e78ef8016a9f5d7719ea32fd6e373f751e56e25b17d01b34f63146acc534ebcddd5fccd81b28aa5782dc8085be9e748f49830977c8f003194df9f7399f517d5b22aacbbd9b60563625ba22c0505b8ba37efacc585b48f8549140955138e30203010001";

    #[test]
    fn dashboard_jwt_pkcs1_matches_openssl() {
        let jwks = rsa_jwks();
        let key = &jwks["keys"][0];
        let n = BASE64_URL
            .decode(key["n"].as_str().expect("n"))
            .expect("n b64");
        let e = BASE64_URL
            .decode(key["e"].as_str().expect("e"))
            .expect("e b64");
        let der = rsa_pkcs1_der(&n, &e);
        let hex: String = der.iter().map(|byte| format!("{byte:02x}")).collect();
        assert_eq!(hex, OPENSSL_PKCS1_HEX);
    }

    #[test]
    fn dashboard_jwt_checks_algorithm_key_claims_and_owner() {
        let ec = ec_p256();
        let policy = ec.policy();

        // Valid self-hosted identity with mapped fields.
        let valid = ec.sign(&ec.header(), &ec.payload());
        let (identity, expiry) = verify_jwt(&valid, &ec.jwks, &policy, NOW)
            .unwrap_or_else(|error| panic!("valid self-hosted: {error:?}"));
        assert_eq!(identity.user_id, "user-9");
        assert_eq!(identity.email, "op@example.com");
        assert_eq!(identity.display_name, "Op");
        assert_eq!(identity.org_id, "acme");
        assert_eq!(identity.provider, "self-hosted");
        assert_eq!(expiry, NOW + 300);

        // One-claim mutations of the valid token, all refused.
        let mutate = |key: &str, value: Option<Value>| {
            let mut payload = ec.payload();
            match value {
                Some(value) => payload[key] = value,
                None => {
                    payload.as_object_mut().expect("object").remove(key);
                }
            };
            ec.sign(&ec.header(), &payload)
        };
        for (key, value, error) in [
            (
                "iss",
                Some(serde_json::json!("https://evil.example")),
                AuthError::Invalid,
            ),
            ("iss", None, AuthError::Invalid),
            (
                "sub",
                Some(serde_json::json!("mallory")),
                AuthError::Invalid,
            ),
            ("sub", Some(serde_json::json!("")), AuthError::Invalid),
            ("sub", None, AuthError::Invalid),
            ("aud", Some(serde_json::json!("other")), AuthError::Invalid),
            ("aud", None, AuthError::Invalid),
            (
                "exp",
                Some(serde_json::json!(NOW - 100)),
                AuthError::Expired,
            ),
            ("exp", None, AuthError::Invalid),
            ("exp", Some(serde_json::json!(1.5)), AuthError::Invalid),
            (
                "exp",
                Some(serde_json::json!("tomorrow")),
                AuthError::Invalid,
            ),
            (
                "nbf",
                Some(serde_json::json!(NOW + 100)),
                AuthError::Expired,
            ),
            ("nbf", Some(serde_json::json!("soon")), AuthError::Invalid),
            (
                "iat",
                Some(serde_json::json!(NOW + 100)),
                AuthError::Expired,
            ),
            (
                "nonce",
                Some(serde_json::json!("n-999")),
                AuthError::Invalid,
            ),
            ("nonce", None, AuthError::Invalid),
            (
                "aud",
                Some(serde_json::json!([SELF_CLIENT, "other"])),
                AuthError::Invalid,
            ),
        ] {
            let token = mutate(key, value);
            assert_eq!(
                check(&token, &ec.jwks, &policy, NOW),
                Err(error),
                "{key} mutation"
            );
        }

        // Leeway edges: inside passes, outside refuses.
        for (key, at, ok) in [
            ("exp", NOW, true),
            ("exp", NOW - 31, false),
            ("nbf", NOW + 30, true),
            ("nbf", NOW + 31, false),
        ] {
            let token = mutate(key, Some(serde_json::json!(at)));
            assert_eq!(
                verify_jwt(&token, &ec.jwks, &policy, NOW).is_ok(),
                ok,
                "{key}={at}"
            );
        }

        // Multi-audience with a matching `azp` passes.
        let mut payload = ec.payload();
        payload["aud"] = serde_json::json!([SELF_CLIENT, "other"]);
        payload["azp"] = serde_json::json!(SELF_CLIENT);
        let token = ec.sign(&ec.header(), &payload);
        verify_jwt(&token, &ec.jwks, &policy, NOW)
            .unwrap_or_else(|error| panic!("azp multi-audience: {error:?}"));
        // A present `azp` must always match, even for one audience.
        payload["aud"] = serde_json::json!(SELF_CLIENT);
        payload["azp"] = serde_json::json!("other");
        let token = ec.sign(&ec.header(), &payload);
        assert_eq!(
            check(&token, &ec.jwks, &policy, NOW),
            Err(AuthError::Invalid)
        );

        // Display and org fallbacks: nickname, then groups.
        let mut payload = ec.payload();
        payload
            .as_object_mut()
            .expect("object")
            .remove("name")
            .expect("name");
        payload["nickname"] = serde_json::json!("opnick");
        payload["groups"] = serde_json::json!(["eng", "ops"]);
        payload
            .as_object_mut()
            .expect("object")
            .remove("org_id")
            .expect("org");
        let token = ec.sign(&ec.header(), &payload);
        let (identity, _) = verify_jwt(&token, &ec.jwks, &policy, NOW)
            .unwrap_or_else(|error| panic!("fallbacks map: {error:?}"));
        assert_eq!(identity.display_name, "opnick");
        assert_eq!(identity.org_id, "eng,ops");

        // Header mutations: unknown algs and confused keys refuse.
        let sign_header = |header: Value| ec.sign(&header, &ec.payload());
        for header in [
            serde_json::json!({"alg": "EdDSA", "kid": "ec-test-1"}),
            serde_json::json!({"alg": "HS256", "kid": "ec-test-1"}),
            serde_json::json!({"alg": "none", "kid": "ec-test-1"}),
            serde_json::json!({"kid": "ec-test-1"}),
            serde_json::json!({"alg": "ES256", "kid": "unknown"}),
            serde_json::json!({"alg": "ES256", "kid": "ec-test-1", "jku": "https://evil.example/jwks.json"}),
            serde_json::json!({"alg": "ES256", "kid": "ec-test-1", "x5u": "https://evil.example/cert.pem"}),
            serde_json::json!({"alg": "ES256", "kid": "ec-test-1", "crit": ["exp"]}),
        ] {
            let token = sign_header(header.clone());
            assert_eq!(
                check(&token, &ec.jwks, &policy, NOW),
                Err(AuthError::Invalid),
                "{header}"
            );
        }

        // No `kid`: one compatible key passes, two refuse.
        let mut header = ec.header();
        header.as_object_mut().expect("object").remove("kid");
        let token = ec.sign(&header, &ec.payload());
        verify_jwt(&token, &ec.jwks, &policy, NOW)
            .unwrap_or_else(|error| panic!("kidless single key: {error:?}"));
        let mut crowded = ec.jwks.clone();
        let second = crowded["keys"][0].clone();
        crowded["keys"].as_array_mut().expect("keys").push(second);
        assert_eq!(
            check(&token, &crowded, &policy, NOW),
            Err(AuthError::Invalid),
            "kidless ambiguity"
        );

        // One `kid`, two keys: ambiguity refuses even with `kid`.
        let token = ec.sign(&ec.header(), &ec.payload());
        assert_eq!(
            check(&token, &crowded, &policy, NOW),
            Err(AuthError::Invalid),
            "kid ambiguity"
        );

        // Key-parameter mutations refuse.
        let mutate_key = |key: &str, value: Value| {
            let mut jwks = ec.jwks.clone();
            jwks["keys"][0][key] = value;
            jwks
        };
        for (key, value) in [
            ("use", serde_json::json!("enc")),
            ("key_ops", serde_json::json!(["deriveKey"])),
            ("alg", serde_json::json!("ES384")),
            ("kty", serde_json::json!("RSA")),
            ("crv", serde_json::json!("P-384")),
            ("x", serde_json::json!("dGVzdA")),
        ] {
            let jwks = mutate_key(key, value);
            assert_eq!(
                check(&token, &jwks, &policy, NOW),
                Err(AuthError::Invalid),
                "key {key}"
            );
        }
        assert_eq!(
            check(&token, &serde_json::json!({"keys": []}), &policy, NOW),
            Err(AuthError::Invalid),
            "empty key set"
        );
        assert_eq!(
            check(&token, &serde_json::json!({}), &policy, NOW),
            Err(AuthError::Invalid),
            "key set without keys"
        );

        // Altered, empty, and truncated signatures refuse.
        let mut altered = valid.clone();
        let last = altered.pop().expect("signature");
        altered.push(if last == 'A' { 'B' } else { 'A' });
        assert_eq!(
            check(&altered, &ec.jwks, &policy, NOW),
            Err(AuthError::Invalid),
            "altered signature"
        );
        let (prefix, _) = valid.rsplit_once('.').expect("compact");
        assert_eq!(
            check(&format!("{prefix}."), &ec.jwks, &policy, NOW),
            Err(AuthError::Invalid),
            "empty signature"
        );
        assert_eq!(
            check(&valid[..valid.len() - 4], &ec.jwks, &policy, NOW),
            Err(AuthError::Invalid),
            "truncated signature"
        );

        // Malformed compacts refuse.
        assert_eq!(
            check("two.segments", &ec.jwks, &policy, NOW),
            Err(AuthError::Invalid)
        );
        assert_eq!(
            check("!!!.e30.e30", &ec.jwks, &policy, NOW),
            Err(AuthError::Invalid)
        );
        let array_payload = format!(
            "{}.{}.{}",
            b64url(br#"{"alg":"ES256","kid":"ec-test-1"}"#),
            b64url(b"[]"),
            b64url(b"sig"),
        );
        assert_eq!(
            check(&array_payload, &ec.jwks, &policy, NOW),
            Err(AuthError::Invalid)
        );
        assert_eq!(
            check(&"x".repeat(17 * 1024), &ec.jwks, &policy, NOW),
            Err(AuthError::Invalid)
        );

        // P-384 signs and verifies too.
        let p384 = ec_p384();
        let token = p384.sign(&p384.header(), &p384.payload());
        verify_jwt(&token, &p384.jwks, &p384.policy(), NOW)
            .unwrap_or_else(|error| panic!("es384: {error:?}"));

        // RS384 and RS512 verify through the same RSA path.
        let t = rsa_tokens();
        let rsa_policy = JwtPolicy {
            nonce: None,
            ..policy
        };
        let (identity, expiry) = verify_jwt(&t.self_rs384, &rsa_jwks(), &rsa_policy, NOW)
            .unwrap_or_else(|error| panic!("rs384: {error:?}"));
        assert_eq!(identity.user_id, "user-9");
        assert_eq!(identity.email, "op@example.com");
        assert_eq!(identity.display_name, "op");
        assert_eq!(identity.org_id, "acme");
        assert_eq!(expiry, NOW + 300);
        let (identity, _) = verify_jwt(&t.self_rs512, &rsa_jwks(), &rsa_policy, NOW)
            .unwrap_or_else(|error| panic!("rs512: {error:?}"));
        assert_eq!(identity.org_id, "eng,ops");
        assert_eq!(identity.display_name, "");

        // A short RSA modulus refuses before any crypto runs.
        let short = serde_json::json!({
            "keys": [{
                "kty": "RSA",
                "kid": "nous-test-1",
                "n": "AAE",
                "e": "AQAB",
            }]
        });
        assert_eq!(
            check(&t.nous_valid, &short, &nous_policy(), NOW),
            Err(AuthError::Invalid),
            "short modulus"
        );

        // Valid Nous identity: subject and provider only.
        let policy = nous_policy();
        let (identity, expiry) = verify_jwt(&t.nous_valid, &rsa_jwks(), &policy, NOW)
            .unwrap_or_else(|error| panic!("valid nous: {error:?}"));
        assert_eq!(identity.user_id, "user-123");
        assert_eq!(identity.email, "");
        assert_eq!(identity.display_name, "");
        assert_eq!(identity.org_id, "");
        assert_eq!(identity.provider, "nous");
        assert_eq!(expiry, NOW + 300);
        verify_jwt(&t.nous_version_1, &rsa_jwks(), &policy, NOW)
            .unwrap_or_else(|error| panic!("explicit version 1: {error:?}"));

        // Missing scope refuses; a wrong explicit version is
        // unavailable rather than invalid.
        assert_eq!(
            check(&t.nous_no_scope, &rsa_jwks(), &policy, NOW),
            Err(AuthError::Invalid),
            "missing scope"
        );
        assert_eq!(
            check(&t.nous_bad_version, &rsa_jwks(), &policy, NOW),
            Err(AuthError::Unavailable),
            "bad version"
        );
        assert_eq!(
            check(&t.nous_string_version, &rsa_jwks(), &policy, NOW),
            Err(AuthError::Unavailable),
            "string version"
        );
        assert_eq!(
            check(&t.nous_bad_instance, &rsa_jwks(), &policy, NOW),
            Err(AuthError::Invalid),
            "instance mismatch"
        );

        // Owner, nonce, and RS256-only hold for Nous too.
        let mallory = JwtPolicy {
            owner: Some("mallory"),
            ..policy
        };
        assert_eq!(
            check(&t.nous_valid, &rsa_jwks(), &mallory, NOW),
            Err(AuthError::Invalid),
            "wrong owner"
        );
        let nonced = JwtPolicy {
            nonce: Some("n-123"),
            ..policy
        };
        assert_eq!(
            check(&t.nous_valid, &rsa_jwks(), &nonced, NOW),
            Err(AuthError::Invalid),
            "missing nonce"
        );
        assert_eq!(
            check(&valid, &ec.jwks, &policy, NOW),
            Err(AuthError::Invalid),
            "nous rejects es256"
        );
    }
}
