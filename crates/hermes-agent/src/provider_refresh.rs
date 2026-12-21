//! Refresh rotation file mapping for OAuth providers (06-P4).
//!
//! Pure load/compare/merge/install over the existing credential
//! files: Hermes `auth.json` provider rows for Nous and xAI, and
//! the legacy per-user Qwen file. Rotation never rebuilds a
//! missing provider or grant, never touches `active_provider`,
//! and leaves corrupt stores byte-identical for re-login or
//! operator repair.
//!
//! Locking: callers hold the normal store write lock across
//! [`install`]. That lock protects only Hermes writers — the
//! legacy Qwen CLI is discontinued, and simultaneous writes by
//! old Qwen binaries are unsupported (install still re-reads
//! and compares before replacing that file).

// The refresh flows that call this seam land in later plan
// tasks; until then the module is exercised by its tests.
#![allow(dead_code)]

use hermes_llm::oauth_refresh::RefreshReply;
use serde_json::Value;
use std::io;
use std::path::Path;

/// Refreshable OAuth provider.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) enum Provider {
    Nous,
    Xai,
    Qwen,
}

impl Provider {
    fn slug(self) -> &'static str {
        match self {
            Provider::Nous => "nous",
            Provider::Xai => "xai-oauth",
            Provider::Qwen => "qwen-oauth",
        }
    }
}

/// One provider's current rotation state. No `Debug`: access
/// tokens and grants must never leak through logs.
struct Snapshot {
    access: String,
    grant: Option<String>,
    row: Value,
}

fn nonblank_str(value: Option<&Value>) -> Option<String> {
    value
        .and_then(Value::as_str)
        .filter(|text| !text.trim().is_empty())
        .map(str::to_owned)
}

/// `access_token`/`accessToken` (or the refresh pair), nested
/// `tokens` values first.
fn nested_first(state: &Value, snake: &str, camel: &str) -> Option<String> {
    let tokens = state.get("tokens").filter(|found| found.is_object());
    [
        tokens.and_then(|found| found.get(snake)),
        tokens.and_then(|found| found.get(camel)),
        state.get(snake),
        state.get(camel),
    ]
    .into_iter()
    .flatten()
    .filter_map(|found| nonblank_str(Some(found)))
    .next()
}

/// Flat `snake`/`camel` alias pair at one object level.
fn flat_aliases(state: &Value, snake: &str, camel: &str) -> Option<String> {
    [state.get(snake), state.get(camel)]
        .into_iter()
        .flatten()
        .filter_map(|found| nonblank_str(Some(found)))
        .next()
}

/// Load one provider's rotation state: Nous from
/// `auth.json providers.nous`, xAI from
/// `providers["xai-oauth"].tokens` (legacy top-level aliases
/// only when no `tokens` object exists), Qwen from the supplied
/// legacy file. Missing files/providers yield `None`; corrupt
/// JSON errors without touching anything. Never searches
/// another Hermes profile.
fn load(home: &Path, qwen_file: Option<&Path>, provider: Provider) -> io::Result<Option<Snapshot>> {
    match provider {
        Provider::Qwen => {
            let Some(path) = qwen_file else {
                return Ok(None);
            };
            let bytes = match std::fs::read(path) {
                Ok(bytes) => bytes,
                Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
                Err(error) => return Err(error),
            };
            let file: Value = serde_json::from_slice(&bytes).map_err(|e| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("invalid Qwen file: {e}"),
                )
            })?;
            let access = flat_aliases(&file, "access_token", "accessToken");
            let Some(access) = access else {
                return Ok(None);
            };
            let grant = flat_aliases(&file, "refresh_token", "refreshToken");
            Ok(Some(Snapshot {
                access,
                grant,
                row: file,
            }))
        }
        Provider::Nous | Provider::Xai => {
            let store = hermes_store::auth_store::read_for_update(home)?;
            let Some(store) = store else {
                return Ok(None);
            };
            let state = store
                .get("providers")
                .and_then(|providers| providers.get(provider.slug()))
                .filter(|state| state.is_object());
            let Some(state) = state else {
                return Ok(None);
            };
            let nested = state.get("tokens").filter(|tokens| tokens.is_object());
            let (access, grant) = match provider {
                Provider::Nous => (
                    nested_first(state, "access_token", "accessToken"),
                    nested_first(state, "refresh_token", "refreshToken"),
                ),
                _ if nested.is_some() => (
                    nested_first(state, "access_token", "accessToken"),
                    nested_first(state, "refresh_token", "refreshToken"),
                ),
                _ => (
                    flat_aliases(state, "access_token", "accessToken"),
                    flat_aliases(state, "refresh_token", "refreshToken"),
                ),
            };
            let Some(access) = access else {
                return Ok(None);
            };
            Ok(Some(Snapshot {
                access,
                grant,
                row: state.clone(),
            }))
        }
    }
}

/// Install one refresh reply. The caller holds the normal store
/// write lock. Re-reads and compares: a missing provider or a
/// different grant wins untouched; same-grant access drift
/// keeps the newer access and its expiry while still applying
/// the rotation. Returns the resulting snapshot, or `None`
/// when nothing was written. Never sets `active_provider`.
fn install(
    home: &Path,
    qwen_file: Option<&Path>,
    provider: Provider,
    expected: &Snapshot,
    reply: RefreshReply,
    now: u64,
) -> io::Result<Option<Snapshot>> {
    let Some(expected_grant) = expected.grant.clone() else {
        return Ok(None);
    };
    let Some(current) = load(home, qwen_file, provider)? else {
        return Ok(None);
    };
    if current.grant.as_deref() != Some(expected_grant.as_str()) {
        return Ok(Some(current));
    }
    let rotation = reply
        .refresh_token
        .clone()
        .filter(|token| !token.trim().is_empty())
        .unwrap_or_else(|| expected_grant.clone());
    // Same grant: apply the reply access unless only the access
    // drifted and the stored one is newer.
    let (access, use_reply_expiry) = if current.access == expected.access {
        (reply.access_token.clone(), true)
    } else {
        let current_expiry = stored_expiry_epoch(&current.row, &current.access);
        let reply_expiry = reply_expiry_epoch(&reply, now);
        if reply_expiry > current_expiry {
            (reply.access_token.clone(), true)
        } else {
            (current.access.clone(), false)
        }
    };
    match provider {
        Provider::Qwen => {
            let path = qwen_file.expect("qwen install needs its file");
            let mut file: Value = serde_json::from_slice(&std::fs::read(path)?).map_err(|e| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("invalid Qwen file: {e}"),
                )
            })?;
            merge_qwen(&mut file, &access, &rotation, &reply, now, use_reply_expiry);
            write_json_file(path, &file)?;
            Ok(Some(Snapshot {
                access,
                grant: Some(rotation),
                row: file,
            }))
        }
        Provider::Nous | Provider::Xai => {
            let mut store = read_auth_file(home)?.unwrap_or(Value::Object(Default::default()));
            let state = store
                .get_mut("providers")
                .and_then(|providers| providers.get_mut(provider.slug()))
                .filter(|state| state.is_object());
            let Some(state) = state else {
                return Ok(None);
            };
            match provider {
                Provider::Nous => {
                    merge_nous(state, &access, &rotation, &reply, now, use_reply_expiry)
                }
                _ => merge_xai_tokens(
                    state,
                    &access,
                    &rotation,
                    &reply,
                    crate::turn_factory::iso_from_unix_local(now),
                ),
            }
            if provider == Provider::Xai {
                update_xai_mirror_rows(
                    &mut store,
                    &expected_grant,
                    &access,
                    &rotation,
                    &crate::turn_factory::iso_from_unix_local(now),
                );
            }
            write_json_file(&home.join("auth.json"), &store)?;
            let row = store
                .get("providers")
                .and_then(|providers| providers.get(provider.slug()))
                .cloned()
                .unwrap_or(Value::Null);
            Ok(Some(Snapshot {
                access,
                grant: Some(rotation),
                row,
            }))
        }
    }
}

fn read_auth_file(home: &Path) -> io::Result<Option<Value>> {
    let bytes = match std::fs::read(home.join("auth.json")) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error),
    };
    serde_json::from_slice(&bytes).map(Some).map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid auth store: {e}"),
        )
    })
}

fn write_json_file(path: &Path, value: &Value) -> io::Result<()> {
    let bytes = serde_json::to_vec_pretty(value)?;
    hermes_config::atomic_write_with_mode(path, &bytes, 0o600)
        .map_err(|e| io::Error::other(format!("token write: {e}")))
}

/// Numeric field: JSON number, or a numeric string.
fn field_i64(value: &Value, key: &str) -> Option<i64> {
    value.get(key).and_then(|found| {
        found
            .as_i64()
            .or_else(|| found.as_u64().and_then(|n| i64::try_from(n).ok()))
            .or_else(|| found.as_f64().map(|n| n as i64))
            .or_else(|| found.as_str().and_then(|text| text.trim().parse().ok()))
    })
}

/// Nous merge: rotated pair, scope/token type, integer expiry
/// plus ISO stamps, normalized inference base. `grant_obtained_at`,
/// the original client ID, TLS, and unrelated keys are preserved.
fn merge_nous(
    row: &mut Value,
    access: &str,
    rotation: &str,
    reply: &RefreshReply,
    now: u64,
    use_reply_expiry: bool,
) {
    row["access_token"] = Value::String(access.to_owned());
    row["refresh_token"] = Value::String(rotation.to_owned());
    if let Some(scope) = nonblank_str(reply.fields.get("scope")) {
        row["scope"] = Value::String(scope);
    }
    row["token_type"] = reply
        .fields
        .get("token_type")
        .and_then(Value::as_str)
        .filter(|text| !text.trim().is_empty())
        .map(str::to_owned)
        .or_else(|| nonblank_str(row.get("token_type")))
        .map(Value::String)
        .unwrap_or(Value::String("Bearer".to_owned()));
    // Stored access kept: keep its own expiry horizon too.
    let keep_stored = !use_reply_expiry && nonblank_str(row.get("expires_at")).is_some();
    if !keep_stored {
        let expires_in = field_i64(&reply.fields, "expires_in").unwrap_or(0);
        row["expires_in"] = Value::from(expires_in);
        row["obtained_at"] = Value::String(crate::turn_factory::iso_from_unix_local(now));
        row["expires_at"] = Value::String(crate::turn_factory::iso_from_unix_local(
            now.saturating_add(expires_in.max(0) as u64),
        ));
    }
    if let Some(ttl) = field_i64(&reply.fields, "refresh_token_expires_in")
        && (1..=316_224_000).contains(&ttl)
    {
        row["refresh_expires_at"] = Value::String(crate::turn_factory::iso_from_unix_local(
            now.saturating_add(ttl as u64),
        ));
    }
    row["inference_base_url"] = Value::String(
        hermes_llm::oauth_refresh::nous_inference_base(
            row.get("inference_base_url").and_then(Value::as_str),
        )
        .to_owned(),
    );
}

/// xAI token merge: rotated pair plus a preserved-or-replied ID
/// token, with an ISO `last_refresh` at provider level.
/// Discovery, auth mode, and unrelated keys are preserved.
fn merge_xai_tokens(
    state: &mut Value,
    access: &str,
    rotation: &str,
    reply: &RefreshReply,
    stamp: String,
) {
    let nested = state.get("tokens").filter(|tokens| tokens.is_object());
    if nested.is_some() {
        let tokens = state["tokens"].as_object_mut().expect("object checked");
        tokens.insert("access_token".to_owned(), Value::String(access.to_owned()));
        tokens.insert(
            "refresh_token".to_owned(),
            Value::String(rotation.to_owned()),
        );
        if let Some(id_token) = nonblank_str(reply.fields.get("id_token")) {
            tokens.insert("id_token".to_owned(), Value::String(id_token));
        }
    } else {
        // Legacy flat shape: keep the shape, rotate the aliases.
        state["access_token"] = Value::String(access.to_owned());
        state["refresh_token"] = Value::String(rotation.to_owned());
    }
    state["last_refresh"] = Value::String(stamp);
}

/// Update only same-old-grant singleton mirror pool rows:
/// rotated pair, stamp, and cleared bench fields. IDs, labels,
/// order, and other-grant rows are preserved.
fn update_xai_mirror_rows(
    store: &mut Value,
    old_grant: &str,
    access: &str,
    rotation: &str,
    stamp: &str,
) {
    let rows = store
        .get_mut("credential_pool")
        .and_then(Value::as_object_mut)
        .and_then(|pool| pool.get_mut("xai-oauth"))
        .and_then(Value::as_array_mut);
    let Some(rows) = rows else {
        return;
    };
    for row in rows.iter_mut().filter(|row| row.is_object()) {
        if row.get("refresh_token").and_then(Value::as_str) != Some(old_grant) {
            continue;
        }
        row["access_token"] = Value::String(access.to_owned());
        row["refresh_token"] = Value::String(rotation.to_owned());
        row["last_refresh"] = Value::String(stamp.to_owned());
        for field in crate::turn_factory::CODEX_POOL_STATUS_FIELDS {
            row[field] = Value::Null;
        }
    }
}

/// Qwen merge: rotated pair, millisecond `expiry_date` with
/// saturating arithmetic (six-hour fallback), defaulted
/// resource/token type, unknown keys preserved.
fn merge_qwen(
    file: &mut Value,
    access: &str,
    rotation: &str,
    reply: &RefreshReply,
    now: u64,
    use_reply_expiry: bool,
) {
    file["access_token"] = Value::String(access.to_owned());
    file["refresh_token"] = Value::String(rotation.to_owned());
    let expires_in = if use_reply_expiry {
        field_i64(&reply.fields, "expires_in")
            .filter(|ttl| *ttl > 0)
            .map(|ttl| ttl as u64)
            .unwrap_or(6 * 3600)
    } else {
        // Stored access kept: keep its own expiry horizon.
        file.get("expiry_date")
            .and_then(Value::as_i64)
            .filter(|ms| *ms > 0)
            .and_then(|ms| u64::try_from(ms / 1000).ok())
            .and_then(|epoch| epoch.checked_sub(now))
            .unwrap_or(6 * 3600)
    };
    let expiry_ms = now.saturating_add(expires_in.max(1)).saturating_mul(1000);
    file["expiry_date"] = Value::from(expiry_ms);
    if file
        .get("resource_url")
        .and_then(Value::as_str)
        .is_none_or(|text| text.trim().is_empty())
    {
        file["resource_url"] = reply
            .fields
            .get("resource_url")
            .and_then(Value::as_str)
            .filter(|text| !text.trim().is_empty())
            .map(str::to_owned)
            .map(Value::String)
            .unwrap_or(Value::String("portal.qwen.ai".to_owned()));
    }
    if file
        .get("token_type")
        .and_then(Value::as_str)
        .is_none_or(|text| text.trim().is_empty())
    {
        file["token_type"] = reply
            .fields
            .get("token_type")
            .and_then(Value::as_str)
            .filter(|text| !text.trim().is_empty())
            .map(str::to_owned)
            .map(Value::String)
            .unwrap_or(Value::String("Bearer".to_owned()));
    }
}

/// Stored expiry horizon: ISO `expires_at`, millisecond
/// `expiry_date`, else the access token's JWT `exp` claim.
fn stored_expiry_epoch(row: &Value, access: &str) -> Option<u64> {
    row.get("expires_at")
        .and_then(Value::as_str)
        .and_then(hermes_store::portability::parse_iso8601_epoch)
        .and_then(|epoch| u64::try_from(epoch as i64).ok())
        .or_else(|| {
            row.get("expiry_date")
                .and_then(Value::as_i64)
                .filter(|ms| *ms > 0)
                .and_then(|ms| u64::try_from(ms / 1000).ok())
        })
        .or_else(|| jwt_exp(access))
}

/// Reply expiry horizon: `expires_in` from now, else the new
/// access token's JWT `exp` claim.
fn reply_expiry_epoch(reply: &RefreshReply, now: u64) -> Option<u64> {
    field_i64(&reply.fields, "expires_in")
        .filter(|ttl| *ttl > 0)
        .and_then(|ttl| now.checked_add(ttl as u64))
        .or_else(|| jwt_exp(&reply.access_token))
}

/// JWT `exp` claim from an access token (16 KiB payload cap).
fn jwt_exp(access: &str) -> Option<u64> {
    let mut parts = access.split('.');
    let (_header, payload) = (parts.next()?, parts.next()?);
    if payload.len() > 16 * 1024 {
        return None;
    }
    let decoded = crate::turn_factory::base64url_decode(payload)?;
    let claims: Value = serde_json::from_slice(&decoded).ok()?;
    claims
        .get("exp")
        .and_then(|exp| {
            exp.as_u64()
                .or_else(|| exp.as_i64().and_then(|n| u64::try_from(n).ok()))
                .or_else(|| exp.as_f64().map(|n| n as u64))
        })
        .filter(|exp| *exp > 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    const NOW: u64 = 1_700_000_000;

    fn roundtrip_fixture() -> Value {
        serde_json::json!({
            "active_provider": "nous",
            "custom_top": 1,
            "providers": {
                "nous": {
                    "access_token": "nous-access-old",
                    "refresh_token": "nous-grant-old",
                    "scope": "old-scope",
                    "token_type": "Bearer",
                    "client_id": "orig-client",
                    "grant_obtained_at": "2024-01-01T00:00:00Z",
                    "tls": {"insecure": false},
                    "inference_base_url": "https://evil.example.com/v1",
                    "custom_nous": 7,
                },
                "xai-oauth": {
                    "tokens": {
                        "access_token": "xai-access-old",
                        "refresh_token": "xai-grant-old",
                        "id_token": "xai-id-old",
                    },
                    "discovery": {"issuer": "https://api.x.ai"},
                    "auth_mode": "oauth_device_code",
                    "custom_xai": true,
                },
            },
            "credential_pool": {
                "xai-oauth": [
                    {
                        "id": "r1", "label": "old", "refresh_token": "xai-grant-old",
                        "access_token": "xai-access-old", "last_status": "exhausted",
                    },
                    {"id": "r2", "label": "other", "refresh_token": "xai-grant-other"},
                ],
            },
        })
    }

    fn roundtrip_reply(access: &str, refresh: Option<&str>, fields: Value) -> RefreshReply {
        RefreshReply {
            access_token: access.to_owned(),
            refresh_token: refresh.map(str::to_owned),
            fields,
        }
    }

    #[test]
    fn oauth_provider_state_roundtrip() {
        let dir = tempfile::tempdir().expect("tempdir");
        let qwen_path = dir.path().join("qwen.json");
        hermes_config::atomic_write_with_mode(
            &dir.path().join("auth.json"),
            serde_json::to_string_pretty(&roundtrip_fixture())
                .expect("fixture")
                .as_bytes(),
            0o600,
        )
        .expect("write auth");
        hermes_config::atomic_write_with_mode(
            &qwen_path,
            serde_json::to_string_pretty(&serde_json::json!({
                "access_token": "qwen-access-old",
                "refresh_token": "qwen-grant-old",
                "expiry_date": 1000_i64,
                "custom_qwen": [1],
            }))
            .expect("qwen fixture")
            .as_bytes(),
            0o600,
        )
        .expect("write qwen");

        // Nous: full rotation with scope, integer expiry, defaulted
        // grant horizon, and a hostile base that must be healed.
        let nous = load(dir.path(), None, Provider::Nous)
            .expect("load nous")
            .expect("nous snapshot");
        let installed = install(
            dir.path(),
            None,
            Provider::Nous,
            &nous,
            roundtrip_reply(
                "nous-access-new",
                Some("nous-grant-new"),
                serde_json::json!({
                    "expires_in": 3600,
                    "scope": "new-scope",
                    "token_type": "DPoP",
                    "refresh_token_expires_in": 3600,
                }),
            ),
            NOW,
        )
        .expect("install nous")
        .expect("nous written");
        assert_eq!(installed.access, "nous-access-new");
        assert_eq!(installed.grant.as_deref(), Some("nous-grant-new"));
        let store: Value =
            serde_json::from_slice(&std::fs::read(dir.path().join("auth.json")).expect("read"))
                .expect("parse");
        let row = &store["providers"]["nous"];
        assert_eq!(row["access_token"], "nous-access-new");
        assert_eq!(row["refresh_token"], "nous-grant-new");
        assert_eq!(row["scope"], "new-scope");
        assert_eq!(row["token_type"], "DPoP");
        assert_eq!(row["expires_in"], 3600);
        assert_eq!(row["custom_nous"], 7);
        assert_eq!(row["client_id"], "orig-client");
        assert_eq!(row["grant_obtained_at"], "2024-01-01T00:00:00Z");
        assert_eq!(row["tls"]["insecure"], false);
        assert!(
            row["inference_base_url"]
                .as_str()
                .unwrap_or_default()
                .contains("api.nousresearch.com")
        );
        assert_eq!(
            row["obtained_at"]
                .as_str()
                .and_then(hermes_store::portability::parse_iso8601_epoch),
            Some(NOW as f64)
        );
        assert_eq!(
            row["expires_at"]
                .as_str()
                .and_then(hermes_store::portability::parse_iso8601_epoch),
            Some((NOW + 3600) as f64)
        );
        assert_eq!(
            row["refresh_expires_at"]
                .as_str()
                .and_then(hermes_store::portability::parse_iso8601_epoch),
            Some((NOW + 3600) as f64)
        );

        // xAI: rotation without an ID-token reply keeps the ID
        // token; only same-old-grant mirror rows update and their
        // bench state clears while order and IDs hold.
        let xai = load(dir.path(), None, Provider::Xai)
            .expect("load xai")
            .expect("xai snapshot");
        let installed = install(
            dir.path(),
            None,
            Provider::Xai,
            &xai,
            roundtrip_reply(
                "xai-access-new",
                Some("xai-grant-new"),
                serde_json::json!({}),
            ),
            NOW,
        )
        .expect("install xai")
        .expect("xai written");
        assert_eq!(installed.access, "xai-access-new");
        let store: Value =
            serde_json::from_slice(&std::fs::read(dir.path().join("auth.json")).expect("read"))
                .expect("parse");
        let state = &store["providers"]["xai-oauth"];
        assert_eq!(state["tokens"]["access_token"], "xai-access-new");
        assert_eq!(state["tokens"]["refresh_token"], "xai-grant-new");
        assert_eq!(state["tokens"]["id_token"], "xai-id-old");
        assert_eq!(state["discovery"]["issuer"], "https://api.x.ai");
        assert_eq!(state["auth_mode"], "oauth_device_code");
        assert_eq!(state["custom_xai"], true);
        assert_eq!(
            state["last_refresh"]
                .as_str()
                .and_then(hermes_store::portability::parse_iso8601_epoch),
            Some(NOW as f64)
        );
        let rows = store["credential_pool"]["xai-oauth"]
            .as_array()
            .expect("pool rows");
        assert_eq!(rows[0]["id"], "r1");
        assert_eq!(rows[0]["label"], "old");
        assert_eq!(rows[0]["access_token"], "xai-access-new");
        assert_eq!(rows[0]["refresh_token"], "xai-grant-new");
        assert_eq!(
            rows[0]["last_refresh"]
                .as_str()
                .and_then(hermes_store::portability::parse_iso8601_epoch),
            Some(NOW as f64)
        );
        assert_eq!(rows[0]["last_status"], Value::Null);
        assert_eq!(
            rows[1],
            serde_json::json!({
                "id": "r2", "label": "other", "refresh_token": "xai-grant-other",
            })
        );
        assert_eq!(rows.len(), 2);

        // Qwen: no rotation retains the grant, keeps unknown
        // keys, and defaults resource plus token type.
        let qwen = load(dir.path(), Some(&qwen_path), Provider::Qwen)
            .expect("load qwen")
            .expect("qwen snapshot");
        let installed = install(
            dir.path(),
            Some(&qwen_path),
            Provider::Qwen,
            &qwen,
            roundtrip_reply(
                "qwen-access-new",
                None,
                serde_json::json!({"expires_in": 100}),
            ),
            NOW,
        )
        .expect("install qwen")
        .expect("qwen written");
        assert_eq!(installed.grant.as_deref(), Some("qwen-grant-old"));
        let qwen_file: Value =
            serde_json::from_slice(&std::fs::read(&qwen_path).expect("read")).expect("parse");
        assert_eq!(qwen_file["access_token"], "qwen-access-new");
        assert_eq!(qwen_file["refresh_token"], "qwen-grant-old");
        assert_eq!(qwen_file["expiry_date"], Value::from((NOW + 100) * 1000));
        assert_eq!(qwen_file["resource_url"], "portal.qwen.ai");
        assert_eq!(qwen_file["token_type"], "Bearer");
        assert_eq!(qwen_file["custom_qwen"], serde_json::json!([1]));

        // Active provider and top-level metadata survive.
        let store: Value =
            serde_json::from_slice(&std::fs::read(dir.path().join("auth.json")).expect("read"))
                .expect("parse");
        assert_eq!(store["active_provider"], "nous");
        assert_eq!(store["custom_top"], 1);
    }

    #[test]
    fn oauth_state_missing_grant_never_rebuilds_auth() {
        // Malformed auth file: hard error, bytes untouched.
        let dir = tempfile::tempdir().expect("tempdir");
        hermes_config::atomic_write_with_mode(&dir.path().join("auth.json"), b"{oops", 0o600)
            .expect("write malformed");
        assert!(load(dir.path(), None, Provider::Nous).is_err());
        assert_eq!(
            std::fs::read(dir.path().join("auth.json")).expect("read"),
            b"{oops"
        );

        // No provider section: explicit absence, still no file.
        assert!(load(dir.path(), None, Provider::Xai).is_err());
        std::fs::remove_file(dir.path().join("auth.json")).expect("remove");
        assert!(
            load(dir.path(), None, Provider::Xai)
                .expect("load")
                .is_none()
        );

        // Grant removed after load: grantless snapshots never
        // write, even an explicit install attempt.
        hermes_config::atomic_write_with_mode(
            &dir.path().join("auth.json"),
            serde_json::to_string_pretty(&serde_json::json!({
                "providers": {"nous": {"access_token": "a"}},
            }))
            .expect("fixture")
            .as_bytes(),
            0o600,
        )
        .expect("write");
        let before = std::fs::read(dir.path().join("auth.json")).expect("read");
        let snapshot = load(dir.path(), None, Provider::Nous)
            .expect("load")
            .expect("grantless snapshot");
        assert_eq!(snapshot.grant, None);
        let installed = install(
            dir.path(),
            None,
            Provider::Nous,
            &snapshot,
            roundtrip_reply("b", Some("grant"), serde_json::json!({})),
            NOW,
        )
        .expect("install");
        assert!(installed.is_none());
        assert_eq!(
            std::fs::read(dir.path().join("auth.json")).expect("read"),
            before
        );

        // A different grant after load wins untouched.
        hermes_config::atomic_write_with_mode(
            &dir.path().join("auth.json"),
            serde_json::to_string_pretty(&serde_json::json!({
                "providers": {
                    "nous": {"access_token": "old", "refresh_token": "grant-a"},
                },
            }))
            .expect("fixture")
            .as_bytes(),
            0o600,
        )
        .expect("write");
        let loaded = load(dir.path(), None, Provider::Nous)
            .expect("load")
            .expect("snapshot");
        hermes_config::atomic_write_with_mode(
            &dir.path().join("auth.json"),
            serde_json::to_string_pretty(&serde_json::json!({
                "providers": {
                    "nous": {"access_token": "fresh", "refresh_token": "grant-b"},
                },
            }))
            .expect("rotated")
            .as_bytes(),
            0o600,
        )
        .expect("rotate");
        let current = install(
            dir.path(),
            None,
            Provider::Nous,
            &loaded,
            roundtrip_reply("stale", None, serde_json::json!({})),
            NOW,
        )
        .expect("install")
        .expect("current");
        assert_eq!(current.access, "fresh");
        assert_eq!(current.grant.as_deref(), Some("grant-b"));

        // Same grant, only access drifted to a *newer* token:
        // the newer stored access keeps its expiry while the
        // rotation still applies.
        hermes_config::atomic_write_with_mode(
            &dir.path().join("auth.json"),
            serde_json::to_string_pretty(&serde_json::json!({
                "providers": {
                    "nous": {
                        "access_token": "expected-access",
                        "refresh_token": "grant-same",
                        "expires_at": "2020-01-01T00:00:00Z",
                    },
                },
            }))
            .expect("fixture")
            .as_bytes(),
            0o600,
        )
        .expect("write");
        let loaded = load(dir.path(), None, Provider::Nous)
            .expect("load")
            .expect("snapshot");
        hermes_config::atomic_write_with_mode(
            &dir.path().join("auth.json"),
            serde_json::to_string_pretty(&serde_json::json!({
                "providers": {
                    "nous": {
                        "access_token": "drifted-newer",
                        "refresh_token": "grant-same",
                        "expires_at": crate::turn_factory::iso_from_unix_local(NOW + 9000),
                    },
                },
            }))
            .expect("drifted")
            .as_bytes(),
            0o600,
        )
        .expect("drift");
        let merged = install(
            dir.path(),
            None,
            Provider::Nous,
            &loaded,
            roundtrip_reply(
                "reply-access",
                Some("grant-rotated"),
                serde_json::json!({
                    "expires_in": 60,
                }),
            ),
            NOW,
        )
        .expect("install")
        .expect("merged");
        assert_eq!(merged.access, "drifted-newer");
        assert_eq!(merged.grant.as_deref(), Some("grant-rotated"));
        let store: Value =
            serde_json::from_slice(&std::fs::read(dir.path().join("auth.json")).expect("read"))
                .expect("parse");
        assert_eq!(store["providers"]["nous"]["access_token"], "drifted-newer");
        assert_eq!(store["providers"]["nous"]["refresh_token"], "grant-rotated");
        assert_eq!(
            store["providers"]["nous"]["expires_at"]
                .as_str()
                .and_then(hermes_store::portability::parse_iso8601_epoch),
            Some((NOW + 9000) as f64)
        );
    }
}
