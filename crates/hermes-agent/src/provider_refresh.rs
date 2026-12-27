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

use hermes_config::ConfigWriteLock;
use hermes_llm::TransportError;
use hermes_llm::oauth_refresh::{RefreshError, RefreshReply};
use serde_json::Value;
use std::io;
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Refreshable OAuth provider.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) enum Provider {
    Nous,
    Xai,
    Qwen,
}

impl Provider {
    pub(crate) fn slug(self) -> &'static str {
        match self {
            Provider::Nous => "nous",
            Provider::Xai => "xai-oauth",
            Provider::Qwen => "qwen-oauth",
        }
    }
}

/// One provider's current rotation state. No `Debug`: access
/// tokens and grants must never leak through logs.
pub(crate) struct Snapshot {
    access: String,
    grant: Option<String>,
    row: Value,
}

impl Snapshot {
    pub(crate) fn access(&self) -> &str {
        &self.access
    }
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
pub(crate) fn load(
    home: &Path,
    qwen_file: Option<&Path>,
    provider: Provider,
) -> io::Result<Option<Snapshot>> {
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

/// JWT claims from an access token (16 KiB payload cap).
fn jwt_claims(access: &str) -> Option<Value> {
    let mut parts = access.split('.');
    let (_header, payload) = (parts.next()?, parts.next()?);
    if payload.len() > 16 * 1024 {
        return None;
    }
    let decoded = crate::turn_factory::base64url_decode(payload)?;
    serde_json::from_slice(&decoded).ok()
}

/// Positive numeric JWT claim: integer or float.
fn claim_u64(claims: &Value, key: &str) -> Option<u64> {
    claims
        .get(key)
        .and_then(|claim| {
            claim
                .as_u64()
                .or_else(|| claim.as_i64().and_then(|n| u64::try_from(n).ok()))
                .or_else(|| claim.as_f64().map(|n| n as u64))
        })
        .filter(|claim| *claim > 0)
}

/// JWT `exp` claim from an access token.
fn jwt_exp(access: &str) -> Option<u64> {
    jwt_claims(access)
        .as_ref()
        .and_then(|claims| claim_u64(claims, "exp"))
}

/// A servable login: access token plus its inference base.
/// No `Debug`: the access token must never leak through logs.
pub(crate) struct UsableCredential {
    pub access: String,
    pub base: String,
}

/// One exchange request. No `Debug`: carries the grant.
struct ExchangeInput {
    grant: String,
    scope: Option<String>,
    cached_endpoint: Option<String>,
}

/// Maximum wait for the per-provider refresh lock.
const REFRESH_LOCK_WAIT_SECS: u64 = 90;
/// Ordinary patience to reacquire the profile lock for install.
const INSTALL_LOCK_WAIT_SECS: u64 = 30;
/// Proactive refresh skew: Nous, Qwen, and short xAI JWTs.
const PROACTIVE_SKEW_SECS: u64 = 120;
/// xAI JWTs living longer than this use the long skew.
const XAI_SHORT_JWT_BELOW_SECS: u64 = 2700;
/// Proactive skew for long-lived xAI JWTs.
const XAI_LONG_SKEW_SECS: u64 = 3600;

const XAI_API_BASE: &str = "https://api.x.ai/v1";
const QWEN_PORTAL_BASE: &str = "https://portal.qwen.ai/v1";
const NOUS_PORTAL_HOST: &str = "portal.nousresearch.com";
const NOUS_INVOKE_SCOPE: &str = "inference:invoke";

/// Legacy Qwen grant refused by the vendor. The legacy login
/// ended April 15, 2026; this fixed text (reconstructed from
/// the retired Python `QWEN_OAUTH_DISCONTINUED`) names the
/// supported replacements instead of retrying.
const QWEN_OAUTH_DISCONTINUED: &str = "Qwen OAuth login was discontinued on April 15, 2026. \
    Move to Alibaba Cloud (Token Plan), Alibaba Cloud (Coding Plan), or Qwen Cloud.";

impl Provider {
    pub(crate) fn display_name(self) -> &'static str {
        match self {
            Provider::Nous => "Nous",
            Provider::Xai => "xAI",
            Provider::Qwen => "Qwen",
        }
    }
}

/// Current usable login for one provider, refreshing under the
/// per-provider lock when the stored token is missing, due, or
/// was just rejected with a 401. `rejected_access` carries that
/// 401 token when this call is a retry.
pub(crate) async fn current(
    home: &Path,
    qwen_file: Option<&Path>,
    provider: Provider,
    rejected_access: Option<&str>,
) -> Result<UsableCredential, TransportError> {
    current_with(
        home,
        qwen_file,
        provider,
        rejected_access,
        move |input: ExchangeInput| async move {
            match provider {
                Provider::Nous => {
                    hermes_llm::oauth_refresh::refresh_nous(&input.grant, input.scope.as_deref())
                        .await
                }
                Provider::Xai => {
                    hermes_llm::oauth_refresh::refresh_xai(
                        &input.grant,
                        input.cached_endpoint.as_deref(),
                    )
                    .await
                }
                Provider::Qwen => hermes_llm::oauth_refresh::refresh_qwen(&input.grant).await,
            }
        },
    )
    .await
}

/// [`current`] with an injected exchange. Tests use a fake;
/// production always reaches the real adapters above, so no
/// test can weaken production checks or redirect a grant.
async fn current_with<F, Fut>(
    home: &Path,
    qwen_file: Option<&Path>,
    provider: Provider,
    rejected_access: Option<&str>,
    exchange: F,
) -> Result<UsableCredential, TransportError>
where
    F: FnOnce(ExchangeInput) -> Fut + Send + 'static,
    Fut: std::future::Future<Output = Result<RefreshReply, RefreshError>> + Send,
{
    let home = home.to_path_buf();
    let qwen_file = qwen_file.map(Path::to_path_buf);
    let rejected = rejected_access.map(str::to_owned);
    // The spawned sequence outlives a dropped waiter: a caller
    // that goes away mid-exchange still gets its rotation
    // installed for the next caller.
    match tokio::spawn(
        async move { run_sequence(home, qwen_file, provider, rejected, exchange).await },
    )
    .await
    {
        Ok(outcome) => outcome,
        Err(_) => Err(abandoned_error(provider)),
    }
}

fn abandoned_error(provider: Provider) -> TransportError {
    eprintln!("notice: oauth refresh stopped before settling");
    TransportError::Transport(format!(
        "{} OAuth refresh stopped before settling",
        provider.display_name()
    ))
}

fn xai_login_changed() -> TransportError {
    TransportError::Provider(
        "xAI OAuth login changed during renewal. Retry the turn with the current login.".to_owned(),
    )
}

fn absent_error(provider: Provider) -> TransportError {
    TransportError::Transport(format!(
        "{} OAuth login is not connected",
        provider.display_name()
    ))
}

fn busy_error(provider: Provider) -> TransportError {
    TransportError::Transport(format!(
        "{} OAuth refresh is busy; retry shortly",
        provider.display_name()
    ))
}

/// Genuine disk failure: warn generically (no paths, no tokens)
/// and report a fixed error. Corrupt stores stay byte-identical
/// for re-login or operator repair.
fn disk_error(provider: Provider, error: &io::Error) -> TransportError {
    eprintln!("notice: oauth refresh could not use stored credentials");
    if error.kind() == io::ErrorKind::InvalidData {
        TransportError::Transport(format!(
            "{} OAuth login data is corrupt; sign in again",
            provider.display_name()
        ))
    } else {
        TransportError::Transport(format!(
            "{} OAuth credential storage is unavailable",
            provider.display_name()
        ))
    }
}

fn temporary_error(provider: Provider) -> TransportError {
    TransportError::Transport(format!(
        "{} OAuth refresh is temporarily unavailable; retry shortly",
        provider.display_name()
    ))
}

fn rejected_error(provider: Provider) -> TransportError {
    TransportError::Provider(match provider {
        Provider::Qwen => QWEN_OAUTH_DISCONTINUED.to_owned(),
        Provider::Nous => "Nous OAuth grant was rejected; sign in again".to_owned(),
        Provider::Xai => "xAI OAuth grant was rejected; sign in again".to_owned(),
    })
}

fn entitlement_error(provider: Provider) -> TransportError {
    TransportError::Provider(match provider {
        Provider::Xai => "xAI OAuth account is not authorized for API access".to_owned(),
        Provider::Nous => "Nous OAuth account is not authorized for API access".to_owned(),
        Provider::Qwen => "Qwen OAuth account is not authorized for API access".to_owned(),
    })
}

fn stale_rotation_error(provider: Provider) -> TransportError {
    TransportError::Provider(format!(
        "{} OAuth login is not usable after refresh; sign in again",
        provider.display_name()
    ))
}

fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs())
        .unwrap_or(0)
}

/// Per-provider advisory lock directory: a stable subdirectory
/// of the canonical profile (Qwen: beside its legacy file), so
/// alias paths cannot run independent refreshes.
fn refresh_lock_dir(home: &Path, qwen_file: Option<&Path>, provider: Provider) -> PathBuf {
    let root = match provider {
        Provider::Qwen => qwen_file
            .and_then(|file| file.parent())
            .filter(|parent| !parent.as_os_str().is_empty())
            .map(Path::to_path_buf)
            .unwrap_or_else(|| home.to_path_buf()),
        Provider::Nous | Provider::Xai => home.to_path_buf(),
    };
    let root = std::fs::canonicalize(&root).unwrap_or(root);
    root.join("oauth-refresh").join(provider.slug())
}

/// Home whose normal profile lock guards this provider's file.
fn normal_lock_home(home: &Path, qwen_file: Option<&Path>, provider: Provider) -> PathBuf {
    match provider {
        Provider::Qwen => qwen_file
            .and_then(|file| file.parent())
            .filter(|parent| !parent.as_os_str().is_empty())
            .map(Path::to_path_buf)
            .unwrap_or_else(|| home.to_path_buf()),
        Provider::Nous | Provider::Xai => home.to_path_buf(),
    }
}

/// Load under the normal profile lock on a blocking thread; the
/// lock drops before this returns, never spanning the network.
fn blocking_load(
    lock_home: &Path,
    home: &Path,
    qwen_file: Option<&Path>,
    provider: Provider,
) -> Result<Option<Snapshot>, TransportError> {
    let _normal = ConfigWriteLock::acquire(lock_home).map_err(|_| busy_error(provider))?;
    load(home, qwen_file, provider).map_err(|error| disk_error(provider, &error))
}

async fn run_sequence<F, Fut>(
    home: PathBuf,
    qwen_file: Option<PathBuf>,
    provider: Provider,
    rejected: Option<String>,
    exchange: F,
) -> Result<UsableCredential, TransportError>
where
    F: FnOnce(ExchangeInput) -> Fut + Send + 'static,
    Fut: std::future::Future<Output = Result<RefreshReply, RefreshError>> + Send,
{
    if provider == Provider::Qwen && qwen_file.is_none() {
        return Err(absent_error(provider));
    }
    let lock_dir = refresh_lock_dir(&home, qwen_file.as_deref(), provider);
    let lock_home = normal_lock_home(&home, qwen_file.as_deref(), provider);
    // Phase A on a blocking thread: take the dedicated refresh
    // lock, then the normal profile lock just long enough to
    // snapshot. The refresh lock spans read/exchange/install, so
    // same-profile callers share one exchange.
    let snapshot_home = home.clone();
    let snapshot_qwen = qwen_file.clone();
    let snapshot_lock_home = lock_home.clone();
    let (refresh_guard, snapshot) = tokio::task::spawn_blocking(move || {
        let guard = ConfigWriteLock::acquire_with_timeout(
            &lock_dir,
            Duration::from_secs(REFRESH_LOCK_WAIT_SECS),
        )
        .map_err(|_| busy_error(provider))?;
        blocking_load(
            &snapshot_lock_home,
            &snapshot_home,
            snapshot_qwen.as_deref(),
            provider,
        )
        .map(|snapshot| (guard, snapshot))
    })
    .await
    .map_err(|_| abandoned_error(provider))??;

    let now = unix_now();
    let Some(snapshot) = snapshot else {
        return Err(absent_error(provider));
    };
    // Our own token rejected: force one exchange. A rejection
    // naming another token belongs to an older writer; serve the
    // snapshot when usable, refresh only if independently due.
    let forced = rejected
        .as_deref()
        .is_some_and(|token| token == snapshot.access);
    // A different opaque xAI login cannot be attributed to the account
    // which sent the rejected request. Never spend or return its grant.
    if provider == Provider::Xai && rejected.is_some() && !forced {
        return Err(xai_login_changed());
    }
    if !forced && !refresh_due(provider, &snapshot.row, &snapshot.access, now) {
        return Ok(serve(&snapshot, provider));
    }
    let Some(grant) = snapshot.grant.clone() else {
        return Err(absent_error(provider));
    };
    if provider == Provider::Nous {
        check_nous_portal(&snapshot.row)?;
    }
    let input = ExchangeInput {
        grant: grant.clone(),
        scope: snapshot
            .row
            .get("scope")
            .and_then(Value::as_str)
            .map(str::to_owned),
        cached_endpoint: snapshot
            .row
            .get("discovery")
            .and_then(|discovery| discovery.get("token_endpoint"))
            .and_then(Value::as_str)
            .map(str::to_owned),
    };
    match exchange(input).await {
        Ok(reply) => {
            // Phase B on a blocking thread: reacquire only the
            // normal lock, then install. A rotated grant is
            // single-use, so its install waits out the writer
            // instead of discarding the rotation.
            let install_home = home.clone();
            let install_qwen = qwen_file.clone();
            let install_lock_home = lock_home.clone();
            let install_now = unix_now();
            let installed = tokio::task::spawn_blocking(move || {
                let _refresh = refresh_guard;
                let rotated = reply
                    .refresh_token
                    .as_deref()
                    .is_some_and(|rotation| !rotation.trim().is_empty() && rotation != grant);
                let _normal = if rotated {
                    ConfigWriteLock::acquire_waiting_for_writer(&install_lock_home)
                } else {
                    ConfigWriteLock::acquire_with_timeout(
                        &install_lock_home,
                        Duration::from_secs(INSTALL_LOCK_WAIT_SECS),
                    )
                }
                .map_err(|_| busy_error(provider))?;
                let mut access_drifted = false;
                if provider == Provider::Xai && forced {
                    let latest = load(&install_home, None, provider)
                        .map_err(|error| disk_error(provider, &error))?
                        .ok_or_else(|| absent_error(provider))?;
                    access_drifted = latest.access != snapshot.access;
                    if latest.grant != snapshot.grant {
                        return Err(xai_login_changed());
                    }
                }
                let installed = install(
                    &install_home,
                    install_qwen.as_deref(),
                    provider,
                    &snapshot,
                    reply,
                    install_now,
                )
                .map_err(|error| disk_error(provider, &error))?;
                // Keep a rotated single-use grant on the same login, but
                // never replay this request after an opaque access change.
                if access_drifted {
                    return Err(xai_login_changed());
                }
                Ok(installed)
            })
            .await
            .map_err(|_| abandoned_error(provider))??;
            // A replacement or missing row written during the
            // exchange wins over the reply; see `install`.
            let Some(result) = installed else {
                return Err(absent_error(provider));
            };
            if refresh_due(provider, &result.row, &result.access, unix_now()) {
                return Err(stale_rotation_error(provider));
            }
            Ok(serve(&result, provider))
        }
        Err(RefreshError::Temporary) => {
            // Keep the files. Re-read under the normal lock so a
            // rotation that landed mid-exchange is honored, then
            // serve the old token only for a proactive refresh
            // whose token is still usable past now.
            let reread_home = home.clone();
            let reread_qwen = qwen_file.clone();
            let reread_lock_home = lock_home.clone();
            let fresh = tokio::task::spawn_blocking(move || {
                let _refresh = refresh_guard;
                blocking_load(
                    &reread_lock_home,
                    &reread_home,
                    reread_qwen.as_deref(),
                    provider,
                )
            })
            .await
            .map_err(|_| abandoned_error(provider))??;
            match fresh {
                Some(current)
                    if !forced
                        && usable_past_now(provider, &current.row, &current.access, unix_now()) =>
                {
                    Ok(serve(&current, provider))
                }
                Some(_) => Err(temporary_error(provider)),
                None => Err(absent_error(provider)),
            }
        }
        Err(RefreshError::Rejected) => Err(rejected_error(provider)),
        Err(RefreshError::Entitlement) => Err(entitlement_error(provider)),
        Err(RefreshError::Endpoint) => Err(TransportError::Provider(format!(
            "{} OAuth token endpoint is unavailable",
            provider.display_name()
        ))),
        Err(RefreshError::InvalidPayload) => Err(TransportError::Provider(format!(
            "{} OAuth token endpoint returned an invalid response",
            provider.display_name()
        ))),
        Err(RefreshError::MissingGrant) => Err(absent_error(provider)),
    }
}

fn serve(snapshot: &Snapshot, provider: Provider) -> UsableCredential {
    UsableCredential {
        access: snapshot.access.clone(),
        base: base_for(provider, &snapshot.row),
    }
}

/// Refuse a stored Nous Portal that is neither empty nor the
/// canonical production origin, before any grant is sent.
fn check_nous_portal(row: &Value) -> Result<(), TransportError> {
    let stored = row
        .get("portal_url")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty());
    let Some(stored) = stored else {
        return Ok(());
    };
    if nous_portal_origin_ok(stored) {
        return Ok(());
    }
    Err(TransportError::Transport(
        "Nous Portal URL is not the canonical production Portal; refusing to send the grant"
            .to_owned(),
    ))
}

fn nous_portal_origin_ok(raw: &str) -> bool {
    let Some(rest) = raw.strip_prefix("https://") else {
        return false;
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
    if authority.is_empty() || authority.contains('@') {
        return false;
    }
    let (host, port) = match authority.split_once(':') {
        Some((host, port)) => (host, Some(port)),
        None => (authority, None),
    };
    if !host.eq_ignore_ascii_case(NOUS_PORTAL_HOST) {
        return false;
    }
    match port {
        None => true,
        Some("443") => true,
        Some(_) => false,
    }
}

fn refresh_due(provider: Provider, row: &Value, access: &str, now: u64) -> bool {
    match provider {
        Provider::Nous => {
            if !nous_scope_ok(row, access) {
                return true;
            }
            match nous_deadline_epoch(row, access) {
                Some(deadline) => deadline.saturating_sub(now) <= PROACTIVE_SKEW_SECS,
                None => true,
            }
        }
        Provider::Xai => match jwt_exp(access) {
            // Without a valid exp, try the token first.
            None => false,
            Some(exp) => {
                let remaining = exp.saturating_sub(now);
                let skew = if remaining <= XAI_SHORT_JWT_BELOW_SECS {
                    PROACTIVE_SKEW_SECS
                } else {
                    XAI_LONG_SKEW_SECS
                };
                remaining <= skew
            }
        },
        Provider::Qwen => match qwen_expiry_ms(row) {
            Some(expiry_ms) => {
                expiry_ms <= now.saturating_add(PROACTIVE_SKEW_SECS).saturating_mul(1000)
            }
            None => true,
        },
    }
}

/// Strictly usable past now: the fallback bar for serving the
/// old token after a temporary exchange failure.
fn usable_past_now(provider: Provider, row: &Value, access: &str, now: u64) -> bool {
    match provider {
        Provider::Nous => {
            nous_scope_ok(row, access)
                && nous_deadline_epoch(row, access).is_some_and(|deadline| deadline > now)
        }
        Provider::Xai => jwt_exp(access).is_none_or(|exp| exp > now),
        Provider::Qwen => {
            qwen_expiry_ms(row).is_some_and(|expiry_ms| expiry_ms > now.saturating_mul(1000))
        }
    }
}

fn qwen_expiry_ms(row: &Value) -> Option<u64> {
    row.get("expiry_date")
        .and_then(|value| {
            value
                .as_u64()
                .or_else(|| value.as_i64().and_then(|n| u64::try_from(n).ok()))
        })
        .filter(|expiry_ms| *expiry_ms > 0)
}

/// The stored token carries `inference:invoke` in the state
/// scope or the JWT `scope`/`scp` claims. With scope evidence
/// on neither side there is nothing to contradict, so the
/// check passes and expiry alone decides.
fn nous_scope_ok(row: &Value, access: &str) -> bool {
    let mut seen = false;
    if let Some(state_scope) = row.get("scope").filter(|scope| !scope.is_null()) {
        seen = true;
        if scope_lists_invoke(state_scope) {
            return true;
        }
    }
    if let Some(claims) = jwt_claims(access) {
        for key in ["scope", "scp"] {
            if let Some(listed) = claims.get(key).filter(|listed| !listed.is_null()) {
                seen = true;
                if scope_lists_invoke(listed) {
                    return true;
                }
            }
        }
    }
    !seen
}

fn scope_lists_invoke(value: &Value) -> bool {
    match value {
        Value::String(text) => text
            .split_whitespace()
            .any(|scope| scope == NOUS_INVOKE_SCOPE),
        Value::Array(items) => items.iter().any(|item| {
            item.as_str().is_some_and(|text| {
                text.split_whitespace()
                    .any(|scope| scope == NOUS_INVOKE_SCOPE)
            })
        }),
        _ => false,
    }
}

/// Nous expiry: observed `obtained_at` plus a positive
/// `exp-iat` span when all three are known, else the JWT
/// `exp`, else the stored ISO expiry. This decoding schedules
/// refresh and checks scope; it grants no dashboard access.
fn nous_deadline_epoch(row: &Value, access: &str) -> Option<u64> {
    let claims = jwt_claims(access);
    let observed = (
        row.get("obtained_at")
            .and_then(Value::as_str)
            .and_then(hermes_store::portability::parse_iso8601_epoch)
            .and_then(|epoch| u64::try_from(epoch as i64).ok()),
        claims.as_ref().and_then(|claims| claim_u64(claims, "exp")),
        claims.as_ref().and_then(|claims| claim_u64(claims, "iat")),
    );
    if let (Some(obtained), Some(exp), Some(iat)) = observed
        && exp > iat
        && let Some(deadline) = obtained.checked_add(exp - iat)
    {
        return Some(deadline);
    }
    if let Some(exp) = claims.as_ref().and_then(|claims| claim_u64(claims, "exp")) {
        return Some(exp);
    }
    row.get("expires_at")
        .and_then(Value::as_str)
        .and_then(hermes_store::portability::parse_iso8601_epoch)
        .and_then(|epoch| u64::try_from(epoch as i64).ok())
}

fn base_for(provider: Provider, row: &Value) -> String {
    match provider {
        Provider::Nous => hermes_llm::oauth_refresh::nous_inference_base(
            row.get("inference_base_url").and_then(Value::as_str),
        )
        .to_owned(),
        Provider::Xai => XAI_API_BASE.to_owned(),
        Provider::Qwen => QWEN_PORTAL_BASE.to_owned(),
    }
}

/// Stored inference base without network or refresh. Missing
/// state falls back to the canonical default; only an
/// unreadable store errors.
pub(crate) fn initial_base(home: &Path, provider: Provider) -> Result<String, String> {
    match provider {
        Provider::Xai => Ok(XAI_API_BASE.to_owned()),
        Provider::Qwen => Ok(QWEN_PORTAL_BASE.to_owned()),
        Provider::Nous => match read_auth_file(home) {
            Ok(store) => Ok(store
                .as_ref()
                .and_then(|store| store.get("providers"))
                .and_then(|providers| providers.get(provider.slug()))
                .map(|row| base_for(provider, row))
                .unwrap_or_else(|| {
                    hermes_llm::oauth_refresh::nous_inference_base(None).to_owned()
                })),
            Err(error) => Err(format!("nous auth store is unreadable: {error}")),
        },
    }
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

    fn write_auth(home: &Path, store: &Value) {
        hermes_config::atomic_write_with_mode(
            &home.join("auth.json"),
            &serde_json::to_vec_pretty(store).expect("json"),
            0o600,
        )
        .expect("write auth");
    }

    /// Test-only base64url encoder (no padding).
    fn b64url(bytes: &[u8]) -> String {
        const ALPHABET: &[u8; 64] =
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
        let mut out = String::new();
        for chunk in bytes.chunks(3) {
            let mut group: u32 = 0;
            for (index, byte) in chunk.iter().enumerate() {
                group |= (*byte as u32) << (16 - 8 * index);
            }
            for index in 0..=chunk.len() {
                out.push(ALPHABET[((group >> (18 - 6 * index)) & 63) as usize] as char);
            }
        }
        out
    }

    fn jwt_with_claims(claims: &Value) -> String {
        format!(
            "{}.{}",
            b64url(b"{}"),
            b64url(serde_json::to_string(claims).expect("claims").as_bytes()),
        )
    }

    fn expired_nous_store() -> Value {
        serde_json::json!({
            "providers": {"nous": {
                "access_token": "nous-access-old",
                "refresh_token": "nous-grant-old",
                "expires_at": "2020-01-01T00:00:00Z",
            }},
        })
    }

    #[tokio::test]
    async fn oauth_refresh_singleflight_survives_drop() {
        use std::sync::{
            Arc,
            atomic::{AtomicBool, AtomicUsize, Ordering},
        };

        let dir = tempfile::tempdir().expect("tempdir");
        write_auth(dir.path(), &expired_nous_store());
        let exchanges = Arc::new(AtomicUsize::new(0));
        let entered = Arc::new(AtomicBool::new(false));
        let release = Arc::new(AtomicBool::new(false));
        let make_fake = || {
            let exchanges = Arc::clone(&exchanges);
            let entered = Arc::clone(&entered);
            let release = Arc::clone(&release);
            move |input: ExchangeInput| async move {
                assert_eq!(input.grant, "nous-grant-old");
                exchanges.fetch_add(1, Ordering::SeqCst);
                entered.store(true, Ordering::SeqCst);
                for _ in 0..100_000 {
                    if release.load(Ordering::SeqCst) {
                        break;
                    }
                    tokio::task::yield_now().await;
                }
                Ok::<_, RefreshError>(RefreshReply {
                    access_token: "nous-access-new".to_owned(),
                    refresh_token: Some("nous-grant-new".to_owned()),
                    fields: serde_json::json!({"expires_in": 3600}),
                })
            }
        };

        let home = dir.path().to_path_buf();
        let start = |home: PathBuf| {
            let fake = make_fake();
            async move { current_with(&home, None, Provider::Nous, None, fake).await }
        };
        let first = tokio::spawn(start(home.clone()));
        for _ in 0..100_000 {
            if entered.load(Ordering::SeqCst) {
                break;
            }
            tokio::task::yield_now().await;
        }
        assert!(entered.load(Ordering::SeqCst), "first exchange started");
        let second = tokio::spawn(start(home.clone()));
        // Drop the first waiter mid-exchange; its sequence must
        // still settle the rotation for every waiter.
        tokio::task::yield_now().await;
        first.abort();
        release.store(true, Ordering::SeqCst);
        let credential = second.await.expect("join").expect("serve rotated");
        assert_eq!(credential.access, "nous-access-new");
        assert_eq!(credential.base, "https://inference-api.nousresearch.com/v1");
        assert_eq!(exchanges.load(Ordering::SeqCst), 1);
        let store: Value =
            serde_json::from_slice(&std::fs::read(home.join("auth.json")).expect("read"))
                .expect("parse");
        assert_eq!(
            store["providers"]["nous"]["access_token"],
            "nous-access-new"
        );
        assert_eq!(
            store["providers"]["nous"]["refresh_token"],
            "nous-grant-new"
        );
    }

    #[tokio::test]
    async fn oauth_refresh_does_not_restore_disconnect() {
        let dir = tempfile::tempdir().expect("tempdir");
        write_auth(dir.path(), &expired_nous_store());
        let home = dir.path().to_path_buf();
        let exchange_home = home.clone();
        let outcome = current_with(&home, None, Provider::Nous, None, move |_| {
            let home = exchange_home.clone();
            async move {
                // The user disconnects mid-exchange: the provider
                // row is removed before the reply lands.
                hermes_config::atomic_write_with_mode(
                    &home.join("auth.json"),
                    br#"{"providers": {}}"#,
                    0o600,
                )
                .expect("disconnect");
                Ok::<_, RefreshError>(RefreshReply {
                    access_token: "nous-access-new".to_owned(),
                    refresh_token: Some("nous-grant-new".to_owned()),
                    fields: serde_json::json!({"expires_in": 3600}),
                })
            }
        })
        .await;
        let Err(error) = outcome else {
            panic!("disconnect settles as absence");
        };
        assert!(
            error.to_string().contains("not connected"),
            "absence message, got {error}"
        );
        let store: Value =
            serde_json::from_slice(&std::fs::read(dir.path().join("auth.json")).expect("read"))
                .expect("parse");
        assert!(
            store["providers"].get("nous").is_none(),
            "provider not restored"
        );
    }

    #[test]
    fn oauth_refresh_expiry_boundaries() {
        // Nous: observed obtained_at plus positive exp-iat wins.
        let access = jwt_with_claims(&serde_json::json!({"exp": NOW + 3000, "iat": NOW}));
        let row = serde_json::json!({
            "obtained_at": crate::turn_factory::iso_from_unix_local(NOW),
            "scope": "openid inference:invoke",
        });
        assert_eq!(nous_deadline_epoch(&row, &access), Some(NOW + 3000));
        assert!(!refresh_due(Provider::Nous, &row, &access, NOW));
        assert!(refresh_due(Provider::Nous, &row, &access, NOW + 3000 - 120));
        assert!(!refresh_due(
            Provider::Nous,
            &row,
            &access,
            NOW + 3000 - 121
        ));

        // Nous: JWT exp fallback without obtained_at/iat.
        let access = jwt_with_claims(&serde_json::json!({"exp": NOW + 60}));
        let row = serde_json::json!({"scope": "inference:invoke"});
        assert!(refresh_due(Provider::Nous, &row, &access, NOW));

        // Nous: store ISO fallback for opaque tokens.
        let row = serde_json::json!({
            "expires_at": crate::turn_factory::iso_from_unix_local(NOW + 5000),
        });
        assert!(!refresh_due(Provider::Nous, &row, "opaque", NOW));
        assert!(refresh_due(
            Provider::Nous,
            &row,
            "opaque",
            NOW + 5000 - 120
        ));

        // Nous: a missing deadline refreshes, as does a scope
        // that names no inference invocation.
        assert!(refresh_due(
            Provider::Nous,
            &serde_json::json!({}),
            "opaque",
            NOW
        ));
        let row = serde_json::json!({
            "scope": "read",
            "expires_at": crate::turn_factory::iso_from_unix_local(NOW + 5000),
        });
        assert!(refresh_due(Provider::Nous, &row, "opaque", NOW));

        // xAI short-JWT skew: 120 s at remaining <= 2700 s, else 3600 s.
        let row = serde_json::json!({});
        for (remaining, due) in [
            (0, true),
            (120, true),
            (121, false),
            (2700, false),
            (2701, true),
            (3600, true),
            (3601, false),
        ] {
            let access = jwt_with_claims(&serde_json::json!({"exp": NOW + remaining}));
            assert_eq!(
                refresh_due(Provider::Xai, &row, &access, NOW),
                due,
                "xai remaining {remaining}"
            );
        }
        assert!(!refresh_due(Provider::Xai, &row, "opaque", NOW));

        // Qwen: millisecond boundary at (now+120)*1000; a
        // missing or invalid expiry is due immediately.
        let row = serde_json::json!({"expiry_date": (NOW + 120) * 1000});
        assert!(refresh_due(Provider::Qwen, &row, "q", NOW));
        let row = serde_json::json!({"expiry_date": (NOW + 120) * 1000 + 1});
        assert!(!refresh_due(Provider::Qwen, &row, "q", NOW));
        assert!(refresh_due(
            Provider::Qwen,
            &serde_json::json!({}),
            "q",
            NOW
        ));
        assert!(refresh_due(
            Provider::Qwen,
            &serde_json::json!({"expiry_date": "soon"}),
            "q",
            NOW
        ));
    }

    #[tokio::test]
    async fn oauth_refresh_xai_refuses_a_replaced_login_before_or_during_exchange() {
        for during in [false, true] {
            let temp = tempfile::tempdir().expect("profile");
            let mut replacement = roundtrip_fixture();
            replacement["providers"]["xai-oauth"]["tokens"] = serde_json::json!({
                "access_token": "other-opaque-login", "refresh_token": "other-grant"
            });
            write_auth(temp.path(), &roundtrip_fixture());
            if !during {
                write_auth(temp.path(), &replacement);
            }
            let home = temp.path().to_owned();
            let changed = replacement.clone();
            let result = current_with(
                temp.path(),
                None,
                Provider::Xai,
                Some("xai-access-old"),
                move |_| async move {
                    assert!(during, "a changed login must not be refreshed");
                    write_auth(&home, &changed);
                    Ok(roundtrip_reply(
                        "rotated-access",
                        Some("rotated-grant"),
                        serde_json::json!({}),
                    ))
                },
            )
            .await;
            assert!(
                matches!(result,Err(TransportError::Provider(ref msg)) if msg.contains("login changed") && !msg.contains("opaque")),
                "must refuse the other account"
            );
            assert_eq!(
                read_auth_file(temp.path()).expect("read"),
                Some(replacement)
            );
        }
    }

    #[tokio::test]
    async fn oauth_refresh_xai_keeps_same_grant_rotation_without_replaying_changed_access() {
        let temp = tempfile::tempdir().expect("profile");
        write_auth(temp.path(), &roundtrip_fixture());
        let home = temp.path().to_owned();
        let result = current_with(
            temp.path(),
            None,
            Provider::Xai,
            Some("xai-access-old"),
            move |_| async move {
                let mut updated = roundtrip_fixture();
                updated["providers"]["xai-oauth"]["tokens"]["access_token"] =
                    serde_json::json!("other-access");
                write_auth(&home, &updated);
                Ok(roundtrip_reply(
                    "rotated-access",
                    Some("rotated-grant"),
                    serde_json::json!({}),
                ))
            },
        )
        .await;
        assert!(
            matches!(result,Err(TransportError::Provider(ref msg)) if msg.contains("login changed"))
        );
        let saved = load(temp.path(), None, Provider::Xai)
            .expect("load")
            .expect("login");
        assert_eq!(saved.grant.as_deref(), Some("rotated-grant"));
        assert_eq!(saved.access, "other-access");
    }

    #[tokio::test]
    async fn oauth_refresh_xai_opaque_matching_login_rotates_once() {
        let temp = tempfile::tempdir().expect("profile");
        write_auth(temp.path(), &roundtrip_fixture());
        let result = current_with(
            temp.path(),
            None,
            Provider::Xai,
            Some("xai-access-old"),
            move |input| async move {
                assert_eq!(input.grant, "xai-grant-old");
                Ok(roundtrip_reply(
                    "rotated-access",
                    Some("rotated-grant"),
                    serde_json::json!({}),
                ))
            },
        )
        .await
        .expect("matching login");
        assert_eq!(result.access, "rotated-access");
        let saved = load(temp.path(), None, Provider::Xai)
            .expect("load")
            .expect("login");
        assert_eq!(saved.grant.as_deref(), Some("rotated-grant"));
    }

    #[tokio::test]
    async fn oauth_refresh_401_forces_one_exchange() {
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };

        // A fresh token serves without exchange ...
        let dir = tempfile::tempdir().expect("tempdir");
        let fresh = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_secs()
            + 5000;
        write_auth(
            dir.path(),
            &serde_json::json!({
                "providers": {"nous": {
                    "access_token": "nous-access-fresh",
                    "refresh_token": "nous-grant",
                    "expires_at": crate::turn_factory::iso_from_unix_local(fresh),
                }},
            }),
        );
        let exchanges = Arc::new(AtomicUsize::new(0));
        let counting = Arc::clone(&exchanges);
        let served = current_with(
            dir.path(),
            None,
            Provider::Nous,
            None,
            move |_: ExchangeInput| {
                counting.fetch_add(1, Ordering::SeqCst);
                async move {
                    Ok::<_, RefreshError>(RefreshReply {
                        access_token: "unused".to_owned(),
                        refresh_token: None,
                        fields: serde_json::json!({}),
                    })
                }
            },
        )
        .await
        .expect("serve fresh");
        assert_eq!(served.access, "nous-access-fresh");
        assert_eq!(exchanges.load(Ordering::SeqCst), 0);

        // ... but the same token, rejected by a 401, forces one exchange.
        let counting = Arc::clone(&exchanges);
        let rotated = current_with(
            dir.path(),
            None,
            Provider::Nous,
            Some("nous-access-fresh"),
            move |input: ExchangeInput| {
                counting.fetch_add(1, Ordering::SeqCst);
                async move {
                    assert_eq!(input.grant, "nous-grant");
                    Ok::<_, RefreshError>(RefreshReply {
                        access_token: "nous-access-rotated".to_owned(),
                        refresh_token: Some("nous-grant-rotated".to_owned()),
                        fields: serde_json::json!({"expires_in": 3600}),
                    })
                }
            },
        )
        .await
        .expect("serve rotated");
        assert_eq!(rotated.access, "nous-access-rotated");
        assert_eq!(exchanges.load(Ordering::SeqCst), 1);

        // A rejection for another writer's older token is not ours:
        // the fresh stored token serves without an exchange.
        let counting = Arc::clone(&exchanges);
        let served = current_with(
            dir.path(),
            None,
            Provider::Nous,
            Some("nous-access-fresh"),
            move |_: ExchangeInput| {
                counting.fetch_add(1, Ordering::SeqCst);
                async move {
                    Ok::<_, RefreshError>(RefreshReply {
                        access_token: "unused".to_owned(),
                        refresh_token: None,
                        fields: serde_json::json!({}),
                    })
                }
            },
        )
        .await
        .expect("serve current");
        assert_eq!(served.access, "nous-access-rotated");
        assert_eq!(exchanges.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn oauth_refresh_noncanonical_portal_refuses_before_exchange() {
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };

        let dir = tempfile::tempdir().expect("tempdir");
        write_auth(
            dir.path(),
            &serde_json::json!({
                "providers": {"nous": {
                    "access_token": "nous-access-old",
                    "refresh_token": "nous-grant-old",
                    "expires_at": "2020-01-01T00:00:00Z",
                    "portal_url": "https://login.evil.example.com/token",
                }},
            }),
        );
        let exchanges = Arc::new(AtomicUsize::new(0));
        let counting = Arc::clone(&exchanges);
        let outcome = current_with(
            dir.path(),
            None,
            Provider::Nous,
            None,
            move |_: ExchangeInput| {
                counting.fetch_add(1, Ordering::SeqCst);
                async move {
                    Ok::<_, RefreshError>(RefreshReply {
                        access_token: "unused".to_owned(),
                        refresh_token: None,
                        fields: serde_json::json!({}),
                    })
                }
            },
        )
        .await;
        assert!(outcome.is_err(), "noncanonical portal refuses");
        assert_eq!(exchanges.load(Ordering::SeqCst), 0);
        let store: Value =
            serde_json::from_slice(&std::fs::read(dir.path().join("auth.json")).expect("read"))
                .expect("parse");
        assert_eq!(
            store["providers"]["nous"]["access_token"],
            "nous-access-old"
        );
    }
}
