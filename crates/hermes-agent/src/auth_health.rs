//! Profile-bound OAuth health. Polling reads only this home's credential files;
//! due renewal uses existing qualified adapters at most once per 120 seconds.
//! Active probes run only for an explicit Refresh. Cached status, revisions and
//! access fingerprints are shared by home; credential plaintext is never cached.

use hermes_media::transport::{HttpBody, HttpRequest, HttpTransport, ReqwestTransport};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const PROACTIVE_INTERVAL: Duration = Duration::from_secs(120);
const PROBE_TIMEOUT: Duration = Duration::from_secs(8);
const MAX_AUTH_BYTES: u64 = 1024 * 1024;
const MAX_PROBE_BYTES: usize = 64 * 1024;
const ANTHROPIC_RENEWAL_UNAVAILABLE: &str =
    "Anthropic OAuth renewal is unavailable. Sign in again.";
const UNREACHABLE: &str = "Could not verify the provider sign-in. Click Refresh to retry.";
const STORAGE_UNAVAILABLE: &str = "Could not read this profile's OAuth credentials. Retry after the credential store is available.";
const REJECTED: &str = "The provider rejected the OAuth token. Sign in again.";
const EXPIRED: &str = "The OAuth token expired and cannot be renewed. Sign in again.";

#[derive(Clone, Copy, PartialEq, Eq)]
enum Provider {
    Codex,
    Anthropic,
    Nous,
}
impl Provider {
    const ALL: [Self; 3] = [Self::Codex, Self::Anthropic, Self::Nous];
    fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "openai-codex" => Some(Self::Codex),
            "anthropic" => Some(Self::Anthropic),
            "nous" => Some(Self::Nous),
            _ => None,
        }
    }
    fn index(self) -> usize {
        match self {
            Self::Codex => 0,
            Self::Anthropic => 1,
            Self::Nous => 2,
        }
    }
    fn slug(self) -> &'static str {
        match self {
            Self::Codex => "openai-codex",
            Self::Anthropic => "anthropic",
            Self::Nous => "nous",
        }
    }
    fn label(self) -> &'static str {
        match self {
            Self::Codex => "OpenAI Codex",
            Self::Anthropic => "Anthropic",
            Self::Nous => "Nous Portal",
        }
    }
}

#[derive(Clone, Copy)]
enum AuthFailure {
    Transient,
    Rejected,
    Unsupported,
}
#[derive(Clone, Copy)]
enum Probe {
    Accepted,
    Rejected,
    Unknown,
}

trait HealthClock: Send + Sync {
    fn unix(&self) -> u64;
    fn monotonic(&self) -> Instant;
}
struct SystemClock;
impl HealthClock for SystemClock {
    fn unix(&self) -> u64 {
        unix_now()
    }
    fn monotonic(&self) -> Instant {
        Instant::now()
    }
}
fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |time| time.as_secs())
}
fn lock<T>(value: &Mutex<T>) -> MutexGuard<'_, T> {
    value.lock().unwrap_or_else(|poison| poison.into_inner())
}
fn digest(access: &str) -> String {
    hermes_cron::delegate::sha256_hex(access.as_bytes())
}

#[async_trait::async_trait]
trait HealthBackend: Send + Sync {
    async fn renew(
        &self,
        home: &Path,
        provider: Provider,
        access: &str,
        force: bool,
    ) -> Result<String, AuthFailure>;
    async fn probe(&self, provider: Provider, access: &str) -> Probe;
}
struct QualifiedBackend;
#[async_trait::async_trait]
impl HealthBackend for QualifiedBackend {
    async fn renew(
        &self,
        home: &Path,
        provider: Provider,
        access: &str,
        force: bool,
    ) -> Result<String, AuthFailure> {
        match provider {
            Provider::Codex => crate::turn_factory::refresh_codex_judge_key(home)
                .await
                .ok_or(AuthFailure::Transient),
            Provider::Anthropic => Err(AuthFailure::Unsupported),
            Provider::Nous => {
                let rejected = force.then_some(access);
                let result = crate::provider_refresh::current(
                    home,
                    None,
                    crate::provider_refresh::Provider::Nous,
                    rejected,
                )
                .await;
                match result {
                    Ok(credential) => Ok(credential.access),
                    Err(hermes_llm::TransportError::Provider(_)) => Err(AuthFailure::Rejected),
                    Err(_) => Err(AuthFailure::Transient),
                }
            }
        }
    }
    async fn probe(&self, provider: Provider, access: &str) -> Probe {
        let request = match probe_request(provider, access) {
            Some(request) => request,
            None => return Probe::Unknown,
        };
        let transport = ReqwestTransport::no_redirect();
        let response = tokio::time::timeout(
            PROBE_TIMEOUT,
            transport.execute_limited(&request, MAX_PROBE_BYTES),
        )
        .await;
        match response {
            Ok(Ok(response)) if (200..300).contains(&response.status) => Probe::Accepted,
            Ok(Ok(response)) if matches!(response.status, 401 | 403) => Probe::Rejected,
            _ => Probe::Unknown,
        }
    }
}

fn token_claims(access: &str) -> Option<Value> {
    let encoded = access.split('.').nth(1)?;
    let bytes = crate::turn_factory::base64url_decode(encoded)?;
    serde_json::from_slice(&bytes).ok()
}
fn probe_request(provider: Provider, access: &str) -> Option<HttpRequest> {
    let mut headers = vec![
        ("Authorization".to_owned(), format!("Bearer {access}")),
        ("Accept".to_owned(), "application/json".to_owned()),
    ];
    let url = match provider {
        Provider::Codex => {
            headers.push(("User-Agent".to_owned(), "hermes-agent-rs".to_owned()));
            if let Some(claims) = token_claims(access) {
                let auth = &claims["https://api.openai.com/auth"];
                for (field, header) in [
                    ("chatgpt_account_id", "ChatGPT-Account-ID"),
                    (
                        "chatgpt_data_residency",
                        "x-openai-internal-codex-residency",
                    ),
                ] {
                    if let Some(value) = auth[field]
                        .as_str()
                        .map(str::trim)
                        .filter(|value| !value.is_empty())
                    {
                        headers.push((header.to_owned(), value.to_owned()));
                    }
                }
                if auth["chatgpt_data_residency"].as_str().is_none()
                    && let Some(value) = auth["chatgpt_compute_residency"]
                        .as_str()
                        .map(str::trim)
                        .filter(|value| !value.is_empty())
                {
                    headers.push((
                        "x-openai-internal-codex-residency".to_owned(),
                        value.to_owned(),
                    ));
                }
            }
            "https://chatgpt.com/backend-api/wham/usage"
        }
        Provider::Anthropic => {
            headers.push((
                "anthropic-version".to_owned(),
                hermes_llm::ANTHROPIC_VERSION.to_owned(),
            ));
            headers.push((
                "anthropic-beta".to_owned(),
                "claude-code-20250219,oauth-2025-04-20".to_owned(),
            ));
            "https://api.anthropic.com/v1/models"
        }
        Provider::Nous => return None,
    };
    Some(HttpRequest {
        method: "GET".to_owned(),
        url: url.to_owned(),
        headers,
        body: HttpBody::Empty,
    })
}

#[derive(Clone)]
struct Health {
    status: &'static str,
    reason: Option<&'static str>,
    detail: &'static str,
    checked_at: u64,
}
impl Health {
    fn new(
        status: &'static str,
        reason: Option<&'static str>,
        detail: &'static str,
        now: u64,
    ) -> Self {
        Self {
            status,
            reason,
            detail,
            checked_at: now,
        }
    }
    fn healthy(now: u64) -> Self {
        Self::new("healthy", None, "", now)
    }
    fn stale(reason: &'static str, detail: &'static str, now: u64) -> Self {
        Self::new("stale", Some(reason), detail, now)
    }
    fn same(&self, other: &Self) -> bool {
        self.status == other.status && self.reason == other.reason && self.detail == other.detail
    }
    fn payload(&self, provider: Provider, profile: &str) -> Value {
        let profile = profile.trim();
        let selector = if profile.is_empty() || profile == "default" {
            String::new()
        } else {
            format!("--profile '{}' ", profile.replace('\'', "'\\''"))
        };
        let command = if provider == Provider::Nous {
            format!("hermes-agent {selector}portal")
        } else {
            format!("hermes-agent {selector}dashboard")
        };
        let mut row = json!({"provider": provider.slug(), "provider_label": provider.label(), "status": self.status,
            "cli_command": command, "checked_at": self.checked_at});
        if let Some(reason) = self.reason {
            row["reason"] = json!(reason);
        }
        if !self.detail.is_empty() {
            row["detail"] = json!(self.detail);
        }
        if !profile.is_empty() && profile != "default" {
            row["profile"] = json!(profile);
        }
        row
    }
}

#[derive(Default)]
struct Slot {
    health: Option<Health>,
    fingerprint: Option<String>,
    observed_access: Option<String>,
    rejected_access: Option<String>,
    revision: u64,
    last_proactive: Option<Instant>,
}
struct Shared {
    slots: Mutex<[Slot; 3]>,
    verification: [tokio::sync::Mutex<()>; 3],
}
fn shared_for(home: &Path) -> Arc<Shared> {
    static REGISTRY: OnceLock<Mutex<BTreeMap<PathBuf, Arc<Shared>>>> = OnceLock::new();
    let mut entries = lock(REGISTRY.get_or_init(|| Mutex::new(BTreeMap::new())));
    entries
        .entry(home.to_path_buf())
        .or_insert_with(|| {
            Arc::new(Shared {
                slots: Mutex::new(std::array::from_fn(|_| Slot::default())),
                verification: std::array::from_fn(|_| tokio::sync::Mutex::new(())),
            })
        })
        .clone()
}

/// Exact-401 hook. The supplied home must be the same resolved path used by
/// `ProviderAuthMonitor::new`. No disk I/O, plaintext retention, or notification
/// callback occurs here; the gateway observes the changed payload on its next poll.
pub(crate) fn report_unauthorized_digest(home: &Path, provider: &str, access_digest: &str) {
    let Some(provider) = Provider::parse(provider) else {
        return;
    };
    if access_digest.len() != 64 || !access_digest.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return;
    }
    let shared = shared_for(home);
    let mut slots = lock(&shared.slots);
    let slot = &mut slots[provider.index()];
    if slot
        .observed_access
        .as_deref()
        .is_some_and(|observed| observed != access_digest)
    {
        return;
    }
    slot.rejected_access = Some(access_digest.to_owned());
    slot.revision = slot.revision.wrapping_add(1);
    publish(
        slot,
        Health::stale("api_rejected_401", REJECTED, unix_now()),
        false,
    );
}

fn publish(slot: &mut Slot, health: Health, force: bool) -> Health {
    if !force
        && let Some(previous) = &slot.health
        && previous.same(&health)
    {
        return previous.clone();
    }
    slot.health = Some(health.clone());
    health
}

// Plaintext is restricted to one read/check operation, never the monitor cache.
struct Grant {
    access: String,
    refresh: bool,
    expiry: Option<u64>,
    terminal: bool,
}
struct Inspection {
    fingerprint: String,
    grant: Result<Option<Grant>, ()>,
}
impl Grant {
    fn due(&self, now: u64) -> bool {
        self.expiry
            .is_none_or(|expiry| expiry <= now.saturating_add(PROACTIVE_INTERVAL.as_secs()))
    }
    fn health(&self, provider: Provider, now: u64) -> Health {
        if self.terminal {
            return Health::stale("refresh_rejected", REJECTED, now);
        }
        if self.access.is_empty() {
            return Health::stale(
                "missing_tokens",
                "No usable OAuth access token was found. Sign in again.",
                now,
            );
        }
        match self.expiry {
            Some(expiry) if expiry > now => Health::healthy(now),
            Some(_) if provider == Provider::Anthropic => {
                Health::stale("expired_no_refresh", ANTHROPIC_RENEWAL_UNAVAILABLE, now)
            }
            Some(_) => Health::stale("expired_no_refresh", EXPIRED, now),
            None => Health::stale("probe_unreachable", UNREACHABLE, now),
        }
    }
}
fn field<'a>(row: &'a Value, snake: &str, camel: &str) -> Option<&'a str> {
    let tokens = row.get("tokens").filter(|tokens| tokens.is_object());
    [
        tokens.and_then(|tokens| tokens.get(snake)),
        tokens.and_then(|tokens| tokens.get(camel)),
        row.get(snake),
        row.get(camel),
    ]
    .into_iter()
    .flatten()
    .filter_map(Value::as_str)
    .map(str::trim)
    .find(|value| !value.is_empty())
}
fn expiry(row: &Value, access: &str) -> Option<u64> {
    for key in ["expires_at_ms", "expiresAt", "expires_at", "expiresAtMs"] {
        let value = row.get(key).or_else(|| row.get("tokens")?.get(key));
        if let Some(value) = value {
            let milliseconds = matches!(key, "expires_at_ms" | "expiresAt" | "expiresAtMs");
            if let Some(number) = value
                .as_f64()
                .filter(|number| number.is_finite() && *number > 0.0)
            {
                let seconds = if milliseconds {
                    number / 1000.0
                } else {
                    number
                };
                return Some(seconds as u64);
            }
            if let Some(text) = value.as_str()
                && let Some(epoch) = hermes_store::portability::parse_iso8601_epoch(text)
                    .filter(|epoch| epoch.is_finite() && *epoch > 0.0)
            {
                return Some(epoch as u64);
            }
        }
    }
    token_claims(access).and_then(|claims| claims["exp"].as_u64())
}
fn material(row: &Value) -> Value {
    let mut result = serde_json::Map::new();
    for key in [
        "id",
        "access_token",
        "accessToken",
        "refresh_token",
        "refreshToken",
        "id_token",
        "expires_at",
        "expiresAt",
        "expires_at_ms",
        "expiresAtMs",
        "auth_type",
        "auth_method",
        "source",
        "last_status",
        "last_auth_error",
    ] {
        if let Some(value) = row.get(key) {
            result.insert(key.to_owned(), value.clone());
        }
    }
    if let Some(tokens) = row.get("tokens") {
        result.insert("tokens".to_owned(), material(tokens));
    }
    Value::Object(result)
}
fn grant(row: &Value) -> Grant {
    let access = field(row, "access_token", "accessToken")
        .unwrap_or_default()
        .to_owned();
    let refresh = field(row, "refresh_token", "refreshToken").is_some();
    let expiry = expiry(row, &access);
    let terminal =
        row["last_auth_error"]["relogin_required"] == true || row["last_status"] == "dead";
    Grant {
        access,
        refresh,
        expiry,
        terminal,
    }
}

/// Same no-follow/nonblocking platform flags as the qualified profile-file readers.
/// Failing to open a credential file never becomes an empty/healthy credential.
fn read_json(path: &Path) -> Result<Option<Value>, ()> {
    let metadata = match std::fs::symlink_metadata(path) {
        Ok(metadata) if metadata.is_file() && !metadata.file_type().is_symlink() => metadata,
        Ok(_) => return Err(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(_) => return Err(()),
    };
    if metadata.len() > MAX_AUTH_BYTES {
        return Err(());
    }
    let file = hermes_store::portability::open_backup_source(path).map_err(|_| ())?;
    let mut bytes = Vec::new();
    file.take(MAX_AUTH_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| ())?;
    if bytes.len() as u64 > MAX_AUTH_BYTES {
        return Err(());
    }
    let value: Value = serde_json::from_slice(&bytes).map_err(|_| ())?;
    if !value.is_object() {
        return Err(());
    }
    Ok(Some(value))
}
fn inspect(home: &Path, now: u64) -> [Inspection; 3] {
    let auth = read_json(&home.join("auth.json"));
    let anthropic = read_json(&home.join(".anthropic_oauth.json"));
    std::array::from_fn(|index| {
        let provider = Provider::ALL[index];
        let singleton = if provider == Provider::Anthropic {
            anthropic
                .as_ref()
                .map_err(|_| ())
                .map(|value| value.as_ref())
        } else {
            Ok(None)
        };
        let evaluated = (|| {
            let singleton = singleton?;
            if singleton.is_none() && auth.is_err() {
                return Err(());
            }
            let store = auth.as_ref().ok().and_then(|value| value.as_ref());
            if store
                .and_then(|store| store.get("providers"))
                .is_some_and(|providers| !providers.is_object() && !providers.is_null())
            {
                return Err(());
            }
            let primary = store
                .and_then(|store| store.get("providers")?.get(provider.slug()))
                .filter(|row| row.is_object());
            if provider == Provider::Nous
                && primary.is_some_and(|row| row["auth_method"] == "anonymous")
            {
                return Ok((Vec::new(), None));
            }
            let pool = store
                .and_then(|store| store.get("credential_pool")?.get(provider.slug()))
                .and_then(Value::as_array);
            let mut candidates: Vec<&Value> = pool
                .into_iter()
                .flatten()
                .filter(|row| row["auth_type"] == "oauth" && row["source"] != "claude_code")
                .collect();
            if let Some(primary) = primary.filter(|row| {
                field(row, "access_token", "accessToken").is_some()
                    || field(row, "refresh_token", "refreshToken").is_some()
                    || row.get("last_auth_error").is_some()
            }) {
                candidates.insert(0, primary);
            }
            if let Some(singleton) = singleton {
                candidates.insert(0, singleton);
            }
            let selected = if singleton.is_some() {
                singleton
            } else {
                candidates
                    .iter()
                    .copied()
                    .find(|row| {
                        let current = grant(row);
                        current.terminal
                    })
                    .or_else(|| {
                        candidates.iter().copied().find(|row| {
                            let current = grant(row);
                            !current.access.is_empty()
                                && current.expiry.is_some_and(|expiry| expiry > now)
                        })
                    })
                    .or_else(|| candidates.first().copied())
            };
            Ok((
                candidates
                    .iter()
                    .map(|row| material(row))
                    .collect::<Vec<_>>(),
                selected.map(grant),
            ))
        })();
        match evaluated {
            Ok((rows, grant)) => Inspection {
                fingerprint: digest(&Value::Array(rows).to_string()),
                grant: Ok(grant),
            },
            Err(()) => Inspection {
                fingerprint: String::new(),
                grant: Err(()),
            },
        }
    })
}

fn observe(slot: &mut Slot, provider: Provider, inspection: &Inspection, now: u64) -> Health {
    let grant = match &inspection.grant {
        Ok(grant) => grant,
        Err(()) => {
            // Even an identical file must be evaluated again after read recovery.
            slot.fingerprint = None;
            return publish(
                slot,
                if slot.rejected_access.is_some() {
                    slot.health
                        .clone()
                        .unwrap_or_else(|| Health::stale("api_rejected_401", REJECTED, now))
                } else {
                    Health::stale("probe_unreachable", STORAGE_UNAVAILABLE, now)
                },
                false,
            );
        }
    };
    let access = grant
        .as_ref()
        .filter(|grant| !grant.access.is_empty())
        .map(|grant| digest(&grant.access));
    let changed = slot.fingerprint.as_deref() != Some(inspection.fingerprint.as_str())
        || slot.observed_access != access;
    if changed {
        slot.fingerprint = Some(inspection.fingerprint.clone());
        slot.observed_access = access.clone();
        slot.revision = slot.revision.wrapping_add(1);
    }
    if slot
        .rejected_access
        .as_ref()
        .is_some_and(|rejected| Some(rejected) != access.as_ref())
    {
        slot.rejected_access = None;
        slot.revision = slot.revision.wrapping_add(1);
    }
    if slot.rejected_access.is_some() {
        return slot.health.clone().unwrap_or_else(|| {
            publish(
                slot,
                Health::stale("api_rejected_401", REJECTED, now),
                false,
            )
        });
    }
    if !changed && let Some(health) = &slot.health {
        let expired = grant
            .as_ref()
            .and_then(|grant| grant.expiry)
            .is_some_and(|expiry| expiry <= now);
        if health.status != "healthy" || !expired {
            return health.clone();
        }
    }
    publish(
        slot,
        grant.as_ref().map_or_else(
            || Health::new("absent", None, "", now),
            |grant| grant.health(provider, now),
        ),
        false,
    )
}

/// OAuth health for exactly one resolved profile home. Construction does no I/O;
/// use the same home path for the transport's unauthorized-digest hook.
pub struct ProviderAuthMonitor {
    home: PathBuf,
    profile: String,
    shared: Arc<Shared>,
    backend: Arc<dyn HealthBackend>,
    clock: Arc<dyn HealthClock>,
}
impl ProviderAuthMonitor {
    pub fn new(home: PathBuf, profile: String) -> Self {
        Self::with_components(
            home,
            profile,
            Arc::new(QualifiedBackend),
            Arc::new(SystemClock),
        )
    }
    fn with_components(
        home: PathBuf,
        profile: String,
        backend: Arc<dyn HealthBackend>,
        clock: Arc<dyn HealthClock>,
    ) -> Self {
        let shared = shared_for(&home);
        Self {
            home,
            profile,
            shared,
            backend,
            clock,
        }
    }
    async fn read(&self) -> Result<[Inspection; 3], String> {
        let home = self.home.clone();
        let now = self.clock.unix();
        tokio::task::spawn_blocking(move || inspect(&home, now))
            .await
            .map_err(|_| "provider authentication inspection is unavailable".to_owned())
    }
    pub async fn snapshot(&self) -> Result<Vec<Value>, String> {
        let inspections = self.read().await?;
        for provider in Provider::ALL {
            let index = provider.index();
            let now = self.clock.unix();
            let monotonic = self.clock.monotonic();
            let (attempt, revision) = {
                let mut slots = lock(&self.shared.slots);
                let slot = &mut slots[index];
                observe(slot, provider, &inspections[index], now);
                let scheduled = slot.last_proactive.is_none_or(|previous| {
                    monotonic.saturating_duration_since(previous) >= PROACTIVE_INTERVAL
                });
                let due = inspections[index]
                    .grant
                    .as_ref()
                    .ok()
                    .and_then(|grant| grant.as_ref())
                    .is_some_and(|grant| !grant.terminal && grant.refresh && grant.due(now));
                let attempt = scheduled
                    && due
                    && provider != Provider::Anthropic
                    && slot.rejected_access.is_none();
                if attempt {
                    slot.last_proactive = Some(monotonic);
                }
                (attempt, slot.revision)
            };
            if attempt && let Ok(_guard) = self.shared.verification[index].try_lock() {
                if lock(&self.shared.slots)[index].revision != revision {
                    continue;
                }
                if let Ok(Some(grant)) = &inspections[index].grant {
                    let result = self
                        .backend
                        .renew(&self.home, provider, &grant.access, false)
                        .await;
                    self.finish(
                        provider,
                        revision,
                        result.map(|access| (access, Probe::Accepted)),
                        false,
                    )
                    .await?;
                }
            }
        }
        let slots = lock(&self.shared.slots);
        Ok(Provider::ALL
            .into_iter()
            .filter_map(|provider| {
                slots[provider.index()]
                    .health
                    .as_ref()
                    .filter(|health| health.status != "absent")
                    .map(|health| health.payload(provider, &self.profile))
            })
            .collect())
    }
    pub async fn refresh(&self, raw_provider: &str) -> Result<Value, String> {
        let provider =
            Provider::parse(raw_provider).ok_or_else(|| "unsupported OAuth provider".to_owned())?;
        let _guard = self.shared.verification[provider.index()].lock().await;
        let inspections = self.read().await?;
        let now = self.clock.unix();
        let revision = {
            let mut slots = lock(&self.shared.slots);
            observe(
                &mut slots[provider.index()],
                provider,
                &inspections[provider.index()],
                now,
            );
            slots[provider.index()].revision
        };
        let result = match &inspections[provider.index()].grant {
            Err(()) => Err(AuthFailure::Transient),
            Ok(None) => {
                return Ok(Health::new("absent", None, "", now).payload(provider, &self.profile));
            }
            Ok(Some(grant)) if provider == Provider::Anthropic && grant.due(now) => {
                Err(AuthFailure::Unsupported)
            }
            Ok(Some(grant)) if (grant.due(now) || provider == Provider::Nous) && grant.refresh => {
                match self
                    .backend
                    .renew(&self.home, provider, &grant.access, true)
                    .await
                {
                    Ok(access) => {
                        let probe = if provider == Provider::Nous {
                            Probe::Accepted
                        } else {
                            self.backend.probe(provider, &access).await
                        };
                        Ok((access, probe))
                    }
                    Err(error) => Err(error),
                }
            }
            Ok(Some(grant))
                if grant.access.is_empty() || grant.due(now) || provider == Provider::Nous =>
            {
                Err(AuthFailure::Transient)
            }
            Ok(Some(grant)) => Ok((
                grant.access.clone(),
                self.backend.probe(provider, &grant.access).await,
            )),
        };
        self.finish(provider, revision, result, true).await
    }
    async fn finish(
        &self,
        provider: Provider,
        revision: u64,
        result: Result<(String, Probe), AuthFailure>,
        explicit: bool,
    ) -> Result<Value, String> {
        let latest = self.read().await?;
        let now = self.clock.unix();
        let mut slots = lock(&self.shared.slots);
        let slot = &mut slots[provider.index()];
        if slot.revision != revision {
            let health = slot
                .health
                .clone()
                .unwrap_or_else(|| Health::stale("probe_unreachable", UNREACHABLE, now));
            return Ok(health.payload(provider, &self.profile));
        }
        // A failed exchange belongs to the login that initiated it. A
        // replacement on disk need not have reached the polling loop yet.
        let inspection = &latest[provider.index()];
        if result.is_err()
            && (inspection.grant.is_err()
                || slot.fingerprint.as_deref() != Some(inspection.fingerprint.as_str()))
        {
            return Ok(observe(slot, provider, inspection, now).payload(provider, &self.profile));
        }
        let health = match result {
            Ok((access, probe)) => {
                let current = latest[provider.index()]
                    .grant
                    .as_ref()
                    .ok()
                    .and_then(|grant| grant.as_ref());
                if current.is_none_or(|grant| grant.access != access) {
                    observe(slot, provider, &latest[provider.index()], now)
                } else {
                    slot.fingerprint = Some(latest[provider.index()].fingerprint.clone());
                    slot.observed_access = Some(digest(&access));
                    match probe {
                        Probe::Accepted if explicit => {
                            slot.rejected_access = None;
                            Health::healthy(now)
                        }
                        Probe::Accepted => current.map_or_else(
                            || Health::stale("probe_unreachable", UNREACHABLE, now),
                            |grant| grant.health(provider, now),
                        ),
                        Probe::Rejected => {
                            slot.rejected_access = Some(digest(&access));
                            Health::stale("api_rejected_401", REJECTED, now)
                        }
                        Probe::Unknown => Health::stale("probe_unreachable", UNREACHABLE, now),
                    }
                }
            }
            Err(AuthFailure::Unsupported) => {
                Health::stale("expired_no_refresh", ANTHROPIC_RENEWAL_UNAVAILABLE, now)
            }
            Err(AuthFailure::Rejected) => Health::stale("refresh_rejected", REJECTED, now),
            Err(AuthFailure::Transient) => Health::stale("probe_unreachable", UNREACHABLE, now),
        };
        slot.revision = slot.revision.wrapping_add(1);
        let health = publish(slot, health, explicit);
        Ok(health.payload(provider, &self.profile))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

    const NOW: u64 = 2_000_000_000;

    struct TestClock {
        base: Instant,
        seconds: AtomicU64,
    }
    impl TestClock {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                base: Instant::now(),
                seconds: AtomicU64::new(0),
            })
        }
        fn advance(&self, seconds: u64) {
            self.seconds.fetch_add(seconds, Ordering::SeqCst);
        }
    }
    impl HealthClock for TestClock {
        fn unix(&self) -> u64 {
            NOW + self.seconds.load(Ordering::SeqCst)
        }
        fn monotonic(&self) -> Instant {
            self.base + Duration::from_secs(self.seconds.load(Ordering::SeqCst))
        }
    }

    enum Renewal {
        Token(&'static str),
        Error(AuthFailure),
    }
    struct TestBackend {
        renewals: Mutex<VecDeque<Renewal>>,
        probes: Mutex<VecDeque<Probe>>,
        renew_count: AtomicUsize,
        probe_count: AtomicUsize,
        on_probe: Mutex<Option<Box<dyn FnOnce() + Send>>>,
    }
    impl TestBackend {
        fn new(renewals: Vec<Renewal>, probes: Vec<Probe>) -> Arc<Self> {
            Arc::new(Self {
                renewals: Mutex::new(renewals.into()),
                probes: Mutex::new(probes.into()),
                renew_count: AtomicUsize::new(0),
                probe_count: AtomicUsize::new(0),
                on_probe: Mutex::new(None),
            })
        }
    }
    #[async_trait::async_trait]
    impl HealthBackend for TestBackend {
        async fn renew(
            &self,
            home: &Path,
            provider: Provider,
            _access: &str,
            _force: bool,
        ) -> Result<String, AuthFailure> {
            self.renew_count.fetch_add(1, Ordering::SeqCst);
            tokio::task::yield_now().await;
            let next = self
                .renewals
                .lock()
                .unwrap()
                .pop_front()
                .expect("unexpected renewal");
            match next {
                Renewal::Error(error) => Err(error),
                Renewal::Token(access) => {
                    write_state(home, provider.slug(), access, NOW + 3600, true);
                    Ok(access.to_owned())
                }
            }
        }
        async fn probe(&self, _provider: Provider, _access: &str) -> Probe {
            self.probe_count.fetch_add(1, Ordering::SeqCst);
            let callback = self.on_probe.lock().unwrap().take();
            if let Some(callback) = callback {
                callback();
            }
            self.probes
                .lock()
                .unwrap()
                .pop_front()
                .expect("unexpected active probe")
        }
    }

    fn write_state(home: &Path, provider: &str, access: &str, expires: u64, refresh: bool) {
        let mut row = json!({"access_token": access, "expires_at": expires});
        if refresh {
            row["refresh_token"] = json!("refresh-secret");
        }
        std::fs::write(
            home.join("auth.json"),
            json!({"providers": {provider: row}}).to_string(),
        )
        .unwrap();
    }
    fn monitor(
        home: &Path,
        backend: Arc<TestBackend>,
        clock: Arc<TestClock>,
    ) -> ProviderAuthMonitor {
        ProviderAuthMonitor::with_components(home.to_path_buf(), "alpha".to_owned(), backend, clock)
    }
    fn row(rows: &[Value], provider: &str) -> Value {
        rows.iter()
            .find(|row| row["provider"] == provider)
            .cloned()
            .expect("provider status")
    }
    fn rejected(home: &Path, provider: &str, access: &str) {
        report_unauthorized_digest(
            home,
            provider,
            &hermes_cron::delegate::sha256_hex(access.as_bytes()),
        );
    }

    #[tokio::test]
    async fn auth_health_delayed_failure_follows_latest_profile_state() {
        for status in ["absent", "healthy"] {
            let home = tempfile::tempdir().expect("profile");
            let monitor = monitor(
                home.path(),
                TestBackend::new(vec![], vec![]),
                TestClock::new(),
            );
            write_state(home.path(), "openai-codex", "old", NOW + 600, false);
            monitor.snapshot().await.expect("initial");
            let revision = lock(&monitor.shared.slots)[Provider::Codex.index()].revision;
            if status == "healthy" {
                write_state(home.path(), "openai-codex", "new", NOW + 700, false);
            } else {
                std::fs::write(home.path().join("auth.json"), "{}").expect("fixture logout");
            }
            let item = monitor
                .finish(Provider::Codex, revision, Err(AuthFailure::Rejected), true)
                .await
                .expect("current login");
            assert_eq!(item["status"], status);
        }
    }

    #[test]
    fn auth_health_recovery_commands_accept_serving_expiry_formats() {
        for value in [json!(2_100_000_000_000_u64), json!(2_100_000_000_000.5)] {
            let row = json!({"accessToken":"fixture","expiresAt":value});
            assert_eq!(
                grant(&row).health(Provider::Anthropic, NOW).status,
                "healthy"
            );
        }
    }

    #[test]
    fn auth_health_recovery_commands_use_supported_rust_entrypoints() {
        for provider in Provider::ALL {
            let row = Health::healthy(NOW).payload(provider, "work");
            let command = if provider == Provider::Nous {
                "portal"
            } else {
                "dashboard"
            };
            assert_eq!(
                row["cli_command"],
                format!("hermes-agent --profile 'work' {command}")
            );
        }
    }

    #[tokio::test]
    async fn auth_health_refresh_requires_canonical_provider_before_work() {
        let home = tempfile::tempdir().expect("profile");
        let monitor = monitor(
            home.path(),
            TestBackend::new(vec![], vec![]),
            TestClock::new(),
        );
        for alias in ["codex", "claude"] {
            assert!(monitor.refresh(alias).await.is_err());
        }
    }

    #[tokio::test]
    async fn auth_health_expiry_and_recovery_do_not_need_a_new_login_file() {
        let home = tempfile::tempdir().expect("profile");
        let clock = TestClock::new();
        let monitor = monitor(home.path(), TestBackend::new(vec![], vec![]), clock.clone());
        write_state(
            home.path(),
            "openai-codex",
            "fixture-value",
            NOW + 30,
            false,
        );
        let path = home.path().join("auth.json");
        let original = std::fs::read(&path).expect("profile login");
        assert_eq!(
            row(&monitor.snapshot().await.unwrap(), "openai-codex")["status"],
            "healthy"
        );
        clock.advance(31);
        assert_eq!(
            row(&monitor.snapshot().await.unwrap(), "openai-codex")["reason"],
            "expired_no_refresh"
        );
        std::fs::write(&path, b"{").expect("corrupt fixture");
        assert_eq!(
            row(&monitor.snapshot().await.unwrap(), "openai-codex")["reason"],
            "probe_unreachable"
        );
        std::fs::write(&path, original).expect("restore fixture");
        assert_eq!(
            row(&monitor.snapshot().await.unwrap(), "openai-codex")["reason"],
            "expired_no_refresh"
        );
    }

    #[tokio::test]
    async fn auth_health_absent_profiles_are_empty_and_never_borrow_another_home() {
        let a = tempfile::tempdir().unwrap();
        let b = tempfile::tempdir().unwrap();
        let backend = TestBackend::new(vec![], vec![]);
        let clock = TestClock::new();
        let first = monitor(a.path(), backend.clone(), clock.clone());
        let other = monitor(b.path(), backend.clone(), clock);
        assert!(first.snapshot().await.unwrap().is_empty());
        write_state(
            a.path(),
            "openai-codex",
            "access-alpha-secret",
            NOW + 3600,
            true,
        );
        let snapshot = first.snapshot().await.unwrap();
        assert_eq!(snapshot.len(), 1);
        assert_eq!(snapshot[0]["status"], "healthy");
        assert_eq!(snapshot[0]["profile"], "alpha");
        assert!(
            snapshot[0]["cli_command"]
                .as_str()
                .unwrap()
                .contains("--profile")
        );
        assert!(
            !serde_json::to_string(&snapshot)
                .unwrap()
                .contains("access-alpha-secret")
        );
        assert!(other.snapshot().await.unwrap().is_empty());
        assert_eq!(backend.renew_count.load(Ordering::SeqCst), 0);
        assert_eq!(backend.probe_count.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn auth_health_deduplicates_stats_but_reacts_to_material_credential_changes() {
        let home = tempfile::tempdir().unwrap();
        write_state(
            home.path(),
            "openai-codex",
            "access-old-secret",
            NOW + 3600,
            true,
        );
        let clock = TestClock::new();
        let monitor = monitor(home.path(), TestBackend::new(vec![], vec![]), clock.clone());
        let first = monitor.snapshot().await.unwrap();
        clock.advance(2);
        assert_eq!(monitor.snapshot().await.unwrap(), first);
        rejected(home.path(), "openai-codex", "access-old-secret");
        let stale = row(&monitor.snapshot().await.unwrap(), "openai-codex");
        assert_eq!(stale["reason"], "api_rejected_401");
        let path = home.path().join("auth.json");
        let mut store: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        store["providers"]["openai-codex"]["request_count"] = json!(99);
        std::fs::write(&path, store.to_string()).unwrap();
        assert_eq!(
            row(&monitor.snapshot().await.unwrap(), "openai-codex"),
            stale
        );
        write_state(
            home.path(),
            "openai-codex",
            "access-new-secret",
            NOW + 3600,
            true,
        );
        assert_eq!(
            row(&monitor.snapshot().await.unwrap(), "openai-codex")["status"],
            "healthy"
        );
        rejected(home.path(), "openai-codex", "access-old-secret");
        assert_eq!(
            row(&monitor.snapshot().await.unwrap(), "openai-codex")["status"],
            "healthy"
        );
    }

    #[tokio::test]
    async fn auth_health_proactive_refresh_is_singleflight_and_waits_120_seconds_after_transient_failure()
     {
        let home = tempfile::tempdir().unwrap();
        write_state(home.path(), "nous", "access-expired-secret", NOW - 1, true);
        let backend = TestBackend::new(
            vec![
                Renewal::Error(AuthFailure::Transient),
                Renewal::Token("access-renewed-secret"),
            ],
            vec![],
        );
        let clock = TestClock::new();
        let monitor = monitor(home.path(), backend.clone(), clock.clone());
        let (a, b) = tokio::join!(monitor.snapshot(), monitor.snapshot());
        assert!(a.is_ok() && b.is_ok());
        assert_eq!(backend.renew_count.load(Ordering::SeqCst), 1);
        assert_ne!(
            row(&monitor.snapshot().await.unwrap(), "nous")["status"],
            "healthy"
        );
        clock.advance(119);
        monitor.snapshot().await.unwrap();
        assert_eq!(backend.renew_count.load(Ordering::SeqCst), 1);
        clock.advance(1);
        assert_eq!(
            row(&monitor.snapshot().await.unwrap(), "nous")["status"],
            "healthy"
        );
        assert_eq!(backend.renew_count.load(Ordering::SeqCst), 2);
        assert_eq!(backend.probe_count.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn auth_health_manual_verification_preserves_rejections_until_verified_and_cannot_erase_a_new_401()
     {
        let home = tempfile::tempdir().unwrap();
        write_state(
            home.path(),
            "openai-codex",
            "access-current-secret",
            NOW + 3600,
            false,
        );
        let backend = TestBackend::new(
            vec![],
            vec![Probe::Unknown, Probe::Accepted, Probe::Accepted],
        );
        let monitor = monitor(home.path(), backend.clone(), TestClock::new());
        monitor.snapshot().await.unwrap();
        rejected(home.path(), "openai-codex", "access-current-secret");
        assert_eq!(
            monitor.refresh("openai-codex").await.unwrap()["reason"],
            "probe_unreachable"
        );
        assert_ne!(
            row(&monitor.snapshot().await.unwrap(), "openai-codex")["status"],
            "healthy"
        );
        assert_eq!(
            monitor.refresh("openai-codex").await.unwrap()["status"],
            "healthy"
        );
        let callback_home = home.path().to_path_buf();
        *backend.on_probe.lock().unwrap() = Some(Box::new(move || {
            rejected(&callback_home, "openai-codex", "access-current-secret")
        }));
        let result = monitor.refresh("openai-codex").await.unwrap();
        assert_eq!(result["reason"], "api_rejected_401");
        assert_eq!(backend.probe_count.load(Ordering::SeqCst), 3);
    }

    #[tokio::test]
    async fn auth_health_anthropic_excludes_borrowed_tokens_and_names_unsupported_due_renewal() {
        let home = tempfile::tempdir().unwrap();
        std::fs::write(home.path().join("auth.json"), json!({"credential_pool": {"anthropic": [
            {"auth_type": "oauth", "source": "claude_code", "access_token": "borrowed-secret", "expires_at_ms": (NOW + 3600) * 1000}
        ]}}).to_string()).unwrap();
        let backend = TestBackend::new(vec![], vec![]);
        let monitor = monitor(home.path(), backend.clone(), TestClock::new());
        assert!(monitor.snapshot().await.unwrap().is_empty());
        std::fs::write(home.path().join(".anthropic_oauth.json"), json!({
            "accessToken": "anthropic-expired-secret", "refreshToken": "anthropic-refresh-secret", "expiresAt": (NOW - 1) * 1000
        }).to_string()).unwrap();
        let result = row(&monitor.snapshot().await.unwrap(), "anthropic");
        assert_eq!(result["status"], "stale");
        assert!(
            result["detail"]
                .as_str()
                .unwrap()
                .contains("renewal is unavailable")
        );
        assert_eq!(backend.renew_count.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn auth_health_storage_failures_and_unknown_providers_do_not_leak_or_invent_health() {
        let home = tempfile::tempdir().unwrap();
        std::fs::write(
            home.path().join("auth.json"),
            "secret-that-must-not-leak {broken",
        )
        .unwrap();
        let monitor = monitor(
            home.path(),
            TestBackend::new(vec![], vec![]),
            TestClock::new(),
        );
        let result = monitor.snapshot().await.unwrap();
        assert!(!result.is_empty());
        assert!(result.iter().all(|row| row["status"] != "healthy"));
        assert!(
            !serde_json::to_string(&result)
                .unwrap()
                .contains("secret-that-must-not-leak")
        );
        let error = monitor.refresh("secret-provider-name").await.unwrap_err();
        assert!(!error.contains("secret-provider-name"));
    }
}
