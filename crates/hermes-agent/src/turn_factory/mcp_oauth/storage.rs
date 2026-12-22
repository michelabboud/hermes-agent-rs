//! MCP OAuth token storage and refresh (plan 08 D4b), ported
//! from upstream `tools/mcp/auth/storage.py`
//! (`HermesTokenStorage`, `_get_token_dir`, `_safe_filename`,
//! the refresh fence) and `tools/mcp/auth/coordinator.py`
//! (`_RefreshCompletedByPeer` single-flight adoption, issuer
//! enforcement on the refresh token).
//!
//! Records live under `<profile>/mcp-tokens/` (owner-only
//! directory, `0600` files, symlink refusal on every path).
//! Rust records use a sanitized stem plus a stable sha256
//! suffix over the exact resource/issuer/client binding and
//! carry the Python-compatible keys `access_token`,
//! `refresh_token`, `token_type`, `expires_at`,
//! `hermes_issuer`, plus `hermes_resource` and
//! `hermes_client_id`. Python legacy files
//! (`<safe-server>.json`) are adopted only when their
//! recorded `hermes_issuer` matches the discovered issuer;
//! a legacy record lacking that provenance is left
//! byte-for-byte and requires one reauthorization.
//!
//! Refresh is serialized per record across callers and
//! processes by an exclusive file lock held across the whole
//! read → POST → persist sequence, with a re-read under the
//! lock: a caller that waited adopts the peer's rotated pair
//! instead of burning the old refresh token a second time.
//! Replacement publishes atomically (same-directory temp +
//! rename at `0600`) only after the token response fully
//! validates; an omitted `refresh_token` preserves the prior
//! one (RFC 6749 §6) and `invalid_grant` maps to an
//! authorization-required failure with the dead record
//! removed. Token material travels in `SecretString`s and
//! never appears in `Debug` output or error strings.

use std::fs::{File, OpenOptions};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use hermes_config::atomic_write_with_mode;
use hermes_media::{HttpBody, HttpRequest, HttpTransport};
use hermes_providers::oauth_pkce::{ExposeSecret, SecretString};
use serde_json::{Map, Value};

use super::{
    DestPolicy, HostResolver, MAX_METADATA_BYTES, ServerBinding, issuers_match, parse_url,
    pinned_resolutions_for, system_host_resolver, token_resource_param, trim_trailing_slashes,
    validated_endpoint,
};

/// Token directory name under the profile (upstream
/// `_TOKEN_DIR_NAME`).
const TOKEN_DIR_NAME: &str = "mcp-tokens";
/// Freshness skew in seconds: a token expiring within this
/// window is refreshed instead of sent (plan 08 D4b).
pub(crate) const FRESHNESS_SKEW_SECS: f64 = 120.0;
/// How long a refresh waits for the per-record fence before
/// failing closed (upstream `_REFRESH_FENCE_TIMEOUT_SECONDS`).
const REFRESH_LOCK_TIMEOUT: Duration = Duration::from_secs(60);
/// Poll interval while waiting for the refresh fence.
const REFRESH_LOCK_POLL: Duration = Duration::from_millis(25);
/// Byte cap on one stored token record (records are small;
/// anything larger is refused rather than parsed).
const MAX_TOKEN_FILE_BYTES: u64 = 256 * 1024;
/// Failure prefix for a dead or missing grant: the caller
/// must reauthorize (D5a). Carries no credential material.
const AUTHORIZATION_REQUIRED: &str = "mcp OAuth authorization required";

/// Current epoch time in fractional seconds (the `expires_at`
/// scale Python records use).
pub(crate) fn epoch_secs() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs_f64())
        .unwrap_or(0.0)
}

fn secret(value: &str) -> SecretString {
    SecretString::new(value.to_owned().into_boxed_str())
}

/// Sanitize a server name for use as a filename stem,
/// ported from upstream `_safe_filename`: word characters
/// and hyphens keep, everything else becomes `_`, underscores
/// stripped from the ends, capped at 128 chars, empty →
/// `default`.
fn safe_filename(name: &str) -> String {
    let cleaned: String = name
        .chars()
        .map(|ch| {
            if ch.is_alphanumeric() || ch == '_' || ch == '-' {
                ch
            } else {
                '_'
            }
        })
        .collect();
    let truncated: String = cleaned.trim_matches('_').chars().take(128).collect();
    if truncated.is_empty() {
        "default".to_owned()
    } else {
        truncated
    }
}

/// File stem for a Rust record (D4b): the sanitized server
/// name plus a stable collision-resistant suffix over the
/// exact resource/issuer/client binding, so two sanitized
/// names that collide (or truncation twins) never share a
/// file, and a changed binding names a different file.
fn bound_stem(binding: &ServerBinding) -> String {
    let material = format!(
        "{}\0{}\0{}",
        binding.metadata.resource, binding.metadata.issuer, binding.client_id
    );
    let suffix: String = hermes_cron::delegate::sha256_hex(material.as_bytes())
        .chars()
        .take(16)
        .collect();
    format!("{}-{suffix}", safe_filename(&binding.server_name))
}

/// Percent-encode one form component (RFC 3986 unreserved
/// set kept verbatim; everything else `%XX`).
fn percent_encode(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for byte in value.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' => {
                out.push(byte as char);
            }
            _ => out.push_str(&format!("%{byte:02X}")),
        }
    }
    out
}

/// Encode ordered form fields as an
/// `application/x-www-form-urlencoded` body.
fn form_encode(fields: &[(&str, String)]) -> String {
    fields
        .iter()
        .map(|(name, value)| format!("{}={}", percent_encode(name), percent_encode(value)))
        .collect::<Vec<_>>()
        .join("&")
}

/// One bound token record. `Debug` redacts both tokens; the
/// binding fields (issuer, resource, client id) are not
/// secret and stay visible for diagnosis.
struct StoredTokens {
    access_token: SecretString,
    refresh_token: Option<SecretString>,
    token_type: String,
    expires_at: Option<f64>,
    issuer: String,
    resource: String,
    client_id: String,
    /// File this record was loaded from: a Rust bound record
    /// or an adopted Python legacy file. Removed when the
    /// grant is dead (`invalid_grant`).
    source_path: PathBuf,
}

impl StoredTokens {
    /// Fresh when no expiry was issued or the expiry is more
    /// than the skew ahead of `now`.
    fn is_fresh(&self, now: f64) -> bool {
        self.expires_at
            .is_none_or(|expires| expires > now + FRESHNESS_SKEW_SECS)
    }

    /// Whether two records carry the same token generation
    /// (access and refresh both equal) — the peer-rotation
    /// test under the refresh fence.
    fn same_generation(&self, other: &StoredTokens) -> bool {
        self.access_token.expose_secret() == other.access_token.expose_secret()
            && self
                .refresh_token
                .as_ref()
                .map(|token| token.expose_secret())
                == other
                    .refresh_token
                    .as_ref()
                    .map(|token| token.expose_secret())
    }
}

impl std::fmt::Debug for StoredTokens {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StoredTokens")
            .field("access_token", &"[redacted]")
            .field(
                "refresh_token",
                &self.refresh_token.as_ref().map(|_| "[redacted]"),
            )
            .field("token_type", &self.token_type)
            .field("expires_at", &self.expires_at)
            .field("issuer", &self.issuer)
            .field("resource", &self.resource)
            .field("client_id", &self.client_id)
            .finish_non_exhaustive()
    }
}

/// Outcome of loading the record bound to one
/// [`ServerBinding`]: a usable record, or nothing usable
/// (absent, corrupt, mismatched binding, or unprovenanced
/// legacy) — the record's bytes are left untouched either
/// way. Hard refusals (symlinks, unreadable storage) are
/// `Err` instead: fail closed, never fall back to sending
/// whatever bytes happen to be reachable.
enum LoadOutcome {
    Bound(StoredTokens),
    Unusable,
}

/// Finite numeric JSON value as `f64` (bools and strings are
/// not numbers here; Python records write plain floats).
fn number_value(value: Option<&Value>) -> Option<f64> {
    value
        .and_then(Value::as_f64)
        .filter(|number| number.is_finite())
}

/// Non-empty trimmed string field.
fn doc_text<'a>(doc: &'a Value, key: &str) -> Option<&'a str> {
    doc.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
}

fn doc_secret(doc: &Value, key: &str) -> Option<SecretString> {
    doc.get(key)
        .and_then(Value::as_str)
        .filter(|text| !text.is_empty())
        .map(secret)
}

fn doc_token_type(doc: &Value) -> String {
    doc_text(doc, "token_type").unwrap_or("Bearer").to_owned()
}

/// Parse one Rust bound record, requiring the exact binding
/// (resource, issuer, client) it was stored under. Any
/// mismatch or missing field refuses the record (`None`) —
/// the file's bytes are never modified by a refusal.
fn parse_bound_record(
    doc: &Value,
    binding: &ServerBinding,
    source_path: PathBuf,
) -> Option<StoredTokens> {
    let access_token = doc_secret(doc, "access_token")?;
    let issuer = doc_text(doc, "hermes_issuer")?;
    let resource = doc_text(doc, "hermes_resource")?;
    let client_id = doc_text(doc, "hermes_client_id")?;
    if trim_trailing_slashes(resource) != trim_trailing_slashes(&binding.metadata.resource)
        || !issuers_match(issuer, &binding.metadata.issuer)
        || client_id != binding.client_id
    {
        return None;
    }
    Some(StoredTokens {
        access_token,
        refresh_token: doc_secret(doc, "refresh_token"),
        token_type: doc_token_type(doc),
        expires_at: number_value(doc.get("expires_at")),
        issuer: issuer.to_owned(),
        resource: resource.to_owned(),
        client_id: client_id.to_owned(),
        source_path,
    })
}

/// Parse one Python legacy record. Safe binding can be
/// established only when the file records `hermes_issuer`
/// provenance matching the discovered issuer (the file stem
/// already binds the server name, and the resource/client
/// come from the current operator config + discovery): the
/// access token is then usable and refreshable at the
/// discovered issuer. Without matching provenance the record
/// is refused and its bytes left for one reauthorization.
fn parse_legacy_record(
    doc: &Value,
    binding: &ServerBinding,
    source_path: PathBuf,
) -> Option<StoredTokens> {
    let access_token = doc_secret(doc, "access_token")?;
    let issuer = doc_text(doc, "hermes_issuer")?;
    if !issuers_match(issuer, &binding.metadata.issuer) {
        return None;
    }
    let expires_at = number_value(doc.get("expires_at")).or_else(|| {
        // Legacy relative expiry (upstream `_rebase_expires_in`):
        // anchor `expires_in` at the file's modification time.
        let expires_in = number_value(doc.get("expires_in"))?;
        let modified = std::fs::metadata(&source_path)
            .ok()?
            .modified()
            .ok()?
            .duration_since(std::time::UNIX_EPOCH)
            .ok()?
            .as_secs_f64();
        Some(modified + expires_in)
    });
    Some(StoredTokens {
        access_token,
        refresh_token: doc_secret(doc, "refresh_token"),
        token_type: doc_token_type(doc),
        expires_at,
        issuer: binding.metadata.issuer.clone(),
        resource: binding.metadata.resource.clone(),
        client_id: binding.client_id.clone(),
        source_path,
    })
}

/// Serialize one Rust record with the Python-compatible keys
/// plus the exact resource and client binding.
fn record_json(
    access_token: &SecretString,
    refresh_token: Option<&SecretString>,
    token_type: &str,
    expires_at: Option<f64>,
    binding: &ServerBinding,
) -> Vec<u8> {
    let mut map = Map::new();
    map.insert(
        "access_token".to_owned(),
        Value::String(access_token.expose_secret().to_owned()),
    );
    if let Some(refresh_token) = refresh_token {
        map.insert(
            "refresh_token".to_owned(),
            Value::String(refresh_token.expose_secret().to_owned()),
        );
    }
    map.insert(
        "token_type".to_owned(),
        Value::String(token_type.to_owned()),
    );
    if let Some(expires_at) = expires_at.and_then(serde_json::Number::from_f64) {
        map.insert("expires_at".to_owned(), Value::Number(expires_at));
    }
    map.insert(
        "hermes_issuer".to_owned(),
        Value::String(binding.metadata.issuer.clone()),
    );
    map.insert(
        "hermes_resource".to_owned(),
        Value::String(binding.metadata.resource.clone()),
    );
    map.insert(
        "hermes_client_id".to_owned(),
        Value::String(binding.client_id.clone()),
    );
    serde_json::to_vec(&Value::Object(map)).unwrap_or_default()
}

/// Refuse a symlinked path anywhere in the token store: the
/// directory is owner-only, so a link there is never the
/// operator's own working file — it is a plant. Missing
/// paths pass (callers create them under the checked
/// parent).
fn refuse_symlink(path: &Path) -> Result<(), String> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => {
            Err("mcp token storage refused: symbolic link in token path".to_owned())
        }
        Ok(_) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(_) => Err("mcp token storage unavailable".to_owned()),
    }
}

/// The per-record refresh fence (upstream
/// `acquire_refresh_fence`): an exclusive advisory lock on a
/// `<record>.refresh.lock` sibling, held across the whole
/// read → POST → persist sequence so one refresh generation
/// is consumed by exactly one caller across threads and
/// processes. Separate opens conflict even inside one
/// process, so no in-process lock layer is needed. Dropping
/// the guard unlocks by closing the file.
struct RefreshLock {
    _file: File,
}

/// Profile-bound MCP OAuth token store (D4b): bound records
/// under `<profile>/mcp-tokens/`, refresh serialized per
/// record, publishing only fully-validated replacements.
/// Construction touches no files; the directory is created
/// (owner-only) on first write or refresh.
pub(crate) struct McpTokenStore {
    profile: PathBuf,
    http: Arc<dyn HttpTransport>,
    resolver: Arc<HostResolver>,
}

impl McpTokenStore {
    /// Store refreshing over `http` with system DNS pinning.
    pub(crate) fn new(profile: impl Into<PathBuf>, http: Arc<dyn HttpTransport>) -> Self {
        Self::with_resolver(profile, http, system_host_resolver())
    }

    /// [`Self::new`] with an injected DNS resolver (the test
    /// seam for [`HostResolver`]).
    pub(crate) fn with_resolver(
        profile: impl Into<PathBuf>,
        http: Arc<dyn HttpTransport>,
        resolver: Arc<HostResolver>,
    ) -> Self {
        Self {
            profile: profile.into(),
            http,
            resolver,
        }
    }

    /// `<profile>/mcp-tokens/`.
    pub(crate) fn token_dir(&self) -> PathBuf {
        self.profile.join(TOKEN_DIR_NAME)
    }

    /// The bound Rust record path for `binding`.
    pub(crate) fn token_path(&self, binding: &ServerBinding) -> PathBuf {
        self.token_dir()
            .join(format!("{}.json", bound_stem(binding)))
    }

    /// The Python legacy record path for `binding`'s server.
    fn legacy_path(&self, binding: &ServerBinding) -> PathBuf {
        self.token_dir()
            .join(format!("{}.json", safe_filename(&binding.server_name)))
    }

    /// The refresh-fence path for `binding`'s bound record
    /// (upstream `_refresh_lock_path` shape).
    fn lock_path(&self, binding: &ServerBinding) -> PathBuf {
        let mut path = self.token_path(binding).into_os_string();
        path.push(".refresh.lock");
        PathBuf::from(path)
    }

    /// Ensure the token directory exists owner-only,
    /// refusing a symlinked directory before and after
    /// creation (the directory holds only this store's
    /// files, so tightening its mode is the store's job).
    fn ensure_token_dir(&self) -> Result<PathBuf, String> {
        let dir = self.token_dir();
        refuse_symlink(&dir)?;
        std::fs::create_dir_all(&dir).map_err(|_| "mcp token storage unavailable".to_owned())?;
        refuse_symlink(&dir)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700))
                .map_err(|_| "mcp token storage unavailable".to_owned())?;
        }
        Ok(dir)
    }

    /// Read one JSON object file: `Ok(None)` when absent or
    /// unparseable (callers distinguish via existence where
    /// it matters), `Err` on symlink refusal, oversize, or
    /// unreadable storage — fail closed, never guess.
    fn read_json_object(&self, path: &Path) -> Result<Option<Value>, String> {
        refuse_symlink(path)?;
        let metadata = match std::fs::metadata(path) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(_) => return Err("mcp token storage unavailable".to_owned()),
        };
        if !metadata.is_file() {
            return Err("mcp token storage refused: not a regular file".to_owned());
        }
        if metadata.len() > MAX_TOKEN_FILE_BYTES {
            return Err("mcp token storage refused: record too large".to_owned());
        }
        let bytes = std::fs::read(path).map_err(|_| "mcp token storage unavailable".to_owned())?;
        match serde_json::from_slice::<Value>(&bytes) {
            Ok(doc @ Value::Object(_)) => Ok(Some(doc)),
            _ => Ok(None),
        }
    }

    /// Load the record usable at `binding`: the bound Rust
    /// record when its file exists (authoritative — a
    /// mismatched or corrupt Rust record refuses without
    /// falling back), else an adoptable Python legacy record.
    fn load_bound(&self, binding: &ServerBinding) -> Result<LoadOutcome, String> {
        refuse_symlink(&self.token_dir())?;
        let bound = self.token_path(binding);
        if let Some(doc) = self.read_json_object(&bound)? {
            return Ok(match parse_bound_record(&doc, binding, bound) {
                Some(record) => LoadOutcome::Bound(record),
                None => LoadOutcome::Unusable,
            });
        }
        if bound.exists() {
            return Ok(LoadOutcome::Unusable);
        }
        let legacy = self.legacy_path(binding);
        match self.read_json_object(&legacy)? {
            Some(doc) => Ok(match parse_legacy_record(&doc, binding, legacy) {
                Some(record) => LoadOutcome::Bound(record),
                None => LoadOutcome::Unusable,
            }),
            None => Ok(LoadOutcome::Unusable),
        }
    }

    /// Publish one bound record atomically at `0600` (temp
    /// file born at mode, fsync, rename; the previous record
    /// survives any failure). Callers hold the refresh fence.
    fn write_bound_record(
        &self,
        binding: &ServerBinding,
        access_token: &SecretString,
        refresh_token: Option<&SecretString>,
        token_type: &str,
        expires_at: Option<f64>,
    ) -> Result<(), String> {
        self.ensure_token_dir()?;
        let path = self.token_path(binding);
        refuse_symlink(&path)?;
        let bytes = record_json(access_token, refresh_token, token_type, expires_at, binding);
        atomic_write_with_mode(&path, &bytes, 0o600)
            .map_err(|_| "mcp token storage unavailable".to_owned())
    }

    /// Acquire the per-record fence, polling until the
    /// bounded patience expires. Acquisition failure raises:
    /// submitting a refresh token we are not certain we own
    /// is the defect class the fence exists to close, so
    /// proceeding unlocked is never an option.
    async fn acquire_refresh_lock(&self, binding: &ServerBinding) -> Result<RefreshLock, String> {
        self.ensure_token_dir()?;
        let path = self.lock_path(binding);
        refuse_symlink(&path)?;
        let mut options = OpenOptions::new();
        options.read(true).write(true).create(true).truncate(false);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            options.mode(0o600);
        }
        let file = options
            .open(&path)
            .map_err(|_| "mcp OAuth token refresh fence unavailable".to_owned())?;
        let deadline = Instant::now() + REFRESH_LOCK_TIMEOUT;
        loop {
            match file.try_lock() {
                Ok(()) => return Ok(RefreshLock { _file: file }),
                Err(std::fs::TryLockError::WouldBlock) => {
                    if Instant::now() >= deadline {
                        return Err(
                            "mcp OAuth token refresh fence unavailable (held by a peer)".to_owned()
                        );
                    }
                    tokio::time::sleep(REFRESH_LOCK_POLL).await;
                }
                Err(std::fs::TryLockError::Error(error))
                    if error.kind() == std::io::ErrorKind::Interrupted =>
                {
                    continue;
                }
                Err(std::fs::TryLockError::Error(_)) => {
                    return Err("mcp OAuth token refresh fence unavailable".to_owned());
                }
            }
        }
    }
}

/// A fully validated refresh response, ready to publish.
/// Nothing reaches this shape until every check in
/// `post_refresh` passed; replacement is atomic after it.
struct FreshTokens {
    access_token: SecretString,
    refresh_token: Option<SecretString>,
    token_type: String,
    expires_at: Option<f64>,
}

enum RefreshOutcome {
    Tokens(FreshTokens),
    /// The issuer rejected the refresh token itself: the
    /// grant is dead and one reauthorization is required.
    InvalidGrant,
}

impl McpTokenStore {
    /// Publish a freshly granted token set for `binding`
    /// (the D5a flow-completion seam): the write runs under
    /// the same per-record fence as refresh, so a completion
    /// can never interleave with a refresh generation. Only
    /// Bearer tokens are stored.
    pub(crate) async fn store(
        &self,
        binding: &ServerBinding,
        access_token: SecretString,
        refresh_token: Option<SecretString>,
        token_type: &str,
        expires_in: Option<u64>,
        now: f64,
    ) -> Result<(), String> {
        if access_token.expose_secret().is_empty() {
            return Err("mcp token storage refused: empty access token".to_owned());
        }
        let token_type = if token_type.trim().is_empty() {
            "Bearer"
        } else {
            token_type.trim()
        };
        if !token_type.eq_ignore_ascii_case("bearer") {
            return Err("mcp token storage refused: unsupported token type".to_owned());
        }
        let expires_at = expires_in.map(|seconds| now + seconds as f64);
        let _lock = self.acquire_refresh_lock(binding).await?;
        self.write_bound_record(
            binding,
            &access_token,
            refresh_token.as_ref(),
            token_type,
            expires_at,
        )
    }

    /// Resolve the bearer for `binding` at `now`: the stored
    /// access token when fresh, else one fenced refresh.
    /// `Ok(None)` when no usable bound record exists (never
    /// authorized, refused binding, or unprovenanced legacy)
    /// — the caller then sends no bearer. A bound record
    /// that is dead (expired or 401-rejected) without a
    /// usable refresh path is an error naming the required
    /// reauthorization, never a silent downgrade to
    /// unauthenticated or a stale token.
    pub(crate) async fn bearer_for(
        &self,
        binding: &ServerBinding,
        after_401: bool,
        now: f64,
    ) -> Result<Option<String>, String> {
        let record = match self.load_bound(binding)? {
            LoadOutcome::Bound(record) => record,
            LoadOutcome::Unusable => return Ok(None),
        };
        if !after_401 && record.is_fresh(now) {
            return Ok(Some(record.access_token.expose_secret().to_owned()));
        }
        if record.refresh_token.is_none() {
            return Err(format!(
                "{AUTHORIZATION_REQUIRED}: no refresh token is stored"
            ));
        }
        self.refresh(binding, record, now).await
    }

    /// One fenced refresh generation: hold the fence across
    /// re-read → POST → persist. A record rotated by a peer
    /// while this caller waited is adopted (fresh successor
    /// returned, no second POST); otherwise the newest
    /// record's refresh token is spent exactly once.
    async fn refresh(
        &self,
        binding: &ServerBinding,
        stale: StoredTokens,
        now: f64,
    ) -> Result<Option<String>, String> {
        let _lock = self.acquire_refresh_lock(binding).await?;
        let current = match self.load_bound(binding)? {
            LoadOutcome::Bound(record) => record,
            LoadOutcome::Unusable => {
                return Err(format!(
                    "{AUTHORIZATION_REQUIRED}: stored token record changed"
                ));
            }
        };
        if !current.same_generation(&stale) && current.is_fresh(now) {
            // Completed by a peer (upstream
            // `_RefreshCompletedByPeer`): adopt its pair.
            return Ok(Some(current.access_token.expose_secret().to_owned()));
        }
        let record = if current.same_generation(&stale) {
            stale
        } else {
            current
        };
        if record.refresh_token.is_none() {
            return Err(format!(
                "{AUTHORIZATION_REQUIRED}: no refresh token is stored"
            ));
        }
        match self.post_refresh(binding, &record, now).await? {
            RefreshOutcome::Tokens(fresh) => {
                self.write_bound_record(
                    binding,
                    &fresh.access_token,
                    fresh.refresh_token.as_ref(),
                    &fresh.token_type,
                    fresh.expires_at,
                )?;
                Ok(Some(fresh.access_token.expose_secret().to_owned()))
            }
            RefreshOutcome::InvalidGrant => {
                // A writer outside the fence may have rotated
                // between our read and POST; adopt a fresh
                // successor instead of clearing the session.
                if let LoadOutcome::Bound(again) = self.load_bound(binding)?
                    && !again.same_generation(&record)
                    && again.is_fresh(now)
                {
                    return Ok(Some(again.access_token.expose_secret().to_owned()));
                }
                // The grant is dead server-side: remove the
                // record it came from so later calls do not
                // re-spend a burned token.
                let _ = std::fs::remove_file(&record.source_path);
                Err(format!("{AUTHORIZATION_REQUIRED}: refresh token rejected"))
            }
        }
    }

    /// POST one refresh grant to the discovered token
    /// endpoint (pinned DNS, capped body, no redirects —
    /// the transport refuses them) and fully validate the
    /// response before anything is published: a non-empty
    /// access token, Bearer type when stated, and a positive
    /// lifetime when stated. An omitted `refresh_token`
    /// preserves the prior one. Failures name the operation
    /// and status class only.
    async fn post_refresh(
        &self,
        binding: &ServerBinding,
        prior: &StoredTokens,
        now: f64,
    ) -> Result<RefreshOutcome, String> {
        let metadata = &binding.metadata;
        let invalid = "mcp OAuth token refresh failed (invalid response)";
        let endpoint = validated_endpoint(&metadata.token_endpoint)
            .ok_or_else(|| "mcp OAuth token refresh failed: invalid token endpoint".to_owned())?;
        let parsed = parse_url(&endpoint)
            .ok_or_else(|| "mcp OAuth token refresh failed: invalid token endpoint".to_owned())?;
        let policy = if parsed.has_loopback_literal_host() {
            DestPolicy::OwnerOrigin
        } else {
            DestPolicy::PublicOnly
        };
        let pins = pinned_resolutions_for(&parsed, policy, &*self.resolver)
            .await
            .map_err(|error| format!("mcp OAuth token refresh failed: {error}"))?;
        let prior_refresh = prior
            .refresh_token
            .as_ref()
            .expect("caller checked a refresh token exists")
            .expose_secret()
            .to_owned();
        let (resource_name, resource_value) = token_resource_param(metadata);
        let mut fields: Vec<(&str, String)> = vec![
            ("grant_type", "refresh_token".to_owned()),
            ("client_id", binding.client_id.clone()),
            (resource_name, resource_value),
            ("refresh_token", prior_refresh),
        ];
        if let Some(client_secret) = &binding.client_secret {
            fields.push(("client_secret", client_secret.expose_secret().to_owned()));
        }
        let req = HttpRequest {
            method: "POST".to_owned(),
            url: endpoint,
            headers: vec![("accept".to_owned(), "application/json".to_owned())],
            body: HttpBody::Bytes {
                data: form_encode(&fields).into_bytes(),
                content_type: "application/x-www-form-urlencoded".to_owned(),
            },
        };
        let resp = self
            .http
            .execute_pinned_limited(&req, pins, MAX_METADATA_BYTES)
            .await
            .map_err(|_| "mcp OAuth token refresh failed".to_owned())?;
        if resp.body.len() > MAX_METADATA_BYTES {
            return Err("mcp OAuth token refresh failed (response too large)".to_owned());
        }
        let doc: Value = match serde_json::from_slice::<Value>(&resp.body) {
            Ok(doc) if doc.is_object() => doc,
            _ => {
                return Err(if (200..300).contains(&resp.status) {
                    invalid.to_owned()
                } else {
                    format!("mcp OAuth token refresh failed (HTTP {})", resp.status)
                });
            }
        };
        if !(200..300).contains(&resp.status) {
            if doc.get("error").and_then(Value::as_str) == Some("invalid_grant") {
                return Ok(RefreshOutcome::InvalidGrant);
            }
            return Err(format!(
                "mcp OAuth token refresh failed (HTTP {})",
                resp.status
            ));
        }
        let access_token = doc_secret(&doc, "access_token").ok_or_else(|| invalid.to_owned())?;
        let token_type = doc_text(&doc, "token_type").unwrap_or("Bearer");
        if !token_type.eq_ignore_ascii_case("bearer") {
            return Err(invalid.to_owned());
        }
        let expires_at = match doc.get("expires_in") {
            None | Some(Value::Null) => None,
            Some(value) => {
                let seconds = value
                    .as_f64()
                    .filter(|seconds| seconds.is_finite() && *seconds > 0.0)
                    .ok_or_else(|| invalid.to_owned())?;
                Some(now + seconds)
            }
        };
        // RFC 6749 §6: no rotation in this response keeps
        // the prior refresh token alive (upstream carries
        // both the refresh token and the scope forward).
        let refresh_token = doc_secret(&doc, "refresh_token").or_else(|| {
            prior
                .refresh_token
                .as_ref()
                .map(|prior| secret(prior.expose_secret()))
        });
        Ok(RefreshOutcome::Tokens(FreshTokens {
            access_token,
            refresh_token,
            token_type: token_type.to_owned(),
            expires_at,
        }))
    }
}

#[cfg(test)]
mod tests {
    use std::net::IpAddr;
    use std::path::Path;
    use std::sync::{Arc, Mutex};

    use hermes_media::transport::PinnedResolutions;
    use hermes_media::{HttpBody, HttpRequest, HttpResponse, HttpTransport};
    use hermes_providers::oauth_pkce::SecretString;
    use serde_json::{Value, json};

    use super::*;
    use crate::turn_factory::mcp_oauth::discovery::OAuthMetadata;
    use crate::turn_factory::mcp_oauth::{HostResolver, ServerBinding};

    const RESOURCE: &str = "https://mcp.example.com/mcp";
    const ISSUER: &str = "https://auth.example.com";
    const TOKEN_ENDPOINT: &str = "https://auth.example.com/token";
    const CLIENT_ID: &str = "client-1";
    const NOW: f64 = 1_700_000_000.0;

    fn metadata(resource: &str, issuer: &str) -> OAuthMetadata {
        OAuthMetadata {
            resource: resource.to_owned(),
            issuer: issuer.to_owned(),
            advertised_issuer: issuer.to_owned(),
            authorization_endpoint: "https://auth.example.com/authorize".to_owned(),
            token_endpoint: TOKEN_ENDPOINT.to_owned(),
            registration_endpoint: None,
            scopes: Vec::new(),
        }
    }

    fn binding(resource: &str, issuer: &str) -> ServerBinding {
        ServerBinding::new("srv", metadata(resource, issuer), CLIENT_ID, None)
    }

    fn secret(value: &str) -> SecretString {
        SecretString::new(value.to_owned().into_boxed_str())
    }

    fn json_response(status: u16, body: Value) -> HttpResponse {
        HttpResponse {
            status,
            headers: vec![("content-type".to_owned(), "application/json".to_owned())],
            body: serde_json::to_vec(&body).unwrap(),
        }
    }

    fn form_body(req: &HttpRequest) -> String {
        match &req.body {
            HttpBody::Bytes { data, .. } => String::from_utf8_lossy(data).into_owned(),
            other => panic!("token request must be a form body, got {other:?}"),
        }
    }

    type TokenHandler = Arc<dyn Fn(&HttpRequest) -> HttpResponse + Send + Sync>;

    #[derive(Default)]
    struct FakeTokenTransport {
        requests: Mutex<Vec<HttpRequest>>,
        handler: Mutex<Option<TokenHandler>>,
    }

    impl FakeTokenTransport {
        fn new(handler: impl Fn(&HttpRequest) -> HttpResponse + Send + Sync + 'static) -> Self {
            Self {
                requests: Mutex::new(Vec::new()),
                handler: Mutex::new(Some(Arc::new(handler))),
            }
        }

        fn lookup(&self, req: &HttpRequest) -> hermes_media::Result<HttpResponse> {
            self.requests.lock().unwrap().push(req.clone());
            let handler = self.handler.lock().unwrap().clone();
            Ok(handler.map_or_else(
                || json_response(400, json!({"error": "invalid_grant"})),
                |handler| handler(req),
            ))
        }

        fn request_count(&self) -> usize {
            self.requests.lock().unwrap().len()
        }

        fn bodies(&self) -> Vec<String> {
            self.requests
                .lock()
                .unwrap()
                .iter()
                .map(|req| match &req.body {
                    HttpBody::Bytes { data, .. } => String::from_utf8_lossy(data).into_owned(),
                    _ => String::new(),
                })
                .collect()
        }
    }

    #[async_trait::async_trait]
    impl HttpTransport for FakeTokenTransport {
        async fn execute(&self, req: &HttpRequest) -> hermes_media::Result<HttpResponse> {
            self.lookup(req)
        }

        async fn execute_pinned(
            &self,
            req: &HttpRequest,
            _resolutions: PinnedResolutions,
        ) -> hermes_media::Result<HttpResponse> {
            self.lookup(req)
        }
    }

    fn fake_resolver() -> Arc<HostResolver> {
        Arc::new(|_host: String| {
            Box::pin(async move { Ok(vec!["93.184.216.34".parse::<IpAddr>().unwrap()]) })
        })
    }

    fn store_with(profile: &Path, fake: Arc<FakeTokenTransport>) -> McpTokenStore {
        McpTokenStore::with_resolver(profile, fake, fake_resolver())
    }

    async fn seed(
        store: &McpTokenStore,
        binding: &ServerBinding,
        access: &str,
        refresh: &str,
        expires_in: Option<u64>,
        now: f64,
    ) {
        store
            .store(
                binding,
                secret(access),
                Some(secret(refresh)),
                "Bearer",
                expires_in,
                now,
            )
            .await
            .expect("seed tokens");
    }

    fn read_record(path: &Path) -> Value {
        serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
    }

    #[tokio::test]
    async fn mcp_refresh_single_flight_preserves_rotated_token() {
        let dir = tempfile::tempdir().expect("tempdir");
        let fake = Arc::new(FakeTokenTransport::new(|req| {
            let body = form_body(req);
            assert!(body.contains("grant_type=refresh_token"), "{body}");
            assert!(body.contains("client_id=client-1"), "{body}");
            assert!(
                body.contains("resource=https%3A%2F%2Fmcp.example.com%2Fmcp"),
                "{body}"
            );
            if body.contains("refresh_token=R1") {
                json_response(
                    200,
                    json!({
                        "access_token": "A2",
                        "refresh_token": "R2",
                        "token_type": "Bearer",
                        "expires_in": 3600,
                    }),
                )
            } else {
                json_response(400, json!({"error": "invalid_grant"}))
            }
        }));
        let store = Arc::new(store_with(dir.path(), fake.clone()));
        let b = binding(RESOURCE, ISSUER);
        // Expired access token holding refresh token R1.
        seed(&store, &b, "A1", "R1", Some(10), NOW - 1000.0).await;

        let (first, second) = tokio::join!(
            store.bearer_for(&b, false, NOW),
            store.bearer_for(&b, false, NOW)
        );
        assert_eq!(first.expect("first caller").as_deref(), Some("A2"));
        assert_eq!(second.expect("second caller").as_deref(), Some("A2"));
        assert_eq!(
            fake.bodies().len(),
            1,
            "exactly one refresh POST may consume R1: {:?}",
            fake.bodies()
        );

        let record = read_record(&store.token_path(&b));
        assert_eq!(record["access_token"], "A2");
        assert_eq!(
            record["refresh_token"], "R2",
            "the rotated token must survive the second caller"
        );
        assert_eq!(record["hermes_issuer"], ISSUER);
        assert_eq!(record["hermes_resource"], RESOURCE);
        assert_eq!(record["hermes_client_id"], CLIENT_ID);
    }

    #[tokio::test]
    async fn mcp_refresh_preserves_prior_refresh_token_when_omitted() {
        let dir = tempfile::tempdir().expect("tempdir");
        let fake = Arc::new(FakeTokenTransport::new(|req| {
            let body = form_body(req);
            if body.contains("refresh_token=R2") {
                json_response(
                    200,
                    json!({
                        "access_token": "A3",
                        "token_type": "Bearer",
                        "expires_in": 3600,
                    }),
                )
            } else {
                json_response(400, json!({"error": "invalid_grant"}))
            }
        }));
        let store = store_with(dir.path(), fake.clone());
        let b = binding(RESOURCE, ISSUER);
        seed(&store, &b, "A2", "R2", Some(10), NOW - 1000.0).await;

        let bearer = store
            .bearer_for(&b, false, NOW)
            .await
            .expect("refresh succeeds");
        assert_eq!(bearer.as_deref(), Some("A3"));
        let record = read_record(&store.token_path(&b));
        assert_eq!(record["access_token"], "A3");
        assert_eq!(
            record["refresh_token"], "R2",
            "an omitted refresh_token keeps the prior one"
        );
    }

    #[tokio::test]
    async fn mcp_tokens_refuse_changed_origin_or_issuer() {
        let dir = tempfile::tempdir().expect("tempdir");
        let fake = Arc::new(FakeTokenTransport::default());
        let store = store_with(dir.path(), fake.clone());
        let b = binding(RESOURCE, ISSUER);
        seed(&store, &b, "GOOD", "R1", Some(3600), NOW).await;
        assert_eq!(
            store
                .bearer_for(&b, false, NOW)
                .await
                .expect("fresh bearer")
                .as_deref(),
            Some("GOOD")
        );

        let path = store.token_path(&b);
        let bytes_before = std::fs::read(&path).expect("record bytes");
        let changed_resource = binding("https://other.example.com/mcp", ISSUER);
        assert_eq!(
            store
                .bearer_for(&changed_resource, false, NOW)
                .await
                .expect("refusal is not an error")
                .as_deref(),
            None,
            "a changed resource origin must not receive the old bearer"
        );
        let changed_issuer = binding(RESOURCE, "https://evil.example.com");
        assert_eq!(
            store
                .bearer_for(&changed_issuer, true, NOW)
                .await
                .expect("refusal is not an error")
                .as_deref(),
            None,
            "a changed issuer must not receive the old bearer or its refresh token"
        );
        let changed_client =
            ServerBinding::new("srv", metadata(RESOURCE, ISSUER), "client-2", None);
        assert_eq!(
            store
                .bearer_for(&changed_client, false, NOW)
                .await
                .expect("refusal is not an error")
                .as_deref(),
            None,
            "a changed client binding must not receive the old bearer"
        );
        assert_eq!(fake.request_count(), 0, "no refresh POST may fire");
        assert_eq!(
            std::fs::read(&path).expect("record bytes after"),
            bytes_before,
            "refused records keep their bytes"
        );

        // Python legacy records: usable only when the issuer
        // provenance in the file matches the discovered issuer.
        let dir2 = tempfile::tempdir().expect("tempdir2");
        let store2 = store_with(dir2.path(), fake.clone());
        let legacy_path = dir2.path().join("mcp-tokens").join("srv.json");
        std::fs::create_dir_all(legacy_path.parent().expect("parent")).expect("legacy dir");
        std::fs::write(
            &legacy_path,
            json!({
                "access_token": "LEGACY",
                "refresh_token": "LR1",
                "token_type": "Bearer",
                "expires_at": NOW + 3600.0,
                "hermes_issuer": ISSUER,
            })
            .to_string(),
        )
        .expect("legacy write");
        assert_eq!(
            store2
                .bearer_for(&b, false, NOW)
                .await
                .expect("legacy bearer")
                .as_deref(),
            Some("LEGACY"),
            "a legacy record with matching issuer provenance is adopted"
        );

        let unprovenanced = json!({
            "access_token": "LEGACY2",
            "refresh_token": "LR1",
            "token_type": "Bearer",
            "expires_at": NOW + 3600.0,
        })
        .to_string();
        std::fs::write(&legacy_path, &unprovenanced).expect("legacy rewrite");
        assert_eq!(
            store2
                .bearer_for(&b, false, NOW)
                .await
                .expect("refusal is not an error")
                .as_deref(),
            None,
            "a legacy record without issuer provenance requires reauthorization"
        );
        assert_eq!(
            std::fs::read_to_string(&legacy_path).expect("legacy bytes after"),
            unprovenanced,
            "an unprovenanced legacy record keeps its bytes"
        );

        let wrong_issuer = json!({
            "access_token": "LEGACY3",
            "refresh_token": "LR1",
            "token_type": "Bearer",
            "expires_at": NOW + 3600.0,
            "hermes_issuer": "https://someone-else.example.com",
        })
        .to_string();
        std::fs::write(&legacy_path, &wrong_issuer).expect("legacy rewrite 2");
        assert_eq!(
            store2
                .bearer_for(&b, true, NOW)
                .await
                .expect("refusal is not an error")
                .as_deref(),
            None,
            "a legacy record for another issuer is refused"
        );
        assert_eq!(
            std::fs::read_to_string(&legacy_path).expect("legacy bytes after 2"),
            wrong_issuer
        );
        assert_eq!(fake.request_count(), 0, "still no refresh POST may fire");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn mcp_storage_0600_and_symlink_refusal() {
        use std::os::unix::fs::PermissionsExt as _;

        let dir = tempfile::tempdir().expect("tempdir");
        let fake = Arc::new(FakeTokenTransport::default());
        let store = store_with(dir.path(), fake.clone());
        let b = binding(RESOURCE, ISSUER);
        seed(&store, &b, "GOOD", "R1", Some(3600), NOW).await;

        let path = store.token_path(&b);
        assert_eq!(
            std::fs::metadata(&path)
                .expect("record metadata")
                .permissions()
                .mode()
                & 0o777,
            0o600,
            "token file must be owner-only"
        );
        assert_eq!(
            std::fs::metadata(path.parent().expect("token dir"))
                .expect("dir metadata")
                .permissions()
                .mode()
                & 0o777,
            0o700,
            "token directory must be owner-only"
        );

        // A symlinked token file is refused, never read through
        // or written through.
        let victim = dir.path().join("victim.txt");
        std::fs::write(&victim, "sentinel").expect("victim write");
        std::fs::remove_file(&path).expect("remove record");
        std::os::unix::fs::symlink(&victim, &path).expect("symlink record");
        let err = store
            .bearer_for(&b, false, NOW)
            .await
            .expect_err("symlinked record must refuse");
        assert!(err.contains("refused"), "{err}");
        assert_eq!(
            std::fs::read_to_string(&victim).expect("victim bytes"),
            "sentinel"
        );
        assert!(
            store
                .store(&b, secret("X"), None, "Bearer", Some(3600), NOW)
                .await
                .is_err(),
            "storing through a symlink must refuse"
        );
        assert_eq!(
            std::fs::read_to_string(&victim).expect("victim bytes after store"),
            "sentinel"
        );

        // A symlinked token directory is refused the same way.
        let dir2 = tempfile::tempdir().expect("tempdir2");
        let real = dir2.path().join("real-tokens");
        std::fs::create_dir_all(&real).expect("real dir");
        std::os::unix::fs::symlink(&real, dir2.path().join("mcp-tokens")).expect("symlink dir");
        let store2 = store_with(dir2.path(), fake);
        assert!(
            store2
                .store(&b, secret("X"), None, "Bearer", Some(3600), NOW)
                .await
                .is_err(),
            "storing under a symlinked token dir must refuse"
        );
        assert!(
            real.read_dir().expect("real dir listing").next().is_none(),
            "nothing may be written through the directory symlink"
        );
    }
}
