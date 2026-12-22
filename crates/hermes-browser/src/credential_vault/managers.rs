//! External password-manager adapters (Plan 08 G2d): 1Password (`op` CLI)
//! and Bitwarden (`bw` CLI) behind [`super::CredentialVaultBackend`].
//!
//! Ported from Python `agent/vault_backends/onepassword.py`
//! (`OnePasswordLoginBackend`), `bitwarden.py`
//! (`BitwardenLoginBackend`), `unlock.py` (per-profile session tokens with
//! generation fencing and a 30-minute idle TTL) and `base.py`
//! (`run_with_stdin_secret` / `run_with_secret_env`).
//!
//! Secret-channel rules (the G2d core contract):
//!
//! * The 1Password master password reaches `op signin --raw` on stdin only.
//! * The Bitwarden master password reaches `bw unlock` only in the child's
//!   `HERMES_BW_MASTER` env var (bw rejects a piped password). Neither
//!   password ever appears in argv, in this process's environment, in an
//!   error, or on disk.
//! * Service-account / Connect settings for 1Password are caller-injected
//!   secret material ([`OnePasswordSecrets`]) — this module never reads
//!   them from the environment or files. The child env is `env_clear` plus
//!   an allowlist filtered from the caller's snapshot (or, with no
//!   snapshot, the allowlisted non-secret keys of the process env, exactly
//!   as Python reads its allowlist), plus the auth entries above.
//! * Session tokens live in process memory only, keyed by
//!   (profile scope, backend), expire after 30 idle minutes, and a lock
//!   fences any unlock still in flight via a generation counter. A
//!   locked/session-expired CLI answer invalidates the token; there is no
//!   implicit relaunch and no password retry.
//! * Resolution is restricted to handles returned by this profile's own
//!   metadata listing; a handle nothing listed is refused before any
//!   secret read.
//!
//! Trait note: [`super::CredentialVaultBackend`] has no `unlock` or
//! `resolve_otp` method (Python's backend contract carries both, plus
//! G2c's `VaultBackend` trait in hermes-tools). The adapters therefore
//! expose those as inherent methods ([`OnePasswordLoginBackend::unlock`],
//! [`OnePasswordLoginBackend::resolve_otp`], and the Bitwarden twins);
//! the trait's `resolve` maps to Python's password-only payload. The
//! wiring lane adapts the inherent methods onto its backend trait. OTP
//! codes minted here are current codes, not TOTP seeds, so they are not
//! stuffed into `VaultSecret`'s `otp_secret` seed field.

use super::{
    CredentialVaultBackend, CredentialVaultError, VaultItemMeta, VaultKind, VaultSecret,
    normalize_origin,
};
use secrecy::{ExposeSecret, SecretString};
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap};
use std::ffi::OsString;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant};

/// Env var `op` itself reads for a service-account token. The config key
/// names where the *profile* keeps that value; the child always sees it
/// under this literal name (Python `OnePasswordLoginBackend._env`).
pub const OP_SERVICE_ACCOUNT_TOKEN_ENV: &str = "OP_SERVICE_ACCOUNT_TOKEN";
/// Child-only env var carrying the Bitwarden master password to
/// `bw unlock --passwordenv` (Python `BitwardenLoginBackend.unlock`).
pub const BW_MASTER_ENV: &str = "HERMES_BW_MASTER";
/// Non-secret child-env allowlist for `op`, from Python
/// `secret_sources.onepassword._OP_ENV_ALLOWLIST` minus the Connect and
/// token names: those come only from injected secrets, never the env.
/// `OP_ACCOUNT` stays allowlisted; a configured account overwrites it.
pub const OP_ENV_ALLOWLIST: [&str; 13] = [
    "PATH",
    "HOME",
    "USERPROFILE",
    "APPDATA",
    "LOCALAPPDATA",
    "SystemRoot",
    "TMPDIR",
    "TMP",
    "TEMP",
    "XDG_CONFIG_HOME",
    "XDG_RUNTIME_DIR",
    "OP_CONFIG_DIR",
    "OP_ACCOUNT",
];
/// Non-secret child-env allowlist for `bw`, from Python
/// `bitwarden.py:_ENV_KEEP`.
pub const BW_ENV_KEEP: [&str; 11] = [
    "PATH",
    "HOME",
    "USERPROFILE",
    "APPDATA",
    "LOCALAPPDATA",
    "SystemRoot",
    "TMPDIR",
    "TMP",
    "TEMP",
    "XDG_CONFIG_HOME",
    "BITWARDENCLI_APPDATA_DIR",
];
/// Per-call wall-clock budget, from Python `_TIMEOUT = 30.0` in both
/// backends.
const CLI_TIMEOUT: Duration = Duration::from_secs(30);
/// Cap per output stream. Python's `subprocess.run(capture_output=True)`
/// is unbounded; the Rust port caps (A1 style) and kills past the cap.
const MAX_CLI_OUTPUT_BYTES: usize = 8 * 1024 * 1024;
/// Idle session-token TTL, from Python `unlock.py:_IDLE_TTL_S`.
const SESSION_IDLE_TTL: Duration = Duration::from_secs(30 * 60);
/// Error-detail truncation, from Python's `[:200]` scrubbed-stderr caps.
const MAX_ERROR_CHARS: usize = 200;

// ── config ────────────────────────────────────────────────────────────────

/// `vault.onepassword` config (non-secret). `enabled: None` mirrors
/// Python's zero-config detection: an installed `op` is a login source
/// unless the user opted out with `enabled: false`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize)]
pub struct OnePasswordConfig {
    #[serde(default)]
    pub enabled: Option<bool>,
    /// Pinned `op` binary; empty resolves via `PATH`. A pinned but
    /// missing/non-executable path never falls back to `PATH` (Python
    /// `find_op`).
    #[serde(default)]
    pub binary_path: String,
    /// `OP_ACCOUNT` shorthand; empty is the default account.
    #[serde(default)]
    pub account: String,
    /// Name of the profile-secrets key holding the service-account token
    /// value. This module never reads that key itself; the wiring lane
    /// resolves it from `ProfileSecrets` and injects the value via
    /// [`OnePasswordSecrets`]. Empty means `OP_SERVICE_ACCOUNT_TOKEN`.
    #[serde(default)]
    pub service_account_token_env: String,
}

impl OnePasswordConfig {
    /// Name the caller should resolve the service-account token under.
    pub fn effective_service_account_token_env(&self) -> &str {
        if self.service_account_token_env.is_empty() {
            OP_SERVICE_ACCOUNT_TOKEN_ENV
        } else {
            &self.service_account_token_env
        }
    }

    /// Python `base.is_enabled("onepassword")`: false only on an explicit
    /// opt-out or a missing CLI.
    pub fn is_enabled(&self) -> bool {
        self.enabled != Some(false)
            && self
                .resolve_binary(std::env::var_os("PATH").as_ref())
                .is_some()
    }

    fn resolve_binary(&self, path_var: Option<&OsString>) -> Option<PathBuf> {
        resolve_binary(&self.binary_path, "op", true, path_var)
    }
}

/// `vault.bitwarden` config (non-secret).
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize)]
pub struct BitwardenConfig {
    #[serde(default)]
    pub enabled: Option<bool>,
    /// Pinned `bw` binary; empty resolves via `PATH`.
    #[serde(default)]
    pub binary_path: String,
}

impl BitwardenConfig {
    /// Python `base.is_enabled("bitwarden")`.
    pub fn is_enabled(&self) -> bool {
        self.enabled != Some(false)
            && self
                .resolve_binary(std::env::var_os("PATH").as_ref())
                .is_some()
    }

    fn resolve_binary(&self, path_var: Option<&OsString>) -> Option<PathBuf> {
        resolve_binary(&self.binary_path, "bw", false, path_var)
    }
}

/// Caller-injected 1Password secret material, resolved by the wiring
/// lane from the profile's `ProfileSecrets` snapshot (this crate cannot
/// depend on that type). Empty/absent values are treated as unset,
/// matching Python's `get_secret(...) or ""`.
#[derive(Default)]
pub struct OnePasswordSecrets {
    pub service_account_token: Option<SecretString>,
    pub connect_host: Option<String>,
    pub connect_token: Option<SecretString>,
}

impl std::fmt::Debug for OnePasswordSecrets {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OnePasswordSecrets")
            .field(
                "service_account_token",
                &self.service_account_token.is_some(),
            )
            .field(
                "connect_host",
                &self.connect_host.as_deref().map(|_| "<set>"),
            )
            .field("connect_token", &self.connect_token.is_some())
            .finish()
    }
}

fn resolve_binary(
    binary_path: &str,
    name: &str,
    require_executable: bool,
    path_var: Option<&OsString>,
) -> Option<PathBuf> {
    if !binary_path.is_empty() {
        let pinned = PathBuf::from(binary_path);
        let usable = pinned.is_file() && (!require_executable || is_executable(&pinned));
        return usable.then_some(pinned);
    }
    let path_var = path_var?;
    for dir in std::env::split_paths(path_var) {
        let candidate = dir.join(name);
        if candidate.is_file() && is_executable(&candidate) {
            return Some(candidate);
        }
    }
    None
}

#[cfg(unix)]
fn is_executable(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt as _;
    path.metadata()
        .map(|m| m.permissions().mode() & 0o111 != 0)
        .unwrap_or(false)
}

#[cfg(not(unix))]
fn is_executable(path: &Path) -> bool {
    path.is_file()
}

// ── session-token store (Python unlock.py) ───────────────────────────────

struct SessionEntry {
    token: SecretString,
    last_used: Instant,
}

#[derive(Default)]
struct SessionStoreInner {
    tokens: HashMap<(String, String), SessionEntry>,
    generations: HashMap<(String, String), u64>,
}

static SESSION_STORE: LazyLock<Mutex<SessionStoreInner>> =
    LazyLock::new(|| Mutex::new(SessionStoreInner::default()));

fn store_guard() -> std::sync::MutexGuard<'static, SessionStoreInner> {
    SESSION_STORE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Snapshot the lock generation before spawning an unlock CLI.
fn session_begin(profile: &str, backend: &str) -> u64 {
    let inner = store_guard();
    inner
        .generations
        .get(&(profile.to_string(), backend.to_string()))
        .copied()
        .unwrap_or(0)
}

/// Commit an unlock token; refused (and dropped) when a lock landed
/// since `session_begin` bumped the generation.
fn session_commit(profile: &str, backend: &str, token: SecretString, generation: u64) -> bool {
    let mut inner = store_guard();
    let key = (profile.to_string(), backend.to_string());
    if inner.generations.get(&key).copied().unwrap_or(0) != generation {
        return false;
    }
    inner.tokens.insert(
        key,
        SessionEntry {
            token,
            last_used: Instant::now(),
        },
    );
    true
}

/// Live token for a real manager call; `touch` refreshes the idle TTL.
/// Expired tokens are dropped here (Python drops them on a timer; the
/// observable boundary — no use after 30 idle minutes — is the same).
fn session_live(profile: &str, backend: &str, touch: bool) -> Option<SecretString> {
    let mut inner = store_guard();
    let key = (profile.to_string(), backend.to_string());
    let expired = inner
        .tokens
        .get(&key)
        .is_some_and(|entry| entry.last_used.elapsed() > SESSION_IDLE_TTL);
    if expired {
        inner.tokens.remove(&key);
        return None;
    }
    let entry = inner.tokens.get_mut(&key)?;
    if touch {
        entry.last_used = Instant::now();
    }
    Some(entry.token.clone())
}

fn session_is_unlocked(profile: &str, backend: &str) -> bool {
    session_live(profile, backend, false).is_some()
}

/// Forget the token and fence in-flight unlocks by bumping the
/// generation, even when no token is currently held.
fn session_lock(profile: &str, backend: &str) {
    let mut guard = store_guard();
    let key = (profile.to_string(), backend.to_string());
    guard.tokens.remove(&key);
    *guard.generations.entry(key).or_insert(0) += 1;
}

// ── bounded subprocess (A1 style, synchronous) ───────────────────────────

struct CliRun {
    success: bool,
    stdout: Vec<u8>,
    stderr: Vec<u8>,
}

/// Drain one stream to EOF, keeping at most cap+1 bytes but counting
/// (and discarding) the rest so a chatty child never blocks on a full
/// pipe while the cap is enforced after exit.
fn spawn_reader<R: Read + Send + 'static>(
    mut reader: R,
) -> std::thread::JoinHandle<(Vec<u8>, usize)> {
    std::thread::spawn(move || {
        let mut kept: Vec<u8> = Vec::new();
        let mut total: usize = 0;
        let mut chunk = [0u8; 8192];
        loop {
            match reader.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => {
                    total += n;
                    if kept.len() <= MAX_CLI_OUTPUT_BYTES {
                        let take = (MAX_CLI_OUTPUT_BYTES + 1 - kept.len()).min(n);
                        kept.extend_from_slice(&chunk[..take]);
                    }
                }
                Err(_) => break,
            }
        }
        (kept, total)
    })
}

/// Run a manager CLI with no shell, a scrubbed env, one deadline, and
/// capped streams — the synchronous form of A1's bounded capture
/// (tokio is not a default dependency of this crate). `stdin_data`
/// rides a writer thread (Python `run_with_stdin_secret`); a broken
/// pipe there is not an error because the exit status decides.
fn run_cli_bounded(
    program: &Path,
    args: &[String],
    env: &[(String, String)],
    stdin_data: Option<&[u8]>,
    timeout: Duration,
    timeout_message: &str,
    label: &str,
) -> Result<CliRun, CredentialVaultError> {
    let mut command = Command::new(program);
    command
        .args(args)
        .env_clear()
        .envs(env.iter().map(|(k, v)| (k.as_str(), v.as_str())))
        .stdin(if stdin_data.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = command.spawn().map_err(|e| {
        CredentialVaultError::Backend(format!("failed to invoke {label}: {:?}", e.kind()))
    })?;
    let stdout_pipe = child.stdout.take().ok_or_else(|| {
        let _ = child.kill();
        let _ = child.wait();
        CredentialVaultError::Backend(format!("{label} stdout unavailable"))
    })?;
    let stderr_pipe = child.stderr.take().ok_or_else(|| {
        let _ = child.kill();
        let _ = child.wait();
        CredentialVaultError::Backend(format!("{label} stderr unavailable"))
    })?;
    let stdout_reader = spawn_reader(stdout_pipe);
    let stderr_reader = spawn_reader(stderr_pipe);
    let writer = stdin_data.and_then(|data| {
        let mut stdin = child.stdin.take()?;
        let owned = data.to_vec();
        Some(std::thread::spawn(move || {
            let _ = stdin.write_all(&owned);
        }))
    });

    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if Instant::now() >= deadline => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = stdout_reader.join();
                let _ = stderr_reader.join();
                if let Some(writer) = writer {
                    let _ = writer.join();
                }
                return Err(CredentialVaultError::Backend(timeout_message.to_string()));
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(5)),
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = stdout_reader.join();
                let _ = stderr_reader.join();
                if let Some(writer) = writer {
                    let _ = writer.join();
                }
                return Err(CredentialVaultError::Backend(format!(
                    "failed to invoke {label}: {:?}",
                    e.kind()
                )));
            }
        }
    };
    let (stdout, stdout_total) = stdout_reader.join().unwrap_or_default();
    let (stderr, stderr_total) = stderr_reader.join().unwrap_or_default();
    if let Some(writer) = writer {
        let _ = writer.join();
    }
    if stdout_total > MAX_CLI_OUTPUT_BYTES || stderr_total > MAX_CLI_OUTPUT_BYTES {
        return Err(CredentialVaultError::Backend(format!(
            "{label} output exceeded the {MAX_CLI_OUTPUT_BYTES}-byte cap"
        )));
    }
    Ok(CliRun {
        success: status.success(),
        stdout,
        stderr,
    })
}

// ── child env ─────────────────────────────────────────────────────────────

/// Env source for allowlist filtering: the caller's snapshot when one
/// was injected, else the process env (only allowlisted keys are ever
/// copied out of it).
fn env_source(snapshot: &[(String, String)]) -> Vec<(String, String)> {
    if snapshot.is_empty() {
        std::env::vars().collect()
    } else {
        snapshot.to_vec()
    }
}

fn snapshot_path_var(snapshot: &[(String, String)]) -> Option<OsString> {
    if let Some((_, value)) = snapshot.iter().find(|(key, _)| key == "PATH") {
        return Some(OsString::from(value));
    }
    std::env::var_os("PATH")
}

fn allowlisted_env(source: &[(String, String)], allowlist: &[&str]) -> Vec<(String, String)> {
    let mut kept: BTreeMap<String, String> = BTreeMap::new();
    for (key, value) in source {
        if allowlist.contains(&key.as_str()) {
            kept.insert(key.clone(), value.clone());
        }
    }
    kept.into_iter().collect()
}

fn env_set(env: &mut Vec<(String, String)>, key: &str, value: &str) {
    if let Some(existing) = env.iter_mut().find(|(k, _)| k == key) {
        existing.1 = value.to_string();
    } else {
        env.push((key.to_string(), value.to_string()));
    }
}

// ── error sanitization ────────────────────────────────────────────────────

/// Strip ANSI escape sequences (whole CSI/OSC sequences, plus any lone
/// ESC), mirroring Python `scrub_ansi` + `_scrub`.
fn scrub_ansi(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '\x1b' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('[') => {
                for next in chars.by_ref() {
                    if ('\x40'..='\x7e').contains(&next) {
                        break;
                    }
                }
            }
            Some(']') => {
                let mut prev_was_esc = false;
                for next in chars.by_ref() {
                    if next == '\x07' || (prev_was_esc && next == '\\') {
                        break;
                    }
                    prev_was_esc = next == '\x1b';
                }
            }
            _ => {}
        }
    }
    out
}

/// Scrubbed, secret-redacted, truncated error detail. Known secret
/// values are replaced before truncation so no fragment of them can
/// survive at the cut boundary.
fn sanitize_error(text: &str, known_secrets: &[&str]) -> String {
    let mut cleaned = scrub_ansi(text).trim().to_string();
    for secret in known_secrets {
        if !secret.is_empty() {
            cleaned = cleaned.replace(secret, "<redacted>");
        }
    }
    cleaned.chars().take(MAX_ERROR_CHARS).collect()
}

// ── metadata mapping helpers (Python list_items) ─────────────────────────

/// Every normalized origin of the urls, deduped in order, failures
/// skipped (Python `_all_origins`).
fn all_origins(urls: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for url in urls {
        if let Ok(origin) = normalize_origin(url)
            && !out.contains(&origin)
        {
            out.push(origin);
        }
    }
    out
}

/// Browser-page fill targets only (Python `_web_origins`); an
/// app-URI-only item keeps its single origin.
fn web_origins(origins: &[String]) -> Vec<String> {
    let web: Vec<String> = origins
        .iter()
        .filter(|origin| origin.starts_with("http://") || origin.starts_with("https://"))
        .cloned()
        .collect();
    if web.is_empty() {
        origins.iter().take(1).cloned().collect()
    } else {
        web
    }
}

/// A CLI item id safe to pass as one argv token. Listed handles already
/// passed this on the way in; the check also keeps a hostile listing
/// from smuggling a flag-shaped id into `item get` / `get password`.
fn valid_item_id(id: &str) -> bool {
    !id.is_empty()
        && !id.starts_with('-')
        && !id.chars().any(|c| c.is_whitespace() || c.is_control())
}

fn login_meta(
    handle: String,
    label: String,
    origins: Vec<String>,
    username: Option<String>,
) -> VaultItemMeta {
    let (identifier_type, identifier) = match &username {
        Some(name) => (Some("username".to_string()), Some(name.clone())),
        None => (None, None),
    };
    VaultItemMeta {
        handle,
        label,
        kind: VaultKind::Login,
        origin: origins.first().cloned(),
        allowed_origins: web_origins(&origins),
        identifier_type,
        identifier,
        has_otp: false,
    }
}

fn trimmed_nonempty(value: &str) -> Option<String> {
    let trimmed = value.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

fn strip_prefix_id<'a>(handle: &'a str, prefix: &str) -> Result<&'a str, CredentialVaultError> {
    match handle.strip_prefix(prefix) {
        Some(id) if valid_item_id(id) => Ok(id),
        _ => Err(CredentialVaultError::NotFound(handle.to_string())),
    }
}

fn rstrip_cr_lf(text: &str) -> String {
    text.trim_end_matches(['\r', '\n']).to_string()
}

fn is_digit_code(text: &str) -> bool {
    !text.is_empty() && text.bytes().all(|b| b.is_ascii_digit())
}

fn json_array(text: &str) -> Result<Vec<serde_json::Value>, CredentialVaultError> {
    let parsed: serde_json::Value = serde_json::from_str(text).map_err(|_| {
        CredentialVaultError::Backend("manager item list returned malformed JSON".to_string())
    })?;
    Ok(match parsed {
        serde_json::Value::Array(items) => items,
        _ => Vec::new(),
    })
}

fn value_str(value: &serde_json::Value, key: &str) -> Option<String> {
    value
        .get(key)
        .and_then(serde_json::Value::as_str)
        .map(str::to_string)
}

// ── 1Password ─────────────────────────────────────────────────────────────

/// 1Password logins via the `op` CLI (Python
/// `OnePasswordLoginBackend`). One instance serves one profile scope;
/// session tokens are shared process-wide per (profile, backend) like
/// Python's `unlock.py` store, so a fresh instance for the same profile
/// sees the same unlock.
pub struct OnePasswordLoginBackend {
    config: OnePasswordConfig,
    secrets: OnePasswordSecrets,
    profile_scope: String,
    env_snapshot: Vec<(String, String)>,
    item_vaults: Mutex<BTreeMap<String, String>>,
}

impl std::fmt::Debug for OnePasswordLoginBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OnePasswordLoginBackend")
            .field("binary_path", &self.config.binary_path)
            .field("account", &self.config.account)
            .field("profile_scope", &self.profile_scope)
            .field("has_service_account_token", &self.service_token().is_some())
            .field("has_connect_token", &self.connect_token().is_some())
            .finish_non_exhaustive()
    }
}

impl OnePasswordLoginBackend {
    /// Backend/config name (`onepassword`).
    pub const NAME: &'static str = "onepassword";
    /// User-facing name.
    pub const DISPLAY_NAME: &'static str = "1Password";
    /// Handle prefix.
    pub const PREFIX: &'static str = "op:";

    /// Build the adapter for one profile. `profile_scope` is the token
    /// store key's profile half (the wiring lane passes the profile
    /// home); secret material arrives only through `secrets`.
    pub fn new(
        config: OnePasswordConfig,
        secrets: OnePasswordSecrets,
        profile_scope: impl Into<String>,
    ) -> Self {
        Self {
            config,
            secrets,
            profile_scope: profile_scope.into(),
            env_snapshot: Vec::new(),
            item_vaults: Mutex::new(BTreeMap::new()),
        }
    }

    /// Inject the caller's env snapshot (e.g. entries resolved from
    /// `ProfileSecrets` for each key in [`OP_ENV_ALLOWLIST`]). Only
    /// allowlisted keys are ever copied to the child. With no snapshot
    /// the allowlist is filtered from the process env, as in Python.
    pub fn with_env_snapshot(mut self, env: Vec<(String, String)>) -> Self {
        self.env_snapshot = env;
        self
    }

    fn service_token(&self) -> Option<&str> {
        self.secrets
            .service_account_token
            .as_ref()
            .map(|token| token.expose_secret())
            .filter(|token| !token.is_empty())
    }

    fn connect_token(&self) -> Option<&str> {
        self.secrets
            .connect_token
            .as_ref()
            .map(|token| token.expose_secret())
            .filter(|token| !token.is_empty())
    }

    fn binary(&self) -> Result<PathBuf, CredentialVaultError> {
        let path_var = snapshot_path_var(&self.env_snapshot);
        self.config
            .resolve_binary(path_var.as_ref())
            .ok_or_else(|| {
                CredentialVaultError::Backend(
                    "1Password CLI (op) not found — install it or set \
                     vault.onepassword.binary_path"
                        .to_string(),
                )
            })
    }

    fn child_env(&self, session_token: Option<&str>) -> Vec<(String, String)> {
        let mut env = allowlisted_env(&env_source(&self.env_snapshot), &OP_ENV_ALLOWLIST);
        env_set(&mut env, "NO_COLOR", "1");
        if !self.config.account.is_empty() {
            env_set(&mut env, "OP_ACCOUNT", &self.config.account);
        }
        if let Some(host) = self
            .secrets
            .connect_host
            .as_deref()
            .filter(|host| !host.is_empty())
        {
            env_set(&mut env, "OP_CONNECT_HOST", host);
        }
        if let Some(token) = self.connect_token() {
            env_set(&mut env, "OP_CONNECT_TOKEN", token);
        }
        if let Some(token) = self.service_token() {
            env_set(&mut env, OP_SERVICE_ACCOUNT_TOKEN_ENV, token);
        } else if let Some(token) = session_token {
            let name = if self.config.account.is_empty() {
                "OP_SESSION".to_string()
            } else {
                format!("OP_SESSION_{}", self.config.account)
            };
            env_set(&mut env, &name, token);
        }
        env
    }

    /// Forget this profile's 1Password session (and fence in-flight
    /// unlocks). No password retry follows a lock.
    pub fn lock(&self) {
        session_lock(&self.profile_scope, Self::NAME);
    }

    /// Mint a session token from the master password, consumed on stdin
    /// by `op signin --raw` — never argv, never env, never our env.
    pub fn unlock(&self, master_password: SecretString) -> Result<(), CredentialVaultError> {
        let generation = session_begin(&self.profile_scope, Self::NAME);
        let program = self.binary()?;
        let mut argv: Vec<String> = vec!["signin".into(), "--raw".into()];
        if !self.config.account.is_empty() {
            argv.push("--account".into());
            argv.push(self.config.account.clone());
        }
        let stdin = format!("{}\n", master_password.expose_secret());
        let timeout_message = format!("op unlock timed out after {}s", CLI_TIMEOUT.as_secs());
        let run = run_cli_bounded(
            &program,
            &argv,
            &self.child_env(None),
            Some(stdin.as_bytes()),
            CLI_TIMEOUT,
            &timeout_message,
            "op",
        )?;
        let token = String::from_utf8_lossy(&run.stdout).trim().to_string();
        if !run.success || token.is_empty() {
            let known: Vec<&str> = vec![
                master_password.expose_secret(),
                self.service_token().unwrap_or(""),
                self.connect_token().unwrap_or(""),
            ];
            let detail = sanitize_error(&String::from_utf8_lossy(&run.stderr), &known);
            return Err(CredentialVaultError::Backend(format!(
                "1Password unlock failed: {}",
                if detail.is_empty() {
                    "no session token"
                } else {
                    &detail
                }
            )));
        }
        if !session_commit(
            &self.profile_scope,
            Self::NAME,
            SecretString::new(token.into_boxed_str()),
            generation,
        ) {
            return Err(CredentialVaultError::Backend(
                "1Password was locked while unlocking; try again".to_string(),
            ));
        }
        Ok(())
    }

    fn run_op(&self, args: &[String]) -> Result<String, CredentialVaultError> {
        let session_token: Option<SecretString> = if self.service_token().is_none() {
            match session_live(&self.profile_scope, Self::NAME, true) {
                Some(token) => Some(token),
                None => return Err(CredentialVaultError::Locked),
            }
        } else {
            None
        };
        let program = self.binary()?;
        let env = self.child_env(session_token.as_ref().map(|token| token.expose_secret()));
        let run = run_cli_bounded(
            &program,
            args,
            &env,
            None,
            CLI_TIMEOUT,
            "op timed out",
            "op",
        )?;
        if !run.success {
            let known: Vec<&str> = vec![
                session_token
                    .as_ref()
                    .map(|t| t.expose_secret())
                    .unwrap_or(""),
                self.service_token().unwrap_or(""),
                self.connect_token().unwrap_or(""),
            ];
            let detail = sanitize_error(&String::from_utf8_lossy(&run.stderr), &known);
            let lowered = detail.to_lowercase();
            // A service account holds no session: its auth failures are
            // op's own errors, not a lock to undo (Python `_run`).
            if self.service_token().is_none()
                && (lowered.contains("session")
                    || lowered.contains("sign in")
                    || lowered.contains("not signed in"))
            {
                self.lock();
                return Err(CredentialVaultError::Locked);
            }
            return Err(CredentialVaultError::Backend(format!(
                "op failed: {detail}"
            )));
        }
        Ok(String::from_utf8_lossy(&run.stdout).into_owned())
    }

    fn list_items(&self) -> Result<Vec<VaultItemMeta>, CredentialVaultError> {
        if !self.is_unlocked() {
            return Ok(Vec::new());
        }
        let raw = self.run_op(&[
            "item".into(),
            "list".into(),
            "--categories".into(),
            "Login".into(),
            "--format".into(),
            "json".into(),
        ])?;
        let items = json_array(&raw)?;
        let mut vaults: BTreeMap<String, String> = BTreeMap::new();
        let mut out: Vec<VaultItemMeta> = Vec::new();
        for item in &items {
            let id = value_str(item, "id").filter(|id| valid_item_id(id));
            let vault_id = item
                .get("vault")
                .and_then(|vault| value_str(vault, "id"))
                .unwrap_or_default();
            let urls: Vec<String> = item
                .get("urls")
                .and_then(serde_json::Value::as_array)
                .map(|entries| {
                    entries
                        .iter()
                        .filter_map(|entry| value_str(entry, "href"))
                        .collect()
                })
                .unwrap_or_default();
            let origins = all_origins(&urls);
            if origins.is_empty() {
                continue;
            }
            let Some(id) = id else {
                // Python would mint an `op:None` handle no listing could
                // resolve; unresolvable items are skipped instead.
                continue;
            };
            // Only listed items enter the selector map: resolution is
            // restricted to handles the listing returned (G2d). Python
            // records every id it sees, including origin-less items its
            // own listing then skips; the restriction wins here.
            vaults.insert(id.clone(), vault_id);
            let username =
                value_str(item, "additional_information").and_then(|text| trimmed_nonempty(&text));
            let label = value_str(item, "title")
                .filter(|title| !title.is_empty())
                .unwrap_or_else(|| origins[0].clone());
            out.push(login_meta(
                format!("{}{id}", Self::PREFIX),
                label,
                origins,
                username,
            ));
        }
        let mut guard = self
            .item_vaults
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *guard = vaults;
        Ok(out)
    }

    /// `op item get` target for a listed login (Python
    /// `_item_selector`): a service account must name the item's vault,
    /// which comes from the same listing that proved the handle.
    fn item_selector(&self, handle: &str) -> Result<Vec<String>, CredentialVaultError> {
        let item_id = strip_prefix_id(handle, Self::PREFIX)?.to_string();
        let cached = {
            let guard = self
                .item_vaults
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.get(&item_id).cloned()
        };
        let vault_id = match cached {
            Some(vault_id) => vault_id,
            None => {
                self.list_items()?;
                let guard = self
                    .item_vaults
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                match guard.get(&item_id).cloned() {
                    Some(vault_id) => vault_id,
                    None => return Err(CredentialVaultError::NotFound(handle.to_string())),
                }
            }
        };
        if vault_id.is_empty() {
            Ok(vec![item_id])
        } else {
            Ok(vec![item_id, "--vault".into(), vault_id])
        }
    }

    /// Resolve the password of a listed login (Python
    /// `resolve_password`). Server-side only.
    pub fn resolve_password(&self, handle: &str) -> Result<SecretString, CredentialVaultError> {
        strip_prefix_id(handle, Self::PREFIX)?;
        if !self.is_unlocked() {
            return Err(CredentialVaultError::Locked);
        }
        let mut argv: Vec<String> = vec!["item".into(), "get".into()];
        argv.extend(self.item_selector(handle)?);
        argv.extend([
            "--fields".to_string(),
            "label=password".to_string(),
            "--reveal".to_string(),
        ]);
        let password = self.run_op(&argv)?;
        Ok(SecretString::new(rstrip_cr_lf(&password).into_boxed_str()))
    }

    /// Mint the current TOTP code for a listed login (Python
    /// `resolve_otp`): items without one, and every failure, read as
    /// `None`. A session-expiry still invalidates the token inside
    /// `run_op` before the failure is swallowed, as upstream.
    pub fn resolve_otp(&self, handle: &str) -> Option<SecretString> {
        strip_prefix_id(handle, Self::PREFIX).ok()?;
        if !self.is_unlocked() {
            return None;
        }
        let mut argv: Vec<String> = vec!["item".into(), "get".into()];
        argv.extend(self.item_selector(handle).ok()?);
        argv.push("--otp".into());
        let code = self.run_op(&argv).ok()?;
        let trimmed = code.trim();
        is_digit_code(trimmed).then(|| SecretString::new(trimmed.to_string().into_boxed_str()))
    }
}

impl CredentialVaultBackend for OnePasswordLoginBackend {
    fn list(&self) -> Result<Vec<VaultItemMeta>, CredentialVaultError> {
        self.list_items()
    }

    fn metadata(&self, handle: &str) -> Result<Option<VaultItemMeta>, CredentialVaultError> {
        Ok(self.list()?.into_iter().find(|meta| meta.handle == handle))
    }

    fn resolve(&self, handle: &str) -> Result<VaultSecret, CredentialVaultError> {
        VaultSecret::login(self.resolve_password(handle)?, None)
    }

    fn is_unlocked(&self) -> bool {
        self.service_token().is_some() || session_is_unlocked(&self.profile_scope, Self::NAME)
    }
}

// ── Bitwarden ─────────────────────────────────────────────────────────────

/// Bitwarden password-manager logins via the `bw` CLI (Python
/// `BitwardenLoginBackend`), distinct from the `bws` Secrets Manager
/// source. Session handling mirrors the 1Password adapter.
pub struct BitwardenLoginBackend {
    config: BitwardenConfig,
    profile_scope: String,
    env_snapshot: Vec<(String, String)>,
}

impl std::fmt::Debug for BitwardenLoginBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BitwardenLoginBackend")
            .field("binary_path", &self.config.binary_path)
            .field("profile_scope", &self.profile_scope)
            .finish_non_exhaustive()
    }
}

impl BitwardenLoginBackend {
    /// Backend/config name (`bitwarden`).
    pub const NAME: &'static str = "bitwarden";
    /// User-facing name.
    pub const DISPLAY_NAME: &'static str = "Bitwarden";
    /// Handle prefix.
    pub const PREFIX: &'static str = "bw:";

    /// Build the adapter for one profile; `profile_scope` is the token
    /// store key's profile half (the wiring lane passes the profile home).
    pub fn new(config: BitwardenConfig, profile_scope: impl Into<String>) -> Self {
        Self {
            config,
            profile_scope: profile_scope.into(),
            env_snapshot: Vec::new(),
        }
    }

    /// Inject the caller's env snapshot (e.g. entries resolved from
    /// `ProfileSecrets` for each key in [`BW_ENV_KEEP`]). Only
    /// allowlisted keys are ever copied to the child. With no snapshot
    /// the allowlist is filtered from the process env, as in Python.
    pub fn with_env_snapshot(mut self, env: Vec<(String, String)>) -> Self {
        self.env_snapshot = env;
        self
    }

    fn binary(&self) -> Result<PathBuf, CredentialVaultError> {
        let path_var = snapshot_path_var(&self.env_snapshot);
        self.config
            .resolve_binary(path_var.as_ref())
            .ok_or_else(|| {
                CredentialVaultError::Backend(
                    "Bitwarden CLI (bw) not found — install it or set \
                     vault.bitwarden.binary_path"
                        .to_string(),
                )
            })
    }

    fn child_env(&self, session_token: Option<&str>) -> Vec<(String, String)> {
        let mut env = allowlisted_env(&env_source(&self.env_snapshot), &BW_ENV_KEEP);
        env_set(&mut env, "NO_COLOR", "1");
        if let Some(token) = session_token {
            env_set(&mut env, "BW_SESSION", token);
        }
        env
    }

    /// Forget this profile's Bitwarden session (and fence in-flight
    /// unlocks). No password retry follows a lock.
    pub fn lock(&self) {
        session_lock(&self.profile_scope, Self::NAME);
    }

    /// Mint a session token from the master password. `bw` refuses a
    /// piped password; its non-interactive contract is `--passwordenv`,
    /// so the password exists only in the child's `HERMES_BW_MASTER`
    /// env var — never argv, never our process env (Python
    /// `run_with_secret_env`).
    pub fn unlock(&self, master_password: SecretString) -> Result<(), CredentialVaultError> {
        let generation = session_begin(&self.profile_scope, Self::NAME);
        let program = self.binary()?;
        let argv: Vec<String> = vec![
            "unlock".into(),
            "--raw".into(),
            "--nointeraction".into(),
            "--passwordenv".into(),
            BW_MASTER_ENV.into(),
        ];
        let mut env = self.child_env(None);
        env_set(&mut env, BW_MASTER_ENV, master_password.expose_secret());
        let timeout_message = format!("bw unlock timed out after {}s", CLI_TIMEOUT.as_secs());
        let run = run_cli_bounded(
            &program,
            &argv,
            &env,
            None,
            CLI_TIMEOUT,
            &timeout_message,
            "bw",
        )?;
        let token = String::from_utf8_lossy(&run.stdout).trim().to_string();
        if !run.success || token.is_empty() {
            let detail = sanitize_error(
                &String::from_utf8_lossy(&run.stderr),
                &[master_password.expose_secret()],
            );
            let detail = if detail.to_lowercase().contains("not logged in") {
                "not logged in — run `bw login` once in a terminal first".to_string()
            } else if detail.is_empty() {
                "no session key".to_string()
            } else {
                detail
            };
            return Err(CredentialVaultError::Backend(format!(
                "Bitwarden unlock failed: {detail}"
            )));
        }
        if !session_commit(
            &self.profile_scope,
            Self::NAME,
            SecretString::new(token.into_boxed_str()),
            generation,
        ) {
            return Err(CredentialVaultError::Backend(
                "Bitwarden was locked while unlocking; try again".to_string(),
            ));
        }
        Ok(())
    }

    fn run_bw(&self, args: &[String]) -> Result<String, CredentialVaultError> {
        let session_token = match session_live(&self.profile_scope, Self::NAME, true) {
            Some(token) => token,
            None => return Err(CredentialVaultError::Locked),
        };
        let program = self.binary()?;
        let mut argv: Vec<String> = args.to_vec();
        argv.push("--nointeraction".into());
        let env = self.child_env(Some(session_token.expose_secret()));
        let run = run_cli_bounded(
            &program,
            &argv,
            &env,
            None,
            CLI_TIMEOUT,
            "bw timed out",
            "bw",
        )?;
        if !run.success {
            let detail = sanitize_error(
                &String::from_utf8_lossy(&run.stderr),
                &[session_token.expose_secret()],
            );
            let lowered = detail.to_lowercase();
            if lowered.contains("locked") || lowered.contains("session") {
                self.lock();
                return Err(CredentialVaultError::Locked);
            }
            return Err(CredentialVaultError::Backend(format!(
                "bw failed: {detail}"
            )));
        }
        Ok(String::from_utf8_lossy(&run.stdout).into_owned())
    }

    fn list_items(&self) -> Result<Vec<VaultItemMeta>, CredentialVaultError> {
        if !self.is_unlocked() {
            return Ok(Vec::new());
        }
        let raw = self.run_bw(&["list".into(), "items".into()])?;
        let items = json_array(&raw)?;
        let mut out: Vec<VaultItemMeta> = Vec::new();
        for item in &items {
            // type 1 (login) only, with a login object (Python).
            let is_login_type = item
                .get("type")
                .and_then(serde_json::Value::as_i64)
                .is_some_and(|kind| kind == 1);
            if !is_login_type {
                continue;
            }
            let Some(login) = item.get("login").filter(|login| login.is_object()) else {
                continue;
            };
            let mut origins: Vec<String> = Vec::new();
            if let Some(uris) = login.get("uris").and_then(serde_json::Value::as_array) {
                for uri in uris {
                    // Bitwarden URI match "Never": not a fill target.
                    let never = uri
                        .get("match")
                        .and_then(serde_json::Value::as_i64)
                        .is_some_and(|kind| kind == 5);
                    if never {
                        continue;
                    }
                    let target = value_str(uri, "uri").unwrap_or_default();
                    if let Ok(origin) = normalize_origin(&target)
                        && !origins.contains(&origin)
                    {
                        origins.push(origin);
                    }
                }
            }
            if origins.is_empty() {
                continue;
            }
            let Some(id) = value_str(item, "id").filter(|id| valid_item_id(id)) else {
                // Python would mint a `bw:None` handle no listing could
                // resolve; unresolvable items are skipped instead.
                continue;
            };
            let username = value_str(login, "username").and_then(|text| trimmed_nonempty(&text));
            let label = value_str(item, "name")
                .filter(|name| !name.is_empty())
                .unwrap_or_else(|| origins[0].clone());
            out.push(login_meta(
                format!("{}{id}", Self::PREFIX),
                label,
                origins,
                username,
            ));
        }
        Ok(out)
    }

    /// Item id of a handle this profile's listing returned, else
    /// `NotFound`. Resolution never reaches the CLI for an unlisted
    /// handle (G2d restriction; Python scans the listing the same way
    /// in `get_meta`).
    fn listed_id(&self, handle: &str) -> Result<String, CredentialVaultError> {
        let id = strip_prefix_id(handle, Self::PREFIX)?.to_string();
        let listed = self.list_items()?.iter().any(|meta| meta.handle == handle);
        if listed {
            Ok(id)
        } else {
            Err(CredentialVaultError::NotFound(handle.to_string()))
        }
    }

    /// Resolve the password of a listed login (Python
    /// `resolve_password`). Server-side only.
    pub fn resolve_password(&self, handle: &str) -> Result<SecretString, CredentialVaultError> {
        strip_prefix_id(handle, Self::PREFIX)?;
        if !self.is_unlocked() {
            return Err(CredentialVaultError::Locked);
        }
        let id = self.listed_id(handle)?;
        let password = self.run_bw(&["get".into(), "password".into(), id])?;
        Ok(SecretString::new(rstrip_cr_lf(&password).into_boxed_str()))
    }

    /// Mint the current TOTP code for a listed login (Python
    /// `resolve_otp`): no seed, unlisted handle, and every failure read
    /// as `None`. A locked-vault answer still invalidates the token
    /// inside `run_bw` before the failure is swallowed, as upstream.
    pub fn resolve_otp(&self, handle: &str) -> Option<SecretString> {
        strip_prefix_id(handle, Self::PREFIX).ok()?;
        let id = self.listed_id(handle).ok()?;
        let code = self.run_bw(&["get".into(), "totp".into(), id]).ok()?;
        let trimmed = code.trim();
        is_digit_code(trimmed).then(|| SecretString::new(trimmed.to_string().into_boxed_str()))
    }
}

impl CredentialVaultBackend for BitwardenLoginBackend {
    fn list(&self) -> Result<Vec<VaultItemMeta>, CredentialVaultError> {
        self.list_items()
    }

    fn metadata(&self, handle: &str) -> Result<Option<VaultItemMeta>, CredentialVaultError> {
        Ok(self.list()?.into_iter().find(|meta| meta.handle == handle))
    }

    fn resolve(&self, handle: &str) -> Result<VaultSecret, CredentialVaultError> {
        VaultSecret::login(self.resolve_password(handle)?, None)
    }

    fn is_unlocked(&self) -> bool {
        session_is_unlocked(&self.profile_scope, Self::NAME)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::credential_vault::VaultKind;
    use secrecy::{ExposeSecret, SecretString};
    use std::path::{Path, PathBuf};
    use std::time::{Duration, Instant};

    const DUMMY_MASTER: &str = "dummy-test-secret";
    const DUMMY_WRONG: &str = "dummy-wrong-master";
    const DUMMY_PASSWORD: &str = "dummy-login-password";

    fn secret(value: &str) -> SecretString {
        SecretString::new(value.to_owned().into_boxed_str())
    }

    fn write_file(dir: &Path, name: &str, body: &str) -> PathBuf {
        let path = dir.join(name);
        std::fs::write(&path, body).expect("write fixture");
        path
    }

    #[cfg(unix)]
    fn write_executable(dir: &Path, name: &str, body: &str) -> PathBuf {
        use std::os::unix::fs::PermissionsExt as _;
        let path = write_file(dir, name, body);
        let mut perm = std::fs::metadata(&path).expect("metadata").permissions();
        perm.set_mode(0o755);
        std::fs::set_permissions(&path, perm).expect("chmod fake cli");
        path
    }

    fn capture(dir: &Path) -> String {
        std::fs::read_to_string(dir.join("capture.txt")).unwrap_or_default()
    }

    /// Caller-supplied env snapshot: PATH/HOME reach the child; the
    /// canary secret names must never reach it.
    fn snapshot() -> Vec<(String, String)> {
        vec![
            ("PATH".into(), "/usr/bin:/bin".into()),
            ("HOME".into(), "/tmp".into()),
            ("CANARY_SECRET".into(), "dummy-canary-value".into()),
            ("OP_CONNECT_TOKEN".into(), "dummy-canary-connect".into()),
            ("OP_SERVICE_ACCOUNT_TOKEN".into(), "dummy-canary-svc".into()),
        ]
    }

    const OP_FAKE: &str = r#"#!/bin/sh
DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
{
  printf 'ARGV:%s\n' "$*"
  printf 'ENV:%s\n' "$(env | cut -d= -f1 | sort | tr '\n' ',')"
  if [ -n "${CANARY_SECRET:-}" ]; then echo "canary:yes"; else echo "canary:no"; fi
  if [ -n "${OP_SERVICE_ACCOUNT_TOKEN:-}" ]; then echo "svc:yes"; else echo "svc:no"; fi
  if [ -n "${OP_CONNECT_TOKEN:-}" ]; then echo "connecttok:yes"; else echo "connecttok:no"; fi
  if [ -n "${OP_SESSION_myacct:-}" ] || [ -n "${OP_SESSION:-}" ]; then echo "opsess:yes"; else echo "opsess:no"; fi
} >> "$DIR/capture.txt"
if [ -f "$DIR/locked" ]; then echo "session expired: not signed in" >&2; exit 1; fi
if [ "$1" = "signin" ]; then
  IFS= read -r pw || pw=""
  if [ "$pw" = "dummy-test-secret" ]; then echo "stdinmatch:yes" >> "$DIR/capture.txt"; printf 'dummy-op-session-token\n'; exit 0; fi
  echo "stdinmatch:no" >> "$DIR/capture.txt"
  echo "signin rejected for $pw" >&2; exit 1
fi
if [ "$1" = "item" ] && [ "$2" = "list" ]; then cat "$DIR/op-list.json"; exit 0; fi
if [ "$1" = "item" ] && [ "$2" = "get" ]; then
  case "$*" in *"--otp"*) printf '123456\n';; *) printf 'dummy-login-password\n';; esac
  exit 0
fi
echo "unexpected argv" >&2; exit 1
"#;

    const BW_FAKE: &str = r#"#!/bin/sh
DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
{
  printf 'ARGV:%s\n' "$*"
  printf 'ENV:%s\n' "$(env | cut -d= -f1 | sort | tr '\n' ',')"
  if [ -n "${CANARY_SECRET:-}" ]; then echo "canary:yes"; else echo "canary:no"; fi
  if [ -n "${HERMES_BW_MASTER:-}" ]; then echo "bwmasterenv:yes"; else echo "bwmasterenv:no"; fi
  if [ -n "${BW_SESSION:-}" ]; then echo "bwsess:yes"; else echo "bwsess:no"; fi
} >> "$DIR/capture.txt"
if [ -f "$DIR/locked" ]; then echo "Vault is locked." >&2; exit 1; fi
if [ "$1" = "unlock" ]; then
  if [ "${HERMES_BW_MASTER:-}" = "dummy-test-secret" ]; then echo "bwmastermatch:yes" >> "$DIR/capture.txt"; printf 'dummy-bw-session-token\n'; exit 0; fi
  echo "bwmastermatch:no" >> "$DIR/capture.txt"
  echo "unlock rejected for ${HERMES_BW_MASTER:-}" >&2; exit 1
fi
if [ "$1" = "list" ]; then cat "$DIR/bw-list.json"; exit 0; fi
if [ "$1" = "get" ] && [ "$2" = "password" ]; then printf 'dummy-login-password\n'; exit 0; fi
if [ "$1" = "get" ] && [ "$2" = "totp" ]; then printf '654321\n'; exit 0; fi
echo "unexpected argv" >&2; exit 1
"#;

    const OP_LIST_JSON: &str = r#"[
      {"id":"opitem1","title":"Example","additional_information":"alice@example.com","vault":{"id":"vault1"},"urls":[{"href":"https://Example.com/login?x=1"},{"href":"https://example.com:443/other"},{"href":"androidapp://com.example.app"},{"href":"https://münchen.de/path"},{"href":"not a url"}]},
      {"id":"opitem2","title":"","vault":{"id":"vault2"},"urls":[{"href":"androidapp://com.example.only"}]},
      {"id":"opitem3","title":"NoUrls","vault":{"id":"vault3"},"urls":[]},
      {"title":"NoId","urls":[{"href":"https://noid.example.com"}]}
    ]"#;

    const BW_LIST_JSON: &str = r#"[
      {"id":"bwitem1","type":1,"name":"Example","creationDate":"2024-01-01T00:00:00Z","login":{"username":"bob","uris":[{"uri":"https://example.com/login","match":1},{"uri":"https://never.example.com","match":5},{"uri":"androidapp://com.example.app"},{"uri":"https://EXAMPLE.com:443/dup"}]}},
      {"id":"bwitem2","type":2,"name":"Note","login":{"username":"noteuser","uris":[{"uri":"https://note.example.com"}]}},
      {"id":"bwitem3","type":1,"name":"NeverOnly","login":{"username":"x","uris":[{"uri":"https://never.example.com","match":5}]}},
      {"id":"bwitem4","type":1,"name":"AppOnly","login":{"username":"  ","uris":[{"uri":"androidapp://com.example.only"}]}}
    ]"#;

    #[cfg(unix)]
    fn op_backend(dir: &Path, profile: &str) -> OnePasswordLoginBackend {
        let bin = write_executable(dir, "op", OP_FAKE);
        write_file(dir, "op-list.json", OP_LIST_JSON);
        OnePasswordLoginBackend::new(
            OnePasswordConfig {
                binary_path: bin.display().to_string(),
                account: "myacct".to_string(),
                ..Default::default()
            },
            OnePasswordSecrets::default(),
            profile.to_string(),
        )
        .with_env_snapshot(snapshot())
    }

    #[cfg(unix)]
    fn bw_backend(dir: &Path, profile: &str) -> BitwardenLoginBackend {
        let bin = write_executable(dir, "bw", BW_FAKE);
        write_file(dir, "bw-list.json", BW_LIST_JSON);
        BitwardenLoginBackend::new(
            BitwardenConfig {
                binary_path: bin.display().to_string(),
                ..Default::default()
            },
            profile.to_string(),
        )
        .with_env_snapshot(snapshot())
    }

    fn op_unlock_argv_never_carries_master(dir: &Path, profile: &str) {
        let op = op_backend(dir, profile);
        let wrong = op.unlock(secret(DUMMY_WRONG)).expect_err("wrong master");
        assert!(matches!(wrong, CredentialVaultError::Backend(_)));
        assert!(
            !wrong.to_string().contains(DUMMY_WRONG),
            "unlock error must not echo the attempted master password"
        );
        let cap = capture(dir);
        assert!(
            cap.contains("ARGV:signin --raw --account myacct"),
            "op signin argv must be the fixed signin shape"
        );
        assert!(!cap.contains(DUMMY_WRONG), "master must never reach argv");
        assert!(!cap.contains(DUMMY_MASTER), "master must never reach argv");
        assert!(cap.contains("stdinmatch:no"));
        assert!(
            cap.contains("canary:no"),
            "snapshot canary must be scrubbed"
        );
        assert!(!cap.contains("canary:yes"));

        op.unlock(secret(DUMMY_MASTER)).expect("op unlock");
        assert!(op.is_unlocked());
        let cap = capture(dir);
        assert!(cap.contains("stdinmatch:yes"), "master arrives on stdin");
        assert!(!cap.contains(DUMMY_MASTER));

        let listed = op.list().expect("op list");
        assert_eq!(listed.len(), 2);
        let cap = capture(dir);
        assert!(
            cap.contains("opsess:yes"),
            "session token reaches only the child env"
        );
        assert!(cap.contains("OP_SESSION_myacct"));

        let password = op
            .resolve_password("op:opitem1")
            .expect("op resolve password");
        assert_eq!(password.expose_secret(), DUMMY_PASSWORD);
        let cap = capture(dir);
        assert!(
            cap.contains("ARGV:item get opitem1 --vault vault1 --fields label=password --reveal"),
            "op get argv must copy the Python shape"
        );
        assert!(!cap.contains("canary:yes"));

        let code = op.resolve_otp("op:opitem1").expect("op otp code");
        assert_eq!(code.expose_secret(), "123456");

        // Resolution is restricted to handles the listing returned.
        let cap_before = capture(dir);
        let missing = op.resolve_password("op:opitem3");
        assert!(
            matches!(missing, Err(CredentialVaultError::NotFound(_))),
            "unlisted handle must be refused"
        );
        let cap_after = capture(dir);
        assert!(
            !cap_after[cap_before.len()..].contains("item get opitem3"),
            "no secret read for an unlisted handle"
        );
        assert!(
            matches!(
                op.resolve_password("bw:opitem1"),
                Err(CredentialVaultError::NotFound(_))
            ),
            "foreign prefix must be refused"
        );
    }

    fn bw_unlock_env_never_carries_master_in_argv(dir: &Path, profile: &str) {
        let bw = bw_backend(dir, profile);
        let wrong = bw.unlock(secret(DUMMY_WRONG)).expect_err("wrong master");
        assert!(matches!(wrong, CredentialVaultError::Backend(_)));
        assert!(
            !wrong.to_string().contains(DUMMY_WRONG),
            "unlock error must not echo the attempted master password"
        );
        let cap = capture(dir);
        assert!(
            cap.contains("ARGV:unlock --raw --nointeraction --passwordenv HERMES_BW_MASTER"),
            "bw unlock argv names the env var, never the password"
        );
        assert!(!cap.contains(DUMMY_WRONG));
        assert!(!cap.contains(DUMMY_MASTER));
        assert!(cap.contains("bwmastermatch:no"));
        assert!(cap.contains("canary:no"));
        assert!(!cap.contains("canary:yes"));

        bw.unlock(secret(DUMMY_MASTER)).expect("bw unlock");
        assert!(bw.is_unlocked());
        let cap = capture(dir);
        assert!(cap.contains("bwmastermatch:yes"));
        assert!(!cap.contains(DUMMY_MASTER));

        let listed = bw.list().expect("bw list");
        assert_eq!(listed.len(), 2);
        let cap = capture(dir);
        assert!(cap.contains("bwsess:yes"), "session reaches only child env");
        assert!(cap.contains("ARGV:list items --nointeraction"));

        let password = bw
            .resolve_password("bw:bwitem1")
            .expect("bw resolve password");
        assert_eq!(password.expose_secret(), DUMMY_PASSWORD);
        let cap = capture(dir);
        assert!(
            cap.contains("ARGV:get password bwitem1 --nointeraction"),
            "bw get argv must copy the Python shape"
        );

        let code = bw.resolve_otp("bw:bwitem1").expect("bw otp code");
        assert_eq!(code.expose_secret(), "654321");

        let cap_before = capture(dir);
        let missing = bw.resolve_password("bw:bwitem2");
        assert!(
            matches!(missing, Err(CredentialVaultError::NotFound(_))),
            "handle the listing skipped (type != 1) must be refused"
        );
        let cap_after = capture(dir);
        assert!(
            !cap_after[cap_before.len()..].contains("get password bwitem2"),
            "no secret read for an unlisted handle"
        );
        assert!(
            matches!(
                bw.resolve_password("op:bwitem1"),
                Err(CredentialVaultError::NotFound(_))
            ),
            "foreign prefix must be refused"
        );
    }

    #[cfg(unix)]
    #[test]
    fn vault_manager_unlock_credentials_never_use_argv() {
        let dir = tempfile::tempdir().expect("tempdir");
        let profile = format!("{}-op", dir.path().display());
        op_unlock_argv_never_carries_master(dir.path(), &profile);
        let dir = tempfile::tempdir().expect("tempdir");
        let profile = format!("{}-bw", dir.path().display());
        bw_unlock_env_never_carries_master_in_argv(dir.path(), &profile);
    }

    fn backdate(profile: &str, backend: &str, ago: Duration) {
        let mut inner = SESSION_STORE
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let key = (profile.to_string(), backend.to_string());
        if let Some(entry) = inner.tokens.get_mut(&key) {
            entry.last_used = Instant::now() - ago;
        }
    }

    fn last_used(profile: &str, backend: &str) -> Option<Instant> {
        let inner = SESSION_STORE
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        inner
            .tokens
            .get(&(profile.to_string(), backend.to_string()))
            .map(|entry| entry.last_used)
    }

    #[cfg(unix)]
    #[test]
    fn vault_manager_locked_then_relocks() {
        // --- 1Password: locked start, CLI session expiry, relock, TTL ---
        let dir = tempfile::tempdir().expect("tempdir");
        let profile = format!("{}-op", dir.path().display());
        let op = op_backend(dir.path(), &profile);
        assert!(!op.is_unlocked());
        assert!(op.list().expect("locked list").is_empty());
        assert!(matches!(
            op.resolve("op:opitem1"),
            Err(CredentialVaultError::Locked)
        ));
        assert!(
            !dir.path().join("capture.txt").exists(),
            "a locked backend must not invoke the CLI"
        );

        op.unlock(secret(DUMMY_MASTER)).expect("op unlock");
        assert!(op.is_unlocked());
        assert_eq!(op.list().expect("op list").len(), 2);

        // Generation invalidation: a lock landing while an unlock is in
        // flight fences the in-flight commit (Python unlock.py contract).
        let generation = session_begin(&profile, "onepassword");
        session_lock(&profile, "onepassword");
        assert!(
            !session_commit(
                &profile,
                "onepassword",
                secret("dummy-op-session-token"),
                generation
            ),
            "stale-generation commit must be refused"
        );
        assert!(!op.is_unlocked());

        // CLI-reported session expiry invalidates the token, no retry.
        op.unlock(secret(DUMMY_MASTER)).expect("op relock");
        assert!(op.is_unlocked());
        write_file(dir.path(), "locked", "");
        let err = op
            .list()
            .expect_err("expired session must surface as Locked");
        assert!(matches!(err, CredentialVaultError::Locked));
        assert!(!op.is_unlocked(), "expiry drops the in-memory token");
        let cap_before = capture(dir.path());
        assert!(matches!(
            op.resolve("op:opitem1"),
            Err(CredentialVaultError::Locked)
        ));
        assert_eq!(
            capture(dir.path()),
            cap_before,
            "no implicit relaunch or password retry after expiry"
        );

        // Idle TTL: 30 minutes. is_unlocked must not touch the timer;
        // a real manager call must.
        std::fs::remove_file(dir.path().join("locked")).expect("clear lock flag");
        op.unlock(secret(DUMMY_MASTER)).expect("op unlock again");
        backdate(&profile, "onepassword", Duration::from_secs(29 * 60));
        let stamped = last_used(&profile, "onepassword").expect("token stamp");
        assert!(op.is_unlocked());
        assert_eq!(
            last_used(&profile, "onepassword"),
            Some(stamped),
            "status probe must not extend the idle TTL"
        );
        assert_eq!(op.list().expect("touching list").len(), 2);
        let touched = last_used(&profile, "onepassword").expect("token stamp");
        assert!(touched > stamped, "a real manager call touches the TTL");
        backdate(&profile, "onepassword", Duration::from_secs(31 * 60));
        assert!(!op.is_unlocked(), "token expires after 30 idle minutes");
        assert!(op.list().expect("expired list").is_empty());

        // Profile isolation: another profile's instance stays locked and
        // locking it cannot drop this profile's token.
        let other_profile = format!("{profile}-other");
        let other = op_backend(dir.path(), &other_profile);
        assert!(!other.is_unlocked());
        op.unlock(secret(DUMMY_MASTER))
            .expect("op unlock for isolation");
        assert!(op.is_unlocked());
        other.lock();
        assert!(op.is_unlocked(), "foreign-profile lock must not leak");
        assert!(!other.is_unlocked());

        // --- Bitwarden: same locked lifecycle ---
        let dir = tempfile::tempdir().expect("tempdir");
        let profile = format!("{}-bw", dir.path().display());
        let bw = bw_backend(dir.path(), &profile);
        assert!(!bw.is_unlocked());
        assert!(bw.list().expect("locked list").is_empty());
        assert!(matches!(
            bw.resolve("bw:bwitem1"),
            Err(CredentialVaultError::Locked)
        ));
        assert!(!dir.path().join("capture.txt").exists());

        bw.unlock(secret(DUMMY_MASTER)).expect("bw unlock");
        assert!(bw.is_unlocked());
        write_file(dir.path(), "locked", "");
        let err = bw.list().expect_err("locked vault must surface as Locked");
        assert!(matches!(err, CredentialVaultError::Locked));
        assert!(!bw.is_unlocked());
        let cap_before = capture(dir.path());
        assert!(matches!(
            bw.resolve("bw:bwitem1"),
            Err(CredentialVaultError::Locked)
        ));
        assert_eq!(capture(dir.path()), cap_before);
        std::fs::remove_file(dir.path().join("locked")).expect("clear lock flag");
        bw.unlock(secret(DUMMY_MASTER)).expect("bw relock");
        assert!(bw.is_unlocked());
        assert_eq!(
            capture(dir.path()).matches("ARGV:unlock").count(),
            2,
            "only the two explicit unlocks reached the CLI"
        );
    }

    #[cfg(unix)]
    #[test]
    fn vault_manager_normalizes_allowed_origins() {
        let dir = tempfile::tempdir().expect("tempdir");
        let bin = write_executable(dir.path(), "op", OP_FAKE);
        write_file(dir.path(), "op-list.json", OP_LIST_JSON);
        let profile = format!("{}-op", dir.path().display());
        // Service-account injection: unlocked with no session at all.
        let op = OnePasswordLoginBackend::new(
            OnePasswordConfig {
                binary_path: bin.display().to_string(),
                account: "myacct".to_string(),
                ..Default::default()
            },
            OnePasswordSecrets {
                service_account_token: Some(secret("dummy-service-token")),
                connect_host: Some("https://connect.example.com".into()),
                connect_token: Some(secret("dummy-connect-token")),
            },
            profile,
        )
        .with_env_snapshot(snapshot());
        assert!(op.is_unlocked(), "service account needs no session unlock");
        let listed = op.list().expect("op list");
        assert_eq!(listed.len(), 2);
        let first = &listed[0];
        assert_eq!(first.handle, "op:opitem1");
        assert_eq!(first.label, "Example");
        assert_eq!(first.kind, VaultKind::Login);
        assert_eq!(first.origin.as_deref(), Some("https://example.com"));
        assert_eq!(
            first.allowed_origins,
            vec![
                "https://example.com".to_string(),
                "https://xn--mnchen-3ya.de".to_string()
            ],
            "default ports/case/paths normalize; app URIs never widen fill"
        );
        assert_eq!(first.identifier.as_deref(), Some("alice@example.com"));
        assert_eq!(first.identifier_type.as_deref(), Some("username"));
        assert!(!first.has_otp);
        assert!(first.fill_available());
        let second = &listed[1];
        assert_eq!(second.handle, "op:opitem2");
        assert_eq!(second.label, "androidapp://com.example.only");
        assert_eq!(
            second.allowed_origins,
            vec!["androidapp://com.example.only".to_string()],
            "app-only items keep their single origin"
        );
        assert_eq!(second.identifier, None);
        let cap = capture(dir.path());
        assert!(
            cap.contains("svc:yes"),
            "injected service token reaches child"
        );
        assert!(
            cap.contains("connecttok:yes"),
            "injected Connect token reaches child"
        );
        assert!(
            cap.contains("opsess:no"),
            "no session token under a service account"
        );
        assert!(!cap.contains("canary:yes"));

        let dir = tempfile::tempdir().expect("tempdir");
        let profile = format!("{}-bw", dir.path().display());
        let bw = bw_backend(dir.path(), &profile);
        bw.unlock(secret(DUMMY_MASTER)).expect("bw unlock");
        let listed = bw.list().expect("bw list");
        assert_eq!(listed.len(), 2);
        let first = &listed[0];
        assert_eq!(first.handle, "bw:bwitem1");
        assert_eq!(first.label, "Example");
        assert_eq!(first.origin.as_deref(), Some("https://example.com"));
        assert_eq!(
            first.allowed_origins,
            vec!["https://example.com".to_string()],
            "match=Never and app URIs excluded; duplicates deduped"
        );
        assert_eq!(first.identifier.as_deref(), Some("bob"));
        assert_eq!(first.identifier_type.as_deref(), Some("username"));
        assert!(!first.has_otp);
        let second = &listed[1];
        assert_eq!(second.handle, "bw:bwitem4");
        assert_eq!(
            second.allowed_origins,
            vec!["androidapp://com.example.only".to_string()]
        );
        assert_eq!(second.identifier, None);
    }

    #[cfg(unix)]
    #[test]
    fn vault_manager_detection_honors_enabled_false_and_binary_path() {
        let dir = tempfile::tempdir().expect("tempdir");
        let op_bin = write_executable(dir.path(), "op", OP_FAKE);
        let bw_bin = write_executable(dir.path(), "bw", BW_FAKE);
        let missing = dir.path().join("no-such-cli");

        let op_off = OnePasswordConfig {
            enabled: Some(false),
            binary_path: op_bin.display().to_string(),
            ..Default::default()
        };
        assert!(
            !op_off.is_enabled(),
            "enabled:false wins over an installed CLI"
        );
        let op_on = OnePasswordConfig {
            binary_path: op_bin.display().to_string(),
            ..Default::default()
        };
        assert!(op_on.is_enabled(), "pinned existing binary detects");
        let op_missing = OnePasswordConfig {
            binary_path: missing.display().to_string(),
            ..Default::default()
        };
        assert!(
            !op_missing.is_enabled(),
            "pinned-but-missing never falls back"
        );

        let bw_off = BitwardenConfig {
            enabled: Some(false),
            binary_path: bw_bin.display().to_string(),
        };
        assert!(!bw_off.is_enabled());
        let bw_on = BitwardenConfig {
            binary_path: bw_bin.display().to_string(),
            ..Default::default()
        };
        assert!(bw_on.is_enabled());
        let bw_missing = BitwardenConfig {
            binary_path: missing.display().to_string(),
            ..Default::default()
        };
        assert!(!bw_missing.is_enabled());
    }
}
