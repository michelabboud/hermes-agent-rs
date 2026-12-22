//! `browser_vault` dispatch, metadata list and masked prompts
//! (Plan 08 G2c).
//!
//! Upstream contract: Python `tools/browser_vault_tool.py`
//! (`_handle_vault`, `browser_vault_list`, `_prompt_unavailable`,
//! `browser_vault_save_login`, `browser_vault_unlock`) plus
//! `agent/vault_backends/unlock.py` prompt callbacks and
//! `tools/browser_vault_preview.py` preview routing. Schema,
//! messages and result shapes match upstream; secrets never enter
//! tool arguments, results, logs — or this module's error paths.
//!
//! Seams landed here for later tasks:
//!
//! * [`VaultPrompt`] — typed masked prompts (save login, one-time
//!   code, unlock, payment confirmation). There is no plain-text
//!   path: replies are [`VaultPromptReply`] values carried on the
//!   surface's private channel. G2g binds real surfaces; the
//!   default [`NoVaultPrompt`] is headless.
//! * [`VaultBackend`] — metadata listing + save/unlock per backend.
//!   The local encrypted vault (G2b) ships as [`LocalVaultBackend`];
//!   1Password/Bitwarden adapters (G2d) register through the same
//!   trait via [`BrowserExecConfig::vault_backend`].
//! * [`PreviewVaultCallback`] — the Desktop in-app-browser page
//!   callback (plan 10 transport). Preview requests route only
//!   here, never to CDP; without a callback they answer the exact
//!   Python `preview_unavailable` payload.
//! * [`VaultFill`] — the page-bound fill seam G2e implements. The
//!   default [`NoVaultFill`] answers a named `fill_unavailable`
//!   payload; `save_login` still persists first and nests that
//!   payload exactly like upstream nests its fill result.
//!
//! `enter_code` routing lands here; minting and writing codes is
//! G2f in `vault_fields`, through [`VaultBackend::resolve_otp_code`].

use std::path::PathBuf;
use std::sync::Arc;

use async_trait::async_trait;
use hermes_browser::{
    CredentialVaultBackend as _, CredentialVaultError, VaultItemMeta, VaultKind, VaultSecret,
    credential_vault::LocalCredentialVault,
    credential_vault::managers::{
        BW_ENV_KEEP, BitwardenConfig, BitwardenLoginBackend, OP_ENV_ALLOWLIST, OnePasswordConfig,
        OnePasswordLoginBackend, OnePasswordSecrets,
    },
};
use hermes_security::CredentialStore;
use secrecy::{ExposeSecret, SecretString};
use serde_json::{Value, json};

use super::BrowserExecConfig;

/// Reply of a masked vault prompt. `Answered` carries the typed
/// secret payload on the surface's private channel only;
/// `Declined` is an answered refusal; `Unavailable` means nobody
/// answered (no client, no card, timeout) and must never be
/// reported to the model as a user decline.
#[derive(Debug, Clone)]
pub enum VaultPromptReply<T> {
    Answered(T),
    Declined,
    Unavailable,
}

/// Save-login prompt metadata: the pinned origin and the host the
/// prompt names (upstream prompts by host — the user recognises
/// URLs, not agent labels). Never carries secret values.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SaveLoginRequest {
    pub origin: String,
    pub site: String,
}

/// The user's saved login as typed into the masked prompt. The
/// password is a [`SecretString`]; `Debug` never shows it.
#[derive(Clone)]
pub struct SaveLoginAnswer {
    pub identifier: String,
    pub password: SecretString,
}

impl std::fmt::Debug for SaveLoginAnswer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SaveLoginAnswer")
            .field("identifier", &self.identifier)
            .field("password", &"<redacted>")
            .finish()
    }
}

/// One-time-code prompt metadata (upstream `CodePrompt(site, hint)`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodeRequest {
    pub site: String,
    pub hint: String,
}

/// Unlock prompt metadata (upstream `UnlockPrompt(backend, display_name)`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnlockRequest {
    pub backend: String,
    pub display_name: String,
}

/// Payment-fill confirmation metadata (upstream
/// `_confirm_payment_fill(label, origin)` consent prompt). Shown
/// on the checked origin before any card value is resolved.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PaymentConfirmationRequest {
    pub label: String,
    pub origin: String,
}

/// Masked prompt surface for vault secrets. Implementations render
/// masked input on the user's own surface and resolve with a
/// typed [`VaultPromptReply`]; they must resolve (never hang
/// forever — the surface owns its timeout) and must never deliver
/// a secret as ordinary chat text: a reply that arrived through
/// the general chat channel is outside this trait by
/// construction, and tool arguments carrying secrets are refused
/// before dispatch (see `run_browser_vault`).
#[async_trait]
pub trait VaultPrompt: Send + Sync {
    /// Whether a human can answer prompts in this session right
    /// now (upstream `can_prompt_here`): false headless/cron/API
    /// and whenever no surface is attached.
    fn can_prompt(&self) -> bool;
    /// Ask for the login of the page at `request.origin`.
    async fn save_login_prompt(
        &self,
        request: &SaveLoginRequest,
    ) -> VaultPromptReply<SaveLoginAnswer>;
    /// Ask for a one-time code the user reads off their device.
    async fn code_prompt(&self, request: &CodeRequest) -> VaultPromptReply<SecretString>;
    /// Ask for a password manager's master password.
    async fn unlock_prompt(&self, request: &UnlockRequest) -> VaultPromptReply<SecretString>;
    /// Consent to filling a payment card on the checked origin.
    /// `Answered(())` is consent; anything else is not.
    async fn confirm_payment(&self, request: &PaymentConfirmationRequest) -> VaultPromptReply<()>;
}

/// Headless prompt: nothing can be asked, every prompt is
/// `Unavailable`. This is the production default until G2g binds
/// an interactive surface.
pub struct NoVaultPrompt;

#[async_trait]
impl VaultPrompt for NoVaultPrompt {
    fn can_prompt(&self) -> bool {
        false
    }

    async fn save_login_prompt(
        &self,
        _request: &SaveLoginRequest,
    ) -> VaultPromptReply<SaveLoginAnswer> {
        VaultPromptReply::Unavailable
    }

    async fn code_prompt(&self, _request: &CodeRequest) -> VaultPromptReply<SecretString> {
        VaultPromptReply::Unavailable
    }

    async fn unlock_prompt(&self, _request: &UnlockRequest) -> VaultPromptReply<SecretString> {
        VaultPromptReply::Unavailable
    }

    async fn confirm_payment(&self, _request: &PaymentConfirmationRequest) -> VaultPromptReply<()> {
        VaultPromptReply::Unavailable
    }
}

/// Which browser a page operation runs on (upstream `target`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VaultTarget {
    /// The managed automation browser over CDP (default).
    Browser,
    /// The Desktop in-app browser page beside the chat.
    Preview,
}

/// One vault listing/save/unlock backend (upstream
/// `LoginBackend`). Methods are synchronous because backends do
/// blocking file/CLI work; the dispatcher runs them on a blocking
/// worker. Error messages name backends and problems only, never
/// secret values.
pub trait VaultBackend: Send + Sync {
    /// Config/backend name (`local` / `onepassword` / `bitwarden`).
    fn name(&self) -> &str;
    /// User-facing name (`Hermes vault` / `1Password` / `Bitwarden`).
    fn display_name(&self) -> &str;
    /// Whether resolving secrets needs an unlock first.
    fn needs_unlock(&self) -> bool {
        false
    }
    /// Whether secrets resolve without prompting first.
    fn is_unlocked(&self) -> bool {
        true
    }
    /// Metadata only, never secrets. Locked backends are not
    /// called by the dispatcher (they report under `locked`).
    fn list_items(&self) -> Result<Vec<VaultItemMeta>, CredentialVaultError>;
    /// Metadata for one handle (G2e bound fill reads this before
    /// any origin check; resolution stays behind
    /// [`Self::resolve_secret`]). The default scans the listing.
    fn metadata_item(&self, handle: &str) -> Result<Option<VaultItemMeta>, CredentialVaultError> {
        Ok(self
            .list_items()?
            .into_iter()
            .find(|meta| meta.handle == handle))
    }
    /// Full secret payload for one handle (G2e resolves only
    /// after every binding check passes). The default refuses by
    /// name: a backend that cannot resolve must never be served
    /// by listing metadata as if it were a secret.
    fn resolve_secret(&self, _handle: &str) -> Result<VaultSecret, CredentialVaultError> {
        Err(CredentialVaultError::Backend(format!(
            "{} does not support credential fill resolution",
            self.display_name()
        )))
    }
    /// Current one-time code for one handle (G2f `enter_code`), or
    /// `None` when the backend stores no usable seed/code (the caller
    /// then asks through the masked prompt). The default mints from
    /// the `otp_secret` seed of [`Self::resolve_secret`] via the
    /// G2f TOTP helper, which covers the local vault. Manager
    /// adapters override this with their backend's inherent
    /// `resolve_otp` (G2d: `OnePasswordLoginBackend::resolve_otp` /
    /// `BitwardenLoginBackend::resolve_otp`), whose payloads are
    /// already-minted codes, never seeds, so they must not ride the
    /// default. Codes are secret-derived: never log or return them
    /// outside the page-bound write.
    fn resolve_otp_code(&self, handle: &str) -> Result<Option<SecretString>, CredentialVaultError> {
        let secret = self.resolve_secret(handle)?;
        match secret.get("otp_secret") {
            Some(seed) => {
                let code = hermes_browser::credential_vault::local::totp_now(seed.expose_secret())?;
                Ok(Some(code))
            }
            None => Ok(None),
        }
    }

    /// Persist a brushed-in login (local vault only). The
    /// password arrives as a [`SecretString`] and is stored
    /// encrypted by G2b or the backend's own store.
    fn save_login(
        &self,
        _origin: &str,
        _label: &str,
        _identifier: &str,
        _password: SecretString,
    ) -> Result<VaultItemMeta, CredentialVaultError> {
        Err(CredentialVaultError::Backend(format!(
            "{} does not accept saved logins",
            self.display_name()
        )))
    }
    /// Unlock with the master password from the masked prompt.
    /// The password is consumed by the backend and dropped.
    fn unlock(&self, _master: SecretString) -> Result<(), CredentialVaultError> {
        Err(CredentialVaultError::Backend(format!(
            "{} does not support interactive unlock.",
            self.display_name()
        )))
    }
}

/// The G2b local encrypted vault as a [`VaultBackend`]. Opens the
/// profile vault per operation (the G2b open verifies any existing
/// ciphertext, so corruption refuses here instead of at first
/// write); `key_storage` is `vault.key_storage` (`file` default,
/// or `keychain` with an injected store — never a plaintext
/// fallback).
pub struct LocalVaultBackend {
    profile: PathBuf,
    key_storage: String,
    keychain: Option<Arc<dyn CredentialStore>>,
}

impl LocalVaultBackend {
    pub fn new(
        profile: PathBuf,
        key_storage: String,
        keychain: Option<Arc<dyn CredentialStore>>,
    ) -> Self {
        Self {
            profile,
            key_storage,
            keychain,
        }
    }

    fn open_local(&self) -> Result<LocalCredentialVault, CredentialVaultError> {
        LocalCredentialVault::open(&self.profile, self.keychain.clone(), &self.key_storage)
    }
}

impl std::fmt::Debug for LocalVaultBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LocalVaultBackend")
            .field("profile", &self.profile)
            .field("key_storage", &self.key_storage)
            .field("keychain_injected", &self.keychain.is_some())
            .finish()
    }
}

impl VaultBackend for LocalVaultBackend {
    fn name(&self) -> &str {
        "local"
    }

    fn display_name(&self) -> &str {
        "Hermes vault"
    }

    fn list_items(&self) -> Result<Vec<VaultItemMeta>, CredentialVaultError> {
        self.open_local()?.list()
    }

    fn metadata_item(&self, handle: &str) -> Result<Option<VaultItemMeta>, CredentialVaultError> {
        self.open_local()?.metadata(handle)
    }

    fn resolve_secret(&self, handle: &str) -> Result<VaultSecret, CredentialVaultError> {
        self.open_local()?.resolve(handle)
    }

    fn save_login(
        &self,
        origin: &str,
        label: &str,
        identifier: &str,
        password: SecretString,
    ) -> Result<VaultItemMeta, CredentialVaultError> {
        self.open_local()?
            .add_login(origin, label, identifier, password)
    }
}

/// Non-empty secret-resolver value; empty reads as unset (matching
/// the managers' `get_secret(...) or ""` rule). Values are never
/// trimmed, logged, or returned outside the manager child env.
fn bind_secret<F>(secret: &mut F, name: &str) -> Option<String>
where
    F: FnMut(&str) -> Option<String>,
{
    secret(name).filter(|value| !value.is_empty())
}

/// The G2d 1Password manager as a [`VaultBackend`]. Wraps
/// [`OnePasswordLoginBackend`]: listing and password resolution
/// delegate to the manager, and `resolve_otp_code` is overridden
/// with the manager's already-minted code (never a TOTP seed, so
/// the payload carries no `otp_secret` for the default mint path).
/// `save_login` stays refused by the trait default (managers do
/// not accept saved logins). Construction never spawns the CLI.
pub struct OnePasswordVaultBackend {
    inner: OnePasswordLoginBackend,
}

impl OnePasswordVaultBackend {
    pub fn new(
        config: OnePasswordConfig,
        secrets: OnePasswordSecrets,
        profile_scope: impl Into<String>,
    ) -> Self {
        Self {
            inner: OnePasswordLoginBackend::new(config, secrets, profile_scope),
        }
    }

    /// Inject the caller's env snapshot (only [`OP_ENV_ALLOWLIST`]
    /// keys ever reach the child; see the manager backend).
    pub fn with_env_snapshot(self, env: Vec<(String, String)>) -> Self {
        Self {
            inner: self.inner.with_env_snapshot(env),
        }
    }

    /// Profile binding for the turn factory: build the manager
    /// config from `vault.onepassword.*` settings and pull secret
    /// material through `secret` (the profile's `ProfileSecrets`
    /// by name — the service-account token under the configured
    /// `service_account_token_env` name, `OP_CONNECT_HOST`,
    /// `OP_CONNECT_TOKEN`, plus the [`OP_ENV_ALLOWLIST`] snapshot).
    /// Returns `None` exactly when the manager config is not
    /// enabled (explicit opt-out or missing `op` CLI, per
    /// [`OnePasswordConfig::is_enabled`]). Lazy: detection stats
    /// the binary path only; nothing spawns at build time.
    pub fn bind<F>(
        enabled: Option<bool>,
        binary_path: String,
        account: String,
        service_account_token_env: String,
        profile_scope: impl Into<String>,
        mut secret: F,
    ) -> Option<Self>
    where
        F: FnMut(&str) -> Option<String>,
    {
        let config = OnePasswordConfig {
            enabled,
            binary_path,
            account,
            service_account_token_env,
        };
        if !config.is_enabled() {
            return None;
        }
        let token_name = config.effective_service_account_token_env().to_owned();
        let secrets = OnePasswordSecrets {
            service_account_token: bind_secret(&mut secret, &token_name)
                .map(|value| SecretString::new(value.into_boxed_str())),
            connect_host: bind_secret(&mut secret, "OP_CONNECT_HOST"),
            connect_token: bind_secret(&mut secret, "OP_CONNECT_TOKEN")
                .map(|value| SecretString::new(value.into_boxed_str())),
        };
        let env_snapshot = OP_ENV_ALLOWLIST
            .iter()
            .filter_map(|name| {
                bind_secret(&mut secret, name).map(|value| (name.to_string(), value))
            })
            .collect();
        Some(Self::new(config, secrets, profile_scope).with_env_snapshot(env_snapshot))
    }
}

impl std::fmt::Debug for OnePasswordVaultBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OnePasswordVaultBackend")
            .field("inner", &self.inner)
            .finish()
    }
}

impl VaultBackend for OnePasswordVaultBackend {
    fn name(&self) -> &str {
        OnePasswordLoginBackend::NAME
    }

    fn display_name(&self) -> &str {
        OnePasswordLoginBackend::DISPLAY_NAME
    }

    fn needs_unlock(&self) -> bool {
        true
    }

    fn is_unlocked(&self) -> bool {
        // Service-account token presence or a live session token;
        // a store lookup only, never a CLI spawn.
        self.inner.is_unlocked()
    }

    fn list_items(&self) -> Result<Vec<VaultItemMeta>, CredentialVaultError> {
        self.inner.list()
    }

    fn metadata_item(&self, handle: &str) -> Result<Option<VaultItemMeta>, CredentialVaultError> {
        self.inner.metadata(handle)
    }

    fn resolve_secret(&self, handle: &str) -> Result<VaultSecret, CredentialVaultError> {
        VaultSecret::login(self.inner.resolve_password(handle)?, None)
    }

    fn resolve_otp_code(&self, handle: &str) -> Result<Option<SecretString>, CredentialVaultError> {
        Ok(self.inner.resolve_otp(handle))
    }

    fn unlock(&self, master: SecretString) -> Result<(), CredentialVaultError> {
        self.inner.unlock(master)
    }
}

/// The G2d Bitwarden manager as a [`VaultBackend`]. Wraps
/// [`BitwardenLoginBackend`] with the same delegation shape as
/// [`OnePasswordVaultBackend`]: manager-minted OTP codes ride the
/// `resolve_otp_code` override, payloads carry no TOTP seed, and
/// `save_login` stays refused by the trait default.
pub struct BitwardenVaultBackend {
    inner: BitwardenLoginBackend,
}

impl BitwardenVaultBackend {
    pub fn new(config: BitwardenConfig, profile_scope: impl Into<String>) -> Self {
        Self {
            inner: BitwardenLoginBackend::new(config, profile_scope),
        }
    }

    /// Inject the caller's env snapshot (only [`BW_ENV_KEEP`] keys
    /// ever reach the child; see the manager backend).
    pub fn with_env_snapshot(self, env: Vec<(String, String)>) -> Self {
        Self {
            inner: self.inner.with_env_snapshot(env),
        }
    }

    /// Profile binding for the turn factory: build the manager
    /// config from `vault.bitwarden.*` settings and pull the child
    /// env snapshot through `secret` (the profile's
    /// `ProfileSecrets` by name, [`BW_ENV_KEEP`] keys only).
    /// Returns `None` exactly when the manager config is not
    /// enabled (explicit opt-out or missing `bw` CLI, per
    /// [`BitwardenConfig::is_enabled`]). Lazy: detection stats the
    /// binary path only; nothing spawns at build time.
    pub fn bind<F>(
        enabled: Option<bool>,
        binary_path: String,
        profile_scope: impl Into<String>,
        mut secret: F,
    ) -> Option<Self>
    where
        F: FnMut(&str) -> Option<String>,
    {
        let config = BitwardenConfig {
            enabled,
            binary_path,
        };
        if !config.is_enabled() {
            return None;
        }
        let env_snapshot = BW_ENV_KEEP
            .iter()
            .filter_map(|name| {
                bind_secret(&mut secret, name).map(|value| (name.to_string(), value))
            })
            .collect();
        Some(Self::new(config, profile_scope).with_env_snapshot(env_snapshot))
    }
}

impl std::fmt::Debug for BitwardenVaultBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BitwardenVaultBackend")
            .field("inner", &self.inner)
            .finish()
    }
}

impl VaultBackend for BitwardenVaultBackend {
    fn name(&self) -> &str {
        BitwardenLoginBackend::NAME
    }

    fn display_name(&self) -> &str {
        BitwardenLoginBackend::DISPLAY_NAME
    }

    fn needs_unlock(&self) -> bool {
        true
    }

    fn is_unlocked(&self) -> bool {
        // Live session-token lookup only, never a CLI spawn.
        self.inner.is_unlocked()
    }

    fn list_items(&self) -> Result<Vec<VaultItemMeta>, CredentialVaultError> {
        self.inner.list()
    }

    fn metadata_item(&self, handle: &str) -> Result<Option<VaultItemMeta>, CredentialVaultError> {
        self.inner.metadata(handle)
    }

    fn resolve_secret(&self, handle: &str) -> Result<VaultSecret, CredentialVaultError> {
        VaultSecret::login(self.inner.resolve_password(handle)?, None)
    }

    fn resolve_otp_code(&self, handle: &str) -> Result<Option<SecretString>, CredentialVaultError> {
        Ok(self.inner.resolve_otp(handle))
    }

    fn unlock(&self, master: SecretString) -> Result<(), CredentialVaultError> {
        self.inner.unlock(master)
    }
}

/// One operation on the pinned Desktop preview page (upstream
/// `browser_vault_preview` wire: `open` / `evaluate` / `close`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PreviewVaultRequest {
    /// Pin the chat window's active tab; the reply carries its
    /// opaque `target`.
    Open,
    /// Evaluate `expression` on the pinned page. Secret-bearing
    /// scripts (G2e) ride the same private transport.
    Evaluate { target: String, expression: String },
    /// Release the pinned page.
    Close { target: String },
}

/// Authenticated callback into the Desktop in-app browser page.
/// Bound by the desktop transport (plan 10); `None` in config
/// means preview operations answer `preview_unavailable` and are
/// never retried on the managed browser.
#[async_trait]
pub trait PreviewVaultCallback: Send + Sync {
    /// Run one preview operation and resolve with the decoded
    /// answer object (`{"success":true,...}`). `None`, a
    /// non-object, or `success != true` all read as unavailable,
    /// mirroring upstream `_request` — exception text from the
    /// transport is discarded because it can echo evaluated
    /// scripts.
    async fn vault(&self, request: &PreviewVaultRequest) -> Option<Value>;
}

/// Fill request handed to the G2e page-bound fill seam.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VaultFillRequest {
    pub handle: String,
    pub target: VaultTarget,
}

/// One-time-code request handed to the G2f code seam. The masked
/// code prompt itself stays behind [`VaultPrompt::code_prompt`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VaultEnterCodeRequest {
    pub handle: String,
    pub target: VaultTarget,
}

/// Page-bound credential fill seam (G2e) and one-time-code write
/// seam (G2f). Implementations pin the exact page/session/origin,
/// resolve secrets only after every binding check passes, and
/// return upstream-shaped count-only results. G2c ships
/// [`NoVaultFill`]; G2e/G2f replace it through
/// [`BrowserExecConfig::vault_fill`].
#[async_trait]
pub trait VaultFill: Send + Sync {
    async fn fill(&self, request: &VaultFillRequest) -> Value;
    async fn enter_code(&self, request: &VaultEnterCodeRequest) -> Value;
}

/// Named plain-secret refusal: tool arguments must never carry a
/// password, code or master password (upstream schema note:
/// "Never type, ask for or repeat a password … yourself"). The
/// handler checks key presence only and never reads the value.
const PLAIN_SECRET_KEYS: [&str; 8] = [
    "password",
    "master_password",
    "master",
    "code",
    "otp",
    "one_time_code",
    "token",
    "secret",
];

fn plain_secret_refused_payload() -> Value {
    json!({
        "success": false, "error_type": "plain_secret_refused",
        "error": "Refused: secrets must never be sent as tool arguments or chat text; \
                  nothing was read or stored. Use the masked vault prompts \
                  (save_login, enter_code, unlock) so the value arrives on a \
                  private channel instead.",
    })
}

/// Upstream `_prompt_unavailable`: no surface answered. Distinct
/// from a user decline — the model must not be told the user
/// declined or not to ask again.
pub(super) fn prompt_unavailable_payload(kind: &str, fallback: &str) -> Value {
    json!({
        "success": false, "error_type": "prompt_unavailable",
        "error": format!(
            "No client answered the {kind} prompt (none is attached, it cannot show the card, \
             or nobody responded in time). Tell the user to {fallback}."
        ),
    })
}

/// Upstream preview unavailable result (`browser_vault_preview`).
pub(super) fn preview_unavailable_payload() -> Value {
    json!({
        "success": false, "error_type": "preview_unavailable",
        "error": "The in-app browser page could not complete the secure vault operation. \
                  Keep this chat and its login page open in an updated Hermes Desktop, \
                  then retry.",
    })
}

/// Named refusal until the G2e page-bound fill lands. `save_login`
/// nests this payload under `fill` exactly like upstream nests a
/// failed fill after a successful save.
pub(super) fn fill_unavailable_payload() -> Value {
    json!({
        "success": false, "error_type": "fill_unavailable",
        "error": "Browser vault fill is not available in this build yet (the page-bound \
                  fill lands separately). Nothing was read, resolved or written to the page.",
    })
}

/// Default fill seam: honest unavailable, never a faked fill.
pub struct NoVaultFill;

#[async_trait]
impl VaultFill for NoVaultFill {
    async fn fill(&self, _request: &VaultFillRequest) -> Value {
        fill_unavailable_payload()
    }

    async fn enter_code(&self, _request: &VaultEnterCodeRequest) -> Value {
        fill_unavailable_payload()
    }
}

/// Truncate to at most `max_chars` Unicode characters (upstream
/// `str(exc)[:200]` / `[:300]` error caps).
fn truncate_chars(text: &str, max_chars: usize) -> String {
    text.chars().take(max_chars).collect()
}

/// The fill seam in effect: the configured G2e/G2f
/// implementation, or the honest [`NoVaultFill`] default.
fn fill_seam(config: &BrowserExecConfig) -> Arc<dyn VaultFill> {
    config
        .vault_fill
        .clone()
        .unwrap_or_else(|| Arc::new(NoVaultFill))
}

fn handle_arg(args: &Value) -> String {
    args.get("handle")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned()
}

/// Upstream `browser_vault_list` item entry for one metadata
/// record: identifiers are metadata (shown), secrets never are.
fn meta_entry(meta: &VaultItemMeta, backend: &dyn VaultBackend) -> Value {
    let mut entry = serde_json::Map::new();
    entry.insert("handle".to_owned(), json!(meta.handle));
    entry.insert("backend".to_owned(), json!(backend.name()));
    entry.insert("label".to_owned(), json!(meta.label));
    entry.insert("kind".to_owned(), json!(meta.kind.as_str()));
    entry.insert(
        "origin".to_owned(),
        meta.origin
            .clone()
            .map(Value::String)
            .unwrap_or(Value::Null),
    );
    // Upstream: a login is always available; other kinds only
    // with an explicit site origin (never inferred by domain).
    entry.insert(
        "available".to_owned(),
        json!(meta.kind == VaultKind::Login || meta.origin.is_some()),
    );
    if meta.allowed_origins.len() > 1 {
        entry.insert("allowed_origins".to_owned(), json!(meta.allowed_origins));
    }
    if meta.has_otp || backend.needs_unlock() {
        entry.insert(
            "two_factor".to_owned(),
            json!(if meta.has_otp {
                "automatic"
            } else {
                "automatic if the manager stores a TOTP seed, else the user is asked"
            }),
        );
    }
    if let Some(identifier) = &meta.identifier {
        entry.insert("identifier".to_owned(), json!(identifier));
        entry.insert(
            "identifier_type".to_owned(),
            meta.identifier_type
                .clone()
                .map(Value::String)
                .unwrap_or(Value::Null),
        );
    }
    Value::Object(entry)
}

/// `list` action: metadata across every backend. A locked
/// manager contributes no items and reports under `locked`; a
/// failing backend reports under `errors` (capped like upstream)
/// without failing the whole list.
async fn run_list(config: &BrowserExecConfig) -> Value {
    let prompt_can = config.vault_prompt.can_prompt();
    let backends = config.vault_backends.clone();
    let joined = tokio::task::spawn_blocking(move || {
        let mut items = Vec::new();
        let mut locked = Vec::new();
        let mut errors = Vec::new();
        for backend in &backends {
            if backend.needs_unlock() && !backend.is_unlocked() {
                locked.push(json!({
                    "backend": backend.name(),
                    "display_name": backend.display_name(),
                    "unlock": if prompt_can {
                        "browser_vault action=unlock"
                    } else {
                        "unavailable_in_this_session"
                    },
                }));
                continue;
            }
            match backend.list_items() {
                Ok(metas) => {
                    for meta in &metas {
                        items.push(meta_entry(meta, backend.as_ref()));
                    }
                }
                Err(error) => errors.push(json!({
                    "backend": backend.name(),
                    "error": truncate_chars(&error.to_string(), 200),
                })),
            }
        }
        (items, locked, errors)
    })
    .await;
    let (items, locked, errors) = match joined {
        Ok(parts) => parts,
        Err(_) => {
            return json!({
                "success": false,
                "error": "browser_vault: vault listing failed unexpectedly.",
            });
        }
    };
    let mut out = serde_json::Map::new();
    out.insert("success".to_owned(), json!(true));
    let items_empty = items.is_empty();
    out.insert("items".to_owned(), Value::Array(items));
    if items_empty {
        out.insert(
            "hint".to_owned(),
            json!(
                "No saved logins. On a login page, call browser_vault action=save_login to ask the user to save one. \
                 Never type a password yourself or ask for one in chat, even if it is shown on the page."
            ),
        );
    }
    if !locked.is_empty() {
        out.insert("locked".to_owned(), Value::Array(locked));
    }
    if !errors.is_empty() {
        out.insert("errors".to_owned(), Value::Array(errors));
    }
    Value::Object(out)
}

fn unlock_cancelled_payload(display_name: &str) -> Value {
    json!({
        "success": false, "error_type": "unlock_cancelled",
        "error": format!("The user declined to unlock {display_name}."),
    })
}

/// `unlock` action (upstream `browser_vault_unlock`): masked
/// master-password prompt, then the real backend unlock. The
/// master password exists only as a [`SecretString`] between the
/// prompt and the backend call.
async fn run_unlock(config: &BrowserExecConfig, args: &Value) -> Value {
    let backend_name = args.get("backend").and_then(Value::as_str).unwrap_or("");
    let Some(backend) = config
        .vault_backends
        .iter()
        .find(|backend| backend.needs_unlock() && backend.name() == backend_name)
        .cloned()
    else {
        return json!({
            "success": false,
            "error": format!("No unlockable vault backend named '{backend_name}'."),
        });
    };
    if backend.is_unlocked() {
        return json!({
            "success": true, "backend": backend.name(), "already_unlocked": true,
        });
    }
    let display_name = backend.display_name().to_owned();
    if !config.vault_prompt.can_prompt() {
        return json!({
            "success": false, "error_type": "unlock_unavailable",
            "error": format!(
                "{display_name} is locked and this session cannot prompt for the \
                 master password (headless/cron/API). Unlock it from an interactive \
                 Hermes session or the Desktop app first."
            ),
        });
    }
    let master = match config
        .vault_prompt
        .unlock_prompt(&UnlockRequest {
            backend: backend.name().to_owned(),
            display_name: display_name.clone(),
        })
        .await
    {
        VaultPromptReply::Unavailable => {
            return prompt_unavailable_payload(
                "unlock",
                &format!(
                    "unlock {display_name} from an interactive Hermes session or the Desktop app first"
                ),
            );
        }
        VaultPromptReply::Declined => return unlock_cancelled_payload(&display_name),
        VaultPromptReply::Answered(master) => master,
    };
    if master.expose_secret().is_empty() {
        return unlock_cancelled_payload(&display_name);
    }
    let name = backend.name().to_owned();
    match tokio::task::spawn_blocking(move || backend.unlock(master)).await {
        Ok(Ok(())) => json!({ "success": true, "backend": name }),
        Ok(Err(error)) => json!({
            "success": false, "error_type": "unlock_failed",
            "error": truncate_chars(&error.to_string(), 300),
        }),
        Err(_) => json!({
            "success": false, "error_type": "unlock_failed",
            "error": "browser_vault: vault unlock task failed.",
        }),
    }
}

/// Page channel a `save_login` origin read/recheck runs on: the
/// managed browser over the shared CDP session, or the pinned
/// preview page through its own callback. Never both.
enum PageChannel {
    Browser,
    Preview {
        callback: Arc<dyn PreviewVaultCallback>,
        target: String,
    },
}

impl PageChannel {
    fn target(&self) -> VaultTarget {
        match self {
            Self::Browser => VaultTarget::Browser,
            Self::Preview { .. } => VaultTarget::Preview,
        }
    }

    fn is_preview(&self) -> bool {
        matches!(self, Self::Preview { .. })
    }

    async fn origin(&self, config: &BrowserExecConfig) -> Option<String> {
        match self {
            Self::Browser => browser_page_origin(config).await,
            Self::Preview { callback, target } => {
                let answer = callback
                    .vault(&PreviewVaultRequest::Evaluate {
                        target: target.clone(),
                        expression: "window.location.href".to_owned(),
                    })
                    .await?;
                if answer.get("success").and_then(Value::as_bool) != Some(true) {
                    return None;
                }
                origin_from_href(answer.get("result")?)
            }
        }
    }
}

/// Normalize an evaluated `window.location.href` value to a
/// bound origin (`None` for blank/about:blank/unparseable).
pub(super) fn origin_from_href(value: &Value) -> Option<String> {
    let href = value
        .as_str()?
        .trim()
        .trim_matches('"')
        .trim_matches('\'')
        .trim();
    if href.is_empty() || href == "about:blank" {
        return None;
    }
    hermes_browser::normalize_origin(href).ok()
}

/// Current page origin on the shared CDP session, or `None` when
/// no endpoint/page/value is readable. Never connects without an
/// endpoint; never echoes the endpoint.
async fn browser_page_origin(config: &BrowserExecConfig) -> Option<String> {
    let timeout = config.timeout;
    let (session, sid) = config
        .session
        .ensure_page(
            config.cdp_ws_url.as_deref(),
            config.dialog_settings(),
            super::BROWSER_VAULT_NAME,
            timeout,
        )
        .await
        .ok()?;
    let deadline = tokio::time::Instant::now() + timeout;
    let value = tokio::time::timeout(
        timeout,
        super::page_eval(&session, &sid, "window.location.href", deadline),
    )
    .await
    .ok()?
    .ok()?;
    origin_from_href(&value)
}

/// Pin the preview page (upstream `open`); `None` reads as the
/// Python preview-unavailable result upstream of `_request`.
async fn open_preview(callback: &Arc<dyn PreviewVaultCallback>) -> Option<String> {
    let answer = callback.vault(&PreviewVaultRequest::Open).await?;
    if answer.get("success").and_then(Value::as_bool) != Some(true) {
        return None;
    }
    let target = answer.get("target")?.as_str()?.trim();
    (!target.is_empty()).then(|| target.to_owned())
}

fn save_declined_payload() -> Value {
    json!({
        "success": false, "error_type": "save_declined",
        "error": "The user chose not to save a login for this site. Do not ask again this turn.",
    })
}

/// `save_login` core (upstream `browser_vault_save_login`):
/// pin the current page origin, ask through the masked prompt,
/// recheck the origin (a page may swap tabs/documents while the
/// human is answering), persist through the local G2b vault,
/// then hand off to the same fill seam G2e will fill — nesting
/// its result and `next` guidance like upstream.
async fn run_save_login(config: &BrowserExecConfig, args: &Value, channel: &PageChannel) -> Value {
    let Some(origin) = channel.origin(config).await else {
        // On preview an unreadable page means the pinned-page
        // transport failed (upstream `_request` unavailable);
        // on the managed browser it is upstream's plain
        // open-a-login-page refusal.
        return if channel.is_preview() {
            preview_unavailable_payload()
        } else {
            json!({
                "success": false,
                "error": "Open the site's login page first; the login is saved for that page's origin.",
            })
        };
    };
    if !config.vault_prompt.can_prompt() {
        return json!({
            "success": false, "error_type": "prompt_unavailable",
            "error": format!(
                "This session cannot ask the user for a login (headless/cron/API). \
                 Tell them to run `hermes vault add` or use Desktop → Settings → \
                 Passwords & Logins for {origin}."
            ),
        });
    }
    let host = origin.split("://").nth(1).unwrap_or(&origin).to_owned();
    let label_arg = args
        .get("label")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    let site_label = if label_arg.is_empty() {
        host.clone()
    } else {
        label_arg.to_owned()
    };
    let answer = match config
        .vault_prompt
        .save_login_prompt(&SaveLoginRequest {
            origin: origin.clone(),
            site: host,
        })
        .await
    {
        VaultPromptReply::Unavailable => {
            return prompt_unavailable_payload(
                "save-login",
                &format!(
                    "run `hermes vault add` or use Desktop → Settings → Passwords & Logins for {origin}"
                ),
            );
        }
        VaultPromptReply::Declined => return save_declined_payload(),
        VaultPromptReply::Answered(answer) => answer,
    };
    let SaveLoginAnswer {
        identifier: raw_identifier,
        password,
    } = answer;
    let identifier = raw_identifier.trim().to_owned();
    if identifier.is_empty() || password.expose_secret().is_empty() {
        return save_declined_payload();
    }
    // Origin recheck after the human-length prompt, before any
    // write: the approval bound to the first origin must not
    // persist under a page that has since navigated.
    if channel.origin(config).await.as_deref() != Some(origin.as_str()) {
        return json!({
            "success": false, "error_type": "origin_changed",
            "error": "The page navigated before the login could be saved. Nothing was saved.",
        });
    }
    let Some(local) = config
        .vault_backends
        .iter()
        .find(|backend| backend.name() == "local")
        .cloned()
    else {
        return json!({
            "success": false, "error_type": "save_failed",
            "error": "No local vault backend is configured for this profile; nothing was saved.",
        });
    };
    let (origin_in, label_in, identifier_in) = (origin.clone(), site_label, identifier.clone());
    let meta = match tokio::task::spawn_blocking(move || {
        local.save_login(&origin_in, &label_in, &identifier_in, password)
    })
    .await
    {
        Ok(Ok(meta)) => meta,
        Ok(Err(error)) => {
            return json!({
                "success": false, "error_type": "save_failed",
                "error": truncate_chars(&error.to_string(), 200),
            });
        }
        Err(_) => {
            return json!({
                "success": false, "error_type": "save_failed",
                "error": "browser_vault: vault save task failed.",
            });
        }
    };
    let filled = fill_seam(config)
        .fill(&VaultFillRequest {
            handle: meta.handle.clone(),
            target: channel.target(),
        })
        .await;
    let next = filled
        .get("next")
        .and_then(Value::as_str)
        .map(str::to_owned)
        .unwrap_or_else(|| {
            "The login is saved but the fill did not land (see fill); call \
             browser_vault action=fill with this handle once the form is ready."
                .to_owned()
        });
    json!({
        "success": true, "handle": meta.handle, "origin": origin,
        "identifier": identifier,
        "identifier_type": meta.identifier_type.unwrap_or_default(),
        "fill": filled, "next": next,
    })
}

/// Preview `save_login`: pin the page, run the core flow on it,
/// always close the pin afterwards (upstream `run_preview_vault`
/// finally-close). Never touches CDP.
async fn run_save_login_preview(
    config: &BrowserExecConfig,
    args: &Value,
    callback: Arc<dyn PreviewVaultCallback>,
) -> Value {
    let Some(target) = open_preview(&callback).await else {
        return preview_unavailable_payload();
    };
    let channel = PageChannel::Preview {
        callback: callback.clone(),
        target: target.clone(),
    };
    let out = run_save_login(config, args, &channel).await;
    let _ = callback.vault(&PreviewVaultRequest::Close { target }).await;
    out
}

/// `browser_vault` dispatch (upstream `_handle_vault`): list and
/// unlock ignore `target`; page ops validate it, route preview
/// only through its own callback, and never retry preview on the
/// managed browser. Secret-bearing argument keys are refused by
/// presence before anything reads them.
pub(super) async fn run_browser_vault(config: &BrowserExecConfig, args: &Value) -> Value {
    if PLAIN_SECRET_KEYS.iter().any(|key| args.get(*key).is_some()) {
        return plain_secret_refused_payload();
    }
    let action = args.get("action").and_then(Value::as_str).unwrap_or("");
    match action {
        "list" => return run_list(config).await,
        "unlock" => return run_unlock(config, args).await,
        "fill" | "save_login" | "enter_code" => {}
        _ => {
            return json!({
                "success": false,
                "error": format!(
                    "Unknown action '{action}'; use list, fill, save_login, enter_code or unlock."
                ),
            });
        }
    }
    let target = match args.get("target").and_then(Value::as_str) {
        None | Some("") | Some("browser") => VaultTarget::Browser,
        Some("preview") => VaultTarget::Preview,
        Some(_) => {
            return json!({
                "success": false, "error_type": "invalid_target",
                "error": "target must be 'browser' or 'preview'.",
            });
        }
    };
    if target == VaultTarget::Preview {
        let Some(callback) = config.preview_callback.clone() else {
            return preview_unavailable_payload();
        };
        return match action {
            "save_login" => run_save_login_preview(config, args, callback).await,
            "fill" => {
                fill_seam(config)
                    .fill(&VaultFillRequest {
                        handle: handle_arg(args),
                        target,
                    })
                    .await
            }
            _ => {
                fill_seam(config)
                    .enter_code(&VaultEnterCodeRequest {
                        handle: handle_arg(args),
                        target,
                    })
                    .await
            }
        };
    }
    match action {
        "save_login" => run_save_login(config, args, &PageChannel::Browser).await,
        "fill" => {
            fill_seam(config)
                .fill(&VaultFillRequest {
                    handle: handle_arg(args),
                    target,
                })
                .await
        }
        _ => {
            fill_seam(config)
                .enter_code(&VaultEnterCodeRequest {
                    handle: handle_arg(args),
                    target,
                })
                .await
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::registry::HermesToolRegistry;
    use futures_util::{SinkExt, StreamExt};
    use hermes_contracts::{ToolCall, ToolRegistry as _};
    use std::path::Path;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::net::TcpListener;
    use tokio_tungstenite::tungstenite::Message;

    const TEST_PASSWORD: &str = "s3cr3t-p@ssw0rd-9917";

    fn secret(value: &str) -> SecretString {
        SecretString::new(value.to_owned().into_boxed_str())
    }

    async fn call(registry: &HermesToolRegistry, args: Value) -> Value {
        registry
            .dispatch(ToolCall {
                name: super::super::BROWSER_VAULT_NAME.to_owned(),
                arguments: args,
            })
            .await
            .expect("dispatch envelope")
    }

    fn registry_with(config: BrowserExecConfig) -> HermesToolRegistry {
        let registry = HermesToolRegistry::new();
        registry.register_browser_vault(config).unwrap();
        registry
    }

    /// Scripted masked prompt: fixed replies, records call order.
    struct FakePrompt {
        can: bool,
        save: VaultPromptReply<SaveLoginAnswer>,
        unlock: VaultPromptReply<SecretString>,
        calls: Arc<Mutex<Vec<&'static str>>>,
    }

    impl FakePrompt {
        fn new(can: bool) -> Self {
            Self {
                can,
                save: VaultPromptReply::Declined,
                unlock: VaultPromptReply::Declined,
                calls: Arc::new(Mutex::new(Vec::new())),
            }
        }

        fn saving(can: bool, identifier: &str, password: &str) -> Self {
            Self {
                save: VaultPromptReply::Answered(SaveLoginAnswer {
                    identifier: identifier.to_owned(),
                    password: secret(password),
                }),
                ..Self::new(can)
            }
        }
    }

    #[async_trait]
    impl VaultPrompt for FakePrompt {
        fn can_prompt(&self) -> bool {
            self.can
        }

        async fn save_login_prompt(
            &self,
            _request: &SaveLoginRequest,
        ) -> VaultPromptReply<SaveLoginAnswer> {
            self.calls.lock().unwrap().push("save");
            self.save.clone()
        }

        async fn code_prompt(&self, _request: &CodeRequest) -> VaultPromptReply<SecretString> {
            self.calls.lock().unwrap().push("code");
            VaultPromptReply::Declined
        }

        async fn unlock_prompt(&self, _request: &UnlockRequest) -> VaultPromptReply<SecretString> {
            self.calls.lock().unwrap().push("unlock");
            self.unlock.clone()
        }

        async fn confirm_payment(
            &self,
            _request: &PaymentConfirmationRequest,
        ) -> VaultPromptReply<()> {
            self.calls.lock().unwrap().push("payment");
            VaultPromptReply::Declined
        }
    }

    /// Scripted backend: fixed metadata list, unlock flips state.
    struct FakeBackend {
        name: String,
        display_name: String,
        needs_unlock: bool,
        unlocked: Arc<Mutex<bool>>,
        items: Vec<VaultItemMeta>,
        unlock_error: Option<String>,
        unlock_calls: Arc<Mutex<Vec<String>>>,
    }

    impl FakeBackend {
        fn locked_manager() -> Self {
            Self {
                name: "onepassword".to_owned(),
                display_name: "1Password".to_owned(),
                needs_unlock: true,
                unlocked: Arc::new(Mutex::new(false)),
                items: Vec::new(),
                unlock_error: None,
                unlock_calls: Arc::new(Mutex::new(Vec::new())),
            }
        }
    }

    impl VaultBackend for FakeBackend {
        fn name(&self) -> &str {
            &self.name
        }

        fn display_name(&self) -> &str {
            &self.display_name
        }

        fn needs_unlock(&self) -> bool {
            self.needs_unlock
        }

        fn is_unlocked(&self) -> bool {
            *self.unlocked.lock().unwrap()
        }

        fn list_items(&self) -> Result<Vec<VaultItemMeta>, CredentialVaultError> {
            Ok(self.items.clone())
        }

        fn unlock(&self, master: SecretString) -> Result<(), CredentialVaultError> {
            self.unlock_calls
                .lock()
                .unwrap()
                .push(master.expose_secret().to_owned());
            if let Some(error) = &self.unlock_error {
                return Err(CredentialVaultError::Backend(error.clone()));
            }
            *self.unlocked.lock().unwrap() = true;
            Ok(())
        }
    }

    /// Preview callback recording the operation sequence.
    struct FakePreview {
        requests: Arc<Mutex<Vec<String>>>,
        href: String,
    }

    #[async_trait]
    impl PreviewVaultCallback for FakePreview {
        async fn vault(&self, request: &PreviewVaultRequest) -> Option<Value> {
            match request {
                PreviewVaultRequest::Open => {
                    self.requests.lock().unwrap().push("open".to_owned());
                    Some(json!({ "success": true, "target": "preview-1" }))
                }
                PreviewVaultRequest::Evaluate { target, expression } => {
                    assert_eq!(target, "preview-1");
                    self.requests
                        .lock()
                        .unwrap()
                        .push(format!("evaluate:{expression}"));
                    if expression.contains("location.href") {
                        Some(json!({ "success": true, "result": self.href.clone() }))
                    } else {
                        Some(json!({ "success": true, "result": true }))
                    }
                }
                PreviewVaultRequest::Close { target } => {
                    assert_eq!(target, "preview-1");
                    self.requests.lock().unwrap().push("close".to_owned());
                    Some(json!({ "success": true }))
                }
            }
        }
    }

    /// Counting fake CDP endpoint: `location.href` reads as the
    /// example login page, everything else minimal-ok.
    async fn spawn_counting_cdp() -> (String, Arc<AtomicUsize>) {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind fake cdp");
        let addr = listener.local_addr().expect("local addr");
        let connections = Arc::new(AtomicUsize::new(0));
        let counter = connections.clone();
        tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                counter.fetch_add(1, Ordering::SeqCst);
                tokio::spawn(async move {
                    let Ok(mut ws) = tokio_tungstenite::accept_async(stream).await else {
                        return;
                    };
                    while let Some(Ok(Message::Text(text))) = ws.next().await {
                        let Ok(req) = serde_json::from_str::<Value>(&text) else {
                            continue;
                        };
                        let Some(id) = req.get("id").cloned() else {
                            continue;
                        };
                        let method = req.get("method").and_then(Value::as_str).unwrap_or("");
                        let params = req.get("params").cloned().unwrap_or(Value::Null);
                        let mut frame = json!({ "id": id });
                        match fake_cdp_reply(method, &params) {
                            Ok(result) => frame["result"] = result,
                            Err((code, message)) => {
                                frame["error"] = json!({ "code": code, "message": message });
                            }
                        }
                        if ws
                            .send(Message::Text(frame.to_string().into()))
                            .await
                            .is_err()
                        {
                            break;
                        }
                    }
                });
            }
        });
        (format!("ws://{addr}/devtools/browser/fake"), connections)
    }

    fn fake_cdp_reply(method: &str, params: &Value) -> Result<Value, (i64, String)> {
        match method {
            "Target.getTargets" => Ok(json!({
                "targetInfos": [{ "targetId": "T1", "type": "page", "url": "https://example.com/login" }]
            })),
            "Target.attachToTarget" => Ok(json!({ "sessionId": "S1" })),
            "Page.enable" | "Runtime.enable" => Ok(json!({})),
            "Runtime.evaluate" => {
                let expr = params
                    .get("expression")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                if expr.contains("location.href") {
                    Ok(json!({
                        "result": { "type": "string", "value": "https://example.com/login" }
                    }))
                } else {
                    Ok(json!({ "result": { "type": "boolean", "value": true } }))
                }
            }
            other => Err((-32601, format!("method not found: {other}"))),
        }
    }

    fn seed_local(profile: &Path) -> VaultItemMeta {
        LocalCredentialVault::open(profile, None, "file")
            .expect("open seed vault")
            .add_login(
                "https://example.com/login",
                "Example",
                "user@example.com",
                secret(TEST_PASSWORD),
            )
            .expect("seed login")
    }

    fn local_config(profile: &Path) -> BrowserExecConfig {
        BrowserExecConfig::new(None).vault_profile(profile.to_path_buf(), "file".to_owned())
    }

    #[tokio::test]
    async fn vault_list_returns_metadata_and_locked_backends() {
        let dir = tempfile::tempdir().expect("tempdir");
        let seeded = seed_local(dir.path());
        let prompt = Arc::new(FakePrompt::new(true));
        let config = local_config(dir.path())
            .vault_backend(Arc::new(FakeBackend::locked_manager()))
            .vault_prompt(prompt);
        let registry = registry_with(config);

        let out = call(&registry, json!({ "action": "list" })).await;
        assert_eq!(out["is_error"], false, "{out}");
        let content = &out["content"];
        assert_eq!(content["success"], true, "{content}");
        assert_eq!(content["items"].as_array().unwrap().len(), 1, "{content}");
        let item = &content["items"][0];
        assert_eq!(item["handle"], seeded.handle.as_str(), "{item}");
        assert!(
            item["handle"].as_str().unwrap().starts_with("vault_"),
            "{item}"
        );
        assert_eq!(item["backend"], "local", "{item}");
        assert_eq!(item["label"], "Example", "{item}");
        assert_eq!(item["kind"], "login", "{item}");
        assert_eq!(item["origin"], "https://example.com", "{item}");
        assert_eq!(item["available"], true, "{item}");
        assert_eq!(item["identifier"], "user@example.com", "{item}");
        assert_eq!(item["identifier_type"], "email", "{item}");
        assert!(item.get("two_factor").is_none(), "{item}");
        assert!(item.get("allowed_origins").is_none(), "{item}");
        let locked = content["locked"].as_array().expect("locked entries");
        assert_eq!(locked.len(), 1, "{content}");
        assert_eq!(locked[0]["backend"], "onepassword", "{content}");
        assert_eq!(locked[0]["display_name"], "1Password", "{content}");
        assert_eq!(
            locked[0]["unlock"], "browser_vault action=unlock",
            "{content}"
        );
        assert!(content.get("errors").is_none(), "{content}");
        assert!(content.get("hint").is_none(), "{content}");
        assert!(
            !content.to_string().contains(TEST_PASSWORD),
            "password never in list output: {content}"
        );

        // Headless twin: the locked hint degrades to unavailable.
        let headless = registry_with(
            local_config(dir.path()).vault_backend(Arc::new(FakeBackend::locked_manager())),
        );
        let out = call(&headless, json!({ "action": "list" })).await;
        assert_eq!(
            out["content"]["locked"][0]["unlock"], "unavailable_in_this_session",
            "{out}"
        );
    }

    #[tokio::test]
    async fn vault_save_headless_is_prompt_unavailable() {
        let dir = tempfile::tempdir().expect("tempdir");
        let (url, _connections) = spawn_counting_cdp().await;
        // Default config prompt is NoVaultPrompt (headless).
        let config = BrowserExecConfig::new(Some(url))
            .vault_profile(dir.path().to_path_buf(), "file".to_owned());
        let registry = registry_with(config);

        let out = call(&registry, json!({ "action": "save_login" })).await;
        assert_eq!(out["is_error"], true, "{out}");
        assert_eq!(out["success"], false, "{out}");
        assert_eq!(out["error_type"], "prompt_unavailable", "{out}");
        let error = out["error"].as_str().expect("error text");
        assert!(
            error.contains("cannot ask the user for a login (headless/cron/API)"),
            "{error}"
        );
        assert!(error.contains("https://example.com"), "{error}");

        // Nothing was persisted.
        let listed = call(&registry, json!({ "action": "list" })).await;
        assert_eq!(
            listed["content"]["items"].as_array().unwrap().len(),
            0,
            "{listed}"
        );
    }

    #[tokio::test]
    async fn vault_target_preview_never_falls_back_to_browser() {
        let dir = tempfile::tempdir().expect("tempdir");
        let (url, connections) = spawn_counting_cdp().await;
        // A CDP endpoint IS configured: preview must still never
        // touch it without its own callback.
        let config = BrowserExecConfig::new(Some(url))
            .vault_profile(dir.path().to_path_buf(), "file".to_owned());
        let registry = registry_with(config);

        for args in [
            json!({ "action": "fill", "handle": "vault_0123456789ab", "target": "preview" }),
            json!({ "action": "save_login", "target": "preview" }),
            json!({ "action": "enter_code", "target": "preview" }),
        ] {
            let out = call(&registry, args.clone()).await;
            assert_eq!(out["error_type"], "preview_unavailable", "{args}: {out}");
            assert_eq!(out["success"], false, "{args}: {out}");
            assert!(
                out["error"]
                    .as_str()
                    .unwrap()
                    .contains("in-app browser page could not complete"),
                "{args}: {out}"
            );
        }
        assert_eq!(
            connections.load(Ordering::SeqCst),
            0,
            "preview must never connect to CDP"
        );
    }

    #[tokio::test]
    async fn vault_save_login_persists_and_nests_fill_unavailable() {
        let dir = tempfile::tempdir().expect("tempdir");
        let (url, _connections) = spawn_counting_cdp().await;
        let prompt = Arc::new(FakePrompt::saving(
            true,
            "  user@example.com ",
            "correct horse battery staple",
        ));
        let config = BrowserExecConfig::new(Some(url))
            .vault_profile(dir.path().to_path_buf(), "file".to_owned())
            .vault_prompt(prompt);
        let registry = registry_with(config);

        let out = call(&registry, json!({ "action": "save_login" })).await;
        assert_eq!(out["is_error"], false, "{out}");
        let content = &out["content"];
        assert_eq!(content["success"], true, "{content}");
        let handle = content["handle"].as_str().expect("handle").to_owned();
        assert!(handle.starts_with("vault_"), "{content}");
        assert_eq!(content["origin"], "https://example.com", "{content}");
        assert_eq!(content["identifier"], "user@example.com", "{content}");
        assert_eq!(content["identifier_type"], "email", "{content}");
        // G2e has not landed: the nested fill is the named
        // unavailable payload, and `next` carries upstream's
        // saved-but-not-filled guidance.
        assert_eq!(content["fill"]["success"], false, "{content}");
        assert_eq!(
            content["fill"]["error_type"], "fill_unavailable",
            "{content}"
        );
        assert!(
            content["next"]
                .as_str()
                .unwrap()
                .contains("login is saved but the fill did not land"),
            "{content}"
        );
        assert!(
            !content.to_string().contains("correct horse battery staple"),
            "password never in save output: {content}"
        );

        // Persisted for real: list shows it, resolve returns it.
        let listed = call(&registry, json!({ "action": "list" })).await;
        assert_eq!(
            listed["content"]["items"][0]["handle"],
            handle.as_str(),
            "{listed}"
        );
        let vault = LocalCredentialVault::open(dir.path(), None, "file").expect("reopen");
        let resolved = vault.resolve(&handle).expect("resolve saved");
        assert_eq!(
            resolved.get("password").unwrap().expose_secret(),
            "correct horse battery staple"
        );
    }

    #[tokio::test]
    async fn vault_save_login_declined_saves_nothing() {
        let dir = tempfile::tempdir().expect("tempdir");
        let (url, _connections) = spawn_counting_cdp().await;
        for prompt in [
            Arc::new(FakePrompt::new(true)),
            Arc::new(FakePrompt::saving(true, "user@example.com", "")),
        ] {
            let config = BrowserExecConfig::new(Some(url.clone()))
                .vault_profile(dir.path().to_path_buf(), "file".to_owned())
                .vault_prompt(prompt);
            let registry = registry_with(config);
            let out = call(&registry, json!({ "action": "save_login" })).await;
            assert_eq!(out["error_type"], "save_declined", "{out}");
            assert_eq!(
                out["error"],
                "The user chose not to save a login for this site. Do not ask again this turn.",
                "{out}"
            );
            let listed = call(&registry, json!({ "action": "list" })).await;
            assert_eq!(
                listed["content"]["items"].as_array().unwrap().len(),
                0,
                "{listed}"
            );
        }
    }

    #[tokio::test]
    async fn vault_save_login_preview_uses_own_callback() {
        let dir = tempfile::tempdir().expect("tempdir");
        let requests = Arc::new(Mutex::new(Vec::new()));
        let prompt = Arc::new(FakePrompt::saving(
            true,
            "user@example.com",
            "correct horse battery staple",
        ));
        // No CDP endpoint at all: the preview path stands alone.
        let config = BrowserExecConfig::new(None)
            .vault_profile(dir.path().to_path_buf(), "file".to_owned())
            .vault_prompt(prompt)
            .preview_callback(Arc::new(FakePreview {
                requests: requests.clone(),
                href: "https://example.com/login".to_owned(),
            }));
        let registry = registry_with(config);

        let out = call(
            &registry,
            json!({ "action": "save_login", "target": "preview" }),
        )
        .await;
        assert_eq!(out["is_error"], false, "{out}");
        assert_eq!(out["content"]["success"], true, "{out}");
        assert_eq!(out["content"]["origin"], "https://example.com", "{out}");
        let seen = requests.lock().unwrap().clone();
        assert_eq!(seen[0], "open", "{seen:?}");
        assert_eq!(seen.last().unwrap(), "close", "{seen:?}");
        assert!(
            seen.iter()
                .filter(|r| r.as_str() == "evaluate:window.location.href")
                .count()
                >= 2,
            "origin read + recheck: {seen:?}"
        );
        assert!(
            !out.to_string().contains("correct horse battery staple"),
            "{out}"
        );
    }

    #[tokio::test]
    async fn vault_unlock_without_prompt_is_named_unavailable() {
        let dir = tempfile::tempdir().expect("tempdir");
        let config =
            local_config(dir.path()).vault_backend(Arc::new(FakeBackend::locked_manager()));
        let registry = registry_with(config);

        let out = call(
            &registry,
            json!({ "action": "unlock", "backend": "onepassword" }),
        )
        .await;
        assert_eq!(out["error_type"], "unlock_unavailable", "{out}");
        assert!(
            out["error"]
                .as_str()
                .unwrap()
                .contains("1Password is locked and this session cannot prompt"),
            "{out}"
        );

        // Absent manager: named guidance, not a silent success.
        let out = call(
            &registry,
            json!({ "action": "unlock", "backend": "bitwarden" }),
        )
        .await;
        assert_eq!(out["success"], false, "{out}");
        assert_eq!(
            out["error"], "No unlockable vault backend named 'bitwarden'.",
            "{out}"
        );
    }

    #[tokio::test]
    async fn vault_unlock_with_masked_prompt() {
        let dir = tempfile::tempdir().expect("tempdir");
        let backend = FakeBackend::locked_manager();
        let unlock_calls = backend.unlock_calls.clone();
        let prompt = Arc::new(FakePrompt {
            unlock: VaultPromptReply::Answered(secret("master-secret-1")),
            ..FakePrompt::new(true)
        });
        let config = local_config(dir.path())
            .vault_backend(Arc::new(backend))
            .vault_prompt(prompt);
        let registry = registry_with(config);

        let out = call(
            &registry,
            json!({ "action": "unlock", "backend": "onepassword" }),
        )
        .await;
        assert_eq!(out["is_error"], false, "{out}");
        assert_eq!(out["content"]["success"], true, "{out}");
        assert_eq!(out["content"]["backend"], "onepassword", "{out}");
        assert_eq!(
            unlock_calls.lock().unwrap().as_slice(),
            ["master-secret-1"],
            "master password delivered only to the backend"
        );
        assert!(
            !out.to_string().contains("master-secret-1"),
            "master password never in output: {out}"
        );

        // Second unlock: already unlocked, no prompt needed.
        let out = call(
            &registry,
            json!({ "action": "unlock", "backend": "onepassword" }),
        )
        .await;
        assert_eq!(out["content"]["already_unlocked"], true, "{out}");

        // Declined prompt on a fresh locked backend.
        let declined = registry_with(
            local_config(dir.path())
                .vault_backend(Arc::new(FakeBackend::locked_manager()))
                .vault_prompt(Arc::new(FakePrompt::new(true))),
        );
        let out = call(
            &declined,
            json!({ "action": "unlock", "backend": "onepassword" }),
        )
        .await;
        assert_eq!(out["error_type"], "unlock_cancelled", "{out}");
        assert_eq!(
            out["error"], "The user declined to unlock 1Password.",
            "{out}"
        );
    }

    #[tokio::test]
    async fn vault_plain_secret_args_are_refused_without_prompting() {
        let dir = tempfile::tempdir().expect("tempdir");
        let (url, _connections) = spawn_counting_cdp().await;
        let prompt = Arc::new(FakePrompt::saving(true, "user@example.com", "prompt-pw"));
        let calls = prompt.calls.clone();
        let config = BrowserExecConfig::new(Some(url))
            .vault_profile(dir.path().to_path_buf(), "file".to_owned())
            .vault_prompt(prompt);
        let registry = registry_with(config);

        let out = call(
            &registry,
            json!({ "action": "save_login", "password": "hunter2" }),
        )
        .await;
        assert_eq!(out["error_type"], "plain_secret_refused", "{out}");
        assert!(
            !out.to_string().contains("hunter2"),
            "secret value never echoed: {out}"
        );
        assert!(
            calls.lock().unwrap().is_empty(),
            "prompt never asked: {:?}",
            calls.lock().unwrap()
        );
        let listed = call(&registry, json!({ "action": "list" })).await;
        assert_eq!(
            listed["content"]["items"].as_array().unwrap().len(),
            0,
            "nothing stored: {listed}"
        );
    }

    #[tokio::test]
    async fn vault_unknown_action_and_invalid_target_messages() {
        let dir = tempfile::tempdir().expect("tempdir");
        let registry = registry_with(local_config(dir.path()));

        let out = call(&registry, json!({ "action": "bogus" })).await;
        assert_eq!(
            out["error"],
            "Unknown action 'bogus'; use list, fill, save_login, enter_code or unlock.",
            "{out}"
        );

        let out = call(
            &registry,
            json!({ "action": "fill", "handle": "vault_0123456789ab", "target": "sideways" }),
        )
        .await;
        assert_eq!(out["error_type"], "invalid_target", "{out}");
        assert_eq!(
            out["error"], "target must be 'browser' or 'preview'.",
            "{out}"
        );

        // Fill before G2e: named unavailable, nothing resolved.
        let out = call(
            &registry,
            json!({ "action": "fill", "handle": "vault_0123456789ab" }),
        )
        .await;
        assert_eq!(out["error_type"], "fill_unavailable", "{out}");
    }

    // ── G2d manager adapters (fake CLIs, managers.rs test style) ────

    #[cfg(unix)]
    fn write_manager_executable(dir: &Path, name: &str, body: &str) -> PathBuf {
        use std::os::unix::fs::PermissionsExt as _;
        let path = dir.join(name);
        std::fs::write(&path, body).expect("write fake cli");
        let mut perm = std::fs::metadata(&path).expect("metadata").permissions();
        perm.set_mode(0o755);
        std::fs::set_permissions(&path, perm).expect("chmod fake cli");
        path
    }

    #[cfg(unix)]
    fn manager_snapshot() -> Vec<(String, String)> {
        vec![
            ("PATH".into(), "/usr/bin:/bin".into()),
            ("HOME".into(), "/tmp".into()),
            ("CANARY_SECRET".into(), "dummy-canary-value".into()),
        ]
    }

    #[cfg(unix)]
    const VAULT_MANAGER_OP_FAKE: &str = r#"#!/bin/sh
DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
printf 'ARGV:%s\n' "$*" >> "$DIR/capture.txt"
if [ -n "${CANARY_SECRET:-}" ]; then echo "canary:yes" >> "$DIR/capture.txt"; else echo "canary:no" >> "$DIR/capture.txt"; fi
if [ "$1" = "signin" ]; then
  IFS= read -r pw || pw=""
  if [ "$pw" = "dummy-test-secret" ]; then echo "stdinmatch:yes" >> "$DIR/capture.txt"; printf 'dummy-op-session-token\n'; exit 0; fi
  echo "stdinmatch:no" >> "$DIR/capture.txt"; echo "signin rejected" >&2; exit 1
fi
if [ "$1" = "item" ] && [ "$2" = "list" ]; then cat "$DIR/op-list.json"; exit 0; fi
if [ "$1" = "item" ] && [ "$2" = "get" ]; then
  case "$*" in *"--otp"*) printf '123456\n';; *) printf 'dummy-login-password\n';; esac
  exit 0
fi
echo "unexpected argv" >&2; exit 1
"#;

    #[cfg(unix)]
    const VAULT_MANAGER_BW_FAKE: &str = r#"#!/bin/sh
DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
printf 'ARGV:%s\n' "$*" >> "$DIR/capture.txt"
if [ -n "${CANARY_SECRET:-}" ]; then echo "canary:yes" >> "$DIR/capture.txt"; else echo "canary:no" >> "$DIR/capture.txt"; fi
if [ "$1" = "unlock" ]; then
  if [ "${HERMES_BW_MASTER:-}" = "dummy-test-secret" ]; then echo "bwmastermatch:yes" >> "$DIR/capture.txt"; printf 'dummy-bw-session-token\n'; exit 0; fi
  echo "bwmastermatch:no" >> "$DIR/capture.txt"; echo "unlock rejected" >&2; exit 1
fi
if [ "$1" = "list" ]; then cat "$DIR/bw-list.json"; exit 0; fi
if [ "$1" = "get" ] && [ "$2" = "password" ]; then printf 'dummy-login-password\n'; exit 0; fi
if [ "$1" = "get" ] && [ "$2" = "totp" ]; then printf '654321\n'; exit 0; fi
echo "unexpected argv" >&2; exit 1
"#;

    #[cfg(unix)]
    #[test]
    fn vault_manager_onepassword_adapter_unlocks_lists_resolves_and_mints_otp() {
        use hermes_browser::credential_vault::managers::{OnePasswordConfig, OnePasswordSecrets};
        let dir = tempfile::tempdir().expect("tempdir");
        let bin = write_manager_executable(dir.path(), "op", VAULT_MANAGER_OP_FAKE);
        std::fs::write(
            dir.path().join("op-list.json"),
            r#"[{"id":"opitem1","title":"Example","additional_information":"alice@example.com","vault":{"id":"vault1"},"urls":[{"href":"https://example.com/login"}]}]"#,
        )
        .expect("write op list");
        let profile = format!("{}-op-adapter", dir.path().display());
        let backend = OnePasswordVaultBackend::new(
            OnePasswordConfig {
                binary_path: bin.display().to_string(),
                account: "myacct".to_string(),
                ..Default::default()
            },
            OnePasswordSecrets::default(),
            profile,
        )
        .with_env_snapshot(manager_snapshot());

        assert_eq!(backend.name(), "onepassword");
        assert_eq!(backend.display_name(), "1Password");
        assert!(backend.needs_unlock());
        assert!(!backend.is_unlocked(), "locked before unlock");
        assert!(
            matches!(
                backend.resolve_secret("op:opitem1"),
                Err(CredentialVaultError::Locked)
            ),
            "locked adapter refuses resolution"
        );

        backend
            .unlock(secret("dummy-test-secret"))
            .expect("adapter unlock forwards master");
        assert!(backend.is_unlocked(), "unlock flips adapter state");
        let capture = std::fs::read_to_string(dir.path().join("capture.txt")).expect("capture");
        assert!(
            capture.contains("stdinmatch:yes"),
            "master arrived on stdin"
        );
        assert!(
            !capture.contains("dummy-test-secret"),
            "master never in argv or capture"
        );
        assert!(capture.contains("canary:no"), "snapshot canary scrubbed");

        let items = backend.list_items().expect("list");
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].handle, "op:opitem1");
        assert_eq!(items[0].label, "Example");
        assert_eq!(items[0].identifier.as_deref(), Some("alice@example.com"));
        assert!(
            !format!("{items:?}").contains("dummy-login-password"),
            "listing is metadata only"
        );

        let resolved = backend.resolve_secret("op:opitem1").expect("resolve");
        assert_eq!(resolved.kind(), VaultKind::Login);
        assert_eq!(
            resolved.get("password").expect("password").expose_secret(),
            "dummy-login-password"
        );
        assert!(
            resolved.get("otp_secret").is_none(),
            "manager payload carries no TOTP seed"
        );

        // The OTP override mints through the manager; the trait
        // default (seed minting) would answer None here.
        let code = backend
            .resolve_otp_code("op:opitem1")
            .expect("otp resolve")
            .expect("manager-minted code");
        assert_eq!(code.expose_secret(), "123456");

        let refused = backend.save_login(
            "https://example.com",
            "Example",
            "alice@example.com",
            secret("dummy-save-pw"),
        );
        let refused = refused.expect_err("managers refuse saved logins");
        assert!(
            refused
                .to_string()
                .contains("1Password does not accept saved logins"),
            "{refused}"
        );
        assert!(!refused.to_string().contains("dummy-save-pw"));
    }

    #[cfg(unix)]
    #[test]
    fn vault_manager_bitwarden_adapter_unlocks_lists_resolves_and_mints_otp() {
        use hermes_browser::credential_vault::managers::BitwardenConfig;
        let dir = tempfile::tempdir().expect("tempdir");
        let bin = write_manager_executable(dir.path(), "bw", VAULT_MANAGER_BW_FAKE);
        std::fs::write(
            dir.path().join("bw-list.json"),
            r#"[{"id":"bwitem1","type":1,"name":"Example","login":{"username":"bob","uris":[{"uri":"https://example.com/login","match":1}]}}]"#,
        )
        .expect("write bw list");
        let profile = format!("{}-bw-adapter", dir.path().display());
        let backend = BitwardenVaultBackend::new(
            BitwardenConfig {
                binary_path: bin.display().to_string(),
                ..Default::default()
            },
            profile,
        )
        .with_env_snapshot(manager_snapshot());

        assert_eq!(backend.name(), "bitwarden");
        assert_eq!(backend.display_name(), "Bitwarden");
        assert!(backend.needs_unlock());
        assert!(!backend.is_unlocked(), "locked before unlock");
        assert!(
            matches!(
                backend.resolve_secret("bw:bwitem1"),
                Err(CredentialVaultError::Locked)
            ),
            "locked adapter refuses resolution"
        );

        backend
            .unlock(secret("dummy-test-secret"))
            .expect("adapter unlock forwards master");
        assert!(backend.is_unlocked(), "unlock flips adapter state");
        let capture = std::fs::read_to_string(dir.path().join("capture.txt")).expect("capture");
        assert!(
            capture.contains("bwmastermatch:yes"),
            "master arrived in child env"
        );
        assert!(
            !capture.contains("dummy-test-secret"),
            "master never in argv or capture"
        );
        assert!(capture.contains("canary:no"), "snapshot canary scrubbed");

        let items = backend.list_items().expect("list");
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].handle, "bw:bwitem1");
        assert_eq!(items[0].label, "Example");
        assert_eq!(items[0].identifier.as_deref(), Some("bob"));
        assert!(
            !format!("{items:?}").contains("dummy-login-password"),
            "listing is metadata only"
        );

        let resolved = backend.resolve_secret("bw:bwitem1").expect("resolve");
        assert_eq!(resolved.kind(), VaultKind::Login);
        assert_eq!(
            resolved.get("password").expect("password").expose_secret(),
            "dummy-login-password"
        );
        assert!(
            resolved.get("otp_secret").is_none(),
            "manager payload carries no TOTP seed"
        );

        let code = backend
            .resolve_otp_code("bw:bwitem1")
            .expect("otp resolve")
            .expect("manager-minted code");
        assert_eq!(code.expose_secret(), "654321");

        let refused = backend.save_login(
            "https://example.com",
            "Example",
            "bob",
            secret("dummy-save-pw"),
        );
        let refused = refused.expect_err("managers refuse saved logins");
        assert!(
            refused
                .to_string()
                .contains("Bitwarden does not accept saved logins"),
            "{refused}"
        );
        assert!(!refused.to_string().contains("dummy-save-pw"));
    }
}
