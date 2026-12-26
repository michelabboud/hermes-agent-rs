//! Durable local credential vault (Plan 08 G2b).
//!
//! An explicitly versioned Rust store at `<profile>/vault/vault-rs.json.enc`
//! (the Python encrypted vault `vault.json.enc` is never read or written
//! here; import stays a separate concern because formats and keychain
//! ownership differ). The file is a small JSON envelope — format tag,
//! version, hex nonce, hex ciphertext — around an AES-256-GCM payload.
//! The format/version plus the canonical vault directory are bound as
//! AAD, so ciphertext copied to another profile does not authenticate.
//!
//! The 32-byte key lives either in the distinct 0600 Rust key file
//! `vault-rs.key` (`key_storage: file`, the default) or in an injected
//! OS keychain (`keychain` mode) behind the profile-owned pointer file
//! `vault-rs.keyref`, mirroring Python `agent/vault_keychain.py`
//! (service name, random `vault-<hex>` account, `vault_dir` ownership).
//! There is no plaintext fallback: keychain mode without an injected
//! store, or with a store that errors, refuses before writing anything.
//! A key is never minted over a ciphertext that cannot be opened.
//!
//! Every operation runs under an exclusive cross-process flock on
//! `vault-rs.lock` covering load/decrypt/update/write; publication uses
//! hermes-config's same-directory atomic write (0600 from birth) plus a
//! directory fsync. Malformed, unknown-version, oversized, symlinked or
//! wrong-key files are rejected before any write, with diagnostics that
//! name the problem class only — never raw records, keys or ciphertext.

use super::{
    CredentialVaultBackend, CredentialVaultError, LOGIN_IDENTIFIER_TYPES, LoginIdentifier,
    REQUIRED_ADDRESS_FIELDS, REQUIRED_PAYMENT_FIELDS, VaultItemMeta, VaultKind, VaultSecret,
    normalize_origin,
};
use hermes_security::CredentialStore;
use ring::aead::{AES_256_GCM, Aad, LessSafeKey, Nonce, UnboundKey};
use ring::hmac::{HMAC_SHA1_FOR_LEGACY_USE_ONLY, Key, sign};
use ring::rand::{SecureRandom, SystemRandom};
use secrecy::{ExposeSecret, SecretBox, SecretString};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Envelope format tag written into every vault file.
const FORMAT: &str = "hermes-vault-rs";
/// Envelope and payload version. Unknown versions are refused, never rewritten.
const VERSION: u32 = 1;
/// Vault ciphertext file name inside `<profile>/vault`.
const VAULT_FILE: &str = "vault-rs.json.enc";
/// Rust key file name (distinct from Python's `vault.key`).
const KEY_FILE: &str = "vault-rs.key";
/// Keychain pointer file name (distinct from Python's `vault.keyref`).
const REF_FILE: &str = "vault-rs.keyref";
/// Cross-process lock file name (distinct from Python's `.vault.lock`).
const LOCK_FILE: &str = "vault-rs.lock";
/// Keychain service name, shared with Python `vault_keychain.SERVICE`.
/// Accounts are random per profile, so entries never collide.
const KEYCHAIN_SERVICE: &str = "Hermes Agent vault key";
const KEY_LEN: usize = 32;
const NONCE_LEN: usize = 12;
/// Refuse vault files larger than this before reading them into memory.
const MAX_VAULT_BYTES: u64 = 16 * 1024 * 1024;
/// Key files hold 64 hex chars plus whitespace; anything bigger is malformed.
const MAX_KEY_FILE_BYTES: u64 = 1024;
const MAX_REF_BYTES: u64 = 64 * 1024;
/// How long a writer waits for the cross-process lock before refusing.
const LOCK_PATIENCE: Duration = Duration::from_secs(10);
const LOCK_POLL: Duration = Duration::from_millis(25);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyStorage {
    File,
    Keychain,
}

impl KeyStorage {
    fn parse(raw: &str) -> Result<Self, CredentialVaultError> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "" | "file" => Ok(Self::File),
            "keychain" => Ok(Self::Keychain),
            other => Err(CredentialVaultError::Backend(format!(
                "vault.key_storage must be \"file\" or \"keychain\" (got {other:?})"
            ))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::File => "file",
            Self::Keychain => "keychain",
        }
    }
}

/// Verified live location of the vault key (F25 status/migration
/// report). `storage` is `None` only when no key exists anywhere and
/// no ciphertext is present. `path`/`account`/`service` are the
/// non-secret locator for the live copy. `pending_old_copy_removal`
/// means a published migration still has a second usable copy to
/// retire. `configured_storage` is the new-vault preference this
/// handle was opened with; persisting preference changes is the
/// caller's config write.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VaultKeyLocation {
    pub storage: Option<KeyStorage>,
    pub path: Option<PathBuf>,
    pub account: Option<String>,
    pub service: Option<String>,
    pub pending_old_copy_removal: bool,
    pub configured_storage: KeyStorage,
    pub has_ciphertext: bool,
}

/// Metadata-only view of a local vault record including creation and
/// update timestamps. Never contains secret values.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalVaultRecordMeta {
    pub id: String,
    pub kind: VaultKind,
    pub label: String,
    pub origin: Option<String>,
    #[serde(default)]
    pub allowed_origins: Vec<String>,
    pub identifier: Option<String>,
    pub identifier_type: Option<String>,
    pub has_otp: bool,
    pub created_at: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub updated_at: Option<String>,
}

/// Typed login record input for [`LocalCredentialVault::add_login_record`].
/// `Debug` omits secret values.
pub struct LoginInput {
    pub label: String,
    pub origin: String,
    pub identifier_type: Option<String>,
    pub identifier: String,
    pub password: SecretString,
    pub otp_secret: Option<SecretString>,
}

impl std::fmt::Debug for LoginInput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LoginInput")
            .field("label", &self.label)
            .field("origin", &self.origin)
            .field("identifier_type", &self.identifier_type)
            .field("identifier", &self.identifier)
            .field("has_password", &!self.password.expose_secret().is_empty())
            .field(
                "has_otp",
                &self
                    .otp_secret
                    .as_ref()
                    .is_some_and(|s| !s.expose_secret().trim().is_empty()),
            )
            .finish()
    }
}

/// Typed payment record input for [`LocalCredentialVault::add_payment`].
/// `Debug` omits secret values.
pub struct PaymentInput {
    pub label: String,
    pub origin: Option<String>,
    pub card_number: SecretString,
    pub cardholder_name: Option<SecretString>,
    pub exp_month: SecretString,
    pub exp_year: SecretString,
    pub cvc: SecretString,
    pub billing_postal_code: Option<SecretString>,
}

impl std::fmt::Debug for PaymentInput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PaymentInput")
            .field("label", &self.label)
            .field("origin", &self.origin)
            .field(
                "has_card_number",
                &!self.card_number.expose_secret().trim().is_empty(),
            )
            .field(
                "has_cardholder_name",
                &self
                    .cardholder_name
                    .as_ref()
                    .is_some_and(|s| !s.expose_secret().trim().is_empty()),
            )
            .field(
                "has_exp_month",
                &!self.exp_month.expose_secret().trim().is_empty(),
            )
            .field(
                "has_exp_year",
                &!self.exp_year.expose_secret().trim().is_empty(),
            )
            .field("has_cvc", &!self.cvc.expose_secret().trim().is_empty())
            .field(
                "has_billing_postal_code",
                &self
                    .billing_postal_code
                    .as_ref()
                    .is_some_and(|s| !s.expose_secret().trim().is_empty()),
            )
            .finish()
    }
}

/// Typed address record input for [`LocalCredentialVault::add_address`].
/// `Debug` omits secret values.
pub struct AddressInput {
    pub label: String,
    pub origin: Option<String>,
    pub address_line1: SecretString,
    pub address_line2: Option<SecretString>,
    pub city: SecretString,
    pub state: Option<SecretString>,
    pub postal_code: SecretString,
    pub country: SecretString,
}

impl std::fmt::Debug for AddressInput {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AddressInput")
            .field("label", &self.label)
            .field("origin", &self.origin)
            .field(
                "has_address_line1",
                &!self.address_line1.expose_secret().trim().is_empty(),
            )
            .field(
                "has_address_line2",
                &self
                    .address_line2
                    .as_ref()
                    .is_some_and(|s| !s.expose_secret().trim().is_empty()),
            )
            .field("has_city", &!self.city.expose_secret().trim().is_empty())
            .field(
                "has_state",
                &self
                    .state
                    .as_ref()
                    .is_some_and(|s| !s.expose_secret().trim().is_empty()),
            )
            .field(
                "has_postal_code",
                &!self.postal_code.expose_secret().trim().is_empty(),
            )
            .field(
                "has_country",
                &!self.country.expose_secret().trim().is_empty(),
            )
            .finish()
    }
}

/// One stored vault record (the encrypted payload shape).
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
struct StoredRecord {
    id: String,
    kind: String,
    label: String,
    origin: Option<String>,
    #[serde(default)]
    allowed_origins: Vec<String>,
    identifier_type: Option<String>,
    identifier: Option<String>,
    created_at: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    updated_at: Option<String>,
    secret: BTreeMap<String, String>,
}

impl std::fmt::Debug for StoredRecord {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let secret_fields: Vec<&str> = self.secret.keys().map(String::as_str).collect();
        f.debug_struct("StoredRecord")
            .field("id", &self.id)
            .field("kind", &self.kind)
            .field("label", &self.label)
            .field("origin", &self.origin)
            .field("allowed_origins", &self.allowed_origins)
            .field("identifier_type", &self.identifier_type)
            .field("identifier", &self.identifier)
            .field("created_at", &self.created_at)
            .field("updated_at", &self.updated_at)
            .field("secret_fields", &secret_fields)
            .finish()
    }
}

/// Encrypted payload: versioned record list.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct Payload {
    version: u32,
    items: Vec<StoredRecord>,
}

/// On-disk envelope. Only format/version/nonce/ciphertext — no plaintext records.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct Envelope {
    format: String,
    version: u32,
    nonce: String,
    ciphertext: String,
}

/// Durable encrypted vault for one profile. Construct with
/// [`LocalCredentialVault::open`]; the key is loaded (or, for a fresh
/// profile with no ciphertext, generated) at open and verified against
/// any existing ciphertext before the handle is returned, so a corrupt
/// or wrong-key vault fails here instead of at first write.
pub struct LocalCredentialVault {
    vault_dir: PathBuf,
    vault_path: PathBuf,
    key_path: PathBuf,
    ref_path: PathBuf,
    lock_path: PathBuf,
    keychain: Option<Arc<dyn CredentialStore>>,
    key_storage: KeyStorage,
    aad: Vec<u8>,
    key: SecretBox<[u8; KEY_LEN]>,
}

impl std::fmt::Debug for LocalCredentialVault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LocalCredentialVault")
            .field("vault_dir", &self.vault_dir)
            .field("key_storage", &self.key_storage.as_str())
            .field("keychain_injected", &self.keychain.is_some())
            .finish_non_exhaustive()
    }
}

impl LocalCredentialVault {
    /// Open the vault under `profile` (`<profile>/vault/`), loading or
    /// creating the key per `key_storage` (`"file"` default, or
    /// `"keychain"`). Keychain mode requires an injected
    /// [`CredentialStore`]; there is no plaintext fallback. Existing
    /// ciphertext is decrypted once here so corruption, an unknown
    /// version or a wrong key refuses the open without touching the file.
    pub fn open(
        profile: &Path,
        keychain: Option<Arc<dyn CredentialStore>>,
        key_storage: &str,
    ) -> Result<Self, CredentialVaultError> {
        let key_storage = KeyStorage::parse(key_storage)?;
        if key_storage == KeyStorage::Keychain && keychain.is_none() {
            return Err(CredentialVaultError::Backend(
                "vault.key_storage is keychain but no OS keychain provider was injected; \
                 refusing to fall back to a key file"
                    .to_string(),
            ));
        }
        let vault_dir = ensure_owner_only_dir(&profile.join("vault"))?;
        let vault = Self {
            vault_path: vault_dir.join(VAULT_FILE),
            key_path: vault_dir.join(KEY_FILE),
            ref_path: vault_dir.join(REF_FILE),
            lock_path: vault_dir.join(LOCK_FILE),
            aad: format!("{FORMAT}:v{VERSION}:{}", vault_dir.display()).into_bytes(),
            vault_dir,
            keychain,
            key_storage,
            key: SecretBox::new(Box::new([0u8; KEY_LEN])),
        };
        let _lock = vault.acquire_lock()?;
        vault.check_paths()?;
        let key = load_or_create_key(&vault)?;
        let vault = Self {
            key: SecretBox::new(Box::new(key)),
            ..vault
        };
        // Verify any existing ciphertext opens before handing out the store.
        vault.read_records_locked()?;
        Ok(vault)
    }

    /// Validate one login, append it as a new record under the lock, and
    /// return its metadata. The password never leaves this call except
    /// into the encrypted payload.
    pub fn add_login(
        &self,
        origin: &str,
        label: &str,
        identifier: &str,
        password: SecretString,
    ) -> Result<VaultItemMeta, CredentialVaultError> {
        let validated = VaultSecret::login(password, None)?;
        let mut fields = BTreeMap::new();
        if let Some(pw) = validated.get("password") {
            fields.insert("password".to_string(), pw.expose_secret().to_string());
        }
        self.add_item(
            VaultKind::Login,
            label,
            Some(origin),
            Some(identifier),
            fields,
        )
    }

    /// Validate and append a typed login record (with optional
    /// explicit `identifier_type` and optional TOTP seed) under the
    /// exclusive vault lock.
    pub fn add_login_record(
        &self,
        input: LoginInput,
    ) -> Result<VaultItemMeta, CredentialVaultError> {
        let mut secret_fields = BTreeMap::new();
        secret_fields.insert("password".to_string(), input.password);
        if let Some(id_type) = input.identifier_type {
            secret_fields.insert(
                "identifier_type".to_string(),
                SecretString::new(id_type.into_boxed_str()),
            );
        }
        if let Some(otp) = input.otp_secret {
            secret_fields.insert("otp_secret".to_string(), otp);
        }
        self.add_item_secret(
            VaultKind::Login,
            &input.label,
            Some(&input.origin),
            Some(&input.identifier),
            secret_fields,
        )
    }

    /// Validate and append a typed payment record under the exclusive
    /// vault lock.
    pub fn add_payment(&self, input: PaymentInput) -> Result<VaultItemMeta, CredentialVaultError> {
        let mut secret_fields = BTreeMap::new();
        secret_fields.insert("card_number".to_string(), input.card_number);
        secret_fields.insert("exp_month".to_string(), input.exp_month);
        secret_fields.insert("exp_year".to_string(), input.exp_year);
        secret_fields.insert("cvc".to_string(), input.cvc);
        if let Some(name) = input.cardholder_name {
            secret_fields.insert("cardholder_name".to_string(), name);
        }
        if let Some(postal) = input.billing_postal_code {
            secret_fields.insert("billing_postal_code".to_string(), postal);
        }
        self.add_item_secret(
            VaultKind::Payment,
            &input.label,
            input.origin.as_deref(),
            None,
            secret_fields,
        )
    }

    /// Validate and append a typed address record under the exclusive
    /// vault lock.
    pub fn add_address(&self, input: AddressInput) -> Result<VaultItemMeta, CredentialVaultError> {
        let mut secret_fields = BTreeMap::new();
        secret_fields.insert("address_line1".to_string(), input.address_line1);
        secret_fields.insert("city".to_string(), input.city);
        secret_fields.insert("postal_code".to_string(), input.postal_code);
        secret_fields.insert("country".to_string(), input.country);
        if let Some(line2) = input.address_line2 {
            secret_fields.insert("address_line2".to_string(), line2);
        }
        if let Some(state) = input.state {
            secret_fields.insert("state".to_string(), state);
        }
        self.add_item_secret(
            VaultKind::Address,
            &input.label,
            input.origin.as_deref(),
            None,
            secret_fields,
        )
    }

    /// Validate and append any of the three vault kinds (login,
    /// payment, address) under the lock, returning its metadata.
    /// `fields` is the caller-supplied secret map: unknown and blank
    /// entries are dropped by the G2a validators, then required
    /// fields must remain. Logins require an origin and identifier;
    /// payment/address origins are optional (a blank origin stores
    /// none, so the item lists but is never offered for fill).
    /// Secret values are stored only into the encrypted payload.
    pub fn add_item(
        &self,
        kind: VaultKind,
        label: &str,
        origin: Option<&str>,
        identifier: Option<&str>,
        fields: BTreeMap<String, String>,
    ) -> Result<VaultItemMeta, CredentialVaultError> {
        let secret_fields: BTreeMap<String, SecretString> = fields
            .into_iter()
            .map(|(name, value)| (name, SecretString::new(value.into_boxed_str())))
            .collect();
        self.add_item_secret(kind, label, origin, identifier, secret_fields)
    }

    fn add_item_secret(
        &self,
        kind: VaultKind,
        label: &str,
        origin: Option<&str>,
        identifier: Option<&str>,
        mut secret_fields: BTreeMap<String, SecretString>,
    ) -> Result<VaultItemMeta, CredentialVaultError> {
        let label = label.trim();
        if label.is_empty() {
            return Err(CredentialVaultError::InvalidItem(
                "label is required".to_string(),
            ));
        }
        match kind {
            VaultKind::Login => {
                let origin = normalize_origin(origin.unwrap_or(""))?;
                let identifier = identifier.unwrap_or("").trim();
                if identifier.is_empty() {
                    return Err(CredentialVaultError::InvalidItem(
                        "login items require identifier and password".to_string(),
                    ));
                }
                let identifier_type = match secret_fields.remove("identifier_type") {
                    Some(raw) => LoginIdentifier::new(raw.expose_secret().trim(), identifier)?
                        .identifier_type()
                        .to_string(),
                    None => infer_identifier_type(identifier).to_string(),
                };
                let password = secret_fields
                    .remove("password")
                    .unwrap_or_else(|| SecretString::new(String::new().into_boxed_str()));
                let otp = match secret_fields.remove("otp_secret") {
                    Some(seed) if !seed.expose_secret().trim().is_empty() => {
                        normalize_otp_secret(seed.expose_secret())?;
                        Some(seed)
                    }
                    _ => None,
                };
                let validated = VaultSecret::login(password, otp)?;
                self.append_record(StoredRecord {
                    id: String::new(),
                    kind: VaultKind::Login.as_str().to_string(),
                    label: label.to_string(),
                    origin: Some(origin),
                    allowed_origins: Vec::new(),
                    identifier_type: Some(identifier_type),
                    identifier: Some(identifier.to_string()),
                    created_at: rfc3339_now(),
                    updated_at: None,
                    secret: kept_fields(&validated),
                })
            }
            VaultKind::Payment => {
                let validated = VaultSecret::payment(secret_fields)?;
                self.append_record(StoredRecord {
                    id: String::new(),
                    kind: VaultKind::Payment.as_str().to_string(),
                    label: label.to_string(),
                    origin: normalize_optional_origin(origin)?,
                    allowed_origins: Vec::new(),
                    identifier_type: None,
                    identifier: None,
                    created_at: rfc3339_now(),
                    updated_at: None,
                    secret: kept_fields(&validated),
                })
            }
            VaultKind::Address => {
                let validated = VaultSecret::address(secret_fields)?;
                self.append_record(StoredRecord {
                    id: String::new(),
                    kind: VaultKind::Address.as_str().to_string(),
                    label: label.to_string(),
                    origin: normalize_optional_origin(origin)?,
                    allowed_origins: Vec::new(),
                    identifier_type: None,
                    identifier: None,
                    created_at: rfc3339_now(),
                    updated_at: None,
                    secret: kept_fields(&validated),
                })
            }
        }
    }

    /// Edit a local vault item in place under the exclusive lock.
    ///
    /// `None` keeps the stored `label` / `origin`. `secret_patch` is a
    /// partial map: omitted keys keep their stored values; `None` or an
    /// empty/whitespace value removes optional fields (`otp_secret`,
    /// `address_line2`, ...) and rejects required fields (`password`,
    /// `identifier`, `card_number`, ...). `id`, `kind`, and `created_at`
    /// never change; `updated_at` is set to the current UTC timestamp.
    pub fn update_item(
        &self,
        handle: &str,
        label: Option<&str>,
        origin: Option<&str>,
        secret_patch: &BTreeMap<String, Option<SecretString>>,
    ) -> Result<VaultItemMeta, CredentialVaultError> {
        self.update_item_inner(None, handle, label, origin, secret_patch)
    }

    /// Edit a local login record in place under the exclusive lock,
    /// refusing handles belonging to another kind.
    pub fn update_login(
        &self,
        handle: &str,
        label: Option<&str>,
        origin: Option<&str>,
        secret_patch: &BTreeMap<String, Option<SecretString>>,
    ) -> Result<VaultItemMeta, CredentialVaultError> {
        self.update_item_inner(Some(VaultKind::Login), handle, label, origin, secret_patch)
    }

    /// Edit a local payment record in place under the exclusive lock,
    /// refusing handles belonging to another kind.
    pub fn update_payment(
        &self,
        handle: &str,
        label: Option<&str>,
        origin: Option<&str>,
        secret_patch: &BTreeMap<String, Option<SecretString>>,
    ) -> Result<VaultItemMeta, CredentialVaultError> {
        self.update_item_inner(
            Some(VaultKind::Payment),
            handle,
            label,
            origin,
            secret_patch,
        )
    }

    /// Edit a local address record in place under the exclusive lock,
    /// refusing handles belonging to another kind.
    pub fn update_address(
        &self,
        handle: &str,
        label: Option<&str>,
        origin: Option<&str>,
        secret_patch: &BTreeMap<String, Option<SecretString>>,
    ) -> Result<VaultItemMeta, CredentialVaultError> {
        self.update_item_inner(
            Some(VaultKind::Address),
            handle,
            label,
            origin,
            secret_patch,
        )
    }

    fn update_item_inner(
        &self,
        expected_kind: Option<VaultKind>,
        handle: &str,
        label: Option<&str>,
        origin: Option<&str>,
        secret_patch: &BTreeMap<String, Option<SecretString>>,
    ) -> Result<VaultItemMeta, CredentialVaultError> {
        let handle = handle.trim();
        if handle.is_empty() {
            return Err(CredentialVaultError::InvalidItem(
                "id is required".to_string(),
            ));
        }
        let _lock = self.acquire_lock()?;
        self.check_paths()?;
        let mut records = self.read_records_locked()?;
        let Some(index) = records.iter().position(|record| record.id == handle) else {
            return Err(CredentialVaultError::NotFound(handle.to_string()));
        };
        let actual_kind = parse_record_kind(&records[index].kind)?;
        if let Some(expected) = expected_kind
            && actual_kind != expected
        {
            return Err(CredentialVaultError::InvalidItem(format!(
                "vault item kind mismatch: expected {}, found {}",
                expected.as_str(),
                actual_kind.as_str()
            )));
        }
        let next_label = match label {
            None => records[index].label.trim().to_string(),
            Some(raw) => raw.trim().to_string(),
        };
        if next_label.is_empty() {
            return Err(CredentialVaultError::InvalidItem(
                "label is required".to_string(),
            ));
        }
        let next_origin = match actual_kind {
            VaultKind::Login => Some(normalize_origin(
                origin.or(records[index].origin.as_deref()).unwrap_or(""),
            )?),
            VaultKind::Payment | VaultKind::Address => match origin {
                None => records[index].origin.clone(),
                Some(raw) => normalize_optional_origin(Some(raw))?,
            },
        };
        let mut merged: BTreeMap<String, SecretString> = records[index]
            .secret
            .iter()
            .map(|(k, v)| (k.clone(), SecretString::new(v.clone().into_boxed_str())))
            .collect();
        let (next_identifier, next_identifier_type, validated) = match actual_kind {
            VaultKind::Login => {
                let mut next_identifier = records[index].identifier.clone();
                let mut next_identifier_type = records[index].identifier_type.clone();
                for (key, value) in secret_patch {
                    match key.as_str() {
                        "identifier" => match value {
                            Some(val) if !val.expose_secret().trim().is_empty() => {
                                next_identifier = Some(val.expose_secret().trim().to_string());
                            }
                            _ => {
                                return Err(CredentialVaultError::InvalidItem(
                                    "login items require identifier and password".to_string(),
                                ));
                            }
                        },
                        "identifier_type" => match value {
                            Some(val)
                                if LOGIN_IDENTIFIER_TYPES.contains(&val.expose_secret().trim()) =>
                            {
                                next_identifier_type = Some(val.expose_secret().trim().to_string());
                            }
                            _ => {
                                return Err(CredentialVaultError::InvalidItem(format!(
                                    "identifier_type must be one of {LOGIN_IDENTIFIER_TYPES:?}"
                                )));
                            }
                        },
                        "password" => match value {
                            Some(val) if !val.expose_secret().is_empty() => {
                                merged.insert(
                                    "password".to_string(),
                                    SecretString::new(
                                        val.expose_secret().to_owned().into_boxed_str(),
                                    ),
                                );
                            }
                            _ => {
                                merged.remove("password");
                            }
                        },
                        "otp_secret" => match value {
                            Some(val) if !val.expose_secret().trim().is_empty() => {
                                merged.insert(
                                    "otp_secret".to_string(),
                                    SecretString::new(
                                        val.expose_secret().to_owned().into_boxed_str(),
                                    ),
                                );
                            }
                            _ => {
                                merged.remove("otp_secret");
                            }
                        },
                        _ => {}
                    }
                }
                let identifier = next_identifier
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        CredentialVaultError::InvalidItem(
                            "login items require identifier and password".to_string(),
                        )
                    })?
                    .to_string();
                let identifier_type = match next_identifier_type {
                    Some(raw) => LoginIdentifier::new(raw.trim(), &identifier)?
                        .identifier_type()
                        .to_string(),
                    None => infer_identifier_type(&identifier).to_string(),
                };
                let password = merged
                    .remove("password")
                    .unwrap_or_else(|| SecretString::new(String::new().into_boxed_str()));
                let otp = match merged.remove("otp_secret") {
                    Some(seed) if !seed.expose_secret().trim().is_empty() => {
                        normalize_otp_secret(seed.expose_secret())?;
                        Some(seed)
                    }
                    _ => None,
                };
                (
                    Some(identifier),
                    Some(identifier_type),
                    VaultSecret::login(password, otp)?,
                )
            }
            VaultKind::Payment | VaultKind::Address => {
                for (key, value) in secret_patch {
                    match value {
                        Some(val) if !val.expose_secret().trim().is_empty() => {
                            merged.insert(
                                key.clone(),
                                SecretString::new(val.expose_secret().to_owned().into_boxed_str()),
                            );
                        }
                        _ => {
                            merged.remove(key);
                        }
                    }
                }
                let validated = if actual_kind == VaultKind::Payment {
                    VaultSecret::payment(merged)?
                } else {
                    VaultSecret::address(merged)?
                };
                (None, None, validated)
            }
        };
        let updated = StoredRecord {
            id: records[index].id.clone(),
            kind: records[index].kind.clone(),
            label: next_label,
            origin: next_origin,
            allowed_origins: records[index].allowed_origins.clone(),
            identifier_type: next_identifier_type,
            identifier: next_identifier,
            created_at: records[index].created_at.clone(),
            updated_at: Some(rfc3339_now()),
            secret: kept_fields(&validated),
        };
        validate_record(&updated)?;
        let meta = record_meta(&updated);
        records[index] = updated;
        self.write_records_locked(&records)?;
        Ok(meta)
    }

    /// Remove the local record with exact `handle` and `kind` under the
    /// lock. Returns `Ok(true)` when removed (and rewritten),
    /// `Ok(false)` when absent (writing nothing), or
    /// [`CredentialVaultError::InvalidItem`] on a kind mismatch (writing
    /// nothing).
    pub fn remove_item_of_kind(
        &self,
        kind: VaultKind,
        handle: &str,
    ) -> Result<bool, CredentialVaultError> {
        let _lock = self.acquire_lock()?;
        self.check_paths()?;
        let mut records = self.read_records_locked()?;
        let Some(index) = records.iter().position(|record| record.id == handle) else {
            return Ok(false);
        };
        let actual_kind = parse_record_kind(&records[index].kind)?;
        if actual_kind != kind {
            return Err(CredentialVaultError::InvalidItem(format!(
                "vault item kind mismatch: expected {}, found {}",
                kind.as_str(),
                actual_kind.as_str()
            )));
        }
        records.remove(index);
        self.write_records_locked(&records)?;
        Ok(true)
    }

    /// Metadata-only listing (including creation/update timestamps)
    /// under the exclusive lock. Never contains secret values.
    pub fn list_record_metadata(&self) -> Result<Vec<LocalVaultRecordMeta>, CredentialVaultError> {
        let _lock = self.acquire_lock()?;
        self.check_paths()?;
        Ok(self
            .read_records_locked()?
            .iter()
            .map(local_record_meta)
            .collect())
    }

    /// Metadata-only view (including creation/update timestamps) for
    /// one handle under the exclusive lock. Never contains secret values.
    pub fn record_metadata(
        &self,
        handle: &str,
    ) -> Result<Option<LocalVaultRecordMeta>, CredentialVaultError> {
        let _lock = self.acquire_lock()?;
        self.check_paths()?;
        Ok(self
            .read_records_locked()?
            .iter()
            .find(|r| r.id == handle)
            .map(local_record_meta))
    }

    /// Append one already-validated record under the lock with a
    /// freshly allocated handle, returning its metadata.
    fn append_record(
        &self,
        mut record: StoredRecord,
    ) -> Result<VaultItemMeta, CredentialVaultError> {
        let _lock = self.acquire_lock()?;
        self.check_paths()?;
        let mut records = self.read_records_locked()?;
        record.id = self.allocate_handle(&records)?;
        let meta = record_meta(&record);
        records.push(record);
        self.write_records_locked(&records)?;
        Ok(meta)
    }

    /// Remove the local record with exactly this handle under the
    /// lock. Returns `true` when a record was removed (and the vault
    /// rewritten); `false` writes nothing.
    pub fn remove_item(&self, handle: &str) -> Result<bool, CredentialVaultError> {
        let _lock = self.acquire_lock()?;
        self.check_paths()?;
        let mut records = self.read_records_locked()?;
        let before = records.len();
        records.retain(|record| record.id != handle);
        if records.len() == before {
            return Ok(false);
        }
        self.write_records_locked(&records)?;
        Ok(true)
    }

    /// Verified live location of the vault key under the lock: the
    /// copy on disk is re-read, must match the opened key, and must
    /// decrypt any existing ciphertext. Never creates a key.
    pub fn key_location(&self) -> Result<VaultKeyLocation, CredentialVaultError> {
        let _lock = self.acquire_lock()?;
        self.check_paths()?;
        let (kind, pending, keyref) = self.live_key_state_locked()?;
        let has_ciphertext = has_ciphertext(&self.vault_path);
        let Some(storage) = kind else {
            if has_ciphertext {
                return Err(missing_key_error(self));
            }
            return Ok(self.location_from(kind, pending, &keyref, has_ciphertext));
        };
        let live_key = self.load_exact_key(storage, keyref.as_ref())?;
        if live_key.as_slice() != self.key_bytes() {
            return Err(CredentialVaultError::Corrupt(
                "the live vault key location does not hold the opened vault key".to_string(),
            ));
        }
        if has_ciphertext {
            self.read_records_with_key(&live_key)?;
        }
        Ok(self.location_from(kind, pending, &keyref, has_ciphertext))
    }

    /// Move the vault key to `target` storage under the profile vault
    /// lock (F25): re-read the source, prove it decrypts, stage the
    /// same key at the destination, re-read the destination and prove
    /// it decrypts, durably publish the key reference, and only then
    /// retire the old copy. Any verification or publication failure
    /// aborts before retiring, leaving the original vault readable.
    /// A retire failure still returns the published location with
    /// `pending_old_copy_removal` set; the old usable copy remains
    /// and the migration can be retried. Persisting the
    /// `vault.key_storage` preference is the caller's config write,
    /// done before calling this so both publications precede retiring.
    /// With no key anywhere and no ciphertext there is nothing to
    /// move: the current (empty) location is returned unchanged and
    /// no key is created.
    pub fn migrate_key(
        &self,
        target: KeyStorage,
    ) -> Result<VaultKeyLocation, CredentialVaultError> {
        let _lock = self.acquire_lock()?;
        self.check_paths()?;
        let (kind, pending, keyref) = self.live_key_state_locked()?;
        let has_ciphertext = has_ciphertext(&self.vault_path);
        let Some(source_storage) = kind else {
            if has_ciphertext {
                return Err(missing_key_error(self));
            }
            return Ok(self.location_from(kind, pending, &keyref, has_ciphertext));
        };
        let source_key = self.load_exact_key(source_storage, keyref.as_ref())?;
        if source_key.as_slice() != self.key_bytes() {
            return Err(CredentialVaultError::Corrupt(
                "the live vault key location does not hold the opened vault key".to_string(),
            ));
        }
        if has_ciphertext {
            self.read_records_with_key(&source_key)?;
        }
        if source_storage == target && !pending {
            return Ok(self.location_from(kind, pending, &keyref, has_ciphertext));
        }

        // Stage the same key at the destination. An existing
        // destination copy (both-copies state) must already hold the
        // same key; it is never overwritten blindly.
        let mut staged_account: Option<String> = None;
        let mut dest_keyref: Option<Keyref> = None;
        match target {
            KeyStorage::File => {
                if path_exists(&self.key_path) {
                    let existing = self.load_exact_key(KeyStorage::File, None)?;
                    if existing != source_key {
                        return Err(CredentialVaultError::Backend(
                            "the destination vault key file does not match the live \
                             vault key; refusing to overwrite it"
                                .to_string(),
                        ));
                    }
                } else {
                    write_key_file(&self.key_path, &source_key)?;
                    fsync_dir(&self.vault_dir)?;
                }
            }
            KeyStorage::Keychain => {
                let store = self.keychain.as_deref().ok_or_else(|| {
                    CredentialVaultError::Backend(
                        "vault.key_storage is keychain but no OS keychain provider was \
                         injected; refusing to fall back to a key file"
                            .to_string(),
                    )
                })?;
                if let Some(existing_ref) = &keyref {
                    let existing = load_exact_keychain_key(
                        store,
                        &existing_ref.service,
                        &existing_ref.account,
                    )?;
                    if existing != source_key {
                        return Err(CredentialVaultError::Backend(
                            "the destination keychain entry does not match the live \
                             vault key; refusing to overwrite it"
                                .to_string(),
                        ));
                    }
                    dest_keyref = Some(Keyref {
                        service: existing_ref.service.clone(),
                        account: existing_ref.account.clone(),
                    });
                } else {
                    let account = format!("vault-{}", hex_encode(&random_bytes::<16>()?));
                    store_keychain_key(store, KEYCHAIN_SERVICE, &account, &source_key)?;
                    staged_account = Some(account.clone());
                    dest_keyref = Some(Keyref {
                        service: KEYCHAIN_SERVICE.to_string(),
                        account,
                    });
                }
            }
        }

        // Re-read the destination fresh and prove it decrypts before
        // publishing or retiring anything.
        let dest_key = match target {
            KeyStorage::File => self.load_exact_key(KeyStorage::File, None)?,
            KeyStorage::Keychain => match &dest_keyref {
                Some(dest_ref) => {
                    let store = self.keychain.as_deref().ok_or_else(|| {
                        CredentialVaultError::Backend(
                            "vault.key_storage is keychain but no OS keychain provider \
                             was injected; refusing to fall back to a key file"
                                .to_string(),
                        )
                    })?;
                    load_exact_keychain_key(store, &dest_ref.service, &dest_ref.account)?
                }
                None => {
                    return Err(CredentialVaultError::Backend(
                        "vault key migration destination was not staged".to_string(),
                    ));
                }
            },
        };
        if dest_key != source_key {
            self.cleanup_staged_entry(&staged_account);
            return Err(CredentialVaultError::Backend(
                "the migrated vault key did not read back as the live key; \
                 migration aborted before publishing, the original key copy is untouched"
                    .to_string(),
            ));
        }
        if has_ciphertext && let Err(e) = self.read_records_with_key(&dest_key) {
            self.cleanup_staged_entry(&staged_account);
            return Err(e);
        }

        // Durably publish the key reference before retiring the old
        // copy. (A file destination was already published atomically
        // by staging; the caller's config publish precedes this call.)
        if let (Some(account), Some(dest_ref)) = (&staged_account, &dest_keyref) {
            if let Err(e) = write_keyref(self, dest_ref) {
                self.cleanup_staged_entry(&staged_account);
                return Err(e);
            }
            let _ = account;
        }

        // Retire the old copy. Failure leaves it usable in place and
        // reports a retryable pending removal instead of failing the
        // published migration.
        let mut retire_pending = false;
        match target {
            KeyStorage::File => {
                // Old copy is the keychain entry named by the owned
                // keyref captured before publishing.
                match (&self.keychain, &keyref) {
                    (Some(store), Some(old_ref)) => {
                        match store.delete(&old_ref.service, &old_ref.account) {
                            Ok(_) => match std::fs::remove_file(&self.ref_path) {
                                Ok(()) => {
                                    if fsync_dir(&self.vault_dir).is_err() {
                                        retire_pending = true;
                                    }
                                }
                                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                                Err(_) => retire_pending = true,
                            },
                            Err(_) => retire_pending = true,
                        }
                    }
                    _ => retire_pending = true,
                }
            }
            KeyStorage::Keychain => match std::fs::remove_file(&self.key_path) {
                Ok(()) => {
                    if fsync_dir(&self.vault_dir).is_err() {
                        retire_pending = true;
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(_) => retire_pending = true,
            },
        }
        let (_, still_pending, _) = self.live_key_state_locked()?;
        let ciphertext_now =
            std::fs::symlink_metadata(&self.vault_path).is_ok_and(|m| m.is_file() && m.len() > 0);
        let mut location = self.location_from(
            Some(target),
            retire_pending || still_pending,
            &dest_keyref,
            ciphertext_now,
        );
        if retire_pending || still_pending {
            location.pending_old_copy_removal = true;
        }
        Ok(location)
    }

    /// Best-effort removal of the exact keychain entry this migration
    /// call just staged (never an entry merely resembling ours).
    fn cleanup_staged_entry(&self, staged_account: &Option<String>) {
        if let (Some(store), Some(account)) = (&self.keychain, staged_account) {
            let _ = store.delete(KEYCHAIN_SERVICE, account);
        }
    }

    /// Live key state from what is actually on disk: exactly one copy,
    /// both copies (pending removal; live side follows the configured
    /// preference), or none. Caller holds the lock.
    fn live_key_state_locked(
        &self,
    ) -> Result<(Option<KeyStorage>, bool, Option<Keyref>), CredentialVaultError> {
        let has_file = path_exists(&self.key_path);
        let has_ref = path_exists(&self.ref_path);
        let keyref = if has_ref {
            Some(read_keyref(self)?)
        } else {
            None
        };
        let (kind, pending) = match (has_file, has_ref) {
            (true, true) => (Some(self.key_storage), true),
            (true, false) => (Some(KeyStorage::File), false),
            (false, true) => (Some(KeyStorage::Keychain), false),
            (false, false) => (None, false),
        };
        Ok((kind, pending, keyref))
    }

    fn location_from(
        &self,
        storage: Option<KeyStorage>,
        pending: bool,
        keyref: &Option<Keyref>,
        has_ciphertext: bool,
    ) -> VaultKeyLocation {
        let (mut path, mut account, mut service) = (None, None, None);
        match storage {
            Some(KeyStorage::File) => path = Some(self.key_path.clone()),
            Some(KeyStorage::Keychain) => {
                if let Some(keyref) = keyref {
                    account = Some(keyref.account.clone());
                    service = Some(keyref.service.clone());
                }
            }
            None => {}
        }
        VaultKeyLocation {
            storage,
            path,
            account,
            service,
            pending_old_copy_removal: pending,
            configured_storage: self.key_storage,
            has_ciphertext,
        }
    }

    /// Load the exact key bytes at a storage location. Unlike
    /// [`load_or_create_key`] this never creates or recreates a key.
    /// Caller holds the lock.
    fn load_exact_key(
        &self,
        storage: KeyStorage,
        keyref: Option<&Keyref>,
    ) -> Result<[u8; KEY_LEN], CredentialVaultError> {
        match storage {
            KeyStorage::File => {
                let bytes = read_bounded(&self.key_path, MAX_KEY_FILE_BYTES)?;
                let text = std::str::from_utf8(&bytes).map_err(|_| malformed_key_file())?;
                parse_key_hex(text.trim()).ok_or_else(malformed_key_file)
            }
            KeyStorage::Keychain => {
                let keyref = keyref.ok_or_else(|| {
                    CredentialVaultError::Corrupt(
                        "vault-rs.keyref does not describe a keychain entry".to_string(),
                    )
                })?;
                let store = self.keychain.as_deref().ok_or_else(|| {
                    CredentialVaultError::Backend(
                        "the vault key is in the OS keychain but no keychain provider \
                         was injected; refusing to fall back to a key file"
                            .to_string(),
                    )
                })?;
                load_exact_keychain_key(store, &keyref.service, &keyref.account)
            }
        }
    }

    fn allocate_handle(&self, records: &[StoredRecord]) -> Result<String, CredentialVaultError> {
        for _ in 0..16 {
            let handle = format!("vault_{}", hex_encode(&random_bytes::<6>()?));
            if !records.iter().any(|r| r.id == handle) {
                return Ok(handle);
            }
        }
        Err(CredentialVaultError::Backend(
            "could not allocate a unique vault handle".to_string(),
        ))
    }

    /// Refuse symlinked vault/key/ref/lock paths. Callers hold the lock
    /// (except the lock file itself, checked again inside acquire).
    fn check_paths(&self) -> Result<(), CredentialVaultError> {
        reject_symlink(&self.vault_path)?;
        reject_symlink(&self.key_path)?;
        reject_symlink(&self.ref_path)?;
        reject_symlink(&self.lock_path)
    }

    fn acquire_lock(&self) -> Result<VaultLock, CredentialVaultError> {
        reject_symlink(&self.lock_path)?;
        let mut options = OpenOptions::new();
        options.read(true).write(true).create(true).truncate(false);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            options.mode(0o600);
        }
        let file = options
            .open(&self.lock_path)
            .map_err(|e| io_backend(&self.lock_path, &e))?;
        let started = Instant::now();
        loop {
            match lock_exclusive_nb(&file) {
                Ok(()) => return Ok(VaultLock { file }),
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                    if started.elapsed() >= LOCK_PATIENCE {
                        return Err(CredentialVaultError::Locked);
                    }
                    std::thread::sleep(LOCK_POLL);
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(io_backend(&self.lock_path, &e)),
            }
        }
    }

    fn key_bytes(&self) -> &[u8] {
        self.key.expose_secret()
    }

    /// Load and decrypt the record list under the opened key. Caller
    /// must hold the vault lock.
    fn read_records_locked(&self) -> Result<Vec<StoredRecord>, CredentialVaultError> {
        self.read_records_with_key(self.key_bytes())
    }

    /// Load and decrypt the record list under `key_bytes`. Caller must
    /// hold the vault lock. A missing vault file is an empty vault;
    /// anything present must be a well-formed current-version envelope
    /// that decrypts under the given key.
    fn read_records_with_key(
        &self,
        key_bytes: &[u8],
    ) -> Result<Vec<StoredRecord>, CredentialVaultError> {
        let meta = match std::fs::symlink_metadata(&self.vault_path) {
            Ok(meta) => meta,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(io_backend(&self.vault_path, &e)),
        };
        if meta.file_type().is_symlink() {
            return Err(symlink_error(&self.vault_path));
        }
        if !meta.is_file() {
            return Err(CredentialVaultError::Corrupt(format!(
                "{} is not a regular file",
                self.vault_path.display()
            )));
        }
        if meta.len() > MAX_VAULT_BYTES {
            return Err(CredentialVaultError::Corrupt(format!(
                "vault file exceeds the {}-byte size limit; refusing to read it",
                MAX_VAULT_BYTES
            )));
        }
        let bytes = read_bounded(&self.vault_path, MAX_VAULT_BYTES)?;
        let envelope: Envelope = serde_json::from_slice(&bytes)
            .map_err(|_| CredentialVaultError::Corrupt("vault file is malformed".to_string()))?;
        if envelope.format != FORMAT {
            return Err(CredentialVaultError::Corrupt(
                "vault file is malformed (unknown format)".to_string(),
            ));
        }
        if envelope.version != VERSION {
            return Err(CredentialVaultError::Corrupt(format!(
                "unknown vault format version {}",
                envelope.version
            )));
        }
        let nonce = hex_decode(&envelope.nonce)
            .filter(|v| v.len() == NONCE_LEN)
            .ok_or_else(|| {
                CredentialVaultError::Corrupt("vault file is malformed (bad nonce)".to_string())
            })?;
        let mut ciphertext = hex_decode(&envelope.ciphertext).ok_or_else(|| {
            CredentialVaultError::Corrupt("vault file is malformed (bad ciphertext)".to_string())
        })?;
        let unbound = UnboundKey::new(&AES_256_GCM, key_bytes).map_err(|_| {
            CredentialVaultError::Corrupt(
                "vault file could not be decrypted (key mismatch or corruption)".to_string(),
            )
        })?;
        let key = LessSafeKey::new(unbound);
        let nonce = Nonce::assume_unique_for_key(
            nonce.as_slice().try_into().expect("nonce length checked"),
        );
        let plaintext = key
            .open_in_place(nonce, Aad::from(self.aad.as_slice()), &mut ciphertext)
            .map_err(|_| {
                CredentialVaultError::Corrupt(
                    "vault file could not be decrypted (key mismatch or corruption)".to_string(),
                )
            })?;
        let payload: Payload = serde_json::from_slice(plaintext)
            .map_err(|_| CredentialVaultError::Corrupt("vault payload is malformed".to_string()))?;
        if payload.version != VERSION {
            return Err(CredentialVaultError::Corrupt(format!(
                "unknown vault payload version {}",
                payload.version
            )));
        }
        for record in &payload.items {
            validate_record(record)?;
        }
        Ok(payload.items)
    }

    /// Encrypt and atomically publish the full record list (0600,
    /// directory fsynced). Caller must hold the vault lock and must have
    /// just read the records it is replacing.
    fn write_records_locked(&self, records: &[StoredRecord]) -> Result<(), CredentialVaultError> {
        let payload = Payload {
            version: VERSION,
            items: records.to_vec(),
        };
        let plaintext = serde_json::to_vec(&payload).map_err(|e| {
            CredentialVaultError::Backend(format!("serializing vault payload: {e}"))
        })?;
        let unbound = UnboundKey::new(&AES_256_GCM, self.key_bytes()).map_err(|_| {
            CredentialVaultError::Backend("vault encryption key is invalid".to_string())
        })?;
        let key = LessSafeKey::new(unbound);
        let nonce_bytes = random_bytes::<NONCE_LEN>()?;
        let nonce = Nonce::assume_unique_for_key(nonce_bytes);
        let mut ciphertext = plaintext;
        key.seal_in_place_append_tag(nonce, Aad::from(self.aad.as_slice()), &mut ciphertext)
            .map_err(|_| CredentialVaultError::Backend("vault encryption failed".to_string()))?;
        let envelope = Envelope {
            format: FORMAT.to_string(),
            version: VERSION,
            nonce: hex_encode(&nonce_bytes),
            ciphertext: hex_encode(&ciphertext),
        };
        let bytes = serde_json::to_vec(&envelope).map_err(|e| {
            CredentialVaultError::Backend(format!("serializing vault envelope: {e}"))
        })?;
        hermes_config::atomic_write_with_mode(&self.vault_path, &bytes, 0o600)
            .map_err(|e| CredentialVaultError::Backend(format!("writing vault file: {e}")))?;
        fsync_dir(&self.vault_dir)
    }
}

impl CredentialVaultBackend for LocalCredentialVault {
    fn list(&self) -> Result<Vec<VaultItemMeta>, CredentialVaultError> {
        let _lock = self.acquire_lock()?;
        self.check_paths()?;
        Ok(self
            .read_records_locked()?
            .iter()
            .map(record_meta)
            .collect())
    }

    fn metadata(&self, handle: &str) -> Result<Option<VaultItemMeta>, CredentialVaultError> {
        let _lock = self.acquire_lock()?;
        self.check_paths()?;
        Ok(self
            .read_records_locked()?
            .iter()
            .find(|r| r.id == handle)
            .map(record_meta))
    }

    fn resolve(&self, handle: &str) -> Result<VaultSecret, CredentialVaultError> {
        let _lock = self.acquire_lock()?;
        self.check_paths()?;
        let records = self.read_records_locked()?;
        let record = records
            .iter()
            .find(|r| r.id == handle)
            .ok_or_else(|| CredentialVaultError::NotFound(handle.to_string()))?;
        let fields: BTreeMap<String, SecretString> = record
            .secret
            .iter()
            .map(|(name, value)| {
                (
                    name.clone(),
                    SecretString::new(value.clone().into_boxed_str()),
                )
            })
            .collect();
        match record.kind.as_str() {
            "payment" => VaultSecret::payment(fields),
            "address" => VaultSecret::address(fields),
            _ => {
                let password = fields.get("password").cloned().ok_or_else(|| {
                    CredentialVaultError::Corrupt("vault record is malformed".to_string())
                })?;
                let otp = fields.get("otp_secret").cloned();
                VaultSecret::login(password, otp)
            }
        }
    }

    fn is_unlocked(&self) -> bool {
        true
    }
}

// ---------------------------------------------------------------------------
// One-time codes (Plan 08 G2f): seed normalization + legacy TOTP minting.
// Ported from Python `agent/vault_store.py` (`normalize_otp_secret`,
// `totp_now`): base32 seeds (optionally inside an `otpauth://` URI),
// HMAC-SHA1, 30-second step, 6-digit codes. Errors are fixed generic
// text: they never echo seed material.
// ---------------------------------------------------------------------------

/// TOTP time step in seconds (RFC 6238 default; Python `totp_now`).
const TOTP_STEP_SECONDS: u64 = 30;
/// Code space of the 6-digit legacy algorithm.
const TOTP_DIGITS_MODULUS: u32 = 1_000_000;

/// Normalize an authenticator seed to raw bytes: an `otpauth://` URI
/// contributes its `secret` parameter; otherwise whitespace and
/// hyphens are removed, case is folded up, and the value is
/// base32-decoded (padding optional). Malformed input is one fixed
/// error that never echoes the input.
pub fn normalize_otp_secret(raw: &str) -> Result<Vec<u8>, CredentialVaultError> {
    let malformed =
        || CredentialVaultError::InvalidItem("authenticator secret is malformed".to_string());
    let mut text = raw.trim();
    if text.len() >= 10 && text[..10].eq_ignore_ascii_case("otpauth://") {
        let query = text.split('?').nth(1).ok_or_else(malformed)?;
        text = query
            .split('&')
            .filter_map(|pair| pair.split_once('='))
            .find(|(key, _)| key.eq_ignore_ascii_case("secret"))
            .map(|(_, value)| value)
            .ok_or_else(malformed)?;
    }
    let cleaned: String = text
        .chars()
        .filter(|c| !c.is_whitespace() && *c != '-')
        .collect();
    let unpadded = cleaned.trim_end_matches('=');
    if unpadded.is_empty() || !matches!(unpadded.len() % 8, 0 | 2 | 4 | 5 | 7) {
        return Err(malformed());
    }
    let upper = unpadded.to_ascii_uppercase();
    base32_decode(&upper)
        .filter(|bytes| !bytes.is_empty())
        .ok_or_else(malformed)
}

/// RFC 4648 base32 decoding of an already-uppercased, unpadded value.
/// `None` on any character outside `A-Z2-7`.
fn base32_decode(text: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(text.len() * 5 / 8);
    let mut acc: u32 = 0;
    let mut bits: u32 = 0;
    for ch in text.chars() {
        let value = match ch {
            'A'..='Z' => ch as u32 - 'A' as u32,
            '2'..='7' => ch as u32 - '2' as u32 + 26,
            _ => return None,
        };
        acc = (acc << 5) | value;
        bits += 5;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1u32 << bits) - 1;
        }
    }
    Some(out)
}

/// Mint the 6-digit TOTP code for raw seed bytes at `unix_seconds`
/// (RFC 4226 dynamic truncation over HMAC-SHA1, 30-second step).
pub fn totp_code_at(seed: &[u8], unix_seconds: u64) -> String {
    let counter = (unix_seconds / TOTP_STEP_SECONDS).to_be_bytes();
    let key = Key::new(HMAC_SHA1_FOR_LEGACY_USE_ONLY, seed);
    let digest = sign(&key, &counter);
    let mac = digest.as_ref();
    let offset = (mac[mac.len() - 1] & 0x0f) as usize;
    let binary = (((mac[offset] & 0x7f) as u32) << 24)
        | ((mac[offset + 1] as u32) << 16)
        | ((mac[offset + 2] as u32) << 8)
        | mac[offset + 3] as u32;
    format!("{:06}", binary % TOTP_DIGITS_MODULUS)
}

/// Mint the current 6-digit code from a stored authenticator seed
/// (base32 or `otpauth://` URI, per [`normalize_otp_secret`]).
pub fn totp_now(seed: &str) -> Result<SecretString, CredentialVaultError> {
    let bytes = normalize_otp_secret(seed)?;
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|_| CredentialVaultError::Backend("system clock is before the epoch".to_string()))?
        .as_secs();
    Ok(SecretString::new(
        totp_code_at(&bytes, secs).into_boxed_str(),
    ))
}

/// Plain field map of a validated secret, for storage only.
fn kept_fields(secret: &VaultSecret) -> BTreeMap<String, String> {
    secret
        .field_names()
        .into_iter()
        .filter_map(|name| {
            secret
                .get(name)
                .map(|value| (name.to_string(), value.expose_secret().to_string()))
        })
        .collect()
}

/// Normalize an optional origin: absent or blank stores `None`.
fn normalize_optional_origin(origin: Option<&str>) -> Result<Option<String>, CredentialVaultError> {
    match origin {
        None => Ok(None),
        Some(raw) if raw.trim().is_empty() => Ok(None),
        Some(raw) => Ok(Some(normalize_origin(raw)?)),
    }
}

fn parse_record_kind(raw: &str) -> Result<VaultKind, CredentialVaultError> {
    match raw {
        "login" => Ok(VaultKind::Login),
        "payment" => Ok(VaultKind::Payment),
        "address" => Ok(VaultKind::Address),
        _ => Err(CredentialVaultError::Corrupt(
            "vault record is malformed".to_string(),
        )),
    }
}

fn record_meta(record: &StoredRecord) -> VaultItemMeta {
    let kind = match record.kind.as_str() {
        "payment" => VaultKind::Payment,
        "address" => VaultKind::Address,
        _ => VaultKind::Login,
    };
    VaultItemMeta {
        handle: record.id.clone(),
        label: record.label.clone(),
        kind,
        origin: record.origin.clone(),
        allowed_origins: record.allowed_origins.clone(),
        identifier: record.identifier.clone(),
        identifier_type: record.identifier_type.clone(),
        has_otp: record.secret.contains_key("otp_secret"),
    }
}

fn local_record_meta(record: &StoredRecord) -> LocalVaultRecordMeta {
    let kind = match record.kind.as_str() {
        "payment" => VaultKind::Payment,
        "address" => VaultKind::Address,
        _ => VaultKind::Login,
    };
    LocalVaultRecordMeta {
        id: record.id.clone(),
        kind,
        label: record.label.clone(),
        origin: record.origin.clone(),
        allowed_origins: record.allowed_origins.clone(),
        identifier: record.identifier.clone(),
        identifier_type: record.identifier_type.clone(),
        has_otp: record.secret.contains_key("otp_secret"),
        created_at: record.created_at.clone(),
        updated_at: record.updated_at.clone(),
    }
}

fn validate_record(record: &StoredRecord) -> Result<(), CredentialVaultError> {
    let malformed = || CredentialVaultError::Corrupt("vault record is malformed".to_string());
    if record.id.is_empty() {
        return Err(malformed());
    }
    let required: &[&str] = match record.kind.as_str() {
        "login" => &["password"],
        "payment" => &REQUIRED_PAYMENT_FIELDS,
        "address" => &REQUIRED_ADDRESS_FIELDS,
        _ => return Err(malformed()),
    };
    for name in required {
        match record.secret.get(*name) {
            Some(value) if !value.trim().is_empty() => {}
            _ => return Err(malformed()),
        }
    }
    Ok(())
}

/// Python `browser_vault_save_login` inference: email if it contains `@`,
/// else phone when it looks like one, else username.
fn infer_identifier_type(identifier: &str) -> &'static str {
    if identifier.contains('@') {
        "email"
    } else if looks_like_phone(identifier) {
        "phone"
    } else {
        "username"
    }
}

/// Mirror of Python `_looks_like_phone`: optional `(`, optional `+`, then
/// digits and phone separators only, with at least seven digits.
fn looks_like_phone(identifier: &str) -> bool {
    let mut rest = identifier;
    if let Some(stripped) = rest.strip_prefix('(') {
        rest = stripped.trim_start_matches([' ', '\t']);
    }
    if let Some(stripped) = rest.strip_prefix('+') {
        rest = stripped;
    }
    !rest.is_empty()
        && rest
            .chars()
            .all(|c| c.is_ascii_digit() || c.is_whitespace() || matches!(c, '(' | ')' | '.' | '-'))
        && identifier.chars().filter(|c| c.is_ascii_digit()).count() >= 7
}

/// Resolve the vault key. Caller holds the lock and has symlink-checked
/// the paths. Precedence mirrors Python `_key`: an existing key file
/// wins, then the keychain entry the ref names. Creation happens only
/// when no ciphertext exists, in the configured `key_storage` mode —
/// never over an existing encrypted file, never as a plaintext fallback
/// for an unavailable keychain.
fn load_or_create_key(vault: &LocalCredentialVault) -> Result<[u8; KEY_LEN], CredentialVaultError> {
    if path_exists(&vault.key_path) {
        let bytes = read_bounded(&vault.key_path, MAX_KEY_FILE_BYTES)?;
        let text = std::str::from_utf8(&bytes).map_err(|_| malformed_key_file())?;
        return parse_key_hex(text.trim()).ok_or_else(malformed_key_file);
    }
    if path_exists(&vault.ref_path) {
        let keyref = read_keyref(vault)?;
        return load_keychain_key(vault, &keyref);
    }
    if has_ciphertext(&vault.vault_path) {
        return Err(missing_key_error(vault));
    }
    let key = random_bytes::<KEY_LEN>()?;
    match vault.key_storage {
        KeyStorage::File => {
            write_key_file(&vault.key_path, &key)?;
            fsync_dir(&vault.vault_dir)?;
            Ok(key)
        }
        KeyStorage::Keychain => {
            let store = vault.keychain.as_deref().ok_or_else(|| {
                CredentialVaultError::Backend(
                    "vault.key_storage is keychain but no OS keychain provider was injected; \
                     refusing to fall back to a key file"
                        .to_string(),
                )
            })?;
            let account = format!("vault-{}", hex_encode(&random_bytes::<16>()?));
            store_keychain_key(store, KEYCHAIN_SERVICE, &account, &key)?;
            let keyref = Keyref {
                service: KEYCHAIN_SERVICE.to_string(),
                account,
            };
            if let Err(e) = write_keyref(vault, &keyref) {
                // No pointer landed: drop the orphaned entry so a later
                // retry starts clean (best effort, like Python).
                let _ = store.delete(KEYCHAIN_SERVICE, &keyref.account);
                return Err(e);
            }
            Ok(key)
        }
    }
}

fn malformed_key_file() -> CredentialVaultError {
    CredentialVaultError::Corrupt("vault key file is malformed".to_string())
}

fn missing_key_error(vault: &LocalCredentialVault) -> CredentialVaultError {
    CredentialVaultError::Backend(format!(
        "the vault key could not be found (no key file and no usable keychain entry). \
         {} in {} was left untouched. Restore the key (copy vault-rs.key back next to it, \
         or restore the keychain entry from a keychain backup) before retrying; \
         to start over instead, delete {} (its saved items are lost).",
        vault.vault_path.display(),
        vault.vault_dir.display(),
        vault.vault_path.display()
    ))
}

/// Non-secret pointer to a keychain entry, owned by one vault directory.
#[derive(Clone)]
struct Keyref {
    service: String,
    account: String,
}

fn read_keyref(vault: &LocalCredentialVault) -> Result<Keyref, CredentialVaultError> {
    let malformed = || {
        CredentialVaultError::Corrupt(
            "vault-rs.keyref does not describe a keychain entry".to_string(),
        )
    };
    let bytes = read_bounded(&vault.ref_path, MAX_REF_BYTES)?;
    let value: serde_json::Value = serde_json::from_slice(&bytes).map_err(|_| malformed())?;
    if value.get("storage").and_then(|v| v.as_str()) != Some("keychain") {
        return Err(malformed());
    }
    let account = value
        .get("account")
        .and_then(|v| v.as_str())
        .filter(|a| !a.is_empty())
        .ok_or_else(malformed)?;
    let owner = value
        .get("vault_dir")
        .and_then(|v| v.as_str())
        .ok_or_else(malformed)?;
    if owner != vault.vault_dir.display().to_string() {
        return Err(CredentialVaultError::Backend(
            "the keychain entry named by vault-rs.keyref belongs to another profile \
             directory; refusing to overwrite or repoint it"
                .to_string(),
        ));
    }
    Ok(Keyref {
        service: value
            .get("service")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .unwrap_or(KEYCHAIN_SERVICE)
            .to_string(),
        account: account.to_string(),
    })
}

fn load_keychain_key(
    vault: &LocalCredentialVault,
    keyref: &Keyref,
) -> Result<[u8; KEY_LEN], CredentialVaultError> {
    let store = vault.keychain.as_deref().ok_or_else(|| {
        CredentialVaultError::Backend(
            "the vault key is in the OS keychain but no keychain provider was injected; \
             refusing to fall back to a key file"
                .to_string(),
        )
    })?;
    let found = store.get(&keyref.service, &keyref.account).map_err(|e| {
        CredentialVaultError::Backend(format!("the OS keychain did not answer: {e}"))
    })?;
    match found {
        Some(encoded) => parse_key_hex(encoded.trim()).ok_or_else(|| {
            CredentialVaultError::Corrupt(
                "keychain entry does not hold a valid vault key".to_string(),
            )
        }),
        None => {
            if has_ciphertext(&vault.vault_path) {
                Err(missing_key_error(vault))
            } else {
                // Pointer exists but the entry is gone and nothing is
                // encrypted yet: recreate the entry under the same account.
                let key = random_bytes::<KEY_LEN>()?;
                store_keychain_key(store, &keyref.service, &keyref.account, &key)?;
                Ok(key)
            }
        }
    }
}

/// Load the exact key bytes a keychain entry holds. Unlike
/// [`load_keychain_key`] this never recreates a missing entry:
/// migration and status must prove what is actually stored.
fn load_exact_keychain_key(
    store: &dyn CredentialStore,
    service: &str,
    account: &str,
) -> Result<[u8; KEY_LEN], CredentialVaultError> {
    let found = store.get(service, account).map_err(|e| {
        CredentialVaultError::Backend(format!("the OS keychain did not answer: {e}"))
    })?;
    match found {
        Some(encoded) => parse_key_hex(encoded.trim()).ok_or_else(|| {
            CredentialVaultError::Corrupt(
                "keychain entry does not hold a valid vault key".to_string(),
            )
        }),
        None => Err(CredentialVaultError::Backend(
            "the keychain entry named by vault-rs.keyref is missing; \
             refusing to invent a replacement key"
                .to_string(),
        )),
    }
}

/// Store and read back: a keychain that accepts a write it cannot
/// return is unusable (Python `store_key` parity).
fn store_keychain_key(
    store: &dyn CredentialStore,
    service: &str,
    account: &str,
    key: &[u8; KEY_LEN],
) -> Result<(), CredentialVaultError> {
    let encoded = hex_encode(key);
    store.set(service, account, &encoded).map_err(|e| {
        CredentialVaultError::Backend(format!("the OS keychain refused the vault key: {e}"))
    })?;
    match store.get(service, account) {
        Ok(Some(back)) if back.trim() == encoded => Ok(()),
        Ok(_) => Err(CredentialVaultError::Backend(
            "the OS keychain did not return the vault key it was given".to_string(),
        )),
        Err(e) => Err(CredentialVaultError::Backend(format!(
            "the OS keychain did not answer: {e}"
        ))),
    }
}

fn write_key_file(path: &Path, key: &[u8; KEY_LEN]) -> Result<(), CredentialVaultError> {
    let text = format!("{}\n", hex_encode(key));
    hermes_config::atomic_write_with_mode(path, text.as_bytes(), 0o600)
        .map_err(|e| CredentialVaultError::Backend(format!("writing vault key file: {e}")))
}

fn write_keyref(vault: &LocalCredentialVault, keyref: &Keyref) -> Result<(), CredentialVaultError> {
    let value = serde_json::json!({
        "storage": "keychain",
        "service": keyref.service,
        "account": keyref.account,
        "vault_dir": vault.vault_dir.display().to_string(),
    });
    let bytes = serde_json::to_vec(&value)
        .map_err(|e| CredentialVaultError::Backend(format!("serializing vault keyref: {e}")))?;
    hermes_config::atomic_write_with_mode(&vault.ref_path, &bytes, 0o600)
        .map_err(|e| CredentialVaultError::Backend(format!("writing vault keyref: {e}")))?;
    fsync_dir(&vault.vault_dir)
}

fn parse_key_hex(text: &str) -> Option<[u8; KEY_LEN]> {
    let decoded = hex_decode(text)?;
    decoded.as_slice().try_into().ok()
}

/// Create `<profile>/vault` owner-only (0700) and return its canonical
/// path, which doubles as the profile binding in the AAD and the
/// keychain-ref ownership check.
fn ensure_owner_only_dir(raw: &Path) -> Result<PathBuf, CredentialVaultError> {
    reject_symlink(raw)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt as _;
        std::fs::DirBuilder::new()
            .mode(0o700)
            .recursive(true)
            .create(raw)
            .map_err(|e| io_backend(raw, &e))?;
        use std::os::unix::fs::PermissionsExt as _;
        // Best effort, mirroring Python's chmod in _ensure_dir: a fresh
        // directory is already 0700; this only tightens a pre-existing one.
        let _ = std::fs::set_permissions(raw, std::fs::Permissions::from_mode(0o700));
    }
    #[cfg(not(unix))]
    {
        std::fs::create_dir_all(raw).map_err(|e| io_backend(raw, &e))?;
    }
    std::fs::canonicalize(raw).map_err(|e| io_backend(raw, &e))
}

fn symlink_error(path: &Path) -> CredentialVaultError {
    CredentialVaultError::Backend(format!(
        "{} is a symlink; refusing to follow it",
        path.display()
    ))
}

fn reject_symlink(path: &Path) -> Result<(), CredentialVaultError> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => Err(symlink_error(path)),
        Ok(_) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(io_backend(path, &e)),
    }
}

fn path_exists(path: &Path) -> bool {
    std::fs::symlink_metadata(path).is_ok()
}

fn has_ciphertext(path: &Path) -> bool {
    std::fs::symlink_metadata(path).is_ok_and(|m| m.is_file() && m.len() > 0)
}

fn io_backend(path: &Path, e: &io::Error) -> CredentialVaultError {
    CredentialVaultError::Backend(format!("{}: {e}", path.display()))
}

/// Read at most `max + 1` bytes; oversize fails rather than truncating.
fn read_bounded(path: &Path, max: u64) -> Result<Vec<u8>, CredentialVaultError> {
    let file = File::open(path).map_err(|e| io_backend(path, &e))?;
    let mut bytes = Vec::new();
    file.take(max + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| io_backend(path, &e))?;
    if bytes.len() as u64 > max {
        return Err(CredentialVaultError::Corrupt(format!(
            "{} exceeds the {}-byte size limit; refusing to read it",
            path.display(),
            max
        )));
    }
    Ok(bytes)
}

fn fsync_dir(dir: &Path) -> Result<(), CredentialVaultError> {
    #[cfg(unix)]
    {
        File::open(dir)
            .and_then(|f| f.sync_all())
            .map_err(|e| io_backend(dir, &e))
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
        Ok(())
    }
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

fn hex_decode(text: &str) -> Option<Vec<u8>> {
    let bytes = text.as_bytes();
    if !bytes.len().is_multiple_of(2) {
        return None;
    }
    fn nibble(b: u8) -> Option<u8> {
        match b {
            b'0'..=b'9' => Some(b - b'0'),
            b'a'..=b'f' => Some(b - b'a' + 10),
            b'A'..=b'F' => Some(b - b'A' + 10),
            _ => None,
        }
    }
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.as_chunks::<2>().0 {
        out.push((nibble(pair[0])? << 4) | nibble(pair[1])?);
    }
    Some(out)
}

fn random_bytes<const N: usize>() -> Result<[u8; N], CredentialVaultError> {
    let mut out = [0u8; N];
    SystemRandom::new()
        .fill(&mut out)
        .map_err(|_| CredentialVaultError::Backend("system random source failed".to_string()))?;
    Ok(out)
}

/// Current UTC time as RFC 3339 (`YYYY-MM-DDTHH:MM:SS[.frac]+00:00`),
/// matching Python's `datetime.now(UTC).isoformat()` shape.
fn rfc3339_now() -> String {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let (days, seconds_of_day) = ((now.as_secs() / 86_400) as i64, now.as_secs() % 86_400);
    let (year, month, day) = civil_from_days(days);
    let (hour, minute, second) = (
        seconds_of_day / 3600,
        (seconds_of_day % 3600) / 60,
        seconds_of_day % 60,
    );
    let nanos = now.subsec_nanos();
    if nanos == 0 {
        format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}+00:00")
    } else {
        let frac = format!("{nanos:09}").trim_end_matches('0').to_string();
        format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}.{frac}+00:00")
    }
}

/// Days since 1970-01-01 to a civil date (Howard Hinnant's algorithm).
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if month <= 2 { y + 1 } else { y }, month, day)
}

/// Exclusive cross-process vault lock owning its lock file. Dropping it
/// unlocks; the kernel also releases it when the holder dies, so the
/// persistent lock file needs no stale cleanup. Same shape as
/// hermes-config's `ConfigWriteLock`, scoped to the vault directory.
struct VaultLock {
    file: File,
}

impl Drop for VaultLock {
    fn drop(&mut self) {
        unlock(&self.file);
    }
}

#[cfg(unix)]
fn lock_exclusive_nb(file: &File) -> io::Result<()> {
    use std::os::unix::io::AsRawFd as _;
    // SAFETY: `flock` on a valid owned fd; the lock state lives in the
    // kernel keyed by this open file description, and we hold the only fd.
    let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
    if rc == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

#[cfg(windows)]
fn lock_exclusive_nb(file: &File) -> io::Result<()> {
    file.try_lock().map_err(Into::into)
}

#[cfg(not(any(unix, windows)))]
fn lock_exclusive_nb(_file: &File) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "exclusive vault locks require Unix or Windows; refusing to write unlocked",
    ))
}

#[cfg(unix)]
fn unlock(file: &File) {
    use std::os::unix::io::AsRawFd as _;
    // SAFETY: valid owned fd (see `lock_exclusive_nb`).
    let _ = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_UN) };
}

#[cfg(windows)]
fn unlock(file: &File) {
    let _ = file.unlock();
}

#[cfg(not(any(unix, windows)))]
fn unlock(_file: &File) {}

#[cfg(test)]
mod tests {
    use super::super::*;
    use crate::credential_vault::local::LocalCredentialVault;
    use hermes_security::{CredentialError, CredentialStore, InMemoryCredentialStore};
    use secrecy::{ExposeSecret, SecretString};
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    fn secret(value: &str) -> SecretString {
        SecretString::new(value.to_owned().into_boxed_str())
    }

    fn vault_dir(profile: &Path) -> PathBuf {
        profile.join("vault")
    }

    fn vault_file(profile: &Path) -> PathBuf {
        vault_dir(profile).join("vault-rs.json.enc")
    }

    fn key_file(profile: &Path) -> PathBuf {
        vault_dir(profile).join("vault-rs.key")
    }

    fn ref_file(profile: &Path) -> PathBuf {
        vault_dir(profile).join("vault-rs.keyref")
    }

    fn open_file(profile: &Path) -> LocalCredentialVault {
        LocalCredentialVault::open(profile, None, "file").expect("open file-mode vault")
    }

    #[cfg(unix)]
    fn mode_of(path: &Path) -> u32 {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::metadata(path)
            .expect("metadata")
            .permissions()
            .mode()
            & 0o777
    }

    #[test]
    fn vault_local_round_trip_with_generated_key() {
        let dir = tempfile::tempdir().expect("tempdir");
        let profile = dir.path().join("profile");
        let vault = open_file(&profile);
        let meta = vault
            .add_login(
                "https://Example.com/login?next=1",
                "  Example  ",
                "  user@example.com ",
                secret("s3cr3t-Local-9917"),
            )
            .expect("add login");
        assert!(meta.handle.starts_with("vault_"), "handle: {}", meta.handle);
        let suffix = &meta.handle["vault_".len()..];
        assert_eq!(suffix.len(), 12, "handle: {}", meta.handle);
        assert!(
            suffix
                .chars()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()),
            "handle suffix must be lowercase hex: {}",
            meta.handle
        );
        assert_eq!(meta.origin.as_deref(), Some("https://example.com"));
        assert_eq!(meta.label, "Example");
        assert_eq!(meta.identifier.as_deref(), Some("user@example.com"));
        assert_eq!(meta.identifier_type.as_deref(), Some("email"));
        assert_eq!(meta.kind, VaultKind::Login);
        assert!(!meta.has_otp);
        assert!(meta.fill_available());

        // Generated key file + encrypted vault exist; Python files untouched.
        assert!(key_file(&profile).exists(), "rust key file created");
        assert!(vault_file(&profile).exists(), "rust vault file created");
        assert!(!vault_dir(&profile).join("vault.json.enc").exists());
        assert!(!vault_dir(&profile).join("vault.key").exists());
        #[cfg(unix)]
        {
            assert_eq!(mode_of(&key_file(&profile)), 0o600);
            assert_eq!(mode_of(&vault_file(&profile)), 0o600);
            assert_eq!(mode_of(&vault_dir(&profile)), 0o700);
        }
        // Ciphertext only on disk: neither password nor identifier in clear.
        let on_disk = std::fs::read(vault_file(&profile)).expect("read vault file");
        assert!(
            !on_disk
                .windows(b"s3cr3t-Local-9917".len())
                .any(|w| w == b"s3cr3t-Local-9917"),
            "password must not appear in vault file"
        );
        assert!(
            !String::from_utf8_lossy(&on_disk).contains("user@example.com"),
            "records must be encrypted, not plaintext metadata"
        );

        // Reopen (key reused, not regenerated) and resolve the secret back.
        let reopened = open_file(&profile);
        let listed = reopened.list().expect("list after reopen");
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0], meta);
        let resolved = reopened.resolve(&meta.handle).expect("resolve");
        assert_eq!(
            resolved
                .get("password")
                .expect("password field")
                .expose_secret(),
            "s3cr3t-Local-9917"
        );
        assert_eq!(
            reopened.metadata(&meta.handle).expect("metadata"),
            Some(meta)
        );
        assert!(reopened.is_unlocked());
    }

    #[test]
    fn vault_local_add_login_infers_identifier_type() {
        let dir = tempfile::tempdir().expect("tempdir");
        let profile = dir.path().join("profile");
        let vault = open_file(&profile);
        let email = vault
            .add_login(
                "https://example.com",
                "Mail",
                "a@b.example",
                secret("pw-mail-1"),
            )
            .expect("email login");
        assert_eq!(email.identifier_type.as_deref(), Some("email"));
        let phone = vault
            .add_login(
                "https://example.com",
                "Phone",
                "+48 600 100 200",
                secret("pw-phone-1"),
            )
            .expect("phone login");
        assert_eq!(phone.identifier_type.as_deref(), Some("phone"));
        let handle = vault
            .add_login(
                "https://example.com",
                "Handle",
                "ada_lovelace",
                secret("pw-handle-1"),
            )
            .expect("username login");
        assert_eq!(handle.identifier_type.as_deref(), Some("username"));
        // Short numeric handle stays a username (Python _looks_like_phone needs 7+ digits).
        let short = vault
            .add_login(
                "https://example.com",
                "Short",
                "12345",
                secret("pw-short-1"),
            )
            .expect("short numeric login");
        assert_eq!(short.identifier_type.as_deref(), Some("username"));
    }

    struct FailingStore;

    impl CredentialStore for FailingStore {
        fn get(&self, _service: &str, _account: &str) -> Result<Option<String>, CredentialError> {
            Err(CredentialError::Backend("keychain unavailable".to_string()))
        }
        fn set(&self, _service: &str, _account: &str, _value: &str) -> Result<(), CredentialError> {
            Err(CredentialError::Backend("keychain unavailable".to_string()))
        }
        fn delete(&self, _service: &str, _account: &str) -> Result<bool, CredentialError> {
            Err(CredentialError::Backend("keychain unavailable".to_string()))
        }
    }

    #[test]
    fn vault_keychain_does_not_fallback_to_plaintext() {
        let dir = tempfile::tempdir().expect("tempdir");

        // No injected keychain in keychain mode: refuse, create nothing.
        let profile = dir.path().join("no-store");
        let err = LocalCredentialVault::open(&profile, None, "keychain")
            .expect_err("keychain mode without a store must refuse");
        assert!(
            matches!(err, CredentialVaultError::Backend(_)),
            "error: {err}"
        );
        assert!(!key_file(&profile).exists(), "no plaintext key fallback");
        assert!(!vault_file(&profile).exists(), "nothing written");

        // A failing keychain must not silently degrade to a key file either.
        let profile = dir.path().join("failing-store");
        let failing: Arc<dyn CredentialStore> = Arc::new(FailingStore);
        let err = LocalCredentialVault::open(&profile, Some(failing), "keychain")
            .expect_err("failing keychain must refuse");
        assert!(
            matches!(err, CredentialVaultError::Backend(_)),
            "error: {err}"
        );
        assert!(!key_file(&profile).exists(), "no plaintext key fallback");
        assert!(!vault_file(&profile).exists(), "nothing written");

        // Unknown storage mode refuses before writing anything.
        let profile = dir.path().join("bogus-mode");
        assert!(LocalCredentialVault::open(&profile, None, "bogus").is_err());
        assert!(!key_file(&profile).exists());

        // Happy path: key lives only in the injected store; a non-secret
        // profile-owned ref points at it. Reopening without the store
        // refuses instead of falling back to a file key.
        let profile = dir.path().join("happy");
        let store: Arc<dyn CredentialStore> = Arc::new(InMemoryCredentialStore::new());
        let vault = LocalCredentialVault::open(&profile, Some(Arc::clone(&store)), "keychain")
            .expect("open keychain vault");
        let meta = vault
            .add_login(
                "https://example.com",
                "Example",
                "user@example.com",
                secret("s3cr3t-Keychain-9923"),
            )
            .expect("add login");
        assert!(!key_file(&profile).exists(), "key stays out of files");
        assert!(ref_file(&profile).exists(), "profile-owned ref written");
        assert!(vault_file(&profile).exists());

        let reopened = LocalCredentialVault::open(&profile, Some(Arc::clone(&store)), "keychain")
            .expect("reopen with same store");
        let resolved = reopened.resolve(&meta.handle).expect("resolve");
        assert_eq!(
            resolved
                .get("password")
                .expect("password field")
                .expose_secret(),
            "s3cr3t-Keychain-9923"
        );
        let err = LocalCredentialVault::open(&profile, None, "keychain")
            .expect_err("keychain vault without its store must refuse");
        assert!(
            matches!(err, CredentialVaultError::Backend(_)),
            "error: {err}"
        );
        assert!(!key_file(&profile).exists(), "still no plaintext fallback");
    }

    #[test]
    fn vault_corrupt_file_is_never_overwritten() {
        let dir = tempfile::tempdir().expect("tempdir");
        let profile = dir.path().join("profile");
        let vault = open_file(&profile);
        vault
            .add_login(
                "https://example.com",
                "Example",
                "user@example.com",
                secret("s3cr3t-Corrupt-9931"),
            )
            .expect("add login");
        let valid_bytes = std::fs::read(vault_file(&profile)).expect("read valid vault");

        // Garbage bytes: open refuses as corrupt and leaves the file alone.
        std::fs::write(vault_file(&profile), b"garbage-not-a-vault").expect("seed garbage");
        let err = open_file_err(&profile);
        assert!(
            matches!(err, CredentialVaultError::Corrupt(_)),
            "error: {err}"
        );
        assert_eq!(
            std::fs::read(vault_file(&profile)).expect("re-read"),
            b"garbage-not-a-vault",
            "corrupt file must never be overwritten"
        );

        // Unknown envelope version: refused, untouched.
        let unknown_version =
            br#"{"format":"hermes-vault-rs","version":99,"nonce":"AA==","ciphertext":"AA=="}"#;
        std::fs::write(vault_file(&profile), unknown_version).expect("seed v99");
        let err = open_file_err(&profile);
        assert!(
            matches!(err, CredentialVaultError::Corrupt(_)),
            "error: {err}"
        );
        assert_eq!(
            std::fs::read(vault_file(&profile)).expect("re-read"),
            unknown_version,
            "unknown-version file must never be overwritten"
        );

        // Wrong key (valid shape, wrong bytes): decrypt fails, vault untouched.
        std::fs::write(vault_file(&profile), &valid_bytes).expect("restore valid vault");
        std::fs::write(key_file(&profile), format!("{} \n", "00".repeat(32)))
            .expect("seed wrong key");
        let err = open_file_err(&profile);
        assert!(
            matches!(err, CredentialVaultError::Corrupt(_)),
            "error: {err}"
        );
        assert_eq!(
            std::fs::read(vault_file(&profile)).expect("re-read"),
            valid_bytes,
            "wrong-key open must not touch the vault file"
        );
    }

    fn open_file_err(profile: &Path) -> CredentialVaultError {
        LocalCredentialVault::open(profile, None, "file").expect_err("open must fail")
    }

    #[test]
    fn vault_local_missing_key_over_ciphertext_is_never_regenerated() {
        let dir = tempfile::tempdir().expect("tempdir");
        let profile = dir.path().join("profile");
        let vault = open_file(&profile);
        vault
            .add_login(
                "https://example.com",
                "Example",
                "user@example.com",
                secret("s3cr3t-MissingKey-9941"),
            )
            .expect("add login");
        let valid_bytes = std::fs::read(vault_file(&profile)).expect("read valid vault");
        std::fs::remove_file(key_file(&profile)).expect("delete key");

        let err = open_file_err(&profile);
        assert!(
            matches!(err, CredentialVaultError::Backend(_)),
            "error: {err}"
        );
        assert!(
            !key_file(&profile).exists(),
            "no new key minted over ciphertext"
        );
        assert_eq!(
            std::fs::read(vault_file(&profile)).expect("re-read"),
            valid_bytes,
            "ciphertext left untouched"
        );
    }

    #[cfg(unix)]
    #[test]
    fn vault_local_symlink_vault_file_is_rejected() {
        let dir = tempfile::tempdir().expect("tempdir");
        let profile = dir.path().join("profile");
        std::fs::create_dir_all(vault_dir(&profile)).expect("vault dir");
        let target = dir.path().join("elsewhere.enc");
        std::fs::write(&target, b"planted").expect("seed target");
        std::os::unix::fs::symlink(&target, vault_file(&profile)).expect("symlink vault file");

        let err = open_file_err(&profile);
        assert!(
            matches!(err, CredentialVaultError::Backend(_)),
            "error: {err}"
        );
        assert_eq!(std::fs::read(&target).expect("read target"), b"planted");
    }

    #[test]
    fn vault_concurrent_writers_keep_both_records() {
        let dir = tempfile::tempdir().expect("tempdir");
        let profile = dir.path().join("profile");
        let first = Arc::new(open_file(&profile));
        let second = Arc::new(open_file(&profile));

        let a = Arc::clone(&first);
        let writer_a = std::thread::spawn(move || {
            a.add_login(
                "https://example.com",
                "First",
                "first@example.com",
                secret("pw-first-9953"),
            )
        });
        let b = Arc::clone(&second);
        let writer_b = std::thread::spawn(move || {
            b.add_login(
                "https://example.com",
                "Second",
                "second@example.com",
                secret("pw-second-9953"),
            )
        });
        let meta_a = writer_a.join().expect("writer a panicked").expect("add a");
        let meta_b = writer_b.join().expect("writer b panicked").expect("add b");
        assert_ne!(meta_a.handle, meta_b.handle);

        let reopened = open_file(&profile);
        let listed = reopened.list().expect("list after concurrent writes");
        assert_eq!(listed.len(), 2, "both records kept: {listed:?}");
        let mut identifiers: Vec<&str> = listed
            .iter()
            .filter_map(|m| m.identifier.as_deref())
            .collect();
        identifiers.sort_unstable();
        assert_eq!(identifiers, vec!["first@example.com", "second@example.com"]);
        for (meta, password) in [(&meta_a, "pw-first-9953"), (&meta_b, "pw-second-9953")] {
            let resolved = reopened.resolve(&meta.handle).expect("resolve");
            assert_eq!(
                resolved
                    .get("password")
                    .expect("password field")
                    .expose_secret(),
                password
            );
        }
    }

    #[test]
    fn totp_rfc6238_sha1_vectors() {
        use super::totp_code_at;
        // RFC 6238 Appendix B SHA-1 vectors; the seed is the published
        // ASCII test string (dummy material). Each 6-digit expectation
        // is the final six digits of the published 8-digit value.
        let seed = b"12345678901234567890";
        assert_eq!(totp_code_at(seed, 59), "287082", "RFC 6238 T=59 SHA-1");
        assert_eq!(
            totp_code_at(seed, 1_111_111_109),
            "081804",
            "RFC 6238 T=1111111109 SHA-1 (07081804)"
        );
        assert_eq!(
            totp_code_at(seed, 1_234_567_890),
            "005924",
            "RFC 6238 T=1234567890 SHA-1 (89005924)"
        );
    }

    #[test]
    fn otp_secret_normalization_variants() {
        use super::{normalize_otp_secret, totp_now};
        // Base32 encoding of the published RFC 6238 seed above.
        let plain =
            normalize_otp_secret("GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQ").expect("decode plain seed");
        assert_eq!(plain, b"12345678901234567890".as_slice());
        let messy = normalize_otp_secret(" gezdg nbvg-y3tqojq gezdgnbvgy3tqojq ")
            .expect("decode messy seed");
        assert_eq!(messy, plain);
        let uri = normalize_otp_secret(
            "otpauth://totp/Example:user?secret=GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQ&issuer=Example",
        )
        .expect("decode otpauth seed");
        assert_eq!(uri, plain);

        let err = normalize_otp_secret("not!base32").expect_err("invalid seed must fail");
        assert!(
            !err.to_string().contains("not!base32"),
            "error must not echo seed material: {err}"
        );
        assert!(normalize_otp_secret("   ").is_err(), "blank seed must fail");

        let code = totp_now("GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQ").expect("mint current code");
        let exposed = code.expose_secret();
        assert_eq!(exposed.chars().count(), 6, "six-digit code");
        assert!(exposed.chars().all(|c| c.is_ascii_digit()), "digit code");
    }

    #[test]
    fn vault_local_remove_item_exact_match_only() {
        let dir = tempfile::tempdir().expect("tempdir");
        let profile = dir.path().join("profile");
        let vault = open_file(&profile);
        let first = vault
            .add_login(
                "https://example.com",
                "First",
                "a@example.com",
                secret("first-pw-value"),
            )
            .expect("add first");
        let second = vault
            .add_login(
                "https://example.org",
                "Second",
                "b@example.org",
                secret("second-pw-value"),
            )
            .expect("add second");
        let before = std::fs::read(vault_file(&profile)).expect("ciphertext");

        // Absent and prefix-only handles remove nothing and write nothing.
        assert!(!vault.remove_item("vault_missing").expect("remove absent"));
        assert!(
            !vault
                .remove_item(&first.handle[..first.handle.len() - 1])
                .expect("remove prefix")
        );
        assert_eq!(
            std::fs::read(vault_file(&profile)).expect("ciphertext"),
            before,
            "failed removes must not rewrite the vault"
        );

        assert!(vault.remove_item(&first.handle).expect("remove first"));
        let listed = vault.list().expect("list");
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].handle, second.handle);
        assert!(vault.metadata(&first.handle).expect("metadata").is_none());
    }

    #[test]
    fn vault_local_add_payment_and_address_round_trip() {
        use crate::credential_vault::VaultKind;
        let dir = tempfile::tempdir().expect("tempdir");
        let profile = dir.path().join("profile");
        let vault = open_file(&profile);
        let card = ["4111", "SENTINEL", "2222"].join("-");
        let mut payment = std::collections::BTreeMap::new();
        payment.insert("card_number".to_string(), card.clone());
        payment.insert("exp_month".to_string(), "12".to_string());
        payment.insert("exp_year".to_string(), "2030".to_string());
        payment.insert("cvc".to_string(), "123".to_string());
        payment.insert("unknown_field".to_string(), "drop-me".to_string());
        let meta = vault
            .add_item(VaultKind::Payment, "My Card", None, None, payment)
            .expect("add payment");
        assert_eq!(meta.kind, VaultKind::Payment);
        assert!(meta.origin.is_none());
        assert!(!meta.fill_available());

        let mut address = std::collections::BTreeMap::new();
        address.insert("address_line1".to_string(), "1 Main St".to_string());
        address.insert("city".to_string(), "Springfield".to_string());
        address.insert("postal_code".to_string(), "90210".to_string());
        address.insert("country".to_string(), "US".to_string());
        let addr_meta = vault
            .add_item(
                VaultKind::Address,
                "Home",
                Some("https://shop.example.com"),
                None,
                address,
            )
            .expect("add address");
        assert_eq!(addr_meta.kind, VaultKind::Address);
        assert_eq!(
            addr_meta.origin.as_deref(),
            Some("https://shop.example.com")
        );

        let resolved = vault.resolve(&meta.handle).expect("resolve payment");
        assert_eq!(resolved.get("card_number").unwrap().expose_secret(), card);
        let cipher = std::fs::read_to_string(vault_file(&profile)).expect("ciphertext");
        assert!(!cipher.contains(&card));
        assert!(!cipher.contains("drop-me"));
    }

    /// Scripted keychain for migration tests: delegates to a shared
    /// in-memory store, with failure injection (failing set/delete, or
    /// a wrong key handed back on the Nth read). Injected failure text
    /// is generic and carries no key material.
    struct ScriptedStore {
        inner: Arc<InMemoryCredentialStore>,
        fail_set: bool,
        fail_delete: bool,
        wrong_on_get: Option<usize>,
        gets: std::sync::atomic::AtomicUsize,
    }

    impl ScriptedStore {
        fn new(inner: Arc<InMemoryCredentialStore>) -> Self {
            Self {
                inner,
                fail_set: false,
                fail_delete: false,
                wrong_on_get: None,
                gets: std::sync::atomic::AtomicUsize::new(0),
            }
        }
    }

    impl CredentialStore for ScriptedStore {
        fn get(&self, service: &str, account: &str) -> Result<Option<String>, CredentialError> {
            let n = self.gets.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
            if self.wrong_on_get == Some(n) {
                return Ok(Some("00".repeat(32)));
            }
            self.inner.get(service, account)
        }
        fn set(&self, service: &str, account: &str, value: &str) -> Result<(), CredentialError> {
            if self.fail_set {
                return Err(CredentialError::Backend("keychain unavailable".to_string()));
            }
            self.inner.set(service, account, value)
        }
        fn delete(&self, service: &str, account: &str) -> Result<bool, CredentialError> {
            if self.fail_delete {
                return Err(CredentialError::Backend("keychain unavailable".to_string()));
            }
            self.inner.delete(service, account)
        }
    }

    fn assert_no_python_vault_files(profile: &Path) {
        for name in ["vault.json.enc", "vault.key", "vault.keyref"] {
            assert!(
                !vault_dir(profile).join(name).exists(),
                "python vault file {name} must never be touched"
            );
        }
    }

    #[test]
    fn vault_key_migrate_verifies_before_retiring() {
        use crate::credential_vault::local::KeyStorage;
        let dir = tempfile::tempdir().expect("tempdir");

        // Wrong-key injection: the destination read-back (second get)
        // hands back a different key, so the decrypt proof must abort
        // the migration before anything is published or retired.
        let profile = dir.path().join("wrong-key");
        let inner = Arc::new(InMemoryCredentialStore::new());
        let mut scripted = ScriptedStore::new(Arc::clone(&inner));
        scripted.wrong_on_get = Some(2);
        let store: Arc<dyn CredentialStore> = Arc::new(scripted);
        let vault = LocalCredentialVault::open(&profile, Some(Arc::clone(&store)), "file")
            .expect("open file vault with scripted store");
        let meta = vault
            .add_login(
                "https://example.com",
                "Example",
                "user@example.com",
                secret("s3cr3t-Migrate-Wrong-9957"),
            )
            .expect("add login");
        let real_key_hex = std::fs::read_to_string(key_file(&profile)).expect("read key file");
        let err = vault
            .migrate_key(KeyStorage::Keychain)
            .expect_err("wrong destination key must abort migration");
        assert!(
            !err.to_string().contains(real_key_hex.trim()),
            "error leaked key material: {err}"
        );
        assert!(
            !err.to_string().contains(&"00".repeat(32)),
            "error leaked wrong-key material: {err}"
        );
        assert!(key_file(&profile).exists(), "old key file retained");
        assert!(!ref_file(&profile).exists(), "nothing published");
        let reopened = open_file(&profile);
        assert_eq!(
            reopened
                .resolve(&meta.handle)
                .expect("original vault still readable")
                .get("password")
                .expect("password field")
                .expose_secret(),
            "s3cr3t-Migrate-Wrong-9957"
        );
        assert_no_python_vault_files(&profile);

        // Publish-failure injection: staging into the destination is
        // refused, so nothing is published and the original remains.
        let profile = dir.path().join("publish-fails");
        let inner = Arc::new(InMemoryCredentialStore::new());
        let mut scripted = ScriptedStore::new(inner);
        scripted.fail_set = true;
        let store: Arc<dyn CredentialStore> = Arc::new(scripted);
        let vault = LocalCredentialVault::open(&profile, Some(Arc::clone(&store)), "file")
            .expect("open file vault with failing store");
        let meta = vault
            .add_login(
                "https://example.com",
                "Example",
                "user@example.com",
                secret("s3cr3t-Migrate-Publish-9959"),
            )
            .expect("add login");
        let err = vault
            .migrate_key(KeyStorage::Keychain)
            .expect_err("failed destination staging must abort migration");
        assert!(
            matches!(err, CredentialVaultError::Backend(_)),
            "error: {err}"
        );
        assert!(key_file(&profile).exists(), "old key file retained");
        assert!(!ref_file(&profile).exists(), "nothing published");
        let reopened = open_file(&profile);
        assert_eq!(
            reopened
                .resolve(&meta.handle)
                .expect("original vault still readable")
                .get("password")
                .expect("password field")
                .expose_secret(),
            "s3cr3t-Migrate-Publish-9959"
        );
        assert_no_python_vault_files(&profile);

        // Retire-failure: keychain -> file publishes first, then the
        // old keychain copy cannot be deleted. The migration reports
        // the new live location with the old-copy removal pending,
        // both copies retained, and the vault stays readable.
        let profile = dir.path().join("retire-kept");
        let inner = Arc::new(InMemoryCredentialStore::new());
        let store: Arc<dyn CredentialStore> = Arc::new(ScriptedStore::new(Arc::clone(&inner)));
        let vault = LocalCredentialVault::open(&profile, Some(Arc::clone(&store)), "keychain")
            .expect("open keychain vault");
        let meta = vault
            .add_login(
                "https://example.com",
                "Example",
                "user@example.com",
                secret("s3cr3t-Migrate-Retire-9961"),
            )
            .expect("add login");
        let mut scripted = ScriptedStore::new(Arc::clone(&inner));
        scripted.fail_delete = true;
        let failing: Arc<dyn CredentialStore> = Arc::new(scripted);
        let vault = LocalCredentialVault::open(&profile, Some(failing), "keychain")
            .expect("reopen keychain vault with failing delete");
        let location = vault
            .migrate_key(KeyStorage::File)
            .expect("migration publishes, then reports pending retire");
        assert_eq!(location.storage, Some(KeyStorage::File));
        assert!(
            location.pending_old_copy_removal,
            "old keychain copy removal must report pending: {location:?}"
        );
        assert!(key_file(&profile).exists(), "new key file published");
        assert!(ref_file(&profile).exists(), "old keyref retained");
        let reopened = open_file(&profile);
        assert_eq!(
            reopened
                .resolve(&meta.handle)
                .expect("vault readable via new copy")
                .get("password")
                .expect("password field")
                .expose_secret(),
            "s3cr3t-Migrate-Retire-9961"
        );
        let status = reopened.key_location().expect("key location");
        assert!(
            status.pending_old_copy_removal,
            "status retryable: {status:?}"
        );
        assert_no_python_vault_files(&profile);

        // Happy paths both ways: file -> keychain -> file, same key,
        // old copies retired, vault readable at every step.
        let profile = dir.path().join("happy");
        let inner = Arc::new(InMemoryCredentialStore::new());
        let store: Arc<dyn CredentialStore> = Arc::new(ScriptedStore::new(Arc::clone(&inner)));
        let vault = LocalCredentialVault::open(&profile, Some(Arc::clone(&store)), "file")
            .expect("open file vault");
        let meta = vault
            .add_login(
                "https://example.com",
                "Example",
                "user@example.com",
                secret("s3cr3t-Migrate-Happy-9963"),
            )
            .expect("add login");
        let location = vault
            .migrate_key(KeyStorage::Keychain)
            .expect("file to keychain migration");
        assert_eq!(location.storage, Some(KeyStorage::Keychain));
        assert!(!location.pending_old_copy_removal, "{location:?}");
        assert!(
            location
                .account
                .as_deref()
                .is_some_and(|a| a.starts_with("vault-")),
            "non-secret account label reported: {location:?}"
        );
        assert!(!key_file(&profile).exists(), "old key file retired");
        assert!(ref_file(&profile).exists(), "keyref published");
        let ref_text = std::fs::read_to_string(ref_file(&profile)).expect("read keyref");
        let account: String = serde_json::from_str::<serde_json::Value>(&ref_text)
            .expect("keyref parses")
            .get("account")
            .and_then(|v| v.as_str())
            .expect("account label")
            .to_string();
        let reopened = LocalCredentialVault::open(&profile, Some(Arc::clone(&store)), "keychain")
            .expect("reopen keychain vault");
        assert_eq!(
            reopened
                .resolve(&meta.handle)
                .expect("resolves via keychain copy")
                .get("password")
                .expect("password field")
                .expose_secret(),
            "s3cr3t-Migrate-Happy-9963"
        );
        let location = reopened
            .migrate_key(KeyStorage::File)
            .expect("keychain to file migration");
        assert_eq!(location.storage, Some(KeyStorage::File));
        assert!(!location.pending_old_copy_removal, "{location:?}");
        assert!(key_file(&profile).exists(), "key file published");
        assert!(!ref_file(&profile).exists(), "keyref retired");
        assert_eq!(
            inner
                .get("Hermes Agent vault key", &account)
                .expect("store readable"),
            None,
            "old keychain entry deleted by exact owned account"
        );
        let reopened = open_file(&profile);
        assert_eq!(
            reopened
                .resolve(&meta.handle)
                .expect("resolves via file copy")
                .get("password")
                .expect("password field")
                .expose_secret(),
            "s3cr3t-Migrate-Happy-9963"
        );
        assert_no_python_vault_files(&profile);
    }

    #[test]
    fn vault_local_typed_crud_preserves_created_at_under_lock() {
        use crate::credential_vault::VaultKind;
        use crate::credential_vault::local::{
            AddressInput, LoginInput, PaymentInput, StoredRecord,
        };
        use std::collections::BTreeMap;
        use std::time::Duration;

        let dir = tempfile::tempdir().expect("tempdir");
        let profile = dir.path().join("profile-a");
        let vault = open_file(&profile);

        let pw_sentinel = ["pw", "typed", "9971"].join("-");
        let otp_sentinel = "GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQ";
        let card_sentinel = ["4242", "9971", "0000", "4242"].join("-");
        let cvc_sentinel = "741";
        let addr_sentinel = "742 Secret Terrace";

        let login_input = LoginInput {
            label: "  Portal  ".to_string(),
            origin: "https://Portal.Example.com/login".to_string(),
            identifier_type: Some("email".to_string()),
            identifier: "  ada@example.com  ".to_string(),
            password: secret(&pw_sentinel),
            otp_secret: Some(secret(otp_sentinel)),
        };
        let login_dbg = format!("{login_input:?}");
        assert!(!login_dbg.contains(&pw_sentinel), "debug leaked password");
        assert!(!login_dbg.contains(otp_sentinel), "debug leaked otp");
        let login_meta = vault
            .add_login_record(login_input)
            .expect("add login record");
        assert!(login_meta.has_otp);
        assert_eq!(
            login_meta.origin.as_deref(),
            Some("https://portal.example.com")
        );

        let payment_input = PaymentInput {
            label: "Corp Card".to_string(),
            origin: Some("https://shop.example.com/pay".to_string()),
            card_number: secret(&card_sentinel),
            cardholder_name: Some(secret("Ada Lovelace")),
            exp_month: secret("08"),
            exp_year: secret("2031"),
            cvc: secret(cvc_sentinel),
            billing_postal_code: Some(secret("10001")),
        };
        let payment_dbg = format!("{payment_input:?}");
        assert!(!payment_dbg.contains(&card_sentinel), "debug leaked card");
        assert!(!payment_dbg.contains(cvc_sentinel), "debug leaked cvc");
        let payment_meta = vault.add_payment(payment_input).expect("add payment");
        assert_eq!(payment_meta.kind, VaultKind::Payment);

        let address_input = AddressInput {
            label: "Home".to_string(),
            origin: Some("https://shop.example.com".to_string()),
            address_line1: secret(addr_sentinel),
            address_line2: Some(secret("Apt 9")),
            city: secret("Boston"),
            state: Some(secret("MA")),
            postal_code: secret("02101"),
            country: secret("US"),
        };
        let address_dbg = format!("{address_input:?}");
        assert!(!address_dbg.contains(addr_sentinel), "debug leaked address");
        let address_meta = vault.add_address(address_input).expect("add address");
        assert_eq!(address_meta.kind, VaultKind::Address);

        let before_login = vault
            .record_metadata(&login_meta.handle)
            .expect("login meta")
            .expect("login present");
        let before_payment = vault
            .record_metadata(&payment_meta.handle)
            .expect("payment meta")
            .expect("payment present");
        let before_address = vault
            .record_metadata(&address_meta.handle)
            .expect("address meta")
            .expect("address present");
        assert!(before_login.updated_at.is_none());
        assert!(before_payment.updated_at.is_none());
        assert!(before_address.updated_at.is_none());

        let listed_json =
            serde_json::to_string(&vault.list_record_metadata().expect("list record meta"))
                .expect("serialize meta");
        for sentinel in [
            pw_sentinel.as_str(),
            otp_sentinel,
            card_sentinel.as_str(),
            cvc_sentinel,
            addr_sentinel,
        ] {
            assert!(!listed_json.contains(sentinel), "metadata leaked secret");
        }

        // StoredRecord::Debug prints field names only, never values.
        let rec_dbg = format!(
            "{:?}",
            StoredRecord {
                id: "vault_0123456789ab".to_string(),
                kind: "login".to_string(),
                label: "Portal".to_string(),
                origin: Some("https://portal.example.com".to_string()),
                allowed_origins: Vec::new(),
                identifier_type: Some("email".to_string()),
                identifier: Some("ada@example.com".to_string()),
                created_at: before_login.created_at.clone(),
                updated_at: None,
                secret: BTreeMap::from([("password".to_string(), pw_sentinel.clone())]),
            }
        );
        assert!(rec_dbg.contains("password"), "field name listed");
        assert!(!rec_dbg.contains(&pw_sentinel), "stored debug leaked value");

        std::thread::sleep(Duration::from_millis(2));

        // Update login: omit password (keep stored), clear otp_secret, change label/origin/identifier.
        let mut login_patch = BTreeMap::new();
        login_patch.insert("identifier".to_string(), Some(secret("+48 600 100 200")));
        login_patch.insert("identifier_type".to_string(), Some(secret("phone")));
        login_patch.insert("otp_secret".to_string(), Some(secret("  ")));
        let updated_login = vault
            .update_login(
                &login_meta.handle,
                Some("Portal Renamed"),
                Some("https://portal2.example.com"),
                &login_patch,
            )
            .expect("update login");
        assert_eq!(updated_login.label, "Portal Renamed");
        assert_eq!(
            updated_login.origin.as_deref(),
            Some("https://portal2.example.com")
        );
        assert_eq!(updated_login.identifier.as_deref(), Some("+48 600 100 200"));
        assert_eq!(updated_login.identifier_type.as_deref(), Some("phone"));
        assert!(!updated_login.has_otp);

        // Update payment: omit required fields (kept), remove optional billing_postal_code.
        let mut payment_patch = BTreeMap::new();
        payment_patch.insert("billing_postal_code".to_string(), None);
        let updated_payment = vault
            .update_payment(
                &payment_meta.handle,
                Some("Primary Card"),
                None,
                &payment_patch,
            )
            .expect("update payment");
        assert_eq!(updated_payment.label, "Primary Card");
        assert_eq!(
            updated_payment.origin.as_deref(),
            Some("https://shop.example.com")
        );

        // Update address: clear optional origin and address_line2, update city.
        let mut address_patch = BTreeMap::new();
        address_patch.insert("city".to_string(), Some(secret("Cambridge")));
        address_patch.insert("address_line2".to_string(), Some(secret("")));
        let updated_address = vault
            .update_address(&address_meta.handle, None, Some(""), &address_patch)
            .expect("update address");
        assert!(updated_address.origin.is_none());
        assert!(!updated_address.fill_available());

        // Reopen from disk and verify created_at stayed identical and updated_at was recorded.
        let reopened = open_file(&profile);
        for (handle, before) in [
            (&login_meta.handle, &before_login),
            (&payment_meta.handle, &before_payment),
            (&address_meta.handle, &before_address),
        ] {
            let after = reopened
                .record_metadata(handle)
                .expect("reopen meta")
                .expect("present");
            assert_eq!(after.created_at, before.created_at, "created_at preserved");
            assert!(after.updated_at.is_some(), "updated_at recorded");
            assert_ne!(
                after.updated_at.as_deref(),
                Some(before.created_at.as_str())
            );
        }

        let login_secret = reopened.resolve(&login_meta.handle).expect("resolve login");
        assert_eq!(
            login_secret.get("password").unwrap().expose_secret(),
            pw_sentinel
        );
        assert!(login_secret.get("otp_secret").is_none());

        let payment_secret = reopened
            .resolve(&payment_meta.handle)
            .expect("resolve payment");
        assert_eq!(
            payment_secret.get("card_number").unwrap().expose_secret(),
            card_sentinel
        );
        assert_eq!(
            payment_secret.get("cvc").unwrap().expose_secret(),
            cvc_sentinel
        );
        assert!(payment_secret.get("billing_postal_code").is_none());

        let address_secret = reopened
            .resolve(&address_meta.handle)
            .expect("resolve address");
        assert_eq!(
            address_secret.get("address_line1").unwrap().expose_secret(),
            addr_sentinel
        );
        assert_eq!(
            address_secret.get("city").unwrap().expose_secret(),
            "Cambridge"
        );
        assert!(address_secret.get("address_line2").is_none());

        // Ciphertext must contain zero secret sentinels (skip the bare
        // 3-digit `cvc_sentinel` because random hex ciphertext can
        // contain any 3-digit run by chance).
        let disk = std::fs::read_to_string(vault_file(&profile)).expect("read ciphertext");
        assert!(!disk.contains("cvc"), "ciphertext leaked field name");
        for sentinel in [
            pw_sentinel.as_str(),
            otp_sentinel,
            card_sentinel.as_str(),
            addr_sentinel,
        ] {
            assert!(!disk.contains(sentinel), "ciphertext leaked secret: {sentinel}");
        }

        // Refuse wrong-kind update, empty required fields, bad otp, bad origin, unknown id,
        // and wrong-kind remove cleanly without modifying disk.
        let snapshot_before = std::fs::read(vault_file(&profile)).expect("snapshot");
        assert!(matches!(
            reopened.update_login(&payment_meta.handle, Some("Bad"), None, &BTreeMap::new()),
            Err(CredentialVaultError::InvalidItem(_))
        ));
        assert!(matches!(
            reopened.update_payment(
                &payment_meta.handle,
                None,
                None,
                &BTreeMap::from([("cvc".to_string(), None)])
            ),
            Err(CredentialVaultError::InvalidItem(_))
        ));
        assert!(matches!(
            reopened.update_address(
                &address_meta.handle,
                None,
                None,
                &BTreeMap::from([("postal_code".to_string(), Some(secret("   ")))])
            ),
            Err(CredentialVaultError::InvalidItem(_))
        ));
        assert!(matches!(
            reopened.update_login(
                &login_meta.handle,
                None,
                None,
                &BTreeMap::from([("password".to_string(), Some(secret("")))])
            ),
            Err(CredentialVaultError::InvalidItem(_))
        ));
        assert!(matches!(
            reopened.update_login(&login_meta.handle, None, Some(""), &BTreeMap::new()),
            Err(CredentialVaultError::InvalidOrigin(_))
        ));
        let bad_otp_err = reopened
            .update_login(
                &login_meta.handle,
                None,
                None,
                &BTreeMap::from([("otp_secret".to_string(), Some(secret("not!base32")))]),
            )
            .expect_err("bad otp must fail");
        assert!(!bad_otp_err.to_string().contains("not!base32"));
        assert!(matches!(
            reopened.update_item("vault_unknown000", Some("Nope"), None, &BTreeMap::new()),
            Err(CredentialVaultError::NotFound(_))
        ));
        assert!(matches!(
            reopened.add_login_record(LoginInput {
                label: "Bad".to_string(),
                origin: "https://example.com".to_string(),
                identifier_type: Some("badge".to_string()),
                identifier: "ada".to_string(),
                password: secret("pw-ok"),
                otp_secret: None,
            }),
            Err(CredentialVaultError::InvalidItem(_))
        ));
        assert!(matches!(
            reopened.remove_item_of_kind(VaultKind::Login, &payment_meta.handle),
            Err(CredentialVaultError::InvalidItem(_))
        ));
        assert_eq!(
            std::fs::read(vault_file(&profile)).expect("snapshot after refusals"),
            snapshot_before
        );

        // Copying ciphertext + key into another profile fails AAD binding cleanly.
        let other = dir.path().join("profile-b");
        std::fs::create_dir_all(vault_dir(&other)).expect("other vault dir");
        std::fs::copy(vault_file(&profile), vault_file(&other)).expect("copy ciphertext");
        std::fs::copy(key_file(&profile), key_file(&other)).expect("copy key");
        assert!(matches!(
            open_file_err(&other),
            CredentialVaultError::Corrupt(_)
        ));

        // Exact-kind remove deletes all three records.
        assert!(
            reopened
                .remove_item_of_kind(VaultKind::Login, &login_meta.handle)
                .expect("remove login")
        );
        assert!(
            reopened
                .remove_item_of_kind(VaultKind::Payment, &payment_meta.handle)
                .expect("remove payment")
        );
        assert!(
            reopened
                .remove_item_of_kind(VaultKind::Address, &address_meta.handle)
                .expect("remove address")
        );
        assert!(
            reopened
                .list_record_metadata()
                .expect("empty list")
                .is_empty()
        );
    }
}
