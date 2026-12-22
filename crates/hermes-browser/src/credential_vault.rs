//! Browser credential-vault record contract (Plan 08 G2a).
//!
//! Metadata + secret types shared by the local encrypted vault (G2b) and the
//! password-manager adapters (G2d). This module is distinct from
//! [`crate::vault`], which only confines browser user-data paths and knows
//! nothing about credentials.
//!
//! Rules ported from Python `agent/vault_store.py` + `agent/vault_backends/base.py`:
//!
//! * Origins compare as exact `scheme://host[:effective-port]` strings
//!   ([`normalize_origin`]): default ports are stripped, IPv6 is
//!   browser-serialized, and URL credentials / opaque schemes are rejected.
//! * Metadata ([`VaultItemMeta`]) never carries secret values — only the login
//!   identifier, which Python treats as metadata the agent may type itself.
//! * Secrets ([`VaultSecret`]) live in an allowlisted map of [`SecretString`]
//!   with no `Serialize` impl, and error messages name fields, never values.
//! * Handles keep their backend prefix (`vault_` / `op:` / `bw:`) and never
//!   encode a password or browser cookie.
//! * A non-login item without an explicit site origin is listed but never
//!   filled ([`VaultItemMeta::fill_available`]); permissions are never
//!   inferred from a domain — no subdomain or wildcard matching anywhere here.

use secrecy::{ExposeSecret, SecretString};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::net::Ipv6Addr;
use url::{Host, Url};

pub mod local;
pub mod managers;

pub use local::LocalCredentialVault;
pub use managers::{
    BitwardenConfig, BitwardenLoginBackend, OnePasswordConfig, OnePasswordLoginBackend,
    OnePasswordSecrets,
};

/// Login identifier flavours, from Python `LOGIN_IDENTIFIER_TYPES`.
pub const LOGIN_IDENTIFIER_TYPES: [&str; 3] = ["email", "phone", "username"];
/// Canonical secret fields of a payment item, from Python `PAYMENT_FIELDS` (names only; the
/// WHATWG autocomplete tokens they map to are consumed by the fill path in G2e).
pub const PAYMENT_FIELDS: [&str; 6] = [
    "card_number",
    "cardholder_name",
    "exp_month",
    "exp_year",
    "cvc",
    "billing_postal_code",
];
/// Canonical secret fields of an address item, from Python `ADDRESS_FIELDS` (names only).
pub const ADDRESS_FIELDS: [&str; 6] = [
    "address_line1",
    "address_line2",
    "city",
    "state",
    "postal_code",
    "country",
];
/// Required payment inputs, from Python `REQUIRED_FIELDS["payment"]`.
pub const REQUIRED_PAYMENT_FIELDS: [&str; 4] = ["card_number", "exp_month", "exp_year", "cvc"];
/// Required address inputs, from Python `REQUIRED_FIELDS["address"]`.
pub const REQUIRED_ADDRESS_FIELDS: [&str; 4] = ["address_line1", "city", "postal_code", "country"];

/// Item kinds, from Python `VAULT_KINDS`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VaultKind {
    Login,
    Payment,
    Address,
}

impl VaultKind {
    /// Canonical lowercase kind name (`login` / `payment` / `address`).
    pub fn as_str(self) -> &'static str {
        match self {
            VaultKind::Login => "login",
            VaultKind::Payment => "payment",
            VaultKind::Address => "address",
        }
    }
}

/// Metadata-only view of a vault item. Never contains secret values.
///
/// For `Login` the identifier is metadata, not a secret: the agent may see it
/// and type it itself. Only the password (+ optional TOTP seed) is
/// vault-secret. Handles keep their backend prefix and never encode the
/// password or a browser cookie.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VaultItemMeta {
    pub handle: String,
    pub label: String,
    pub kind: VaultKind,
    pub origin: Option<String>,
    pub allowed_origins: Vec<String>,
    pub identifier: Option<String>,
    pub identifier_type: Option<String>,
    pub has_otp: bool,
}

impl VaultItemMeta {
    /// Whether the item may be offered for fill. Logins always carry an
    /// origin; a non-login item without an explicit site origin is shown
    /// unavailable and refused — permissions are never inferred from the
    /// domain (Plan 08 G2a "If" clause).
    pub fn fill_available(&self) -> bool {
        self.origin.is_some()
    }
}

/// Failures from the credential vault. Messages name handles, origins and
/// field names only — never secret values.
#[derive(Debug, thiserror::Error)]
pub enum CredentialVaultError {
    /// The backend is locked for this session; the surface must prompt to unlock.
    #[error("credential vault is locked")]
    Locked,
    /// No item with this (backend-prefixed) handle.
    #[error("vault item not found: {0}")]
    NotFound(String),
    /// Origin string failed normalization.
    #[error("invalid origin: {0}")]
    InvalidOrigin(String),
    /// Stored vault data is unreadable (bad ciphertext, unknown version, ...).
    #[error("vault data is corrupt: {0}")]
    Corrupt(String),
    /// The underlying backend failed (CLI error, keychain error, ...).
    #[error("vault backend error: {0}")]
    Backend(String),
    /// A new or edited item failed validation (unknown kind data, missing
    /// required fields, bad identifier type, ...). Names fields, never values.
    #[error("invalid vault item: {0}")]
    InvalidItem(String),
}

/// Login-backend contract: list login metadata (never secrets) and resolve one
/// secret payload at fill time. Ported from Python `LoginBackend`, widened to
/// all three [`VaultKind`]s; locked backends list nothing and fail resolution
/// with [`CredentialVaultError::Locked`].
pub trait CredentialVaultBackend: Send + Sync {
    /// Metadata only. Locked backends return an empty list.
    fn list(&self) -> Result<Vec<VaultItemMeta>, CredentialVaultError>;
    /// Metadata for one backend-prefixed handle, or `None`.
    fn metadata(&self, handle: &str) -> Result<Option<VaultItemMeta>, CredentialVaultError>;
    /// Full secret payload, server-side only. Fails with `Locked` while locked.
    fn resolve(&self, handle: &str) -> Result<VaultSecret, CredentialVaultError>;
    /// Whether secrets can be resolved without prompting first.
    fn is_unlocked(&self) -> bool;
}

/// Validated login identifier (metadata, not a secret).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoginIdentifier {
    identifier_type: String,
    identifier: String,
}

impl LoginIdentifier {
    /// Port of the login branch of Python `VaultStore._validated`: the type
    /// must be allowlisted and the identifier non-blank (stored trimmed).
    pub fn new(identifier_type: &str, identifier: &str) -> Result<Self, CredentialVaultError> {
        if !LOGIN_IDENTIFIER_TYPES.contains(&identifier_type) {
            return Err(CredentialVaultError::InvalidItem(format!(
                "identifier_type must be one of {LOGIN_IDENTIFIER_TYPES:?}"
            )));
        }
        let identifier = identifier.trim();
        if identifier.is_empty() {
            return Err(CredentialVaultError::InvalidItem(
                "login items require identifier and password".to_string(),
            ));
        }
        Ok(Self {
            identifier_type: identifier_type.to_string(),
            identifier: identifier.to_string(),
        })
    }

    pub fn identifier_type(&self) -> &str {
        &self.identifier_type
    }

    pub fn identifier(&self) -> &str {
        &self.identifier
    }
}

/// Secret payload of one vault item: an allowlisted field map of [`SecretString`].
///
/// Deliberately has no `Serialize` impl so secrets cannot reach tool results,
/// logs or the session DB; [`core::fmt::Debug`] shows the kind and field
/// names only, never values.
pub struct VaultSecret {
    kind: VaultKind,
    fields: BTreeMap<String, SecretString>,
}

impl VaultSecret {
    /// Password (+ optional TOTP seed) payload of a login item. The identifier
    /// lives in metadata, never here. A blank seed is dropped, matching
    /// Python's "empty value removes an optional field".
    pub fn login(
        password: SecretString,
        otp_secret: Option<SecretString>,
    ) -> Result<Self, CredentialVaultError> {
        if password.expose_secret().is_empty() {
            return Err(CredentialVaultError::InvalidItem(
                "login items require identifier and password".to_string(),
            ));
        }
        let mut fields = BTreeMap::new();
        fields.insert("password".to_string(), password);
        if let Some(seed) = otp_secret
            && !seed.expose_secret().trim().is_empty()
        {
            fields.insert("otp_secret".to_string(), seed);
        }
        Ok(Self {
            kind: VaultKind::Login,
            fields,
        })
    }

    /// Payment payload: unknown and blank fields are dropped (as in Python
    /// `_validated`), then the required inputs must all be present.
    pub fn payment(fields: BTreeMap<String, SecretString>) -> Result<Self, CredentialVaultError> {
        Self::shaped(
            VaultKind::Payment,
            &PAYMENT_FIELDS,
            &REQUIRED_PAYMENT_FIELDS,
            fields,
        )
    }

    /// Address payload, with the same drop-then-require rule as [`Self::payment`].
    pub fn address(fields: BTreeMap<String, SecretString>) -> Result<Self, CredentialVaultError> {
        Self::shaped(
            VaultKind::Address,
            &ADDRESS_FIELDS,
            &REQUIRED_ADDRESS_FIELDS,
            fields,
        )
    }

    fn shaped(
        kind: VaultKind,
        allowed: &[&str],
        required: &[&str],
        fields: BTreeMap<String, SecretString>,
    ) -> Result<Self, CredentialVaultError> {
        let kept: BTreeMap<String, SecretString> = fields
            .into_iter()
            .filter(|(name, value)| {
                allowed.contains(&name.as_str()) && !value.expose_secret().trim().is_empty()
            })
            .collect();
        let missing: Vec<&str> = required
            .iter()
            .copied()
            .filter(|name| !kept.contains_key(*name))
            .collect();
        if !missing.is_empty() {
            return Err(CredentialVaultError::InvalidItem(format!(
                "{} items require {}",
                kind.as_str(),
                missing.join(", ")
            )));
        }
        Ok(Self { kind, fields: kept })
    }

    pub fn kind(&self) -> VaultKind {
        self.kind
    }

    /// One secret field by canonical name, for the server-side fill path.
    pub fn get(&self, field: &str) -> Option<&SecretString> {
        self.fields.get(field)
    }

    /// Whether a TOTP seed is stored (codes can be minted without asking).
    pub fn has_otp(&self) -> bool {
        self.fields.contains_key("otp_secret")
    }

    /// Field names only — safe for metadata derivation and diagnostics.
    pub fn field_names(&self) -> Vec<&str> {
        self.fields.keys().map(String::as_str).collect()
    }
}

impl std::fmt::Debug for VaultSecret {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VaultSecret")
            .field("kind", &self.kind)
            .field("fields", &self.field_names())
            .finish()
    }
}

/// Normalize a URL or origin to `scheme://host[:effective-port]`, for exact
/// string comparison against the page's origin at fill time.
///
/// Ported from Python `normalize_origin`, with two deliberate tightenings from
/// the plan: URL credentials (userinfo) and opaque (`cannot-be-a-base`)
/// schemes are rejected instead of silently stripped. Default ports are
/// stripped per the WHATWG known-default table (a superset of Python's
/// http/https-only table), hosts are lowercased, IDNA domains are compared in
/// punycode as the browser serializes `location.origin`, and IPv6 is
/// browser-serialized (lowercase, compressed, bracketed, never a dotted IPv4
/// tail).
pub fn normalize_origin(url: &str) -> Result<String, CredentialVaultError> {
    let value = url.trim();
    if value.is_empty() {
        return Err(CredentialVaultError::InvalidOrigin(
            "origin is required".to_string(),
        ));
    }
    if !value.contains("://") {
        return Err(CredentialVaultError::InvalidOrigin(format!(
            "origin must include a scheme (got {value:?})"
        )));
    }
    let parsed = Url::parse(value).map_err(|_| {
        CredentialVaultError::InvalidOrigin(format!("could not parse origin from {value:?}"))
    })?;
    if !parsed.username().is_empty() || parsed.password().is_some() {
        // Never echo the input here: it carries the password.
        return Err(CredentialVaultError::InvalidOrigin(
            "origin must not contain credentials".to_string(),
        ));
    }
    if parsed.cannot_be_a_base() {
        return Err(CredentialVaultError::InvalidOrigin(format!(
            "origin must not use an opaque scheme (got {value:?})"
        )));
    }
    let host = match parsed.host() {
        Some(Host::Domain(domain)) => domain.to_owned(),
        Some(Host::Ipv4(addr)) => addr.to_string(),
        Some(Host::Ipv6(addr)) => format!("[{}]", serialize_ipv6(&addr)),
        None => {
            return Err(CredentialVaultError::InvalidOrigin(format!(
                "could not parse origin from {value:?}"
            )));
        }
    };
    match parsed.port() {
        Some(port) => Ok(format!("{}://{host}:{port}", parsed.scheme())),
        None => Ok(format!("{}://{host}", parsed.scheme())),
    }
}

/// An IPv6 host the way a browser serializes it in `location.origin`:
/// lowercase hex without leading zeros, the first longest run of two or more
/// zero groups as `::`, and never a dotted IPv4 tail. Port of Python
/// `_serialized_ipv6` (`std::net::Ipv6Addr`'s `Display` keeps dotted tails for
/// IPv4-mapped addresses, which a browser never emits).
fn serialize_ipv6(addr: &Ipv6Addr) -> String {
    let groups = addr.segments();
    let mut start: Option<usize> = None;
    let mut len: usize = 1;
    let mut i = 0;
    while i < 8 {
        let mut j = i;
        while j < 8 && groups[j] == 0 {
            j += 1;
        }
        if j - i > len {
            start = Some(i);
            len = j - i;
        }
        i = j.max(i + 1);
    }
    let text: Vec<String> = groups.iter().map(|g| format!("{g:x}")).collect();
    match start {
        None => text.join(":"),
        Some(s) => format!("{}::{}", text[..s].join(":"), text[s + len..].join(":")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use secrecy::{ExposeSecret, SecretString};
    use std::collections::BTreeMap;

    fn secret(value: &str) -> SecretString {
        SecretString::new(value.to_owned().into_boxed_str())
    }

    #[test]
    fn vault_origin_exact_scheme_host_effective_port() {
        let cases = [
            ("https://example.com/", "https://example.com"),
            (
                "https://example.com:443/login?next=1#frag",
                "https://example.com",
            ),
            ("http://example.com:80/a", "http://example.com"),
            ("http://example.com:8080/a", "http://example.com:8080"),
            ("HTTPS://EXAMPLE.COM/Path", "https://example.com"),
            ("  https://example.com/  ", "https://example.com"),
            (
                "https://[FD00:0DB8:0:0:0:0:0:1]/login",
                "https://[fd00:db8::1]",
            ),
            ("http://[0:0:0:0:0:0:0:1]:8080/", "http://[::1]:8080"),
            ("https://[::1]/", "https://[::1]"),
            ("https://[::ffff:192.0.2.1]/", "https://[::ffff:c000:201]"),
            ("https://münchen.de/search?q=1", "https://xn--mnchen-3ya.de"),
            (
                "ftp://files.example.com:2121/pub",
                "ftp://files.example.com:2121",
            ),
            ("ws://example.com/socket", "ws://example.com"),
            ("wss://example.com:8443/x", "wss://example.com:8443"),
        ];
        for (input, expected) in cases {
            assert_eq!(
                normalize_origin(input).unwrap(),
                expected,
                "input {input:?}"
            );
        }
    }

    #[test]
    fn vault_origin_rejects_credentials_opaque_and_bare_hosts() {
        for input in [
            "",
            "   ",
            "example.com",
            "example.com/login",
            "https:example.com",
            "https://user@example.com/",
            "https://user:pass@example.com/",
            "https://example.com:99999/",
            "mailto:user@example.com",
            "data:text/plain,hello",
            "file:///etc/passwd",
            "about:blank",
        ] {
            assert!(
                matches!(
                    normalize_origin(input),
                    Err(CredentialVaultError::InvalidOrigin(_))
                ),
                "input {input:?} must be rejected"
            );
        }
        // The credential rejection must not echo the password back in the error.
        let err = normalize_origin("https://user:hunter2@example.com/").unwrap_err();
        assert!(!err.to_string().contains("hunter2"), "error: {err}");
    }

    #[test]
    fn vault_metadata_has_no_payment_or_login_secrets() {
        let password = "s3cr3t-p@ssw0rd-9917";
        let card = "4111111111111111";
        let login_secret = VaultSecret::login(secret(password), None).unwrap();
        let login_meta = VaultItemMeta {
            handle: "vault_a1b2c3d4e5f6".to_string(),
            label: "Example".to_string(),
            kind: VaultKind::Login,
            origin: Some("https://example.com".to_string()),
            allowed_origins: vec!["https://example.com".to_string()],
            identifier: Some("user@example.com".to_string()),
            identifier_type: Some("email".to_string()),
            has_otp: login_secret.has_otp(),
        };
        let login_json = serde_json::to_string(&login_meta).unwrap();
        // The identifier is metadata (the agent may type it itself); the password is not.
        assert!(login_json.contains("user@example.com"));
        assert!(!login_json.contains(password));
        assert!(login_meta.handle.starts_with("vault_"));
        assert!(!login_meta.handle.contains(password));

        let mut fields = BTreeMap::new();
        fields.insert("card_number".to_string(), secret(card));
        fields.insert("exp_month".to_string(), secret("12"));
        fields.insert("exp_year".to_string(), secret("2030"));
        fields.insert("cvc".to_string(), secret("123"));
        let payment_secret = VaultSecret::payment(fields).unwrap();
        assert_eq!(
            payment_secret.get("card_number").unwrap().expose_secret(),
            card
        );
        let payment_meta = VaultItemMeta {
            handle: "vault_b2c3d4e5f6a7".to_string(),
            label: "Visa".to_string(),
            kind: VaultKind::Payment,
            origin: Some("https://shop.example.com".to_string()),
            allowed_origins: Vec::new(),
            identifier: None,
            identifier_type: None,
            has_otp: payment_secret.has_otp(),
        };
        let payment_json = serde_json::to_string(&payment_meta).unwrap();
        assert!(!payment_json.contains("card_number"));
        assert!(!payment_json.contains(card));
    }

    #[test]
    fn vault_login_identifier_types_allowlist() {
        for id_type in ["email", "phone", "username"] {
            let id = LoginIdentifier::new(id_type, "  user@example.com ").unwrap();
            assert_eq!(id.identifier_type(), id_type);
            assert_eq!(id.identifier(), "user@example.com");
        }
        for id_type in ["handle", "Email", "", "user"] {
            assert!(
                matches!(
                    LoginIdentifier::new(id_type, "u"),
                    Err(CredentialVaultError::InvalidItem(_))
                ),
                "type {id_type:?} must be rejected"
            );
        }
        assert!(matches!(
            LoginIdentifier::new("email", "  "),
            Err(CredentialVaultError::InvalidItem(_))
        ));
        assert!(VaultSecret::login(secret(""), None).is_err());
    }

    #[test]
    fn vault_secret_payment_and_address_allowlist_required() {
        let mut partial = BTreeMap::new();
        partial.insert("card_number".to_string(), secret("4111111111111111"));
        partial.insert("exp_month".to_string(), secret("12"));
        partial.insert("nickname".to_string(), secret("work card"));
        partial.insert("cvc".to_string(), secret("   "));
        let err = VaultSecret::payment(partial).unwrap_err();
        assert!(matches!(err, CredentialVaultError::InvalidItem(_)));
        let msg = err.to_string();
        assert!(
            msg.contains("exp_year") && msg.contains("cvc"),
            "missing names listed: {msg}"
        );
        assert!(
            !msg.contains("4111111111111111"),
            "values never in errors: {msg}"
        );

        let mut full = BTreeMap::new();
        full.insert("card_number".to_string(), secret("4111111111111111"));
        full.insert("cardholder_name".to_string(), secret("Ada"));
        full.insert("exp_month".to_string(), secret("12"));
        full.insert("exp_year".to_string(), secret("2030"));
        full.insert("cvc".to_string(), secret("123"));
        full.insert("nickname".to_string(), secret("work card"));
        let payment = VaultSecret::payment(full).unwrap();
        assert_eq!(payment.kind(), VaultKind::Payment);
        assert!(payment.get("nickname").is_none());
        assert_eq!(
            payment.field_names(),
            vec![
                "card_number",
                "cardholder_name",
                "cvc",
                "exp_month",
                "exp_year"
            ]
        );

        let mut addr = BTreeMap::new();
        addr.insert("address_line1".to_string(), secret("1 Main St"));
        addr.insert("city".to_string(), secret("Springfield"));
        addr.insert("postal_code".to_string(), secret("12345"));
        let err = VaultSecret::address(addr).unwrap_err();
        assert!(err.to_string().contains("country"), "error: {err}");
    }

    #[test]
    fn vault_non_login_without_origin_is_unavailable_for_fill() {
        let meta = |kind: VaultKind, origin: Option<&str>| VaultItemMeta {
            handle: "vault_0123456789ab".to_string(),
            label: "item".to_string(),
            kind,
            origin: origin.map(str::to_string),
            allowed_origins: Vec::new(),
            identifier: None,
            identifier_type: None,
            has_otp: false,
        };
        assert!(meta(VaultKind::Login, Some("https://example.com")).fill_available());
        assert!(meta(VaultKind::Payment, Some("https://shop.example.com")).fill_available());
        assert!(!meta(VaultKind::Payment, None).fill_available());
        assert!(!meta(VaultKind::Address, None).fill_available());
        // Availability comes only from an explicit site origin — never from domain shape.
        assert!(!meta(VaultKind::Address, None).fill_available());
    }

    #[test]
    fn vault_secret_debug_hides_values() {
        let with_otp =
            VaultSecret::login(secret("hunter2-secret"), Some(secret("JBSW Y3DP"))).unwrap();
        assert!(with_otp.has_otp());
        let dbg = format!("{with_otp:?}");
        assert!(!dbg.contains("hunter2-secret"), "debug: {dbg}");
        assert!(!dbg.contains("JBSW"), "debug: {dbg}");
        assert!(dbg.contains("password"), "debug: {dbg}");

        let no_otp = VaultSecret::login(secret("hunter2-secret"), Some(secret("  "))).unwrap();
        assert!(!no_otp.has_otp());
    }

    #[test]
    fn vault_backend_trait_is_object_safe_send_sync() {
        struct Locked;
        impl CredentialVaultBackend for Locked {
            fn list(&self) -> Result<Vec<VaultItemMeta>, CredentialVaultError> {
                Ok(Vec::new())
            }
            fn metadata(
                &self,
                _handle: &str,
            ) -> Result<Option<VaultItemMeta>, CredentialVaultError> {
                Ok(None)
            }
            fn resolve(&self, _handle: &str) -> Result<VaultSecret, CredentialVaultError> {
                Err(CredentialVaultError::Locked)
            }
            fn is_unlocked(&self) -> bool {
                false
            }
        }
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Locked>();
        let backend: Box<dyn CredentialVaultBackend> = Box::new(Locked);
        assert!(!backend.is_unlocked());
        assert!(matches!(
            backend.resolve("vault_deadbeefcafe"),
            Err(CredentialVaultError::Locked)
        ));
    }
}
