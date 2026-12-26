//! Email platform factory: builds one profile's verified-TLS IMAP/SMTP
//! [`Binding`] and its single bounded polling worker.
//!
//! **Inputs.** Only the profile's `config.yaml` (`platforms.email`) and
//! its isolated secrets are read — never the process environment or
//! another profile. `EMAIL_PASSWORD` is read strictly from scoped secrets,
//! never from `config.yaml`.
//!
//! **Security posture.** Unsafe opt-outs (`imap_tls_verify=false`,
//! `smtp_tls_verify=false`, `plain`/`none` security modes,
//! `require_authenticated_sender=false`, `EMAIL_TRUST_FROM_HEADER=true`)
//! are refused loudly before checking for missing credentials.
//!
//! **Enablement.** Explicit `enabled: false` wins and omits the platform.
//! Absent `enabled` turns the platform on when `address`, `EMAIL_PASSWORD`,
//! `imap_host`, `smtp_host`, and `authserv_id` are all set; partial
//! configuration or `enabled: true` without all five returns a fixed
//! diagnostic that never echoes a configured value.
//!
//! **Defaults.** `imap_port=993`, `smtp_port=587`, `imap_security=tls`,
//! `smtp_security=tls` on port 465 else `starttls`, `poll_interval=15` s
//! (minimum 1 s), `default_subject="Hermes Agent"`, `allow_all_users=false`.

use std::collections::HashSet;
use std::sync::Arc;
use std::time::Duration;

use hermes_gateway::PlatformAdapter;
use hermes_gateway::admission::{PlatformAdmission, parse_allowlist};
use hermes_platforms::email::imap::{ImapConfig, ImapSecurity};
use hermes_platforms::email::{
    EmailAdapter, EmailConfig, ImapConnector, LettreSmtpTransport, MailPollOptions, PLATFORM,
    ProductionImapConnector, SmtpTransport,
};
use serde_json::{Map, Value};

use super::other::{WorkerAdapter, enabled, setting};
use super::{Binding, Boot, ReplyMode, dm_rule};

/// The profile name is not a valid literal segment.
pub const ERR_PROFILE: &str = "email: profile name is invalid";
/// Enabled (or partially configured) without all required settings.
pub const ERR_NOT_CONFIGURED: &str =
    "email: configure address, EMAIL_PASSWORD, imap_host, smtp_host, and authserv_id";
/// Insecure TLS verification or plaintext transport settings were requested.
pub const ERR_INSECURE_TLS: &str =
    "email: insecure TLS or plaintext connection settings are refused";
/// Unsafe sender authentication opt-outs or invalid `authserv_id` were requested.
pub const ERR_UNSAFE_AUTH: &str =
    "email: disabling authenticated sender checks or trusting From headers is refused";
/// `imap_port` or `smtp_port` is not an integer in 1..65535.
pub const ERR_PORT: &str = "email: imap_port and smtp_port must be 1..65535";
/// `poll_interval` is not a valid non-negative integer number of seconds.
pub const ERR_POLL_INTERVAL: &str = "email: poll_interval must be a non-negative integer";
/// `allow_all_users` / `EMAIL_ALLOW_ALL_USERS` is not a recognised boolean.
pub const ERR_ALLOW_ALL: &str =
    "email: allow_all_users or EMAIL_ALLOW_ALL_USERS must be true or false";
/// `address` / `EMAIL_ADDRESS` is not a valid email address.
pub const ERR_ADDRESS: &str = "email: address must be a valid email address";
/// Production SMTP transport construction failed.
pub const ERR_TRANSPORT: &str = "email: SMTP transport could not be constructed";

const DEFAULT_IMAP_PORT: u16 = 993;
const DEFAULT_SMTP_PORT: u16 = 587;
const DEFAULT_POLL_INTERVAL_SECS: u64 = 15;
const DEFAULT_SUBJECT: &str = "Hermes Agent";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SmtpSecurity {
    Tls,
    StartTls,
}

enum TransportSource {
    Production,
    #[cfg(test)]
    Injected {
        smtp: Arc<dyn SmtpTransport>,
        imap: Arc<dyn ImapConnector>,
    },
}

/// The registered [`super::Factory`]: build the verified-TLS email adapter
/// and its single bounded IMAP polling worker.
pub fn build(boot: &Boot<'_>) -> Result<Option<Binding>, &'static str> {
    build_inner(boot, TransportSource::Production)
}

#[cfg(test)]
pub(crate) fn build_with_seams(
    boot: &Boot<'_>,
    smtp: Arc<dyn SmtpTransport>,
    imap: Arc<dyn ImapConnector>,
) -> Result<Option<Binding>, &'static str> {
    build_inner(boot, TransportSource::Injected { smtp, imap })
}

fn build_inner(boot: &Boot<'_>, source: TransportSource) -> Result<Option<Binding>, &'static str> {
    if hermes_home::validate_profile_name(boot.profile.name.as_str()).is_err() {
        return Err(ERR_PROFILE);
    }
    if enabled(boot, PLATFORM) == Some(false) {
        return Ok(None);
    }
    let extra = extra_of(boot);

    // Refuse unsafe TLS / sender-trust opt-outs before checking credentials.
    reject_unsafe_options(boot, extra)?;

    let address = setting(boot, PLATFORM, "address", "EMAIL_ADDRESS");
    // Password is strictly secret-scoped, never read from config.yaml.
    let password = secret_text(boot, "EMAIL_PASSWORD");
    let imap_host = setting(boot, PLATFORM, "imap_host", "EMAIL_IMAP_HOST");
    let smtp_host = setting(boot, PLATFORM, "smtp_host", "EMAIL_SMTP_HOST");
    let authserv_id = setting(boot, PLATFORM, "authserv_id", "EMAIL_AUTHSERV_ID");

    let required = [
        address.is_some(),
        password.is_some(),
        imap_host.is_some(),
        smtp_host.is_some(),
        authserv_id.is_some(),
    ];
    let present = required.iter().filter(|on| **on).count();
    if present < required.len() {
        return match enabled(boot, PLATFORM) {
            Some(true) => Err(ERR_NOT_CONFIGURED),
            _ if present > 0 => Err(ERR_NOT_CONFIGURED),
            _ => Ok(None),
        };
    }

    let address = address.ok_or(ERR_NOT_CONFIGURED)?;
    let password = password.ok_or(ERR_NOT_CONFIGURED)?;
    let imap_host = imap_host.ok_or(ERR_NOT_CONFIGURED)?;
    let smtp_host = smtp_host.ok_or(ERR_NOT_CONFIGURED)?;
    let authserv_id = authserv_id.ok_or(ERR_NOT_CONFIGURED)?;

    let account = address.trim().to_ascii_lowercase();
    if !is_valid_email_address(&account) {
        return Err(ERR_ADDRESS);
    }
    if !is_valid_authserv_id(&authserv_id) {
        return Err(ERR_UNSAFE_AUTH);
    }

    let imap_port = parse_port(
        boot,
        extra,
        "imap_port",
        "EMAIL_IMAP_PORT",
        DEFAULT_IMAP_PORT,
    )?;
    let smtp_port = parse_port(
        boot,
        extra,
        "smtp_port",
        "EMAIL_SMTP_PORT",
        DEFAULT_SMTP_PORT,
    )?;
    let imap_security = parse_imap_security(boot, extra)?;
    let smtp_security = parse_smtp_security(boot, extra, smtp_port)?;
    let poll_interval_secs = parse_poll_interval(boot, extra)?.max(1);
    let default_subject = setting(boot, PLATFORM, "default_subject", "EMAIL_DEFAULT_SUBJECT")
        .unwrap_or_else(|| DEFAULT_SUBJECT.to_owned());

    let allowed_users = allowlist(boot, extra);
    let allow_all_users = parse_optional_flag(
        boot,
        extra,
        "allow_all_users",
        "EMAIL_ALLOW_ALL_USERS",
        ERR_ALLOW_ALL,
    )?
    .unwrap_or(false);
    let has_allowlist = !allowed_users.is_empty()
        || allow_all_users
        || secret_text(boot, "GATEWAY_ALLOWED_USERS").is_some();
    let dm = dm_rule(boot.config, PLATFORM, has_allowlist)?;

    let (smtp, imap): (Arc<dyn SmtpTransport>, Arc<dyn ImapConnector>) = match source {
        TransportSource::Production => {
            let smtp_transport = match smtp_security {
                SmtpSecurity::Tls => {
                    LettreSmtpTransport::new(&smtp_host, smtp_port, &account, &password)
                }
                SmtpSecurity::StartTls => {
                    LettreSmtpTransport::starttls(&smtp_host, smtp_port, &account, &password)
                }
            }
            .map_err(|_| ERR_TRANSPORT)?;
            let imap_connector = ProductionImapConnector::new(ImapConfig {
                host: imap_host,
                port: imap_port,
                security: imap_security,
                username: account.clone(),
                password,
            });
            (Arc::new(smtp_transport), Arc::new(imap_connector))
        }
        #[cfg(test)]
        TransportSource::Injected { smtp, imap } => (smtp, imap),
    };

    let email_config = EmailConfig {
        address: Some(account.clone()),
        smtp_host: Some(smtp_host),
        smtp_port: Some(smtp_port),
        default_subject: Some(default_subject),
    };
    let poll_options = MailPollOptions {
        authserv_id,
        poll_interval: Duration::from_secs(poll_interval_secs),
        allowed_users: allowed_users.clone(),
        allow_all_users,
    };
    let inner = Arc::new(EmailAdapter::new(smtp, email_config).with_mail_poll(imap, poll_options));
    let adapter = Arc::new(WorkerAdapter::new(Arc::clone(&inner), |adapter| {
        Box::pin(async move { adapter.run_mail_loop().await })
    }));

    Ok(Some(Binding {
        adapter: adapter as Arc<dyn PlatformAdapter>,
        account,
        webhook: None,
        admission: PlatformAdmission {
            allowed_users,
            allowed_chats: HashSet::new(),
            allow_all_users,
        },
        home: None,
        require_mention: false,
        group_users: HashSet::new(),
        dm,
        reply: ReplyMode::First,
    }))
}

fn reject_unsafe_options(
    boot: &Boot<'_>,
    extra: Option<&Map<String, Value>>,
) -> Result<(), &'static str> {
    if flag_any_eq(
        boot,
        extra,
        "imap_tls_verify",
        "EMAIL_IMAP_TLS_VERIFY",
        false,
        ERR_INSECURE_TLS,
    )? {
        return Err(ERR_INSECURE_TLS);
    }
    if flag_any_eq(
        boot,
        extra,
        "smtp_tls_verify",
        "EMAIL_SMTP_TLS_VERIFY",
        false,
        ERR_INSECURE_TLS,
    )? {
        return Err(ERR_INSECURE_TLS);
    }
    if flag_any_eq(
        boot,
        extra,
        "require_authenticated_sender",
        "EMAIL_REQUIRE_AUTHENTICATED_SENDER",
        false,
        ERR_UNSAFE_AUTH,
    )? {
        return Err(ERR_UNSAFE_AUTH);
    }
    if flag_any_eq(
        boot,
        extra,
        "trust_from_header",
        "EMAIL_TRUST_FROM_HEADER",
        true,
        ERR_UNSAFE_AUTH,
    )? {
        return Err(ERR_UNSAFE_AUTH);
    }
    reject_insecure_security_value(extra, "imap_security")?;
    reject_insecure_security_secret(boot, "EMAIL_IMAP_SECURITY")?;
    reject_insecure_security_value(extra, "smtp_security")?;
    reject_insecure_security_secret(boot, "EMAIL_SMTP_SECURITY")?;
    Ok(())
}

fn flag_any_eq(
    boot: &Boot<'_>,
    extra: Option<&Map<String, Value>>,
    key: &str,
    env: &str,
    forbidden: bool,
    err: &'static str,
) -> Result<bool, &'static str> {
    let mut hit = false;
    if let Some(value) = extra.and_then(|map| map.get(key)).filter(|v| !v.is_null()) {
        let parsed = parse_flag_value(value).ok_or(err)?;
        if parsed == forbidden {
            hit = true;
        }
    }
    if let Some(raw) = secret_text(boot, env) {
        let parsed = parse_flag(&raw).ok_or(err)?;
        if parsed == forbidden {
            hit = true;
        }
    }
    Ok(hit)
}

fn reject_insecure_security_value(
    extra: Option<&Map<String, Value>>,
    key: &str,
) -> Result<(), &'static str> {
    let Some(value) = extra.and_then(|map| map.get(key)).filter(|v| !v.is_null()) else {
        return Ok(());
    };
    let Some(raw) = value.as_str() else {
        return Err(ERR_INSECURE_TLS);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(());
    }
    validate_security_mode(trimmed)
}

fn reject_insecure_security_secret(boot: &Boot<'_>, env: &str) -> Result<(), &'static str> {
    let Some(raw) = secret_text(boot, env) else {
        return Ok(());
    };
    validate_security_mode(&raw)
}

fn validate_security_mode(raw: &str) -> Result<(), &'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "tls" | "starttls" => Ok(()),
        _ => Err(ERR_INSECURE_TLS),
    }
}

fn parse_imap_security(
    boot: &Boot<'_>,
    extra: Option<&Map<String, Value>>,
) -> Result<ImapSecurity, &'static str> {
    let raw = setting_raw(boot, extra, "imap_security", "EMAIL_IMAP_SECURITY");
    let mode = raw.as_deref().map(|s| s.trim().to_ascii_lowercase());
    match mode.as_deref() {
        None | Some("tls") => Ok(ImapSecurity::Tls),
        Some("starttls") => Ok(ImapSecurity::StartTls),
        Some(_) => Err(ERR_INSECURE_TLS),
    }
}

fn parse_smtp_security(
    boot: &Boot<'_>,
    extra: Option<&Map<String, Value>>,
    smtp_port: u16,
) -> Result<SmtpSecurity, &'static str> {
    let raw = setting_raw(boot, extra, "smtp_security", "EMAIL_SMTP_SECURITY");
    let mode = raw.as_deref().map(|s| s.trim().to_ascii_lowercase());
    match mode.as_deref() {
        None => Ok(if smtp_port == 465 {
            SmtpSecurity::Tls
        } else {
            SmtpSecurity::StartTls
        }),
        Some("tls") => Ok(SmtpSecurity::Tls),
        Some("starttls") => Ok(SmtpSecurity::StartTls),
        Some(_) => Err(ERR_INSECURE_TLS),
    }
}

fn setting_raw(
    boot: &Boot<'_>,
    extra: Option<&Map<String, Value>>,
    key: &str,
    env: &str,
) -> Option<String> {
    if let Some(secret) = secret_text(boot, env) {
        return Some(secret);
    }
    extra?
        .get(key)?
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
}

fn extra_of<'a>(boot: &Boot<'a>) -> Option<&'a Map<String, Value>> {
    boot.config
        .get("platforms")?
        .get(PLATFORM)?
        .get("extra")?
        .as_object()
}

fn secret_text(boot: &Boot<'_>, env: &str) -> Option<String> {
    boot.secrets
        .get(env)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(ToOwned::to_owned)
}

fn parse_port(
    boot: &Boot<'_>,
    extra: Option<&Map<String, Value>>,
    key: &str,
    env: &str,
    default: u16,
) -> Result<u16, &'static str> {
    if let Some(raw) = secret_text(boot, env) {
        return parse_port_text(&raw);
    }
    if let Some(value) = extra.and_then(|map| map.get(key)).filter(|v| !v.is_null()) {
        return parse_port_value(value);
    }
    Ok(default)
}

fn parse_port_value(value: &Value) -> Result<u16, &'static str> {
    match value {
        Value::Number(number) => number
            .as_u64()
            .and_then(|port| u16::try_from(port).ok())
            .filter(|port| *port >= 1)
            .ok_or(ERR_PORT),
        Value::String(raw) => parse_port_text(raw),
        _ => Err(ERR_PORT),
    }
}

fn parse_port_text(raw: &str) -> Result<u16, &'static str> {
    raw.trim()
        .parse::<u32>()
        .ok()
        .and_then(|port| u16::try_from(port).ok())
        .filter(|port| *port >= 1)
        .ok_or(ERR_PORT)
}

fn parse_poll_interval(
    boot: &Boot<'_>,
    extra: Option<&Map<String, Value>>,
) -> Result<u64, &'static str> {
    if let Some(raw) = secret_text(boot, "EMAIL_POLL_INTERVAL") {
        return raw.trim().parse::<u64>().map_err(|_| ERR_POLL_INTERVAL);
    }
    match extra
        .and_then(|map| map.get("poll_interval"))
        .filter(|v| !v.is_null())
    {
        None => Ok(DEFAULT_POLL_INTERVAL_SECS),
        Some(Value::Number(number)) => number.as_u64().ok_or(ERR_POLL_INTERVAL),
        Some(Value::String(raw)) => raw.trim().parse::<u64>().map_err(|_| ERR_POLL_INTERVAL),
        Some(_) => Err(ERR_POLL_INTERVAL),
    }
}

fn parse_optional_flag(
    boot: &Boot<'_>,
    extra: Option<&Map<String, Value>>,
    key: &str,
    env: &str,
    err: &'static str,
) -> Result<Option<bool>, &'static str> {
    if let Some(raw) = secret_text(boot, env) {
        return parse_flag(&raw).map(Some).ok_or(err);
    }
    match extra.and_then(|map| map.get(key)).filter(|v| !v.is_null()) {
        None => Ok(None),
        Some(value) => parse_flag_value(value).map(Some).ok_or(err),
    }
}

fn parse_flag_value(value: &Value) -> Option<bool> {
    match value {
        Value::Bool(on) => Some(*on),
        Value::String(raw) => parse_flag(raw),
        _ => None,
    }
}

fn parse_flag(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" | "on" => Some(true),
        "false" | "0" | "no" | "off" => Some(false),
        _ => None,
    }
}

fn allowlist(boot: &Boot<'_>, extra: Option<&Map<String, Value>>) -> HashSet<String> {
    let raw_ids = match secret_text(boot, "EMAIL_ALLOWED_USERS") {
        Some(text) => parse_allowlist(&text),
        None => match extra.and_then(|map| map.get("allowed_users")) {
            Some(Value::Array(items)) => items
                .iter()
                .filter_map(Value::as_str)
                .map(str::trim)
                .filter(|id| !id.is_empty())
                .map(ToOwned::to_owned)
                .collect(),
            Some(Value::String(text)) => parse_allowlist(text),
            _ => HashSet::new(),
        },
    };
    raw_ids
        .into_iter()
        .map(|id| id.trim().to_ascii_lowercase())
        .filter(|id| !id.is_empty())
        .collect()
}

fn is_valid_email_address(addr: &str) -> bool {
    let Some((local, domain)) = addr.split_once('@') else {
        return false;
    };
    if domain.contains('@') {
        return false;
    }
    let valid_local = !local.is_empty()
        && !local.chars().any(|c| {
            c.is_whitespace() || c.is_control() || matches!(c, '<' | '>' | ',' | ';' | '"' | '\\')
        });
    let valid_domain = !domain.is_empty()
        && !domain.starts_with('.')
        && !domain.ends_with('.')
        && !domain.contains("..")
        && !domain.chars().any(|c| {
            c.is_whitespace()
                || c.is_control()
                || matches!(
                    c,
                    '<' | '>'
                        | '@'
                        | ','
                        | ';'
                        | '"'
                        | '\''
                        | '\\'
                        | '('
                        | ')'
                        | '/'
                        | ':'
                        | '='
                        | '?'
                )
        });
    valid_local && valid_domain
}

fn is_valid_authserv_id(pin: &str) -> bool {
    let trimmed = pin.trim();
    !trimmed.is_empty()
        && !trimmed.chars().any(|c| {
            c.is_whitespace() || c.is_control() || matches!(c, ';' | '(' | ')' | '"' | '\\' | '=')
        })
}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};
    use std::path::Path;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use async_trait::async_trait;
    use hermes_agent::turn_factory::{ProcessEnvSnapshot, ProfileSecrets};
    use hermes_gateway::{AdapterError, Kind, OutboundMessage};
    use hermes_platforms::email::{FakeSmtpTransport, ImapConnector, ImapMailClient};
    use serde_json::{Value, json};

    use super::{
        ERR_INSECURE_TLS, ERR_NOT_CONFIGURED, ERR_UNSAFE_AUTH, ReplyMode, build, build_with_seams,
    };
    use crate::cron_ticker::ProfileInfo;
    use crate::platforms::Boot;

    const PASSWORD_FIXTURE: &str = "fixture-imap-smtp-value";

    struct MockMailState {
        uidvalidity: u32,
        unseen: Vec<u32>,
        headers: HashMap<u32, Vec<u8>>,
        bodies: HashMap<u32, Vec<u8>>,
        body_fetches: Vec<u32>,
        marked_seen: Vec<u32>,
    }

    struct MockImapClient {
        state: Arc<Mutex<MockMailState>>,
    }

    #[async_trait]
    impl ImapMailClient for MockImapClient {
        async fn select_inbox(&mut self) -> Result<u32, AdapterError> {
            Ok(self.state.lock().expect("mock lock").uidvalidity)
        }

        async fn search_unseen(&mut self) -> Result<Vec<u32>, AdapterError> {
            Ok(self.state.lock().expect("mock lock").unseen.clone())
        }

        async fn fetch_headers(&mut self, uid: u32) -> Result<Vec<u8>, AdapterError> {
            self.state
                .lock()
                .expect("mock lock")
                .headers
                .get(&uid)
                .cloned()
                .ok_or_else(|| AdapterError::Platform {
                    platform: "email".to_owned(),
                    message: "missing fixture headers".to_owned(),
                })
        }

        async fn fetch_body(&mut self, uid: u32) -> Result<Vec<u8>, AdapterError> {
            let mut state = self.state.lock().expect("mock lock");
            state.body_fetches.push(uid);
            state
                .bodies
                .get(&uid)
                .cloned()
                .ok_or_else(|| AdapterError::Platform {
                    platform: "email".to_owned(),
                    message: "missing fixture body".to_owned(),
                })
        }

        async fn mark_seen(&mut self, uid: u32) -> Result<(), AdapterError> {
            let mut state = self.state.lock().expect("mock lock");
            state.marked_seen.push(uid);
            state.unseen.retain(|id| *id != uid);
            Ok(())
        }
    }

    struct MockImapConnector {
        state: Arc<Mutex<MockMailState>>,
    }

    #[async_trait]
    impl ImapConnector for MockImapConnector {
        async fn connect(&self) -> Result<Box<dyn ImapMailClient>, AdapterError> {
            Ok(Box::new(MockImapClient {
                state: Arc::clone(&self.state),
            }))
        }
    }

    fn profile(home: &Path) -> ProfileInfo {
        ProfileInfo {
            name: "default".to_owned(),
            home: home.to_path_buf(),
            root: home.to_path_buf(),
            python_root: None,
        }
    }

    fn base_config() -> Value {
        json!({
            "platforms": {
                "email": {
                    "extra": {
                        "address": "Bot@Example.Test",
                        "imap_host": "imap.example.test",
                        "smtp_host": "smtp.example.test",
                        "authserv_id": "mx.receiver.test",
                        "allowed_users": ["Alice@Example.Test"]
                    }
                }
            }
        })
    }

    fn header_line(raw: &str, name: &str) -> String {
        raw.lines()
            .find(|line| line.to_ascii_lowercase().starts_with(&format!("{name}:")))
            .unwrap_or("")
            .trim()
            .to_owned()
    }

    #[tokio::test]
    async fn email_fetches_authorized_body_then_replies_in_thread() {
        let home = tempfile::tempdir().expect("tempdir");
        let prof = profile(home.path());
        let cfg = base_config();
        let env = ProcessEnvSnapshot::from_vars([("EMAIL_PASSWORD", PASSWORD_FIXTURE)]);
        let secrets = ProfileSecrets::load(&env, home.path(), None);

        let mut headers = HashMap::new();
        headers.insert(
            41,
            b"From: spoof@example.test\r\n\
              Authentication-Results: attacker.test; dmarc=pass header.from=example.test\r\n\
              Subject: Spoof\r\n\
              Message-ID: <spoof@test.example>\r\n\r\n"
                .to_vec(),
        );
        headers.insert(
            42,
            b"From: Alice <alice@example.test>\r\n\
              Authentication-Results: mx.receiver.test; dmarc=pass header.from=example.test\r\n\
              Subject: Hello\r\n\
              Message-ID: <m@test.example>\r\n\r\n"
                .to_vec(),
        );

        let mut bodies = HashMap::new();
        bodies.insert(
            42,
            b"From: Alice <alice@example.test>\r\n\
              Authentication-Results: mx.receiver.test; dmarc=pass header.from=example.test\r\n\
              Subject: Hello\r\n\
              Message-ID: <m@test.example>\r\n\
              Content-Type: text/plain; charset=utf-8\r\n\r\n\
              hi there"
                .to_vec(),
        );

        let state = Arc::new(Mutex::new(MockMailState {
            uidvalidity: 9,
            unseen: vec![41, 42],
            headers,
            bodies,
            body_fetches: Vec::new(),
            marked_seen: Vec::new(),
        }));
        let smtp = Arc::new(FakeSmtpTransport::new());
        let imap = Arc::new(MockImapConnector {
            state: Arc::clone(&state),
        });

        let binding = build_with_seams(
            &Boot {
                profile: &prof,
                config: &cfg,
                secrets: &secrets,
            },
            smtp.clone(),
            imap,
        )
        .expect("factory ok")
        .expect("binding present");

        assert_eq!(binding.account, "bot@example.test");
        assert!(binding.webhook.is_none());
        assert_eq!(binding.adapter.platform(), "email");
        assert_eq!(binding.reply, ReplyMode::First);
        assert_eq!(
            binding.admission.allowed_users,
            HashSet::from(["alice@example.test".to_owned()])
        );

        binding.adapter.start().await.expect("adapter start");
        let event = tokio::time::timeout(Duration::from_secs(5), binding.adapter.next_event())
            .await
            .expect("event arrived in time")
            .expect("one inbound event");
        assert_eq!(event.event_id, "9:42");
        assert_eq!(event.route.kind, Kind::Dm);
        assert_eq!(event.route.chat, "alice@example.test");
        assert_eq!(event.msg.chat_id, "alice@example.test");
        assert_eq!(event.msg.user_id, "alice@example.test");
        assert_eq!(event.msg.message_id.as_deref(), Some("<m@test.example>"));
        assert_eq!(event.msg.text, "hi there");

        {
            let mock = state.lock().expect("mock lock");
            assert!(
                !mock.body_fetches.contains(&41),
                "spoofed UID 41 must not trigger fetch_body: {:?}",
                mock.body_fetches
            );
            assert!(
                mock.marked_seen.contains(&41),
                "spoofed UID 41 must be marked seen: {:?}",
                mock.marked_seen
            );
            assert!(
                !mock.marked_seen.contains(&42),
                "UID 42 must not be marked seen before settled: {:?}",
                mock.marked_seen
            );
        }

        binding
            .adapter
            .send(&OutboundMessage {
                chat_id: "alice@example.test".to_owned(),
                text: "ok".to_owned(),
                reply_to: Some("9:42".to_owned()),
            })
            .await
            .expect("reply ok");

        assert_eq!(smtp.count(), 1);
        let raw_sent = String::from_utf8_lossy(&smtp.sent()[0].formatted()).into_owned();
        assert_eq!(header_line(&raw_sent, "subject"), "Subject: Re: Hello");
        assert_eq!(
            header_line(&raw_sent, "in-reply-to"),
            "In-Reply-To: <m@test.example>"
        );

        binding.adapter.settled("9:42", true).await;
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        loop {
            if state.lock().expect("mock lock").marked_seen.contains(&42) {
                break;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "UID 42 must be marked seen after settled(9:42, true)"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }

        binding.adapter.shutdown().await;
    }

    #[test]
    fn email_refuses_unsafe_opt_outs() {
        let home = tempfile::tempdir().expect("tempdir");
        let prof = profile(home.path());
        let empty_secrets = ProfileSecrets::load(&ProcessEnvSnapshot::default(), home.path(), None);

        // Disabled wins immediately.
        let disabled = json!({
            "platforms": {
                "email": {
                    "enabled": false,
                    "extra": { "imap_tls_verify": false }
                }
            }
        });
        assert!(
            build(&Boot {
                profile: &prof,
                config: &disabled,
                secrets: &empty_secrets,
            })
            .expect("disabled ok")
            .is_none()
        );

        // Config opt-outs are refused even before checking missing credentials.
        let config_cases: &[(&str, Value, &str)] = &[
            ("imap_tls_verify", json!(false), ERR_INSECURE_TLS),
            ("smtp_tls_verify", json!(false), ERR_INSECURE_TLS),
            ("imap_security", json!("plain"), ERR_INSECURE_TLS),
            ("smtp_security", json!("plain"), ERR_INSECURE_TLS),
            ("imap_security", json!("none"), ERR_INSECURE_TLS),
            ("smtp_security", json!("none"), ERR_INSECURE_TLS),
            (
                "require_authenticated_sender",
                json!(false),
                ERR_UNSAFE_AUTH,
            ),
        ];
        for (key, value, expected) in config_cases {
            let mut extra = serde_json::Map::new();
            extra.insert((*key).to_owned(), value.clone());
            let cfg = json!({
                "platforms": {
                    "email": {
                        "extra": extra
                    }
                }
            });
            let err = build(&Boot {
                profile: &prof,
                config: &cfg,
                secrets: &empty_secrets,
            })
            .err();
            assert_eq!(err, Some(*expected), "config {key}={value}");
        }

        // Scoped env opt-outs are refused even with no credentials set.
        let env_cases: &[(&str, &str, &str)] = &[
            ("EMAIL_IMAP_TLS_VERIFY", "false", ERR_INSECURE_TLS),
            ("EMAIL_SMTP_TLS_VERIFY", "false", ERR_INSECURE_TLS),
            ("EMAIL_IMAP_SECURITY", "plain", ERR_INSECURE_TLS),
            ("EMAIL_SMTP_SECURITY", "none", ERR_INSECURE_TLS),
            (
                "EMAIL_REQUIRE_AUTHENTICATED_SENDER",
                "false",
                ERR_UNSAFE_AUTH,
            ),
            ("EMAIL_TRUST_FROM_HEADER", "true", ERR_UNSAFE_AUTH),
        ];
        let empty_cfg = json!({});
        for (env_key, env_val, expected) in env_cases {
            let env = ProcessEnvSnapshot::from_vars([(*env_key, *env_val)]);
            let secrets = ProfileSecrets::load(&env, home.path(), None);
            let err = build(&Boot {
                profile: &prof,
                config: &empty_cfg,
                secrets: &secrets,
            })
            .err();
            assert_eq!(err, Some(*expected), "env {env_key}={env_val}");
        }

        // Password in config.yaml does not satisfy scoped EMAIL_PASSWORD.
        let password_in_cfg = json!({
            "platforms": {
                "email": {
                    "extra": {
                        "address": "bot@example.test",
                        "password": "must-not-be-read-from-config",
                        "imap_host": "imap.example.test",
                        "smtp_host": "smtp.example.test",
                        "authserv_id": "mx.receiver.test"
                    }
                }
            }
        });
        assert_eq!(
            build(&Boot {
                profile: &prof,
                config: &password_in_cfg,
                secrets: &empty_secrets,
            })
            .err(),
            Some(ERR_NOT_CONFIGURED)
        );
    }
}
