//! Adapter configuration, from explicit values or the environment.
//!
//! Homeserver URL comes from `MATRIX_HOMESERVER_URL` (falling back to the
//! Python adapter's `MATRIX_HOMESERVER`), with a documented dummy sentinel
//! when neither is set so offline construction never touches the network.
//! No port is ever configured here (hard constraint 2): this crate opens
//! no listener.

use std::collections::HashSet;

/// Hard ceiling for one Matrix event body, in UTF-8 bytes (Python:
/// `MATRIX_MAX_MESSAGE_LENGTH_CEILING`).
pub const MAX_MESSAGE_LENGTH_CEILING: usize = 15_000;
/// Default outbound chunk cap in UTF-8 bytes (Python default = ceiling).
pub const DEFAULT_MAX_MESSAGE_LENGTH: usize = MAX_MESSAGE_LENGTH_CEILING;
/// Floor for the configured cap (Python clamps into `[500, ceiling]`).
pub const MIN_MAX_MESSAGE_LENGTH: usize = 500;

/// Sentinel homeserver used when no env var is set. It is not routable;
/// it exists so offline tests and seam fakes can construct a config
/// without pretending to reach a real homeserver.
pub const DUMMY_HOMESERVER_URL: &str = "https://matrix.example.invalid";

/// Configuration problems detected before any network use.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum MatrixConfigError {
    /// Homeserver URL is not an http/https URL with a host.
    #[error("invalid homeserver URL {0:?}: expected http(s)://<host>")]
    InvalidHomeserver(String),
}

/// Resolve the max outbound message length (UTF-8 bytes) from a raw
/// configured value, mirroring Python `_resolve_max_message_length`:
/// unset/invalid/non-positive → default; otherwise clamp to
/// `[500, 15000]`.
pub fn resolve_max_message_length(raw: Option<i64>) -> usize {
    match raw {
        Some(value) if value > 0 => {
            (value as usize).clamp(MIN_MAX_MESSAGE_LENGTH, MAX_MESSAGE_LENGTH_CEILING)
        }
        _ => DEFAULT_MAX_MESSAGE_LENGTH,
    }
}

/// Adapter configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct MatrixConfig {
    /// Homeserver base URL, trailing slash stripped.
    pub homeserver_url: String,
    /// The bot's own Matrix user id, when known. Used for the self-sender
    /// drop; the live client always knows it after session restore.
    pub own_user_id: Option<String>,
    /// Explicitly allow group rooms (>2 joined members). Default `false`:
    /// DM-only (see [`crate::dm`]).
    pub allow_group_rooms: bool,
    /// Specific group room ids explicitly allowed even when
    /// `allow_group_rooms` is false.
    pub allowed_rooms: HashSet<String>,
    /// Outbound chunk cap in UTF-8 bytes, resolved via
    /// [`resolve_max_message_length`].
    pub max_message_length: usize,
    /// Process `m.notice` events as inbound text (Python default: skip).
    pub process_notices: bool,
}

impl MatrixConfig {
    /// Build a config for `homeserver_url` with DM-only defaults.
    pub fn new(homeserver_url: &str) -> Result<Self, MatrixConfigError> {
        Ok(Self {
            homeserver_url: validate_homeserver_url(homeserver_url)?,
            own_user_id: None,
            allow_group_rooms: false,
            allowed_rooms: HashSet::new(),
            max_message_length: DEFAULT_MAX_MESSAGE_LENGTH,
            process_notices: false,
        })
    }

    /// Build from the environment:
    /// `MATRIX_HOMESERVER_URL` (else `MATRIX_HOMESERVER`, else the dummy
    /// sentinel), `MATRIX_USER_ID` (own id), `MATRIX_ALLOW_GROUP_ROOMS`,
    /// `MATRIX_ALLOWED_ROOMS` (CSV), `MATRIX_MAX_MESSAGE_LENGTH`,
    /// `MATRIX_PROCESS_NOTICES`.
    pub fn from_env() -> Result<Self, MatrixConfigError> {
        let homeserver = std::env::var("MATRIX_HOMESERVER_URL")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .or_else(|| {
                std::env::var("MATRIX_HOMESERVER")
                    .ok()
                    .filter(|v| !v.trim().is_empty())
            })
            .unwrap_or_else(|| DUMMY_HOMESERVER_URL.to_owned());
        let mut cfg = Self::new(&homeserver)?;
        cfg.own_user_id = std::env::var("MATRIX_USER_ID")
            .ok()
            .map(|v| v.trim().to_owned())
            .filter(|v| !v.is_empty());
        cfg.allow_group_rooms = env_truthy("MATRIX_ALLOW_GROUP_ROOMS");
        cfg.process_notices = env_truthy("MATRIX_PROCESS_NOTICES");
        cfg.allowed_rooms = csv_set(env_nonempty("MATRIX_ALLOWED_ROOMS"));
        cfg.max_message_length = resolve_max_message_length(
            env_nonempty("MATRIX_MAX_MESSAGE_LENGTH").and_then(|v| v.parse::<i64>().ok()),
        );
        Ok(cfg)
    }
}

/// Validate an http/https homeserver URL and return it without a trailing
/// slash. Hand-rolled on purpose: the accepted shape is exactly
/// `<scheme>://<host>[:port][/path]` with no whitespace or credentials.
pub fn validate_homeserver_url(url: &str) -> Result<String, MatrixConfigError> {
    let err = || MatrixConfigError::InvalidHomeserver(url.to_owned());
    // Reject whitespace/control anywhere in the raw value (including a
    // trailing newline) rather than silently trimming it: a homeserver
    // URL ends up in logs and requests, where invisible characters hide
    // mistakes.
    if url.is_empty() || url.chars().any(|c| c.is_whitespace() || c.is_control()) {
        return Err(err());
    }
    let trimmed = url.trim();
    let rest = trimmed
        .strip_prefix("https://")
        .or_else(|| trimmed.strip_prefix("http://"))
        .ok_or_else(err)?;
    let host = rest.split('/').next().unwrap_or("");
    // Credentials in the authority would leak into logs/errors; reject.
    if host.is_empty() || host.contains('@') {
        return Err(err());
    }
    Ok(trimmed.trim_end_matches('/').to_owned())
}

fn env_nonempty(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.trim().is_empty())
}

fn env_truthy(name: &str) -> bool {
    matches!(
        std::env::var(name).map(|v| v.trim().to_ascii_lowercase()),
        Ok(v) if matches!(v.as_str(), "true" | "1" | "yes" | "on")
    )
}

fn csv_set(raw: Option<String>) -> HashSet<String> {
    raw.map(|v| {
        v.split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .collect()
    })
    .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    // Env-mutating tests must not race each other.
    static ENV_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn max_length_resolution_matches_python_clamp() {
        assert_eq!(resolve_max_message_length(None), 15_000);
        assert_eq!(resolve_max_message_length(Some(0)), 15_000);
        assert_eq!(resolve_max_message_length(Some(-5)), 15_000);
        assert_eq!(resolve_max_message_length(Some(1)), 500);
        assert_eq!(resolve_max_message_length(Some(499)), 500);
        assert_eq!(resolve_max_message_length(Some(500)), 500);
        assert_eq!(resolve_max_message_length(Some(4000)), 4000);
        assert_eq!(resolve_max_message_length(Some(15_000)), 15_000);
        assert_eq!(resolve_max_message_length(Some(10_000_000)), 15_000);
    }

    #[test]
    fn homeserver_validation() {
        assert_eq!(
            validate_homeserver_url("https://example.org/").unwrap(),
            "https://example.org"
        );
        assert_eq!(
            validate_homeserver_url("http://localhost:8448").unwrap(),
            "http://localhost:8448"
        );
        for bad in [
            "",
            "example.org",
            "ftp://example.org",
            "https://",
            "https://user:pass@example.org",
            "https://exa mple.org",
            "https://example.org\n",
        ] {
            assert!(validate_homeserver_url(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn config_defaults_are_dm_only() {
        let cfg = MatrixConfig::new("https://hs.example").unwrap();
        assert!(!cfg.allow_group_rooms);
        assert!(cfg.allowed_rooms.is_empty());
        assert!(!cfg.process_notices);
        assert_eq!(cfg.max_message_length, 15_000);
        assert_eq!(cfg.own_user_id, None);
    }

    #[test]
    fn from_env_reads_matrix_vars() {
        let _guard = ENV_LOCK.lock().expect("env lock");
        // Save/restore so the test models are deterministic regardless of
        // the ambient environment.
        let keys = [
            "MATRIX_HOMESERVER_URL",
            "MATRIX_HOMESERVER",
            "MATRIX_USER_ID",
            "MATRIX_ALLOW_GROUP_ROOMS",
            "MATRIX_ALLOWED_ROOMS",
            "MATRIX_MAX_MESSAGE_LENGTH",
            "MATRIX_PROCESS_NOTICES",
        ];
        let saved: Vec<(String, Option<String>)> = keys
            .iter()
            .map(|k| ((*k).to_owned(), std::env::var(k).ok()))
            .collect();
        // SAFETY: ENV_LOCK serializes env-mutating tests, and no other
        // code in this test process reads these variables concurrently.
        let set_var = |k: &str, v: &str| unsafe { std::env::set_var(k, v) };
        let remove_var = |k: &str| unsafe { std::env::remove_var(k) };
        for (k, _) in &saved {
            remove_var(k);
        }

        // No vars: dummy sentinel, DM-only.
        let cfg = MatrixConfig::from_env().unwrap();
        assert_eq!(cfg.homeserver_url, DUMMY_HOMESERVER_URL);
        assert!(!cfg.allow_group_rooms);

        set_var("MATRIX_HOMESERVER_URL", "https://hs.test:8448/");
        set_var("MATRIX_USER_ID", "@bot:hs.test");
        set_var("MATRIX_ALLOW_GROUP_ROOMS", "true");
        set_var("MATRIX_ALLOWED_ROOMS", "!a:hs.test, !b:hs.test ,");
        set_var("MATRIX_MAX_MESSAGE_LENGTH", "999999");
        set_var("MATRIX_PROCESS_NOTICES", "1");
        let cfg = MatrixConfig::from_env().unwrap();
        assert_eq!(cfg.homeserver_url, "https://hs.test:8448");
        assert_eq!(cfg.own_user_id.as_deref(), Some("@bot:hs.test"));
        assert!(cfg.allow_group_rooms);
        assert!(cfg.process_notices);
        assert_eq!(cfg.allowed_rooms.len(), 2);
        assert!(cfg.allowed_rooms.contains("!a:hs.test"));
        assert_eq!(cfg.max_message_length, 15_000);

        // MATRIX_HOMESERVER fallback + untruthy spellings.
        remove_var("MATRIX_HOMESERVER_URL");
        set_var("MATRIX_HOMESERVER", "https://fallback.test");
        set_var("MATRIX_ALLOW_GROUP_ROOMS", "false");
        let cfg = MatrixConfig::from_env().unwrap();
        assert_eq!(cfg.homeserver_url, "https://fallback.test");
        assert!(!cfg.allow_group_rooms);

        for (k, v) in saved {
            match v {
                Some(v) => set_var(&k, &v),
                None => remove_var(&k),
            }
        }
    }
}
