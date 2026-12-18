//! Adapter configuration.
//!
//! The bot token comes from the caller, normally the `TELEGRAM_BOT_TOKEN`
//! environment variable. It must never be hardcoded in source.

use hermes_gateway::AdapterError;
use std::time::Duration;

/// Default Bot API base URL.
pub const DEFAULT_BASE_URL: &str = "https://api.telegram.org";

/// Environment variable holding the bot token.
pub const TOKEN_ENV: &str = "TELEGRAM_BOT_TOKEN";

/// Platform id reported by this adapter.
pub const PLATFORM: &str = "telegram";

/// Construction-time configuration for [`TelegramAdapter`](crate::TelegramAdapter).
///
/// `Debug` is implemented by hand so the bot token, the webhook secret
/// and the webhook URL (which may carry a secret path) never reach a
/// log line.
#[derive(Clone)]
pub struct TelegramConfig {
    /// Bot token (`<bot_id>:<secret>` from BotFather). Never logged.
    pub token: String,
    /// Bot API base URL, without a trailing slash. Injectable so tests
    /// can point the adapter at a local stub server.
    pub base_url: String,
    /// Long-poll timeout (seconds) sent to `getUpdates`.
    pub poll_timeout_secs: u64,
    /// Total time one `send` may spend sleeping for 429 `retry_after`
    /// waits before giving up with a platform error.
    pub flood_budget: Duration,
    /// Cap on the number of 429 sleeps per `send`, guarding against a
    /// provider that answers `retry_after: 0` forever.
    pub max_flood_retries: u32,
    /// Expected webhook secret token. `None` (or empty) fails closed:
    /// every webhook request is rejected.
    pub webhook_secret: Option<String>,
    /// Public HTTPS URL Telegram should deliver updates to. `None`
    /// means long polling; `Some` selects webhook mode at `start`.
    pub webhook_url: Option<String>,
    /// Groups only answer messages that address the bot when `true`.
    pub require_mention: bool,
    /// Chats exempt from [`Self::require_mention`] (decimal chat ids).
    pub free_response_chats: Vec<String>,
}

impl std::fmt::Debug for TelegramConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let set = |present: bool| if present { "<set>" } else { "<unset>" };
        f.debug_struct("TelegramConfig")
            .field("token", &"<redacted>")
            .field("base_url", &self.base_url)
            .field("poll_timeout_secs", &self.poll_timeout_secs)
            .field("flood_budget", &self.flood_budget)
            .field("max_flood_retries", &self.max_flood_retries)
            .field("webhook_secret", &set(self.webhook_secret.is_some()))
            .field("webhook_url", &set(self.webhook_url.is_some()))
            .field("require_mention", &self.require_mention)
            .field("free_response_chats", &self.free_response_chats)
            .finish()
    }
}

impl TelegramConfig {
    /// Config for the live Bot API with default polling/flood settings.
    pub fn new(token: impl Into<String>) -> Self {
        Self {
            token: token.into(),
            base_url: DEFAULT_BASE_URL.to_owned(),
            poll_timeout_secs: 30,
            flood_budget: Duration::from_secs(60),
            max_flood_retries: 10,
            webhook_secret: None,
            webhook_url: None,
            require_mention: false,
            free_response_chats: Vec::new(),
        }
    }

    /// Config reading the token from `TELEGRAM_BOT_TOKEN`.
    ///
    /// # Errors
    /// Returns [`AdapterError::Unavailable`] when the variable is unset
    /// or empty.
    pub fn from_env() -> Result<Self, AdapterError> {
        match std::env::var(TOKEN_ENV) {
            Ok(token) if !token.trim().is_empty() => Ok(Self::new(token)),
            _ => Err(AdapterError::Unavailable(format!(
                "{TOKEN_ENV} is not set or is empty"
            ))),
        }
    }

    /// Builder-style override of the Bot API base URL (trailing slashes
    /// are trimmed).
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        let base_url = base_url.into();
        self.base_url = base_url.trim_end_matches('/').to_owned();
        self
    }

    /// Builder-style override of the expected webhook secret.
    pub fn with_webhook_secret(mut self, secret: impl Into<String>) -> Self {
        self.webhook_secret = Some(secret.into());
        self
    }

    /// Builder-style intake settings: the webhook URL (`None` keeps
    /// long polling), whether groups require a mention, and the chats
    /// exempt from that requirement.
    pub fn with_intake(mut self, url: Option<String>, mention: bool, free: Vec<String>) -> Self {
        self.webhook_url = url;
        self.require_mention = mention;
        self.free_response_chats = free;
        self
    }

    /// Builder-style override of the total 429 wait budget per send.
    pub fn with_flood_budget(mut self, budget: Duration) -> Self {
        self.flood_budget = budget;
        self
    }

    /// Builder-style override of the `getUpdates` long-poll timeout.
    pub fn with_poll_timeout_secs(mut self, secs: u64) -> Self {
        self.poll_timeout_secs = secs;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_defaults_to_live_api() {
        let cfg = TelegramConfig::new("dummy-token");
        assert_eq!(cfg.base_url, DEFAULT_BASE_URL);
        assert_eq!(cfg.poll_timeout_secs, 30);
        assert!(cfg.webhook_secret.is_none());
        assert!(cfg.webhook_url.is_none());
        assert!(!cfg.require_mention);
        assert!(cfg.free_response_chats.is_empty());
    }

    #[test]
    fn with_intake_sets_all_three_fields() {
        let cfg = TelegramConfig::new("t").with_intake(
            Some("https://hooks.example/t".to_owned()),
            true,
            vec!["-100".to_owned()],
        );
        assert_eq!(cfg.webhook_url.as_deref(), Some("https://hooks.example/t"));
        assert!(cfg.require_mention);
        assert_eq!(cfg.free_response_chats, ["-100"]);
    }

    #[test]
    fn debug_hides_token_secret_and_webhook_url() {
        let cfg = TelegramConfig::new("424242:very-secret-token")
            .with_webhook_secret("hook-secret-value")
            .with_intake(
                Some("https://hooks.example/path-secret".to_owned()),
                false,
                vec![],
            );
        let shown = format!("{cfg:?}");
        for hidden in [
            "very-secret-token",
            "424242",
            "hook-secret-value",
            "path-secret",
        ] {
            assert!(!shown.contains(hidden), "{shown}");
        }
    }

    #[test]
    fn base_url_trailing_slashes_trimmed() {
        let cfg = TelegramConfig::new("t").with_base_url("http://stub.invalid///");
        assert_eq!(cfg.base_url, "http://stub.invalid");
    }

    #[test]
    fn from_env_missing_token_is_unavailable() {
        // Only this test touches TOKEN_ENV, so removing it is race-free
        // within this test binary. Edition 2024 makes env mutation
        // unsafe because other threads might read the environment.
        unsafe {
            std::env::remove_var(TOKEN_ENV);
        }
        let err = TelegramConfig::from_env().expect_err("missing token must error");
        assert!(matches!(err, AdapterError::Unavailable(_)));
    }
}
