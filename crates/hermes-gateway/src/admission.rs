//! Admission ladder: who may talk to the bot, pure and deny-by-default.
//!
//! Distils the Python `_principal_authorized` ladder
//! (`gateway/authz_mixin.py`) to the allowlist core this crate owns:
//! chat-scoped grants first, then per-platform allow-all, then user
//! allowlists (platform union global, `*` wildcard), then the global
//! allow-all switch, else deny. Python-only rungs — pairing store,
//! adapter-verified roles, bot loop guard, own-policy delegation — are
//! seams for later packages and are not claimed here (see crate docs).

use std::collections::HashSet;

/// Per-platform admission knobs.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PlatformAdmission {
    /// User ids admitted on this platform (`"*"` admits any sender).
    pub allowed_users: HashSet<String>,
    /// Chat ids admitted on this platform regardless of sender (the
    /// Python group-chat allowlist grant).
    pub allowed_chats: HashSet<String>,
    /// Admit every sender on this platform.
    pub allow_all_users: bool,
}

impl PlatformAdmission {
    /// Admit everyone on this platform.
    pub fn allow_all() -> Self {
        Self {
            allow_all_users: true,
            ..Self::default()
        }
    }

    /// Admit exactly these user ids on this platform.
    pub fn allow_users(users: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self {
            allowed_users: users.into_iter().map(Into::into).collect(),
            ..Self::default()
        }
    }

    /// Admit exactly these chat ids on this platform (any sender).
    pub fn allow_chats(chats: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self {
            allowed_chats: chats.into_iter().map(Into::into).collect(),
            ..Self::default()
        }
    }
}

/// Whole-gateway admission configuration. [`Default`] denies everyone.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AdmissionConfig {
    /// User ids admitted on every platform (`"*"` admits any sender).
    pub global_allowed_users: HashSet<String>,
    /// Admit every sender on every platform (explicit operator opt-in).
    pub allow_all_users: bool,
    /// Per-platform overrides; platforms absent here have no grants.
    pub platforms: std::collections::HashMap<String, PlatformAdmission>,
}

impl AdmissionConfig {
    /// Deny everybody (the default posture).
    pub fn deny_all() -> Self {
        Self::default()
    }

    /// Admit everybody (explicit operator opt-in).
    pub fn allow_all() -> Self {
        Self {
            allow_all_users: true,
            ..Self::default()
        }
    }

    /// Attach (or replace) the admission knobs for one platform.
    pub fn with_platform(
        mut self,
        platform: impl Into<String>,
        admission: PlatformAdmission,
    ) -> Self {
        self.platforms.insert(platform.into(), admission);
        self
    }

    /// Add one globally admitted user id.
    pub fn with_global_user(mut self, user_id: impl Into<String>) -> Self {
        self.global_allowed_users.insert(user_id.into());
        self
    }
}

/// Why a sender was turned away.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DenyReason {
    /// The message carried no sender id and no chat grant admitted it.
    MissingUserId,
    /// The sender is on no allowlist and no allow-all switch is set.
    NotAllowlisted,
}

impl std::fmt::Display for DenyReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::MissingUserId => f.write_str("missing user id"),
            Self::NotAllowlisted => f.write_str("user not allowlisted"),
        }
    }
}

/// Verdict of [`admit`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdmissionDecision {
    /// The message may proceed.
    Admitted,
    /// The message is dropped; the payload says why.
    Denied(DenyReason),
}

/// Parse a comma/whitespace separated id list (Python `_coerce_allow_set`
/// shape) into a set, dropping empty entries.
pub fn parse_allowlist(raw: &str) -> HashSet<String> {
    raw.split(|c: char| c == ',' || c.is_whitespace())
        .filter(|part| !part.is_empty())
        .map(str::to_owned)
        .collect()
}

fn admits_id(ids: &HashSet<String>, id: &str) -> bool {
    ids.contains(id) || ids.contains("*")
}

/// Pure admission check. Ladder order (first match wins):
///
/// 1. chat grant — `chat_id` on the platform's chat allowlist admits any
///    sender, including a missing user id (Python
///    `_chat_scoped_grant` runs before the user-id check);
/// 2. empty `user_id` — denied (`MissingUserId`);
/// 3. platform `allow_all_users`;
/// 4. user wildcard/list membership in the platform or global user set;
/// 5. global `allow_all_users`;
/// 6. deny (`NotAllowlisted`).
pub fn admit(
    config: &AdmissionConfig,
    platform: &str,
    user_id: &str,
    chat_id: &str,
) -> AdmissionDecision {
    let platform_admission = config.platforms.get(platform);

    if let Some(adm) = platform_admission
        && !chat_id.is_empty()
        && admits_id(&adm.allowed_chats, chat_id)
    {
        return AdmissionDecision::Admitted;
    }

    if user_id.is_empty() {
        return AdmissionDecision::Denied(DenyReason::MissingUserId);
    }

    if let Some(adm) = platform_admission {
        if adm.allow_all_users {
            return AdmissionDecision::Admitted;
        }
        if admits_id(&adm.allowed_users, user_id) {
            return AdmissionDecision::Admitted;
        }
    }

    if admits_id(&config.global_allowed_users, user_id) {
        return AdmissionDecision::Admitted;
    }

    if config.allow_all_users {
        return AdmissionDecision::Admitted;
    }

    AdmissionDecision::Denied(DenyReason::NotAllowlisted)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn telegram_users() -> AdmissionConfig {
        AdmissionConfig::deny_all()
            .with_platform("telegram", PlatformAdmission::allow_users(["alice", "bob"]))
    }

    #[test]
    fn deny_by_default_config_denies_everyone() {
        assert_eq!(
            admit(&AdmissionConfig::deny_all(), "telegram", "alice", "c1"),
            AdmissionDecision::Denied(DenyReason::NotAllowlisted)
        );
        assert_eq!(
            admit(&AdmissionConfig::default(), "telegram", "alice", "c1"),
            AdmissionDecision::Denied(DenyReason::NotAllowlisted)
        );
    }

    #[test]
    fn platform_user_allowlist_admits_listed_user_only_on_that_platform() {
        let config = telegram_users();
        assert_eq!(
            admit(&config, "telegram", "alice", "c1"),
            AdmissionDecision::Admitted
        );
        assert_eq!(
            admit(&config, "telegram", "mallory", "c1"),
            AdmissionDecision::Denied(DenyReason::NotAllowlisted)
        );
        // The grant is platform-scoped: alice is unknown to discord.
        assert_eq!(
            admit(&config, "discord", "alice", "c1"),
            AdmissionDecision::Denied(DenyReason::NotAllowlisted)
        );
    }

    #[test]
    fn global_allowlist_admits_on_any_platform() {
        let config = AdmissionConfig::deny_all().with_global_user("carol");
        assert_eq!(
            admit(&config, "discord", "carol", "c1"),
            AdmissionDecision::Admitted
        );
        assert_eq!(
            admit(&config, "discord", "dave", "c1"),
            AdmissionDecision::Denied(DenyReason::NotAllowlisted)
        );
    }

    #[test]
    fn chat_grant_admits_any_sender_including_missing_user() {
        let config = AdmissionConfig::deny_all()
            .with_platform("telegram", PlatformAdmission::allow_chats(["group-1"]));
        assert_eq!(
            admit(&config, "telegram", "mallory", "group-1"),
            AdmissionDecision::Admitted
        );
        assert_eq!(
            admit(&config, "telegram", "", "group-1"),
            AdmissionDecision::Admitted
        );
        assert_eq!(
            admit(&config, "telegram", "mallory", "dm-2"),
            AdmissionDecision::Denied(DenyReason::NotAllowlisted)
        );
    }

    #[test]
    fn empty_user_id_is_denied_without_chat_grant() {
        let config = AdmissionConfig::allow_all();
        // Even allow-all requires a sender id (Python returns False on
        // a missing user before the allow-all checks below it — the
        // chat grant above is the only exception).
        assert_eq!(
            admit(&config, "telegram", "", "c1"),
            AdmissionDecision::Denied(DenyReason::MissingUserId)
        );
    }

    #[test]
    fn wildcard_and_allow_all_switches_admit() {
        let wildcard = AdmissionConfig::deny_all()
            .with_platform("telegram", PlatformAdmission::allow_users(["*"]));
        assert_eq!(
            admit(&wildcard, "telegram", "anyone", "c1"),
            AdmissionDecision::Admitted
        );

        let platform_open =
            AdmissionConfig::deny_all().with_platform("telegram", PlatformAdmission::allow_all());
        assert_eq!(
            admit(&platform_open, "telegram", "anyone", "c1"),
            AdmissionDecision::Admitted
        );
        assert_eq!(
            admit(&platform_open, "discord", "anyone", "c1"),
            AdmissionDecision::Denied(DenyReason::NotAllowlisted)
        );

        assert_eq!(
            admit(&AdmissionConfig::allow_all(), "discord", "anyone", "c1"),
            AdmissionDecision::Admitted
        );
    }

    #[test]
    fn parse_allowlist_splits_commas_and_whitespace() {
        let parsed = parse_allowlist("alice, bob\ncarol,,  dave ");
        assert_eq!(parsed.len(), 4);
        assert!(parsed.contains("alice"));
        assert!(parsed.contains("dave"));
        assert!(parse_allowlist("").is_empty());
        assert!(parse_allowlist(" , ").is_empty());
    }
}
