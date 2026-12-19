//! Chat admission: who may talk to the bot, and what an unknown sender
//! is told.
//!
//! [`check`] is the single gate every inbound [`Event`] passes before the
//! core resolves a session, stores a message body, invokes a tool or
//! downloads an attachment — it returns first, so a denied event
//! structurally cannot reach any of those. It runs on every event,
//! including slash commands, callbacks and queued replays.
//!
//! The order is fixed and fail-closed:
//!
//! 1. **Structural rejections, before any grant is read**: an event whose
//!    platform is not the policy's, whose chat is empty or disagrees
//!    between the message and its route, with no sender, from a bot, or
//!    in a group without being addressed to the bot is [`Verdict::Ignore`].
//!    A grant can never rescue one of these.
//! 2. **Grants.** A DM is judged on the platform's user lists only; the
//!    group user list and the allowed-chat list are never copied into a DM
//!    check. A group is judged on the union of the group users and the
//!    platform users plus its chat grant. The global allow-all switch
//!    applies only when no applicable list exists; a platform allow-all is
//!    explicit and always admits. A sender holding a pairing grant is
//!    admitted too.
//! 3. **A denied group sender** gets silence. **A denied DM sender** gets
//!    the policy's [`DmRule`]: a pairing offer, silence, or a once-a-day
//!    decline. A callback is never answered — it cannot pair or decline.
//!
//! Any failure to read a grant or the pairing store is an `Err`. An
//! unreadable policy is never turned into pairing or allow-all.
//!
//! This module never opens `state.db`; its only storage is the pairing
//! store under `<home>/platforms/pairing/`, reached through the locked
//! synchronous functions of [`pairing`] on the blocking pool.

use std::borrow::Cow;
use std::collections::HashSet;
use std::path::PathBuf;

use hermes_agent::turn_factory::ProfileSecrets;
use hermes_gateway::admission::{AdmissionConfig, AdmissionDecision, admit, parse_allowlist};
use hermes_gateway::{Event, Kind};
use serde_json::Value;

use crate::cron_ticker::ProfileInfo;
use crate::dashboard_api_messaging::pairing::{self, Offer};
use crate::platforms::Binding;

/// What an unknown direct-message sender gets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DmRule {
    /// Offer a one-time pairing code.
    Pair,
    /// Say nothing.
    Ignore,
    /// Send one refusal per [`pairing::DECLINE_SECONDS`].
    Decline,
}

/// Which outbound messages quote the inbound message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplyMode {
    /// Only the first part of a reply quotes.
    First,
    /// Every part quotes.
    All,
    /// Nothing quotes.
    Off,
}

/// Everything [`check`] needs to judge one platform binding.
#[derive(Debug, Clone)]
pub struct Policy {
    /// Platform, global and per-chat grants.
    pub grants: AdmissionConfig,
    /// Users admitted in groups only (never in a DM).
    pub group_users: HashSet<String>,
    /// Resolved answer to an unauthorized DM (see [`resolve_dm_rule`]).
    pub dm: DmRule,
    /// Profile name, used in the approve command of a pairing offer.
    pub profile: String,
    /// Canonical profile home holding the pairing store.
    pub home: PathBuf,
    /// Platform id this policy governs.
    pub platform: String,
    /// Operator or locale decline text; `None` or blank uses the built-in.
    pub decline_message: Option<String>,
}

impl Policy {
    /// The policy of one `binding` of `profile`, under the credentials and
    /// the configuration the profile has now.
    ///
    /// Everything starts denied. The binding adds its own grants, and the
    /// profile's `GATEWAY_ALLOWED_USERS` and `GATEWAY_ALLOW_ALL_USERS` the
    /// ones for every platform. A decline message that is missing, blank or
    /// no text is left to the built-in one.
    pub fn of(
        binding: &Binding,
        profile: &ProfileInfo,
        secrets: &ProfileSecrets,
        config: &Value,
    ) -> Self {
        let platform = binding.adapter.platform();
        let mut grants =
            AdmissionConfig::deny_all().with_platform(platform, binding.admission.clone());
        grants.global_allowed_users = secrets
            .get(GLOBAL_USERS_KEY)
            .map(parse_allowlist)
            .unwrap_or_default();
        grants.allow_all_users = secrets.get(ALLOW_ALL_KEY).is_some_and(|raw| {
            let raw = raw.trim().to_lowercase();
            matches!(raw.as_str(), "1" | "true" | "yes" | "on")
        });
        let message = config.get(DECLINE_MESSAGE_KEY).and_then(Value::as_str);
        Self {
            grants,
            group_users: binding.group_users.clone(),
            dm: binding.dm,
            profile: profile.name.clone(),
            home: profile.home.clone(),
            platform: platform.to_owned(),
            decline_message: message
                .map(str::trim)
                .filter(|message| !message.is_empty())
                .map(str::to_owned),
        }
    }
}

/// What the caller does with an event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verdict {
    /// Admitted: continue to session resolution.
    Allow,
    /// Denied silently: send nothing, store nothing. This is also the
    /// answer when a pairing offer or decline is rate-limited — there is
    /// no empty `Notice`.
    Ignore,
    /// Denied, with this text to send back to the sender.
    Notice(String),
}

/// Users admitted on every platform.
const GLOBAL_USERS_KEY: &str = "GATEWAY_ALLOWED_USERS";
/// Admit everybody; loses against any allowlist.
const ALLOW_ALL_KEY: &str = "GATEWAY_ALLOW_ALL_USERS";
/// The configuration key of [`Policy::decline_message`].
const DECLINE_MESSAGE_KEY: &str = "unauthorized_dm_decline_message";

/// Validity shown in a pairing offer; equals [`pairing::CODE_TTL_SECONDS`].
const PAIRING_VALIDITY: &str = "1 hour";
const _: () = assert!(pairing::CODE_TTL_SECONDS == 3600);

/// Installed binary named in the approve command.
const BINARY: &str = "hermes-agent";

/// Reply when the platform is full or locked out of new pairing codes.
const LIMITED_REPLY: &str =
    "Too many pairing requests right now. Wait a few minutes, then send your message again.";

/// Built-in decline text, used when the policy carries no message.
const DEFAULT_DECLINE_REPLY: &str =
    "Sorry, this assistant is private and you are not authorized to use it.";

/// Fixed policy-defect errors; they never carry configuration values.
const ERR_PLATFORM: &str = "chat access: policy has no platform";
const ERR_PROFILE: &str = "chat access: policy profile name is invalid";
const ERR_BEHAVIOR: &str = "chat access: unrecognised unauthorized-DM behavior";
const ERR_TASK: &str = "chat access: pairing task failed";

/// Resolve the DM rule from configuration, first match wins: the
/// per-platform choice, then a global `decline` or `ignore`, then
/// `dm_policy` (`pairing`, `allowlist`, `disabled`); with none of those
/// set, any allowlist (`has_allowlist`) suppresses pairing and no
/// allowlist means pair. An unrecognised value is an error, never a
/// default.
pub fn resolve_dm_rule(
    platform_choice: Option<&str>,
    global_choice: Option<&str>,
    dm_policy: Option<&str>,
    has_allowlist: bool,
) -> Result<DmRule, String> {
    fn norm(v: Option<&str>) -> Option<String> {
        v.map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| !s.is_empty())
    }
    if let Some(choice) = norm(platform_choice) {
        return match choice.as_str() {
            "pair" | "pairing" => Ok(DmRule::Pair),
            "ignore" => Ok(DmRule::Ignore),
            "decline" => Ok(DmRule::Decline),
            _ => Err(ERR_BEHAVIOR.to_owned()),
        };
    }
    if let Some(choice) = norm(global_choice) {
        match choice.as_str() {
            "decline" => return Ok(DmRule::Decline),
            "ignore" => return Ok(DmRule::Ignore),
            "pair" | "pairing" => {}
            _ => return Err(ERR_BEHAVIOR.to_owned()),
        }
    }
    if let Some(mode) = norm(dm_policy) {
        return match mode.as_str() {
            "pairing" => Ok(DmRule::Pair),
            "allowlist" | "disabled" => Ok(DmRule::Ignore),
            _ => Err(ERR_BEHAVIOR.to_owned()),
        };
    }
    Ok(if has_allowlist {
        DmRule::Ignore
    } else {
        DmRule::Pair
    })
}

/// Judge one inbound event at time `now` (Unix seconds).
pub async fn check(policy: &Policy, e: &Event, now: u64) -> Result<Verdict, String> {
    if policy.platform.is_empty() {
        return Err(ERR_PLATFORM.to_owned());
    }
    let profile =
        hermes_home::validate_profile_name(&policy.profile).map_err(|_| ERR_PROFILE.to_owned())?;

    let is_dm = e.route.kind == Kind::Dm;
    let msg = &e.msg;

    // Structural rejections: nothing below may rescue these.
    if msg.platform != policy.platform
        || msg.chat_id.is_empty()
        || e.route.chat != msg.chat_id
        || msg.user_id.is_empty()
        || e.bot
        || (!is_dm && !e.addressed)
    {
        return Ok(Verdict::Ignore);
    }

    if grants_admit(policy, e, is_dm) {
        return Ok(Verdict::Allow);
    }

    // A pairing grant admits in any chat.
    let paired = {
        let home = policy.home.clone();
        let platform = policy.platform.clone();
        let user = msg.user_id.clone();
        blocking(move || pairing::allowed(&home, &platform, &user)).await?
    };
    if paired {
        return Ok(Verdict::Allow);
    }

    // Denied. Unknown groups and callbacks are never answered.
    if !is_dm || e.callback.is_some() {
        return Ok(Verdict::Ignore);
    }
    match policy.dm {
        DmRule::Ignore => Ok(Verdict::Ignore),
        DmRule::Decline => {
            let home = policy.home.clone();
            let platform = policy.platform.clone();
            let user = msg.user_id.clone();
            let send = blocking(move || pairing::decline(&home, &platform, &user, now)).await?;
            Ok(if send {
                Verdict::Notice(decline_text(policy))
            } else {
                Verdict::Ignore
            })
        }
        DmRule::Pair => {
            let home = policy.home.clone();
            let platform = policy.platform.clone();
            let user = msg.user_id.clone();
            let offer = blocking(move || pairing::issue(&home, &platform, &user, now)).await?;
            Ok(match offer {
                Offer::Code(code) => Verdict::Notice(pairing_reply(
                    &policy.platform,
                    profile.as_str(),
                    profile.is_default(),
                    &code,
                )),
                Offer::Limited => Verdict::Notice(LIMITED_REPLY.to_owned()),
                Offer::Silent => Verdict::Ignore,
            })
        }
    }
}

/// Whether the configured grants (not the pairing store) admit the event.
/// The event has already passed the structural checks.
fn grants_admit(policy: &Policy, e: &Event, is_dm: bool) -> bool {
    let platform = policy.platform.as_str();
    let platform_grant = policy.grants.platforms.get(platform);
    let platform_users = platform_grant.is_some_and(|p| !p.allowed_users.is_empty());
    let platform_chats = platform_grant.is_some_and(|p| !p.allowed_chats.is_empty());

    let mut lists = platform_users || !policy.grants.global_allowed_users.is_empty();
    if !is_dm {
        lists = lists || platform_chats || !policy.group_users.is_empty();
    }
    let drop_global_allow_all = policy.grants.allow_all_users && lists;
    let merge_group_users = !is_dm && !policy.group_users.is_empty();

    let config: Cow<'_, AdmissionConfig> = if drop_global_allow_all || merge_group_users {
        let mut cfg = policy.grants.clone();
        if drop_global_allow_all {
            cfg.allow_all_users = false;
        }
        if merge_group_users {
            cfg.platforms
                .entry(platform.to_owned())
                .or_default()
                .allowed_users
                .extend(policy.group_users.iter().cloned());
        }
        Cow::Owned(cfg)
    } else {
        Cow::Borrowed(&policy.grants)
    };

    // A DM carries no chat grant: an empty chat id skips that rung.
    let chat = if is_dm { "" } else { e.msg.chat_id.as_str() };
    admit(&config, platform, &e.msg.user_id, chat) == AdmissionDecision::Admitted
}

fn decline_text(policy: &Policy) -> String {
    match policy.decline_message.as_deref().map(str::trim) {
        Some(text) if !text.is_empty() => text.to_owned(),
        _ => DEFAULT_DECLINE_REPLY.to_owned(),
    }
}

/// Pairing offer text: the code, its validity and the exact command the
/// owner runs. The default profile needs no `-p`.
fn pairing_reply(platform: &str, profile: &str, default_profile: bool, code: &str) -> String {
    let flag = if default_profile {
        String::new()
    } else {
        format!(" -p {profile}")
    };
    format!(
        "Hi~ I don't recognize you yet!\n\n\
         Here's your pairing code: `{code}`\n\n\
         This code is valid for {PAIRING_VALIDITY}. Ask the bot owner to run:\n\
         `{BINARY}{flag} pairing approve {platform} {code}`"
    )
}

/// Run a locked synchronous pairing-store call on the blocking pool.
async fn blocking<T: Send + 'static>(
    f: impl FnOnce() -> Result<T, String> + Send + 'static,
) -> Result<T, String> {
    tokio::task::spawn_blocking(f)
        .await
        .map_err(|_| ERR_TASK.to_owned())?
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::path::Path;

    use hermes_gateway::adapter::InboundMessage;
    use hermes_gateway::admission::{AdmissionConfig, PlatformAdmission};
    use hermes_gateway::{Event, Kind, Route};

    use super::*;
    use crate::dashboard_api_messaging::pairing;

    const P: &str = "telegram";
    const NOW: u64 = 1_000_000;

    fn event(platform: &str, chat: &str, user: &str, kind: Kind) -> Event {
        Event {
            msg: InboundMessage {
                platform: platform.to_owned(),
                chat_id: chat.to_owned(),
                user_id: user.to_owned(),
                text: "hi".to_owned(),
                message_id: None,
                timestamp: 1.0,
            },
            route: Route {
                chat: chat.to_owned(),
                kind,
                thread: None,
                scope: None,
            },
            event_id: "e1".to_owned(),
            files: Vec::new(),
            addressed: true,
            callback: None,
            bot: false,
        }
    }

    fn dm(user: &str) -> Event {
        event(P, user, user, Kind::Dm)
    }

    fn group(chat: &str, user: &str) -> Event {
        event(P, chat, user, Kind::Group)
    }

    fn policy(home: &Path, grants: AdmissionConfig, dm: DmRule) -> Policy {
        Policy {
            grants,
            group_users: HashSet::new(),
            dm,
            profile: "default".to_owned(),
            home: home.to_path_buf(),
            platform: P.to_owned(),
            decline_message: None,
        }
    }

    #[tokio::test]
    async fn access_policy_of_a_binding() {
        struct Bot;
        #[async_trait::async_trait]
        impl hermes_gateway::PlatformAdapter for Bot {
            fn platform(&self) -> &str {
                P
            }
            async fn send(
                &self,
                _: &hermes_gateway::OutboundMessage,
            ) -> Result<String, hermes_gateway::AdapterError> {
                Err(hermes_gateway::AdapterError::unsupported(P, "send"))
            }
            async fn next_inbound(&self) -> Option<InboundMessage> {
                None
            }
        }
        let home = tempfile::tempdir().unwrap();
        let profile = ProfileInfo {
            name: "work".to_owned(),
            home: home.path().to_path_buf(),
            root: home.path().to_path_buf(),
            python_root: None,
        };
        let binding = |admission| Binding {
            adapter: std::sync::Arc::new(Bot),
            account: "main".to_owned(),
            webhook: None,
            admission,
            home: None,
            require_mention: false,
            group_users: HashSet::from(["3".to_owned()]),
            dm: DmRule::Decline,
            reply: ReplyMode::Off,
        };
        let env = hermes_agent::turn_factory::ProcessEnvSnapshot::default();
        let secrets = |dotenv: &str| {
            std::fs::write(home.path().join(".env"), dotenv).unwrap();
            ProfileSecrets::load(&env, home.path(), None)
        };
        let none = secrets("");
        let of = |binding: &Binding, secrets: &ProfileSecrets, config: &str| {
            let config = hermes_yaml::parse_yaml_to_value(config).unwrap();
            Policy::of(binding, &profile, secrets, &config)
        };

        // Nothing granted admits nobody, and the profile's words are used.
        let closed = binding(PlatformAdmission::default());
        let policy = of(
            &closed,
            &none,
            "unauthorized_dm_decline_message: ' Go away. '",
        );
        assert_eq!(notice(verdict(&policy, &dm("1")).await), "Go away.");
        assert_eq!(verdict(&policy, &group("-5", "1")).await, Verdict::Ignore);
        assert_eq!(verdict(&policy, &group("-5", "3")).await, Verdict::Allow);
        for config in ["unauthorized_dm_decline_message: '  '", "{}"] {
            assert_eq!(of(&closed, &none, config).decline_message, None);
        }

        let listed = secrets("GATEWAY_ALLOWED_USERS=\"1, 2\"\nGATEWAY_ALLOW_ALL_USERS=true\n");
        let policy = of(&closed, &listed, "{}");
        assert_eq!(verdict(&policy, &dm("2")).await, Verdict::Allow);
        assert_ne!(verdict(&policy, &dm("4")).await, Verdict::Allow);
        let open = secrets("GATEWAY_ALLOW_ALL_USERS= Yes\n");
        let policy = of(&closed, &open, "{}");
        assert_eq!(verdict(&policy, &dm("4")).await, Verdict::Allow);
        let own = binding(PlatformAdmission::allow_users(["5"]));
        let policy = of(&own, &none, "{}");
        assert_eq!(verdict(&policy, &dm("5")).await, Verdict::Allow);
    }

    fn telegram(adm: PlatformAdmission) -> AdmissionConfig {
        AdmissionConfig::deny_all().with_platform(P, adm)
    }

    async fn verdict(p: &Policy, e: &Event) -> Verdict {
        check(p, e, NOW).await.expect("check")
    }

    fn notice(v: Verdict) -> String {
        match v {
            Verdict::Notice(text) => text,
            other => panic!("expected a notice, got {other:?}"),
        }
    }

    /// The one-time code embedded in a pairing reply.
    fn code_of(reply: &str) -> String {
        let start = reply
            .find("Here's your pairing code: `")
            .expect("code line")
            + "Here's your pairing code: `".len();
        let rest = &reply[start..];
        rest[..rest.find('`').expect("closing tick")].to_owned()
    }

    #[tokio::test]
    async fn access_matrix() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path();

        // Stranger DM under a Pair rule: a notice carrying the code and
        // the exact approve command.
        let p = policy(home, AdmissionConfig::deny_all(), DmRule::Pair);
        let reply = notice(verdict(&p, &dm("stranger")).await);
        let code = code_of(&reply);
        assert_eq!(code.len(), pairing::CODE_LENGTH);
        assert!(reply.contains("1 hour"), "{reply}");
        assert!(
            reply.contains(&format!("hermes-agent pairing approve telegram {code}")),
            "{reply}"
        );

        // Unlisted group: silent, and no pairing offer was made for it.
        let tmp2 = tempfile::tempdir().unwrap();
        let p = policy(
            tmp2.path(),
            telegram(PlatformAdmission::allow_users(["alice"])),
            DmRule::Pair,
        );
        assert_eq!(
            verdict(&p, &group("-100", "mallory")).await,
            Verdict::Ignore
        );
        assert!(!tmp2.path().join("platforms").exists());

        // Approved sender: admitted while the grant stands, gone after
        // revoke. `approve` judges expiry against the wall clock, so this
        // block issues its code at the wall clock too.
        let tmp3 = tempfile::tempdir().unwrap();
        let h3 = tmp3.path();
        let wall = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs();
        let p = policy(h3, AdmissionConfig::deny_all(), DmRule::Pair);
        let code = code_of(&notice(check(&p, &dm("carol"), wall).await.unwrap()));
        assert_eq!(pairing::approve(h3, P, &code).unwrap(), "carol");
        assert_eq!(check(&p, &dm("carol"), wall).await.unwrap(), Verdict::Allow);
        assert!(pairing::revoke(h3, P, "carol").unwrap());
        assert_ne!(check(&p, &dm("carol"), wall).await.unwrap(), Verdict::Allow);

        // Group-only user: not admitted in a DM, admitted in a group.
        let tmp4 = tempfile::tempdir().unwrap();
        let mut p = policy(
            tmp4.path(),
            telegram(PlatformAdmission::allow_users(["alice"])),
            DmRule::Ignore,
        );
        p.group_users.insert("gina".to_owned());
        assert_eq!(verdict(&p, &dm("gina")).await, Verdict::Ignore);
        assert_eq!(verdict(&p, &group("-100", "gina")).await, Verdict::Allow);
        // The platform's own users are still admitted in groups (union).
        assert_eq!(verdict(&p, &group("-100", "alice")).await, Verdict::Allow);

        // Listed chat admits any sender in that group, but a DM whose chat
        // id happens to equal a listed chat gets no chat grant.
        let tmp5 = tempfile::tempdir().unwrap();
        let p = policy(
            tmp5.path(),
            telegram(PlatformAdmission::allow_chats(["-100"])),
            DmRule::Ignore,
        );
        assert_eq!(verdict(&p, &group("-100", "anyone")).await, Verdict::Allow);
        assert_eq!(verdict(&p, &group("-200", "anyone")).await, Verdict::Ignore);
        assert_eq!(
            verdict(&p, &event(P, "-100", "anyone", Kind::Dm)).await,
            Verdict::Ignore
        );

        // Spoofed platform: rejected before any grant, even under allow-all.
        let tmp6 = tempfile::tempdir().unwrap();
        let p = policy(tmp6.path(), AdmissionConfig::allow_all(), DmRule::Pair);
        let spoof = event("discord", "42", "42", Kind::Dm);
        assert_eq!(verdict(&p, &spoof).await, Verdict::Ignore);
        // msg and route disagreeing about the chat is the same rejection.
        let mut skew = dm("42");
        skew.route.chat = "43".to_owned();
        assert_eq!(verdict(&p, &skew).await, Verdict::Ignore);
        assert_eq!(verdict(&p, &dm("42")).await, Verdict::Allow);
        assert!(!tmp6.path().join("platforms").exists());

        // Bot sender: rejected even when listed.
        let p = policy(
            tmp6.path(),
            telegram(PlatformAdmission::allow_users(["botty"])),
            DmRule::Pair,
        );
        let mut bot = dm("botty");
        bot.bot = true;
        assert_eq!(verdict(&p, &bot).await, Verdict::Ignore);
        assert_eq!(verdict(&p, &dm("botty")).await, Verdict::Allow);

        // Missing sender: rejected under a wildcard user list and under a
        // listed chat alike.
        let p = policy(
            tmp6.path(),
            telegram(PlatformAdmission {
                allowed_users: HashSet::from(["*".to_owned()]),
                allowed_chats: HashSet::from(["-100".to_owned()]),
                allow_all_users: false,
            }),
            DmRule::Pair,
        );
        assert_eq!(verdict(&p, &dm("")).await, Verdict::Ignore);
        assert_eq!(verdict(&p, &group("-100", "")).await, Verdict::Ignore);
        assert_eq!(verdict(&p, &dm("someone")).await, Verdict::Allow);

        // Empty chat is rejected before grants.
        let blank = event(P, "", "someone", Kind::Dm);
        assert_eq!(verdict(&p, &blank).await, Verdict::Ignore);

        // A group event the platform did not address to the bot.
        let mut loud = group("-100", "someone");
        loud.addressed = false;
        assert_eq!(verdict(&p, &loud).await, Verdict::Ignore);
    }

    #[tokio::test]
    async fn pair_first_contact() {
        let tmp = tempfile::tempdir().unwrap();
        let home = tmp.path();
        let p = policy(home, AdmissionConfig::deny_all(), DmRule::Pair);

        let first = verdict(&p, &dm("newcomer")).await;
        let reply = notice(first);
        assert!(!code_of(&reply).is_empty());

        // Second contact inside the rate window sends nothing.
        assert_eq!(verdict(&p, &dm("newcomer")).await, Verdict::Ignore);

        // The check touched the pairing directory and nothing else: no
        // state.db, and no other file under the home.
        assert!(!home.join("state.db").exists());
        let names: Vec<String> = std::fs::read_dir(home)
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        assert_eq!(names, vec!["platforms".to_owned()]);
    }

    #[tokio::test]
    async fn global_allow_all_only_without_lists() {
        let tmp = tempfile::tempdir().unwrap();
        let open = policy(tmp.path(), AdmissionConfig::allow_all(), DmRule::Ignore);
        assert_eq!(verdict(&open, &dm("anyone")).await, Verdict::Allow);
        assert_eq!(verdict(&open, &group("-1", "anyone")).await, Verdict::Allow);

        // A user list on the platform makes the global switch inert.
        let mut grants = telegram(PlatformAdmission::allow_users(["alice"]));
        grants.allow_all_users = true;
        let p = policy(tmp.path(), grants, DmRule::Ignore);
        assert_eq!(verdict(&p, &dm("alice")).await, Verdict::Allow);
        assert_eq!(verdict(&p, &dm("mallory")).await, Verdict::Ignore);

        // So does a global user list.
        let mut grants = AdmissionConfig::allow_all().with_global_user("alice");
        grants.allow_all_users = true;
        let p = policy(tmp.path(), grants, DmRule::Ignore);
        assert_eq!(verdict(&p, &dm("mallory")).await, Verdict::Ignore);

        // In a group the group lists count as applicable lists too.
        let mut p = policy(tmp.path(), AdmissionConfig::allow_all(), DmRule::Ignore);
        p.group_users.insert("gina".to_owned());
        assert_eq!(verdict(&p, &group("-1", "mallory")).await, Verdict::Ignore);
        assert_eq!(verdict(&p, &group("-1", "gina")).await, Verdict::Allow);
        // ...but group lists never gate a DM.
        assert_eq!(verdict(&p, &dm("mallory")).await, Verdict::Allow);

        // Platform allow-all is explicit and always admits.
        let p = policy(
            tmp.path(),
            telegram(PlatformAdmission::allow_all()),
            DmRule::Ignore,
        );
        assert_eq!(verdict(&p, &dm("anyone")).await, Verdict::Allow);
    }

    #[tokio::test]
    async fn callbacks_never_pair_or_decline() {
        let tmp = tempfile::tempdir().unwrap();
        for rule in [DmRule::Pair, DmRule::Decline] {
            let p = policy(tmp.path(), AdmissionConfig::deny_all(), rule);
            let mut cb = dm("stranger");
            cb.callback = Some(("q1".to_owned(), "act".to_owned()));
            assert_eq!(verdict(&p, &cb).await, Verdict::Ignore);
        }
        assert!(!tmp.path().join("platforms").exists());

        // An admitted sender's callback is still checked, and admitted.
        let p = policy(
            tmp.path(),
            telegram(PlatformAdmission::allow_users(["alice"])),
            DmRule::Pair,
        );
        let mut cb = dm("alice");
        cb.callback = Some(("q1".to_owned(), "act".to_owned()));
        assert_eq!(verdict(&p, &cb).await, Verdict::Allow);
    }

    #[tokio::test]
    async fn decline_once_per_day() {
        let tmp = tempfile::tempdir().unwrap();
        let mut p = policy(tmp.path(), AdmissionConfig::deny_all(), DmRule::Decline);
        let first = notice(verdict(&p, &dm("rude")).await);
        assert_eq!(first, DEFAULT_DECLINE_REPLY);
        assert_eq!(verdict(&p, &dm("rude")).await, Verdict::Ignore);
        assert_eq!(
            check(&p, &dm("rude"), NOW + pairing::DECLINE_SECONDS)
                .await
                .unwrap(),
            Verdict::Notice(DEFAULT_DECLINE_REPLY.to_owned())
        );

        p.decline_message = Some("Not for you.".to_owned());
        assert_eq!(notice(verdict(&p, &dm("another")).await), "Not for you.");
        // A blank override falls back to the built-in text.
        p.decline_message = Some("  ".to_owned());
        assert_eq!(
            notice(verdict(&p, &dm("third")).await),
            DEFAULT_DECLINE_REPLY
        );
        // An Ignore rule sends nothing and stamps nothing.
        let q = policy(
            tempfile::tempdir().unwrap().path(),
            AdmissionConfig::deny_all(),
            DmRule::Ignore,
        );
        assert_eq!(verdict(&q, &dm("rude")).await, Verdict::Ignore);
    }

    #[tokio::test]
    async fn pairing_reply_shapes() {
        let tmp = tempfile::tempdir().unwrap();
        let mut p = policy(tmp.path(), AdmissionConfig::deny_all(), DmRule::Pair);
        p.profile = "work".to_owned();
        let reply = notice(verdict(&p, &dm("u1")).await);
        let code = code_of(&reply);
        assert!(
            reply.contains(&format!(
                "hermes-agent -p work pairing approve telegram {code}"
            )),
            "{reply}"
        );

        // A full platform answers with the fixed limited text.
        for user in ["u2", "u3"] {
            assert!(matches!(
                pairing::issue(tmp.path(), P, user, NOW).unwrap(),
                pairing::Offer::Code(_)
            ));
        }
        assert_eq!(
            notice(verdict(&p, &dm("u4")).await),
            "Too many pairing requests right now. Wait a few minutes, then send your message again."
        );

        // A profile name that is not a valid name never reaches a command line.
        p.profile = "a b; rm".to_owned();
        assert!(check(&p, &dm("u5"), NOW).await.is_err());
    }

    #[tokio::test]
    async fn unreadable_store_is_an_error() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().join("platforms").join("pairing");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("telegram-approved.json"), b"not json").unwrap();
        for rule in [DmRule::Pair, DmRule::Ignore, DmRule::Decline] {
            let p = policy(tmp.path(), AdmissionConfig::deny_all(), rule);
            assert!(check(&p, &dm("stranger"), NOW).await.is_err());
            assert!(check(&p, &group("-1", "stranger"), NOW).await.is_err());
        }
        // An admitted sender never needs the store.
        let p = policy(
            tmp.path(),
            telegram(PlatformAdmission::allow_users(["alice"])),
            DmRule::Pair,
        );
        assert_eq!(verdict(&p, &dm("alice")).await, Verdict::Allow);
    }

    #[test]
    fn dm_rule_resolution_order() {
        let r = |platform, global, policy, lists| resolve_dm_rule(platform, global, policy, lists);
        // Per-platform choice wins over everything.
        assert_eq!(
            r(Some("decline"), Some("ignore"), Some("pairing"), true),
            Ok(DmRule::Decline)
        );
        assert_eq!(
            r(Some("pair"), Some("decline"), None, true),
            Ok(DmRule::Pair)
        );
        // Global decline or ignore comes next; a global "pair" defers on.
        assert_eq!(
            r(None, Some("ignore"), Some("pairing"), false),
            Ok(DmRule::Ignore)
        );
        assert_eq!(r(None, Some("decline"), None, false), Ok(DmRule::Decline));
        assert_eq!(
            r(None, Some("pair"), Some("disabled"), false),
            Ok(DmRule::Ignore)
        );
        // dm_policy: pairing pairs; allowlist and disabled do not.
        assert_eq!(r(None, None, Some("pairing"), true), Ok(DmRule::Pair));
        assert_eq!(r(None, None, Some("allowlist"), false), Ok(DmRule::Ignore));
        assert_eq!(r(None, None, Some("disabled"), false), Ok(DmRule::Ignore));
        // Nothing chosen: any allowlist suppresses pairing; none pairs.
        assert_eq!(r(None, None, None, true), Ok(DmRule::Ignore));
        assert_eq!(r(None, None, None, false), Ok(DmRule::Pair));
        // An unrecognised value is a configuration error, never a default.
        assert!(r(Some("sometimes"), None, None, false).is_err());
        assert!(r(None, None, Some("whatever"), false).is_err());
    }
}
