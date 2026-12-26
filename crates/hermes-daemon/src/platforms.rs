//! The one registration point for messaging platforms: each platform is
//! a [`Factory`] in [`FACTORIES`], and [`collect`] runs every factory for
//! every profile and returns one [`Catalog`] per profile.
//!
//! The contract, all checked before anything starts:
//!
//! - **Profile isolation.** A factory sees only its profile's
//!   [`Boot`]: its `config.yaml` and its [`isolated_secrets`]. The
//!   default profile resolves against the startup process-env snapshot
//!   (then its `.env`, then the Python home's); a named profile resolves
//!   against its own `.env` only — never the daemon's shell environment
//!   and never the Python home — so a bot token, home channel or
//!   provider key exported for the default profile cannot start or feed
//!   a second bot.
//! - **One bot, one profile.** `(platform, account)` is unique across
//!   every catalog; a copied token rejects both copies.
//! - **Literal routes.** Factory keys and profile names are validated
//!   path segments and both are unique, so a binding's webhook route
//!   (`/webhooks/{platform}/{profile}`) cannot collide with another's.
//!   Routes stay in [`Binding`] until boot mounts them.
//! - **Fail closed.** A `config.yaml` that exists but cannot be read or
//!   parsed is an error, never "nothing authored": a platform the
//!   operator disabled must not come up on a credential because the
//!   file holding `enabled: false` had a typo.
//! - **Fixed diagnostics.** Errors are static strings; the boot log
//!   names only the profile and platform, never a credential or
//!   account id.
//!
//! **Home channel.** [`Binding::home`] is what the settings said at boot;
//! `/sethome` changes it while the bot runs. [`refresh_home_channels`]
//! copies the former into the mailbox once per start and
//! [`effective_home_channel`] answers where a delivery goes now. A home
//! channel is a destination only: it admits nobody.
//!
//! **Starting and closing.** [`collect`] starts nothing. [`start_all`]
//! connects the adapters once the listeners are bound, and [`close_all`]
//! closes those that came up, once each. An account that cannot connect is
//! closed again and shown as `degraded`; the others are not affected.
//!
//! `Ok(None)` from a factory means the platform is disabled for that
//! profile and is simply omitted. Adapters not yet converted to a
//! factory keep their Wave 11.3 registration in `serve.rs`.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use hermes_agent::turn_factory::{ProcessEnvSnapshot, ProfileSecrets};
use hermes_gateway::admission::PlatformAdmission;
use hermes_gateway::{AdapterRegistry, PlatformAdapter, Route};
use hermes_store::messaging::Mailbox;

use crate::ShutdownReceiver;
pub use crate::chat_access::{DmRule, ReplyMode};
use crate::cron_ticker::ProfileInfo;
use crate::state::{RuntimeState, STATE_RUNNING, STATE_STARTING};

pub mod a2a;
pub mod bluebubbles;
pub mod buzz;
pub mod discord;
pub mod email;
pub mod google_chat;
pub mod irc;
pub mod line;
pub mod matrix;
pub mod mattermost;
pub mod ntfy;
pub mod options;
pub mod other;
pub mod photon;
pub mod raft;
pub mod signal;
pub mod simplex;
pub mod slack;
pub mod sms;
pub mod teams;
pub mod telegram;
pub mod whatsapp;
pub mod whatsapp_cloud;

/// What a factory may read for one profile.
pub struct Boot<'a> {
    /// The profile being built.
    pub profile: &'a ProfileInfo,
    /// The profile's whole `config.yaml` (null when none is authored).
    pub config: &'a serde_json::Value,
    /// The profile's [`isolated_secrets`].
    pub secrets: &'a ProfileSecrets,
}

/// One enabled platform in one profile, ready to register and start.
pub struct Binding {
    /// The live adapter; its `platform()` equals the factory key.
    pub adapter: Arc<dyn PlatformAdapter>,
    /// Nonsecret bot/account id, unique per platform across profiles.
    pub account: String,
    /// Authenticated webhook router for `/webhooks/{platform}/{profile}`,
    /// mounted by boot; `None` when the platform polls.
    pub webhook: Option<axum::Router>,
    /// User and chat grants for this platform.
    pub admission: PlatformAdmission,
    /// Home channel for cron and notices, when configured.
    pub home: Option<Route>,
    /// Groups must address the bot.
    pub require_mention: bool,
    /// Users admitted in groups only.
    pub group_users: HashSet<String>,
    /// Answer to an unauthorized DM (see [`dm_rule`]).
    pub dm: DmRule,
    /// Which outbound parts quote the inbound message.
    pub reply: ReplyMode,
}

/// Builds one platform's [`Binding`] for one profile. `Ok(None)` means
/// disabled; `Err` is a fixed diagnostic that never carries a value.
pub type Factory = for<'a> fn(&Boot<'a>) -> Result<Option<Binding>, &'static str>;

/// Every converted platform, keyed by its platform id. Adding a platform
/// is one module and one tuple here; nothing else switches on platform.
pub const FACTORIES: &[(&str, Factory)] = &[
    ("a2a", a2a::build),
    ("bluebubbles", bluebubbles::build),
    ("buzz", buzz::build),
    ("discord", discord::build),
    ("email", email::build),
    ("google_chat", google_chat::build),
    ("irc", irc::build),
    ("line", line::build),
    ("matrix", matrix::build),
    ("mattermost", mattermost::build),
    ("ntfy", ntfy::build),
    ("photon", photon::build),
    ("raft", raft::build),
    ("signal", signal::build),
    ("simplex", simplex::build),
    ("slack", slack::build),
    ("sms", sms::build),
    ("teams", teams::build),
    ("telegram", telegram::build),
    ("whatsapp", whatsapp::build),
    ("whatsapp_cloud", whatsapp_cloud::build),
];

/// Whether `name` is the platform id of a converted platform. Ids are
/// lowercase and compared as written. A registered platform need not be
/// enabled in any profile.
pub fn registered(name: &str) -> bool {
    FACTORIES.iter().any(|(key, _)| *key == name)
}

/// One profile's enabled platforms, keyed by platform id, and the frozen
/// registry holding the same adapters.
pub struct Catalog {
    /// The profile these bindings belong to.
    pub profile: ProfileInfo,
    /// Every binding's adapter, registered once by platform id.
    pub registry: Arc<AdapterRegistry>,
    /// Enabled platforms only; disabled ones are absent.
    pub bindings: BTreeMap<String, Binding>,
}

/// `config.yaml` exists but cannot be read, does not parse, or is not a
/// mapping.
pub const ERR_CONFIG: &str = crate::serve::ERR_PROFILE_DOC;
/// A profile name is not a valid, literal path segment.
pub const ERR_PROFILE_NAME: &str = "platforms: profile name is invalid";
/// The same profile name was given twice.
pub const ERR_DUPLICATE_PROFILE: &str = "platforms: profile listed twice";
/// A factory key is not a literal `[a-z0-9][a-z0-9_]*` segment.
pub const ERR_FACTORY_KEY: &str = "platforms: factory key is not a valid platform id";
/// Two factories share one key.
pub const ERR_DUPLICATE_FACTORY: &str = "platforms: two factories share one platform id";
/// A factory returned an adapter for a different platform.
pub const ERR_PLATFORM_MISMATCH: &str =
    "platforms: factory key does not match its adapter's platform";
/// A binding's account id is empty or malformed.
pub const ERR_EMPTY_ACCOUNT: &str = "platforms: binding account id is empty or malformed";
/// Two bindings share one `(platform, account)`.
pub const ERR_DUPLICATE_ACCOUNT: &str =
    "platforms: the same bot account is configured in more than one profile";
/// The registry refused an adapter.
pub const ERR_REGISTRY: &str = "platforms: adapter registration failed";
/// The unauthorized-DM settings are unrecognised or not text.
pub const ERR_DM_RULE: &str = "platforms: unauthorized_dm_behavior or dm_policy is invalid";

/// Longest accepted platform id (matches the profile-name bound).
const MAX_PLATFORM_ID: usize = 64;

/// Boot-log prefix shared with the rest of the daemon.
const LOG: &str = "hermes-agent gateway";

/// The secrets a profile's platforms and turns resolve against.
///
/// The default profile keeps the daemon's full layering
/// ([`ProfileInfo::secrets`]): captured process env, then its `.env`,
/// then the Python home's. A named profile reads its own `.env` and
/// nothing else — no process env, no Python fallback — so credentials
/// exported for the default bot never reach another profile.
pub fn isolated_secrets(p: &ProfileInfo, env: &ProcessEnvSnapshot) -> ProfileSecrets {
    if p.name == hermes_home::DEFAULT_PROFILE {
        p.secrets(env)
    } else {
        ProfileSecrets::load(&ProcessEnvSnapshot::default(), &p.home, None)
    }
}

/// Resolve a platform's unauthorized-DM rule from a profile config:
/// `platforms.<platform>.extra.unauthorized_dm_behavior`, then the
/// top-level `unauthorized_dm_behavior`, then
/// `platforms.<platform>.extra.dm_policy`, then `has_allowlist`
/// (see [`crate::chat_access::resolve_dm_rule`]). A present value that
/// is not text, or not a recognised choice, is an error — never a
/// silent default.
pub fn dm_rule(
    config: &serde_json::Value,
    platform: &str,
    has_allowlist: bool,
) -> Result<DmRule, &'static str> {
    let platform_choice = text_at(
        config,
        &["platforms", platform, "extra", "unauthorized_dm_behavior"],
    )?;
    let global_choice = text_at(config, &["unauthorized_dm_behavior"])?;
    let dm_policy = text_at(config, &["platforms", platform, "extra", "dm_policy"])?;
    crate::chat_access::resolve_dm_rule(platform_choice, global_choice, dm_policy, has_allowlist)
        .map_err(|_| ERR_DM_RULE)
}

/// Text at `path`: absent or null is `None`; any other non-text value is
/// [`ERR_DM_RULE`].
fn text_at<'a>(doc: &'a serde_json::Value, path: &[&str]) -> Result<Option<&'a str>, &'static str> {
    let mut cur = doc;
    for seg in path {
        match cur.get(*seg) {
            Some(next) => cur = next,
            None => return Ok(None),
        }
    }
    match cur {
        serde_json::Value::Null => Ok(None),
        serde_json::Value::String(s) => Ok(Some(s)),
        _ => Err(ERR_DM_RULE),
    }
}

/// A platform id usable as a literal route segment.
fn is_platform_id(key: &str) -> bool {
    let mut chars = key.chars();
    key.len() <= MAX_PLATFORM_ID
        && chars
            .next()
            .is_some_and(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
        && chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
}

/// A nonblank account id with no surrounding whitespace or control
/// characters.
fn is_account(account: &str) -> bool {
    !account.is_empty() && account.trim() == account && !account.chars().any(char::is_control)
}

/// Run every factory for every profile and verify the result as a whole.
///
/// Returns one [`Catalog`] per profile, in input order, or the first
/// fixed diagnostic. Nothing is started here: a conflict anywhere —
/// invalid config, a factory error, a platform mismatch, an empty or
/// shared account — rejects the whole set, so no bot starts beside a
/// misconfigured one.
pub fn collect(
    profiles: Vec<ProfileInfo>,
    env: &ProcessEnvSnapshot,
    factories: &[(&str, Factory)],
) -> Result<Vec<Catalog>, &'static str> {
    let mut keys = BTreeSet::new();
    for (key, _) in factories {
        if !is_platform_id(key) {
            return Err(ERR_FACTORY_KEY);
        }
        if !keys.insert(*key) {
            return Err(ERR_DUPLICATE_FACTORY);
        }
    }

    let mut names = HashSet::new();
    // (platform, account) → owning profile, for the duplicate diagnostic.
    let mut owners: HashMap<(String, String), String> = HashMap::new();
    let mut catalogs = Vec::with_capacity(profiles.len());
    for profile in profiles {
        if hermes_home::validate_profile_name(&profile.name).is_err() {
            return Err(ERR_PROFILE_NAME);
        }
        if !names.insert(profile.name.clone()) {
            eprintln!("{LOG}: profile '{}' is listed twice", profile.name);
            return Err(ERR_DUPLICATE_PROFILE);
        }
        let config = crate::serve::read_profile_doc_checked(&profile.home)
            .ok()
            .filter(|doc| doc.is_null() || doc.is_object())
            .ok_or_else(|| {
                eprintln!(
                    "{LOG}: profile '{}': config.yaml is unreadable, invalid or not a mapping; \
                     no platform starts until it is fixed",
                    profile.name
                );
                ERR_CONFIG
            })?;
        let secrets = isolated_secrets(&profile, env);
        let boot = Boot {
            profile: &profile,
            config: &config,
            secrets: &secrets,
        };

        let mut registry = AdapterRegistry::new();
        let mut bindings = BTreeMap::new();
        for (key, factory) in factories {
            let built = factory(&boot).inspect_err(|e| {
                eprintln!(
                    "{LOG}: profile '{}': {key} platform refused: {e}",
                    profile.name
                );
            })?;
            let Some(binding) = built else {
                continue;
            };
            if binding.adapter.platform() != *key {
                eprintln!(
                    "{LOG}: profile '{}': {key} factory built another platform",
                    profile.name
                );
                return Err(ERR_PLATFORM_MISMATCH);
            }
            if !is_account(&binding.account) {
                eprintln!(
                    "{LOG}: profile '{}': {key} binding has no usable account id",
                    profile.name
                );
                return Err(ERR_EMPTY_ACCOUNT);
            }
            let slot = ((*key).to_owned(), binding.account.clone());
            if let Some(other) = owners.get(&slot) {
                eprintln!(
                    "{LOG}: {key} bot is configured in both profile '{other}' and profile '{}'; \
                     neither starts",
                    profile.name
                );
                return Err(ERR_DUPLICATE_ACCOUNT);
            }
            owners.insert(slot, profile.name.clone());
            registry
                .register_shared(Arc::clone(&binding.adapter))
                .map_err(|_| ERR_REGISTRY)?;
            bindings.insert((*key).to_owned(), binding);
        }
        catalogs.push(Catalog {
            profile,
            registry: Arc::new(registry),
            bindings,
        });
    }
    Ok(catalogs)
}

/// Mailbox key of a bot's home channel.
fn home_key(platform: &str, account: &str) -> String {
    serde_json::json!([platform, account]).to_string()
}

/// What the mailbox holds for a bot without a home channel.
const NO_HOME: &str = "{}";

/// Where cron jobs and cross-platform messages of this bot go now: the
/// live route `/sethome` saved, otherwise the `configured` one
/// ([`Binding::home`]), otherwise nowhere. Reads the mailbox, so call it
/// off the reactor.
///
/// A stored route that cannot be read is an error, not a missing one:
/// falling back would deliver to a chat that is no longer the home.
pub fn effective_home_channel(
    mailbox: &Mailbox,
    platform: &str,
    account: &str,
    configured: Option<&Route>,
) -> Result<Option<Route>, String> {
    let live = mailbox
        .home(&home_key(platform, account))
        .map_err(|err| format!("messaging store: {err}"))?;
    match live.as_deref() {
        None | Some(NO_HOME) => Ok(configured.cloned()),
        Some(route) => serde_json::from_str(route)
            .map(Some)
            .map_err(|_| "the stored home channel is unreadable".to_owned()),
    }
}

/// Make `home` the live home channel of a bot, or record that it has none.
/// The caller has saved it to the profile's settings already.
pub(crate) fn set_live_home(
    mailbox: &Mailbox,
    platform: &str,
    account: &str,
    home: Option<&Route>,
) -> Result<(), String> {
    let route = match home {
        Some(route) => serde_json::to_string(route).map_err(|err| format!("home route: {err}"))?,
        None => NO_HOME.to_owned(),
    };
    mailbox
        .set_home(&home_key(platform, account), &route)
        .map_err(|err| format!("messaging store: {err}"))
}

/// Replace the live home channels of a profile's bots by what its settings
/// say, as read by [`collect`]. Boot calls this before anything is
/// delivered, so a home changed or removed by hand while the gateway was
/// down does not live on in the mailbox.
pub fn refresh_home_channels(catalog: &Catalog, mailbox: &Mailbox) -> Result<(), String> {
    for (platform, binding) in &catalog.bindings {
        set_live_home(mailbox, platform, &binding.account, binding.home.as_ref())?;
    }
    Ok(())
}

/// Platform state of an account that is configured but not connected.
pub(crate) const PLATFORM_DEGRADED: &str = "degraded";
/// Platform state of an adapter that was shut down.
const PLATFORM_CLOSED: &str = "closed";

/// One adapter of one profile, as boot starts and closes it.
#[derive(Clone)]
pub struct Seat {
    /// Name of the profile, for the log.
    pub profile: String,
    /// Home of the profile, under which the platform's state is recorded.
    pub home: PathBuf,
    /// The live instance that receives, answers and carries cron jobs.
    pub adapter: Arc<dyn PlatformAdapter>,
}

impl Seat {
    fn report(&self, state: &RuntimeState, platform_state: &str) {
        state.set_profile_platform(&self.home, self.adapter.platform(), platform_state);
    }

    fn log(&self, what: &str) {
        eprintln!(
            "{LOG}: profile '{}': {}: {what}",
            self.profile,
            self.adapter.platform()
        );
    }

    /// Shut the adapter down, in `limit` at most, and record `after`. A
    /// panic of the adapter ends here.
    async fn close(&self, state: &RuntimeState, limit: Duration, after: &str) {
        let adapter = Arc::clone(&self.adapter);
        let mut closing = tokio::spawn(async move { adapter.shutdown().await });
        match tokio::time::timeout(limit, &mut closing).await {
            Ok(Ok(())) => {}
            Ok(Err(_panicked)) => self.log("adapter shutdown panicked"),
            Err(_elapsed) => {
                closing.abort();
                self.log("adapter shutdown exceeded its bound");
            }
        }
        self.report(state, after);
    }
}

/// How one adapter's start ended.
enum Connected {
    Yes,
    No(&'static str),
    Stopped,
}

/// Connect every adapter of `seats`, all at once, and return those that came
/// up, in the same order.
///
/// Only an adapter whose `start()` succeeded within `limit` is `running`.
/// One that fails, panics or takes longer is shut down (bounded by
/// `close_limit`) and stays `degraded`. When `shutdown` is set meanwhile,
/// adapters that are still connecting are closed instead of waited for.
/// Adapter errors may carry provider text, so the log only says that and
/// where a start failed.
pub async fn start_all(
    seats: Vec<Seat>,
    state: &RuntimeState,
    limit: Duration,
    close_limit: Duration,
    shutdown: &ShutdownReceiver,
) -> Vec<Seat> {
    let connect = |seat: Seat| {
        let mut shutdown = shutdown.clone();
        async move {
            seat.report(state, STATE_STARTING);
            let adapter = Arc::clone(&seat.adapter);
            let mut starting = tokio::spawn(async move { adapter.start().await });
            let connected = tokio::select! {
                biased;
                _ = shutdown.wait_for(|stop| *stop) => Connected::Stopped,
                started = tokio::time::timeout(limit, &mut starting) => match started {
                    Ok(Ok(Ok(()))) => Connected::Yes,
                    Ok(Ok(Err(_provider_text))) => Connected::No("cannot connect"),
                    Ok(Err(_panicked)) => Connected::No("its start panicked"),
                    Err(_elapsed) => Connected::No("did not connect in time"),
                },
            };
            let after = match connected {
                Connected::Yes => {
                    seat.report(state, STATE_RUNNING);
                    seat.log("connected");
                    return Some(seat);
                }
                Connected::No(why) => {
                    seat.log(&format!("{why}; this account stays off until a restart"));
                    PLATFORM_DEGRADED
                }
                Connected::Stopped => PLATFORM_CLOSED,
            };
            // It must be gone before the adapter is shut down.
            if !starting.is_finished() {
                starting.abort();
                let _ = starting.await;
            }
            seat.close(state, close_limit, after).await;
            None
        }
    };
    let started = futures::future::join_all(seats.into_iter().map(connect)).await;
    started.into_iter().flatten().collect()
}

/// Shut down every adapter of `seats`, all at once and each in `limit` at
/// most. Call it once, when nothing sends any more.
pub async fn close_all(seats: &[Seat], state: &RuntimeState, limit: Duration) {
    let closing = seats
        .iter()
        .map(|seat| seat.close(state, limit, PLATFORM_CLOSED));
    futures::future::join_all(closing).await;
}

#[cfg(test)]
mod tests {
    use std::cell::{Cell, RefCell};
    use std::path::Path;
    use std::sync::Arc;

    use async_trait::async_trait;
    use hermes_agent::turn_factory::ProcessEnvSnapshot;
    use hermes_gateway::admission::PlatformAdmission;
    use hermes_gateway::{
        AdapterError, InboundMessage, OutboundMessage, PlatformAdapter, ReceiptId,
    };

    use super::*;
    use crate::cron_ticker::ProfileInfo;

    /// What one factory call saw, per profile.
    #[derive(Debug, Clone, PartialEq, Eq)]
    struct Seen {
        profile: String,
        token: Option<String>,
        home: Option<String>,
        provider: Option<String>,
    }

    thread_local! {
        static SEEN: RefCell<Vec<Seen>> = const { RefCell::new(Vec::new()) };
        static STARTS: Cell<usize> = const { Cell::new(0) };
    }

    struct FakeAdapter {
        platform: &'static str,
    }

    #[async_trait]
    impl PlatformAdapter for FakeAdapter {
        fn platform(&self) -> &str {
            self.platform
        }
        async fn send(&self, _msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
            Ok("receipt".to_owned())
        }
        async fn next_inbound(&self) -> Option<InboundMessage> {
            None
        }
        async fn start(&self) -> Result<(), AdapterError> {
            STARTS.with(|s| s.set(s.get() + 1));
            Ok(())
        }
    }

    fn binding(platform: &'static str, account: &str) -> Binding {
        Binding {
            adapter: Arc::new(FakeAdapter { platform }),
            account: account.to_owned(),
            webhook: None,
            admission: PlatformAdmission::default(),
            home: None,
            require_mention: false,
            group_users: Default::default(),
            dm: DmRule::Pair,
            reply: ReplyMode::First,
        }
    }

    /// Fake Telegram factory: records what it saw, enables on a
    /// nonblank token, account = the token's prefix before `:`.
    fn fake_telegram(boot: &Boot<'_>) -> Result<Option<Binding>, &'static str> {
        SEEN.with(|seen| {
            seen.borrow_mut().push(Seen {
                profile: boot.profile.name.clone(),
                token: boot.secrets.get("TELEGRAM_BOT_TOKEN").map(str::to_owned),
                home: boot.secrets.get("TELEGRAM_HOME_CHANNEL").map(str::to_owned),
                provider: boot.secrets.get("OPENAI_API_KEY").map(str::to_owned),
            })
        });
        let Some(token) = boot
            .secrets
            .get("TELEGRAM_BOT_TOKEN")
            .map(str::trim)
            .filter(|t| !t.is_empty())
        else {
            return Ok(None);
        };
        let account = token.split(':').next().unwrap_or_default();
        Ok(Some(binding("telegram", account)))
    }

    fn mismatched(_boot: &Boot<'_>) -> Result<Option<Binding>, &'static str> {
        Ok(Some(binding("telegram", "1")))
    }

    fn blank_account(_boot: &Boot<'_>) -> Result<Option<Binding>, &'static str> {
        Ok(Some(binding("telegram", "  ")))
    }

    fn failing(_boot: &Boot<'_>) -> Result<Option<Binding>, &'static str> {
        Err("telegram: token is malformed")
    }

    fn profile(name: &str, home: &Path) -> ProfileInfo {
        ProfileInfo {
            name: name.to_owned(),
            home: home.to_path_buf(),
            root: home.to_path_buf(),
            python_root: None,
        }
    }

    fn process_env() -> ProcessEnvSnapshot {
        ProcessEnvSnapshot::from_vars([
            ("TELEGRAM_BOT_TOKEN", "111:default-process-secret"),
            ("TELEGRAM_HOME_CHANNEL", "-100111"),
            ("OPENAI_API_KEY", "sk-default-process-secret"),
        ])
    }

    fn take_seen() -> Vec<Seen> {
        SEEN.with(|seen| std::mem::take(&mut *seen.borrow_mut()))
    }

    #[test]
    fn factory_profile_isolation() {
        let root = tempfile::tempdir().expect("root");
        let work = tempfile::tempdir().expect("work");
        let ops = tempfile::tempdir().expect("ops");
        take_seen();
        let catalogs = collect(
            vec![
                profile("default", root.path()),
                profile("ops", ops.path()),
                profile("work", work.path()),
            ],
            &process_env(),
            &[("telegram", fake_telegram as Factory)],
        )
        .expect("collect");

        let seen = take_seen();
        assert_eq!(
            seen,
            vec![
                Seen {
                    profile: "default".to_owned(),
                    token: Some("111:default-process-secret".to_owned()),
                    home: Some("-100111".to_owned()),
                    provider: Some("sk-default-process-secret".to_owned()),
                },
                Seen {
                    profile: "ops".to_owned(),
                    token: None,
                    home: None,
                    provider: None,
                },
                Seen {
                    profile: "work".to_owned(),
                    token: None,
                    home: None,
                    provider: None,
                },
            ],
            "captured process values feed the default profile only"
        );
        let names: Vec<&str> = catalogs.iter().map(|c| c.profile.name.as_str()).collect();
        assert_eq!(names, ["default", "ops", "work"]);
        assert_eq!(catalogs[0].bindings.len(), 1);
        assert_eq!(catalogs[0].bindings["telegram"].account, "111");
        assert!(catalogs[0].registry.contains("telegram"));
        for named in &catalogs[1..] {
            assert!(
                named.bindings.is_empty(),
                "{} inherited a bot",
                named.profile.name
            );
            assert!(named.registry.is_empty());
        }
    }

    #[test]
    fn factory_named_profile_uses_its_own_env_file_only() {
        let root = tempfile::tempdir().expect("root");
        let work = tempfile::tempdir().expect("work");
        std::fs::write(
            work.path().join(".env"),
            "TELEGRAM_BOT_TOKEN=222:work-file-secret\n",
        )
        .expect("env");
        take_seen();
        let catalogs = collect(
            vec![
                profile("default", root.path()),
                profile("work", work.path()),
            ],
            &process_env(),
            &[("telegram", fake_telegram as Factory)],
        )
        .expect("collect");
        let seen = take_seen();
        assert_eq!(seen[1].token.as_deref(), Some("222:work-file-secret"));
        assert_eq!(seen[1].home, None, "no inherited home channel");
        assert_eq!(seen[1].provider, None, "no inherited provider key");
        assert_eq!(catalogs[1].bindings["telegram"].account, "222");
    }

    #[test]
    fn factory_isolated_secrets_default_keeps_process_and_file_layers() {
        let root = tempfile::tempdir().expect("root");
        std::fs::write(root.path().join(".env"), "TELEGRAM_HOME_CHANNEL=-100999\n").expect("env");
        let default = isolated_secrets(&profile("default", root.path()), &process_env());
        assert_eq!(
            default.get("TELEGRAM_BOT_TOKEN"),
            Some("111:default-process-secret")
        );
        assert_eq!(
            default.get("TELEGRAM_HOME_CHANNEL"),
            Some("-100111"),
            "explicit process env still wins for the default profile"
        );
        let named = isolated_secrets(&profile("work", root.path()), &process_env());
        assert_eq!(named.get("TELEGRAM_BOT_TOKEN"), None);
        assert_eq!(named.get("OPENAI_API_KEY"), None);
        assert_eq!(named.get("TELEGRAM_HOME_CHANNEL"), Some("-100999"));
    }

    #[test]
    fn factory_duplicate_account() {
        let root = tempfile::tempdir().expect("root");
        let work = tempfile::tempdir().expect("work");
        std::fs::write(
            work.path().join(".env"),
            "TELEGRAM_BOT_TOKEN=111:copied-into-work\n",
        )
        .expect("env");
        STARTS.with(|s| s.set(0));
        let err = collect(
            vec![
                profile("default", root.path()),
                profile("work", work.path()),
            ],
            &process_env(),
            &[("telegram", fake_telegram as Factory)],
        )
        .err()
        .expect("duplicate account rejected");
        assert_eq!(err, ERR_DUPLICATE_ACCOUNT);
        assert!(!err.contains("111"), "no account or token in diagnostics");
        assert_eq!(STARTS.with(Cell::get), 0, "rejected before any start");
        take_seen();
    }

    #[test]
    fn factory_same_account_on_different_platforms_is_allowed() {
        fn other(_boot: &Boot<'_>) -> Result<Option<Binding>, &'static str> {
            Ok(Some(binding("other", "111")))
        }
        let root = tempfile::tempdir().expect("root");
        let catalogs = collect(
            vec![profile("default", root.path())],
            &process_env(),
            &[
                ("telegram", fake_telegram as Factory),
                ("other", other as Factory),
            ],
        )
        .expect("collect");
        assert_eq!(catalogs[0].registry.platforms(), ["other", "telegram"]);
        take_seen();
    }

    #[test]
    fn factory_absent() {
        let root = tempfile::tempdir().expect("root");
        let catalogs = collect(
            vec![profile("default", root.path())],
            &ProcessEnvSnapshot::default(),
            &[("telegram", fake_telegram as Factory)],
        )
        .expect("collect");
        assert_eq!(catalogs.len(), 1);
        assert!(catalogs[0].bindings.is_empty(), "disabled platform omitted");
        assert!(!catalogs[0].registry.contains("telegram"));
        take_seen();

        let empty = collect(vec![profile("default", root.path())], &process_env(), &[])
            .expect("collect with no factories");
        assert!(empty[0].bindings.is_empty());
        let keys: Vec<&str> = FACTORIES.iter().map(|(key, _)| *key).collect();
        assert_eq!(
            keys,
            ["discord", "matrix", "slack", "telegram"],
            "every converted platform is registered once"
        );
        assert!(keys.into_iter().all(registered));
        for other in ["", "local", "origin", "webhook", "Telegram", "telegram:"] {
            assert!(!registered(other), "{other:?}");
        }
    }

    #[test]
    fn factory_key_must_match_adapter_platform() {
        let root = tempfile::tempdir().expect("root");
        let err = collect(
            vec![profile("default", root.path())],
            &process_env(),
            &[("slack", mismatched as Factory)],
        )
        .err()
        .expect("mismatch rejected");
        assert_eq!(err, ERR_PLATFORM_MISMATCH);
    }

    #[test]
    fn factory_rejects_blank_account_and_factory_errors() {
        let root = tempfile::tempdir().expect("root");
        let profiles = || vec![profile("default", root.path())];
        let err = collect(profiles(), &process_env(), &[("telegram", blank_account)])
            .err()
            .expect("blank account");
        assert_eq!(err, ERR_EMPTY_ACCOUNT);
        let err = collect(profiles(), &process_env(), &[("telegram", failing)])
            .err()
            .expect("factory error");
        assert_eq!(err, "telegram: token is malformed");
    }

    #[test]
    fn factory_rejects_route_collisions() {
        let root = tempfile::tempdir().expect("root");
        let other = tempfile::tempdir().expect("other");
        let err = collect(
            vec![
                profile("default", root.path()),
                profile("default", other.path()),
            ],
            &ProcessEnvSnapshot::default(),
            &[("telegram", fake_telegram as Factory)],
        )
        .err()
        .expect("duplicate profile");
        assert_eq!(err, ERR_DUPLICATE_PROFILE);
        let err = collect(
            vec![profile("default", root.path())],
            &ProcessEnvSnapshot::default(),
            &[
                ("telegram", fake_telegram as Factory),
                ("telegram", fake_telegram as Factory),
            ],
        )
        .err()
        .expect("duplicate factory key");
        assert_eq!(err, ERR_DUPLICATE_FACTORY);
        let err = collect(
            vec![profile("default", root.path())],
            &ProcessEnvSnapshot::default(),
            &[("Tele/gram", fake_telegram as Factory)],
        )
        .err()
        .expect("unsafe factory key");
        assert_eq!(err, ERR_FACTORY_KEY);
        let err = collect(
            vec![profile("../x", root.path())],
            &ProcessEnvSnapshot::default(),
            &[("telegram", fake_telegram as Factory)],
        )
        .err()
        .expect("unsafe profile name");
        assert_eq!(err, ERR_PROFILE_NAME);
        take_seen();
    }

    #[test]
    fn factory_invalid_config_is_rejected_not_ignored() {
        let root = tempfile::tempdir().expect("root");
        for bad in ["platforms: [unclosed\n", "- just\n- a list\n", "42\n"] {
            std::fs::write(root.path().join("config.yaml"), bad).expect("config");
            take_seen();
            let err = collect(
                vec![profile("default", root.path())],
                &process_env(),
                &[("telegram", fake_telegram as Factory)],
            )
            .err()
            .expect("invalid config rejected");
            assert_eq!(err, ERR_CONFIG, "config {bad:?}");
            assert!(take_seen().is_empty(), "no factory ran on {bad:?}");
        }
        std::fs::write(root.path().join("config.yaml"), "  \n").expect("config");
        collect(
            vec![profile("default", root.path())],
            &process_env(),
            &[("telegram", fake_telegram as Factory)],
        )
        .expect("blank config reads as absent");
        take_seen();
    }

    #[test]
    fn factory_boot_carries_the_profile_config() {
        fn reads_config(boot: &Boot<'_>) -> Result<Option<Binding>, &'static str> {
            let enabled = boot
                .config
                .pointer("/platforms/telegram/enabled")
                .and_then(serde_json::Value::as_bool);
            Ok((enabled == Some(true)).then(|| binding("telegram", "7")))
        }
        let root = tempfile::tempdir().expect("root");
        std::fs::write(
            root.path().join("config.yaml"),
            "platforms:\n  telegram:\n    enabled: true\n",
        )
        .expect("config");
        let catalogs = collect(
            vec![profile("default", root.path())],
            &ProcessEnvSnapshot::default(),
            &[("telegram", reads_config as Factory)],
        )
        .expect("collect");
        assert_eq!(catalogs[0].bindings["telegram"].account, "7");
    }

    #[test]
    fn factory_dm_rule_resolution() {
        let doc = |yaml: &str| hermes_yaml::parse_yaml_to_value(yaml).expect("yaml");
        assert_eq!(
            dm_rule(&serde_json::Value::Null, "telegram", false),
            Ok(DmRule::Pair)
        );
        assert_eq!(
            dm_rule(&serde_json::Value::Null, "telegram", true),
            Ok(DmRule::Ignore)
        );
        let platform_wins = doc(
            "unauthorized_dm_behavior: ignore\nplatforms:\n  telegram:\n    extra:\n      unauthorized_dm_behavior: decline\n",
        );
        assert_eq!(
            dm_rule(&platform_wins, "telegram", false),
            Ok(DmRule::Decline)
        );
        let global = doc("unauthorized_dm_behavior: decline\n");
        assert_eq!(dm_rule(&global, "telegram", false), Ok(DmRule::Decline));
        let policy = doc("platforms:\n  telegram:\n    extra:\n      dm_policy: pairing\n");
        assert_eq!(dm_rule(&policy, "telegram", true), Ok(DmRule::Pair));
        let typo =
            doc("platforms:\n  telegram:\n    extra:\n      unauthorized_dm_behavior: maybe\n");
        assert_eq!(dm_rule(&typo, "telegram", false), Err(ERR_DM_RULE));
        let wrong_type = doc("unauthorized_dm_behavior: 3\n");
        assert_eq!(dm_rule(&wrong_type, "telegram", false), Err(ERR_DM_RULE));
    }

    #[test]
    fn home_channel_follows_the_settings_at_boot_and_the_chat_afterwards() {
        use hermes_gateway::Kind;
        let root = tempfile::tempdir().expect("root");
        let mailbox = Mailbox::open(root.path()).expect("mailbox");
        let route = |chat: &str| Route {
            chat: chat.to_owned(),
            kind: Kind::Group,
            thread: Some("7".to_owned()),
            scope: None,
        };
        let home = |configured: Option<&Route>| {
            effective_home_channel(&mailbox, "telegram", "111", configured).expect("home")
        };
        let configured = route("-1");
        assert_eq!(home(None), None);
        assert_eq!(home(Some(&configured)), Some(route("-1")));
        set_live_home(&mailbox, "telegram", "111", Some(&route("-2"))).expect("set");
        assert_eq!(
            home(Some(&configured)),
            Some(route("-2")),
            "the live one wins"
        );
        let other = effective_home_channel(&mailbox, "telegram", "222", None);
        assert_eq!(other, Ok(None), "another bot does not inherit it");

        let mut catalogs = collect(
            vec![profile("default", root.path())],
            &process_env(),
            &[("telegram", fake_telegram as Factory)],
        )
        .expect("collect");
        take_seen();
        let catalog = &mut catalogs[0];
        refresh_home_channels(catalog, &mailbox).expect("refresh");
        assert_eq!(home(None), None, "a home no longer configured is gone");
        catalog.bindings.get_mut("telegram").expect("bot").home = Some(route("-3"));
        refresh_home_channels(catalog, &mailbox).expect("refresh");
        assert_eq!(home(None), Some(route("-3")));
        assert!(
            catalog.bindings["telegram"].admission == PlatformAdmission::default(),
            "a home channel admits nobody"
        );

        mailbox
            .set_home(&home_key("telegram", "111"), r#"{"chat":5}"#)
            .expect("set");
        let broken = effective_home_channel(&mailbox, "telegram", "111", Some(&configured));
        assert!(broken.is_err(), "no fallback to another chat");
    }

    /// An adapter whose start ends as told; it logs every call.
    struct Connecting {
        platform: &'static str,
        start: &'static str,
        calls: std::sync::Mutex<Vec<&'static str>>,
    }

    impl Connecting {
        fn seat(home: &Path, platform: &'static str, start: &'static str) -> (Arc<Self>, Seat) {
            let adapter = Arc::new(Self {
                platform,
                start,
                calls: Default::default(),
            });
            let seat = Seat {
                profile: "default".to_owned(),
                home: home.to_path_buf(),
                adapter: adapter.clone(),
            };
            (adapter, seat)
        }

        fn calls(&self) -> Vec<&'static str> {
            self.calls.lock().expect("calls").clone()
        }
    }

    #[async_trait]
    impl PlatformAdapter for Connecting {
        fn platform(&self) -> &str {
            self.platform
        }
        async fn send(&self, _msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
            Err(AdapterError::unsupported(self.platform, "send"))
        }
        async fn next_inbound(&self) -> Option<InboundMessage> {
            None
        }
        async fn start(&self) -> Result<(), AdapterError> {
            self.calls.lock().expect("calls").push("start");
            match self.start {
                "connects" => Ok(()),
                "fails" => Err(AdapterError::Unavailable("provider text".to_owned())),
                "panics" => panic!("start boom"),
                _ => std::future::pending().await,
            }
        }
        async fn shutdown(&self) {
            self.calls.lock().expect("calls").push("shutdown");
            if self.start == "panics" {
                panic!("shutdown boom");
            }
        }
    }

    const CLOSE: Duration = Duration::from_secs(1);

    #[tokio::test]
    async fn start_isolates_every_account_that_does_not_connect() {
        let home = tempfile::tempdir().expect("home");
        let state = RuntimeState::new(1, home.path().to_path_buf());
        let (_stop, shutdown) = crate::shutdown_pair();
        let (bots, seats): (Vec<_>, Vec<_>) = ["fails", "connects", "panics", "hangs"]
            .map(|start| Connecting::seat(home.path(), start, start))
            .into_iter()
            .unzip();
        let limit = Duration::from_millis(50);
        let started = start_all(seats, &state, limit, CLOSE, &shutdown).await;

        let names: Vec<&str> = started.iter().map(|seat| seat.adapter.platform()).collect();
        assert_eq!(names, ["connects"]);
        for bot in &bots {
            let (shown, calls): (_, &[&str]) = match bot.start {
                "connects" => ("running", &["start"]),
                _ => ("degraded", &["start", "shutdown"]),
            };
            assert_eq!(state.platforms()[bot.platform], shown);
            assert_eq!(bot.calls(), calls, "{}", bot.start);
        }
        assert_eq!(state.all_platform_counts(), (4, 1));

        close_all(&started, &state, CLOSE).await;
        assert_eq!(bots[1].calls(), ["start", "shutdown"]);
        assert_eq!(state.platforms()["connects"], "closed");
        assert_eq!(state.platforms()["fails"], "degraded");
    }

    #[tokio::test]
    async fn start_gives_way_to_a_shutdown() {
        let home = tempfile::tempdir().expect("home");
        let state = RuntimeState::new(1, home.path().to_path_buf());
        let (stop, shutdown) = crate::shutdown_pair();
        let (bot, seat) = Connecting::seat(home.path(), "telegram", "hangs");
        let forever = Duration::from_secs(3600);
        let starting = start_all(vec![seat], &state, forever, CLOSE, &shutdown);
        let stopping = async {
            while bot.calls().is_empty() {
                tokio::task::yield_now().await;
            }
            stop.send_replace(true);
        };
        let (started, ()) = tokio::join!(starting, stopping);
        assert!(started.is_empty());
        assert_eq!(bot.calls(), ["start", "shutdown"]);
        assert_eq!(state.platforms()["telegram"], "closed");
    }

    #[test]
    fn gateway_other_platform_catalog() {
        const OTHER_IDS: &[&str] = &[
            "a2a",
            "bluebubbles",
            "buzz",
            "email",
            "google_chat",
            "irc",
            "line",
            "mattermost",
            "ntfy",
            "photon",
            "raft",
            "signal",
            "simplex",
            "sms",
            "teams",
            "whatsapp",
            "whatsapp_cloud",
        ];
        const PRIMARY_IDS: &[&str] = &["discord", "matrix", "slack", "telegram"];

        // Every Plan 03 id (17) and primary id (4) appears exactly once.
        assert_eq!(OTHER_IDS.len(), 17);
        assert_eq!(PRIMARY_IDS.len(), 4);
        assert_eq!(FACTORIES.len(), OTHER_IDS.len() + PRIMARY_IDS.len());
        let mut expected: Vec<&str> = OTHER_IDS.iter().chain(PRIMARY_IDS).copied().collect();
        expected.sort_unstable();
        let mut actual: Vec<&str> = FACTORIES.iter().map(|(id, _)| *id).collect();
        actual.sort_unstable();
        assert_eq!(actual, expected);
        for id in OTHER_IDS.iter().chain(PRIMARY_IDS) {
            assert_eq!(FACTORIES.iter().filter(|(key, _)| key == id).count(), 1);
            assert!(registered(id), "{id} must be registered");
        }

        // Disabled known factory is omitted from the collected catalog.
        let home = tempfile::tempdir().expect("home");
        std::fs::write(
            home.path().join("config.yaml"),
            "platforms:\n  telegram:\n    enabled: false\n  sms:\n    enabled: false\n",
        )
        .expect("config.yaml");
        let disabled = collect(
            vec![profile("default", home.path())],
            &process_env(),
            FACTORIES,
        )
        .expect("collect with disabled factories");
        assert!(!disabled[0].bindings.contains_key("telegram"));
        assert!(!disabled[0].bindings.contains_key("sms"));

        // Primary adapters still construct bindings (and webhook routes or workers)
        // when configured; duplicate accounts across profiles fail validation.
        let primary_a = tempfile::tempdir().expect("primary a");
        let primary_b = tempfile::tempdir().expect("primary b");
        std::fs::write(
            primary_a.path().join(".env"),
            "TELEGRAM_BOT_TOKEN=777:primary-a\n",
        )
        .expect("env a");
        let primary_catalogs = collect(
            vec![profile("default", primary_a.path())],
            &ProcessEnvSnapshot::default(),
            FACTORIES,
        )
        .expect("primary collect");
        let tg = primary_catalogs[0]
            .bindings
            .get("telegram")
            .expect("telegram binding present");
        assert!(
            tg.webhook.is_some() || primary_catalogs[0].registry.contains("telegram"),
            "telegram must be registered with webhook or worker"
        );

        std::fs::write(
            primary_b.path().join(".env"),
            "TELEGRAM_BOT_TOKEN=777:primary-b\n",
        )
        .expect("env b");
        let dup_err = collect(
            vec![
                profile("default", primary_a.path()),
                profile("ops", primary_b.path()),
            ],
            &ProcessEnvSnapshot::default(),
            FACTORIES,
        )
        .err()
        .expect("duplicate account across profiles must fail");
        assert_eq!(dup_err, ERR_DUPLICATE_ACCOUNT);
    }
}
