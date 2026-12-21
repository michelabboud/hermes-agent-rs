//! Scheduled jobs that report to a chat.
//!
//! [`registry_for`] builds the cron delivery lanes of one profile: the
//! webhook lane every profile has, and one [`ChatDelivery`] for each chat
//! platform the profile runs. A lane sends with its own profile's bot, to
//! the chat the job names or, when it names none, to the home channel of
//! that bot. It never reaches for another profile's bot, and never counts
//! a message it could not address as delivered.
//!
//! Every part of a message is one [`Outbox`] obligation,
//! `["cron",platform,account,attempt_id,index]`. Delivering an attempt
//! again answers the parts that arrived from their stored receipts and
//! goes on after them; a part that may have arrived is never sent again.
//! The output is sent as it is: it quotes no message, shows no typing and
//! starts no turn.
//!
//! [`run_manual_chat`] fires one such job from a process that is not the
//! daemon (`hermes cron run`), through lanes it builds for itself and only
//! sends with. A daemon running beside it keeps receiving undisturbed.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;
use hermes_agent::turn_factory::ProcessEnvSnapshot;
use hermes_cron::{
    AgentCronRunner, CronDelivery, CronDeliveryRegistry, CronReader, CronTurnPort, Job,
    ManualRunOutcome, ManualRunRefusal, cron_failure_evidence, is_silent_response,
};
use hermes_gateway::messaging::chunks;
use hermes_gateway::{MediaMessage, MediaSource, PlatformAdapter, Route};
use hermes_store::messaging::Mailbox;
use jiff::ZonedDateTime;

use crate::cron_ticker::{enumerate_profiles, production_port};
use crate::delivery::{Outbox, Part};
use crate::platforms::{Binding, Catalog, FACTORIES, Factory, collect, effective_home_channel};

/// First element of the obligation id of a cron message part.
const OBLIGATION_KIND: &str = "cron";

/// File name of the upload that replaces an output over a platform's part
/// cap, as chat replies name it.
const OUTPUT_FILE_NAME: &str = "response.md";

/// Claim owner recorded for a run the operator fires by hand.
const MANUAL_OWNER: &str = "cli:cron-run";

/// The cron lane of one chat platform of one profile.
pub struct ChatDelivery {
    /// Platform id, as jobs store it.
    platform: String,
    /// The bot's account id, part of every obligation id.
    account: String,
    /// Name of the owning profile, for diagnostics.
    profile: String,
    /// Home of the owning profile; its `cron.db` holds the jobs served.
    home: PathBuf,
    /// The profile's bot.
    adapter: Arc<dyn PlatformAdapter>,
    /// The home channel the settings named at boot.
    configured: Option<Route>,
    /// Durable sends over the profile's bots.
    out: Outbox,
}

/// The cron delivery lanes of the profile `c` was built for: the default
/// webhook lane and one chat lane per enabled platform, all sending through
/// `out`, the outbox of the same profile.
pub fn registry_for(c: &Catalog, out: Outbox) -> Arc<CronDeliveryRegistry> {
    let mut registry = CronDeliveryRegistry::with_default_webhook();
    for (platform, binding) in &c.bindings {
        registry.register(Arc::new(ChatDelivery::new(
            c,
            platform,
            binding,
            out.clone(),
        )));
    }
    Arc::new(registry)
}

/// Run `job` of the profile at `home` now and deliver its output to its
/// chat, as [`AgentCronRunner::run_manual`] does: the same preflight,
/// model pins, monitors, receipts and attempt record as a scheduled run.
///
/// `home` must be one of the profiles under `root`, and that profile must
/// run the job's platform. Otherwise the answer is
/// [`ManualRunRefusal::NotWired`] before any model call or claim; no other
/// profile's bot stands in.
pub async fn run_manual_chat(
    root: &Path,
    python_root: Option<&Path>,
    env: Arc<ProcessEnvSnapshot>,
    home: &Path,
    job: &Job,
    extra_prompt: Option<&str>,
    now: &ZonedDateTime,
) -> Result<ManualRunOutcome, ManualRunRefusal> {
    let lanes = send_only_lanes(root, python_root, &env, home, &job.platform, FACTORIES).await?;
    let port = production_port(root, python_root, env);
    run_through(port, lanes, home, job, extra_prompt, now).await
}

/// One manual run of `job` through `port`, reporting through `lanes`.
async fn run_through(
    port: Arc<dyn CronTurnPort>,
    lanes: Arc<CronDeliveryRegistry>,
    home: &Path,
    job: &Job,
    extra_prompt: Option<&str>,
    now: &ZonedDateTime,
) -> Result<ManualRunOutcome, ManualRunRefusal> {
    AgentCronRunner::new(port, MANUAL_OWNER)
        .with_delivery_registry(lanes)
        .run_manual(home, job, extra_prompt, now)
        .await
}

/// The delivery lanes of the profile at `home`, for a process that only
/// sends. The bots are built by the daemon's own factories but never
/// started, so nothing here polls or touches a webhook.
///
/// The mailbox is shared with a daemon that may be running, so it is
/// neither recovered nor given the configured home channels: both belong
/// to the process that holds the daemon lock.
async fn send_only_lanes(
    root: &Path,
    python_root: Option<&Path>,
    env: &ProcessEnvSnapshot,
    home: &Path,
    platform: &str,
    factories: &'static [(&'static str, Factory)],
) -> Result<Arc<CronDeliveryRegistry>, ManualRunRefusal> {
    let (root, python_root) = (root.to_path_buf(), python_root.map(Path::to_path_buf));
    let (home, env, platform) = (home.to_path_buf(), env.clone(), platform.to_owned());
    blocking(move || {
        let build = || {
            let profile = enumerate_profiles(&root, python_root.as_deref())
                .into_iter()
                .find(|profile| profile.home == home)
                .ok_or_else(|| not_wired(&format!("{} is not a profile home", home.display())))?;
            let name = profile.name.clone();
            let catalog = collect(vec![profile], &env, factories)
                .map_err(|err| not_wired(&format!("profile '{name}' cannot send: {err}")))?
                .into_iter()
                .find(|catalog| catalog.bindings.contains_key(&platform))
                .ok_or_else(|| {
                    not_wired(&format!("{platform} is not set up for profile '{name}'"))
                })?;
            // Only now: a refused run leaves no mailbox behind.
            let mailbox = Mailbox::open(&home)
                .map_err(|err| ManualRunRefusal::Store(format!("messaging store: {err}")))?;
            let out = Outbox::new(catalog.registry.clone(), mailbox);
            Ok(registry_for(&catalog, out))
        };
        Ok(build())
    })
    .await
    .map_err(ManualRunRefusal::Store)?
}

/// Refusal of a run whose output would have nowhere to go.
fn not_wired(why: &str) -> ManualRunRefusal {
    ManualRunRefusal::NotWired(format!("{why}; job not run, nothing changed"))
}

impl ChatDelivery {
    fn new(catalog: &Catalog, platform: &str, binding: &Binding, out: Outbox) -> Self {
        Self {
            platform: platform.to_owned(),
            account: binding.account.clone(),
            profile: catalog.profile.name.clone(),
            home: catalog.profile.home.clone(),
            adapter: Arc::clone(&binding.adapter),
            configured: binding.home.clone(),
            out,
        }
    }

    /// Refuse a job that is not this lane's to deliver. A [`Job`] does not
    /// say which profile it belongs to, so the profile's own `cron.db`
    /// answers. The read takes no writer lock: the caller may hold it.
    async fn check_owner(&self, job: &Job) -> Result<(), String> {
        let same_bot = self
            .out
            .registry
            .shared(&self.platform)
            .is_some_and(|adapter| Arc::ptr_eq(&adapter, &self.adapter));
        if !same_bot {
            return Err(format!(
                "the outbox does not send with the {} bot of profile '{}'",
                self.platform, self.profile
            ));
        }
        let (home, mailbox) = (self.home.clone(), self.out.mailbox.path().to_path_buf());
        let (id, profile) = (job.id.clone(), self.profile.clone());
        blocking(move || {
            let canonical = |path: &std::path::Path| {
                path.canonicalize()
                    .map_err(|err| format!("profile '{profile}' cannot be resolved: {err}"))
            };
            if canonical(&mailbox)?.parent() != Some(canonical(&home)?.as_path()) {
                return Err(format!(
                    "the outbox does not record in the mailbox of profile '{profile}'"
                ));
            }
            let stored = CronReader::open(&home.join("cron.db"))
                .and_then(|reader| reader.get_job(&id))
                .map_err(|err| format!("the jobs of profile '{profile}' cannot be read: {err}"))?;
            match stored {
                Some(_) => Ok(()),
                None => Err(format!("profile '{profile}' has no job {id}")),
            }
        })
        .await
    }

    /// Where `job` reports to: the target it names, or the home channel the
    /// bot has now when it names none.
    async fn route(&self, job: &Job) -> Result<Route, String> {
        if !job.target.is_empty() {
            return self
                .adapter
                .parse_target(&job.target)
                .map_err(|err| err.to_string());
        }
        let mailbox = self.out.mailbox.clone();
        let (platform, account) = (self.platform.clone(), self.account.clone());
        let configured = self.configured.clone();
        blocking(move || effective_home_channel(&mailbox, &platform, &account, configured.as_ref()))
            .await?
            .ok_or_else(|| {
                format!(
                    "the job names no chat and profile '{}' has no {} home channel",
                    self.profile, self.platform
                )
            })
    }

    /// `text` as the messages the platform accepts: text parts, or one file
    /// when there would be more parts than the platform allows and it takes
    /// files.
    fn parts(&self, route: &Route, text: &str) -> Result<Vec<Part>, String> {
        let limits = self.adapter.limits();
        let pieces = chunks(text, limits.text, limits.utf16);
        if pieces.is_empty() {
            return Err(format!(
                "cannot split the output for {}: text limit {} is below two units",
                self.platform, limits.text
            ));
        }
        let over_cap = limits.max_parts.is_some_and(|max| pieces.len() > max);
        if over_cap && self.adapter.capabilities().media_send {
            let file = MediaMessage {
                chat_id: route.chat.clone(),
                source: MediaSource::Bytes(text.as_bytes().to_vec()),
                caption: None,
                file_name: Some(OUTPUT_FILE_NAME.to_owned()),
                reply_to: None,
            };
            return Ok(vec![Part::Media(file, false)]);
        }
        Ok(pieces.into_iter().map(Part::Text).collect())
    }
}

#[async_trait]
impl CronDelivery for ChatDelivery {
    fn platform(&self) -> &str {
        &self.platform
    }

    /// Send `text` for one attempt of `job` and return the provider
    /// receipts, in part order, as a JSON array. Anything short of every
    /// part delivered is an error. What is refused before the first part
    /// reserves nothing, so the attempt can still be delivered.
    async fn deliver(&self, job: &Job, text: &str, attempt_id: &str) -> Result<String, String> {
        if job.platform != self.platform {
            return Err(format!(
                "a job for platform '{}' cannot be delivered on {}",
                job.platform, self.platform
            ));
        }
        if attempt_id.trim().is_empty() {
            return Err("the delivery names no attempt".to_owned());
        }
        if text.trim().is_empty() {
            return Err("the output is blank; nothing was sent".to_owned());
        }
        if is_silent_response(text) || cron_failure_evidence(text).is_some() {
            return Err("the output is marked as not for delivery; nothing was sent".to_owned());
        }
        self.check_owner(job).await?;
        let route = self.route(job).await?;

        let parts = self.parts(&route, text)?;
        let mut receipts = Vec::with_capacity(parts.len());
        for (index, part) in parts.into_iter().enumerate() {
            let obligation = serde_json::json!([
                OBLIGATION_KIND,
                self.platform,
                self.account,
                attempt_id,
                index
            ])
            .to_string();
            receipts.push(
                self.out
                    .send(&self.platform, &route, &obligation, None, part)
                    .await?,
            );
        }
        serde_json::to_string(&receipts).map_err(|err| format!("delivery receipts: {err}"))
    }
}

/// Run a file or store read off the async workers.
async fn blocking<T: Send + 'static>(
    read: impl FnOnce() -> Result<T, String> + Send + 'static,
) -> Result<T, String> {
    tokio::task::spawn_blocking(read)
        .await
        .map_err(|_| "the delivery check did not finish".to_owned())?
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, VecDeque};
    use std::sync::Mutex;

    use hermes_cron::{Attempt, CronStore, CronTurnOverrides, NewJob, Schedule, WEBHOOK_PLATFORM};
    use hermes_gateway::admission::PlatformAdmission;
    use hermes_gateway::{
        AdapterCapabilities, AdapterError, AdapterRegistry, InboundMessage, Kind, Limits,
        OutboundMessage, ReceiptId,
    };
    use hermes_telegram::{TelegramAdapter, TelegramConfig};
    use jiff::{Timestamp, tz::TimeZone};

    use super::*;
    use crate::cron_ticker::{CronTicker, DaemonCronTurnPort, ProfileInfo};
    use crate::platforms::{Boot, DmRule, ReplyMode, set_live_home};

    const PLATFORM: &str = "telegram";
    const T0: i64 = 1_767_225_600;

    fn at(secs: i64) -> ZonedDateTime {
        Timestamp::new(secs, 0)
            .unwrap()
            .to_zoned_datetime(TimeZone::UTC)
    }

    /// One provider call the bot received.
    #[derive(Debug, Clone, PartialEq)]
    struct Seen {
        route: Route,
        text: String,
        reply_to: Option<String>,
        file_name: Option<String>,
    }

    /// A bot that answers `{name}-{n}` to its n-th call, or fails with the
    /// next scripted provider error. Typing is recorded as a call, so a
    /// stray one shows up.
    struct Bot {
        name: &'static str,
        limits: Limits,
        media: bool,
        /// Reads targets as the real Telegram adapter does; `None` keeps
        /// the default of one opaque chat id.
        syntax: Option<TelegramAdapter>,
        errors: Mutex<VecDeque<Option<&'static str>>>,
        seen: Mutex<Vec<Seen>>,
    }

    impl Bot {
        fn new(name: &'static str) -> Arc<Self> {
            Self::limited(name, Limits::default(), &[])
        }

        fn limited(
            name: &'static str,
            limits: Limits,
            errors: &[Option<&'static str>],
        ) -> Arc<Self> {
            Arc::new(Self::build(name, limits, errors))
        }

        fn telegram(name: &'static str) -> Arc<Self> {
            // Only its target syntax is used; nothing listens there.
            let syntax = TelegramAdapter::with_token_and_base_url(
                "123456:dummy-token-for-tests",
                "http://127.0.0.1:9",
            )
            .unwrap();
            Arc::new(Self {
                syntax: Some(syntax),
                ..Self::build(name, Limits::default(), &[])
            })
        }

        fn build(name: &'static str, limits: Limits, errors: &[Option<&'static str>]) -> Self {
            Self {
                name,
                limits,
                media: true,
                syntax: None,
                errors: Mutex::new(errors.iter().copied().collect()),
                seen: Mutex::new(Vec::new()),
            }
        }

        fn seen(&self) -> Vec<Seen> {
            self.seen.lock().unwrap().clone()
        }

        fn texts(&self) -> Vec<String> {
            self.seen().into_iter().map(|seen| seen.text).collect()
        }

        fn chats(&self) -> Vec<String> {
            self.seen()
                .into_iter()
                .map(|seen| seen.route.chat)
                .collect()
        }

        fn answer(&self, seen: Seen) -> Result<ReceiptId, AdapterError> {
            let mut calls = self.seen.lock().unwrap();
            calls.push(seen);
            match self.errors.lock().unwrap().pop_front().flatten() {
                Some(message) => Err(AdapterError::Platform {
                    platform: PLATFORM.to_owned(),
                    message: message.to_owned(),
                }),
                None => Ok(format!("{}-{}", self.name, calls.len())),
            }
        }
    }

    #[async_trait]
    impl PlatformAdapter for Bot {
        fn platform(&self) -> &str {
            PLATFORM
        }
        async fn send(&self, _msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
            Err(AdapterError::unsupported(PLATFORM, "send"))
        }
        async fn next_inbound(&self) -> Option<InboundMessage> {
            None
        }
        fn capabilities(&self) -> AdapterCapabilities {
            AdapterCapabilities {
                media_send: self.media,
                typing: true,
                ..AdapterCapabilities::text_only()
            }
        }
        fn limits(&self) -> Limits {
            self.limits.clone()
        }
        fn parse_target(&self, target: &str) -> Result<Route, AdapterError> {
            match &self.syntax {
                Some(telegram) => telegram.parse_target(target),
                None if target.trim().is_empty() => Err(AdapterError::Malformed {
                    platform: PLATFORM.to_owned(),
                    detail: "the delivery target is blank".to_owned(),
                }),
                None => Ok(route(target, None)),
            }
        }
        async fn typing_in(&self, route: &Route) -> Result<(), AdapterError> {
            self.answer(Seen {
                route: route.clone(),
                text: "<typing>".to_owned(),
                reply_to: None,
                file_name: None,
            })
            .map(|_| ())
        }
        async fn send_to(
            &self,
            route: &Route,
            msg: &OutboundMessage,
        ) -> Result<ReceiptId, AdapterError> {
            self.answer(Seen {
                route: route.clone(),
                text: msg.text.clone(),
                reply_to: msg.reply_to.clone(),
                file_name: None,
            })
        }
        async fn media_to(
            &self,
            route: &Route,
            msg: &MediaMessage,
            _voice: bool,
        ) -> Result<ReceiptId, AdapterError> {
            let MediaSource::Bytes(bytes) = &msg.source else {
                return Err(AdapterError::unsupported(PLATFORM, "media_to"));
            };
            self.answer(Seen {
                route: route.clone(),
                text: String::from_utf8(bytes.clone()).unwrap(),
                reply_to: msg.reply_to.clone(),
                file_name: msg.file_name.clone(),
            })
        }
    }

    fn route(chat: &str, thread: Option<&str>) -> Route {
        Route {
            chat: chat.to_owned(),
            kind: Kind::Group,
            thread: thread.map(str::to_owned),
            scope: None,
        }
    }

    /// A daemon root with the profiles `default` and `work`.
    struct Root {
        dir: tempfile::TempDir,
    }

    impl Root {
        fn new() -> Self {
            let dir = tempfile::tempdir().unwrap();
            std::fs::create_dir_all(dir.path().join("profiles").join("work")).unwrap();
            Self { dir }
        }

        fn home(&self, name: &str) -> PathBuf {
            match name {
                "default" => self.dir.path().to_path_buf(),
                _ => self.dir.path().join("profiles").join(name),
            }
        }

        /// The catalog of profile `name`, running `bot` as `account`.
        fn catalog(
            &self,
            name: &str,
            bot: &Arc<Bot>,
            account: &str,
            home: Option<Route>,
        ) -> Catalog {
            let adapter: Arc<dyn PlatformAdapter> = bot.clone();
            let mut registry = AdapterRegistry::new();
            registry.register_shared(adapter.clone()).unwrap();
            let binding = Binding {
                adapter,
                account: account.to_owned(),
                webhook: None,
                admission: PlatformAdmission::default(),
                home,
                require_mention: false,
                group_users: Default::default(),
                dm: DmRule::Pair,
                reply: ReplyMode::All,
            };
            Catalog {
                profile: ProfileInfo {
                    name: name.to_owned(),
                    home: self.home(name),
                    root: self.dir.path().to_path_buf(),
                    python_root: None,
                },
                registry: Arc::new(registry),
                bindings: BTreeMap::from([(PLATFORM.to_owned(), binding)]),
            }
        }

        /// Store a job that is due at `T0 + 3600`.
        fn job(&self, name: &str, platform: &str, target: &str) -> Job {
            let mut job = NewJob::prompt(Schedule::interval(60).unwrap(), "due job");
            job.platform = platform.to_owned();
            job.target = target.to_owned();
            CronStore::open(&self.home(name).join("cron.db"))
                .unwrap()
                .create_job(&job, &at(T0))
                .unwrap()
        }

        fn only_attempt(&self, name: &str, job: &Job) -> Attempt {
            let store = CronStore::open(&self.home(name).join("cron.db")).unwrap();
            let mut attempts = store.list_attempts(&job.id).unwrap();
            assert_eq!(attempts.len(), 1, "{attempts:?}");
            attempts.remove(0)
        }
    }

    /// The registry of `catalog` over a freshly opened mailbox, as a start
    /// of the daemon builds it.
    fn start(catalog: &Catalog) -> Arc<CronDeliveryRegistry> {
        let mailbox = Mailbox::open(&catalog.profile.home).unwrap();
        mailbox.recover().unwrap();
        registry_for(catalog, Outbox::new(catalog.registry.clone(), mailbox))
    }

    async fn deliver(
        registry: &CronDeliveryRegistry,
        job: &Job,
        text: &str,
        attempt: &str,
    ) -> Result<String, String> {
        registry
            .adapter_for(PLATFORM)
            .expect("the bot's lane is registered")
            .deliver(job, text, attempt)
            .await
    }

    /// Port whose turns always say the same thing.
    struct Says(&'static str);

    #[async_trait]
    impl CronTurnPort for Says {
        async fn assemble(
            &self,
            _home: &Path,
            job: &Job,
            _extra: Option<&str>,
        ) -> Result<String, String> {
            Ok(job.payload.clone())
        }
        async fn run_turn(
            &self,
            _home: &Path,
            _session_id: &str,
            _prompt: &str,
        ) -> Result<String, String> {
            Ok(self.0.to_owned())
        }
    }

    #[tokio::test]
    async fn cron_chat_route() {
        let root = Root::new();
        let (main_bot, work_bot) = (Bot::new("main"), Bot::new("work"));
        let main = root.catalog("default", &main_bot, "111", Some(route("-1", Some("7"))));
        let work = root.catalog("work", &work_bot, "222", Some(route("-2", None)));
        let main_job = root.job("default", PLATFORM, "");
        let work_job = root.job("work", PLATFORM, "!room:example.org");
        let (main_lanes, work_lanes) = (start(&main), start(&work));

        let mut ticker = CronTicker::with_port(
            root.home("default"),
            None,
            Arc::new(Says("the daily report")),
        )
        .with_profile_registries(BTreeMap::from([
            (
                root.home("default").canonicalize().unwrap(),
                main_lanes.clone(),
            ),
            (root.home("work").canonicalize().unwrap(), work_lanes),
        ]));
        ticker.tick_cycle_at(&at(T0 + 3600)).await;

        let message = |route: Route| Seen {
            route,
            text: "the daily report".to_owned(),
            reply_to: None,
            file_name: None,
        };
        assert_eq!(main_bot.seen(), vec![message(route("-1", Some("7")))]);
        assert_eq!(
            work_bot.seen(),
            vec![message(route("!room:example.org", None))],
            "a colon in an id splits nothing"
        );
        for (profile, job, receipt) in [
            ("default", &main_job, r#"["main-1"]"#),
            ("work", &work_job, r#"["work-1"]"#),
        ] {
            let attempt = root.only_attempt(profile, job);
            assert_eq!(attempt.status, "delivered", "{:?}", attempt.error);
            assert_eq!(attempt.receipt_id.as_deref(), Some(receipt));
        }

        // The bot of one profile never serves a job of another.
        let stray = deliver(&main_lanes, &work_job, "stray", "a1").await;
        assert!(stray.is_err(), "{stray:?}");
        assert_eq!(main_bot.seen().len(), 1);
    }

    #[tokio::test]
    async fn cron_chat_replay() {
        let root = Root::new();
        let bot = Bot::new("main");
        let catalog = root.catalog("default", &bot, "111", Some(route("-1", None)));
        let job = root.job("default", PLATFORM, "");

        let first = deliver(&start(&catalog), &job, "once", "a1").await.unwrap();
        let again = deliver(&start(&catalog), &job, "once", "a1").await.unwrap();
        assert_eq!(first, r#"["main-1"]"#);
        assert_eq!(again, first);
        assert_eq!(bot.seen().len(), 1, "one provider call");

        let next = deliver(&start(&catalog), &job, "once", "a2").await.unwrap();
        assert_eq!(next, r#"["main-2"]"#, "another attempt is another message");
    }

    #[tokio::test]
    async fn cron_chat_replay_keeps_the_prefix_and_never_resends_a_doubtful_part() {
        let small = Limits {
            text: 4,
            ..Limits::default()
        };
        let root = Root::new();
        // The second part is lost on the way; the third is never tried.
        let bot = Bot::limited("main", small, &[None, Some("connection reset")]);
        let catalog = root.catalog("default", &bot, "111", Some(route("-1", None)));
        let job = root.job("default", PLATFORM, "");

        let lost = deliver(&start(&catalog), &job, "aaa bbb ccc", "a1")
            .await
            .expect_err("part two is lost");
        assert!(lost.contains("connection reset"), "{lost}");
        assert_eq!(bot.texts(), ["aaa ", "bbb "]);
        let retried = deliver(&start(&catalog), &job, "aaa bbb ccc", "a1")
            .await
            .expect_err("still doubtful");
        assert!(retried.contains("uncertain"), "{retried}");
        assert_eq!(bot.texts(), ["aaa ", "bbb "], "nothing is sent again");

        // A process that ended between two parts goes on after the first.
        let outbox = Outbox::new(
            catalog.registry.clone(),
            Mailbox::open(&catalog.profile.home).unwrap(),
        );
        let sent = serde_json::json!(["cron", PLATFORM, "111", "a2", 0]).to_string();
        assert!(outbox.mailbox.reserve(&sent, T0).unwrap());
        outbox
            .mailbox
            .settle(&sent, "delivered", Some("earlier"))
            .unwrap();
        let receipts = deliver(&start(&catalog), &job, "ddd eee fff", "a2")
            .await
            .unwrap();
        assert_eq!(receipts, r#"["earlier","main-3","main-4"]"#);
        assert_eq!(bot.texts()[2..], ["eee ", "fff"]);
    }

    #[tokio::test]
    async fn cron_chat_missing_home() {
        let root = Root::new();
        let (main_bot, work_bot) = (Bot::new("main"), Bot::new("work"));
        let main = root.catalog("default", &main_bot, "111", Some(route("-1", None)));
        let work = root.catalog("work", &work_bot, "222", None);
        let job = root.job("work", PLATFORM, "");

        let mut ticker =
            CronTicker::with_port(root.home("default"), None, Arc::new(Says("a report")))
                .with_profile_registries(BTreeMap::from([
                    (root.home("default").canonicalize().unwrap(), start(&main)),
                    (root.home("work").canonicalize().unwrap(), start(&work)),
                ]));
        ticker.tick_cycle_at(&at(T0 + 3600)).await;

        let attempt = root.only_attempt("work", &job);
        assert_eq!(attempt.status, "failed");
        let error = attempt.error.expect("the reason is recorded");
        assert!(error.contains("home channel"), "{error}");
        assert_eq!(attempt.receipt_id, None);
        assert!(
            !root.home("work").join("cron").join("output").exists(),
            "the output is not filed as a local success"
        );
        assert!(main_bot.seen().is_empty() && work_bot.seen().is_empty());
    }

    #[tokio::test]
    async fn cron_chat_home_is_the_live_one() {
        let root = Root::new();
        let bot = Bot::new("main");
        let catalog = root.catalog("default", &bot, "111", Some(route("-1", None)));
        let job = root.job("default", PLATFORM, "");
        let lanes = start(&catalog);
        let mailbox = Mailbox::open(&catalog.profile.home).unwrap();

        set_live_home(&mailbox, PLATFORM, "111", Some(&route("-5", Some("3")))).unwrap();
        deliver(&lanes, &job, "moved", "a1").await.unwrap();
        assert_eq!(bot.seen()[0].route, route("-5", Some("3")));

        // An explicit chat never borrows the topic of the home channel.
        let explicit = root.job("default", PLATFORM, "-5");
        deliver(&lanes, &explicit, "explicit", "a2").await.unwrap();
        assert_eq!(bot.seen()[1].route, route("-5", None));
    }

    #[tokio::test]
    async fn cron_chat_target_matrix() {
        let root = Root::new();
        let bot = Bot::telegram("main");
        let home = route("-8", Some("3"));
        let catalog = root.catalog("default", &bot, "111", Some(home.clone()));
        let lanes = start(&catalog);

        // Only a job that names no chat gets the home channel and its topic;
        // the chat of that home, named without a topic, is the plain chat.
        // `-8:7` is also how a job made in topic 7 of that chat is stored.
        for (index, (target, chat, thread)) in [
            ("", "-8", Some("3")),
            ("-8", "-8", None),
            ("-8:7", "-8", Some("7")),
            ("42", "42", None),
            ("@testchannel", "@testchannel", None),
        ]
        .into_iter()
        .enumerate()
        {
            let job = root.job("default", PLATFORM, target);
            deliver(&lanes, &job, "report", &format!("a{index}"))
                .await
                .expect(target);
            let sent = bot.seen().pop().unwrap().route;
            assert_eq!(
                (sent.chat.as_str(), sent.thread.as_deref()),
                (chat, thread),
                "{target:?}"
            );
        }

        let sent = bot.seen().len();
        for target in [
            "-8:",
            "-8:0",
            "-8:7:9",
            "0",
            "telegram",
            "42:Reports",
            "-8:Reports",
        ] {
            let job = root.job("default", PLATFORM, target);
            let refused = deliver(&lanes, &job, "report", "refused").await;
            assert!(refused.is_err(), "{target:?}: {refused:?}");
        }
        assert_eq!(bot.seen().len(), sent, "nothing went to a parent or home");
    }

    /// Before a bare platform meant its home channel, `telegram` was stored
    /// as a target of `local`. Such a job still only saves its output.
    #[tokio::test]
    async fn cron_chat_historical_local_target_is_not_reread() {
        let root = Root::new();
        let bot = Bot::telegram("main");
        let catalog = root.catalog("default", &bot, "111", Some(route("-8", None)));
        let job = root.job("default", "local", PLATFORM);
        let mut ticker =
            CronTicker::with_port(root.home("default"), None, Arc::new(Says("a report")))
                .with_profile_registries(BTreeMap::from([(
                    root.home("default").canonicalize().unwrap(),
                    start(&catalog),
                )]));
        ticker.tick_cycle_at(&at(T0 + 3600)).await;

        assert_eq!(root.only_attempt("default", &job).status, "delivered");
        assert!(root.home("default").join("cron").join("output").exists());
        assert!(bot.seen().is_empty(), "{:?}", bot.seen());
        let stored = CronReader::open(&root.home("default").join("cron.db"))
            .unwrap()
            .get_job(&job.id)
            .unwrap()
            .unwrap();
        assert_eq!(
            (stored.platform.as_str(), stored.target.as_str()),
            ("local", PLATFORM)
        );
    }

    #[tokio::test]
    async fn cron_chat_webhook_preserved() {
        let root = Root::new();
        let bot = Bot::new("main");
        let lanes = start(&root.catalog("default", &bot, "111", None));
        assert!(lanes.has_adapter(PLATFORM));
        let webhook = lanes
            .adapter_for(WEBHOOK_PLATFORM)
            .expect("the webhook lane stays");
        let job = root.job("default", WEBHOOK_PLATFORM, "http://127.0.0.1:9/hook");
        let refused = webhook.deliver(&job, "text", "a1").await.unwrap_err();
        assert!(
            refused.contains("must use https"),
            "behind the default guard: {refused}"
        );
    }

    #[tokio::test]
    async fn cron_chat_refusals_send_nothing() {
        let root = Root::new();
        let bot = Bot::new("main");
        let catalog = root.catalog("default", &bot, "111", Some(route("-1", None)));
        let lanes = start(&catalog);
        let job = root.job("default", PLATFORM, "-9");
        let mut other_platform = job.clone();
        other_platform.platform = "Telegram".to_owned();
        let mut unknown = job.clone();
        unknown.id = "0123456789ab".to_owned();
        let mut blank_target = job.clone();
        blank_target.target = "  ".to_owned();

        for (case, job, text, attempt) in [
            ("another platform", &other_platform, "text", "a1"),
            ("a job this profile does not have", &unknown, "text", "a1"),
            ("a blank target", &blank_target, "text", "a1"),
            ("no attempt", &job, "text", ""),
            ("a blank attempt", &job, "text", " "),
            ("no text", &job, "", "a1"),
            ("blank text", &job, " \n", "a1"),
            ("suppressed text", &job, "[SILENT]", "a1"),
            ("a declared failure", &job, "[CRON_FAILURE]\nno key", "a1"),
        ] {
            let result = deliver(&lanes, job, text, attempt).await;
            assert!(result.is_err(), "{case}: {result:?}");
        }
        assert!(bot.seen().is_empty(), "{:?}", bot.seen());
        // Nothing was reserved either: the same attempt still goes out.
        deliver(&lanes, &job, "text", "a1").await.unwrap();
        assert_eq!(bot.chats(), ["-9"]);
    }

    /// An outbox that records or sends for another profile is refused.
    #[tokio::test]
    async fn cron_chat_outbox_of_another_profile_is_refused() {
        let root = Root::new();
        let (main_bot, work_bot) = (Bot::new("main"), Bot::new("work"));
        let main = root.catalog("default", &main_bot, "111", Some(route("-1", None)));
        let work = root.catalog("work", &work_bot, "222", Some(route("-2", None)));
        let job = root.job("work", PLATFORM, "");
        let mailbox = |name: &str| Mailbox::open(&root.home(name)).unwrap();

        for out in [
            Outbox::new(main.registry.clone(), mailbox("work")),
            Outbox::new(work.registry.clone(), mailbox("default")),
        ] {
            let result = deliver(&registry_for(&work, out), &job, "text", "a1").await;
            assert!(result.is_err(), "{result:?}");
        }
        assert!(main_bot.seen().is_empty() && work_bot.seen().is_empty());
    }

    #[tokio::test]
    async fn cron_chat_long_output_goes_in_parts_or_as_a_file() {
        let capped = Limits {
            text: 4,
            max_parts: Some(2),
            ..Limits::default()
        };
        let root = Root::new();
        let bot = Bot::limited("main", capped, &[]);
        let catalog = root.catalog("default", &bot, "111", Some(route("-1", None)));
        let job = root.job("default", PLATFORM, "");
        let lanes = start(&catalog);

        let parts = deliver(&lanes, &job, "aaa bbb", "a1").await.unwrap();
        assert_eq!(parts, r#"["main-1","main-2"]"#);
        assert_eq!(bot.texts(), ["aaa ", "bbb"]);

        let file = deliver(&lanes, &job, "aaa bbb ccc", "a2").await.unwrap();
        assert_eq!(file, r#"["main-3"]"#);
        let upload = &bot.seen()[2];
        assert_eq!(upload.text, "aaa bbb ccc");
        assert_eq!(upload.file_name.as_deref(), Some("response.md"));
        assert_eq!(upload.reply_to, None);
    }

    #[tokio::test]
    async fn cron_chat_isolated() {
        const DEFAULT_KEY: &str = "default-only-process-key";
        let root = Root::new();
        let (default, work) = (root.home("default"), root.home("work"));
        let port = DaemonCronTurnPort::new(
            &default,
            None,
            Arc::new(ProcessEnvSnapshot::from_vars([
                ("OPENAI_API_KEY", DEFAULT_KEY),
                // Nothing listens there, so a leaked key goes nowhere.
                ("HERMES_LLM_BASE_URL", "http://127.0.0.1:9/v1"),
            ])),
        );
        let unpinned = CronTurnOverrides {
            model: None,
            provider: None,
            base_url: None,
            reasoning_effort: Ok(None),
        };
        let pinned = CronTurnOverrides {
            model: Some("gpt-pinned".to_owned()),
            provider: Some("openai".to_owned()),
            base_url: None,
            reasoning_effort: Ok(None),
        };

        for pins in [&unpinned, &pinned] {
            port.preflight_with_overrides(&default, pins)
                .await
                .expect("the default profile has the process key");
            let refused = port
                .preflight_with_overrides(&work, pins)
                .await
                .expect_err("a named profile has no key");
            assert!(refused.contains("OPENAI_API_KEY"), "{refused}");
            let refused = port
                .run_turn_with_overrides(&work, "cron-job-a1", "prompt", pins)
                .await
                .expect_err("no turn without a key");
            assert!(refused.contains("OPENAI_API_KEY"), "{refused}");
            assert!(!refused.contains(DEFAULT_KEY), "{refused}");
        }

        std::fs::write(work.join(".env"), "OPENAI_API_KEY=work-file-key\n").unwrap();
        for pins in [&unpinned, &pinned] {
            port.preflight_with_overrides(&work, pins)
                .await
                .expect("its own file still serves a named profile");
        }
    }

    /// Token of the `work` bot in the manual-run tests.
    const WORK_TOKEN: &str = "222:work-bot";
    /// Config key through which a test profile names its Bot API stub.
    const STUB_API: &str = "stub_api";

    /// The real Telegram factory, with its adapter aimed at the stub Bot
    /// API the profile's config names, in the same intake mode.
    fn stub_telegram(boot: &Boot<'_>) -> Result<Option<Binding>, &'static str> {
        let Some(mut binding) = crate::platforms::telegram::build(boot)? else {
            return Ok(None);
        };
        let secret = |key: &str| boot.secrets.get(key).map(str::to_owned);
        let mut config = TelegramConfig::new(secret("TELEGRAM_BOT_TOKEN").unwrap())
            .with_base_url(boot.config[STUB_API].as_str().expect("a stub API"))
            .with_intake(secret("TELEGRAM_WEBHOOK_URL"), false, Vec::new());
        if let Some(hook) = secret("TELEGRAM_WEBHOOK_SECRET") {
            config = config.with_webhook_secret(hook);
        }
        binding.adapter = Arc::new(TelegramAdapter::new(config).unwrap());
        Ok(Some(binding))
    }

    const STUB_FACTORIES: &[(&str, Factory)] = &[(PLATFORM, stub_telegram)];

    /// A Bot API that answers every call with `answer` and records its
    /// path and body.
    struct Api {
        url: String,
        calls: Arc<Mutex<Vec<(String, serde_json::Value)>>>,
    }

    impl Api {
        async fn answering(answer: serde_json::Value) -> Self {
            let calls: Arc<Mutex<Vec<(String, serde_json::Value)>>> = Arc::default();
            let seen = calls.clone();
            let app = axum::Router::new().fallback(
                move |uri: axum::http::Uri, axum::Json(body): axum::Json<serde_json::Value>| {
                    seen.lock().unwrap().push((uri.path().to_owned(), body));
                    std::future::ready(axum::Json(answer.clone()))
                },
            );
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}", listener.local_addr().unwrap());
            tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            Self { url, calls }
        }

        async fn ok() -> Self {
            Self::answering(serde_json::json!({"ok": true, "result": {"message_id": 7}})).await
        }

        fn calls(&self) -> Vec<(String, serde_json::Value)> {
            self.calls.lock().unwrap().clone()
        }

        fn paths(&self) -> Vec<String> {
            self.calls().into_iter().map(|(path, _)| path).collect()
        }
    }

    /// Port that records the prompt of every turn it runs.
    #[derive(Default)]
    struct Turns(Mutex<Vec<String>>);

    #[async_trait]
    impl CronTurnPort for Turns {
        async fn assemble(
            &self,
            _home: &Path,
            job: &Job,
            extra: Option<&str>,
        ) -> Result<String, String> {
            Ok(format!("{}|{}", job.payload, extra.unwrap_or("-")))
        }
        async fn run_turn(
            &self,
            _home: &Path,
            _session_id: &str,
            prompt: &str,
        ) -> Result<String, String> {
            self.0.lock().unwrap().push(prompt.to_owned());
            Ok("the report".to_owned())
        }
    }

    impl Root {
        /// Write the `.env` of profile `name` and point its config at `api`.
        fn configure(&self, name: &str, api: &str, env: &str) {
            let home = self.home(name);
            std::fs::write(home.join(".env"), env).unwrap();
            std::fs::write(home.join("config.yaml"), format!("{STUB_API}: {api}\n")).unwrap();
        }

        fn attempts(&self, name: &str, job: &Job) -> Vec<Attempt> {
            CronStore::open(&self.home(name).join("cron.db"))
                .unwrap()
                .list_attempts(&job.id)
                .unwrap()
        }

        /// A manual run of `job` from the profile at `home`, over the stub
        /// Bot API and `turns`.
        async fn run(
            &self,
            home: &Path,
            job: &Job,
            extra: Option<&str>,
            turns: &Arc<Turns>,
        ) -> Result<ManualRunOutcome, ManualRunRefusal> {
            let env = ProcessEnvSnapshot::default();
            let root = self.home("default");
            let lanes =
                send_only_lanes(&root, None, &env, home, &job.platform, STUB_FACTORIES).await?;
            run_through(turns.clone(), lanes, home, job, extra, &at(T0 + 5)).await
        }
    }

    #[tokio::test]
    async fn manual_chat() {
        let root = Root::new();
        let api = Api::ok().await;
        root.configure(
            "default",
            &api.url,
            "TELEGRAM_BOT_TOKEN=111:main-bot\nTELEGRAM_HOME_CHANNEL=-1\n",
        );
        root.configure(
            "work",
            &api.url,
            &format!(
                "TELEGRAM_BOT_TOKEN={WORK_TOKEN}\nTELEGRAM_HOME_CHANNEL=-2\n\
                 TELEGRAM_HOME_CHANNEL_THREAD_ID=9\n"
            ),
        );
        let job = root.job("work", PLATFORM, "");
        let turns = Arc::new(Turns::default());

        let outcome = root
            .run(&root.home("work"), &job, Some("be brief"), &turns)
            .await
            .unwrap();

        assert!(outcome.success, "{:?}", outcome.error);
        assert_eq!(outcome.output.as_deref(), Some("the report"));
        assert_eq!(outcome.delivery_file, None, "nothing is filed locally");
        assert_eq!(*turns.0.lock().unwrap(), ["due job|be brief"]);
        let calls = api.calls();
        assert_eq!(calls.len(), 1, "{calls:?}");
        let (path, body) = &calls[0];
        assert_eq!(path, &format!("/bot{WORK_TOKEN}/sendMessage"));
        assert_eq!(body["text"], "the report");
        assert_eq!(body["message_thread_id"], 9);
        assert_eq!(
            body["chat_id"].to_string().trim_matches('"'),
            "-2",
            "{body}"
        );
        let attempt = root.only_attempt("work", &job);
        assert_eq!(attempt.status, "delivered", "{:?}", attempt.error);
        assert_eq!(attempt.receipt_id.as_deref(), Some(r#"["7"]"#));
        assert_eq!(attempt.id, outcome.attempt_id);
    }

    /// A delivery the provider refuses is the result of the one run.
    #[tokio::test]
    async fn manual_chat_failed_delivery_runs_once() {
        let root = Root::new();
        let api = Api::answering(serde_json::json!({
            "ok": false, "error_code": 403, "description": "Forbidden: bot was kicked"
        }))
        .await;
        root.configure(
            "work",
            &api.url,
            &format!("TELEGRAM_BOT_TOKEN={WORK_TOKEN}\n"),
        );
        let job = root.job("work", PLATFORM, "-9");
        let turns = Arc::new(Turns::default());

        let outcome = root
            .run(&root.home("work"), &job, None, &turns)
            .await
            .unwrap();

        assert!(!outcome.success);
        let error = outcome.error.expect("the reason is returned");
        assert!(error.contains("bot was kicked"), "{error}");
        assert!(!error.contains(WORK_TOKEN), "{error}");
        assert_eq!(turns.0.lock().unwrap().len(), 1);
        assert_eq!(api.calls().len(), 1);
        assert_eq!(root.only_attempt("work", &job).status, "failed");
        assert!(!root.home("work").join("cron").join("output").exists());
    }

    #[tokio::test]
    async fn manual_chat_unconfigured() {
        let root = Root::new();
        let api = Api::ok().await;
        let main_env = "TELEGRAM_BOT_TOKEN=111:main-bot\nTELEGRAM_HOME_CHANNEL=-1\n";
        root.configure("default", &api.url, main_env);
        let work = root.home("work");
        let job = root.job("work", PLATFORM, "-9");
        let turns = Arc::new(Turns::default());
        let token = format!("TELEGRAM_BOT_TOKEN={WORK_TOKEN}\n");

        for (case, env, config) in [
            ("no bot", "", String::new()),
            (
                "disabled",
                token.as_str(),
                "platforms:\n  telegram:\n    enabled: false\n".to_owned(),
            ),
            (
                "a malformed token",
                "TELEGRAM_BOT_TOKEN=s3cret\n",
                String::new(),
            ),
            ("an unreadable config", token.as_str(), "a: [".to_owned()),
        ] {
            std::fs::write(work.join(".env"), env).unwrap();
            std::fs::write(work.join("config.yaml"), config).unwrap();
            let refusal = root.run(&work, &job, None, &turns).await.unwrap_err();
            let ManualRunRefusal::NotWired(why) = refusal else {
                panic!("{case}: {refusal:?}");
            };
            assert!(why.contains("'work'"), "{case}: {why}");
            assert!(!why.contains("s3cret"), "{case}: {why}");
        }

        // A home that is no profile here never borrows the default bot.
        let gone = root.home("gone");
        let stranger = tempfile::tempdir().unwrap();
        for home in [gone.as_path(), stranger.path()] {
            let refusal = root.run(home, &job, None, &turns).await.unwrap_err();
            assert!(
                matches!(refusal, ManualRunRefusal::NotWired(_)),
                "{refusal:?}"
            );
        }
        assert!(!gone.exists());

        // Other lanes are not this one's to run.
        root.configure("work", &api.url, &token);
        for platform in ["local", WEBHOOK_PLATFORM] {
            let other = root.job("work", platform, "");
            let refusal = root.run(&work, &other, None, &turns).await.unwrap_err();
            assert!(
                matches!(refusal, ManualRunRefusal::NotWired(_)),
                "{refusal:?}"
            );
            assert!(root.attempts("work", &other).is_empty());
        }

        assert!(turns.0.lock().unwrap().is_empty(), "no model call");
        assert!(api.calls().is_empty(), "{:?}", api.paths());
        assert!(root.attempts("work", &job).is_empty(), "nothing is claimed");
        assert!(!work.join("messaging.db").exists(), "nothing is created");
    }

    /// The production entry point: the bot is checked before the provider
    /// key, and neither comes from the default profile's environment.
    #[tokio::test]
    async fn manual_chat_production_refusals_claim_nothing() {
        let root = Root::new();
        let work = root.home("work");
        let job = root.job("work", PLATFORM, "-9");
        let env = Arc::new(ProcessEnvSnapshot::from_vars([
            ("TELEGRAM_BOT_TOKEN", "111:main-bot"),
            ("OPENAI_API_KEY", "default-only-process-key"),
        ]));
        let now = at(T0 + 5);
        let run = || run_manual_chat(root.dir.path(), None, env.clone(), &work, &job, None, &now);

        let refusal = run().await.unwrap_err();
        assert!(
            matches!(refusal, ManualRunRefusal::NotWired(_)),
            "{refusal:?}"
        );

        std::fs::write(
            work.join(".env"),
            format!("TELEGRAM_BOT_TOKEN={WORK_TOKEN}\n"),
        )
        .unwrap();
        let refusal = run().await.unwrap_err();
        let ManualRunRefusal::Preflight(why) = refusal else {
            panic!("{refusal:?}");
        };
        assert!(why.contains("OPENAI_API_KEY"), "{why}");
        assert!(root.attempts("work", &job).is_empty());
    }

    /// Beside a running daemon a manual run only sends: how the bot takes
    /// updates and what the mailbox holds stay as the daemon left them.
    #[tokio::test]
    async fn manual_chat_no_poll() {
        for intake in [
            "",
            "TELEGRAM_WEBHOOK_URL=https://hooks.example/webhooks/telegram/work\n\
             TELEGRAM_WEBHOOK_SECRET=hook-secret\n",
        ] {
            let root = Root::new();
            let api = Api::ok().await;
            let work = root.home("work");
            root.configure(
                "work",
                &api.url,
                &format!("TELEGRAM_BOT_TOKEN={WORK_TOKEN}\nTELEGRAM_HOME_CHANNEL=-2\n{intake}"),
            );
            // The daemon is sending something, and `/sethome` moved the home.
            let mailbox = Mailbox::open(&work).unwrap();
            assert!(mailbox.reserve("in flight", T0).unwrap());
            set_live_home(&mailbox, PLATFORM, "222", Some(&route("-5", None))).unwrap();
            let job = root.job("work", PLATFORM, "");

            let outcome = root
                .run(&work, &job, None, &Arc::new(Turns::default()))
                .await
                .unwrap();
            assert!(outcome.success, "{:?}", outcome.error);

            // Neither getUpdates, setWebhook, deleteWebhook nor getMe.
            assert_eq!(
                api.paths(),
                [format!("/bot{WORK_TOKEN}/sendMessage")],
                "{intake:?}"
            );
            assert_eq!(
                api.calls()[0].1["chat_id"].to_string().trim_matches('"'),
                "-5"
            );
            assert_eq!(
                mailbox.send_state("in flight").unwrap(),
                Some(("sending".to_owned(), None)),
                "the daemon's own send is not recovered under it"
            );
            assert_eq!(
                effective_home_channel(&mailbox, PLATFORM, "222", None).unwrap(),
                Some(route("-5", None))
            );
        }
    }
}
