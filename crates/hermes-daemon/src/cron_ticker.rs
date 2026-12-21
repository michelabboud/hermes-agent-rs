//! Cron ticker: drives REAL agent turns for due jobs on a 60 s
//! cadence, per profile, until shutdown.
//!
//! Each cycle re-enumerates profiles under the effective root
//! (new profiles pick up on the next cycle), skips profiles with
//! no `cron.db`, and ticks each remaining profile through
//! [`hermes_cron::AgentCronRunner`] with the production
//! [`DaemonCronTurnPort`]: skill preload + tiered prompt scan
//! before any claim, a real deny-prompt-gated turn in session
//! `cron-{job}-{attempt}`, local output saved under
//! `<home>/cron/output/<job>/<ts>-<attempt>.md`. A corrupt `cron.db` or a
//! missing provider key skips only that profile (warned once per
//! home per process); missing keys burn no attempts because the
//! port preflight runs before any claim.
//!
//! Python-live diversion: [`effective_home`] applies the same
//! rule as the CLI before anything opens a database — a home
//! resolving onto `~/.hermes` diverts to the sibling
//! `~/.hermes-rs`; ambiguous diversion refuses ticking entirely
//! (the caller logs a startup warning and serves without a
//! ticker) rather than ever opening the Python DB.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use hermes_cron::{
    AgentCronRunner, CronDeliveryRegistry, CronTurnOverrides, CronTurnPort, Job as CronJob,
    TICK_INTERVAL_SECS, WEBHOOK_PLATFORM,
};
use jiff::ZonedDateTime as Zoned;

use crate::ShutdownReceiver;
use crate::platforms::isolated_secrets;

/// One enumerated profile home for a tick cycle.
#[derive(Debug, Clone)]
pub struct ProfileInfo {
    pub name: String,
    pub home: PathBuf,
    pub root: PathBuf,
    /// Python-live root to read model/.env/skills config from
    /// (default profile only, when diverted); never opened as a DB.
    pub python_root: Option<PathBuf>,
}

impl ProfileInfo {
    /// Skills roots in preload order (profile, effective root,
    /// Python root when diverted), deduplicated — mirroring the
    /// CLI's chat-context roots.
    pub fn skills_roots(&self) -> Vec<PathBuf> {
        let mut roots = vec![self.home.join("skills"), self.root.join("skills")];
        if let Some(python_root) = &self.python_root {
            roots.push(python_root.join("skills"));
        }
        roots.dedup();
        roots
    }

    /// This profile's secret snapshot against the daemon's
    /// captured-once process env: the profile `.env` (then the
    /// Python home's, when diverted) under the captured env. The
    /// `.env` files are re-read per call (key rotation applies on
    /// the next tick); process env is never mutated, so profiles
    /// ticked in this one process can never inherit each other's
    /// keys or endpoints.
    pub fn secrets(
        &self,
        env: &hermes_agent::turn_factory::ProcessEnvSnapshot,
    ) -> hermes_agent::turn_factory::ProfileSecrets {
        hermes_agent::turn_factory::ProfileSecrets::load(
            env,
            &self.home,
            self.python_root.as_deref(),
        )
    }
}

/// Enumerate `default` plus every valid named profile directory
/// under `<root>/profiles/`, sorted by name (dashboard parity).
///
/// Symlink discipline: every directory is canonicalized before it
/// is trusted. The `profiles/` directory itself is a trusted root
/// only when it canonicalizes to exactly
/// `<canonical root>/profiles` — a symlinked `profiles/` pointing
/// elsewhere skips every named profile (with a warning), never
/// trusting the link target as an enumeration root. A named
/// profile whose canonical dir cannot be established, or does not
/// land exactly under that canonical `profiles/` root, is skipped
/// with a warning — a symlinked profile dir aliasing a home
/// outside the root (including the Python live home) never reaches
/// a store open. The default profile is likewise skipped when the
/// canonical root resolves onto the Python-live shape; otherwise
/// it stays allowed and its `cron.db` open passes the store
/// guard's own canonical/nlink checks. Included homes keep their
/// lexical paths; canonicalization is validation only.
pub fn enumerate_profiles(root: &Path, python_root: Option<&Path>) -> Vec<ProfileInfo> {
    let mut profiles: Vec<ProfileInfo> = Vec::new();
    let canonical_root = root.canonicalize().ok();
    let default_is_python_live = canonical_root
        .as_deref()
        .is_some_and(|cr| is_python_live_shape(&cr.join("state.db")));
    if default_is_python_live {
        eprintln!(
            "hermes-agent gateway: warning: skipping profile 'default' at {}: \
             it resolves onto the Python live home; scheduled work there would open the Python database",
            root.display()
        );
    } else {
        profiles.push(ProfileInfo {
            name: "default".to_owned(),
            home: root.to_path_buf(),
            root: root.to_path_buf(),
            python_root: python_root.map(Path::to_path_buf),
        });
    }
    if let Ok(entries) = std::fs::read_dir(root.join("profiles")) {
        // Trusted-root rule: the canonical profiles root is derived
        // from the canonical daemon root, never from canonicalizing
        // the supplied `profiles/` path itself (that would trust a
        // symlinked `profiles/` as its own enumeration root).
        let expected_profiles_root = canonical_root.as_deref().map(|cr| cr.join("profiles"));
        let canonical_profiles = expected_profiles_root
            .as_deref()
            .and_then(|p| p.canonicalize().ok());
        let profiles_root_trusted = matches!(
            (&expected_profiles_root, &canonical_profiles),
            (Some(expected), Some(actual)) if expected == actual
        );
        if !profiles_root_trusted {
            eprintln!(
                "hermes-agent gateway: warning: skipping all named profiles under {}: \
                 the profiles directory does not canonicalize to the expected trusted \
                 root {} (it resolves to {}); refusing to enumerate through a \
                 symlinked profiles root",
                root.join("profiles").display(),
                expected_profiles_root
                    .as_deref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| "<unresolvable>".to_owned()),
                canonical_profiles
                    .as_deref()
                    .map(|p| p.display().to_string())
                    .unwrap_or_else(|| "<unresolvable>".to_owned())
            );
            return profiles;
        }
        let mut names: Vec<String> = entries
            .flatten()
            .filter(|e| e.path().is_dir())
            .filter_map(|e| e.file_name().into_string().ok())
            .filter(|name| hermes_home::validate_profile_name(name).is_ok())
            .collect();
        names.sort();
        for name in names {
            let home = root.join("profiles").join(&name);
            match (canonical_profiles.as_deref(), home.canonicalize()) {
                (Some(expected_root), Ok(canonical)) if canonical == expected_root.join(&name) => {
                    profiles.push(ProfileInfo {
                        home,
                        name,
                        root: root.to_path_buf(),
                        python_root: None,
                    });
                }
                (Some(expected_root), Ok(canonical)) => {
                    eprintln!(
                        "hermes-agent gateway: warning: skipping profile '{name}' at {}: \
                         it resolves to {}, outside the profile root {}; \
                         refusing to tick a symlinked alias home",
                        home.display(),
                        canonical.display(),
                        expected_root.display()
                    );
                }
                (_, Err(source)) => {
                    eprintln!(
                        "hermes-agent gateway: warning: skipping profile '{name}' at {}: \
                         its directory cannot be resolved ({source})",
                        home.display()
                    );
                }
                (None, Ok(_)) => {
                    eprintln!(
                        "hermes-agent gateway: warning: skipping profile '{name}' at {}: \
                         the canonical profile root cannot be established",
                        home.display()
                    );
                }
            }
        }
    }
    profiles
}

/// Whether `path` has the Python-live shape (a `.hermes`
/// component immediately followed by `state.db`), mirroring the
/// CLI/store guard.
fn is_python_live_shape(path: &Path) -> bool {
    let mut components = path.components().peekable();
    while let Some(component) = components.next() {
        if component.as_os_str() == ".hermes"
            && let Some(next) = components.next()
            && next.as_os_str() == "state.db"
        {
            return true;
        }
    }
    false
}

/// Resolve the effective Rust home for the daemon: divert a
/// Python-live home to the sibling `.hermes-rs` root (returning
/// both), pass Rust-owned homes through untouched, and refuse
/// when diversion is ambiguous (no parent to derive the sibling
/// from, or the sibling would be the home itself).
pub fn effective_home(home: &Path) -> Result<(PathBuf, Option<PathBuf>), String> {
    if !is_python_live_shape(&home.join("state.db")) {
        return Ok((home.to_path_buf(), None));
    }
    let Some(parent) = home.parent() else {
        return Err(format!(
            "refusing to open Python live database at {} and cannot derive a Rust-owned sibling home",
            home.join("state.db").display()
        ));
    };
    let diverted = parent.join(".hermes-rs");
    if diverted == home {
        return Err(format!(
            "refusing to open Python live database at {} (diversion would not change the home)",
            home.join("state.db").display()
        ));
    }
    Ok((diverted, Some(home.to_path_buf())))
}

/// Production [`CronTurnPort`]: assembly via the shared
/// extracted skill-preload + tiered scan, turns via the shared
/// extracted one-turn runner (real transport, core registry,
/// deny-prompt gate). Holds the profile map for the cycle it
/// was built in; a home absent from the trusted enumeration
/// (a rejected alias, or a home outside this daemon root) is
/// refused in every port method — there is no synthesized
/// fallback profile, so the dashboard trigger path cannot reach
/// a rejected alias through this port.
pub struct DaemonCronTurnPort {
    profiles: HashMap<PathBuf, ProfileInfo>,
    /// Process env captured once at daemon startup. It feeds the
    /// turns and preflights of the default profile only
    /// ([`isolated_secrets`]).
    env_snapshot: Arc<hermes_agent::turn_factory::ProcessEnvSnapshot>,
}

impl DaemonCronTurnPort {
    pub fn new(
        root: &Path,
        python_root: Option<&Path>,
        env_snapshot: Arc<hermes_agent::turn_factory::ProcessEnvSnapshot>,
    ) -> Self {
        let profiles = enumerate_profiles(root, python_root)
            .into_iter()
            .map(|info| (info.home.clone(), info))
            .collect();
        Self {
            profiles,
            env_snapshot,
        }
    }

    fn info_for(&self, home: &Path) -> Option<ProfileInfo> {
        self.profiles.get(home).cloned()
    }

    /// Profile secrets with the job's model/provider/base-url pins
    /// applied (Wave 11.4 B6-9): the pins win over every layer, and the
    /// layers below them are those of [`isolated_secrets`], exactly as
    /// an unpinned turn resolves. For the default profile the captured
    /// process env is rebuilt pair-by-pair from the public captured-key
    /// list; a named profile starts from no pairs, and reads no Python
    /// home, so only its own `.env` lies under the pins. The model
    /// pin lands in `HERMES_LLM_MODEL`, which `resolve_chat_model`
    /// reads first; a provider pin selects the wire and leaves the
    /// model id as stored, because a relay receives that id verbatim;
    /// a base-url pin lands in `HERMES_LLM_BASE_URL` (OpenAI-wire
    /// endpoint, upstream semantics). No process env is mutated and
    /// no other profile's values can leak into the pinned view.
    fn pinned_secrets(
        &self,
        info: &ProfileInfo,
        overrides: &CronTurnOverrides,
    ) -> hermes_agent::turn_factory::ProfileSecrets {
        use hermes_agent::turn_factory::{CAPTURED_ENV_KEYS, ProcessEnvSnapshot, ProfileSecrets};
        let is_default = info.name == hermes_home::DEFAULT_PROFILE;
        let python_root = info.python_root.as_deref().filter(|_| is_default);
        let mut pairs: Vec<(String, String)> = Vec::new();
        if is_default {
            pairs.extend(CAPTURED_ENV_KEYS.iter().filter_map(|key| {
                self.env_snapshot
                    .get(key)
                    .map(|v| ((*key).to_owned(), v.to_owned()))
            }));
        }
        let set_pair = |pairs: &mut Vec<(String, String)>, key: &str, value: &str| {
            if let Some(slot) = pairs.iter_mut().find(|(k, _)| k == key) {
                slot.1 = value.to_owned();
            } else {
                pairs.push((key.to_owned(), value.to_owned()));
            }
        };
        if let Some(base_url) = overrides
            .base_url
            .as_deref()
            .filter(|s| !s.trim().is_empty())
        {
            set_pair(&mut pairs, "HERMES_LLM_BASE_URL", base_url.trim());
        }
        // Only providers this build can route are carried apart from the model id.
        // Other names keep prefixing it, for the configured endpoint to interpret.
        let native_provider = overrides
            .provider
            .as_deref()
            .and_then(hermes_llm::native_provider_slug);
        let pinned_model: Option<String> =
            match (overrides.provider.as_deref(), overrides.model.as_deref()) {
                (_, Some(model)) if native_provider.is_some() || model.contains('/') => {
                    Some(model.to_owned())
                }
                (Some(provider), Some(model)) => Some(format!("{provider}/{model}")),
                (None, Some(model)) => Some(model.to_owned()),
                (Some(provider), None) if native_provider.is_none() => {
                    let base = isolated_secrets(info, &self.env_snapshot);
                    let resolved = hermes_agent::turn_factory::resolve_chat_model(
                        &info.home,
                        python_root,
                        &base,
                    );
                    Some(if resolved.contains('/') {
                        resolved
                    } else {
                        format!("{provider}/{resolved}")
                    })
                }
                (_, None) => None,
            };
        if let Some(model) = pinned_model {
            set_pair(&mut pairs, "HERMES_LLM_MODEL", &model);
        }
        let snapshot = ProcessEnvSnapshot::from_vars(pairs);
        // The reasoning pin rides the profile-confined secrets, not
        // the process environment: turn assembly reads it from the
        // private pin before profile config.
        ProfileSecrets::load(&snapshot, &info.home, python_root)
            .with_provider_pin(native_provider)
            .with_base_url_pin(overrides.base_url.as_deref())
            .with_reasoning_effort_pin(overrides.reasoning_effort.as_deref())
    }

    /// Refusal for a home outside the trusted enumeration: the
    /// dashboard trigger (and any other caller) must not reach a
    /// rejected alias by asking this port about an unlisted home.
    fn untrusted_refusal(home: &Path) -> String {
        format!(
            "refusing cron turn for profile home {}: it is not in the trusted profile \
             enumeration for this daemon root (rejected alias or unknown home); \
             no profile config, skills, or database was opened through a fallback",
            home.display()
        )
    }
}

#[async_trait::async_trait]
impl CronTurnPort for DaemonCronTurnPort {
    async fn assemble(
        &self,
        home: &Path,
        job: &CronJob,
        extra_prompt: Option<&str>,
    ) -> Result<String, String> {
        let Some(info) = self.info_for(home) else {
            return Err(Self::untrusted_refusal(home));
        };
        let assembled = hermes_agent::turn_factory::assemble_cron_prompt(
            job,
            &info.skills_roots(),
            extra_prompt,
        )?;
        hermes_cron::scan_assembled_cron_prompt(&assembled, !job.skills.is_empty())
    }

    async fn run_turn(
        &self,
        home: &Path,
        session_id: &str,
        prompt: &str,
    ) -> Result<String, String> {
        let Some(info) = self.info_for(home) else {
            return Err(Self::untrusted_refusal(home));
        };
        let secrets = isolated_secrets(&info, &self.env_snapshot);
        hermes_agent::turn_factory::run_cron_turn(
            &info.home,
            &info.name,
            info.python_root.as_deref(),
            &secrets,
            &info.skills_roots(),
            session_id,
            prompt,
        )
        .await
    }

    async fn preflight(&self, home: &Path) -> Result<(), String> {
        let Some(info) = self.info_for(home) else {
            return Err(Self::untrusted_refusal(home));
        };
        let secrets = isolated_secrets(&info, &self.env_snapshot);
        hermes_agent::turn_factory::cron_preflight(
            &info.home,
            info.python_root.as_deref(),
            &secrets,
        )
    }

    async fn run_turn_with_overrides(
        &self,
        home: &Path,
        session_id: &str,
        prompt: &str,
        overrides: &CronTurnOverrides,
    ) -> Result<String, String> {
        if overrides.is_empty() {
            return self.run_turn(home, session_id, prompt).await;
        }
        let Some(info) = self.info_for(home) else {
            return Err(Self::untrusted_refusal(home));
        };
        let secrets = self.pinned_secrets(&info, overrides);
        hermes_agent::turn_factory::run_cron_turn(
            &info.home,
            &info.name,
            info.python_root.as_deref(),
            &secrets,
            &info.skills_roots(),
            session_id,
            prompt,
        )
        .await
    }

    async fn preflight_with_overrides(
        &self,
        home: &Path,
        overrides: &CronTurnOverrides,
    ) -> Result<(), String> {
        if overrides.is_empty() {
            return self.preflight(home).await;
        }
        let Some(info) = self.info_for(home) else {
            return Err(Self::untrusted_refusal(home));
        };
        let secrets = self.pinned_secrets(&info, overrides);
        hermes_agent::turn_factory::cron_preflight(
            &info.home,
            info.python_root.as_deref(),
            &secrets,
        )
    }
}

/// Build the production port over a fresh profile enumeration,
/// resolving every profile against `env_snapshot` (captured once
/// at daemon startup by the caller).
pub fn production_port(
    root: &Path,
    python_root: Option<&Path>,
    env_snapshot: Arc<hermes_agent::turn_factory::ProcessEnvSnapshot>,
) -> Arc<dyn CronTurnPort> {
    Arc::new(DaemonCronTurnPort::new(root, python_root, env_snapshot))
}

/// The 60 s ticker over every profile under one effective root.
pub struct CronTicker {
    root: PathBuf,
    python_root: Option<PathBuf>,
    /// Process env captured once (at daemon startup in
    /// production); handed to every per-cycle production port.
    env_snapshot: Arc<hermes_agent::turn_factory::ProcessEnvSnapshot>,
    /// Injected port (tests); `None` rebuilds the production
    /// port per cycle so new profiles resolve skills roots.
    port_override: Option<Arc<dyn CronTurnPort>>,
    /// Injected clock (tests); `None` stamps each profile from
    /// the cycle instant advanced by the real elapsed cycle time,
    /// so a later profile's leases are never part-expired by the
    /// profiles ticked before it. Called once per profile at the
    /// start of its tick.
    now_fn: Option<Arc<dyn Fn() -> Zoned + Send + Sync>>,
    /// Delivery-lane registry for non-local jobs (production: the
    /// real webhook adapter behind the default SSRF guard; platform
    /// adapters are registered by integration over gateway adapters).
    /// `None` (tests) leaves every non-local platform unwired, which
    /// settles failed honestly before any turn.
    delivery_registry: Option<Arc<CronDeliveryRegistry>>,
    /// Delivery lanes per canonical profile home, when boot built them.
    /// `None` gives every profile [`Self::delivery_registry`].
    profile_registries: Option<BTreeMap<PathBuf, Arc<CronDeliveryRegistry>>>,
    runner_owner: String,
    /// Homes already warned about in this process (missing key
    /// or corrupt store): one line per home, never per cycle.
    warned: HashSet<PathBuf>,
}

impl CronTicker {
    /// Production ticker (real agent-turn port, rebuilt per cycle),
    /// capturing the process env at construction.
    pub fn production(root: PathBuf, python_root: Option<PathBuf>) -> Self {
        Self::production_with_env_snapshot(
            root,
            python_root,
            Arc::new(hermes_agent::turn_factory::ProcessEnvSnapshot::capture()),
        )
    }

    /// Production ticker over a process-env snapshot captured once
    /// by the caller (daemon startup, shared with the other
    /// drivers and the dashboard trigger path).
    pub fn production_with_env_snapshot(
        root: PathBuf,
        python_root: Option<PathBuf>,
        env_snapshot: Arc<hermes_agent::turn_factory::ProcessEnvSnapshot>,
    ) -> Self {
        Self {
            root,
            python_root,
            env_snapshot,
            port_override: None,
            now_fn: None,
            delivery_registry: Some(Arc::new(CronDeliveryRegistry::with_default_webhook())),
            profile_registries: None,
            runner_owner: format!("hermes-cron-ticker-{}", std::process::id()),
            warned: HashSet::new(),
        }
    }

    /// Ticker over an injected port (tests with a fake turn port).
    pub fn with_port(
        root: PathBuf,
        python_root: Option<PathBuf>,
        port: Arc<dyn CronTurnPort>,
    ) -> Self {
        Self {
            root,
            python_root,
            env_snapshot: Arc::new(hermes_agent::turn_factory::ProcessEnvSnapshot::capture()),
            port_override: Some(port),
            now_fn: None,
            delivery_registry: None,
            profile_registries: None,
            runner_owner: "hermes-cron-ticker-test".to_owned(),
            warned: HashSet::new(),
        }
    }

    /// Builder: inject the per-profile clock seam (tests simulate
    /// a slow earlier profile by advancing the returned instant
    /// between profiles). Production leaves this unset.
    pub fn with_now_fn(mut self, now_fn: Arc<dyn Fn() -> Zoned + Send + Sync>) -> Self {
        self.now_fn = Some(now_fn);
        self
    }

    /// Builder: override the delivery-lane registry (integration
    /// registers gateway platform adapters here; production defaults
    /// to the webhook lane behind the default SSRF guard).
    pub fn with_delivery_registry(mut self, registry: Arc<CronDeliveryRegistry>) -> Self {
        self.delivery_registry = Some(registry);
        self
    }

    /// Builder: the delivery lanes of each profile, keyed by its
    /// canonical home. A profile listed here uses its own registry; one
    /// that is not (created after boot) keeps only the webhook lane of
    /// the shared registry, so its chat jobs settle failed until a
    /// restart builds its lanes rather than going out through another
    /// profile's bot.
    pub fn with_profile_registries(
        mut self,
        map: BTreeMap<PathBuf, Arc<CronDeliveryRegistry>>,
    ) -> Self {
        self.profile_registries = Some(
            map.into_iter()
                .map(|(home, registry)| (home.canonicalize().unwrap_or(home), registry))
                .collect(),
        );
        self
    }

    /// The delivery lanes for the profile at `home`: exactly its own when
    /// profiles have their own, otherwise the shared ones.
    fn registry_for_home(&self, home: &Path) -> Option<Arc<CronDeliveryRegistry>> {
        let Some(profiles) = &self.profile_registries else {
            return self.delivery_registry.clone();
        };
        // A home that cannot be resolved matches no profile.
        let own = home
            .canonicalize()
            .ok()
            .and_then(|canonical| profiles.get(&canonical));
        match own {
            Some(registry) => Some(registry.clone()),
            None => self
                .delivery_registry
                .as_deref()
                .and_then(|shared| shared.adapter_for(WEBHOOK_PLATFORM))
                .map(|webhook| Arc::new(CronDeliveryRegistry::new().with_adapter(webhook))),
        }
    }

    /// Fresh now for one profile tick: the injected clock when
    /// set, else the cycle instant advanced by the wall time the
    /// cycle has already spent on earlier profiles — never the
    /// shared cycle timestamp, which would hand a later profile a
    /// lease part-expired by the profiles before it.
    fn profile_now(&self, cycle_now: &Zoned, cycle_started: std::time::Instant) -> Zoned {
        if let Some(now_fn) = &self.now_fn {
            return now_fn();
        }
        let elapsed = cycle_started.elapsed();
        let secs = i64::try_from(elapsed.as_secs()).unwrap_or(i64::MAX);
        let nanos = i32::try_from(elapsed.subsec_nanos()).unwrap_or(i32::MAX);
        cycle_now
            .checked_add(jiff::SignedDuration::new(secs, nanos))
            .unwrap_or_else(|_| cycle_now.clone())
    }

    fn port(&self) -> Arc<dyn CronTurnPort> {
        match &self.port_override {
            Some(port) => port.clone(),
            None => production_port(
                &self.root,
                self.python_root.as_deref(),
                self.env_snapshot.clone(),
            ),
        }
    }

    fn warn_once(&mut self, home: &Path, message: &str) {
        if self.warned.insert(home.to_path_buf()) {
            eprintln!(
                "hermes-agent gateway: warning: cron ticker: profile {} skipped: {}",
                home.display(),
                message
            );
        }
    }

    /// One tick cycle at `now`: re-enumerate profiles, preflight
    /// each (missing key skips the profile, no attempts burned),
    /// tick each remaining profile. Returns names of profiles
    /// ticked successfully. A corrupt store or any per-profile
    /// failure skips only that profile.
    pub async fn tick_cycle_at(&mut self, now: &Zoned) -> Vec<String> {
        let port = self.port();
        let cycle_started = std::time::Instant::now();
        let mut ticked = Vec::new();
        for info in enumerate_profiles(&self.root, self.python_root.as_deref()) {
            let db = info.home.join("cron.db");
            if !db.exists() {
                continue;
            }
            // Per-profile global catch-up: `cron.catch_up_missed`
            // from this profile's config.yaml (default true); a
            // per-job `catch_up` override still wins at claim time.
            let runner = AgentCronRunner::new(port.clone(), self.runner_owner.clone())
                .with_catch_up_missed(
                    hermes_agent::turn_factory::config_catch_up_missed_at(&info.home)
                        .unwrap_or(true),
                );
            let runner = match self.registry_for_home(&info.home) {
                Some(registry) => runner.with_delivery_registry(registry),
                None => runner,
            };
            if let Err(error) = port.preflight(&info.home).await {
                self.warn_once(&info.home, &error);
                continue;
            }
            // Fresh clock at each profile boundary: serial profile
            // ticks must not stamp later claims from the shared
            // cycle timestamp (part-expired leases for profiles
            // queued behind slow earlier turns).
            let profile_now = self.profile_now(now, cycle_started);
            match runner.tick_profile(&info.home, &profile_now).await {
                Ok(fired) => {
                    for due in &fired {
                        match &due.error {
                            Some(error) => {
                                eprintln!(
                                    "hermes-agent gateway: cron: profile={} job={} outcome={:?} error={}",
                                    info.name, due.job.id, due.outcome, error
                                );
                            }
                            None => {
                                eprintln!(
                                    "hermes-agent gateway: cron: profile={} job={} outcome={:?}",
                                    info.name, due.job.id, due.outcome
                                );
                            }
                        }
                    }
                    ticked.push(info.name);
                }
                Err(error) => {
                    self.warn_once(&info.home, &error.to_string());
                }
            }
        }
        ticked
    }

    fn runner(&self) -> AgentCronRunner {
        AgentCronRunner::new(self.port(), self.runner_owner.clone())
    }

    /// Startup recovery pass: settle every expired claim left by a
    /// previous process (attempt `failed` naming the expiry, claim
    /// cleared) and log each one, per profile with a `cron.db`.
    /// Runs once when [`Self::run`] starts; a corrupt store warns
    /// once and skips only that profile.
    pub fn recover_expired_claims_on_startup(&mut self) {
        let runner = self.runner();
        let now = Zoned::now();
        for info in enumerate_profiles(&self.root, self.python_root.as_deref()) {
            if !info.home.join("cron.db").exists() {
                continue;
            }
            match runner.recover_expired_claims(&info.home, &now) {
                Ok(recovered) => {
                    for (job_id, attempt_id) in recovered {
                        eprintln!(
                            "hermes-agent gateway: cron: profile={} recovered expired claim job={} attempt={} (claim lease expired; attempt settled failed)",
                            info.name, job_id, attempt_id
                        );
                    }
                    // Crash-window sweep: final output files whose
                    // rename landed but whose settle never did have
                    // no delivered receipt — delete them so no file
                    // masquerades as delivered output.
                    match runner.sweep_orphan_outputs(&info.home) {
                        Ok(0) => {}
                        Ok(count) => {
                            eprintln!(
                                "hermes-agent gateway: cron: profile={} swept {} orphaned output file(s) with no delivered attempt",
                                info.name, count
                            );
                        }
                        Err(error) => self.warn_once(&info.home, &error.to_string()),
                    }
                }
                Err(error) => self.warn_once(&info.home, &error.to_string()),
            }
        }
    }

    /// Shutdown drain: settle this ticker's own still-claimed
    /// attempts (e.g. a turn cycle cancelled mid-flight by the
    /// shutdown race in [`Self::run`]) as `failed` with the
    /// shutdown reason, per profile. Claims owned by anyone else
    /// are untouched; anything still unresolved after this is
    /// covered by the next startup's recovery pass.
    pub fn settle_own_claims_on_shutdown(&mut self) {
        let runner = self.runner();
        let now = Zoned::now();
        for info in enumerate_profiles(&self.root, self.python_root.as_deref()) {
            if !info.home.join("cron.db").exists() {
                continue;
            }
            match runner.settle_own_claims(&info.home, "daemon shutting down", &now) {
                Ok(settled) => {
                    for job_id in settled {
                        eprintln!(
                            "hermes-agent gateway: cron: profile={} settled claimed job={} as failed: daemon shutting down",
                            info.name, job_id
                        );
                    }
                }
                Err(error) => self.warn_once(&info.home, &error.to_string()),
            }
        }
    }

    /// Tick forever on the 60 s cadence until shutdown flips.
    /// Startup recovers expired claims first; shutdown races the
    /// tick cycle itself (dropping it mid-turn) and then
    /// drain-settles this ticker's own claimed attempts before
    /// exiting, so a stopped ticker never abandons a claimed
    /// attempt silently.
    pub async fn run(mut self, mut shutdown_rx: ShutdownReceiver) {
        self.recover_expired_claims_on_startup();
        loop {
            let cycle_now = Zoned::now();
            tokio::select! {
                _ = self.tick_cycle_at(&cycle_now) => {}
                _ = shutdown_rx.wait_for(|v| *v) => {
                    self.settle_own_claims_on_shutdown();
                    break;
                }
            }
            tokio::select! {
                _ = shutdown_rx.wait_for(|v| *v) => {
                    self.settle_own_claims_on_shutdown();
                    break;
                }
                _ = tokio::time::sleep(std::time::Duration::from_secs(TICK_INTERVAL_SECS)) => {}
            }
        }
    }
}

/// Store an hourly job of the profile at `home` that has been due for a
/// minute and reports to `target` on `platform`, for a test of the whole
/// daemon. Returns its id.
#[cfg(test)]
pub(crate) fn seed_overdue_chat_job(
    home: &Path,
    platform: &str,
    target: &str,
    prompt: &str,
) -> String {
    let hourly = hermes_cron::Schedule::interval(60).unwrap();
    let mut job = hermes_cron::NewJob::prompt(hourly, prompt);
    job.platform = platform.to_owned();
    job.target = target.to_owned();
    let created = Zoned::now()
        .checked_sub(jiff::SignedDuration::from_mins(61))
        .unwrap();
    let store = hermes_cron::CronStore::open(&home.join("cron.db")).unwrap();
    store.create_job(&job, &created).unwrap().id
}

#[cfg(test)]
mod tests {
    use super::*;
    use hermes_cron::{CronStore, NewJob, Schedule};
    use jiff::{Timestamp, tz::TimeZone};
    use std::sync::Mutex;

    fn at(secs: i64) -> Zoned {
        Timestamp::new(secs, 0)
            .unwrap()
            .to_zoned_datetime(TimeZone::UTC)
    }

    const T0: i64 = 1_767_225_600;

    struct FakePort {
        preflight_error: Option<String>,
        turns: Arc<Mutex<Vec<String>>>,
    }

    #[async_trait::async_trait]
    impl CronTurnPort for FakePort {
        async fn preflight(&self, _home: &Path) -> Result<(), String> {
            match &self.preflight_error {
                Some(e) => Err(e.clone()),
                None => Ok(()),
            }
        }
        async fn assemble(
            &self,
            _home: &Path,
            job: &CronJob,
            _extra: Option<&str>,
        ) -> Result<String, String> {
            Ok(job.payload.clone())
        }
        async fn run_turn(
            &self,
            _home: &Path,
            session_id: &str,
            _prompt: &str,
        ) -> Result<String, String> {
            self.turns.lock().unwrap().push(session_id.to_owned());
            Ok("ticker output".to_owned())
        }
    }

    fn seed_due_job(home: &Path) -> String {
        std::fs::create_dir_all(home).unwrap();
        let store = CronStore::open(&home.join("cron.db")).unwrap();
        store
            .create_job(
                &NewJob::prompt(Schedule::interval(60).unwrap(), "due job"),
                &at(T0),
            )
            .unwrap()
            .id
    }

    #[test]
    fn effective_home_diverts_python_live_and_passes_rust_owned() {
        let (home, python) = effective_home(Path::new("/home/u/.hermes")).unwrap();
        assert_eq!(home, PathBuf::from("/home/u/.hermes-rs"));
        assert_eq!(python.as_deref(), Some(Path::new("/home/u/.hermes")));
        let (home, python) = effective_home(Path::new("/home/u/.hermes-rs")).unwrap();
        assert_eq!(home, PathBuf::from("/home/u/.hermes-rs"));
        assert_eq!(python, None);
        let (home, python) = effective_home(Path::new("/tmp/custom-root")).unwrap();
        assert_eq!(home, PathBuf::from("/tmp/custom-root"));
        assert_eq!(python, None);
    }

    #[cfg(unix)]
    #[test]
    fn enumerate_skips_symlinked_profile_dir_escaping_the_root() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().join("root");
        let profiles = root.join("profiles");
        std::fs::create_dir_all(profiles.join("real")).expect("real profile");
        // Symlinked alias profile pointing outside the root.
        let outside = dir.path().join("outside");
        std::fs::create_dir_all(&outside).expect("outside dir");
        std::os::unix::fs::symlink(&outside, profiles.join("alias")).expect("symlink alias");
        // Symlinked alias to a Python-live-shaped home.
        let python_home = dir.path().join("victim").join(".hermes");
        std::fs::create_dir_all(&python_home).expect("python home");
        std::os::unix::fs::symlink(&python_home, profiles.join("pylink")).expect("symlink pylink");

        let names: Vec<String> = enumerate_profiles(&root, None)
            .iter()
            .map(|p| p.name.clone())
            .collect();
        assert_eq!(
            names,
            vec!["default".to_owned(), "real".to_owned()],
            "symlinked alias profiles are skipped, real profiles stay"
        );
    }

    #[cfg(unix)]
    #[test]
    fn enumerate_skips_default_when_root_resolves_to_python_live_shape() {
        let dir = tempfile::tempdir().expect("tempdir");
        let python_home = dir.path().join("victim").join(".hermes");
        std::fs::create_dir_all(&python_home).expect("python home");
        let root_link = dir.path().join("rootlink");
        std::os::unix::fs::symlink(&python_home, &root_link).expect("symlink root");

        let profiles = enumerate_profiles(&root_link, None);
        assert!(
            profiles.is_empty(),
            "default profile resolving onto the Python live home is skipped: {profiles:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn enumerate_skips_all_named_when_profiles_dir_is_symlinked_elsewhere() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().join("root");
        std::fs::create_dir_all(&root).expect("root");
        // A real profile living under a directory that `profiles/`
        // symlinks to: trusting the link target as the enumeration
        // root would include it; the trusted-root rule must not.
        let outside = dir.path().join("outside-profiles");
        std::fs::create_dir_all(outside.join("alpha")).expect("outside alpha");
        std::os::unix::fs::symlink(&outside, root.join("profiles")).expect("profiles link");

        let names: Vec<String> = enumerate_profiles(&root, None)
            .iter()
            .map(|p| p.name.clone())
            .collect();
        assert_eq!(
            names,
            vec!["default".to_owned()],
            "symlinked profiles root: default stays, every named profile is skipped"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn production_port_refuses_home_outside_trusted_enumeration() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().join("root");
        std::fs::create_dir_all(root.join("profiles").join("real")).expect("real profile");
        let outside = dir.path().join("outside");
        std::fs::create_dir_all(&outside).expect("outside home");
        std::os::unix::fs::symlink(&outside, root.join("profiles").join("alias"))
            .expect("alias link");
        let alias_home = root.join("profiles").join("alias");

        let port = DaemonCronTurnPort::new(
            &root,
            None,
            Arc::new(hermes_agent::turn_factory::ProcessEnvSnapshot::capture()),
        );
        // Preflight is the first port call on both tick and manual
        // trigger paths: a rejected alias must refuse there, and
        // assemble/run_turn must refuse too — no fallback profile.
        let err = port
            .preflight(&alias_home)
            .await
            .expect_err("rejected alias preflight refuses");
        assert!(err.contains("not in the trusted profile"), "{err}");
        let store = CronStore::open(&root.join("cron.db")).expect("default store");
        let job = store
            .create_job(
                &NewJob::prompt(Schedule::interval(60).unwrap(), "due job"),
                &at(T0),
            )
            .expect("job");
        drop(store);
        let err = port
            .assemble(&alias_home, &job, None)
            .await
            .expect_err("rejected alias assemble refuses");
        assert!(err.contains("not in the trusted profile"), "{err}");
        let err = port
            .run_turn(&alias_home, "cron-x-y", "prompt")
            .await
            .expect_err("rejected alias run_turn refuses");
        assert!(err.contains("not in the trusted profile"), "{err}");
        // A listed home still passes the enumeration gate (it may
        // then fail later checks, but not this refusal).
        if let Err(err) = port.preflight(&root).await {
            assert!(
                !err.contains("not in the trusted profile"),
                "default home is enumerated: {err}"
            );
        }
    }

    #[test]
    fn enumerate_keeps_default_and_real_profiles() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().to_path_buf();
        std::fs::create_dir_all(root.join("profiles").join("alpha")).expect("alpha");
        let names: Vec<String> = enumerate_profiles(&root, None)
            .iter()
            .map(|p| p.name.clone())
            .collect();
        assert_eq!(names, vec!["default".to_owned(), "alpha".to_owned()]);
    }

    #[tokio::test]
    async fn tick_cycle_skips_corrupt_profile_and_ticks_the_other() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().to_path_buf();
        let good = seed_due_job(&root);
        let bad_home = root.join("profiles").join("bad");
        std::fs::create_dir_all(&bad_home).unwrap();
        std::fs::write(bad_home.join("cron.db"), b"not a sqlite database").unwrap();
        let port: Arc<dyn CronTurnPort> = Arc::new(FakePort {
            preflight_error: None,
            turns: Arc::new(Mutex::new(Vec::new())),
        });
        let mut ticker = CronTicker::with_port(root.clone(), None, port);
        let ticked = ticker.tick_cycle_at(&at(T0 + 3600)).await;
        assert_eq!(ticked, vec!["default".to_owned()]);
        let store = CronStore::open(&root.join("cron.db")).unwrap();
        let attempts = store.list_attempts(&good).unwrap();
        assert_eq!(attempts.len(), 1);
        assert_eq!(attempts[0].status, "delivered");
        let out = root.join("cron/output").join(&good).join(format!(
            "{}-{}.md",
            T0 + 3600,
            attempts[0].id
        ));
        assert_eq!(std::fs::read_to_string(&out).unwrap(), "ticker output");
    }

    #[tokio::test]
    async fn tick_cycle_missing_key_skips_profile_without_burning_attempts() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().to_path_buf();
        let job_id = seed_due_job(&root);
        let port: Arc<dyn CronTurnPort> = Arc::new(FakePort {
            preflight_error: Some("no LLM API key configured".into()),
            turns: Arc::new(Mutex::new(Vec::new())),
        });
        let mut ticker = CronTicker::with_port(root.clone(), None, port);
        for _ in 0..2 {
            assert!(ticker.tick_cycle_at(&at(T0 + 3600)).await.is_empty());
        }
        let store = CronStore::open(&root.join("cron.db")).unwrap();
        assert!(store.list_attempts(&job_id).unwrap().is_empty());
        let row = store.get_job(&job_id).unwrap().unwrap();
        assert_eq!(row.next_due_ts, Some(T0 + 3600), "slot still due");
    }

    #[test]
    fn startup_recovery_settles_expired_claims() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().to_path_buf();
        let job_id = seed_due_job(&root);
        let store = CronStore::open(&root.join("cron.db")).unwrap();
        let claim = store
            .claim_manual(&job_id, "previous-process", &at(T0), 60)
            .unwrap()
            .expect("claim");
        drop(store);
        let port: Arc<dyn CronTurnPort> = Arc::new(FakePort {
            preflight_error: None,
            turns: Arc::new(Mutex::new(Vec::new())),
        });
        let mut ticker = CronTicker::with_port(root.clone(), None, port);
        // Recovery stamps with the real clock, far past the 60 s lease.
        ticker.recover_expired_claims_on_startup();
        let store = CronStore::open(&root.join("cron.db")).unwrap();
        let attempts = store.list_attempts(&job_id).unwrap();
        assert_eq!(attempts.len(), 1);
        assert_eq!(attempts[0].id, claim.attempt_id);
        assert_eq!(attempts[0].status, "failed");
        assert!(
            attempts[0]
                .error
                .as_deref()
                .unwrap_or_default()
                .contains("claim lease expired"),
            "{:?}",
            attempts[0].error
        );
        assert_eq!(store.get_job(&job_id).unwrap().unwrap().claim_token, None);
    }

    #[test]
    fn shutdown_drain_settles_only_own_claims() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().to_path_buf();
        let mine_id = seed_due_job(&root);
        let theirs_id = {
            let store = CronStore::open(&root.join("cron.db")).unwrap();
            store
                .create_job(
                    &NewJob::prompt(Schedule::interval(60).unwrap(), "theirs"),
                    &at(T0),
                )
                .unwrap()
                .id
        };
        let store = CronStore::open(&root.join("cron.db")).unwrap();
        store
            .claim_manual(&mine_id, "hermes-cron-ticker-test", &at(T0), 300)
            .unwrap()
            .expect("my claim");
        store
            .claim_manual(&theirs_id, "other-ticker", &at(T0), 300)
            .unwrap()
            .expect("their claim");
        drop(store);
        let port: Arc<dyn CronTurnPort> = Arc::new(FakePort {
            preflight_error: None,
            turns: Arc::new(Mutex::new(Vec::new())),
        });
        let mut ticker = CronTicker::with_port(root.clone(), None, port);
        ticker.settle_own_claims_on_shutdown();
        let store = CronStore::open(&root.join("cron.db")).unwrap();
        let mine = store.list_attempts(&mine_id).unwrap();
        assert_eq!(mine[0].status, "failed");
        assert_eq!(mine[0].error.as_deref(), Some("daemon shutting down"));
        assert_eq!(store.get_job(&mine_id).unwrap().unwrap().claim_token, None);
        let theirs = store.list_attempts(&theirs_id).unwrap();
        assert_eq!(theirs[0].status, "claimed", "other owner untouched");
    }

    #[tokio::test]
    async fn tick_cycle_honors_profile_catch_up_config_both_ways() {
        // cron.catch_up_missed: false in the profile config: a
        // past-grace job books missed instead of firing.
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().to_path_buf();
        let job_id = seed_due_job(&root);
        std::fs::write(
            root.join("config.yaml"),
            "cron:\n  catch_up_missed: false\n",
        )
        .unwrap();
        let turns = Arc::new(Mutex::new(Vec::new()));
        let port: Arc<dyn CronTurnPort> = Arc::new(FakePort {
            preflight_error: None,
            turns: turns.clone(),
        });
        let mut ticker = CronTicker::with_port(root.clone(), None, port);
        // Past the default grace (half the 60m cadence).
        ticker.tick_cycle_at(&at(T0 + 3600 + 3600 + 600)).await;
        let store = CronStore::open(&root.join("cron.db")).unwrap();
        let attempts = store.list_attempts(&job_id).unwrap();
        assert_eq!(attempts[0].status, "missed");
        drop(store);
        assert!(
            turns.lock().unwrap().is_empty(),
            "no turn when not catching up"
        );

        // No config key: the Python default (catch up) fires the job.
        let dir2 = tempfile::tempdir().expect("tempdir");
        let root2 = dir2.path().to_path_buf();
        let job_id2 = seed_due_job(&root2);
        let port2: Arc<dyn CronTurnPort> = Arc::new(FakePort {
            preflight_error: None,
            turns: Arc::new(Mutex::new(Vec::new())),
        });
        let mut ticker2 = CronTicker::with_port(root2.clone(), None, port2);
        ticker2.tick_cycle_at(&at(T0 + 3600 + 3600 + 600)).await;
        let store2 = CronStore::open(&root2.join("cron.db")).unwrap();
        assert_eq!(
            store2.list_attempts(&job_id2).unwrap()[0].status,
            "delivered"
        );
    }

    #[tokio::test]
    async fn tick_cycle_gives_each_profile_a_fresh_clock() {
        // Serial profiles: the first profile's tick "takes" 600 s
        // (clock seam advances between profiles). The second
        // profile's claim must be stamped from ITS tick start —
        // with the shared cycle timestamp its 300 s lease would
        // already be expired before its turn even runs.
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().to_path_buf();
        let default_job = seed_due_job(&root);
        let alpha_home = root.join("profiles").join("alpha");
        let alpha_job = seed_due_job(&alpha_home);
        let port: Arc<dyn CronTurnPort> = Arc::new(FakePort {
            preflight_error: None,
            turns: Arc::new(Mutex::new(Vec::new())),
        });
        let counter = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let profile_counter = counter.clone();
        let now_fn: Arc<dyn Fn() -> Zoned + Send + Sync> = Arc::new(move || {
            let n = profile_counter.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if n == 0 {
                at(T0 + 3600)
            } else {
                at(T0 + 3600 + 600)
            }
        });
        let mut ticker = CronTicker::with_port(root.clone(), None, port).with_now_fn(now_fn);
        let ticked = ticker.tick_cycle_at(&at(T0 + 3600)).await;
        assert_eq!(ticked, vec!["default".to_owned(), "alpha".to_owned()]);
        let default_store = CronStore::open(&root.join("cron.db")).unwrap();
        let default_attempts = default_store.list_attempts(&default_job).unwrap();
        assert_eq!(default_attempts[0].status, "delivered");
        assert_eq!(
            default_attempts[0].claimed_ts,
            T0 + 3600,
            "first profile stamped at cycle start"
        );
        drop(default_store);
        let alpha_store = CronStore::open(&alpha_home.join("cron.db")).unwrap();
        let alpha_attempts = alpha_store.list_attempts(&alpha_job).unwrap();
        assert_eq!(alpha_attempts[0].status, "delivered");
        assert_eq!(
            alpha_attempts[0].claimed_ts,
            T0 + 3600 + 600,
            "later profile stamped fresh at its own tick start, not the shared cycle ts"
        );
    }

    /// Delivery lane that counts what it was handed.
    struct FakeLane {
        platform: &'static str,
        sent: Arc<Mutex<Vec<String>>>,
    }

    impl FakeLane {
        fn new(platform: &'static str) -> (Arc<Self>, Arc<Mutex<Vec<String>>>) {
            let sent = Arc::new(Mutex::new(Vec::new()));
            let lane = Arc::new(Self {
                platform,
                sent: sent.clone(),
            });
            (lane, sent)
        }
    }

    #[async_trait::async_trait]
    impl hermes_cron::CronDelivery for FakeLane {
        fn platform(&self) -> &str {
            self.platform
        }
        async fn deliver(
            &self,
            job: &CronJob,
            _text: &str,
            _attempt_id: &str,
        ) -> Result<String, String> {
            self.sent.lock().unwrap().push(job.id.clone());
            Ok(format!("{}-receipt", self.platform))
        }
    }

    fn seed_due_job_for(home: &Path, platform: &str) -> String {
        std::fs::create_dir_all(home).unwrap();
        let mut job = NewJob::prompt(Schedule::interval(60).unwrap(), "due job");
        job.platform = platform.to_owned();
        job.target = "target".to_owned();
        CronStore::open(&home.join("cron.db"))
            .unwrap()
            .create_job(&job, &at(T0))
            .unwrap()
            .id
    }

    fn only_attempt(home: &Path, job: &str) -> hermes_cron::Attempt {
        let store = CronStore::open(&home.join("cron.db")).unwrap();
        let mut attempts = store.list_attempts(job).unwrap();
        assert_eq!(attempts.len(), 1, "{attempts:?}");
        attempts.remove(0)
    }

    /// A profile with its own registry uses that one. A profile without
    /// one keeps the shared webhook lane and nothing else, even when the
    /// shared registry holds a chat bot.
    #[tokio::test]
    async fn tick_cycle_prefers_the_registry_of_the_profile() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().to_path_buf();
        let alpha_home = root.join("profiles").join("alpha");
        let new_home = root.join("profiles").join("newcomer");
        let alpha_chat = seed_due_job_for(&alpha_home, "telegram");
        let new_chat = seed_due_job_for(&new_home, "telegram");
        let new_hook = seed_due_job_for(&new_home, "webhook");

        let (shared_bot, shared_chats) = FakeLane::new("telegram");
        let (shared_hook, shared_hooks) = FakeLane::new("webhook");
        let (alpha_bot, alpha_chats) = FakeLane::new("telegram");
        let shared = CronDeliveryRegistry::new()
            .with_adapter(shared_bot)
            .with_adapter(shared_hook);
        let own = CronDeliveryRegistry::new().with_adapter(alpha_bot);
        let port: Arc<dyn CronTurnPort> = Arc::new(FakePort {
            preflight_error: None,
            turns: Arc::new(Mutex::new(Vec::new())),
        });
        let mut ticker = CronTicker::with_port(root.clone(), None, port)
            .with_profile_registries(BTreeMap::from([(
                alpha_home.canonicalize().unwrap(),
                Arc::new(own),
            )]))
            .with_delivery_registry(Arc::new(shared));
        ticker.tick_cycle_at(&at(T0 + 3600)).await;

        assert_eq!(*alpha_chats.lock().unwrap(), vec![alpha_chat.clone()]);
        assert_eq!(only_attempt(&alpha_home, &alpha_chat).status, "delivered");
        assert!(
            shared_chats.lock().unwrap().is_empty(),
            "the shared bot never serves a profile that did not register it"
        );
        let refused = only_attempt(&new_home, &new_chat);
        assert_eq!(refused.status, "failed");
        assert!(
            refused
                .error
                .as_deref()
                .is_some_and(|error| error.contains("telegram")),
            "{:?}",
            refused.error
        );
        assert_eq!(*shared_hooks.lock().unwrap(), vec![new_hook.clone()]);
        assert_eq!(only_attempt(&new_home, &new_hook).status, "delivered");
    }

    /// A pin never opens another layer: a named profile's pinned view has
    /// its own `.env` and the job's pins, and no process value and no file
    /// of the Python home. The default profile keeps its process layer.
    #[test]
    fn pinned_secrets_of_a_named_profile_see_only_its_own_file() {
        use hermes_agent::turn_factory::ProcessEnvSnapshot;
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().join("root");
        let home = root.join("profiles").join("work");
        let python = dir.path().join("python");
        for path in [&home, &python] {
            std::fs::create_dir_all(path).expect("home");
        }
        std::fs::write(python.join(".env"), "GEMINI_API_KEY=python-file-key\n").expect("env");
        std::fs::write(home.join(".env"), "ANTHROPIC_API_KEY=work-file-key\n").expect("env");
        let port = DaemonCronTurnPort::new(
            &root,
            Some(&python),
            Arc::new(ProcessEnvSnapshot::from_vars([
                ("OPENAI_API_KEY", "default-process-key"),
                ("HERMES_LLM_MODEL", "default-process-model"),
                ("HERMES_LLM_BASE_URL", "https://default.example.test/v1"),
            ])),
        );
        let info = |name: &str, home: &Path| ProfileInfo {
            name: name.to_owned(),
            home: home.to_path_buf(),
            root: root.clone(),
            python_root: Some(python.clone()),
        };
        // An unroutable provider alone makes the port resolve the
        // profile's own model first.
        let provider_only = CronTurnOverrides {
            model: None,
            provider: Some("deepseek".to_owned()),
            base_url: None,
            reasoning_effort: None,
        };
        let model_pin = CronTurnOverrides {
            model: Some("pinned-model".to_owned()),
            provider: None,
            base_url: None,
            reasoning_effort: None,
        };

        for pin in [&provider_only, &model_pin] {
            let named = port.pinned_secrets(&info("work", &home), pin);
            assert_eq!(named.get("OPENAI_API_KEY"), None);
            assert_eq!(named.get("HERMES_LLM_BASE_URL"), None);
            assert_eq!(named.get("GEMINI_API_KEY"), None);
            assert_eq!(named.get("ANTHROPIC_API_KEY"), Some("work-file-key"));
            let model = named.get("HERMES_LLM_MODEL").expect("pinned model");
            assert!(!model.contains("default-process-model"), "{model}");
        }

        let default = port.pinned_secrets(&info("default", &root), &provider_only);
        assert_eq!(default.get("OPENAI_API_KEY"), Some("default-process-key"));
        assert_eq!(default.get("GEMINI_API_KEY"), Some("python-file-key"));
        assert_eq!(
            default.get("HERMES_LLM_MODEL"),
            Some("deepseek/default-process-model")
        );
    }

    /// B6-9 pins: the daemon port folds job model/provider/base-url
    /// pins into the profile secret view so the shared turn factory
    /// resolves the pinned model/base without touching process env,
    /// while captured env keys and the profile `.env` layer still
    /// apply underneath.
    #[test]
    fn pinned_secrets_apply_model_provider_and_base_url_pins() {
        use hermes_agent::turn_factory::ProcessEnvSnapshot;
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();
        std::fs::write(root.join(".env"), "OPENAI_API_KEY=profile-file-key\n").expect("env file");
        let snapshot = Arc::new(ProcessEnvSnapshot::from_vars([(
            "HERMES_LLM_MODEL",
            "env-model",
        )]));
        let port = DaemonCronTurnPort::new(root, None, snapshot);
        let info = ProfileInfo {
            name: "default".to_owned(),
            home: root.to_path_buf(),
            root: root.to_path_buf(),
            python_root: None,
        };

        let pinned = port.pinned_secrets(
            &info,
            &CronTurnOverrides {
                model: Some("pinned-model".to_owned()),
                provider: Some("openai".to_owned()),
                base_url: Some("https://proxy.example.test/v1".to_owned()),
                reasoning_effort: None,
            },
        );
        // The stored model id is sent as it is; env model loses to the pin.
        assert_eq!(pinned.get("HERMES_LLM_MODEL"), Some("pinned-model"));
        assert_eq!(
            pinned.get("HERMES_LLM_BASE_URL"),
            Some("https://proxy.example.test/v1")
        );
        // The profile .env layer still applies underneath the snapshot.
        assert_eq!(pinned.get("OPENAI_API_KEY"), Some("profile-file-key"));
        // And the shared resolver sees the pinned model first.
        assert_eq!(
            hermes_agent::turn_factory::resolve_chat_model(root, None, &pinned),
            "pinned-model"
        );

        // The provider pin alone decides the route: no Anthropic key exists here.
        let anthropic = port.pinned_secrets(
            &info,
            &CronTurnOverrides {
                model: Some("pinned-model".to_owned()),
                provider: Some("anthropic".to_owned()),
                base_url: None,
                reasoning_effort: None,
            },
        );
        let refusal = hermes_agent::turn_factory::cron_preflight(root, None, &anthropic)
            .expect_err("the pinned provider has no key");
        assert!(refusal.contains("ANTHROPIC"), "{refusal}");
        assert!(hermes_agent::turn_factory::cron_preflight(root, None, &pinned).is_ok());

        // The job's own endpoint serves it whatever the provider.
        let keyed = DaemonCronTurnPort::new(
            root,
            None,
            Arc::new(ProcessEnvSnapshot::from_vars([(
                "ANTHROPIC_API_KEY",
                "fixture-key",
            )])),
        );
        let base_url = "https://job.example.invalid/v1";
        let routed = keyed.pinned_secrets(
            &info,
            &CronTurnOverrides {
                model: Some("pinned-model".to_owned()),
                provider: Some("anthropic".to_owned()),
                base_url: Some(base_url.to_owned()),
                reasoning_effort: None,
            },
        );
        assert_eq!(
            hermes_agent::turn_factory::effective_primary_endpoint_digest(
                "pinned-model",
                root,
                &routed,
                Some("anthropic"),
            ),
            Some(hermes_cron::delegate::sha256_hex(base_url.as_bytes()))
        );

        // A name this build cannot route keeps its old meaning.
        let vendor = port.pinned_secrets(
            &info,
            &CronTurnOverrides {
                model: Some("pinned-model".to_owned()),
                provider: Some("deepseek".to_owned()),
                base_url: None,
                reasoning_effort: None,
            },
        );
        assert_eq!(
            vendor.get("HERMES_LLM_MODEL"),
            Some("deepseek/pinned-model")
        );

        // A model already carrying a slug is not changed.
        let slugged = port.pinned_secrets(
            &info,
            &CronTurnOverrides {
                model: Some("anthropic/claude-x".to_owned()),
                provider: Some("openai".to_owned()),
                base_url: None,
                reasoning_effort: None,
            },
        );
        assert_eq!(slugged.get("HERMES_LLM_MODEL"), Some("anthropic/claude-x"));

        // Unpinned resolution is unchanged (env model wins).
        let base = info.secrets(&port.env_snapshot);
        assert_eq!(base.get("HERMES_LLM_MODEL"), Some("env-model"));

        // A reasoning-only override attaches the pin without
        // touching model/endpoint resolution.
        let effort_only = port.pinned_secrets(
            &info,
            &CronTurnOverrides {
                model: None,
                provider: None,
                base_url: None,
                reasoning_effort: Some("low".to_owned()),
            },
        );
        assert_eq!(effort_only.reasoning_effort_pin(), Some("low"));
        assert_eq!(effort_only.get("HERMES_LLM_MODEL"), Some("env-model"));
        assert_eq!(effort_only.get("HERMES_LLM_BASE_URL"), None);

        // An unpinned adjacent profile carries no pin and keeps
        // its own file layer.
        let neighbor_home = dir.path().join("neighbor");
        std::fs::create_dir_all(&neighbor_home).expect("neighbor home");
        std::fs::write(neighbor_home.join(".env"), "OPENAI_API_KEY=neighbor-key\n")
            .expect("neighbor env");
        let neighbor = ProfileInfo {
            name: "neighbor".to_owned(),
            home: neighbor_home,
            root: root.to_path_buf(),
            python_root: None,
        };
        let neighbor_secrets = port.pinned_secrets(
            &neighbor,
            &CronTurnOverrides {
                model: None,
                provider: None,
                base_url: None,
                reasoning_effort: None,
            },
        );
        assert_eq!(neighbor_secrets.reasoning_effort_pin(), None);
        assert_eq!(neighbor_secrets.get("OPENAI_API_KEY"), Some("neighbor-key"));
    }
}
