//! Curator idle auto-run driver: one skill-maintenance pass per
//! profile on an hourly poll (upstream gateway housekeeping
//! "Curator tick": 60 ticks of the 60 s housekeeping interval),
//! until shutdown.
//!
//! Eligibility mirrors upstream `agent/curator.py::maybe_run_curator`
//! gates, in order:
//! 1. `curator.enabled` (config, default on) and not paused
//!    (`<home>/skills/.curator_state` `paused`).
//! 2. Interval due: `last_run_at` present and at least
//!    `curator.interval_hours` old (default 168). A missing or
//!    unparseable `last_run_at` seeds `last_run_at = now` with the
//!    upstream seed summary and defers one interval
//!    (`agent/idle_schedule.py::interval_due`), so a fresh profile
//!    is never pruned on its first tick.
//! 3. Idle: measured chat inactivity at least
//!    `curator.min_idle_hours` (default 2). Production measurement
//!    mirrors the Desktop serve host
//!    (`hermes_cli/web_server_sessions.py`): now minus the newest
//!    of the daemon start and the profile's latest session
//!    activity (`sessions.last_activity_at`, falling back to
//!    `started_at`) in its own `state.db`. (The Python gateway
//!    housekeeping pass instead passes `idle_for_seconds=inf`;
//!    this daemon has real session stores to measure, so it
//!    measures.) The emergency stop is checked before any state
//!    write: an engaged estop (`hermes_agent::policy`) skips the
//!    profile entirely.
//! 4. Claim: the cross-process run claim at
//!    `<home>/skills/.locks/curator-run` (upstream
//!    `idle_schedule.claim_run`: O_EXCL create with an owner
//!    record, guard-file flock around unlink, dead-owner takeover,
//!    3600 s stale takeover when the owner is unprovable). A held
//!    claim skips the cycle honestly; the claim is released after
//!    the pass (and on drop).
//!
//! The pass itself is the deterministic prune composition the CLI
//! runs (`hermes-cli` `run_curator_run`): pre-run snapshot
//! (`curator.backup`, failure aborts before any transition),
//! `hermes_skills::apply_automatic_transitions` over the profile's
//! own ledger/discovery with cron-referenced skills protected,
//! a `logs/curator/<stamp>/run.json` + `REPORT.md` report, and the
//! `.curator_state` bump (`last_run_at`, `run_count`,
//! `last_run_summary`, `last_run_duration_seconds`,
//! `last_report_path`). A corrupt ledger, unreadable state file,
//! or failed snapshot fails the profile's cycle loudly and bumps
//! nothing; a failed state save after applied transitions is
//! reported as such, never claimed as a clean run.
//!
//! LLM consolidation fork (`curator.consolidate`, upstream
//! default off): after the prune transitions, still under the
//! claim, a restricted fork turn (shared
//! `hermes_agent::curator_fork` runner over an ephemeral session
//! — no database opened, no transcript row written) stages
//! umbrella drafts that the unchanged parent-side applier merges.
//! Every failure mode degrades to prune-only with a named
//! `llm: …` summary segment; no merge is ever claimed on a failed
//! fork. Rust bounds are kept (25 fork iterations, 300 s aux
//! timeout default) rather than the Python fork's 9999 iterations.

use std::collections::HashSet;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use crate::ShutdownReceiver;
use crate::cron_ticker::{ProfileInfo, enumerate_profiles};

/// Driver poll cadence in seconds (upstream gateway housekeeping
/// curator tick: every 60th 60 s housekeeping tick).
pub const CURATOR_DRIVER_INTERVAL_SECS: u64 = 3600;
/// Default `curator.interval_hours` (upstream
/// `DEFAULT_INTERVAL_HOURS` = 24 * 7).
pub const CURATOR_DEFAULT_INTERVAL_HOURS: u64 = 168;
/// Default `curator.min_idle_hours` (upstream
/// `DEFAULT_MIN_IDLE_HOURS`).
pub const CURATOR_DEFAULT_MIN_IDLE_HOURS: f64 = 2.0;
/// Default `curator.stale_after_days` (upstream
/// `DEFAULT_STALE_AFTER_DAYS`).
pub const CURATOR_DEFAULT_STALE_DAYS: u64 = 14;
/// Default `curator.archive_after_days` (upstream
/// `DEFAULT_ARCHIVE_AFTER_DAYS`).
pub const CURATOR_DEFAULT_ARCHIVE_DAYS: u64 = 30;
/// Claim staleness in seconds (upstream `_CLAIM_STALE_SECONDS` /
/// `CLAIM_STALE_SECONDS`): an unprovable owner's claim older than
/// this counts as crashed.
pub const CURATOR_CLAIM_STALE_SECS: i64 = 3600;
/// Seed summary persisted on first observation (upstream
/// `should_run_now` seed text, verbatim).
pub const CURATOR_SEED_SUMMARY: &str = "deferred first run \u{2014} curator seeded, will run after one interval; use `hermes curator run --dry-run` to preview now";
/// `<home>/skills/.curator_state` (upstream `_state_file`).
pub fn curator_state_path(home: &Path) -> PathBuf {
    home.join("skills").join(".curator_state")
}

/// `<home>/skills/.locks/curator-run` (upstream `_run_claim_path`).
pub fn curator_claim_path(home: &Path) -> PathBuf {
    home.join("skills").join(".locks").join("curator-run")
}

/// `curator:` config section of one profile home with upstream
/// defaults (bounded day/hour counts floor at their default when
/// < 1, upstream `_bounded_count`; the driver additionally warns
/// once per bad value).
#[derive(Debug, Clone, PartialEq)]
pub struct CuratorConfig {
    pub enabled: bool,
    pub interval_hours: u64,
    pub min_idle_hours: f64,
    pub stale_after_days: u64,
    pub archive_after_days: u64,
    pub consolidate: bool,
    pub backup_enabled: bool,
    pub backup_keep: usize,
}

const BOUNDED_KEYS: [(&str, u64); 3] = [
    ("interval_hours", CURATOR_DEFAULT_INTERVAL_HOURS),
    ("stale_after_days", CURATOR_DEFAULT_STALE_DAYS),
    ("archive_after_days", CURATOR_DEFAULT_ARCHIVE_DAYS),
];

fn bounded_count(section: &serde_json::Value, key: &str, default: u64) -> u64 {
    section
        .get(key)
        .and_then(serde_json::Value::as_u64)
        .filter(|n| *n >= 1)
        .unwrap_or(default)
}

impl CuratorConfig {
    pub fn at(home: &Path) -> Self {
        let text = std::fs::read_to_string(home.join("config.yaml")).unwrap_or_default();
        let value = hermes_yaml::parse_yaml_to_value(&text).unwrap_or(serde_json::Value::Null);
        let section = value
            .get("curator")
            .cloned()
            .unwrap_or_else(|| serde_json::json!({}));
        let backup = section
            .get("backup")
            .cloned()
            .unwrap_or_else(|| serde_json::json!({}));
        Self {
            enabled: section
                .get("enabled")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(true),
            interval_hours: bounded_count(
                &section,
                "interval_hours",
                CURATOR_DEFAULT_INTERVAL_HOURS,
            ),
            min_idle_hours: section
                .get("min_idle_hours")
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(CURATOR_DEFAULT_MIN_IDLE_HOURS),
            stale_after_days: bounded_count(
                &section,
                "stale_after_days",
                CURATOR_DEFAULT_STALE_DAYS,
            ),
            archive_after_days: bounded_count(
                &section,
                "archive_after_days",
                CURATOR_DEFAULT_ARCHIVE_DAYS,
            ),
            consolidate: section
                .get("consolidate")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false),
            backup_enabled: backup
                .get("enabled")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(true),
            backup_keep: backup
                .get("keep")
                .and_then(serde_json::Value::as_u64)
                .filter(|n| *n >= 1)
                .map(|n| n as usize)
                .unwrap_or(hermes_skills::DEFAULT_BACKUP_KEEP),
        }
    }
}

/// Epoch seconds for an ISO-8601 stamp. A trailing `Z` and numeric
/// offsets parse directly; a naive stamp is read as UTC (upstream
/// `interval_due` replaces a missing tzinfo with UTC). `None` when
/// unparseable — the caller treats that as "never run" (seed),
/// matching upstream `parse_iso`.
fn parse_iso_epoch(text: &str) -> Option<i64> {
    let text = text.trim();
    if text.is_empty() {
        return None;
    }
    if let Ok(zoned) = text.parse::<jiff::ZonedDateTime>() {
        return Some(zoned.timestamp().as_second());
    }
    if let Ok(ts) = text.parse::<jiff::Timestamp>() {
        return Some(ts.as_second());
    }
    let naive = if text.len() == 10 {
        format!("{text}T00:00:00")
    } else {
        text.to_owned()
    };
    format!("{naive}+00:00")
        .parse::<jiff::ZonedDateTime>()
        .ok()
        .map(|zoned| zoned.timestamp().as_second())
}

/// `YYYY-MM-DDTHH:MM:SSZ` for an epoch second (UTC).
fn format_iso_epoch(epoch: i64) -> String {
    match jiff::Timestamp::from_second(epoch) {
        Ok(ts) => ts.strftime("%Y-%m-%dT%H:%M:%SZ").to_string(),
        Err(_) => String::new(),
    }
}

/// `YYYYMMDD-HHMMSS` report-stamp for an epoch second (UTC).
fn format_stamp(epoch: i64) -> String {
    match jiff::Timestamp::from_second(epoch) {
        Ok(ts) => ts.strftime("%Y%m%d-%H%M%S").to_string(),
        Err(_) => "unknown".to_owned(),
    }
}

/// Default `.curator_state` object (upstream `load_state` base).
fn curator_state_defaults() -> serde_json::Value {
    serde_json::json!({
        "last_run_at": null,
        "last_run_duration_seconds": null,
        "last_run_summary": null,
        "last_run_summary_shown_at": null,
        "last_report_path": null,
        "paused": false,
        "run_count": 0,
    })
}

/// Read the current state without manufacturing fields for a missing file.
pub(crate) fn read_curator_state(home: &Path) -> Result<Option<serde_json::Value>, String> {
    let path = curator_state_path(home);
    match std::fs::read_to_string(&path) {
        Ok(text) => {
            let trimmed = text.strip_prefix('\u{feff}').unwrap_or(&text);
            match serde_json::from_str::<serde_json::Value>(trimmed) {
                Ok(value @ serde_json::Value::Object(_)) => Ok(Some(value)),
                Ok(_) => Err(format!(
                    "curator state at {} is not a JSON object",
                    path.display()
                )),
                Err(e) => Err(format!(
                    "curator state at {} is unreadable ({e})",
                    path.display()
                )),
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!(
            "curator state at {} cannot be read ({e})",
            path.display()
        )),
    }
}

fn load_curator_state(home: &Path) -> Result<serde_json::Value, String> {
    Ok(read_curator_state(home)?.unwrap_or_else(curator_state_defaults))
}

/// Merge a writer's fields into the latest curator state under the
/// pause lock. A busy lock fails immediately, and a merge returning
/// false leaves the file untouched.
pub fn update_curator_state(
    home: &Path,
    defaults: impl FnOnce() -> serde_json::Value,
    merge: impl FnOnce(&mut serde_json::Value) -> bool,
) -> std::io::Result<()> {
    use std::io::Error;

    let path = curator_state_path(home);
    let parent = path.parent().expect("curator state path has a parent");
    std::fs::create_dir_all(parent)
        .map_err(|e| Error::other(format!("cannot create {}: {e}", parent.display())))?;
    let lock_path = path.with_extension("lock");
    let mut options = std::fs::OpenOptions::new();
    options.create(true).truncate(false).read(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.custom_flags(libc::O_NOFOLLOW).mode(0o600);
    }
    let file = options.open(&lock_path).map_err(|e| {
        Error::other(format!(
            "cannot open curator pause lock {}: {e}",
            lock_path.display()
        ))
    })?;
    let mut lock = fd_lock::RwLock::new(file);
    let _guard = lock.try_write().map_err(|e| {
        Error::new(
            e.kind(),
            format!("cannot lock curator state at {}: {e}", lock_path.display()),
        )
    })?;

    let mut state = read_curator_state(home)
        .map_err(Error::other)?
        .unwrap_or_else(defaults);
    if !merge(&mut state) {
        return Ok(());
    }
    let mut text = serde_json::to_string_pretty(&state)
        .map_err(|e| Error::other(format!("cannot encode curator state: {e}")))?;
    text.push('\n');
    hermes_config::atomic_write_preserving_mode(&path, text.as_bytes(), 0o644)
        .map_err(|e| Error::other(format!("cannot write curator state: {e}")))
}

// ---------------------------------------------------------------------
// Cross-process run claim (upstream `agent/idle_schedule.py`).
//
// The claim file at `<home>/skills/.locks/curator-run` is created
// O_EXCL with an owner record `{pid, start, machine, image, claim_id}`;
// every unlink happens under the `<claim>.guard` file lock so a
// takeover never removes a fresh claim. A claim whose owner is
// provably dead (pid gone, pid reused, or this pid's pre-exec
// image) is taken over at once; a live owner's claim never is;
// when the owner cannot be proven either way (other machine, no
// procfs), a claim older than [`CURATOR_CLAIM_STALE_SECS`] counts
// as crashed. When the lock dir cannot be created the pass runs
// anyway (upstream), logged here rather than silently.
// ---------------------------------------------------------------------

/// One random token per process image. Every driver in this image
/// recognizes its own live claims, while an exec with the same PID
/// initializes a new token.
fn process_image_token() -> String {
    static IMAGE: std::sync::OnceLock<hermes_contracts::Uuid> = std::sync::OnceLock::new();
    IMAGE
        .get_or_init(hermes_contracts::Uuid::new_v4)
        .simple()
        .to_string()
}

/// This machine's boot identity: the kernel boot id where procfs
/// exposes it, else empty. On hosts without that identity, owners
/// outside this process image fall back to timestamp-based takeover.
fn machine_token() -> String {
    std::fs::read_to_string("/proc/sys/kernel/random/boot_id")
        .map(|s| s.trim().to_owned())
        .unwrap_or_default()
}

/// Process start token from `/proc/<pid>/stat` field 22
/// (starttime in clock ticks since boot). `None` when procfs or
/// the process is unavailable.
fn proc_start_token(pid: u32) -> Option<String> {
    let text = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    let rest = text.rsplit(')').next()?;
    // Fields after comm start at field 3 (state); starttime is
    // field 22, i.e. index 19 in the remainder.
    rest.split_whitespace().nth(19).map(str::to_owned)
}

fn procfs_available() -> bool {
    std::fs::read_to_string("/proc/self/stat").is_ok()
}

fn active_claim_ids() -> std::sync::MutexGuard<'static, HashSet<String>> {
    static ACTIVE: std::sync::LazyLock<std::sync::Mutex<HashSet<String>>> =
        std::sync::LazyLock::new(|| std::sync::Mutex::new(HashSet::new()));
    ACTIVE.lock().unwrap_or_else(|error| error.into_inner())
}

/// Whether a claim owner still runs: `Some(true)` alive,
/// `Some(false)` provably dead, `None` unprovable (upstream
/// `_owner_alive`).
fn claim_owner_alive(owner: Option<&serde_json::Value>, image: &str) -> Option<bool> {
    let owner = owner?;
    let pid = u32::try_from(owner.get("pid")?.as_u64()?).ok()?;
    if pid == 0 {
        return None;
    }
    let our_pid = pid == std::process::id();
    let recorded_image = owner.get("image").and_then(serde_json::Value::as_str);
    // Our process can outlive a claim it failed to remove. The ID tells us
    // whether the run still holds it, even without procfs.
    if our_pid && recorded_image == Some(image) {
        let id = owner.get("claim_id").and_then(serde_json::Value::as_str)?;
        return Some(active_claim_ids().contains(id));
    }
    let start = owner.get("start").and_then(serde_json::Value::as_str)?;
    let machine = owner
        .get("machine")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");
    let mine = machine_token();
    if machine.is_empty() || mine.is_empty() || machine != mine {
        return None;
    }
    if our_pid {
        // A different image on this boot was abandoned before exec.
        // Claims predating the image field retain the PID-based behavior.
        return Some(recorded_image.is_none());
    }
    match proc_start_token(pid) {
        Some(live_start) => Some(live_start == start),
        None => procfs_available().then_some(false),
    }
}

fn read_claim_owner(lock_path: &Path) -> Option<serde_json::Value> {
    let text = std::fs::read_to_string(lock_path).ok()?;
    let trimmed = text.strip_prefix('\u{feff}').unwrap_or(&text);
    match serde_json::from_str::<serde_json::Value>(trimmed) {
        Ok(value @ serde_json::Value::Object(_)) => Some(value),
        _ => None,
    }
}

/// Whether the existing claim at `lock_path` may be taken over
/// (upstream `_abandoned`).
fn claim_abandoned(lock_path: &Path, now_epoch: i64, image: &str) -> bool {
    match claim_owner_alive(read_claim_owner(lock_path).as_ref(), image) {
        Some(alive) => !alive,
        None => {
            let modified = std::fs::metadata(lock_path)
                .and_then(|m| m.modified())
                .ok()
                .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                .map(|d| d.as_secs() as i64);
            match modified {
                Some(mtime) => now_epoch - mtime > CURATOR_CLAIM_STALE_SECS,
                None => false,
            }
        }
    }
}

fn guard_lock_path(lock_path: &Path) -> PathBuf {
    let file_name = lock_path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "curator-run".to_owned());
    lock_path.with_file_name(format!("{file_name}.guard"))
}

/// One claimant's handle on the run claim. An absent ID is the
/// upstream "lock dir cannot be created, run anyway" fallback:
/// the pass proceeds but there is nothing to release.
struct ClaimHandle {
    lock_path: PathBuf,
    id: Option<String>,
}

impl ClaimHandle {
    fn release(&self) -> std::io::Result<()> {
        let Some(id) = self.id.as_deref() else {
            return Ok(());
        };
        let guard_path = guard_lock_path(&self.lock_path);
        let guard_file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&guard_path)?;
        let mut guard = fd_lock::RwLock::new(guard_file);
        let _held = guard.write()?;
        let owner = read_claim_owner(&self.lock_path);
        let recorded = owner
            .as_ref()
            .and_then(|o| o.get("claim_id"))
            .and_then(serde_json::Value::as_str);
        if recorded == Some(id)
            && let Err(error) = std::fs::remove_file(&self.lock_path)
            && error.kind() != std::io::ErrorKind::NotFound
        {
            return Err(error);
        }
        Ok(())
    }
}

impl Drop for ClaimHandle {
    fn drop(&mut self) {
        if let Some(id) = self.id.as_deref() {
            // Never hold the registry mutex while acquiring the file guard.
            // If a takeover wins the guard, release checks the new owner's ID.
            active_claim_ids().remove(id);
        }
        if let Err(error) = self.release() {
            eprintln!(
                "hermes-agent gateway: curator: cannot release claim {} ({error})",
                self.lock_path.display()
            );
        }
    }
}

/// Outcome of a claim attempt.
enum ClaimOutcome {
    Held(ClaimHandle),
    /// A live (or unprovably-live, non-stale) owner holds the claim.
    Refused,
}

/// O_EXCL-create the claim file with this process's owner record.
/// `false` when the file already exists (or cannot be created).
fn try_create_claim(lock_path: &Path, image: &str, claim_id: &str) -> bool {
    let mut file = match std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(lock_path)
    {
        Ok(file) => file,
        Err(_) => return false,
    };
    let owner = serde_json::json!({
        "pid": std::process::id(),
        "start": proc_start_token(std::process::id()).unwrap_or_default(),
        "machine": machine_token(),
        "image": image,
        "claim_id": claim_id,
    });
    let body = format!("{owner}\n");
    // Register before publishing the record so a concurrent contender
    // cannot see a new file with a seemingly abandoned local owner.
    active_claim_ids().insert(claim_id.to_owned());
    if file.write_all(body.as_bytes()).is_err() {
        let _ = std::fs::remove_file(lock_path);
        active_claim_ids().remove(claim_id);
        return false;
    }
    true
}

/// Claim one curator pass for `home` (upstream `claim_run`).
fn claim_run(home: &Path, now_epoch: i64, image: &str) -> ClaimOutcome {
    let lock_path = curator_claim_path(home);
    if let Some(parent) = lock_path.parent()
        && let Err(e) = std::fs::create_dir_all(parent)
    {
        eprintln!(
            "hermes-agent gateway: curator: cannot create lock dir {} ({e}); running this pass without the cross-process claim",
            parent.display()
        );
        return ClaimOutcome::Held(ClaimHandle {
            lock_path,
            id: None,
        });
    }
    let claim_id = hermes_contracts::Uuid::new_v4().simple().to_string();
    let held = || {
        ClaimOutcome::Held(ClaimHandle {
            lock_path: lock_path.clone(),
            id: Some(claim_id.clone()),
        })
    };
    if try_create_claim(&lock_path, image, &claim_id) {
        return held();
    }
    // Contended: judge + takeover under the guard lock.
    let guard_path = guard_lock_path(&lock_path);
    let guard_file = match std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&guard_path)
    {
        Ok(file) => file,
        Err(_) => return ClaimOutcome::Refused,
    };
    let mut guard = fd_lock::RwLock::new(guard_file);
    let Ok(_held_guard) = guard.write() else {
        return ClaimOutcome::Refused;
    };
    if try_create_claim(&lock_path, image, &claim_id) {
        return held();
    }
    if !claim_abandoned(&lock_path, now_epoch, image) {
        return ClaimOutcome::Refused;
    }
    let _ = std::fs::remove_file(&lock_path);
    if try_create_claim(&lock_path, image, &claim_id) {
        held()
    } else {
        ClaimOutcome::Refused
    }
}

/// What one profile's tick decided this cycle.
#[derive(Debug, Clone, PartialEq)]
pub enum CuratorProfileOutcome {
    /// A real prune pass ran and its state was persisted.
    Ran {
        summary: String,
        counts: hermes_skills::TransitionCounts,
        duration_secs: f64,
        report_dir: Option<PathBuf>,
        /// Transitions applied but the state save failed (named,
        /// never claimed clean).
        state_save_error: Option<String>,
    },
    /// First observation: `last_run_at` seeded, one interval deferred.
    Seeded,
    /// `curator.enabled` is false.
    SkippedDisabled,
    /// `.curator_state` `paused` is true.
    SkippedPaused,
    /// Last run is younger than `interval_hours`.
    SkippedNotDue { last_run_at: String },
    /// Measured idle below `min_idle_hours`.
    SkippedNotIdle { idle_secs: f64, required_secs: f64 },
    /// The cross-process claim is held elsewhere.
    SkippedLocked,
    /// The emergency stop is engaged.
    SkippedEstop,
    /// No `<home>/skills` directory to curate.
    SkippedNoSkillsDir,
    /// `.curator_state` unreadable; file left untouched.
    RefusedUnreadableState { error: String },
    /// The pass failed before completing (nothing claimed beyond
    /// what the error names).
    Failed { error: String },
}

/// One tick cycle's per-profile outcomes.
#[derive(Debug, Default)]
pub struct CuratorCycleReport {
    pub profiles: Vec<(String, CuratorProfileOutcome)>,
}

impl CuratorCycleReport {
    pub fn outcome_for(&self, profile: &str) -> Option<&CuratorProfileOutcome> {
        self.profiles
            .iter()
            .find(|(name, _)| name == profile)
            .map(|(_, outcome)| outcome)
    }
}

/// Measured chat inactivity for one profile: seconds since the
/// newest of the daemon start and the profile's latest session
/// activity in its own `state.db` (read-only open; any failure
/// leaves the daemon-start floor). Mirrors the Desktop serve
/// host's `max(started_at, session last_active)` idle measure.
#[allow(clippy::cast_possible_truncation)]
fn measured_idle_secs(info: &ProfileInfo, now_epoch: i64, process_start_epoch: i64) -> f64 {
    let mut last_activity = process_start_epoch;
    let db = info.home.join("state.db");
    if db.is_file()
        && let Ok(store) = hermes_store::ReadOnlyStore::open_read_only(&db)
        && let Ok(latest) = store.with_connection(|conn| {
            let mut stmt = conn.prepare(
                "SELECT COALESCE(MAX(COALESCE(last_activity_at, started_at)), 0) FROM sessions",
            )?;
            let value: f64 = stmt.query_row([], |row| row.get(0))?;
            Ok(value)
        })
        && latest > 0.0
    {
        let latest_epoch = latest as i64;
        last_activity = last_activity.max(latest_epoch);
    }
    (now_epoch - last_activity).max(0) as f64
}

/// Skill names referenced by any cron job (structured `skills`
/// list, plus whole-word payload matches) — treated as protected
/// by the transitions (upstream `_cron_referenced_skills`; the
/// CLI's `cron_referenced_skill_names` composition). A missing
/// store yields an empty set, and unreadable stores report errors.
fn cron_referenced_skill_names(home: &Path, known: &[String]) -> Result<HashSet<String>, String> {
    let db = home.join("cron.db");
    let jobs = hermes_cron::CronReader::open(&db)
        .and_then(|reader| reader.list_jobs())
        .map_err(|e| format!("cannot list cron jobs: {e}"))?;
    Ok(known
        .iter()
        .filter(|name| {
            jobs.iter().any(|job| {
                job.skills.iter().any(|skill| skill == *name)
                    || job
                        .payload
                        .split(|c: char| !(c.is_alphanumeric() || c == '-' || c == '_'))
                        .any(|token| token == name.as_str())
            })
        })
        .cloned()
        .collect())
}

/// Idle-measurement seam: `(profile, now_epoch)` in, idle
/// seconds out. Production measures real session activity (see
/// [`measured_idle_secs`]); tests inject constants.
pub type CuratorIdleFn = dyn Fn(&ProfileInfo, i64) -> f64 + Send + Sync;

/// The hourly curator driver over every profile under one
/// effective root. The prune pass is synchronous local file work
/// (ledger + discovery + transitions), so cycles run via
/// `spawn_blocking` like the goals watcher's.
pub struct CuratorDriver {
    root: PathBuf,
    python_root: Option<PathBuf>,
    /// Process-env snapshot captured once at construction (the
    /// same snapshot `serve` shares with the cron/goals drivers);
    /// per-profile judge secrets resolve against it in memory.
    env_snapshot: Arc<hermes_agent::turn_factory::ProcessEnvSnapshot>,
    /// Injected consolidation-fork turn runner (tests install a
    /// fake that stages drafts directly). `None` in production:
    /// the stage builds the real restricted-registry fork runner
    /// from the per-profile `auxiliary.curator` judge.
    fork_runner: Option<Arc<hermes_skills::ConsolidationForkRunner>>,
    /// Injected idle seam (tests); `None` measures real session
    /// activity per profile (see [`measured_idle_secs`]).
    idle_fn: Option<Arc<CuratorIdleFn>>,
    /// Daemon-start epoch: the idle floor before any session
    /// activity exists (Desktop serve parity).
    process_start_epoch: i64,
    /// Claim owner image token for this driver.
    image: String,
    /// Homes already warned about in this process (once per home).
    warned: HashSet<PathBuf>,
    /// Bad bounded-config warnings issued, once per
    /// (home, key, bad value) — upstream `_warned_bad_values`.
    warned_bad: HashSet<(PathBuf, &'static str, i64)>,
}

impl CuratorDriver {
    /// Production driver (real profile enumeration over the
    /// effective root, measured idle), capturing the process env
    /// at construction.
    pub fn production(root: PathBuf, python_root: Option<PathBuf>) -> Self {
        Self::production_with_env_snapshot(
            root,
            python_root,
            Arc::new(hermes_agent::turn_factory::ProcessEnvSnapshot::capture()),
        )
    }

    /// Production driver over a process-env snapshot captured
    /// once by the caller (daemon startup, shared with the other
    /// unattended drivers).
    pub fn production_with_env_snapshot(
        root: PathBuf,
        python_root: Option<PathBuf>,
        env_snapshot: Arc<hermes_agent::turn_factory::ProcessEnvSnapshot>,
    ) -> Self {
        Self {
            root,
            python_root,
            env_snapshot,
            fork_runner: None,
            idle_fn: None,
            process_start_epoch: hermes_agent::turn_factory::now_unix_secs(),
            image: process_image_token(),
            warned: HashSet::new(),
            warned_bad: HashSet::new(),
        }
    }

    /// Builder: inject the idle-measurement seam (tests).
    pub fn with_idle_fn(mut self, idle_fn: Arc<CuratorIdleFn>) -> Self {
        self.idle_fn = Some(idle_fn);
        self
    }

    /// Builder: inject the consolidation-fork turn seam (tests
    /// install a fake staging runner; the judge gate still runs
    /// first). Mirrors the CLI context's `curator_fork_runner`.
    pub fn with_fork_runner(mut self, runner: Arc<hermes_skills::ConsolidationForkRunner>) -> Self {
        self.fork_runner = Some(runner);
        self
    }

    fn idle_for(&self, info: &ProfileInfo, now_epoch: i64) -> f64 {
        match &self.idle_fn {
            Some(f) => f(info, now_epoch),
            None => measured_idle_secs(info, now_epoch, self.process_start_epoch),
        }
    }

    fn warn_once(&mut self, home: &Path, message: &str) {
        if self.warned.insert(home.to_path_buf()) {
            eprintln!(
                "hermes-agent gateway: warning: curator driver: profile {} skipped: {}",
                home.display(),
                message
            );
        }
    }

    /// Warn once per (home, key, bad value) when a bounded
    /// `curator.*` count is < 1 and the upstream default is used
    /// instead.
    fn warn_bad_bounds(&mut self, home: &Path) {
        let text = std::fs::read_to_string(home.join("config.yaml")).unwrap_or_default();
        let value = hermes_yaml::parse_yaml_to_value(&text).unwrap_or(serde_json::Value::Null);
        let section = value
            .get("curator")
            .cloned()
            .unwrap_or_else(|| serde_json::json!({}));
        for (key, default) in BOUNDED_KEYS {
            if let Some(raw) = section.get(key).and_then(serde_json::Value::as_i64)
                && raw < 1
                && self.warned_bad.insert((home.to_path_buf(), key, raw))
            {
                eprintln!(
                    "hermes-agent gateway: curator: profile {}: curator.{key} must be >= 1 (got {raw}); using the default of {default}",
                    home.display()
                );
            }
        }
    }
}

/// Outcome of one real prune pass (before the state-bump fields
/// are folded into the outcome by the tick).
struct PassOutcome {
    summary: String,
    counts: hermes_skills::TransitionCounts,
    duration_secs: f64,
    report_dir: Option<PathBuf>,
    transition_errors: Vec<String>,
    state_save_error: Option<String>,
}

impl CuratorDriver {
    /// Consolidation stage after the prune transitions (still
    /// under the claim): returns `(summary segment, run.json
    /// fragment, REPORT.md lines)`. Every failure degrades to
    /// prune-only with the named segment; the prune counts stand.
    /// Gate order inside the stage: cron references readable →
    /// judge configured → rescan → candidates (post-prune,
    /// support-file packages excluded and named) → staging →
    /// fork runner (injected in tests, else the shared
    /// restricted turn over an ephemeral session) → applier.
    fn consolidation_stage(
        &mut self,
        info: &ProfileInfo,
        roots: &[hermes_skills::SkillRoot],
        ledger: &mut hermes_skills::UsageLedger,
        now_epoch: i64,
    ) -> (Option<String>, serde_json::Value, Vec<String>) {
        let home = &info.home;
        let judge = (|| {
            // Recover any interrupted pair before the first read. Keep every
            // .env and config.yaml read, including the builder's fallbacks and
            // timeout, inside the same snapshot. Only the judge leaves it.
            //
            // Both settings sources are locked: the effective home first,
            // then the redirected Python root (canonicalized, deduplicated —
            // aliasing roots share one acquisition). A missing redirected
            // root is absent input, never a failure.
            let canonical_home = home.canonicalize().unwrap_or_else(|_| home.clone());
            let redirected = info
                .python_root
                .as_deref()
                .filter(|root| root.symlink_metadata().is_ok())
                .map(|root| root.canonicalize().unwrap_or_else(|_| root.to_path_buf()))
                .filter(|canonical| *canonical != canonical_home);
            let _effective = hermes_config::ConfigWriteLock::acquire(home)
                .map_err(|e| format!("auxiliary.curator config snapshot unavailable: {e}"))?;
            let _redirected = redirected
                .map(|root| {
                    hermes_config::ConfigWriteLock::acquire(&root)
                        .map_err(|e| format!("auxiliary.curator config snapshot unavailable: {e}"))
                })
                .transpose()?;
            let secrets = info.secrets(&self.env_snapshot);
            if let Some(var) =
                hermes_agent::curator_fork::unresolved_aux_api_key_env_ref(home, &secrets)
            {
                return Err(format!(
                    "auxiliary.curator api_key env reference unresolved: env:{var}"
                ));
            }
            let chat_model = hermes_agent::turn_factory::resolve_chat_model(
                home,
                info.python_root.as_deref(),
                &secrets,
            );
            hermes_agent::curator_fork::make_curator_consolidator(home, &chat_model, &secrets)
                .ok_or_else(|| "no auxiliary.curator judge configured".to_owned())
        })();
        let judge = match judge {
            Ok(judge) => judge,
            Err(reason) => {
                self.warn_once(home, &format!("{reason}; prune-only this pass"));
                let segment = format!("llm: skipped ({reason})");
                return (
                    Some(segment.clone()),
                    serde_json::json!({
                        "status": "skipped",
                        "model": "",
                        "applied": [],
                        "refused": [],
                        "errors": [],
                        "note": segment,
                    }),
                    vec![segment],
                );
            }
        };
        let model = judge.model().to_owned();
        let error_outcome = |e: String| -> (Option<String>, serde_json::Value, Vec<String>) {
            let segment = format!("llm: error ({e})");
            (
                Some(segment.clone()),
                serde_json::json!({
                    "status": "error",
                    "model": model,
                    "applied": [],
                    "refused": [],
                    "errors": [e],
                }),
                vec![segment],
            )
        };
        // Rescan post-prune so candidates reflect archived sources.
        let discovered = match hermes_skills::discover_skills(roots) {
            Ok(report) => report.entries,
            Err(e) => return error_outcome(format!("cannot rescan skills: {e}")),
        };
        let profile_skills = home.join("skills");
        let mut excluded_support: Vec<String> = Vec::new();
        let mut candidate_count = 0usize;
        for entry in &discovered {
            if entry.tier != hermes_skills::RootTier::Profile {
                continue;
            }
            let Some(rec) = ledger.get(&entry.name) else {
                continue;
            };
            if rec.created_by.as_deref() != Some("agent") || rec.state == "archived" {
                continue;
            }
            if hermes_skills::curator::skill_dir_has_support_files(&entry.dir) {
                excluded_support.push(entry.name.clone());
            } else {
                candidate_count += 1;
            }
        }
        let excluded_line = |lines: &mut Vec<String>| {
            if !excluded_support.is_empty() {
                lines.push(format!(
                    "support-file package(s) excluded from consolidation candidates: {}",
                    excluded_support.join(", ")
                ));
            }
        };
        if candidate_count == 0 {
            let segment = "llm: skipped (no candidates)".to_owned();
            let mut lines = vec![segment.clone()];
            excluded_line(&mut lines);
            let mut json = serde_json::json!({
                "status": "skipped",
                "model": model,
                "applied": [],
                "refused": [],
                "errors": [],
                "note": segment,
            });
            if !excluded_support.is_empty() {
                json["support_file_packages_excluded"] =
                    serde_json::to_value(&excluded_support).unwrap_or(serde_json::Value::Null);
            }
            return (Some(segment), json, lines);
        }
        let staging = match hermes_skills::CuratorStaging::create(&profile_skills, now_epoch) {
            Ok(staging) => staging,
            Err(e) => return error_outcome(e),
        };
        let runner: Arc<hermes_skills::ConsolidationForkRunner> = match self.fork_runner.clone() {
            Some(runner) => runner,
            None => {
                let judge = judge.clone();
                let read_roots = info.skills_roots();
                let profile_home = home.clone();
                Arc::new(move |req: &hermes_skills::ConsolidationForkRequest| {
                    // Sync adapter (the pass runs on the
                    // blocking pool): scoped thread + own
                    // runtime + judge timeout around the
                    // shared async fork turn, over an
                    // ephemeral session (no DB opened).
                    let timeout = judge.timeout_duration();
                    std::thread::scope(|scope| {
                        let handle = scope.spawn(|| {
                            let runtime = tokio::runtime::Builder::new_current_thread()
                                .enable_all()
                                .build()
                                .map_err(|e| format!("cannot start curator fork runtime: {e}"))?;
                            runtime.block_on(async {
                                match tokio::time::timeout(
                                    timeout,
                                    hermes_agent::curator_fork::run_curator_fork_turn(
                                        &judge,
                                        req,
                                        &read_roots,
                                        hermes_agent::curator_fork::ephemeral_session_port(),
                                        &profile_home,
                                    ),
                                )
                                .await
                                {
                                    Ok(result) => result,
                                    Err(_) => Err(format!(
                                        "curator fork timed out after {:.1}s",
                                        timeout.as_secs_f64()
                                    )),
                                }
                            })
                        });
                        match handle.join() {
                            Ok(result) => result,
                            Err(_) => Err("curator fork thread panicked".to_owned()),
                        }
                    })
                })
            }
        };
        let scanner = hermes_security::RegexSecretScanner::new();
        // Keep the pre-turn protections for the entire apply. A removal
        // during the turn can take effect on the next pass. A newly
        // protected skill or unreadable set makes this apply refuse
        // after the runner returns, leaving the prune transitions in place.
        let known_now: Vec<String> = discovered.iter().map(|e| e.name.clone()).collect();
        let protected_now = match cron_referenced_skill_names(home, &known_now) {
            Ok(set) => set,
            Err(error) => {
                return error_outcome(format!(
                    "cron references unreadable at consolidation apply ({error}); consolidation refused"
                ));
            }
        };
        let pre_turn_protected = protected_now.clone();
        let known_for_wrap = known_now.clone();
        let home_for_wrap = home.clone();
        let inner_runner = runner.clone();
        // Fence the turn's apply against concurrent cron writers:
        // the wrapper takes the cron DB writer lock after the
        // inner fork returns and before its protection reread, and
        // parks the guard in this shared slot. The caller keeps the
        // slot alive through the synchronous
        // `run_consolidation_fork` apply, then drops it on every
        // path (apply or refusal), so no hold ever leaks.
        let consolidation_fence: Arc<std::sync::Mutex<Option<hermes_cron::WriterLockGuard>>> =
            Arc::new(std::sync::Mutex::new(None));
        let fence_for_wrap = consolidation_fence.clone();
        let wrapped_runner: Arc<hermes_skills::ConsolidationForkRunner> = Arc::new(
            move |req: &hermes_skills::ConsolidationForkRequest| {
                inner_runner(req)?;
                let guard = hermes_cron::try_acquire_writer_lock(&home_for_wrap.join("cron.db"))
                    .map_err(|error| {
                        format!(
                            "cron references unreadable at consolidation apply ({error}); consolidation refused"
                        )
                    })?;
                match cron_referenced_skill_names(&home_for_wrap, &known_for_wrap) {
                    Ok(set) => {
                        let mut newly: Vec<&str> = set
                            .difference(&pre_turn_protected)
                            .map(String::as_str)
                            .collect();
                        if newly.is_empty() {
                            *fence_for_wrap
                                .lock()
                                .unwrap_or_else(|poison| poison.into_inner()) = Some(guard);
                            Ok(())
                        } else {
                            newly.sort_unstable();
                            drop(guard);
                            Err(format!(
                                "cron references changed during consolidation turn (newly protected: {}); consolidation refused",
                                newly.join(", ")
                            ))
                        }
                    }
                    Err(error) => {
                        drop(guard);
                        Err(format!(
                            "cron references unreadable at consolidation apply ({error}); consolidation refused"
                        ))
                    }
                }
            },
        );
        // `run_consolidation_fork` deletes the staging dir on
        // every path (success, runner failure, malformed manifest).
        let fork = match hermes_skills::run_consolidation_fork(
            ledger,
            &discovered,
            &protected_now,
            &profile_skills,
            &staging,
            &*wrapped_runner,
            now_epoch,
            false,
            Some(&scanner),
        ) {
            Ok(fork) => fork,
            Err(e) => {
                consolidation_fence
                    .lock()
                    .unwrap_or_else(|poison| poison.into_inner())
                    .take();
                return error_outcome(e);
            }
        };
        consolidation_fence
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .take();
        let outcome = fork.outcome;
        let segment = format!(
            "llm: {} consolidated, {} refused",
            outcome.applied.len(),
            outcome.refused.len()
        );
        let mut lines = vec![segment.clone()];
        let mut applied_json = Vec::new();
        for a in &outcome.applied {
            lines.push(format!("consolidated {} into {}", a.from, a.into));
            applied_json.push(serde_json::json!({
                "from": a.from, "into": a.into, "created": a.created,
            }));
        }
        let mut refused_json = Vec::new();
        for r in &outcome.refused {
            lines.push(format!("consolidation refused {}: {}", r.name, r.reason));
            refused_json.push(serde_json::json!({"name": r.name, "reason": r.reason}));
        }
        for e in &outcome.errors {
            lines.push(format!("  ! {e}"));
        }
        excluded_line(&mut lines);
        lines.push(
            "consolidation fork stages SKILL.md bodies only; support files are not merged in this build."
                .to_owned(),
        );
        let mut json = serde_json::json!({
            "status": "ran",
            "model": model,
            "applied": applied_json,
            "refused": refused_json,
            "errors": outcome.errors,
        });
        if !excluded_support.is_empty() {
            json["support_file_packages_excluded"] =
                serde_json::to_value(&excluded_support).unwrap_or(serde_json::Value::Null);
        }
        (Some(segment), json, lines)
    }

    /// One real prune pass for a due, idle, claimed profile: the
    /// CLI curator composition (snapshot → transitions → report →
    /// state bump) over the profile's own files. Errors before
    /// the transitions abort the pass with nothing bumped; a
    /// state-save failure after applied transitions is carried in
    /// the outcome, never hidden.
    fn run_pass(
        &mut self,
        info: &ProfileInfo,
        cfg: &CuratorConfig,
        now_epoch: i64,
    ) -> Result<PassOutcome, String> {
        let home = &info.home;
        let profile_skills = home.join("skills");
        let ledger_path = profile_skills.join(".usage.json");
        let mut ledger = hermes_skills::UsageLedger::load(&ledger_path)
            .map_err(|e| format!("usage ledger unreadable ({e}); the file was left untouched"))?;
        let roots: Vec<hermes_skills::SkillRoot> = info
            .skills_roots()
            .iter()
            .map(|root| {
                hermes_skills::SkillRoot::new(
                    root.clone(),
                    if root == &profile_skills {
                        hermes_skills::RootTier::Profile
                    } else {
                        hermes_skills::RootTier::Bundled
                    },
                )
            })
            .collect();
        let discovered = hermes_skills::discover_skills(&roots)
            .map_err(|e| format!("cannot scan skills: {e}; nothing was changed"))?
            .entries;
        let known_names: Vec<String> = discovered.iter().map(|e| e.name.clone()).collect();
        // Verify the cron-referenced set under the claim BEFORE any
        // snapshot or transition: an unreadable cron store aborts the
        // pass fail-closed with nothing changed.
        if let Err(error) = cron_referenced_skill_names(home, &known_names) {
            return Err(format!(
                "cron references unreadable at apply ({error}); run aborted before any transition"
            ));
        }
        let started = std::time::Instant::now();
        // Pre-change snapshot (never on a failed run): failure
        // aborts BEFORE any transition (CLI parity).
        let mut snapshot_id: Option<String> = None;
        if cfg.backup_enabled {
            match hermes_skills::snapshot_skills(
                &profile_skills,
                "pre-run",
                cfg.backup_keep,
                now_epoch,
            ) {
                Ok(info) => snapshot_id = info.map(|s| s.id),
                Err(e) => {
                    return Err(format!(
                        "pre-run snapshot failed ({e}); run aborted, nothing was changed"
                    ));
                }
            }
        }
        // Re-read immediately before transitions in case a cron job
        // was added while the snapshot ran. The cron DB writer lock
        // is taken first and held through the transitions, so a
        // concurrent writer cannot commit a new skill reference
        // between the read and the apply (a read alone could miss
        // its uncommitted job). Contention refuses on the existing
        // path with the lock error. The sidecar lock needs no
        // `cron.db`, so first creation is fenced too. Dropped right
        // after the apply so the later consolidation stage can take
        // its own fence (same-process flock would self-contend).
        let cron_writer_fence = hermes_cron::try_acquire_writer_lock(&home.join("cron.db"))
            .map_err(|error| {
                format!(
                    "cron references unreadable at apply ({error}); run aborted before any transition"
                )
            })?;
        let protected = match cron_referenced_skill_names(home, &known_names) {
            Ok(set) => set,
            Err(error) => {
                return Err(format!(
                    "cron references unreadable at apply ({error}); run aborted before any transition"
                ));
            }
        };
        let outcome = hermes_skills::apply_automatic_transitions(
            &mut ledger,
            &discovered,
            &protected,
            &profile_skills,
            now_epoch,
            cfg.stale_after_days,
            cfg.archive_after_days,
            false,
        )
        .map_err(|e| format!("transitions failed: {e}"))?;
        drop(cron_writer_fence);
        let counts = outcome.counts.clone();
        // Consolidation stage (still under the claim; every gate
        // in tick_profile already passed, so no model call can
        // happen before this point). Duration below includes it.
        let (llm_segment, consolidation_json, consolidation_lines) = if cfg.consolidate {
            self.consolidation_stage(info, &roots, &mut ledger, now_epoch)
        } else {
            (None, serde_json::json!({"status": "off"}), Vec::new())
        };
        let duration_secs = started.elapsed().as_secs_f64();
        let mut summary = format!(
            "auto: {} marked stale, {} archived, {} reactivated",
            counts.marked_stale, counts.archived, counts.reactivated
        );
        if let Some(segment) = &llm_segment {
            summary.push_str(&format!("; {segment}"));
        }
        // Per-run report (best-effort, upstream/TUI shape): a
        // failed write is named and the previous report path
        // stays in state.
        let stamp = format_stamp(now_epoch);
        let reports_root = home.join("logs").join("curator");
        let mut report_dir = reports_root.join(&stamp);
        let mut suffix = 0u32;
        while report_dir.exists() {
            suffix += 1;
            report_dir = reports_root.join(format!("{stamp}-{suffix}"));
        }
        let report_payload = serde_json::json!({
            "started_at": format_iso_epoch(now_epoch),
            "duration_seconds": duration_secs,
            "dry_run": false,
            "snapshot_id": snapshot_id,
            "consolidation": consolidation_json,
            "auto_transitions": {
                "marked_stale": counts.marked_stale,
                "archived": counts.archived,
                "reactivated": counts.reactivated,
                "checked": counts.checked,
                "seeded": counts.seeded,
            },
        });
        let mut report_md = format!(
            "# Curator run {stamp}\n\n- checked: {}\n- marked stale: {}\n- archived: {}\n- reactivated: {}\n- seeded/reanchored: {}\n",
            counts.checked, counts.marked_stale, counts.archived, counts.reactivated, counts.seeded
        );
        let list_line = |label: &str, names: &[String], md: &mut String| {
            if !names.is_empty() {
                md.push_str(&format!("- {label}: {}\n", names.join(", ")));
            }
        };
        list_line("marked stale", &outcome.stale_names, &mut report_md);
        list_line("archived", &outcome.archived_names, &mut report_md);
        list_line("reactivated", &outcome.reactivated_names, &mut report_md);
        list_line("reanchored", &outcome.reanchored_names, &mut report_md);
        for err in &outcome.errors {
            report_md.push_str(&format!("- error: {err}\n"));
        }
        if !consolidation_lines.is_empty() {
            report_md.push_str("\n## Consolidation\n\n");
            for line in &consolidation_lines {
                report_md.push_str(&format!("- {line}\n"));
            }
        }
        let report_dir_written = (|| -> Result<(), String> {
            std::fs::create_dir_all(&report_dir)
                .map_err(|e| format!("cannot create {}: {e}", report_dir.display()))?;
            let run_json = format!(
                "{}\n",
                serde_json::to_string_pretty(&report_payload).unwrap_or_default()
            );
            hermes_config::atomic_write_preserving_mode(
                &report_dir.join("run.json"),
                run_json.as_bytes(),
                0o644,
            )
            .map_err(|e| {
                format!(
                    "cannot write {}: {e}",
                    report_dir.join("run.json").display()
                )
            })?;
            hermes_config::atomic_write_preserving_mode(
                &report_dir.join("REPORT.md"),
                report_md.as_bytes(),
                0o644,
            )
            .map_err(|e| {
                format!(
                    "cannot write {}: {e}",
                    report_dir.join("REPORT.md").display()
                )
            })
        })();
        let written_report_dir = match &report_dir_written {
            Ok(()) => Some(report_dir.clone()),
            Err(e) => {
                eprintln!(
                    "hermes-agent gateway: curator: profile={} report write failed: {e}",
                    info.name
                );
                None
            }
        };
        let state_save_error = update_curator_state(home, curator_state_defaults, |state| {
            // Legacy run fields belong to the pass as well.
            let object = state.as_object_mut().expect("curator state is an object");
            object.remove("runs");
            object.remove("summary");
            let prev_runs = state
                .get("run_count")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0);
            state["run_count"] = serde_json::json!(prev_runs.saturating_add(1));
            state["last_run_at"] = serde_json::json!(format_iso_epoch(now_epoch));
            state["last_run_summary"] = serde_json::json!(summary);
            state["last_run_duration_seconds"] = serde_json::json!(duration_secs);
            if let Some(dir) = &written_report_dir {
                state["last_report_path"] = serde_json::json!(dir.display().to_string());
            }
            true
        })
        .err()
        .map(|e| e.to_string());
        Ok(PassOutcome {
            summary,
            counts,
            duration_secs,
            report_dir: written_report_dir,
            transition_errors: outcome.errors,
            state_save_error,
        })
    }

    /// One profile's tick at `now_epoch` (see module docs for the
    /// gate order).
    fn tick_profile(&mut self, info: &ProfileInfo, now_epoch: i64) -> CuratorProfileOutcome {
        let home = &info.home;
        if !home.join("skills").is_dir() {
            return CuratorProfileOutcome::SkippedNoSkillsDir;
        }
        let cfg = CuratorConfig::at(home);
        self.warn_bad_bounds(home);
        if !cfg.enabled {
            return CuratorProfileOutcome::SkippedDisabled;
        }
        // Estop stops tick work before any state write (seeding
        // included): an engaged emergency stop means no new work.
        if hermes_agent::policy::estop_is_engaged(home) {
            eprintln!(
                "hermes-agent gateway: curator: profile={} skipped: emergency stop engaged ({})",
                info.name,
                hermes_agent::policy::estop_paused_notice(home)
            );
            return CuratorProfileOutcome::SkippedEstop;
        }
        let state = match load_curator_state(home) {
            Ok(state) => state,
            Err(error) => {
                self.warn_once(home, &error);
                return CuratorProfileOutcome::RefusedUnreadableState { error };
            }
        };
        if state.get("paused").and_then(serde_json::Value::as_bool) == Some(true) {
            return CuratorProfileOutcome::SkippedPaused;
        }
        // Interval gate with first-observation seeding.
        let last_run_text = state
            .get("last_run_at")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default()
            .to_owned();
        let last_run_epoch = parse_iso_epoch(&last_run_text);
        let Some(last_run_epoch) = last_run_epoch else {
            let mut outcome = CuratorProfileOutcome::Seeded;
            let result = update_curator_state(home, curator_state_defaults, |latest| {
                if latest.get("paused").and_then(serde_json::Value::as_bool) == Some(true) {
                    outcome = CuratorProfileOutcome::SkippedPaused;
                    return false;
                }
                if let Some(last_run_at) = latest
                    .get("last_run_at")
                    .and_then(serde_json::Value::as_str)
                    .filter(|time| parse_iso_epoch(time).is_some())
                {
                    outcome = CuratorProfileOutcome::SkippedNotDue {
                        last_run_at: last_run_at.to_owned(),
                    };
                    return false;
                }
                latest["last_run_at"] = serde_json::json!(format_iso_epoch(now_epoch));
                latest["last_run_summary"] = serde_json::json!(CURATOR_SEED_SUMMARY);
                true
            });
            if let Err(error) = result {
                let error = format!("cannot seed curator state: {error}");
                eprintln!(
                    "hermes-agent gateway: curator: profile={} {error}",
                    info.name
                );
                return CuratorProfileOutcome::Failed { error };
            }
            if outcome == CuratorProfileOutcome::Seeded {
                eprintln!(
                    "hermes-agent gateway: curator: profile={} seeded (first run deferred one interval)",
                    info.name
                );
            }
            return outcome;
        };
        let interval_secs = i64::try_from(cfg.interval_hours)
            .unwrap_or(i64::MAX)
            .saturating_mul(3600);
        if now_epoch - last_run_epoch < interval_secs {
            return CuratorProfileOutcome::SkippedNotDue {
                last_run_at: last_run_text,
            };
        }
        // Idle gate.
        let required_secs = cfg.min_idle_hours * 3600.0;
        let idle_secs = self.idle_for(info, now_epoch);
        if idle_secs < required_secs {
            return CuratorProfileOutcome::SkippedNotIdle {
                idle_secs,
                required_secs,
            };
        }
        // Cross-process claim.
        let claim = match claim_run(home, now_epoch, &self.image) {
            ClaimOutcome::Held(handle) => handle,
            ClaimOutcome::Refused => {
                eprintln!(
                    "hermes-agent gateway: curator: profile={} skipped_locked: another process holds the curator-run claim",
                    info.name
                );
                return CuratorProfileOutcome::SkippedLocked;
            }
        };
        let result = self.run_pass(info, &cfg, now_epoch);
        // Release before returning (Drop does it too; explicit
        // here so the ordering is obvious at the call site).
        drop(claim);
        match result {
            Ok(pass) => {
                eprintln!(
                    "hermes-agent gateway: curator: profile={} {} (checked={}, duration={:.3}s)",
                    info.name, pass.summary, pass.counts.checked, pass.duration_secs
                );
                for err in &pass.transition_errors {
                    eprintln!(
                        "hermes-agent gateway: curator: profile={} transition error: {err}",
                        info.name
                    );
                }
                if let Some(error) = &pass.state_save_error {
                    eprintln!(
                        "hermes-agent gateway: curator: profile={} WARNING: transitions were applied and saved to the ledger, but curator state was not updated: {error}",
                        info.name
                    );
                }
                CuratorProfileOutcome::Ran {
                    summary: pass.summary,
                    counts: pass.counts,
                    duration_secs: pass.duration_secs,
                    report_dir: pass.report_dir,
                    state_save_error: pass.state_save_error,
                }
            }
            Err(error) => {
                eprintln!(
                    "hermes-agent gateway: curator: profile={} pass failed: {error}",
                    info.name
                );
                CuratorProfileOutcome::Failed { error }
            }
        }
    }

    /// Manual one-profile run (dashboard POST /api/curator/run):
    /// enabled/estop/paused/claim gates apply, but the interval
    /// and idle gates are forced past (explicit operator action),
    /// and first-observation seeding does not defer the pass.
    pub fn run_now(&mut self, info: &ProfileInfo, now_epoch: i64) -> CuratorProfileOutcome {
        let home = &info.home;
        if !home.join("skills").is_dir() {
            return CuratorProfileOutcome::SkippedNoSkillsDir;
        }
        let cfg = CuratorConfig::at(home);
        self.warn_bad_bounds(home);
        if !cfg.enabled {
            return CuratorProfileOutcome::SkippedDisabled;
        }
        if hermes_agent::policy::estop_is_engaged(home) {
            eprintln!(
                "hermes-agent gateway: curator: profile={} skipped: emergency stop engaged ({})",
                info.name,
                hermes_agent::policy::estop_paused_notice(home)
            );
            return CuratorProfileOutcome::SkippedEstop;
        }
        let state = match load_curator_state(home) {
            Ok(state) => state,
            Err(error) => {
                self.warn_once(home, &error);
                return CuratorProfileOutcome::RefusedUnreadableState { error };
            }
        };
        if state.get("paused").and_then(serde_json::Value::as_bool) == Some(true) {
            return CuratorProfileOutcome::SkippedPaused;
        }
        let claim = match claim_run(home, now_epoch, &self.image) {
            ClaimOutcome::Held(handle) => handle,
            ClaimOutcome::Refused => {
                eprintln!(
                    "hermes-agent gateway: curator: profile={} skipped_locked: another process holds the curator-run claim",
                    info.name
                );
                return CuratorProfileOutcome::SkippedLocked;
            }
        };
        let result = self.run_pass(info, &cfg, now_epoch);
        drop(claim);
        match result {
            Ok(pass) => CuratorProfileOutcome::Ran {
                summary: pass.summary,
                counts: pass.counts,
                duration_secs: pass.duration_secs,
                report_dir: pass.report_dir,
                state_save_error: pass.state_save_error,
            },
            Err(error) => CuratorProfileOutcome::Failed { error },
        }
    }

    /// One cycle at `now_epoch`: re-enumerate profiles, tick each
    /// with a `skills/` tree. Returns per-profile outcomes.
    pub fn tick_cycle_at(&mut self, now_epoch: i64) -> CuratorCycleReport {
        let mut report = CuratorCycleReport::default();
        for info in enumerate_profiles(&self.root, self.python_root.as_deref()) {
            let outcome = self.tick_profile(&info, now_epoch);
            report.profiles.push((info.name.clone(), outcome));
        }
        report
    }

    /// Poll forever on the hourly cadence until shutdown flips.
    /// Each cycle runs on the blocking pool (sync file/seam work);
    /// aborting this task at shutdown does not cancel an in-flight
    /// blocking cycle — its claim releases on drop and the
    /// process exit reaps the thread.
    pub async fn run(self, mut shutdown_rx: ShutdownReceiver) {
        let driver = Arc::new(std::sync::Mutex::new(self));
        loop {
            let shared = driver.clone();
            let now = hermes_agent::turn_factory::now_unix_secs();
            let _ = tokio::task::spawn_blocking(move || {
                let mut driver = shared.lock().unwrap_or_else(|poison| poison.into_inner());
                driver.tick_cycle_at(now);
            })
            .await;
            tokio::select! {
                _ = shutdown_rx.wait_for(|v| *v) => break,
                _ = tokio::time::sleep(Duration::from_secs(CURATOR_DRIVER_INTERVAL_SECS)) => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::Ordering;

    const NOW: i64 = 1_800_000_000;

    fn iso(epoch: i64) -> String {
        format_iso_epoch(epoch)
    }

    /// Seed a TempDir profile home with one agent-created skill
    /// whose last activity is `last_used_epoch`.
    fn seed_skill(home: &Path, name: &str, last_used_epoch: i64) {
        let dir = home.join("skills").join(name);
        std::fs::create_dir_all(&dir).expect("skill dir");
        std::fs::write(
            dir.join("SKILL.md"),
            format!("---\nname: {name}\n---\n# {name}\nbody"),
        )
        .expect("skill body");
        let ledger = serde_json::json!({
            name: {
                "created_by": "agent",
                "use_count": 3,
                "last_used_at": iso(last_used_epoch),
                "created_at": iso(last_used_epoch - 90 * 86_400),
                "state": "active",
            }
        });
        std::fs::write(
            home.join("skills").join(".usage.json"),
            serde_json::to_string_pretty(&ledger).expect("ledger json"),
        )
        .expect("ledger");
    }

    fn write_state(home: &Path, state: serde_json::Value) {
        std::fs::write(
            curator_state_path(home),
            serde_json::to_string_pretty(&state).expect("state json"),
        )
        .expect("state file");
    }

    fn read_state(home: &Path) -> serde_json::Value {
        let text = std::fs::read_to_string(curator_state_path(home)).expect("state file");
        serde_json::from_str(&text).expect("state json")
    }

    fn write_config(home: &Path, yaml: &str) {
        std::fs::write(home.join("config.yaml"), yaml).expect("config");
    }

    fn driver_idle(root: PathBuf, idle_secs: f64) -> CuratorDriver {
        CuratorDriver::production(root, None)
            .with_idle_fn(Arc::new(move |_info: &ProfileInfo, _now: i64| idle_secs))
    }

    fn env_empty() -> Arc<hermes_agent::turn_factory::ProcessEnvSnapshot> {
        Arc::new(hermes_agent::turn_factory::ProcessEnvSnapshot::from_vars(
            Vec::<(&str, &str)>::new(),
        ))
    }

    fn env_with_key() -> Arc<hermes_agent::turn_factory::ProcessEnvSnapshot> {
        Arc::new(hermes_agent::turn_factory::ProcessEnvSnapshot::from_vars([
            ("OPENAI_API_KEY", "test-key-not-real"),
        ]))
    }

    fn write_consolidate_judge_config(home: &Path) {
        write_config(
            home,
            "curator:\n  consolidate: true\nauxiliary:\n  curator:\n    provider: openai\n    model: fake-judge\n",
        );
    }

    fn write_due_state(home: &Path) {
        write_state(
            home,
            serde_json::json!({
                "last_run_at": iso(NOW - 200 * 3600),
                "paused": false,
                "run_count": 0,
            }),
        );
    }

    /// Two recent agent skills (prune leaves both active, so both
    /// stay consolidation candidates).
    fn seed_recent_pair(home: &Path) {
        let mut records = serde_json::Map::new();
        for name in ["src-a", "src-b"] {
            let dir = home.join("skills").join(name);
            std::fs::create_dir_all(&dir).expect("skill dir");
            std::fs::write(
                dir.join("SKILL.md"),
                format!("---\nname: {name}\n---\n# {name}\nbody"),
            )
            .expect("skill body");
            records.insert(
                name.to_owned(),
                serde_json::json!({
                    "created_by": "agent",
                    "use_count": 3,
                    "last_used_at": iso(NOW),
                    "created_at": iso(NOW - 90 * 86_400),
                    "state": "active",
                }),
            );
        }
        std::fs::write(
            home.join("skills").join(".usage.json"),
            serde_json::to_string_pretty(&serde_json::Value::Object(records)).expect("ledger json"),
        )
        .expect("ledger");
    }

    fn fork_driver(
        home: &Path,
        env: Arc<hermes_agent::turn_factory::ProcessEnvSnapshot>,
        runner: Arc<hermes_skills::ConsolidationForkRunner>,
        idle_secs: f64,
    ) -> CuratorDriver {
        CuratorDriver::production_with_env_snapshot(home.to_path_buf(), None, env)
            .with_idle_fn(Arc::new(move |_info: &ProfileInfo, _now: i64| idle_secs))
            .with_fork_runner(runner)
    }

    /// Spy fork runner staging `src-a` -> `umbrella` like the real
    /// restricted turn would via confined writes.
    fn staging_runner(
        calls: Arc<std::sync::atomic::AtomicUsize>,
    ) -> Arc<hermes_skills::ConsolidationForkRunner> {
        Arc::new(move |req: &hermes_skills::ConsolidationForkRequest| {
            calls.fetch_add(1, Ordering::SeqCst);
            let dir = req.staging_dir.join("umbrella");
            std::fs::create_dir_all(&dir).expect("staging umbrella dir");
            std::fs::write(dir.join("SKILL.md"), "# Umbrella\nmerged body\n").expect("stage body");
            std::fs::write(
                req.staging_dir
                    .join(hermes_skills::CONSOLIDATION_MANIFEST_NAME),
                "[{\"from\":\"src-a\",\"into\":\"umbrella\",\"reason\":\"same topic\"}]",
            )
            .expect("stage manifest");
            Ok(())
        })
    }

    fn spy() -> Arc<std::sync::atomic::AtomicUsize> {
        Arc::new(std::sync::atomic::AtomicUsize::new(0))
    }

    fn read_run_json(home: &Path) -> serde_json::Value {
        let text = std::fs::read_to_string(
            home.join("logs")
                .join("curator")
                .join(format_stamp(NOW))
                .join("run.json"),
        )
        .expect("run.json");
        serde_json::from_str(&text).expect("run.json parses")
    }

    fn ledger_state(home: &Path, name: &str) -> String {
        let ledger = hermes_skills::UsageLedger::load(&home.join("skills").join(".usage.json"))
            .expect("ledger loads");
        ledger.get(name).expect("record").state.clone()
    }

    #[test]
    fn first_tick_seeds_and_defers_without_transitioning() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        // 40d idle: would archive if a pass ran.
        seed_skill(home, "old-one", NOW - 40 * 86_400);
        let mut driver = driver_idle(home.to_path_buf(), f64::INFINITY);
        let report = driver.tick_cycle_at(NOW);
        assert_eq!(
            report.outcome_for("default"),
            Some(&CuratorProfileOutcome::Seeded),
            "{report:?}"
        );
        let state = read_state(home);
        assert_eq!(state["last_run_at"], serde_json::json!(iso(NOW)));
        assert_eq!(
            state["last_run_summary"],
            serde_json::json!(CURATOR_SEED_SUMMARY)
        );
        assert_eq!(state["run_count"], serde_json::json!(0));
        assert_eq!(ledger_state(home, "old-one"), "active");
        assert!(home.join("skills").join("old-one").exists());
    }

    #[test]
    fn not_due_and_bad_interval_floor_to_default() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        seed_skill(home, "old-one", NOW - 40 * 86_400);
        // interval_hours below 1 floors to the 168h default, so a
        // run 2h ago is NOT due (a literal 0 would always be due).
        write_config(home, "curator:\n  interval_hours: 0\n");
        write_state(
            home,
            serde_json::json!({
                "last_run_at": iso(NOW - 2 * 3600),
                "paused": false,
                "run_count": 7,
            }),
        );
        let mut driver = driver_idle(home.to_path_buf(), f64::INFINITY);
        let report = driver.tick_cycle_at(NOW);
        assert!(
            matches!(
                report.outcome_for("default"),
                Some(CuratorProfileOutcome::SkippedNotDue { .. })
            ),
            "{report:?}"
        );
        assert_eq!(read_state(home)["run_count"], serde_json::json!(7));
        assert_eq!(ledger_state(home, "old-one"), "active");
    }

    #[test]
    fn curator_pass_merges_run_fields_into_state_changed_after_loading() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        seed_skill(home, "old-one", NOW - 40 * 86_400);
        write_due_state(home);
        let mut driver = CuratorDriver::production(home.to_path_buf(), None).with_idle_fn(
            Arc::new(|info: &ProfileInfo, _now: i64| {
                // Simulate a pause and metadata update after the ticker
                // has read its initial state but before it saves the pass.
                write_state(
                    &info.home,
                    serde_json::json!({
                        "last_run_at": iso(NOW - 200 * 3600),
                        "paused": true,
                        "run_count": 7,
                        "last_run_summary_shown_at": iso(NOW - 1),
                        "extension_field": "present",
                    }),
                );
                f64::INFINITY
            }),
        );

        let report = driver.tick_cycle_at(NOW);

        assert!(matches!(
            report.outcome_for("default"),
            Some(CuratorProfileOutcome::Ran {
                state_save_error: None,
                ..
            })
        ));
        let saved = read_state(home);
        assert_eq!(saved["paused"], true);
        assert_eq!(saved["last_run_summary_shown_at"], iso(NOW - 1));
        assert_eq!(saved["extension_field"], "present");
        assert_eq!(saved["run_count"], 8);
        assert_eq!(saved["last_run_at"], iso(NOW));
    }

    #[test]
    fn curator_pass_reports_busy_state_lock_without_waiting() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        seed_skill(home, "old-one", NOW - 40 * 86_400);
        write_due_state(home);
        let file = std::fs::File::create(curator_state_path(home).with_extension("lock")).unwrap();
        let mut lock = fd_lock::RwLock::new(file);
        let guard = lock.try_write().expect("hold dashboard pause lock");
        let mut driver = driver_idle(home.to_path_buf(), f64::INFINITY);

        let report = std::thread::scope(|scope| {
            let (send, receive) = std::sync::mpsc::channel();
            scope.spawn(move || send.send(driver.tick_cycle_at(NOW)).ok());
            let result = receive.recv_timeout(Duration::from_secs(10));
            drop(guard);
            result.expect("pass must return while the pause lock is held")
        });

        let Some(CuratorProfileOutcome::Ran {
            state_save_error: Some(error),
            ..
        }) = report.outcome_for("default")
        else {
            panic!("expected a reported save error, got {report:?}");
        };
        assert!(error.contains("cannot lock curator state"), "{error}");
        assert_eq!(read_state(home)["run_count"], 0);
    }

    #[test]
    fn due_and_idle_runs_pass_and_persists_last_run() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        seed_skill(home, "old-one", NOW - 40 * 86_400);
        write_state(
            home,
            serde_json::json!({
                "last_run_at": iso(NOW - 200 * 3600),
                "paused": false,
                "run_count": 3,
                "legacy_marker": "kept",
            }),
        );
        let mut driver = driver_idle(home.to_path_buf(), 100_000.0);
        let report = driver.tick_cycle_at(NOW);
        let outcome = report.outcome_for("default").expect("outcome");
        let CuratorProfileOutcome::Ran {
            summary,
            counts,
            report_dir,
            state_save_error,
            ..
        } = outcome
        else {
            panic!("expected Ran, got {outcome:?}");
        };
        assert_eq!(counts.archived, 1, "{outcome:?}");
        assert_eq!(state_save_error, &None);
        assert!(summary.contains("1 archived"), "{summary}");
        // Real effects: dir archived, ledger flipped.
        assert!(!home.join("skills").join("old-one").exists());
        assert!(
            home.join("skills")
                .join(".archive")
                .join("old-one")
                .join("SKILL.md")
                .exists()
        );
        assert_eq!(ledger_state(home, "old-one"), "archived");
        // Persisted last-run state.
        let state = read_state(home);
        assert_eq!(state["last_run_at"], serde_json::json!(iso(NOW)));
        assert_eq!(state["run_count"], serde_json::json!(4));
        assert_eq!(state["legacy_marker"], serde_json::json!("kept"));
        assert!(
            state["last_run_summary"]
                .as_str()
                .expect("summary")
                .contains("1 archived")
        );
        assert!(state["last_run_duration_seconds"].is_number());
        let report_dir = report_dir.as_ref().expect("report dir recorded");
        assert!(report_dir.join("run.json").is_file());
        assert!(report_dir.join("REPORT.md").is_file());
        assert_eq!(
            state["last_report_path"].as_str(),
            Some(report_dir.display().to_string()).as_deref()
        );
        // Claim released after the pass.
        assert!(!curator_claim_path(home).exists());
    }

    #[test]
    fn due_but_not_idle_skips_without_state_change() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        seed_skill(home, "old-one", NOW - 40 * 86_400);
        let last = iso(NOW - 200 * 3600);
        write_state(
            home,
            serde_json::json!({
                "last_run_at": last,
                "paused": false,
                "run_count": 2,
            }),
        );
        let mut driver = driver_idle(home.to_path_buf(), 60.0);
        let report = driver.tick_cycle_at(NOW);
        assert!(
            matches!(
                report.outcome_for("default"),
                Some(CuratorProfileOutcome::SkippedNotIdle { idle_secs, required_secs })
                    if *idle_secs == 60.0 && *required_secs == 2.0 * 3600.0
            ),
            "{report:?}"
        );
        let state = read_state(home);
        assert_eq!(state["last_run_at"], serde_json::json!(last));
        assert_eq!(state["run_count"], serde_json::json!(2));
        assert_eq!(ledger_state(home, "old-one"), "active");
    }

    #[test]
    fn disabled_and_paused_skip_without_writes() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        seed_skill(home, "old-one", NOW - 40 * 86_400);
        write_config(home, "curator:\n  enabled: false\n");
        let mut driver = driver_idle(home.to_path_buf(), f64::INFINITY);
        let report = driver.tick_cycle_at(NOW);
        assert_eq!(
            report.outcome_for("default"),
            Some(&CuratorProfileOutcome::SkippedDisabled),
            "{report:?}"
        );
        assert!(
            !curator_state_path(home).exists(),
            "disabled tick must not seed state"
        );

        write_config(home, "curator:\n  enabled: true\n");
        write_state(
            home,
            serde_json::json!({
                "last_run_at": iso(NOW - 200 * 3600),
                "paused": true,
                "run_count": 5,
            }),
        );
        let report = driver.tick_cycle_at(NOW);
        assert_eq!(
            report.outcome_for("default"),
            Some(&CuratorProfileOutcome::SkippedPaused),
            "{report:?}"
        );
        assert_eq!(read_state(home)["run_count"], serde_json::json!(5));
        assert_eq!(ledger_state(home, "old-one"), "active");
    }

    #[test]
    fn estop_skips_before_any_state_write() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        seed_skill(home, "old-one", NOW - 40 * 86_400);
        assert!(!hermes_agent::policy::estop_is_engaged(home));
        hermes_agent::policy::estop_engage(home, "test halt").expect("engage estop");
        let mut driver = driver_idle(home.to_path_buf(), f64::INFINITY);
        let report = driver.tick_cycle_at(NOW);
        assert_eq!(
            report.outcome_for("default"),
            Some(&CuratorProfileOutcome::SkippedEstop),
            "{report:?}"
        );
        assert!(
            !curator_state_path(home).exists(),
            "estop tick must not even seed state"
        );
        assert_eq!(ledger_state(home, "old-one"), "active");
        assert!(hermes_agent::policy::estop_disengage(home));
    }

    #[test]
    fn unreadable_state_refused_and_left_byte_identical() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        seed_skill(home, "old-one", NOW - 40 * 86_400);
        std::fs::write(curator_state_path(home), "not json at all").expect("corrupt state");
        let mut driver = driver_idle(home.to_path_buf(), f64::INFINITY);
        let report = driver.tick_cycle_at(NOW);
        assert!(
            matches!(
                report.outcome_for("default"),
                Some(CuratorProfileOutcome::RefusedUnreadableState { .. })
            ),
            "{report:?}"
        );
        assert_eq!(
            std::fs::read_to_string(curator_state_path(home)).expect("state bytes"),
            "not json at all"
        );
        assert_eq!(ledger_state(home, "old-one"), "active");
    }

    #[test]
    fn consolidate_without_judge_records_named_skip_but_prunes() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        seed_skill(home, "old-one", NOW - 40 * 86_400);
        write_config(home, "curator:\n  consolidate: true\n");
        write_due_state(home);
        let calls = spy();
        let mut driver = fork_driver(
            home,
            env_empty(),
            staging_runner(calls.clone()),
            f64::INFINITY,
        );
        let report = driver.tick_cycle_at(NOW);
        let outcome = report.outcome_for("default").expect("outcome");
        let CuratorProfileOutcome::Ran {
            summary, counts, ..
        } = outcome
        else {
            panic!("expected Ran, got {outcome:?}");
        };
        assert_eq!(counts.archived, 1);
        assert!(
            summary.contains("llm: skipped (no auxiliary.curator judge configured)"),
            "{summary}"
        );
        assert_eq!(
            calls.load(Ordering::SeqCst),
            0,
            "no judge means no fork call"
        );
        let run_json = read_run_json(home);
        assert_eq!(
            run_json["consolidation"]["status"],
            serde_json::json!("skipped")
        );
    }

    #[test]
    fn consolidation_skips_with_a_notice_while_profile_config_is_locked() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        seed_recent_pair(home);
        write_consolidate_judge_config(home);
        write_due_state(home);
        let _held = hermes_config::ConfigWriteLock::acquire(home).expect("hold config lock");
        let calls = spy();
        let mut driver = fork_driver(
            home,
            env_with_key(),
            staging_runner(calls.clone()),
            f64::INFINITY,
        );

        let report = driver.tick_cycle_at(NOW);

        assert!(matches!(
            report.outcome_for("default"),
            Some(CuratorProfileOutcome::Ran { .. })
        ));
        assert_eq!(calls.load(Ordering::SeqCst), 0, "fork skipped");
        let run = read_run_json(home);
        assert_eq!(run["consolidation"]["status"], "skipped");
        let note = run["consolidation"]["note"].as_str().expect("skip notice");
        assert!(note.contains("auxiliary.curator config snapshot unavailable"));
        assert!(note.contains("locked by another writer"));
    }

    #[test]
    fn consolidation_recovers_the_config_pair_and_releases_its_lock_before_the_fork() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        seed_recent_pair(home);
        write_due_state(home);
        let config = "curator:\n  consolidate: true\nauxiliary:\n  curator:\n    provider: openai\n    model: prior-judge\n    base_url: https://prior.invalid/v1\n    api_key: env:PRIOR_CURATOR_TEST_KEY\n";
        write_config(home, config);
        std::fs::write(home.join("config.yaml.hermes-bak"), config).unwrap();
        std::fs::write(
            home.join(".env.hermes-bak"),
            "PRIOR_CURATOR_TEST_KEY=fixture-prior\n",
        )
        .unwrap();
        std::fs::write(home.join(".env"), "NEXT_CURATOR_TEST_KEY=fixture-next\n").unwrap();
        std::fs::write(
            home.join(hermes_config::AUX_MANIFEST_NAME),
            serde_json::json!({
                "generation": "interrupted",
                "env_existed": true,
                "config_existed": true,
                "state": "prepared",
            })
            .to_string(),
        )
        .unwrap();
        let calls = spy();
        let stage = staging_runner(calls.clone());
        let fork_home = home.to_path_buf();
        let runner = Arc::new(move |req: &hermes_skills::ConsolidationForkRequest| {
            let lock = hermes_config::ConfigWriteLock::acquire(&fork_home)
                .expect("the config lock is free before the fork");
            drop(lock);
            stage(req)
        });
        let mut driver = fork_driver(home, env_empty(), runner, f64::INFINITY);

        let report = driver.tick_cycle_at(NOW);

        assert!(matches!(
            report.outcome_for("default"),
            Some(CuratorProfileOutcome::Ran { .. })
        ));
        assert_eq!(
            calls.load(Ordering::SeqCst),
            1,
            "fork saw the recovered key"
        );
        assert_eq!(read_run_json(home)["consolidation"]["model"], "prior-judge");
        assert!(!hermes_config::ConfigWriteLock::recovery_pending(home).unwrap());
    }

    #[test]
    fn lock_held_by_live_owner_skips_and_dead_owner_is_taken_over() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        seed_skill(home, "old-one", NOW - 40 * 86_400);
        write_state(
            home,
            serde_json::json!({
                "last_run_at": iso(NOW - 200 * 3600),
                "paused": false,
                "run_count": 1,
            }),
        );
        let lock_path = curator_claim_path(home);
        std::fs::create_dir_all(lock_path.parent().expect("locks dir")).expect("locks");

        // Live owner: a real sleeping child with its real start
        // token and this machine's boot id. Skipped when procfs
        // is unavailable (CI hosts without /proc).
        let mut child = std::process::Command::new("sleep")
            .arg("30")
            .spawn()
            .expect("sleep child");
        let child_pid = child.id();
        let Some(start) = proc_start_token(child_pid) else {
            let _ = child.kill();
            let _ = child.wait();
            return;
        };
        let owner = serde_json::json!({
            "pid": child_pid,
            "start": start,
            "machine": machine_token(),
            "image": "other-image",
        });
        std::fs::write(&lock_path, format!("{owner}\n")).expect("claim file");
        let mut driver = driver_idle(home.to_path_buf(), f64::INFINITY);
        let report = driver.tick_cycle_at(NOW);
        assert_eq!(
            report.outcome_for("default"),
            Some(&CuratorProfileOutcome::SkippedLocked),
            "{report:?}"
        );
        assert_eq!(ledger_state(home, "old-one"), "active");
        assert!(lock_path.exists(), "live claim untouched");

        // Kill the child: the claim is now provably dead and the
        // next tick takes over and runs the pass.
        child.kill().expect("kill child");
        let _ = child.wait();
        let report = driver.tick_cycle_at(NOW);
        assert!(
            matches!(
                report.outcome_for("default"),
                Some(CuratorProfileOutcome::Ran { .. })
            ),
            "{report:?}"
        );
        assert_eq!(ledger_state(home, "old-one"), "archived");
        assert!(!lock_path.exists(), "claim released after takeover pass");
    }

    #[test]
    fn stale_unprovable_claim_is_taken_over() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        seed_skill(home, "old-one", NOW - 40 * 86_400);
        write_state(
            home,
            serde_json::json!({
                "last_run_at": iso(NOW - 200 * 3600),
                "paused": false,
                "run_count": 1,
            }),
        );
        let lock_path = curator_claim_path(home);
        std::fs::create_dir_all(lock_path.parent().expect("locks dir")).expect("locks");
        // Owner on another machine: unprovable either way.
        let owner = serde_json::json!({
            "pid": 424242,
            "start": "12345",
            "machine": "other-machine",
            "image": "other-image",
        });
        std::fs::write(&lock_path, format!("{owner}\n")).expect("claim file");
        // Age relative to the fake clock with GNU touch; skip
        // the test when touch cannot age files (the real mtime
        // is far from the fake NOW, so relative aging is the
        // only meaningful setup).
        let age_to = |epoch: i64| {
            std::process::Command::new("touch")
                .args(["-d", &format!("@{epoch}")])
                .arg(&lock_path)
                .status()
                .map(|s| s.success())
                .unwrap_or(false)
        };
        if !age_to(NOW - 60) {
            return;
        }
        // Fresh (vs fake now) unprovable claim: not stale, held.
        let mut driver = driver_idle(home.to_path_buf(), f64::INFINITY);
        let report = driver.tick_cycle_at(NOW);
        assert_eq!(
            report.outcome_for("default"),
            Some(&CuratorProfileOutcome::SkippedLocked),
            "fresh unprovable claim must hold: {report:?}"
        );
        // Past the stale horizon: taken over.
        if !age_to(NOW - 7200) {
            return;
        }
        let report = driver.tick_cycle_at(NOW);
        assert!(
            matches!(
                report.outcome_for("default"),
                Some(CuratorProfileOutcome::Ran { .. })
            ),
            "stale unprovable claim must be taken over: {report:?}"
        );
    }

    #[tokio::test]
    async fn run_once_with_shutdown_already_flipped_exits_after_one_cycle() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().to_path_buf();
        seed_skill(&home, "old-one", NOW - 40 * 86_400);
        let (tx, rx) = crate::shutdown_pair();
        tx.send(true).expect("flip shutdown");
        let driver = driver_idle(home.clone(), f64::INFINITY);
        // Real clock in run(): seeding uses wall now, so the
        // assertion is on state existence, not the fake NOW.
        driver.run(rx).await;
        assert!(curator_state_path(&home).is_file(), "one cycle ran");
        let state = read_state(&home);
        assert_eq!(
            state["last_run_summary"],
            serde_json::json!(CURATOR_SEED_SUMMARY)
        );
    }

    #[test]
    fn consolidate_with_fake_fork_applies_and_releases_claim() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        seed_recent_pair(home);
        write_consolidate_judge_config(home);
        write_due_state(home);
        let calls = spy();
        let mut driver = fork_driver(
            home,
            env_with_key(),
            staging_runner(calls.clone()),
            f64::INFINITY,
        );
        let report = driver.tick_cycle_at(NOW);
        let outcome = report.outcome_for("default").expect("outcome");
        let CuratorProfileOutcome::Ran { summary, .. } = outcome else {
            panic!("expected Ran, got {outcome:?}");
        };
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert!(
            summary.contains("llm: 1 consolidated, 0 refused"),
            "{summary}"
        );
        assert_eq!(
            std::fs::read_to_string(home.join("skills/umbrella/SKILL.md")).expect("umbrella"),
            "# Umbrella\nmerged body\n"
        );
        assert!(!home.join("skills/src-a").exists());
        assert!(home.join("skills/.archive/src-a/SKILL.md").exists());
        assert_eq!(ledger_state(home, "src-a"), "archived");
        let ledger = hermes_skills::UsageLedger::load(&home.join("skills/.usage.json"))
            .expect("ledger loads");
        assert!(ledger.get("umbrella").is_some(), "umbrella recorded");
        let audit = hermes_skills::list_audit(home);
        assert!(
            audit
                .iter()
                .any(|e| e.action == "consolidate" && e.skill == "src-a" && e.actor == "curator"),
            "{audit:?}"
        );
        let run_json = read_run_json(home);
        assert_eq!(
            run_json["consolidation"]["status"],
            serde_json::json!("ran")
        );
        assert_eq!(
            run_json["consolidation"]["model"],
            serde_json::json!("fake-judge")
        );
        assert_eq!(
            run_json["consolidation"]["applied"][0]["from"],
            serde_json::json!("src-a")
        );
        assert_eq!(
            run_json["consolidation"]["applied"][0]["into"],
            serde_json::json!("umbrella")
        );
        assert_eq!(
            run_json["consolidation"]["applied"][0]["created"],
            serde_json::json!(true)
        );
        assert!(run_json["duration_seconds"].is_number());
        let staging_root = home.join("skills/.curator_staging");
        if staging_root.exists() {
            let leftovers: Vec<_> = std::fs::read_dir(&staging_root)
                .expect("staging root")
                .flatten()
                .collect();
            assert!(leftovers.is_empty(), "staging deleted: {leftovers:?}");
        }
        assert!(!curator_claim_path(home).exists(), "claim released");
        let report_md = std::fs::read_to_string(
            home.join("logs/curator")
                .join(format_stamp(NOW))
                .join("REPORT.md"),
        )
        .expect("REPORT.md");
        assert!(
            report_md.contains("consolidation fork stages SKILL.md bodies only"),
            "{report_md}"
        );
    }

    #[test]
    fn consolidate_runner_error_keeps_prune_only() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        seed_recent_pair(home);
        write_consolidate_judge_config(home);
        write_due_state(home);
        let failing: Arc<hermes_skills::ConsolidationForkRunner> =
            Arc::new(|_req: &hermes_skills::ConsolidationForkRequest| {
                Err("provider error: provider down".to_owned())
            });
        let mut driver = fork_driver(home, env_with_key(), failing, f64::INFINITY);
        let report = driver.tick_cycle_at(NOW);
        let outcome = report.outcome_for("default").expect("outcome");
        let CuratorProfileOutcome::Ran { summary, .. } = outcome else {
            panic!("expected Ran, got {outcome:?}");
        };
        assert!(
            summary.contains("llm: error (provider error: provider down)"),
            "{summary}"
        );
        assert!(home.join("skills/src-a").exists(), "source intact");
        assert!(!home.join("skills/umbrella").exists());
        let run_json = read_run_json(home);
        assert_eq!(
            run_json["consolidation"]["status"],
            serde_json::json!("error")
        );
    }

    #[test]
    fn consolidate_off_never_calls_the_fork() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        seed_recent_pair(home);
        write_config(home, "curator:\n  consolidate: false\n");
        write_due_state(home);
        let calls = spy();
        let mut driver = fork_driver(
            home,
            env_with_key(),
            staging_runner(calls.clone()),
            f64::INFINITY,
        );
        let report = driver.tick_cycle_at(NOW);
        assert!(matches!(
            report.outcome_for("default"),
            Some(CuratorProfileOutcome::Ran { .. })
        ));
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        let run_json = read_run_json(home);
        assert_eq!(
            run_json["consolidation"]["status"],
            serde_json::json!("off")
        );
    }

    #[test]
    fn consolidate_without_candidates_skips_named() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        // Prune archives the only skill, leaving no candidates.
        seed_skill(home, "old-one", NOW - 40 * 86_400);
        write_consolidate_judge_config(home);
        write_due_state(home);
        let calls = spy();
        let mut driver = fork_driver(
            home,
            env_with_key(),
            staging_runner(calls.clone()),
            f64::INFINITY,
        );
        let report = driver.tick_cycle_at(NOW);
        let outcome = report.outcome_for("default").expect("outcome");
        let CuratorProfileOutcome::Ran {
            summary, counts, ..
        } = outcome
        else {
            panic!("expected Ran, got {outcome:?}");
        };
        assert_eq!(counts.archived, 1);
        assert!(
            summary.contains("llm: skipped (no candidates)"),
            "{summary}"
        );
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        let run_json = read_run_json(home);
        assert_eq!(
            run_json["consolidation"]["status"],
            serde_json::json!("skipped")
        );
    }

    #[test]
    fn consolidate_gates_estop_paused_not_idle_not_due_spy_zero() {
        // estop
        {
            let dir = tempfile::tempdir().expect("tempdir");
            let home = dir.path();
            seed_recent_pair(home);
            write_consolidate_judge_config(home);
            write_due_state(home);
            hermes_agent::policy::estop_engage(home, "test halt").expect("engage estop");
            let calls = spy();
            let mut driver = fork_driver(
                home,
                env_with_key(),
                staging_runner(calls.clone()),
                f64::INFINITY,
            );
            let report = driver.tick_cycle_at(NOW);
            assert_eq!(
                report.outcome_for("default"),
                Some(&CuratorProfileOutcome::SkippedEstop),
                "{report:?}"
            );
            assert_eq!(calls.load(Ordering::SeqCst), 0);
            assert!(hermes_agent::policy::estop_disengage(home));
        }
        // paused
        {
            let dir = tempfile::tempdir().expect("tempdir");
            let home = dir.path();
            seed_recent_pair(home);
            write_consolidate_judge_config(home);
            write_state(
                home,
                serde_json::json!({
                    "last_run_at": iso(NOW - 200 * 3600),
                    "paused": true,
                    "run_count": 0,
                }),
            );
            let calls = spy();
            let mut driver = fork_driver(
                home,
                env_with_key(),
                staging_runner(calls.clone()),
                f64::INFINITY,
            );
            let report = driver.tick_cycle_at(NOW);
            assert_eq!(
                report.outcome_for("default"),
                Some(&CuratorProfileOutcome::SkippedPaused),
                "{report:?}"
            );
            assert_eq!(calls.load(Ordering::SeqCst), 0);
        }
        // not idle
        {
            let dir = tempfile::tempdir().expect("tempdir");
            let home = dir.path();
            seed_recent_pair(home);
            write_consolidate_judge_config(home);
            write_due_state(home);
            let calls = spy();
            let mut driver = fork_driver(home, env_with_key(), staging_runner(calls.clone()), 60.0);
            let report = driver.tick_cycle_at(NOW);
            assert!(
                matches!(
                    report.outcome_for("default"),
                    Some(CuratorProfileOutcome::SkippedNotIdle { .. })
                ),
                "{report:?}"
            );
            assert_eq!(calls.load(Ordering::SeqCst), 0);
        }
        // not due
        {
            let dir = tempfile::tempdir().expect("tempdir");
            let home = dir.path();
            seed_recent_pair(home);
            write_consolidate_judge_config(home);
            write_state(
                home,
                serde_json::json!({
                    "last_run_at": iso(NOW - 3600),
                    "paused": false,
                    "run_count": 3,
                }),
            );
            let calls = spy();
            let mut driver = fork_driver(
                home,
                env_with_key(),
                staging_runner(calls.clone()),
                f64::INFINITY,
            );
            let report = driver.tick_cycle_at(NOW);
            assert!(
                matches!(
                    report.outcome_for("default"),
                    Some(CuratorProfileOutcome::SkippedNotDue { .. })
                ),
                "{report:?}"
            );
            assert_eq!(calls.load(Ordering::SeqCst), 0);
        }
    }

    #[test]
    fn consolidate_locked_claim_spy_zero() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        seed_recent_pair(home);
        write_consolidate_judge_config(home);
        write_due_state(home);
        let lock_path = curator_claim_path(home);
        std::fs::create_dir_all(lock_path.parent().expect("locks dir")).expect("locks");
        let owner = serde_json::json!({
            "pid": 424242,
            "start": "12345",
            "machine": "other-machine",
            "image": "other-image",
        });
        std::fs::write(&lock_path, format!("{owner}\n")).expect("claim file");
        let aged = std::process::Command::new("touch")
            .args(["-d", &format!("@{}", NOW - 60)])
            .arg(&lock_path)
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if !aged {
            return;
        }
        let calls = spy();
        let mut driver = fork_driver(
            home,
            env_with_key(),
            staging_runner(calls.clone()),
            f64::INFINITY,
        );
        let report = driver.tick_cycle_at(NOW);
        assert_eq!(
            report.outcome_for("default"),
            Some(&CuratorProfileOutcome::SkippedLocked),
            "{report:?}"
        );
        assert_eq!(calls.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn unreadable_cron_store_at_apply_aborts_pass_named() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        seed_recent_pair(home);
        write_consolidate_judge_config(home);
        write_due_state(home);
        // The profile's own cron.db as garbage bytes: opening /
        // listing it fails, so the refreshed cron set at apply is
        // unreadable and the pass refuses its pruning — named
        // failure, no transition, no state advance.
        std::fs::write(home.join("cron.db"), b"not a database at all").expect("corrupt cron.db");
        let calls = spy();
        let mut driver = fork_driver(
            home,
            env_with_key(),
            staging_runner(calls.clone()),
            f64::INFINITY,
        );
        let report = driver.tick_cycle_at(NOW);
        let outcome = report.outcome_for("default").expect("outcome");
        let CuratorProfileOutcome::Failed { error } = outcome else {
            panic!("expected Failed (unreadable cron set at apply), got {outcome:?}");
        };
        assert!(
            error.contains("cron references unreadable at apply"),
            "{error}"
        );
        assert_eq!(calls.load(Ordering::SeqCst), 0, "fork never ran");
        assert!(home.join("skills/src-a/SKILL.md").exists());
        assert_eq!(ledger_state(home, "src-a"), "active");
        assert_eq!(
            read_state(home)["run_count"],
            serde_json::json!(0),
            "state not advanced as clean"
        );
    }

    #[test]
    fn curator_archive_refuses_while_cron_writer_owned() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        seed_skill(home, "old-one", NOW - 40 * 86_400);
        write_due_state(home);
        // A live cron writer holds the DB lock with an uncommitted
        // reference: the reader sees no job, but the archive must
        // still refuse rather than race the writer's commit.
        let cron_db = home.join("cron.db");
        let held = hermes_cron::try_acquire_writer_lock(&cron_db).expect("hold writer lock");
        let mut driver = driver_idle(home.to_path_buf(), f64::INFINITY);
        let report = driver.tick_cycle_at(NOW);
        let outcome = report.outcome_for("default").expect("outcome");
        let CuratorProfileOutcome::Failed { error } = outcome else {
            panic!("expected Failed (writer-held cron lock), got {outcome:?}");
        };
        assert!(
            error.contains("cron references unreadable at apply"),
            "{error}"
        );
        assert!(error.contains("writer lock"), "{error}");
        assert!(
            home.join("skills/old-one/SKILL.md").exists(),
            "stale skill must not move while the cron writer holds the lock"
        );
        assert_eq!(ledger_state(home, "old-one"), "active");
        assert_eq!(
            read_state(home)["run_count"],
            serde_json::json!(0),
            "state not advanced as clean"
        );
        drop(held);

        // The writer commits a job referencing the skill; the next
        // pass sees it and keeps the skill active.
        let store = hermes_cron::CronStore::open(&cron_db).expect("cron store");
        let mut job = hermes_cron::NewJob::prompt(
            hermes_cron::Schedule::interval(60).expect("schedule"),
            "nightly review",
        );
        job.skills = vec!["old-one".to_owned()];
        let now = jiff::Timestamp::new(NOW, 0)
            .expect("timestamp")
            .to_zoned_datetime(jiff::tz::TimeZone::UTC);
        store.create_job(&job, &now).expect("create cron job");
        drop(store);
        let mut driver = driver_idle(home.to_path_buf(), f64::INFINITY);
        let report = driver.tick_cycle_at(NOW);
        let outcome = report.outcome_for("default").expect("outcome");
        let CuratorProfileOutcome::Ran { counts, .. } = outcome else {
            panic!("expected Ran (protected skill kept), got {outcome:?}");
        };
        assert_eq!(counts.archived, 0, "{outcome:?}");
        assert!(
            home.join("skills/old-one/SKILL.md").exists(),
            "cron-referenced skill stays live"
        );
        assert_eq!(ledger_state(home, "old-one"), "active");
    }

    #[test]
    fn consolidate_support_file_package_excluded_and_named() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        seed_recent_pair(home);
        // src-pkg: a support-file package (references/) next to
        // its SKILL.md; it must be excluded, never flattened.
        let pkg = home.join("skills/src-pkg");
        std::fs::create_dir_all(pkg.join("references")).expect("pkg refs");
        std::fs::write(
            pkg.join("SKILL.md"),
            "---\nname: src-pkg\n---\n# src-pkg\nbody",
        )
        .expect("pkg body");
        std::fs::write(pkg.join("references/guide.md"), "support detail").expect("support file");
        {
            let ledger_path = home.join("skills/.usage.json");
            let mut ledger = hermes_skills::UsageLedger::load(&ledger_path).expect("ledger");
            ledger
                .seed_record_if_missing("src-pkg", &iso(NOW))
                .expect("seed pkg");
            // seed_record_if_missing stamps now; created_by stays
            // unset, so set the pair's shape via a fresh file merge.
            let mut value: serde_json::Value =
                serde_json::from_str(&std::fs::read_to_string(&ledger_path).expect("ledger text"))
                    .expect("ledger json");
            value["src-pkg"] = serde_json::json!({
                "created_by": "agent",
                "use_count": 1,
                "last_used_at": iso(NOW),
                "created_at": iso(NOW - 90 * 86_400),
                "state": "active",
            });
            std::fs::write(
                &ledger_path,
                serde_json::to_string_pretty(&value).expect("ledger json"),
            )
            .expect("ledger rewrite");
        }
        write_consolidate_judge_config(home);
        write_due_state(home);
        let calls = spy();
        let prompts: Arc<std::sync::Mutex<Vec<String>>> =
            Arc::new(std::sync::Mutex::new(Vec::new()));
        let prompts_seen = prompts.clone();
        let base = staging_runner(calls.clone());
        let runner: Arc<hermes_skills::ConsolidationForkRunner> =
            Arc::new(move |req: &hermes_skills::ConsolidationForkRequest| {
                prompts_seen
                    .lock()
                    .expect("prompts lock")
                    .push(req.user.clone());
                base(req)
            });
        let mut driver = fork_driver(home, env_with_key(), runner, f64::INFINITY);
        let report = driver.tick_cycle_at(NOW);
        let outcome = report.outcome_for("default").expect("outcome");
        let CuratorProfileOutcome::Ran { summary, .. } = outcome else {
            panic!("expected Ran, got {outcome:?}");
        };
        assert!(
            summary.contains("llm: 1 consolidated, 0 refused"),
            "{summary}"
        );
        let seen = prompts.lock().expect("prompts lock");
        assert_eq!(seen.len(), 1);
        assert!(
            seen[0].contains("src-a"),
            "plain skill prompted: {}",
            seen[0]
        );
        assert!(
            !seen[0].contains("src-pkg"),
            "support package excluded from fork prompt: {}",
            seen[0]
        );
        drop(seen);
        assert!(
            home.join("skills/src-pkg/SKILL.md").exists(),
            "package intact"
        );
        assert!(home.join("skills/src-pkg/references/guide.md").exists());
        let run_json = read_run_json(home);
        assert_eq!(
            run_json["consolidation"]["support_file_packages_excluded"],
            serde_json::json!(["src-pkg"])
        );
        let report_md = std::fs::read_to_string(
            home.join("logs/curator")
                .join(format_stamp(NOW))
                .join("REPORT.md"),
        )
        .expect("REPORT.md");
        assert!(report_md.contains("src-pkg"), "{report_md}");
    }

    #[test]
    fn same_process_claim_stays_live_without_procfs_and_legacy_claim_still_expires() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let lock_path = curator_claim_path(home);
        let image = process_image_token();
        let ClaimOutcome::Held(claim) = claim_run(home, NOW, &image) else {
            panic!("first claim refused");
        };
        let mut owner = read_claim_owner(&lock_path).expect("owner record");
        owner["start"] = serde_json::json!("");
        owner["machine"] = serde_json::json!("");
        std::fs::write(&lock_path, owner.to_string()).unwrap();
        let now = hermes_agent::turn_factory::now_unix_secs();
        let stale_time = now + CURATOR_CLAIM_STALE_SECS + 60;
        assert!(matches!(
            claim_run(home, stale_time, &image),
            ClaimOutcome::Refused
        ));

        owner["image"] = serde_json::json!("older-process-image");
        owner.as_object_mut().unwrap().remove("claim_id");
        std::fs::write(&lock_path, owner.to_string()).unwrap();
        assert!(!claim_abandoned(&lock_path, now, &image));
        assert!(claim_abandoned(&lock_path, stale_time, &image));
        drop(claim);
    }

    #[test]
    fn finished_same_process_claim_can_be_reclaimed_without_procfs() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let lock_path = curator_claim_path(home);
        let guard_path = guard_lock_path(&lock_path);
        let image = process_image_token();
        let ClaimOutcome::Held(claim) = claim_run(home, NOW, &image) else {
            panic!("first claim refused");
        };
        let mut owner = read_claim_owner(&lock_path).expect("owner record");
        owner["start"] = serde_json::json!("");
        owner["machine"] = serde_json::json!("");
        std::fs::write(&lock_path, owner.to_string()).unwrap();
        assert!(matches!(
            claim_run(home, NOW, &image),
            ClaimOutcome::Refused
        ));

        // Replace the guard file with a directory so Drop cannot release
        // the claim. Restore access before the next run attempts takeover.
        std::fs::rename(&guard_path, home.join("claim-guard-fixture")).unwrap();
        std::fs::create_dir(&guard_path).unwrap();
        drop(claim);
        assert_eq!(read_claim_owner(&lock_path), Some(owner));
        std::fs::rename(&guard_path, home.join("blocked-guard-fixture")).unwrap();

        let ClaimOutcome::Held(replacement) = claim_run(home, NOW, &image) else {
            panic!("finished claim should be immediately reclaimable");
        };
        assert!(replacement.id.is_some());
    }

    #[test]
    fn claim_release_leaves_replacement_and_unreadable_claims_alone() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let lock_path = curator_claim_path(home);
        let image = process_image_token();
        let ClaimOutcome::Held(first) = claim_run(home, NOW, &image) else {
            panic!("first claim refused");
        };
        first.release().expect("release first claim");
        let ClaimOutcome::Held(second) = claim_run(home, NOW, &image) else {
            panic!("replacement claim refused");
        };
        let replacement = std::fs::read(&lock_path).expect("replacement claim");
        drop(first);
        assert_eq!(std::fs::read(&lock_path).unwrap(), replacement);
        drop(second);
        assert!(!lock_path.exists(), "verified owner released the claim");

        let ClaimOutcome::Held(third) = claim_run(home, NOW, &image) else {
            panic!("third claim refused");
        };
        std::fs::write(&lock_path, b"incomplete owner record").unwrap();
        drop(third);
        assert_eq!(
            std::fs::read(&lock_path).unwrap(),
            b"incomplete owner record"
        );
    }

    #[test]
    fn drivers_share_one_process_image_token() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let a = CuratorDriver::production(home.to_path_buf(), None);
        let b = CuratorDriver::production(home.to_path_buf(), None);
        assert_eq!(a.image, b.image, "one process image for every driver");
        assert_eq!(a.image, process_image_token());
        // A claim recorded by this pid with the shared image is
        // alive (never the abandoned pre-exec shape).
        let ClaimOutcome::Held(_claim) = claim_run(home, NOW, &a.image) else {
            panic!("first claim refused");
        };
        let owner = read_claim_owner(&curator_claim_path(home)).expect("owner record");
        assert_eq!(
            claim_owner_alive(Some(&owner), &b.image),
            Some(true),
            "same-process manual driver must see the live claim as alive"
        );
    }

    #[test]
    fn process_image_token_is_a_random_uuid() {
        let image = process_image_token();
        let token = hermes_contracts::Uuid::parse_str(&image).expect("process image UUID");
        assert_eq!(image, token.simple().to_string());
        assert_eq!(token.get_version_num(), 4);
        // The leading digit of the variant field carries the UUID variant bits.
        assert!(matches!(image.as_bytes()[16], b'8' | b'9' | b'a' | b'b'));
    }

    #[test]
    fn concurrent_manual_and_scheduled_refused_while_claim_held() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().to_path_buf();
        seed_recent_pair(&home);
        write_consolidate_judge_config(&home);
        write_due_state(&home);
        let entered = Arc::new(std::sync::Barrier::new(2));
        let release = Arc::new(std::sync::Barrier::new(2));
        let entered_runner = entered.clone();
        let release_runner = release.clone();
        let blocking: Arc<hermes_skills::ConsolidationForkRunner> =
            Arc::new(move |req: &hermes_skills::ConsolidationForkRequest| {
                entered_runner.wait();
                release_runner.wait();
                let dir = req.staging_dir.join("umbrella");
                std::fs::create_dir_all(&dir).expect("staging umbrella dir");
                std::fs::write(dir.join("SKILL.md"), "# Umbrella\nmerged body\n")
                    .expect("stage body");
                std::fs::write(
                    req.staging_dir
                        .join(hermes_skills::CONSOLIDATION_MANIFEST_NAME),
                    "[{\"from\":\"src-a\",\"into\":\"umbrella\",\"reason\":\"same topic\"}]",
                )
                .expect("stage manifest");
                Ok(())
            });
        let info = ProfileInfo {
            name: "default".to_owned(),
            home: home.clone(),
            root: home.clone(),
            python_root: None,
        };
        let mut first = fork_driver(&home, env_with_key(), blocking, f64::INFINITY);
        let first_info = info.clone();
        let handle = std::thread::spawn(move || first.run_now(&first_info, NOW));
        entered.wait();
        // Dashboard-style second manual run: a fresh driver in
        // this same process must be refused while the first pass
        // holds the claim.
        let second_calls = spy();
        let mut second = fork_driver(
            &home,
            env_with_key(),
            staging_runner(second_calls.clone()),
            f64::INFINITY,
        );
        assert_eq!(
            second.run_now(&info, NOW),
            CuratorProfileOutcome::SkippedLocked,
            "concurrent manual run refused"
        );
        assert_eq!(
            second_calls.load(Ordering::SeqCst),
            0,
            "second fork never ran"
        );
        // A scheduled tick in this process is refused too.
        let mut scheduled =
            fork_driver(&home, env_with_key(), staging_runner(spy()), f64::INFINITY);
        let report = scheduled.tick_cycle_at(NOW);
        assert_eq!(
            report.outcome_for("default"),
            Some(&CuratorProfileOutcome::SkippedLocked),
            "scheduled tick refused while claim held: {report:?}"
        );
        release.wait();
        let first_outcome = handle.join().expect("first pass thread");
        assert!(
            matches!(first_outcome, CuratorProfileOutcome::Ran { .. }),
            "first pass completes after release: {first_outcome:?}"
        );
        // A sequential manual run works after release (no false
        // takeover, no stuck claim).
        let mut third = fork_driver(&home, env_with_key(), staging_runner(spy()), f64::INFINITY);
        let third_outcome = third.run_now(&info, NOW);
        assert!(
            matches!(third_outcome, CuratorProfileOutcome::Ran { .. }),
            "sequential manual run after release works: {third_outcome:?}"
        );
        assert!(!curator_claim_path(&home).exists(), "claim released");
    }

    #[test]
    fn cron_job_added_during_fork_turn_refuses_consolidation() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        seed_recent_pair(home);
        write_consolidate_judge_config(home);
        write_due_state(home);
        let calls = spy();
        let base_calls = calls.clone();
        let home_for_runner = home.to_path_buf();
        let runner: Arc<hermes_skills::ConsolidationForkRunner> =
            Arc::new(move |req: &hermes_skills::ConsolidationForkRequest| {
                base_calls.fetch_add(1, Ordering::SeqCst);
                // A cron job referencing src-a lands while the
                // fork turn is in flight.
                let store = hermes_cron::CronStore::open(&home_for_runner.join("cron.db"))
                    .expect("cron store");
                let mut job = hermes_cron::NewJob::prompt(
                    hermes_cron::Schedule::interval(60).expect("schedule"),
                    "nightly review",
                );
                job.skills = vec!["src-a".to_owned()];
                let now = jiff::Timestamp::new(NOW, 0)
                    .expect("ts")
                    .to_zoned_datetime(jiff::tz::TimeZone::UTC);
                store.create_job(&job, &now).expect("create cron job");
                drop(store);
                let dir = req.staging_dir.join("umbrella");
                std::fs::create_dir_all(&dir).expect("staging umbrella dir");
                std::fs::write(dir.join("SKILL.md"), "# Umbrella\nmerged body\n")
                    .expect("stage body");
                std::fs::write(
                    req.staging_dir
                        .join(hermes_skills::CONSOLIDATION_MANIFEST_NAME),
                    "[{\"from\":\"src-a\",\"into\":\"umbrella\",\"reason\":\"same topic\"}]",
                )
                .expect("stage manifest");
                Ok(())
            });
        let mut driver = fork_driver(home, env_with_key(), runner, f64::INFINITY);
        let report = driver.tick_cycle_at(NOW);
        let outcome = report.outcome_for("default").expect("outcome");
        let CuratorProfileOutcome::Ran { summary, .. } = outcome else {
            panic!("expected Ran (prune stands), got {outcome:?}");
        };
        assert_eq!(calls.load(Ordering::SeqCst), 1, "fork turn ran");
        assert!(
            summary.contains("cron references changed during consolidation turn"),
            "{summary}"
        );
        assert!(summary.contains("newly protected: src-a"), "{summary}");
        assert!(
            home.join("skills/src-a/SKILL.md").exists(),
            "src-a archive refused"
        );
        assert_eq!(ledger_state(home, "src-a"), "active");
        assert!(!home.join("skills/umbrella").exists());
    }

    #[test]
    fn cron_job_removed_during_fork_keeps_skill_protected_for_that_pass() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        seed_recent_pair(home);
        write_consolidate_judge_config(home);
        write_due_state(home);

        let cron_db = home.join("cron.db");
        let store = hermes_cron::CronStore::open(&cron_db).expect("cron store");
        let mut job = hermes_cron::NewJob::prompt(
            hermes_cron::Schedule::interval(60).expect("schedule"),
            "nightly review",
        );
        job.skills = vec!["src-a".to_owned()];
        let now = jiff::Timestamp::new(NOW, 0)
            .expect("timestamp")
            .to_zoned_datetime(jiff::tz::TimeZone::UTC);
        let job_id = store.create_job(&job, &now).expect("create cron job").id;
        drop(store);

        let calls = spy();
        let stage = staging_runner(calls.clone());
        let runner: Arc<hermes_skills::ConsolidationForkRunner> = Arc::new(move |req| {
            let store = hermes_cron::CronStore::open(&cron_db).expect("cron store");
            assert!(
                store
                    .delete_job(&job_id)
                    .expect("remove protecting cron job")
            );
            stage(req)
        });
        let mut driver = fork_driver(home, env_with_key(), runner, f64::INFINITY);
        let report = driver.tick_cycle_at(NOW);
        assert!(
            matches!(
                report.outcome_for("default"),
                Some(CuratorProfileOutcome::Ran { .. })
            ),
            "{report:?}"
        );
        assert_eq!(calls.load(Ordering::SeqCst), 1, "fork turn ran");
        let run = read_run_json(home);
        assert_eq!(run["consolidation"]["status"], "ran");
        assert_eq!(
            run["consolidation"]["refused"],
            serde_json::json!([{"name": "src-a", "reason": "src-a is referenced by a cron job"}])
        );
        assert!(home.join("skills/src-a/SKILL.md").exists());
        assert_eq!(ledger_state(home, "src-a"), "active");
        assert!(!home.join("skills/umbrella").exists());
    }

    #[test]
    fn env_ref_unresolved_skips_before_fork() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        seed_recent_pair(home);
        write_config(
            home,
            "curator:\n  consolidate: true\nauxiliary:\n  curator:\n    provider: openai\n    model: fake-judge\n    api_key: env:CURATOR_TEST_KEY_UNSET\n",
        );
        write_due_state(home);
        let calls = spy();
        let mut driver = fork_driver(
            home,
            env_empty(),
            staging_runner(calls.clone()),
            f64::INFINITY,
        );
        let report = driver.tick_cycle_at(NOW);
        let outcome = report.outcome_for("default").expect("outcome");
        let CuratorProfileOutcome::Ran { summary, .. } = outcome else {
            panic!("expected Ran (prune stands), got {outcome:?}");
        };
        assert!(
            summary.contains(
                "llm: skipped (auxiliary.curator api_key env reference unresolved: env:CURATOR_TEST_KEY_UNSET)"
            ),
            "{summary}"
        );
        assert_eq!(
            calls.load(Ordering::SeqCst),
            0,
            "no model request on unresolved ref"
        );
        assert!(home.join("skills/src-a/SKILL.md").exists());
    }

    #[test]
    fn env_ref_resolved_from_profile_env_runs_fork() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        seed_recent_pair(home);
        write_config(
            home,
            "curator:\n  consolidate: true\nauxiliary:\n  curator:\n    provider: openai\n    model: fake-judge\n    api_key: env:CURATOR_TEST_KEY\n",
        );
        // The referenced credential lives only in this profile's
        // own .env; the process snapshot has no fallback key.
        std::fs::write(home.join(".env"), "CURATOR_TEST_KEY=fake-profile-key\n")
            .expect("profile env");
        write_due_state(home);
        let calls = spy();
        let mut driver = fork_driver(
            home,
            env_empty(),
            staging_runner(calls.clone()),
            f64::INFINITY,
        );
        let report = driver.tick_cycle_at(NOW);
        let outcome = report.outcome_for("default").expect("outcome");
        let CuratorProfileOutcome::Ran { summary, .. } = outcome else {
            panic!("expected Ran, got {outcome:?}");
        };
        assert_eq!(
            calls.load(Ordering::SeqCst),
            1,
            "resolved ref reaches the fork"
        );
        assert!(
            summary.contains("llm: 1 consolidated, 0 refused"),
            "{summary}"
        );
        assert!(
            !summary.contains("fake-profile-key"),
            "diagnostics never carry the credential value"
        );
    }

    #[test]
    fn redirected_curator_snapshot_respects_settings_source_lock() {
        fn driver_with_python(
            home: &Path,
            python: PathBuf,
            calls: Arc<std::sync::atomic::AtomicUsize>,
        ) -> CuratorDriver {
            CuratorDriver::production_with_env_snapshot(
                home.to_path_buf(),
                Some(python),
                env_with_key(),
            )
            .with_idle_fn(Arc::new(|_info: &ProfileInfo, _now: i64| f64::INFINITY))
            .with_fork_runner(staging_runner(calls))
        }

        // Separate effective + Python roots: a held redirected
        // lock degrades to prune-only with zero fork calls.
        {
            let eff = tempfile::tempdir().expect("tempdir");
            let py = tempfile::tempdir().expect("tempdir");
            let home = eff.path();
            seed_recent_pair(home);
            write_consolidate_judge_config(home);
            write_due_state(home);
            let _held =
                hermes_config::ConfigWriteLock::acquire(py.path()).expect("hold redirected lock");
            let calls = spy();
            let mut driver = driver_with_python(home, py.path().to_path_buf(), calls.clone());
            let report = driver.tick_cycle_at(NOW);
            let outcome = report.outcome_for("default").expect("outcome");
            let CuratorProfileOutcome::Ran { summary, .. } = outcome else {
                panic!("expected Ran (prune stands), got {outcome:?}");
            };
            assert!(
                summary.contains("auxiliary.curator config snapshot unavailable:"),
                "{summary}"
            );
            assert_eq!(calls.load(Ordering::SeqCst), 0, "fork never ran");
            let run = read_run_json(home);
            assert_eq!(run["consolidation"]["status"], serde_json::json!("skipped"));
            let note = run["consolidation"]["note"].as_str().expect("skip note");
            assert!(
                note.contains("auxiliary.curator config snapshot unavailable:"),
                "{note}"
            );
        }

        // Aliased roots: the canonical lock is acquired exactly
        // once (a double acquisition of the exclusive lock would
        // refuse), so a configured judge still runs the fork.
        {
            let eff = tempfile::tempdir().expect("tempdir");
            let home = eff.path();
            seed_recent_pair(home);
            write_consolidate_judge_config(home);
            write_due_state(home);
            let link = home.join("python-link");
            #[cfg(unix)]
            std::os::unix::fs::symlink(home, &link).expect("symlink python root");
            // The aliased root is also discovered under its link
            // path (pre-existing tier behavior, out of scope), so
            // the fork stages an empty manifest: what matters here
            // is that the snapshot gate passed with one acquisition
            // and the configured judge ran the fork exactly once.
            let calls = spy();
            let empty_calls = calls.clone();
            let empty: Arc<hermes_skills::ConsolidationForkRunner> =
                Arc::new(move |req: &hermes_skills::ConsolidationForkRequest| {
                    empty_calls.fetch_add(1, Ordering::SeqCst);
                    std::fs::write(
                        req.staging_dir
                            .join(hermes_skills::CONSOLIDATION_MANIFEST_NAME),
                        "[]",
                    )
                    .expect("stage empty manifest");
                    Ok(())
                });
            let mut driver = CuratorDriver::production_with_env_snapshot(
                home.to_path_buf(),
                Some(link),
                env_with_key(),
            )
            .with_idle_fn(Arc::new(|_info: &ProfileInfo, _now: i64| f64::INFINITY))
            .with_fork_runner(empty);
            let report = driver.tick_cycle_at(NOW);
            let outcome = report.outcome_for("default").expect("outcome");
            let CuratorProfileOutcome::Ran { summary, .. } = outcome else {
                panic!("expected Ran, got {outcome:?}");
            };
            assert_eq!(calls.load(Ordering::SeqCst), 1, "judge ran once");
            assert!(
                !summary.contains("config snapshot unavailable"),
                "single canonical acquisition must succeed: {summary}"
            );
            let run = read_run_json(home);
            assert_eq!(run["consolidation"]["status"], serde_json::json!("ran"));
            assert_eq!(
                run["consolidation"]["model"],
                serde_json::json!("fake-judge")
            );
        }
    }
}
