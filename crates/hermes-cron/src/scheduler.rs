//! Scheduler ticker: the interval loop and one-tick delivery.
//!
//! [`Scheduler::tick_once`] is the pure-ish core (clock injected as a
//! parameter for tests): due ids are CAS-claimed through the store — which
//! persists the `claimed` attempt row BEFORE any send
//! (ledger-before-send) — then each fired job's payload is delivered
//! through the contracts [`DeliveryPort`], and the attempt is settled
//! (`delivered`/`failed`) under the claim-token fence. Missed slots book
//! as `missed` attempts without a send (coalesce policy in
//! [`crate::store::CronStore::claim_due`]).
//!
//! `local` platform jobs are save-only (Python `deliver=local`): the
//! attempt settles `delivered` with no port call.
//!
//! Skills: jobs may carry `skills`. The delivery-only
//! [`Scheduler`] sends the stored payload verbatim and never
//! consumes them; [`AgentCronRunner`] preloads them through
//! [`CronTurnPort::assemble`] (the production port shares the
//! CLI's skill-preload assembly), exactly like manual runs.
//!
//! The delivery-only [`Scheduler`] above must NOT be spawned by
//! the daemon as-is — it would send prompt text to platforms
//! verbatim and settle local jobs `delivered` while discarding
//! agent output (fake success). The agent-running path is
//! [`AgentCronRunner`] below: per tick it opens short-lived store
//! scopes (open-claim-drop-turn-reopen-finish, so the `cron.db`
//! writer lock is never held across a turn), assembles and scans
//! the prompt BEFORE claiming, runs a real turn through the
//! injected [`CronTurnPort`] in session `cron-{job}-{attempt}`
//! (production wiring gates tools deny-prompt style), heartbeats
//! the claim every [`CRON_HEARTBEAT_INTERVAL_SECS`] seconds from a
//! reopened scope (ownership loss cancels the turn), then settles:
//! local output goes to a temp file in the verified output dir,
//! claim ownership is re-read fresh, the temp is renamed to
//! `<home>/cron/output/<job>/<ts>-<attempt>.md`, and only then does
//! the claim finish `delivered` with the final path as receipt —
//! publish-before-settle, so a delivered attempt always has its
//! file and a rename failure settles `failed` with the publish
//! error (never a delivered receipt naming a missing file); a
//! crash between rename and settle leaves the attempt `claimed`
//! for expiry recovery, whose orphan sweep removes the
//! unpublished final file. `[SILENT]` finishes
//! delivered with no file; a first-line `[CRON_FAILURE]` finishes
//! failed with its evidence; turn errors finish failed with the
//! error text. Script jobs run their pre-run script (confined to
//! `<home>/scripts/`, see [`crate::script_exec`]): agent jobs get
//! the stdout injected as a Script Output context block (empty
//! stdout skips the turn silently; failure injects a vetted
//! Script Error block and the agent still reports it), and
//! `no_agent` jobs deliver stdout verbatim with no turn at all.
//! Non-local platforms deliver through the registered
//! [`crate::delivery::CronDeliveryRegistry`] adapter when one is
//! wired (webhook by default in production); without an adapter
//! they finish failed naming the platform BEFORE any turn runs
//! (never fake-delivered). An
//! engaged emergency-stop sentinel skips the whole tick (and
//! refuses manual runs) BEFORE any claim: no attempt is booked
//! and no schedule advances. The sentinel is also rechecked at
//! claim time (after the assemble await), so a pause engaged
//! during setup still stops the claim.

use std::collections::HashSet;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use hermes_contracts::{DeliveryPort, OutboundMessage};
use jiff::ZonedDateTime as Zoned;
use tokio_util::sync::CancellationToken;

use crate::delivery::{CronDeliveryRegistry, UrlValidator};
use crate::script_exec::{ScriptOutcome, parse_wake_gate, run_job_script, script_failure_summary};
use crate::store::{
    Attempt, ClaimedJob, CronStore, CronTurnOverrides, Job, monitor_output_hash,
    schedule_payload_fingerprint, validate_job_id,
};
use crate::{CronError, CronResult};

/// Default fire-claim lease (Python `FIRE_CLAIM_TTL_SECONDS`).
pub const DEFAULT_CLAIM_TTL_SECONDS: i64 = 300;

/// Monitor prompt-injection caps (Python `cron/monitor.py`):
/// unified diff and new-output block.
pub const MONITOR_MAX_DIFF_CHARS: usize = 4000;
/// Monitor new-output cap in the injected context block.
pub const MONITOR_MAX_OUTPUT_CHARS: usize = 8000;
/// Bounded monitor-URL fetch: timeout (upstream 30 s).
pub const MONITOR_URL_TIMEOUT_SECS: u64 = 30;
/// Bounded monitor-URL fetch: body cap 256 KiB (upstream).
pub const MONITOR_URL_MAX_BYTES: usize = 262_144;
/// Bounded monitor-URL fetch: redirect hops (upstream 5).
pub const MONITOR_URL_MAX_REDIRECTS: usize = 5;
/// Snapshot filename in the job output dir (upstream `_SNAPSHOT_FILENAME`).
pub const MONITOR_SNAPSHOT_FILENAME: &str = "monitor_last_output.txt";

/// Result of one monitor-source evaluation (Python
/// `MonitorOutcome`, `cron/monitor.py`): unchanged suppresses the
/// agent run; changed/first injects `context_block`; a source
/// failure is an error, never a change, and persists nothing.
#[derive(Debug, Clone, PartialEq)]
pub enum MonitorOutcome {
    /// Output hash equals the stored stamp: no agent run this tick.
    Unchanged,
    /// First observation or changed output: run the agent with the
    /// detection block injected. `hash`/`output` are the values the
    /// caller persists BEFORE the turn (detection is the boundary).
    Changed {
        hash: String,
        output: String,
        context_block: String,
        first_run: bool,
    },
    /// The monitor source itself failed (script error / URL fetch).
    Failed { error: String },
}

/// Unified diff of old vs new monitor output (Python
/// `build_monitor_diff`: `difflib.unified_diff` with
/// `previous`/`current` labels, 3 context lines), capped at
/// [`MONITOR_MAX_DIFF_CHARS`]. Oversized inputs beyond the LCS
/// budget degrade to a whole-file `-`/`+` listing under the same
/// headers instead of an unbounded DP table.
pub fn build_monitor_diff(old: &str, new: &str) -> String {
    let old_lines: Vec<&str> = old.lines().collect();
    let new_lines: Vec<&str> = new.lines().collect();
    let mut out = String::from("--- previous\n+++ current");
    let budget = old_lines.len().checked_mul(new_lines.len());
    if budget.is_some_and(|n| n > 4_000_000) {
        for line in &old_lines {
            out.push_str(&format!("\n-{line}"));
        }
        for line in &new_lines {
            out.push_str(&format!("\n+{line}"));
        }
    } else {
        #[derive(Clone, Copy, PartialEq)]
        enum Op {
            Eq(usize, usize),
            Del(usize),
            Ins(usize),
        }
        let (n, m) = (old_lines.len(), new_lines.len());
        let mut dp = vec![vec![0usize; m + 1]; n + 1];
        for i in (0..n).rev() {
            for j in (0..m).rev() {
                dp[i][j] = if old_lines[i] == new_lines[j] {
                    dp[i + 1][j + 1] + 1
                } else {
                    dp[i + 1][j].max(dp[i][j + 1])
                };
            }
        }
        let mut ops: Vec<Op> = Vec::new();
        let (mut i, mut j) = (0usize, 0usize);
        while i < n && j < m {
            if old_lines[i] == new_lines[j] {
                ops.push(Op::Eq(i, j));
                i += 1;
                j += 1;
            } else if dp[i + 1][j] >= dp[i][j + 1] {
                ops.push(Op::Del(i));
                i += 1;
            } else {
                ops.push(Op::Ins(j));
                j += 1;
            }
        }
        while i < n {
            ops.push(Op::Del(i));
            i += 1;
        }
        while j < m {
            ops.push(Op::Ins(j));
            j += 1;
        }
        // Group changes into hunks with 3 lines of context.
        let change_at: Vec<usize> = ops
            .iter()
            .enumerate()
            .filter(|(_, op)| !matches!(op, Op::Eq(..)))
            .map(|(idx, _)| idx)
            .collect();
        if !change_at.is_empty() {
            // Hunk ranges cover each change with 3 context ops on
            // both sides, merged when they overlap or touch.
            let mut hunks: Vec<(usize, usize)> = Vec::new();
            for &idx in &change_at {
                let start = idx.saturating_sub(3);
                let end = (idx + 3).min(ops.len().saturating_sub(1));
                if let Some(last) = hunks.last_mut()
                    && start <= last.1 + 1
                {
                    last.1 = last.1.max(end);
                } else {
                    hunks.push((start, end));
                }
            }
            let hunks: Vec<(usize, usize)> = hunks.into_iter().map(|(s, e)| (s, e + 1)).collect();
            for (hs, he) in hunks {
                let (mut old_lo, mut new_lo) = (usize::MAX, usize::MAX);
                let (mut old_n, mut new_n) = (0usize, 0usize);
                for op in &ops[hs..he] {
                    match *op {
                        Op::Eq(o, nw) => {
                            old_lo = old_lo.min(o);
                            new_lo = new_lo.min(nw);
                            old_n += 1;
                            new_n += 1;
                        }
                        Op::Del(o) => {
                            old_lo = old_lo.min(o);
                            old_n += 1;
                        }
                        Op::Ins(nw) => {
                            new_lo = new_lo.min(nw);
                            new_n += 1;
                        }
                    }
                }
                // Pure-insertion/deletion hunks anchor at the
                // neighbouring line (unified-diff convention).
                let before_old = ops[..hs]
                    .iter()
                    .filter(|op| matches!(op, Op::Eq(..) | Op::Del(..)))
                    .count();
                let before_new = ops[..hs]
                    .iter()
                    .filter(|op| matches!(op, Op::Eq(..) | Op::Ins(..)))
                    .count();
                if old_lo == usize::MAX {
                    old_lo = before_old;
                }
                if new_lo == usize::MAX {
                    new_lo = before_new;
                }
                out.push_str(&format!(
                    "\n@@ -{},{} +{},{} @@",
                    old_lo + 1,
                    old_n,
                    new_lo + 1,
                    new_n
                ));
                for op in &ops[hs..he] {
                    match *op {
                        Op::Eq(o, _) => out.push_str(&format!("\n {}", old_lines[o])),
                        Op::Del(o) => out.push_str(&format!("\n-{}", old_lines[o])),
                        Op::Ins(nw) => out.push_str(&format!("\n+{}", new_lines[nw])),
                    }
                }
            }
        }
    }
    if out.chars().count() > MONITOR_MAX_DIFF_CHARS {
        let head: String = out.chars().take(MONITOR_MAX_DIFF_CHARS).collect();
        format!("{head}\n... [diff truncated]")
    } else {
        out
    }
}

/// Free-function view of the verified output dir (the
/// containment-checked constructor lives on [`AgentCronRunner`]).
fn verified_job_output_dir(home: &Path, job_id: &str) -> Result<PathBuf, String> {
    AgentCronRunner::verified_output_dir(home, job_id)
}

/// Read the last triggering monitor output snapshot for one job
/// (best effort: missing/unreadable reads as empty, upstream
/// `_read_last_output`).
fn read_monitor_snapshot(home: &Path, job_id: &str) -> String {
    let path = home
        .join("cron")
        .join("output")
        .join(job_id)
        .join(MONITOR_SNAPSHOT_FILENAME);
    std::fs::read_to_string(&path).unwrap_or_default()
}

/// Persist the hash before replacing its best-effort output snapshot.
/// Wait for the writer on a blocking worker so cron turns can keep running.
pub async fn persist_monitor_state(
    home: &Path,
    job_id: &str,
    hash: &str,
    output: &str,
    changed_ts: i64,
) -> Result<(), String> {
    let home = home.to_path_buf();
    let job_id = job_id.to_owned();
    let hash = hash.to_owned();
    let output = output.to_owned();
    tokio::task::spawn_blocking(move || {
        persist_monitor_state_blocking(&home, &job_id, &hash, &output, changed_ts)
    })
    .await
    .map_err(|e| format!("monitor state write task failed: {e}"))?
}

/// Persist one Changed detection against an already-open writer
/// store: the hash commits first, then the best-effort output
/// snapshot is replaced. An unwritable snapshot warns and
/// continues — the committed hash is never rolled back for it.
pub fn persist_monitor_state_with_store(
    store: &CronStore,
    home: &Path,
    job_id: &str,
    hash: &str,
    output: &str,
    changed_ts: i64,
) -> CronResult<()> {
    let now = jiff::Timestamp::new(changed_ts, 0)
        .map_err(|e| CronError::InvalidState("monitor changed_ts".into(), e.to_string()))?
        .to_zoned_datetime(jiff::tz::TimeZone::UTC);
    store.set_monitor_state(job_id, hash, changed_ts, &now)?;
    match verified_job_output_dir(home, job_id) {
        Ok(dir) => {
            let path = dir.join(MONITOR_SNAPSHOT_FILENAME);
            if let Err(e) = std::fs::write(&path, output) {
                eprintln!("hermes-agent cron: monitor snapshot write failed for {job_id}: {e}");
            }
        }
        Err(e) => {
            eprintln!("hermes-agent cron: monitor snapshot dir refused for {job_id}: {e}");
        }
    }
    Ok(())
}

fn persist_monitor_state_blocking(
    home: &Path,
    job_id: &str,
    hash: &str,
    output: &str,
    changed_ts: i64,
) -> Result<(), String> {
    let store = CronStore::open_interactive(&home.join("cron.db")).map_err(|e| e.to_string())?;
    persist_monitor_state_with_store(&store, home, job_id, hash, output, changed_ts)
        .map_err(|e| e.to_string())
}

/// Default monitor-URL safety check (upstream `is_safe_url`):
/// http(s) only, no userinfo, and every resolved address public.
/// Tests inject an allow-all [`UrlValidator`] for loopback
/// fixtures; production scans/DNS use this default.
fn validate_monitor_url_default(url: &str) -> Result<(), String> {
    use std::net::ToSocketAddrs as _;
    let lower = url.to_ascii_lowercase();
    let rest = if let Some(r) = lower.strip_prefix("http://") {
        r
    } else if let Some(r) = lower.strip_prefix("https://") {
        r
    } else {
        return Err(format!("monitor_url must be http(s): {url:?}"));
    };
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    if authority.is_empty() {
        return Err("monitor_url has no host".to_string());
    }
    if authority.contains('@') {
        return Err("monitor_url must not contain userinfo".to_string());
    }
    let host = if let Some(bracketed) = authority.strip_prefix('[') {
        bracketed.split(']').next().unwrap_or("")
    } else {
        authority.split(':').next().unwrap_or("")
    };
    let blocked = "monitor_url blocked: private/internal or unsafe destination \
                   (intranet monitors need a validator that allows private URLs)"
        .to_owned();
    let check_ip = |ip: std::net::IpAddr| -> Result<(), String> {
        let public = match ip {
            std::net::IpAddr::V4(v4) => {
                !(v4.is_private()
                    || v4.is_loopback()
                    || v4.is_link_local()
                    || v4.is_multicast()
                    || v4.is_unspecified()
                    || v4.is_broadcast())
            }
            std::net::IpAddr::V6(v6) => {
                let seg = v6.segments();
                !(v6.is_loopback()
                    || v6.is_unspecified()
                    || v6.is_multicast()
                    || (seg[0] & 0xfe00) == 0xfc00
                    || (seg[0] & 0xffc0) == 0xfe80)
            }
        };
        if public { Ok(()) } else { Err(blocked.clone()) }
    };
    if let Ok(ip) = host.parse::<std::net::IpAddr>() {
        return check_ip(ip);
    }
    let port: u16 = if lower.starts_with("https://") {
        443
    } else {
        80
    };
    let addrs = (host, port)
        .to_socket_addrs()
        .map_err(|e| format!("monitor_url host {host:?} does not resolve: {e}"))?;
    for addr in addrs {
        check_ip(addr.ip())?;
    }
    Ok(())
}

/// Bounded GET of a monitor URL (Python `_fetch_monitor_url`):
/// every hop re-validated, at most
/// [`MONITOR_URL_MAX_REDIRECTS`] redirects, body capped at
/// [`MONITOR_URL_MAX_BYTES`] raw bytes decoded lossily.
async fn fetch_monitor_url(url: &str, validator: Option<&UrlValidator>) -> Result<String, String> {
    let lower = url.to_ascii_lowercase();
    if !lower.starts_with("http://") && !lower.starts_with("https://") {
        return Err(format!("monitor_url must be http(s): {url:?}"));
    }
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(MONITOR_URL_TIMEOUT_SECS))
        .redirect(reqwest::redirect::Policy::none())
        .user_agent("hermes-cron-monitor")
        .build()
        .map_err(|e| format!("monitor_url fetch failed: {e}"))?;
    let validate = |candidate: &str| -> Result<(), String> {
        match validator {
            Some(v) => v(candidate).map_err(|e| {
                format!("monitor_url blocked: private/internal or unsafe destination ({e})")
            }),
            None => validate_monitor_url_default(candidate),
        }
    };
    let mut current = url.to_owned();
    for _ in 0..=MONITOR_URL_MAX_REDIRECTS {
        validate(&current)?;
        let mut resp = client
            .get(&current)
            .send()
            .await
            .map_err(|e| format!("monitor_url fetch failed: {e}"))?;
        let status = resp.status();
        if status.is_redirection() {
            let location = resp
                .headers()
                .get(reqwest::header::LOCATION)
                .and_then(|v| v.to_str().ok())
                .map(str::to_owned)
                .ok_or_else(|| "monitor_url redirect without a Location header".to_owned())?;
            let base = reqwest::Url::parse(&current)
                .map_err(|e| format!("monitor_url fetch failed: {e}"))?;
            current = base
                .join(&location)
                .map_err(|e| format!("monitor_url fetch failed: {e}"))?
                .to_string();
            continue;
        }
        if !status.is_success() {
            return Err(format!("monitor_url fetch failed: HTTP {status}"));
        }
        let mut body: Vec<u8> = Vec::new();
        while body.len() <= MONITOR_URL_MAX_BYTES {
            match resp.chunk().await {
                Ok(Some(chunk)) => body.extend_from_slice(&chunk),
                Ok(None) => break,
                Err(e) => return Err(format!("monitor_url fetch failed: {e}")),
            }
        }
        body.truncate(MONITOR_URL_MAX_BYTES);
        return Ok(String::from_utf8_lossy(&body).into_owned());
    }
    Err(format!(
        "monitor_url exceeded {MONITOR_URL_MAX_REDIRECTS} redirects"
    ))
}

/// Evaluate one job's monitor source (Python `check_monitor`):
/// run the source FIRST, hash its exact output bytes, and compare
/// against the stored stamp. Persistence is the CALLER's job via
/// [`persist_monitor_state`] (detection boundary before the turn);
/// a source failure persists nothing.
pub async fn evaluate_monitor(
    home: &Path,
    job: &Job,
    script_timeout: Duration,
    url_validator: Option<&UrlValidator>,
) -> MonitorOutcome {
    let (ok, output) =
        if let Some(script) = job.monitor_script.clone().filter(|s| !s.trim().is_empty()) {
            let script_home = home.to_path_buf();
            let workdir = job.workdir.clone();
            let interpreter = job.interpreter.clone();
            let outcome = tokio::task::spawn_blocking(move || {
                run_job_script(
                    &script_home,
                    &script,
                    workdir.as_deref(),
                    interpreter.as_deref(),
                    script_timeout,
                    &CancellationToken::new(),
                )
            })
            .await
            .unwrap_or_else(|e| ScriptOutcome {
                success: false,
                output: format!("Script execution failed: {e}"),
            });
            (outcome.success, outcome.output)
        } else if let Some(monitor_url) = job.monitor_url.clone().filter(|s| !s.trim().is_empty()) {
            match fetch_monitor_url(&monitor_url, url_validator).await {
                Ok(body) => (true, body),
                Err(error) => (false, error),
            }
        } else {
            return MonitorOutcome::Failed {
                error: "monitor job has neither monitor_script nor monitor_url".to_owned(),
            };
        };
    if !ok {
        return MonitorOutcome::Failed { error: output };
    }
    let new_hash = monitor_output_hash(&output);
    if job.monitor_hash.as_deref() == Some(new_hash.as_str()) {
        return MonitorOutcome::Unchanged;
    }
    let first_run = job.monitor_hash.is_none();
    let shown = if output.chars().count() > MONITOR_MAX_OUTPUT_CHARS {
        let head: String = output.chars().take(MONITOR_MAX_OUTPUT_CHARS).collect();
        format!("{head}\n... [output truncated]")
    } else {
        output.clone()
    };
    let current = format!("### Current output\n\n```\n{shown}\n```");
    let context_block = if first_run {
        format!(
            "## Monitor Baseline (first run)\n\nThis is the first observation of the monitored source — there is no previous output to diff against.\n\n{current}"
        )
    } else {
        let old_output = read_monitor_snapshot(home, &job.id);
        let diff = build_monitor_diff(&old_output, &output);
        format!(
            "## MONITOR CHANGE DETECTED\n\nThe monitored source's output changed since the last run.\n\n### Diff (previous → current)\n\n```diff\n{diff}\n```\n\n{current}"
        )
    };
    MonitorOutcome::Changed {
        hash: new_hash,
        output,
        context_block,
        first_run,
    }
}

/// What a tick did with one claimed job.
#[derive(Debug, Clone, PartialEq)]
pub enum TickOutcome {
    /// Sent through the delivery port (or save-only local) successfully.
    Delivered,
    /// The port returned an error; attempt booked `failed`, never retried
    /// (at-most-once; the ledger row says what happened).
    DeliveryFailed,
    /// Missed-run policy booked the slots and skipped the fire.
    SkippedMissed,
}

/// One job a tick claimed and settled.
#[derive(Debug, Clone)]
pub struct DueJob {
    /// Pre-claim snapshot (the slot that was fired/booked).
    pub job: Job,
    pub attempt_id: String,
    pub scheduled_ts: i64,
    pub missed_count: i64,
    pub outcome: TickOutcome,
}

impl From<&ClaimedJob> for DueJob {
    fn from(claim: &ClaimedJob) -> Self {
        Self {
            job: claim.job.clone(),
            attempt_id: claim.attempt_id.clone(),
            scheduled_ts: claim.scheduled_ts,
            missed_count: claim.missed_count,
            outcome: TickOutcome::SkippedMissed,
        }
    }
}

/// Cron ticker over one owned store + one delivery port.
pub struct Scheduler {
    store: Arc<CronStore>,
    delivery: Arc<dyn DeliveryPort>,
    owner: String,
    claim_ttl_seconds: i64,
    catch_up_missed: bool,
    delivery_registry: Option<Arc<CronDeliveryRegistry>>,
    script_timeout: Option<Duration>,
}

impl Scheduler {
    /// Ticker with defaults: claim TTL 300 s, `cron.catch_up_missed` true.
    pub fn new(
        store: Arc<CronStore>,
        delivery: Arc<dyn DeliveryPort>,
        owner: impl Into<String>,
    ) -> Self {
        Self {
            store,
            delivery,
            owner: owner.into(),
            claim_ttl_seconds: DEFAULT_CLAIM_TTL_SECONDS,
            catch_up_missed: true,
            delivery_registry: None,
            script_timeout: None,
        }
    }

    /// Builder: override the claim lease seconds.
    pub fn with_claim_ttl_seconds(mut self, ttl: i64) -> Self {
        self.claim_ttl_seconds = ttl;
        self
    }

    /// Builder: override the global catch-up default.
    pub fn with_catch_up_missed(mut self, value: bool) -> Self {
        self.catch_up_missed = value;
        self
    }

    /// Builder: register delivery-lane adapters (webhook/platform).
    /// A registered adapter for a job's platform takes precedence
    /// over the contracts delivery port for that job.
    pub fn with_delivery_registry(mut self, registry: Arc<CronDeliveryRegistry>) -> Self {
        self.delivery_registry = Some(registry);
        self
    }

    /// Builder: override the pre-run script timeout (default: the
    /// `HERMES_CRON_SCRIPT_TIMEOUT` env / 3600 s upstream default).
    pub fn with_script_timeout(mut self, timeout: Duration) -> Self {
        self.script_timeout = Some(timeout);
        self
    }

    fn resolve_script_timeout(&self) -> Duration {
        self.script_timeout
            .unwrap_or_else(crate::script_exec::script_timeout_from_env)
    }

    /// The owned store this ticker drives.
    pub fn store(&self) -> &Arc<CronStore> {
        &self.store
    }

    /// One tick at `now`: claim every due job, deliver the fired ones,
    /// settle their attempts. Returns claims in due order. A failed
    /// delivery is booked, never propagated — one bad target must not
    /// abort the jobs behind it (Python per-job containment).
    pub async fn tick_once(&self, now: &Zoned) -> CronResult<Vec<DueJob>> {
        let started = Instant::now();
        let mut fired = Vec::new();
        for job_id in self.store.due_job_ids(now)? {
            // Fresh clock per job: serial deliveries must not start
            // later claims already part-expired by one shared tick
            // timestamp.
            let claim_now = fresh_now(now, started);
            let Some(claim) = self.store.claim_due(
                &job_id,
                &self.owner,
                &claim_now,
                self.claim_ttl_seconds,
                self.catch_up_missed,
            )?
            else {
                continue; // lost the CAS to a racing ticker/holder
            };
            let mut due = DueJob::from(&claim);
            if !claim.fire {
                fired.push(due);
                continue;
            }
            // Script jobs: the delivery-only ticker runs `no_agent`
            // scripts itself (stdout IS the payload, upstream
            // `_run_no_agent_job`). Agent script jobs need a model
            // turn to consume the script context — refuse honestly
            // here instead of sending the prompt text as if it were
            // the script's output.
            // Monitor jobs: the hash-suppression gate lives in the
            // agent runner's prompt assembly (upstream
            // `_apply_monitor_gate` precedes any agent work); the
            // delivery-only ticker must never send the raw payload
            // as if the monitor had fired.
            if claim.job.has_monitor() {
                let error = "monitor job requires the agent cron runner \
                             (AgentCronRunner); the delivery-only scheduler does not evaluate \
                             monitor sources"
                    .to_owned();
                self.store.finish_claim(
                    &claim.job.id,
                    &claim.token,
                    &claim.attempt_id,
                    false,
                    None,
                    Some(&error),
                    &fresh_now(now, started),
                )?;
                due.outcome = TickOutcome::DeliveryFailed;
                fired.push(due);
                continue;
            }
            if claim.job.script.is_some() && !claim.job.no_agent {
                let error = "script job requires the agent cron runner \
                             (AgentCronRunner); the delivery-only scheduler does not run model turns"
                    .to_owned();
                self.store.finish_claim(
                    &claim.job.id,
                    &claim.token,
                    &claim.attempt_id,
                    false,
                    None,
                    Some(&error),
                    &fresh_now(now, started),
                )?;
                due.outcome = TickOutcome::DeliveryFailed;
                fired.push(due);
                continue;
            }
            let mut text = claim.job.payload.clone();
            if claim.job.no_agent {
                let Some(script) = claim.job.script.clone().filter(|s| !s.trim().is_empty()) else {
                    let error = "no_agent=True requires a script — with no agent and no script \
                                 there is nothing for the job to run."
                        .to_owned();
                    self.store.finish_claim(
                        &claim.job.id,
                        &claim.token,
                        &claim.attempt_id,
                        false,
                        None,
                        Some(&error),
                        &fresh_now(now, started),
                    )?;
                    due.outcome = TickOutcome::DeliveryFailed;
                    fired.push(due);
                    continue;
                };
                let home = self
                    .store
                    .path()
                    .parent()
                    .map(Path::to_path_buf)
                    .unwrap_or_else(|| PathBuf::from("."));
                let workdir = claim.job.workdir.clone();
                let interpreter = claim.job.interpreter.clone();
                let timeout = self.resolve_script_timeout();
                let outcome = tokio::task::spawn_blocking(move || {
                    run_job_script(
                        &home,
                        &script,
                        workdir.as_deref(),
                        interpreter.as_deref(),
                        timeout,
                        &CancellationToken::new(),
                    )
                })
                .await
                .unwrap_or_else(|e| ScriptOutcome {
                    success: false,
                    output: format!("Script execution failed: {e}"),
                });
                if !outcome.success {
                    self.store.finish_claim(
                        &claim.job.id,
                        &claim.token,
                        &claim.attempt_id,
                        false,
                        None,
                        Some(&outcome.output),
                        &fresh_now(now, started),
                    )?;
                    due.outcome = TickOutcome::DeliveryFailed;
                    fired.push(due);
                    continue;
                }
                if outcome.output.trim().is_empty() || !parse_wake_gate(&outcome.output) {
                    self.store.finish_claim(
                        &claim.job.id,
                        &claim.token,
                        &claim.attempt_id,
                        true,
                        None,
                        None,
                        &fresh_now(now, started),
                    )?;
                    due.outcome = TickOutcome::Delivered;
                    fired.push(due);
                    continue;
                }
                text = outcome.output;
            }
            if claim.job.platform == "local" {
                self.store.finish_claim(
                    &claim.job.id,
                    &claim.token,
                    &claim.attempt_id,
                    true,
                    None,
                    None,
                    &fresh_now(now, started),
                )?;
                due.outcome = TickOutcome::Delivered;
                fired.push(due);
                continue;
            }
            // Registered delivery-lane adapter (webhook/platform)
            // takes precedence over the contracts delivery port.
            if let Some(adapter) = self
                .delivery_registry
                .as_ref()
                .and_then(|registry| registry.adapter_for(&claim.job.platform))
            {
                match adapter.deliver(&claim.job, &text, &claim.attempt_id).await {
                    Ok(receipt) => {
                        self.store.finish_claim(
                            &claim.job.id,
                            &claim.token,
                            &claim.attempt_id,
                            true,
                            Some(&receipt),
                            None,
                            &fresh_now(now, started),
                        )?;
                        due.outcome = TickOutcome::Delivered;
                    }
                    Err(error) => {
                        self.store.finish_claim(
                            &claim.job.id,
                            &claim.token,
                            &claim.attempt_id,
                            false,
                            None,
                            Some(&error),
                            &fresh_now(now, started),
                        )?;
                        due.outcome = TickOutcome::DeliveryFailed;
                    }
                }
                fired.push(due);
                continue;
            }
            let message = OutboundMessage {
                session_id: None,
                platform: claim.job.platform.clone(),
                target: claim.job.target.clone(),
                text,
                idempotency_key: Some(format!("cron:{}:{}", claim.job.id, claim.attempt_id)),
            };
            // Ledger-before-send: the 'claimed' attempt row was committed
            // inside claim_due, before this send call.
            match self.delivery.send(message).await {
                Ok(receipt) => {
                    self.store.finish_claim(
                        &claim.job.id,
                        &claim.token,
                        &claim.attempt_id,
                        true,
                        Some(&receipt.delivery_id),
                        None,
                        &fresh_now(now, started),
                    )?;
                    due.outcome = TickOutcome::Delivered;
                }
                Err(error) => {
                    self.store.finish_claim(
                        &claim.job.id,
                        &claim.token,
                        &claim.attempt_id,
                        false,
                        None,
                        Some(&error.to_string()),
                        &fresh_now(now, started),
                    )?;
                    due.outcome = TickOutcome::DeliveryFailed;
                }
            }
            fired.push(due);
        }
        Ok(fired)
    }

    /// Interval loop (Python 60 s heartbeat): tick forever, swallowing
    /// per-tick errors so the ticker thread never dies. Abort the handle
    /// to stop.
    pub async fn run(&self, interval: Duration) {
        loop {
            let _ = self.tick_once(&Zoned::now()).await;
            tokio::time::sleep(interval).await;
        }
    }
}

/// Tick cadence of the production daemon ticker (Python 60 s).
pub const TICK_INTERVAL_SECS: u64 = 60;

/// Claim-heartbeat cadence while a turn runs: the claim lease is
/// [`DEFAULT_CLAIM_TTL_SECONDS`] (300 s), so 60 s refreshes leave
/// ample margin.
pub const CRON_HEARTBEAT_INTERVAL_SECS: u64 = 60;

/// Whole/first/last-line silence markers (Python
/// `cron/scheduler.py` `_is_cron_silence_response`): the bracketed
/// sentinel plus the bracketless forms the model emits when it
/// drops the brackets. A marker buried mid-sentence is content.
const SILENCE_MARKERS: [&str; 4] = ["[SILENT]", "SILENT", "NO_REPLY", "NO REPLY"];

/// Whether a turn response suppresses delivery as silence.
pub fn is_silent_response(text: &str) -> bool {
    let lines: Vec<&str> = text.lines().collect();
    let is_marker = |line: &str| {
        let trimmed = line.trim();
        SILENCE_MARKERS
            .iter()
            .any(|marker| trimmed.eq_ignore_ascii_case(marker))
    };
    if lines.is_empty() {
        return false;
    }
    is_marker(lines[0]) || is_marker(lines[lines.len() - 1])
}

/// Agent-declared failure evidence (Python
/// `cron/scheduler_turn_verdict.py`): only an exact standalone
/// first line `[CRON_FAILURE]` declares failure; the remaining
/// text is the evidence.
pub fn cron_failure_evidence(text: &str) -> Option<String> {
    let mut lines = text.lines();
    let first = lines.next()?;
    if first.trim_end() != "[CRON_FAILURE]" {
        return None;
    }
    let evidence = lines.collect::<Vec<_>>().join("\n");
    let evidence = evidence.trim();
    if evidence.is_empty() {
        Some("Cron agent reported failure.".to_owned())
    } else {
        Some(evidence.to_owned())
    }
}

/// Production seam between the cron runner and a real agent turn.
///
/// `assemble` builds the run prompt for one job (skill preload
/// plus the tiered prompt scan — scan BEFORE any claim) and
/// errors are refusals that run and claim nothing. `run_turn`
/// executes one real turn in the given fresh session
/// (`cron-{job_id}-{attempt_id}`) and returns the final text.
/// `preflight` reports profile-level unavailability (missing API
/// key) before any job is touched, so the caller can skip the
/// whole profile tick without burning attempts.
#[async_trait::async_trait]
pub trait CronTurnPort: Send + Sync {
    async fn assemble(
        &self,
        home: &Path,
        job: &Job,
        extra_prompt: Option<&str>,
    ) -> Result<String, String>;
    async fn run_turn(&self, home: &Path, session_id: &str, prompt: &str)
    -> Result<String, String>;
    /// Run one turn honoring the job's model/provider/base-url pins.
    /// Default: pins are ignored and the plain [`Self::run_turn`]
    /// resolution (profile config) runs — existing ports keep their
    /// exact behavior. Production ports override this to apply the
    /// pins when constructing the turn transport.
    async fn run_turn_with_overrides(
        &self,
        home: &Path,
        session_id: &str,
        prompt: &str,
        overrides: &CronTurnOverrides,
    ) -> Result<String, String> {
        let _ = overrides;
        self.run_turn(home, session_id, prompt).await
    }
    async fn preflight(&self, home: &Path) -> Result<(), String> {
        let _ = home;
        Ok(())
    }
    /// Preflight honoring the job's pins (a pinned provider with no
    /// key must refuse before any claim, like the plain preflight).
    /// Default delegates to [`Self::preflight`].
    async fn preflight_with_overrides(
        &self,
        home: &Path,
        overrides: &CronTurnOverrides,
    ) -> Result<(), String> {
        let _ = overrides;
        self.preflight(home).await
    }
}

/// What an agent-running tick did with one due job.
#[derive(Debug, Clone, PartialEq)]
pub enum TurnTickOutcome {
    /// Turn output saved locally; attempt settled `delivered`.
    Delivered,
    /// Agent answered silence; attempt settled `delivered`, no file.
    Silent,
    /// Turn errored or declared `[CRON_FAILURE]`; attempt `failed`.
    TurnFailed,
    /// Local save failed, or the platform is not wired in this
    /// build; attempt `failed` (never fake-delivered).
    DeliveryFailed,
    /// Missed-run policy booked the slots and skipped the fire.
    SkippedMissed,
    /// Assemble/scan refused before any claim; no attempt exists.
    AssembleFailed,
    /// Emergency stop engaged: the tick skipped this job before any
    /// claim — no attempt exists and the schedule did not advance.
    SkippedEstop,
}

/// One job an agent-running tick processed.
#[derive(Debug, Clone)]
pub struct TurnDueJob {
    pub job: Job,
    /// `None` only for the pre-claim assemble refusal.
    pub attempt_id: Option<String>,
    pub scheduled_ts: i64,
    pub missed_count: i64,
    pub outcome: TurnTickOutcome,
    /// Local output file path for `Delivered`.
    pub delivery_file: Option<PathBuf>,
    /// Failure text booked on the attempt (or the refusal reason).
    pub error: Option<String>,
}

/// Why a manual run refused to execute (mirrors the CLI's
/// `execute_manual_cron_run` pre-claim refusals).
#[derive(Debug, Clone, PartialEq)]
pub enum ManualRunRefusal {
    /// Non-local delivery platform: nothing ran, nothing changed.
    NotWired(String),
    /// Assemble/scan blocked: nothing ran, nothing claimed.
    Blocked(String),
    /// Paused / already running / not runnable: no attempt booked.
    NotRunnable(String),
    /// Profile preflight failed (e.g. missing API key) before any
    /// claim: nothing ran, no attempt booked.
    Preflight(String),
    /// Emergency stop engaged before any claim: nothing ran, no
    /// attempt booked, schedule untouched.
    Estop(String),
    /// Store failure mid-run (corrupt db, lost claim on settle).
    Store(String),
}

/// Outcome of one executed manual run (attempt settled either way).
#[derive(Debug, Clone)]
pub struct ManualRunOutcome {
    pub job: Job,
    pub attempt_id: String,
    pub success: bool,
    pub output: Option<String>,
    pub delivery_file: Option<PathBuf>,
    pub error: Option<String>,
}

/// The tuner's owner stamp for scheduled claims.
const TICK_OWNER_PREFIX: &str = "hermes-cron-ticker";

/// One settled turn: outcome plus delivery/error/output facts.
#[derive(Debug, Clone)]
pub struct SettledTurn {
    pub outcome: TurnTickOutcome,
    pub delivery_file: Option<PathBuf>,
    pub error: Option<String>,
    pub text: Option<String>,
}

/// Fresh per-job clock for one tick: the tick instant advanced by
/// the wall time elapsed since the tick started, so a later serial
/// job's claim lease is stamped from when that job actually starts
/// instead of the shared tick timestamp (which could already be
/// part-expired for jobs queued behind long turns).
fn fresh_now(tick_now: &Zoned, started: Instant) -> Zoned {
    let elapsed = started.elapsed();
    let secs = i64::try_from(elapsed.as_secs()).unwrap_or(i64::MAX);
    let nanos = i32::try_from(elapsed.subsec_nanos()).unwrap_or(i32::MAX);
    tick_now
        .checked_add(jiff::SignedDuration::new(secs, nanos))
        .unwrap_or_else(|_| tick_now.clone())
}

/// Whether the claimed row differs from the scanned snapshot in
/// anything the assembled prompt or the delivery depends on
/// (prompt body, platform, target, skills). The store has no
/// revision column, so these fields are the revision proxy.
fn job_changed(scanned: &Job, claimed: &Job) -> bool {
    scanned.payload != claimed.payload
        || scanned.platform != claimed.platform
        || scanned.target != claimed.target
        || scanned.skills != claimed.skills
        || scanned.script != claimed.script
        || scanned.workdir != claimed.workdir
        || scanned.interpreter != claimed.interpreter
        || scanned.no_agent != claimed.no_agent
        || scanned.model != claimed.model
        || scanned.provider != claimed.provider
        || scanned.base_url != claimed.base_url
}

/// Emergency-stop sentinel file name (upstream `agent/estop.py`).
pub const ESTOP_SENTINEL_NAME: &str = "ESTOP";

/// Candidate sentinel paths for one profile home: the home itself
/// plus the fleet root when the profile sits under
/// `<root>/profiles/<name>`. Mirrors
/// `hermes_agent::policy::estop_sentinel_paths` (this crate must
/// not depend on the agent crate).
fn estop_sentinel_paths(profile_home: &Path) -> Vec<PathBuf> {
    let mut paths = vec![profile_home.join(ESTOP_SENTINEL_NAME)];
    if let Some(profiles_dir) = profile_home.parent()
        && profiles_dir.file_name().is_some_and(|n| n == "profiles")
        && let Some(root) = profiles_dir.parent()
    {
        let root_path = root.join(ESTOP_SENTINEL_NAME);
        if !paths.contains(&root_path) {
            paths.push(root_path);
        }
    }
    paths
}

/// The paused notice when the emergency stop is engaged for this
/// profile, else `None`. A stat error on an existing candidate
/// fails safe to engaged (upstream parity). The notice mirrors
/// `hermes_agent::policy::estop_paused_notice`.
pub fn estop_notice(profile_home: &Path) -> Option<String> {
    let engaged_path = estop_sentinel_paths(profile_home)
        .into_iter()
        .find(|path| match std::fs::metadata(path) {
            Ok(_) => true,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
            Err(_) => path.exists(),
        })?;
    let reason = std::fs::read_to_string(&engaged_path)
        .ok()
        .and_then(|text| {
            serde_json::from_str::<serde_json::Value>(&text)
                .ok()
                .and_then(|value| {
                    value
                        .get("reason")
                        .and_then(serde_json::Value::as_str)
                        .filter(|r| !r.is_empty())
                        .map(str::to_owned)
                })
        });
    Some(match reason {
        Some(reason) => format!(
            "Hermes is paused ({reason}). New work is on hold; run /pause off to pick things back up."
        ),
        None => "Hermes is paused. New work is on hold; run /pause off to pick things back up."
            .to_owned(),
    })
}

/// Consecutive heartbeat store failures tolerated before the turn
/// is cancelled: transient store-open errors retry with backoff up
/// to this bound; a persistent failure cancels instead of retrying
/// forever against a claim whose lease is expiring anyway.
const HEARTBEAT_MAX_STORE_FAILURES: u32 = 5;

/// Cap on the exponential heartbeat retry backoff after store
/// failures (the delay doubles per consecutive failure from the
/// heartbeat interval up to this ceiling).
const HEARTBEAT_MAX_BACKOFF: Duration = Duration::from_secs(300);

/// Agent-running cron runner over short-lived store scopes.
///
/// Every store touch opens, uses, and drops its own [`CronStore`]
/// so the writer lock is never held across a turn (a nested manual
/// run or a dashboard request can open the same `cron.db` while a
/// turn runs). The heartbeat task reopens per beat for the same
/// reason.
/// One assembled fire: the scanned prompt plus the monitor/script
/// gate verdicts [`Self::execute_claimed`] settles on. `monitor_block`
/// is the already-persisted detection block, carried across the
/// job-changed re-assemble round so one fire evaluates its monitor
/// source exactly once.
#[derive(Debug, Default)]
struct AssembledJob {
    prompt: String,
    silent_empty: bool,
    monitor_error: Option<String>,
    monitor_block: Option<String>,
}

pub struct AgentCronRunner {
    port: Arc<dyn CronTurnPort>,
    owner: String,
    claim_ttl_seconds: i64,
    catch_up_missed: bool,
    heartbeat_interval: Duration,
    delivery_registry: Option<Arc<CronDeliveryRegistry>>,
    script_timeout: Option<Duration>,
    monitor_url_validator: Option<UrlValidator>,
}

/// Owns one heartbeat task and its cancellation token. [`Self::stop`]
/// cancels and awaits the task on the normal path; dropping the
/// guard without stopping (panic unwind, early return) still
/// cancels the token and aborts the handle, so a heartbeat can
/// never outlive the turn it guards or detach silently.
struct HeartbeatGuard {
    cancel: CancellationToken,
    handle: Option<tokio::task::JoinHandle<()>>,
}

impl HeartbeatGuard {
    #[allow(clippy::too_many_arguments)]
    fn spawn(
        home: PathBuf,
        job_id: String,
        token: String,
        attempt_id: String,
        ttl: i64,
        interval: Duration,
        tick_now: &Zoned,
        started: Instant,
    ) -> Self {
        let cancel = CancellationToken::new();
        let handle = tokio::spawn(AgentCronRunner::heartbeat_loop(
            home,
            job_id,
            token,
            attempt_id,
            ttl,
            interval,
            tick_now.clone(),
            started,
            cancel.clone(),
        ));
        Self {
            cancel,
            handle: Some(handle),
        }
    }

    fn cancelled(&self) -> impl std::future::Future<Output = ()> + '_ {
        self.cancel.cancelled()
    }

    async fn stop(mut self) {
        self.cancel.cancel();
        if let Some(handle) = self.handle.take() {
            handle.abort();
            let _ = handle.await;
        }
    }
}

impl Drop for HeartbeatGuard {
    fn drop(&mut self) {
        self.cancel.cancel();
        if let Some(handle) = self.handle.take() {
            handle.abort();
        }
    }
}

impl AgentCronRunner {
    /// Runner with defaults: claim TTL 300 s, catch-up on,
    /// heartbeat every [`CRON_HEARTBEAT_INTERVAL_SECS`] seconds.
    pub fn new(port: Arc<dyn CronTurnPort>, owner: impl Into<String>) -> Self {
        Self {
            port,
            owner: owner.into(),
            claim_ttl_seconds: DEFAULT_CLAIM_TTL_SECONDS,
            catch_up_missed: true,
            heartbeat_interval: Duration::from_secs(CRON_HEARTBEAT_INTERVAL_SECS),
            delivery_registry: None,
            script_timeout: None,
            monitor_url_validator: None,
        }
    }

    /// Production ticker owner for one daemon process.
    pub fn ticker(port: Arc<dyn CronTurnPort>) -> Self {
        Self::new(port, format!("{TICK_OWNER_PREFIX}-{}", std::process::id()))
    }

    /// Builder: override the claim lease seconds.
    pub fn with_claim_ttl_seconds(mut self, ttl: i64) -> Self {
        self.claim_ttl_seconds = ttl;
        self
    }

    /// Builder: override the global catch-up default.
    pub fn with_catch_up_missed(mut self, value: bool) -> Self {
        self.catch_up_missed = value;
        self
    }

    /// Builder: override the heartbeat cadence (tests use a short
    /// interval with a sleeping fake turn).
    pub fn with_heartbeat_interval(mut self, interval: Duration) -> Self {
        self.heartbeat_interval = interval;
        self
    }

    /// Builder: register delivery-lane adapters (webhook/platform).
    /// Without a registry (or without an adapter for a job's
    /// platform) non-local jobs settle `failed` naming the platform
    /// before any turn runs — never fake-delivered.
    pub fn with_delivery_registry(mut self, registry: Arc<CronDeliveryRegistry>) -> Self {
        self.delivery_registry = Some(registry);
        self
    }

    /// Builder: override the pre-run script timeout (default: the
    /// `HERMES_CRON_SCRIPT_TIMEOUT` env / 3600 s upstream default).
    pub fn with_script_timeout(mut self, timeout: Duration) -> Self {
        self.script_timeout = Some(timeout);
        self
    }

    /// Builder: inject the monitor-URL safety validator. `None`
    /// keeps the production default (http(s) to public addresses
    /// only, upstream `is_safe_url`); tests inject a
    /// loopback-allowing validator for 127.0.0.1 fixtures.
    pub fn with_monitor_url_validator(mut self, validator: UrlValidator) -> Self {
        self.monitor_url_validator = Some(validator);
        self
    }

    fn resolve_script_timeout(&self) -> Duration {
        self.script_timeout
            .unwrap_or_else(crate::script_exec::script_timeout_from_env)
    }

    /// The adapter serving `platform`, when a registry is wired and
    /// holds one (`local` is save-only and never consults this).
    fn delivery_adapter(&self, platform: &str) -> Option<Arc<dyn crate::delivery::CronDelivery>> {
        self.delivery_registry
            .as_ref()
            .and_then(|registry| registry.adapter_for(platform))
    }

    /// The turn port this runner drives.
    pub fn port(&self) -> &Arc<dyn CronTurnPort> {
        &self.port
    }

    fn open_store(home: &Path) -> CronResult<CronStore> {
        CronStore::open(&home.join("cron.db"))
    }

    /// Verified canonical output dir for one job: the job id must
    /// be a single safe path component (store-boundary charset),
    /// the canonical output root must stay inside the canonical
    /// profile home (so a symlinked `cron/` or `output/` escaping
    /// the profile is refused instead of followed and published
    /// outside), and the job dir — created when absent — must
    /// canonicalize to a direct child of the canonical output
    /// root, so a symlinked job dir escaping the root is refused
    /// instead of followed. A refusal here settles the attempt
    /// `failed` with this reason (publish-before-settle): nothing
    /// is published outside the profile home.
    fn verified_output_dir(home: &Path, job_id: &str) -> Result<PathBuf, String> {
        validate_job_id(job_id)
            .map_err(|e| format!("refusing output for invalid job id {job_id:?}: {e}"))?;
        let canonical_home = home.canonicalize().map_err(|e| {
            format!(
                "cannot resolve profile home {} for output: {e}",
                home.display()
            )
        })?;
        let output_root = home.join("cron").join("output");
        // Containment BEFORE creation (H4): walk the existing
        // components below the home first — a symlinked `cron/` or
        // `output/` escaping the profile home is refused here,
        // before `create_dir_all` can mint directories outside.
        // A missing component ends the walk: everything below it
        // will be created fresh under a verified ancestor. The
        // canonical check after creation below stays as defence
        // in depth (residual race: a component swapped between
        // this walk and creation is caught there if it escapes).
        {
            let mut probe = home.to_path_buf();
            for component in ["cron", "output"] {
                probe.push(component);
                match probe.symlink_metadata() {
                    Ok(md) if md.file_type().is_symlink() => {
                        let canonical = probe.canonicalize().map_err(|e| {
                            format!("cannot resolve output dir {}: {e}", probe.display())
                        })?;
                        if !canonical.starts_with(&canonical_home) {
                            return Err(format!(
                                "refusing output dir {}: it resolves to {}, outside the \
                                 profile home {}; a symlinked cron/output dir must not \
                                 publish output outside the profile",
                                probe.display(),
                                canonical.display(),
                                canonical_home.display()
                            ));
                        }
                    }
                    Ok(md) if !md.is_dir() => {
                        return Err(format!(
                            "refusing output dir {}: it exists and is not a directory",
                            probe.display()
                        ));
                    }
                    Ok(_) => {}
                    Err(_) => break,
                }
            }
        }
        std::fs::create_dir_all(&output_root)
            .map_err(|e| format!("cannot create output dir {}: {e}", output_root.display()))?;
        let canonical_root = output_root
            .canonicalize()
            .map_err(|e| format!("cannot resolve output dir {}: {e}", output_root.display()))?;
        if !canonical_root.starts_with(&canonical_home) {
            return Err(format!(
                "refusing output dir {}: it resolves to {}, outside the profile home {}; \
                 a symlinked cron/output dir must not publish output outside the profile",
                output_root.display(),
                canonical_root.display(),
                canonical_home.display()
            ));
        }
        let job_dir = output_root.join(job_id);
        if job_dir.symlink_metadata().is_ok() {
            let canonical = job_dir
                .canonicalize()
                .map_err(|e| format!("cannot resolve output dir {}: {e}", job_dir.display()))?;
            if canonical.parent() != Some(canonical_root.as_path()) {
                return Err(format!(
                    "refusing output dir {}: it resolves to {}, outside the verified output root {}",
                    job_dir.display(),
                    canonical.display(),
                    canonical_root.display()
                ));
            }
            if !canonical.is_dir() {
                return Err(format!(
                    "refusing output dir {}: {} is not a directory",
                    job_dir.display(),
                    canonical.display()
                ));
            }
            Ok(canonical)
        } else {
            std::fs::create_dir(&job_dir)
                .map_err(|e| format!("cannot create output dir {}: {e}", job_dir.display()))?;
            let canonical = job_dir
                .canonicalize()
                .map_err(|e| format!("cannot resolve output dir {}: {e}", job_dir.display()))?;
            if canonical.parent() != Some(canonical_root.as_path()) {
                return Err(format!(
                    "refusing output dir {}: it resolves outside the verified output root",
                    job_dir.display()
                ));
            }
            Ok(canonical)
        }
    }

    /// Write turn output to an attempt-specific temp file inside
    /// the verified output dir. Returns `(temp, final_canonical,
    /// final_lexical)`: the caller re-reads claim ownership, renames
    /// temp into place FIRST, and only then finishes the claim
    /// `delivered` with the lexical final path as receipt — a lost
    /// claim therefore publishes nothing, and a delivered receipt
    /// always names a file that exists. The final name carries the
    /// attempt id, so rival attempts can never overwrite each other.
    #[allow(clippy::too_many_arguments)]
    fn prepare_output_temp(
        home: &Path,
        job_id: &str,
        scheduled_ts: i64,
        attempt_id: &str,
        text: &str,
    ) -> Result<(PathBuf, PathBuf, PathBuf), String> {
        let dir = Self::verified_output_dir(home, job_id)?;
        let temp = dir.join(format!(".{scheduled_ts}.{attempt_id}.tmp"));
        let write_result = (|| -> Result<(), String> {
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&temp)
                .map_err(|e| format!("cannot create output temp {}: {e}", temp.display()))?;
            file.write_all(text.as_bytes())
                .map_err(|e| format!("cannot write output temp {}: {e}", temp.display()))?;
            file.sync_all()
                .map_err(|e| format!("cannot sync output temp {}: {e}", temp.display()))?;
            Ok(())
        })();
        if let Err(error) = write_result {
            let _ = std::fs::remove_file(&temp);
            return Err(error);
        }
        let final_name = format!("{scheduled_ts}-{attempt_id}.md");
        let final_canonical = dir.join(&final_name);
        let final_lexical = home
            .join("cron")
            .join("output")
            .join(job_id)
            .join(&final_name);
        Ok((temp, final_canonical, final_lexical))
    }

    /// Claim heartbeat loop: reopen the store per beat so no writer
    /// lock is ever held across the turn. Ownership loss
    /// (`Ok(false)`) cancels `cancel` immediately, which drops the
    /// turn future in [`Self::run_turn_guarded`]. Store-open and
    /// heartbeat errors are transient up to
    /// [`HEARTBEAT_MAX_STORE_FAILURES`] consecutive failures,
    /// retried with exponential backoff capped at
    /// [`HEARTBEAT_MAX_BACKOFF`]; a persistent failure cancels the
    /// turn instead of retrying forever.
    #[allow(clippy::too_many_arguments)]
    async fn heartbeat_loop(
        home: PathBuf,
        job_id: String,
        token: String,
        attempt_id: String,
        ttl: i64,
        interval: Duration,
        tick_now: Zoned,
        started: Instant,
        cancel: CancellationToken,
    ) {
        let db = home.join("cron.db");
        let mut failures: u32 = 0;
        let mut delay = interval;
        loop {
            // Cooperative wait: poll the cancel marker while
            // sleeping so a stop (turn finished, guard dropped, or
            // ownership already lost) exits the loop promptly
            // instead of sleeping out the full beat/backoff delay.
            // External revocation is still detected at the next
            // beat (`Ok(false)` below) — at most one interval
            // later — which is what cancels the guarded turn.
            tokio::select! {
                _ = cancel.cancelled() => return,
                _ = tokio::time::sleep(delay) => {}
            }
            if cancel.is_cancelled() {
                return;
            }
            // Beat in the claim's own clock domain: claims are
            // stamped from the tick clock (`fresh_now(now,
            // started)` at claim time), so renewals must compare
            // against that same domain — a wall-clock beat against
            // an injected tick clock would read every live lease
            // as expired (or extend a dead one). In production the
            // tick clock IS the wall clock (daemon passes
            // `Zoned::now()` per tick), so this is identical there.
            let beat = match CronStore::open(&db) {
                Ok(store) => store.heartbeat_claim(
                    &job_id,
                    &token,
                    &attempt_id,
                    &fresh_now(&tick_now, started),
                    ttl,
                ),
                Err(error) => Err(error),
            };
            match beat {
                Ok(true) => {
                    failures = 0;
                    delay = interval;
                }
                Ok(false) => {
                    cancel.cancel();
                    return;
                }
                Err(_) => {
                    failures += 1;
                    if failures >= HEARTBEAT_MAX_STORE_FAILURES {
                        cancel.cancel();
                        return;
                    }
                    let factor = 1u32.checked_shl(failures).unwrap_or(u32::MAX);
                    delay = interval.saturating_mul(factor).min(HEARTBEAT_MAX_BACKOFF);
                }
            }
        }
    }

    /// Run one turn raced against claim-ownership loss: when the
    /// heartbeat reports the claim gone, the token fires and the
    /// turn future is dropped (cancelled) instead of running to
    /// completion against a claim we no longer own. The heartbeat
    /// lives in a [`HeartbeatGuard`] so every exit path — normal,
    /// cancellation, or a panic unwinding through the select —
    /// stops it instead of detaching it.
    #[allow(clippy::too_many_arguments)]
    async fn run_turn_guarded(
        &self,
        home: &Path,
        job_id: &str,
        token: &str,
        attempt_id: &str,
        session_id: &str,
        prompt: &str,
        overrides: &CronTurnOverrides,
        tick_now: &Zoned,
        started: Instant,
    ) -> Result<String, String> {
        let guard = HeartbeatGuard::spawn(
            home.to_path_buf(),
            job_id.to_owned(),
            token.to_owned(),
            attempt_id.to_owned(),
            self.claim_ttl_seconds,
            self.heartbeat_interval,
            tick_now,
            started,
        );
        let turn = tokio::select! {
            result = self.port.run_turn_with_overrides(home, session_id, prompt, overrides) => result,
            _ = guard.cancelled() => {
                Err("claim lost during turn; turn cancelled".to_owned())
            }
        };
        guard.stop().await;
        turn
    }

    /// Run a claimed job's script under the claim heartbeat (the
    /// `no_agent` execution path): ownership loss cancels the token,
    /// which terminates the script's process group promptly.
    #[allow(clippy::too_many_arguments)]
    async fn run_script_guarded(
        &self,
        home: &Path,
        claim: &ClaimedJob,
        tick_now: &Zoned,
        started: Instant,
    ) -> Result<ScriptOutcome, String> {
        let Some(script) = claim.job.script.clone().filter(|s| !s.trim().is_empty()) else {
            return Ok(ScriptOutcome {
                success: false,
                output: "no_agent=True requires a script — with no agent and no script \
                         there is nothing for the job to run."
                    .to_owned(),
            });
        };
        let guard = HeartbeatGuard::spawn(
            home.to_path_buf(),
            claim.job.id.clone(),
            claim.token.clone(),
            claim.attempt_id.clone(),
            self.claim_ttl_seconds,
            self.heartbeat_interval,
            tick_now,
            started,
        );
        let cancel = guard.cancel.clone();
        let script_home = home.to_path_buf();
        let workdir = claim.job.workdir.clone();
        let interpreter = claim.job.interpreter.clone();
        let timeout = self.resolve_script_timeout();
        let handle = tokio::task::spawn_blocking(move || {
            run_job_script(
                &script_home,
                &script,
                workdir.as_deref(),
                interpreter.as_deref(),
                timeout,
                &cancel,
            )
        });
        let outcome = tokio::select! {
            joined = handle => {
                match joined {
                    Ok(outcome) => Ok(outcome),
                    Err(e) => Err(format!("Script execution failed: {e}")),
                }
            }
            _ = guard.cancelled() => Err("claim lost during script run; script cancelled".to_owned()),
        };
        guard.stop().await;
        outcome
    }

    /// Run a job's pre-run script before any claim (the agent-job
    /// prompt-build phase, upstream `_run_job_script` inline in
    /// prompt construction). No claim exists yet, so no heartbeat:
    /// the configured timeout bounds the run.
    async fn run_script_pre_claim(&self, home: &Path, job: &Job) -> ScriptOutcome {
        let Some(script) = job.script.clone().filter(|s| !s.trim().is_empty()) else {
            return ScriptOutcome {
                success: false,
                output: "no_agent=True requires a script — with no agent and no script \
                         there is nothing for the job to run."
                    .to_owned(),
            };
        };
        let script_home = home.to_path_buf();
        let workdir = job.workdir.clone();
        let interpreter = job.interpreter.clone();
        let timeout = self.resolve_script_timeout();
        tokio::task::spawn_blocking(move || {
            run_job_script(
                &script_home,
                &script,
                workdir.as_deref(),
                interpreter.as_deref(),
                timeout,
                &CancellationToken::new(),
            )
        })
        .await
        .unwrap_or_else(|e| ScriptOutcome {
            success: false,
            output: format!("Script execution failed: {e}"),
        })
    }

    /// Interpret one finished turn and settle its claim in a fresh
    /// store scope. `manual` selects the extra-fire finish (no
    /// repeat budget consumed, pending slot preserved). `now` +
    /// `started` are the caller's tick clock: the publish-path
    /// ownership re-read stamps a FRESH time from them after the
    /// temp sync (see the publish block), never the settle-entry
    /// snapshot.
    #[allow(clippy::too_many_arguments)]
    fn settle_turn(
        &self,
        home: &Path,
        claim: &ClaimedJob,
        manual: bool,
        turn: Result<String, String>,
        now: &Zoned,
        started: Instant,
    ) -> CronResult<SettledTurn> {
        let store = Self::open_store(home)?;
        let finish = |delivered: bool, receipt: Option<&str>, error: Option<&str>| {
            if manual {
                store.finish_claim_manual(
                    &claim.job.id,
                    &claim.token,
                    &claim.attempt_id,
                    delivered,
                    receipt,
                    error,
                    now,
                )
            } else {
                store.finish_claim(
                    &claim.job.id,
                    &claim.token,
                    &claim.attempt_id,
                    delivered,
                    receipt,
                    error,
                    now,
                )
            }
        };
        match turn {
            Err(error) => {
                finish(false, None, Some(&error))?;
                Ok(SettledTurn {
                    outcome: TurnTickOutcome::TurnFailed,
                    delivery_file: None,
                    error: Some(error),
                    text: None,
                })
            }
            Ok(text) => {
                if let Some(evidence) = cron_failure_evidence(&text) {
                    finish(false, None, Some(&evidence))?;
                    return Ok(SettledTurn {
                        outcome: TurnTickOutcome::TurnFailed,
                        delivery_file: None,
                        error: Some(evidence),
                        text: None,
                    });
                }
                if is_silent_response(&text) {
                    finish(true, None, None)?;
                    return Ok(SettledTurn {
                        outcome: TurnTickOutcome::Silent,
                        delivery_file: None,
                        error: None,
                        text: Some(text),
                    });
                }
                // Publish-before-settle: stage the temp file,
                // re-read claim ownership fresh (token still ours
                // AND lease not expired), rename temp into its
                // final place, and only then finish the claim
                // `delivered` with the final path as receipt. A
                // delivered receipt therefore always names an
                // existing file; every failure path settles (or
                // best-effort settles) `failed` with the honest
                // reason and publishes nothing. A crash between the
                // rename and the finish leaves the attempt
                // `claimed` for expiry recovery, and the orphan
                // sweep removes the unpublished final file.
                match Self::prepare_output_temp(
                    home,
                    &claim.job.id,
                    claim.scheduled_ts,
                    &claim.attempt_id,
                    &text,
                ) {
                    Ok((temp, final_canonical, final_lexical)) => {
                        let receipt = final_lexical.display().to_string();
                        // Fresh clock at the ownership re-read —
                        // stamped AFTER the temp write+sync above
                        // (`prepare_output_temp`), immediately
                        // before the rename. A timestamp captured
                        // before the store open + sync could still
                        // show the lease live after it lapsed
                        // during the sync and publish under a dead
                        // claim. `fresh_now` keeps the caller's
                        // tick clock domain (injected in tests).
                        let now_s = fresh_now(now, started).timestamp().as_second();
                        // Re-read through this settle scope's own
                        // store: opening a second store here would
                        // block on the writer lock this scope holds.
                        let owned = match store.get_job(&claim.job.id) {
                            Ok(Some(row)) => {
                                row.claim_token.as_deref() == Some(claim.token.as_str())
                                    && row.claim_expires_ts.is_some_and(|expires| expires > now_s)
                            }
                            Ok(None) => false,
                            Err(_) => false,
                        };
                        if !owned {
                            let _ = std::fs::remove_file(&temp);
                            let error =
                                "claim lost before publish; output not delivered".to_owned();
                            // Best-effort honest settle: when the
                            // token is gone this errors ClaimLost,
                            // which the error detail records; the
                            // new owner's row is never touched
                            // because every finish is token-fenced.
                            let detail = match finish(false, None, Some(&error)) {
                                Ok(()) => error,
                                Err(settle_error) => {
                                    format!("{error} (settle failed: {settle_error})")
                                }
                            };
                            return Ok(SettledTurn {
                                outcome: TurnTickOutcome::DeliveryFailed,
                                delivery_file: None,
                                error: Some(detail),
                                text: Some(text),
                            });
                        }
                        if let Err(rename_error) = std::fs::rename(&temp, &final_canonical) {
                            let _ = std::fs::remove_file(&temp);
                            let error = format!(
                                "publishing the output file to {} failed: {rename_error}",
                                final_lexical.display()
                            );
                            let detail = match finish(false, None, Some(&error)) {
                                Ok(()) => error,
                                Err(settle_error) => {
                                    format!("{error} (settle failed: {settle_error})")
                                }
                            };
                            return Ok(SettledTurn {
                                outcome: TurnTickOutcome::DeliveryFailed,
                                delivery_file: None,
                                error: Some(detail),
                                text: Some(text),
                            });
                        }
                        match finish(true, Some(&receipt), None) {
                            Ok(()) => Ok(SettledTurn {
                                outcome: TurnTickOutcome::Delivered,
                                delivery_file: Some(final_lexical),
                                error: None,
                                text: Some(text),
                            }),
                            Err(error) => {
                                // Lost the race after publishing:
                                // withdraw the file so no delivered
                                // receipt can outlive it, and report
                                // not-delivered honestly.
                                let _ = std::fs::remove_file(&final_canonical);
                                let detail = format!(
                                    "output published to {receipt} but the claim settle failed ({error}); output withdrawn, not delivered"
                                );
                                match finish(false, None, Some(&detail)) {
                                    Ok(()) => {}
                                    Err(settle_error) => {
                                        return Ok(SettledTurn {
                                            outcome: TurnTickOutcome::DeliveryFailed,
                                            delivery_file: None,
                                            error: Some(format!(
                                                "{detail} (failed settle also failed: {settle_error})"
                                            )),
                                            text: Some(text),
                                        });
                                    }
                                }
                                Ok(SettledTurn {
                                    outcome: TurnTickOutcome::DeliveryFailed,
                                    delivery_file: None,
                                    error: Some(detail),
                                    text: Some(text),
                                })
                            }
                        }
                    }
                    Err(error) => {
                        finish(false, None, Some(&error))?;
                        Ok(SettledTurn {
                            outcome: TurnTickOutcome::DeliveryFailed,
                            delivery_file: None,
                            error: Some(error),
                            text: None,
                        })
                    }
                }
            }
        }
    }

    /// Finish a claim in a fresh short-lived store scope (`manual`
    /// selects the manual fence). Used by the delivery/script settle
    /// paths that run outside [`Self::settle_turn`]'s scope.
    #[allow(clippy::too_many_arguments)]
    fn finish_scoped(
        &self,
        home: &Path,
        claim: &ClaimedJob,
        manual: bool,
        delivered: bool,
        receipt: Option<&str>,
        error: Option<&str>,
        now: &Zoned,
    ) -> CronResult<()> {
        let store = Self::open_store(home)?;
        if manual {
            store.finish_claim_manual(
                &claim.job.id,
                &claim.token,
                &claim.attempt_id,
                delivered,
                receipt,
                error,
                now,
            )
        } else {
            store.finish_claim(
                &claim.job.id,
                &claim.token,
                &claim.attempt_id,
                delivered,
                receipt,
                error,
                now,
            )
        }
    }

    /// Settle one finished output (turn text or `no_agent` stdout):
    /// silence/failure-evidence and `local` keep the existing
    /// publish-before-settle file lane; a non-local platform with a
    /// registered adapter delivers through it and books the adapter
    /// receipt (delivery failure settles `failed` naming the lane —
    /// never fake-delivered). Without an adapter the pre-turn check
    /// has already refused; this defensive branch settles the same
    /// honest failure instead of publishing a local file.
    async fn settle_output(
        &self,
        home: &Path,
        claim: &ClaimedJob,
        manual: bool,
        output: Result<String, String>,
        now: &Zoned,
        started: Instant,
    ) -> CronResult<SettledTurn> {
        let text = match output {
            Ok(text)
                if claim.job.platform != "local"
                    && cron_failure_evidence(&text).is_none()
                    && !is_silent_response(&text) =>
            {
                text
            }
            other => return self.settle_turn(home, claim, manual, other, now, started),
        };
        let settle_now = fresh_now(now, started);
        match self.delivery_adapter(&claim.job.platform) {
            Some(adapter) => match adapter.deliver(&claim.job, &text, &claim.attempt_id).await {
                Ok(receipt) => {
                    self.finish_scoped(
                        home,
                        claim,
                        manual,
                        true,
                        Some(&receipt),
                        None,
                        &settle_now,
                    )?;
                    Ok(SettledTurn {
                        outcome: TurnTickOutcome::Delivered,
                        delivery_file: None,
                        error: None,
                        text: Some(text),
                    })
                }
                Err(error) => {
                    let detail = format!("delivery to {} failed: {error}", claim.job.platform);
                    self.finish_scoped(
                        home,
                        claim,
                        manual,
                        false,
                        None,
                        Some(&detail),
                        &settle_now,
                    )?;
                    Ok(SettledTurn {
                        outcome: TurnTickOutcome::DeliveryFailed,
                        delivery_file: None,
                        error: Some(detail),
                        text: Some(text),
                    })
                }
            },
            None => {
                let error = format!(
                    "delivery to {} is not wired in this build",
                    claim.job.platform
                );
                self.finish_scoped(home, claim, manual, false, None, Some(&error), &settle_now)?;
                Ok(SettledTurn {
                    outcome: TurnTickOutcome::DeliveryFailed,
                    delivery_file: None,
                    error: Some(error),
                    text: Some(text),
                })
            }
        }
    }

    /// Execute one claimed job end to end: silent-empty agent script
    /// jobs settle delivered-silent with no turn; `no_agent` jobs run
    /// their script under the heartbeat and deliver stdout verbatim
    /// (failure alerts the delivery lane when wired, then settles
    /// `failed` — upstream `_run_no_agent_job`); agent jobs run one
    /// guarded turn honoring the job's model/provider/base-url pins.
    /// All paths settle through [`Self::settle_output`].
    #[allow(clippy::too_many_arguments)]
    async fn execute_claimed(
        &self,
        home: &Path,
        claim: &ClaimedJob,
        manual: bool,
        assembled: &str,
        script_silent_empty: bool,
        monitor_error: Option<&str>,
        tick_now: &Zoned,
        started: Instant,
    ) -> CronResult<SettledTurn> {
        let settle_now = fresh_now(tick_now, started);
        // Monitor source failure (upstream `_apply_monitor_gate`):
        // an ERROR, never a change — the attempt settles `failed`
        // naming the source error, no turn runs, and the stored
        // hash stays untouched so the next tick retries the source.
        if let Some(error) = monitor_error {
            let name = claim.job.name.as_deref().unwrap_or(&claim.job.id);
            let when = match crate::schedule::resolve_zone(&claim.job.tz) {
                Ok(tz) => settle_now
                    .with_time_zone(tz)
                    .strftime("%Y-%m-%d %H:%M:%S")
                    .to_string(),
                Err(_) => settle_now.strftime("%Y-%m-%d %H:%M:%S").to_string(),
            };
            let alert = format!("⚠ Cron monitor '{name}' source failed\n\n{error}\n\nTime: {when}");
            return self.settle_turn(home, claim, manual, Err(alert), &settle_now, started);
        }
        if script_silent_empty {
            self.finish_scoped(home, claim, manual, true, None, None, &settle_now)?;
            return Ok(SettledTurn {
                outcome: TurnTickOutcome::Silent,
                delivery_file: None,
                error: None,
                text: Some(String::new()),
            });
        }
        if claim.job.no_agent {
            let outcome = match self
                .run_script_guarded(home, claim, tick_now, started)
                .await
            {
                Ok(outcome) => outcome,
                Err(error) => {
                    return self.settle_turn(home, claim, manual, Err(error), &settle_now, started);
                }
            };
            if !outcome.success {
                // Deliver the error alert through the job's lane when
                // wired (a silently broken watchdog is the worst-case
                // outcome); the attempt still settles `failed`.
                let mut error = outcome.output;
                if claim.job.platform != "local"
                    && let Some(adapter) = self.delivery_adapter(&claim.job.platform)
                {
                    let name = claim.job.name.as_deref().unwrap_or(&claim.job.id);
                    let when = match crate::schedule::resolve_zone(&claim.job.tz) {
                        Ok(tz) => settle_now
                            .with_time_zone(tz)
                            .strftime("%Y-%m-%d %H:%M:%S")
                            .to_string(),
                        Err(_) => settle_now.strftime("%Y-%m-%d %H:%M:%S").to_string(),
                    };
                    let alert = format!(
                        "⚠ Cron watchdog '{name}' script failed\n\n{error}\n\nTime: {when}"
                    );
                    if let Err(delivery_error) =
                        adapter.deliver(&claim.job, &alert, &claim.attempt_id).await
                    {
                        error = format!("{error} (alert delivery also failed: {delivery_error})");
                    }
                }
                return self.settle_turn(home, claim, manual, Err(error), &settle_now, started);
            }
            let text = if outcome.output.trim().is_empty() || !parse_wake_gate(&outcome.output) {
                "[SILENT]".to_owned()
            } else {
                outcome.output
            };
            return self
                .settle_output(home, claim, manual, Ok(text), &settle_now, started)
                .await;
        }
        let session_id = format!("cron-{}-{}", claim.job.id, claim.attempt_id);
        let overrides = claim.job.turn_overrides();
        // Invalid stored effort pins (written before validation)
        // warn once here, where the job id is at hand; the turn
        // path ignores the pin and keeps the profile default.
        if let Err(e) = &overrides.reasoning_effort {
            eprintln!(
                "hermes-agent cron: job '{}': invalid stored reasoning_effort ({e}) — ignoring the pin",
                claim.job.id
            );
        }
        let turn = self
            .run_turn_guarded(
                home,
                &claim.job.id,
                &claim.token,
                &claim.attempt_id,
                &session_id,
                assembled,
                &overrides,
                tick_now,
                started,
            )
            .await;
        self.settle_output(home, claim, manual, turn, &settle_now, started)
            .await
    }

    /// Assemble the run prompt for one job, executing any pre-run
    /// script first (upstream prompt-build semantics): success with
    /// output injects a `Script Output` context block; success with
    /// EMPTY output returns `script_silent_empty = true` (upstream
    /// returns None — no AI call, nothing to report) without even
    /// assembling; failure injects a `Script Error` block carrying
    /// only the vetted one-line summary (never captured output) and
    /// the agent still runs to report it. `no_agent` jobs assemble
    /// nothing (the script IS the job). The block rides the port's
    /// extra-prompt lane, so the production port's tiered scan still
    /// covers the assembled prompt before any claim — upstream
    /// prepends the block ahead of the prompt; here it is appended
    /// after the job payload inside the same scanned assembly.
    async fn assemble_for_job(
        &self,
        home: &Path,
        job: &Job,
        extra_prompt: Option<&str>,
        monitor_block_reuse: Option<&str>,
        now: &Zoned,
    ) -> Result<AssembledJob, String> {
        if job.no_agent {
            return Ok(AssembledJob::default());
        }
        let mut extra_parts: Vec<String> = Vec::new();
        let mut monitor_error: Option<String> = None;
        let mut monitor_block: Option<String> = None;
        // Monitor gate FIRST (upstream `_apply_monitor_gate` in
        // `run_job`, before any agent/script machinery): unchanged
        // suppresses the run entirely (silent settle, no claim-time
        // turn); a source failure rides to execute_claimed and
        // settles the attempt `failed`; changed/first persists the
        // detection stamp NOW (before any claim/turn) and injects
        // the block. `monitor_block_reuse` carries an already-
        // persisted block across the job-changed re-assemble round
        // so detection is never evaluated twice for one fire.
        if let Some(block) = monitor_block_reuse {
            extra_parts.push(block.to_owned());
            monitor_block = Some(block.to_owned());
        } else if job.has_monitor() {
            let outcome = evaluate_monitor(
                home,
                job,
                self.resolve_script_timeout(),
                self.monitor_url_validator.as_ref(),
            )
            .await;
            match outcome {
                MonitorOutcome::Unchanged => {
                    return Ok(AssembledJob {
                        prompt: String::new(),
                        silent_empty: true,
                        monitor_error: None,
                        monitor_block: None,
                    });
                }
                MonitorOutcome::Failed { error } => {
                    eprintln!(
                        "hermes-agent cron: job {} monitor source failed: {error}",
                        job.id
                    );
                    monitor_error = Some(error);
                }
                MonitorOutcome::Changed {
                    hash,
                    output,
                    context_block,
                    ..
                } => {
                    let changed_ts = now.timestamp().as_second();
                    persist_monitor_state(home, &job.id, &hash, &output, changed_ts)
                        .await
                        .map_err(|e| {
                            format!("cannot record monitor change for job {}: {e}", job.id)
                        })?;
                    extra_parts.push(context_block.clone());
                    monitor_block = Some(context_block);
                }
            }
        }
        if job.script.is_some() {
            let outcome = self.run_script_pre_claim(home, job).await;
            if outcome.success && outcome.output.trim().is_empty() {
                return Ok(AssembledJob {
                    prompt: String::new(),
                    silent_empty: true,
                    monitor_error,
                    monitor_block,
                });
            }
            if outcome.success {
                extra_parts.push(format!(
                    "## Script Output\nThe following data was collected by a pre-run script. \
                     Use it as context for your analysis.\n\n```\n{}\n```",
                    outcome.output
                ));
            } else {
                eprintln!(
                    "hermes-agent cron: job {} pre-run script failed: {}",
                    job.id, outcome.output
                );
                extra_parts.push(format!(
                    "## Script Error\nThe data-collection script failed. Report this to the user; \
                     its full output is in the Hermes log on this machine (`hermes logs errors`).\n\n```\n{}\n```",
                    script_failure_summary(&outcome.output)
                ));
            }
        }
        if let Some(extra) = extra_prompt.filter(|e| !e.trim().is_empty()) {
            extra_parts.push(extra.to_owned());
        }
        let extra = extra_parts.join("\n\n");
        let assembled = self
            .port
            .assemble(home, job, (!extra.is_empty()).then_some(extra.as_str()))
            .await?;
        Ok(AssembledJob {
            prompt: assembled,
            silent_empty: false,
            monitor_error,
            monitor_block,
        })
    }

    /// One agent-running tick over one profile home at `now`.
    ///
    /// Order per due job: assemble+scan (refusal claims nothing)
    /// -> CAS claim in a short-lived scope (dropped before the
    /// turn) -> re-read check: when the claimed row differs from
    /// the scanned snapshot (edited during setup), the claim is
    /// released untouched (slot restored) and the job is
    /// re-assembled and re-claimed once from the fresh row; a
    /// second mismatch books an honest `failed` attempt -> guarded
    /// turn (ownership loss cancels it) -> settle in a fresh scope.
    /// Every claim/settle stamps a fresh clock (`now` plus elapsed
    /// tick time), never the shared tick timestamp. A preflight
    /// failure (missing API key) errors before any job is touched
    /// so the caller can skip the profile tick without burning
    /// attempts. Non-local jobs settle `failed` naming the
    /// platform and never run a turn.
    pub async fn tick_profile(&self, home: &Path, now: &Zoned) -> CronResult<Vec<TurnDueJob>> {
        let started = Instant::now();
        let due = crate::CronReader::open(&home.join("cron.db"))?.due_jobs(now)?;
        // Emergency-stop fence BEFORE any claim (operator pause):
        // skip the whole tick honestly — no attempt booked, no
        // schedule advanced, the slot fires on a later tick once
        // the stop disengages.
        if let Some(notice) = estop_notice(home) {
            return Ok(due
                .into_iter()
                .map(|job| TurnDueJob {
                    scheduled_ts: job.next_due_ts.unwrap_or_default(),
                    job,
                    attempt_id: None,
                    missed_count: 0,
                    outcome: TurnTickOutcome::SkippedEstop,
                    delivery_file: None,
                    error: Some(notice.clone()),
                })
                .collect());
        }
        // Tick-level preflight (missing API key skips the profile
        // without burning attempts) — skipped only when every due
        // job is `no_agent` (script-only jobs never reach a model,
        // so a missing provider key must not block them).
        let needs_preflight = due.is_empty() || due.iter().any(|job| !job.no_agent);
        if needs_preflight {
            self.port
                .preflight(home)
                .await
                .map_err(|e| CronError::InvalidState("cron turn preflight".into(), e))?;
        }
        let mut fired = Vec::new();
        'jobs: for scanned in due {
            let mut job = scanned;
            let mut assembled_job = match self.assemble_for_job(home, &job, None, None, now).await {
                Ok(assembled) => assembled,
                Err(error) => {
                    fired.push(TurnDueJob {
                        scheduled_ts: job.next_due_ts.unwrap_or_default(),
                        job,
                        attempt_id: None,
                        missed_count: 0,
                        outcome: TurnTickOutcome::AssembleFailed,
                        delivery_file: None,
                        error: Some(error),
                    });
                    continue 'jobs;
                }
            };
            for round in 0..2u8 {
                // Claim-time emergency-stop recheck: the pre-tick
                // fence ran before assemble (an await), so a pause
                // engaged during setup must still stop the claim —
                // no attempt booked, no schedule advanced.
                if let Some(notice) = estop_notice(home) {
                    fired.push(TurnDueJob {
                        scheduled_ts: job.next_due_ts.unwrap_or_default(),
                        job,
                        attempt_id: None,
                        missed_count: 0,
                        outcome: TurnTickOutcome::SkippedEstop,
                        delivery_file: None,
                        error: Some(notice),
                    });
                    continue 'jobs;
                }
                let claim_now = fresh_now(now, started);
                let claim = {
                    let store = Self::open_store(home)?;
                    store.claim_due(
                        &job.id,
                        &self.owner,
                        &claim_now,
                        self.claim_ttl_seconds,
                        self.catch_up_missed,
                    )?
                };
                let Some(claim) = claim else {
                    continue 'jobs; // lost the CAS to a racing ticker/holder
                };
                if !claim.fire {
                    fired.push(TurnDueJob {
                        job: claim.job.clone(),
                        attempt_id: Some(claim.attempt_id.clone()),
                        scheduled_ts: claim.scheduled_ts,
                        missed_count: claim.missed_count,
                        outcome: TurnTickOutcome::SkippedMissed,
                        delivery_file: None,
                        error: None,
                    });
                    continue 'jobs;
                }
                if job_changed(&job, &claim.job) {
                    if round == 0 {
                        let released_attempt = claim.attempt_id.clone();
                        let restored = {
                            let store = Self::open_store(home)?;
                            store.release_claim_if_unchanged(
                                &claim.job.id,
                                &claim.token,
                                &claim.attempt_id,
                                "job changed during run setup; released for re-assemble",
                                Some(claim.scheduled_ts),
                                claim.advanced_next_due_ts,
                                schedule_payload_fingerprint(&claim.job),
                                &fresh_now(now, started),
                            )?
                        };
                        if !restored {
                            // An operator edit landed while the claim
                            // was held (the token survives edits): the
                            // edit stands, including its recomputed
                            // slot. Book the released attempt honestly
                            // and do not re-claim this tick.
                            fired.push(TurnDueJob {
                                job: claim.job.clone(),
                                attempt_id: Some(released_attempt),
                                scheduled_ts: claim.scheduled_ts,
                                missed_count: claim.missed_count,
                                outcome: TurnTickOutcome::DeliveryFailed,
                                delivery_file: None,
                                error: Some(
                                    "job changed during run setup; operator edit stands, slot not restored"
                                        .to_owned(),
                                ),
                            });
                            continue 'jobs;
                        }
                        match jobs_fresh(home, &claim.job.id) {
                            Ok(fresh) => job = fresh,
                            Err(error) => {
                                fired.push(TurnDueJob {
                                    job: claim.job.clone(),
                                    attempt_id: Some(released_attempt),
                                    scheduled_ts: claim.scheduled_ts,
                                    missed_count: claim.missed_count,
                                    outcome: TurnTickOutcome::DeliveryFailed,
                                    delivery_file: None,
                                    error: Some(format!("job vanished during run setup: {error}")),
                                });
                                continue 'jobs;
                            }
                        }
                        let new_assembled = match self
                            .assemble_for_job(
                                home,
                                &job,
                                None,
                                assembled_job.monitor_block.as_deref(),
                                now,
                            )
                            .await
                        {
                            Ok(assembled) => assembled,
                            Err(error) => {
                                fired.push(TurnDueJob {
                                    scheduled_ts: job.next_due_ts.unwrap_or(claim.scheduled_ts),
                                    job,
                                    attempt_id: Some(released_attempt),
                                    missed_count: claim.missed_count,
                                    outcome: TurnTickOutcome::AssembleFailed,
                                    delivery_file: None,
                                    error: Some(error),
                                });
                                continue 'jobs;
                            }
                        };
                        assembled_job = new_assembled;
                        continue;
                    }
                    let error = "job changed during run setup".to_owned();
                    {
                        let store = Self::open_store(home)?;
                        store.finish_claim(
                            &claim.job.id,
                            &claim.token,
                            &claim.attempt_id,
                            false,
                            None,
                            Some(&error),
                            &fresh_now(now, started),
                        )?;
                    }
                    fired.push(TurnDueJob {
                        job: claim.job,
                        attempt_id: Some(claim.attempt_id),
                        scheduled_ts: claim.scheduled_ts,
                        missed_count: claim.missed_count,
                        outcome: TurnTickOutcome::TurnFailed,
                        delivery_file: None,
                        error: Some(error),
                    });
                    continue 'jobs;
                }
                if claim.job.platform != "local"
                    && !assembled_job.silent_empty
                    && assembled_job.monitor_error.is_none()
                    && self.delivery_adapter(&claim.job.platform).is_none()
                {
                    let error = format!(
                        "delivery to {} is not wired in this build",
                        claim.job.platform
                    );
                    let store = Self::open_store(home)?;
                    store.finish_claim(
                        &claim.job.id,
                        &claim.token,
                        &claim.attempt_id,
                        false,
                        None,
                        Some(&error),
                        &fresh_now(now, started),
                    )?;
                    fired.push(TurnDueJob {
                        job: claim.job.clone(),
                        attempt_id: Some(claim.attempt_id.clone()),
                        scheduled_ts: claim.scheduled_ts,
                        missed_count: claim.missed_count,
                        outcome: TurnTickOutcome::DeliveryFailed,
                        delivery_file: None,
                        error: Some(error),
                    });
                    continue 'jobs;
                }
                let settled = self
                    .execute_claimed(
                        home,
                        &claim,
                        false,
                        &assembled_job.prompt,
                        assembled_job.silent_empty,
                        assembled_job.monitor_error.as_deref(),
                        now,
                        started,
                    )
                    .await?;
                let outcome = settled.outcome;
                let delivery_file = settled.delivery_file;
                let error = settled.error;
                fired.push(TurnDueJob {
                    job: claim.job,
                    attempt_id: Some(claim.attempt_id),
                    scheduled_ts: claim.scheduled_ts,
                    missed_count: claim.missed_count,
                    outcome,
                    delivery_file,
                    error,
                });
                continue 'jobs;
            }
        }
        Ok(fired)
    }

    /// Execute one manual run end to end through the same port
    /// (dashboard trigger): non-local, preflight, and assemble
    /// refusals happen before any claim; a lost claim reads back
    /// as paused /
    /// already-running; an executed run settles under the manual
    /// fence (pending slot and repeat budget untouched). Like the
    /// tick path, a claim whose row no longer matches the assembled
    /// snapshot is released untouched and re-assembled once from
    /// the fresh row; a second mismatch settles an honest `failed`
    /// attempt (`job changed during run setup`).
    pub async fn run_manual(
        &self,
        home: &Path,
        job: &Job,
        extra_prompt: Option<&str>,
        now: &Zoned,
    ) -> Result<ManualRunOutcome, ManualRunRefusal> {
        // Emergency-stop fence BEFORE any claim (operator pause):
        // refuse honestly, book nothing, advance nothing.
        if let Some(notice) = estop_notice(home) {
            return Err(ManualRunRefusal::Estop(notice));
        }
        if job.platform != "local" && self.delivery_adapter(&job.platform).is_none() {
            return Err(ManualRunRefusal::NotWired(format!(
                "delivery to {} is not wired in this build; job not run, nothing changed",
                job.platform
            )));
        }
        // Preflight (missing API key etc.) before any claim, like
        // the tick path: a configuration error must refuse without
        // burning an attempt, never settle a failed attempt. Pinned
        // jobs preflight against their pins; `no_agent` jobs never
        // reach a model, so no provider preflight applies.
        if !job.no_agent {
            self.port
                .preflight_with_overrides(home, &job.turn_overrides())
                .await
                .map_err(ManualRunRefusal::Preflight)?;
        }
        let started = Instant::now();
        let mut current = job.clone();
        let mut assembled_job = self
            .assemble_for_job(home, &current, extra_prompt, None, now)
            .await
            .map_err(ManualRunRefusal::Blocked)?;
        for round in 0..2u8 {
            // Claim-time emergency-stop recheck (manual path): the
            // fence above ran before preflight+assemble (awaits),
            // so a pause engaged during setup still refuses here,
            // booking nothing.
            if let Some(notice) = estop_notice(home) {
                return Err(ManualRunRefusal::Estop(notice));
            }
            let claim = {
                let store =
                    Self::open_store(home).map_err(|e| ManualRunRefusal::Store(e.to_string()))?;
                store
                    .claim_manual(
                        &current.id,
                        &self.owner,
                        &fresh_now(now, started),
                        self.claim_ttl_seconds,
                    )
                    .map_err(|e| ManualRunRefusal::Store(e.to_string()))?
            };
            let Some(claim) = claim else {
                let fresh = jobs_fresh(home, &current.id)
                    .map_err(|e| ManualRunRefusal::Store(e.to_string()))?;
                let now_s = fresh_now(now, started).timestamp().as_second();
                let running = fresh.claim_token.is_some()
                    && fresh
                        .claim_expires_ts
                        .is_some_and(|expires| expires > now_s);
                let reason = if running {
                    "job is already running"
                } else if !fresh.enabled || fresh.state == crate::store::JobState::Paused {
                    "job is paused"
                } else {
                    "job is not runnable"
                };
                return Err(ManualRunRefusal::NotRunnable(reason.to_owned()));
            };
            if job_changed(&current, &claim.job) {
                if round == 0 {
                    {
                        let store = Self::open_store(home)
                            .map_err(|e| ManualRunRefusal::Store(e.to_string()))?;
                        store
                            .release_claim_if_unchanged(
                                &claim.job.id,
                                &claim.token,
                                &claim.attempt_id,
                                "job changed during run setup; released for re-assemble",
                                None,
                                claim.advanced_next_due_ts,
                                schedule_payload_fingerprint(&claim.job),
                                &fresh_now(now, started),
                            )
                            .map_err(|e| ManualRunRefusal::Store(e.to_string()))?;
                    }
                    current = jobs_fresh(home, &claim.job.id)
                        .map_err(|e| ManualRunRefusal::Store(e.to_string()))?;
                    let new_assembled = self
                        .assemble_for_job(
                            home,
                            &current,
                            extra_prompt,
                            assembled_job.monitor_block.as_deref(),
                            now,
                        )
                        .await
                        .map_err(ManualRunRefusal::Blocked)?;
                    assembled_job = new_assembled;
                    continue;
                }
                let error = "job changed during run setup".to_owned();
                {
                    let store = Self::open_store(home)
                        .map_err(|e| ManualRunRefusal::Store(e.to_string()))?;
                    store
                        .finish_claim_manual(
                            &claim.job.id,
                            &claim.token,
                            &claim.attempt_id,
                            false,
                            None,
                            Some(&error),
                            &fresh_now(now, started),
                        )
                        .map_err(|e| ManualRunRefusal::Store(e.to_string()))?;
                }
                return Ok(ManualRunOutcome {
                    job: claim.job,
                    attempt_id: claim.attempt_id,
                    success: false,
                    output: None,
                    delivery_file: None,
                    error: Some(error),
                });
            }
            let settled = self
                .execute_claimed(
                    home,
                    &claim,
                    true,
                    &assembled_job.prompt,
                    assembled_job.silent_empty,
                    assembled_job.monitor_error.as_deref(),
                    now,
                    started,
                )
                .await
                .map_err(|e| ManualRunRefusal::Store(e.to_string()))?;
            let outcome = settled.outcome;
            let delivery_file = settled.delivery_file;
            let error = settled.error;
            let text = settled.text;
            let success = matches!(
                outcome,
                TurnTickOutcome::Delivered | TurnTickOutcome::Silent
            );
            return Ok(ManualRunOutcome {
                job: jobs_fresh(home, &claim.job.id)
                    .map_err(|e| ManualRunRefusal::Store(e.to_string()))?,
                attempt_id: claim.attempt_id.clone(),
                success,
                output: text,
                delivery_file,
                error,
            });
        }
        Err(ManualRunRefusal::Store(
            "manual run setup exhausted rescan rounds".into(),
        ))
    }

    /// Startup recovery for one profile: settle expired claims
    /// whose owner never finished (attempt `failed` naming the
    /// expiry, claim cleared). Returns the recovered
    /// `(job_id, attempt_id)` pairs for logging.
    pub fn recover_expired_claims(
        &self,
        home: &Path,
        now: &Zoned,
    ) -> CronResult<Vec<(String, String)>> {
        Self::open_store(home)?.recover_expired_claims(now)
    }

    /// Sweep orphaned output files for one profile: final
    /// `<ts>-<attempt>.md` files with no `delivered` attempt receipt
    /// naming them (the crash window between publish-rename and
    /// settle, or a deleted job's leftovers), plus staged
    /// `.{ts}.{attempt}.tmp` files whose attempt is neither
    /// `claimed` nor `delivered`. Returns the number of files
    /// deleted; the caller logs it.
    ///
    /// Containment (H4): every level is inspected with
    /// `symlink_metadata` and symlinks are NEVER followed — a
    /// symlinked output root skips the whole sweep, a symlinked
    /// job dir is skipped whole, and a symlinked file is left in
    /// place; each skip is reported on stderr for the operator.
    /// Only regular files with recognized attempt-report names
    /// ([`attempt_report_attempt_id`] / [`attempt_temp_attempt_id`])
    /// are removed — any other `.md` (operator notes, exports) is
    /// not ours to delete. And the sweep is two-phase: every job's
    /// ledger is read BEFORE anything is deleted, so a ledger
    /// read failure aborts the whole sweep with an error and zero
    /// deletions (never an empty receipt set acted on).
    pub fn sweep_orphan_outputs(&self, home: &Path) -> CronResult<usize> {
        let store = Self::open_store(home)?;
        let output_root = home.join("cron").join("output");
        match output_root.symlink_metadata() {
            Ok(md) if md.file_type().is_symlink() => {
                eprintln!(
                    "hermes-agent cron: sweep skipped symlinked output root {}; \
                     refusing to delete through a symlink (left for an operator)",
                    output_root.display()
                );
                return Ok(0);
            }
            Ok(md) if !md.is_dir() => return Ok(0),
            Ok(_) => {}
            Err(_) => return Ok(0),
        }
        let Ok(job_entries) = std::fs::read_dir(&output_root) else {
            return Ok(0);
        };
        // Phase 1: collect real (non-symlink) job dirs and read
        // EVERY job's ledger. Any read failure aborts here, before
        // a single file is deleted.
        let mut jobs: Vec<(PathBuf, Vec<Attempt>)> = Vec::new();
        for job_entry in job_entries.flatten() {
            let job_dir = job_entry.path();
            let Ok(metadata) = job_dir.symlink_metadata() else {
                continue;
            };
            if metadata.file_type().is_symlink() {
                eprintln!(
                    "hermes-agent cron: sweep skipped symlinked job dir {}; \
                     refusing to delete through a symlink (left for an operator)",
                    job_dir.display()
                );
                continue;
            }
            if !metadata.is_dir() {
                continue;
            }
            let job_id = job_entry.file_name().to_string_lossy().into_owned();
            let attempts = store.list_attempts(&job_id)?;
            jobs.push((job_dir, attempts));
        }
        // Phase 2: delete recognized orphans in real job dirs only.
        let mut deleted = 0usize;
        for (job_dir, attempts) in &jobs {
            let delivered_files: HashSet<String> = attempts
                .iter()
                .filter(|a| a.status == "delivered")
                .filter_map(|a| a.receipt_id.as_ref())
                .filter_map(|receipt| {
                    Path::new(receipt)
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                })
                .collect();
            let live_attempts: HashSet<&str> = attempts
                .iter()
                .filter(|a| a.status == "claimed" || a.status == "delivered")
                .map(|a| a.id.as_str())
                .collect();
            let Ok(files) = std::fs::read_dir(job_dir) else {
                continue;
            };
            for file in files.flatten() {
                let Ok(metadata) = file.path().symlink_metadata() else {
                    continue;
                };
                if metadata.file_type().is_symlink() {
                    eprintln!(
                        "hermes-agent cron: sweep skipped symlinked output file {}; \
                         refusing to delete through a symlink (left for an operator)",
                        file.path().display()
                    );
                    continue;
                }
                if !metadata.file_type().is_file() {
                    continue;
                }
                let name = file.file_name().to_string_lossy().into_owned();
                let orphan = if let Some(attempt) = attempt_temp_attempt_id(&name) {
                    !live_attempts.contains(attempt)
                } else if attempt_report_attempt_id(&name).is_some() {
                    !delivered_files.contains(&name)
                } else {
                    false
                };
                if orphan && std::fs::remove_file(file.path()).is_ok() {
                    deleted += 1;
                }
            }
        }
        Ok(deleted)
    }

    /// Drain-settle this runner's own still-claimed attempts for
    /// one profile (daemon shutdown): each settles `failed` with
    /// `reason` where the claim token is still ours. Returns the
    /// job ids settled.
    pub fn settle_own_claims(
        &self,
        home: &Path,
        reason: &str,
        now: &Zoned,
    ) -> CronResult<Vec<String>> {
        Self::open_store(home)?.settle_own_claims(&self.owner, reason, now)
    }
}

/// Recognized final attempt-report name `<scheduled_ts>-<attempt>.md`
/// (the publisher's scheme in [`AgentCronRunner::prepare_output_temp`]:
/// decimal timestamp — optionally negative — then a hex attempt id,
/// which the store mints as a UUID-simple 32-hex string; the sweep
/// accepts any hex attempt id of at least 8 chars so crash-window
/// files from older/shorter fixtures still qualify). Returns the
/// attempt id. Anything else (`notes.md`, `operator-notes.md`, …)
/// is not a name this publisher ever writes and the sweep leaves it.
fn attempt_report_attempt_id(name: &str) -> Option<&str> {
    let stem = name.strip_suffix(".md")?;
    let rest = stem.strip_prefix('-').unwrap_or(stem);
    let (ts, attempt) = rest.split_once('-')?;
    if ts.is_empty() || !ts.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    if attempt.len() < 8 || !attempt.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    Some(attempt)
}

/// Recognized staged-temp name `.{scheduled_ts}.{attempt}.tmp`
/// (see [`attempt_report_attempt_id`] for the minting scheme).
/// Returns the attempt id.
fn attempt_temp_attempt_id(name: &str) -> Option<&str> {
    let rest = name.strip_prefix('.')?.strip_suffix(".tmp")?;
    let (ts, attempt) = rest.rsplit_once('.')?;
    let ts_digits = ts.strip_prefix('-').unwrap_or(ts);
    if ts_digits.is_empty() || !ts_digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    if attempt.is_empty() || !attempt.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    Some(attempt)
}

/// Fresh snapshot of one job in a short-lived store scope.
fn jobs_fresh(home: &Path, job_id: &str) -> CronResult<Job> {
    crate::CronReader::open(&home.join("cron.db"))?
        .get_job(job_id)?
        .ok_or_else(|| CronError::NotFound(format!("job {job_id} vanished")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::NewJob;
    use std::sync::atomic::{AtomicBool, Ordering};

    const T0: i64 = 1_767_225_600;

    fn at(secs: i64) -> Zoned {
        jiff::Timestamp::new(secs, 0)
            .expect("ts")
            .to_zoned_datetime(jiff::tz::TimeZone::UTC)
    }

    /// Stub turn port: `run_turn` records that it ran; assemble can
    /// engage the emergency stop mid-setup (the M1(d) window between
    /// the pre-tick estop fence and the claim).
    struct StubPort {
        turn_called: Arc<AtomicBool>,
        estop_on_assemble: bool,
    }

    #[async_trait::async_trait]
    impl CronTurnPort for StubPort {
        async fn assemble(
            &self,
            home: &Path,
            _job: &Job,
            _extra_prompt: Option<&str>,
        ) -> Result<String, String> {
            if self.estop_on_assemble {
                std::fs::write(
                    home.join(ESTOP_SENTINEL_NAME),
                    "{\"reason\": \"halt during setup\"}\n",
                )
                .expect("write ESTOP");
            }
            Ok("prompt".to_owned())
        }

        async fn run_turn(
            &self,
            _home: &Path,
            _session_id: &str,
            _prompt: &str,
        ) -> Result<String, String> {
            self.turn_called.store(true, Ordering::SeqCst);
            Ok("report".to_owned())
        }
    }

    fn stub_runner(turn_called: Arc<AtomicBool>, estop_on_assemble: bool) -> AgentCronRunner {
        AgentCronRunner::new(
            Arc::new(StubPort {
                turn_called,
                estop_on_assemble,
            }),
            "unit-test-owner",
        )
    }

    fn seed_store(home: &Path) {
        drop(CronStore::open(&home.join("cron.db")).expect("seed store"));
    }

    /// H4: the sweep must never follow a symlinked job dir or file,
    /// and must delete only recognized `<ts>-<attempt>.md` reports —
    /// unrelated Markdown in a job dir is the operator's, not ours.
    #[cfg(unix)]
    #[test]
    fn sweep_skips_symlinks_and_unrecognized_markdown() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        seed_store(home);
        let runner = stub_runner(Arc::new(AtomicBool::new(false)), false);
        let output = home.join("cron").join("output");
        let job_dir = output.join("job1");
        std::fs::create_dir_all(&job_dir).expect("job dir");
        let orphan = job_dir.join("1735689600-deadbeefcafe.md");
        std::fs::write(&orphan, "never settled").expect("orphan");
        let notes = job_dir.join("notes.md");
        std::fs::write(&notes, "operator notes").expect("notes");
        let hyphenated = job_dir.join("operator-notes.md");
        std::fs::write(&hyphenated, "operator notes").expect("hyphenated");
        // Symlinked report file inside a real job dir: never deleted
        // through, and its target is never removed.
        let victim_file = home.join("victim.txt");
        std::fs::write(&victim_file, "keep").expect("victim file");
        let linked_file = job_dir.join("1735689600-cafebabe1234.md");
        std::os::unix::fs::symlink(&victim_file, &linked_file).expect("symlink file");
        // Symlinked job dir pointing at a victim dir holding a
        // recognized-name orphan: the sweep must not enter it.
        let victim_dir = home.join("victim-job-dir");
        std::fs::create_dir_all(&victim_dir).expect("victim dir");
        let victim_orphan = victim_dir.join("1735689600-deadbeefcafe.md");
        std::fs::write(&victim_orphan, "keep").expect("victim orphan");
        std::os::unix::fs::symlink(&victim_dir, output.join("badjob")).expect("symlink job dir");

        let deleted = runner.sweep_orphan_outputs(home).expect("sweep");
        assert_eq!(deleted, 1, "only the real recognized orphan is deleted");
        assert!(!orphan.exists(), "recognized orphan removed");
        assert!(notes.exists(), "unrecognized .md kept");
        assert!(hyphenated.exists(), "unrecognized hyphenated .md kept");
        assert!(victim_file.exists(), "symlink target kept");
        assert!(victim_orphan.exists(), "file behind symlinked job dir kept");
    }

    /// H4: a symlinked output root is skipped whole (reported on
    /// stderr), never swept through.
    #[cfg(unix)]
    #[test]
    fn sweep_skips_symlinked_output_root() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        seed_store(home);
        let runner = stub_runner(Arc::new(AtomicBool::new(false)), false);
        let outside = home.join("outside-output");
        let outside_job = outside.join("job1");
        std::fs::create_dir_all(&outside_job).expect("outside job dir");
        let orphan = outside_job.join("1735689600-deadbeefcafe.md");
        std::fs::write(&orphan, "keep").expect("outside orphan");
        std::fs::create_dir_all(home.join("cron")).expect("cron dir");
        std::os::unix::fs::symlink(&outside, home.join("cron").join("output"))
            .expect("symlink output root");

        let deleted = runner.sweep_orphan_outputs(home).expect("sweep");
        assert_eq!(deleted, 0, "symlinked output root deletes nothing");
        assert!(orphan.exists(), "file behind symlinked root kept");
    }

    /// H4: a ledger read failure aborts the sweep with an error and
    /// ZERO deletions (never an empty receipt set acted on).
    #[test]
    fn sweep_aborts_without_deleting_when_ledger_read_fails() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        seed_store(home);
        // Poison one attempt row so `list_attempts` fails on decode.
        {
            let conn = rusqlite::Connection::open(home.join("cron.db")).expect("raw conn");
            conn.execute_batch("PRAGMA foreign_keys=OFF;")
                .expect("fk off for poison row");
            conn.execute(
                "INSERT INTO attempts (id, job_id, scheduled_ts, claimed_ts, status, \
                 missed_count) VALUES ('poison', 'job1', 1, 'bogus', 'claimed', 0)",
                [],
            )
            .expect("poison row");
        }
        let runner = stub_runner(Arc::new(AtomicBool::new(false)), false);
        let job_dir = home.join("cron").join("output").join("job1");
        std::fs::create_dir_all(&job_dir).expect("job dir");
        let orphan = job_dir.join("1735689600-deadbeefcafe.md");
        std::fs::write(&orphan, "keep").expect("orphan");

        let result = runner.sweep_orphan_outputs(home);
        assert!(
            result.is_err(),
            "ledger failure must abort the sweep: {result:?}"
        );
        assert!(orphan.exists(), "nothing deleted on ledger failure");
    }

    /// H4: publishing containment is verified BEFORE `create_dir_all`
    /// — a `cron/` symlink escaping the profile home is refused and
    /// creates nothing outside.
    #[cfg(unix)]
    #[test]
    fn verified_output_dir_refuses_escaping_symlink_without_creating() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().join("home");
        std::fs::create_dir_all(&home).expect("home");
        let outside = dir.path().join("outside");
        std::fs::create_dir_all(&outside).expect("outside");
        std::os::unix::fs::symlink(&outside, home.join("cron")).expect("symlink cron");

        let result = AgentCronRunner::verified_output_dir(&home, "job1");
        assert!(result.is_err(), "escaping symlink refused: {result:?}");
        assert!(
            !outside.join("output").exists(),
            "no directory created outside the profile home"
        );
    }

    /// M1(d): an emergency stop engaged during setup (assemble) is
    /// rechecked at claim time — no claim, no attempt, no turn.
    #[tokio::test]
    async fn estop_engaged_during_setup_blocks_the_claim() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let job_id = {
            let store = CronStore::open(&home.join("cron.db")).expect("store");
            let job = NewJob::prompt(
                crate::schedule::Schedule::interval(1).expect("interval"),
                "hello",
            );
            store.create_job(&job, &at(T0)).expect("job").id
        };
        let turn_called = Arc::new(AtomicBool::new(false));
        let runner = stub_runner(Arc::clone(&turn_called), true);

        let fired = runner.tick_profile(home, &at(T0 + 61)).await.expect("tick");
        assert_eq!(fired.len(), 1);
        assert_eq!(fired[0].outcome, TurnTickOutcome::SkippedEstop);
        assert_eq!(fired[0].attempt_id, None);
        assert!(
            !turn_called.load(Ordering::SeqCst),
            "no turn may run after claim-time estop recheck"
        );
        let store = CronStore::open(&home.join("cron.db")).expect("store");
        assert!(
            store.list_attempts(&job_id).expect("attempts").is_empty(),
            "no attempt booked"
        );
    }

    /// Recording stub port: assembled prompts (with the extra
    /// monitor/script block) are captured for assertions.
    struct RecordingPort {
        prompts: Arc<std::sync::Mutex<Vec<String>>>,
    }

    #[async_trait::async_trait]
    impl CronTurnPort for RecordingPort {
        async fn assemble(
            &self,
            _home: &Path,
            job: &Job,
            extra_prompt: Option<&str>,
        ) -> Result<String, String> {
            let mut prompt = job.payload.clone();
            if let Some(extra) = extra_prompt {
                prompt.push_str("\n\n");
                prompt.push_str(extra);
            }
            Ok(prompt)
        }

        async fn run_turn(
            &self,
            _home: &Path,
            _session_id: &str,
            prompt: &str,
        ) -> Result<String, String> {
            self.prompts
                .lock()
                .expect("prompts lock")
                .push(prompt.to_owned());
            Ok("report".to_owned())
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn monitor_contention_preserves_snapshot_and_retries_change_on_next_tick() {
        use std::os::unix::fs::PermissionsExt as _;
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let scripts = home.join("scripts");
        std::fs::create_dir(&scripts).unwrap();
        let script = scripts.join("watch.sh");
        std::fs::write(&script, "#!/bin/sh\nprintf alpha\n").unwrap();
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
        let db = home.join("cron.db");
        let job = {
            let store = CronStore::open(&db).unwrap();
            let mut input = NewJob::prompt(crate::Schedule::interval(1).unwrap(), "watch");
            input.monitor_script = Some("watch.sh".to_owned());
            store.create_job(&input, &at(T0)).unwrap()
        };
        let prompts = Arc::new(std::sync::Mutex::new(Vec::new()));
        let runner = AgentCronRunner::new(
            Arc::new(RecordingPort {
                prompts: Arc::clone(&prompts),
            }),
            "test",
        );

        let first = runner.tick_profile(home, &at(T0 + 61)).await.unwrap();
        assert_eq!(first[0].outcome, TurnTickOutcome::Delivered);
        let old = jobs_fresh(home, &job.id).unwrap();
        let snapshot = read_monitor_snapshot(home, &job.id);
        assert_eq!(snapshot, "alpha");
        std::fs::write(&script, "#!/bin/sh\nprintf beta\n").unwrap();

        let held = crate::try_acquire_writer_lock(&db).unwrap();
        let (release, until) = std::sync::mpsc::channel::<()>();
        let worker = std::thread::spawn(move || {
            let _ = until.recv_timeout(Duration::from_secs(7));
            drop(held);
        });
        let refused = runner.tick_profile(home, &at(T0 + 122)).await.unwrap();
        drop(release);
        worker.join().unwrap();
        assert_eq!(refused[0].outcome, TurnTickOutcome::AssembleFailed);
        assert!(refused[0].error.as_deref().unwrap().contains("writer lock"));
        assert!(refused[0].attempt_id.is_none());
        assert_eq!(prompts.lock().unwrap().len(), 1);
        let unchanged = jobs_fresh(home, &job.id).unwrap();
        assert_eq!(unchanged.monitor_hash, old.monitor_hash);
        assert_eq!(unchanged.next_due_ts, old.next_due_ts);
        assert_eq!(read_monitor_snapshot(home, &job.id), snapshot);

        let retried = runner.tick_profile(home, &at(T0 + 123)).await.unwrap();
        assert_eq!(retried[0].outcome, TurnTickOutcome::Delivered);
        let prompts = prompts.lock().unwrap();
        assert_eq!(prompts.len(), 2);
        assert!(prompts[1].contains("-alpha"));
        assert!(prompts[1].contains("+beta"));
    }

    #[tokio::test]
    async fn monitor_script_fires_only_on_change_and_failure_keeps_hash() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let scripts = home.join("scripts");
        std::fs::create_dir_all(&scripts).expect("scripts dir");
        let state = scripts.join("state.txt");
        std::fs::write(&state, "alpha\n").expect("state");
        std::fs::write(
            scripts.join("watch.sh"),
            "#!/bin/sh\ncat \"$(dirname \"$0\")/state.txt\"\n",
        )
        .expect("watch script");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::set_permissions(
                scripts.join("watch.sh"),
                std::fs::Permissions::from_mode(0o755),
            )
            .expect("chmod");
        }
        let job_id = {
            let store = CronStore::open(&home.join("cron.db")).expect("store");
            let mut input = NewJob::prompt(
                crate::schedule::Schedule::interval(1).expect("interval"),
                "summarize the watched value",
            );
            input.monitor_script = Some("watch.sh".to_owned());
            store.create_job(&input, &at(T0)).expect("job").id
        };
        let prompts = Arc::new(std::sync::Mutex::new(Vec::new()));
        let runner = AgentCronRunner::new(
            Arc::new(RecordingPort {
                prompts: Arc::clone(&prompts),
            }),
            "unit-test-owner",
        );

        // First tick: baseline run fires with the first-run block.
        let fired = runner
            .tick_profile(home, &at(T0 + 61))
            .await
            .expect("tick 1");
        assert_eq!(fired[0].outcome, TurnTickOutcome::Delivered);
        {
            let seen = prompts.lock().expect("lock");
            assert_eq!(seen.len(), 1, "first observation runs the agent");
            assert!(seen[0].contains("Monitor Baseline"), "{}", seen[0]);
            assert!(seen[0].contains("alpha"), "{}", seen[0]);
        }
        // Unchanged tick: silent, no second turn.
        let fired = runner
            .tick_profile(home, &at(T0 + 122))
            .await
            .expect("tick 2");
        assert_eq!(fired[0].outcome, TurnTickOutcome::Silent);
        assert_eq!(prompts.lock().expect("lock").len(), 1);
        // Changed tick: fires again carrying the diff block.
        std::fs::write(&state, "beta\n").expect("state change");
        let fired = runner
            .tick_profile(home, &at(T0 + 183))
            .await
            .expect("tick 3");
        assert_eq!(fired[0].outcome, TurnTickOutcome::Delivered);
        {
            let seen = prompts.lock().expect("lock");
            assert_eq!(seen.len(), 2);
            assert!(seen[1].contains("MONITOR CHANGE DETECTED"), "{}", seen[1]);
            assert!(seen[1].contains("-alpha"), "{}", seen[1]);
            assert!(seen[1].contains("+beta"), "{}", seen[1]);
        }
        let beta_hash = {
            let store = CronStore::open(&home.join("cron.db")).expect("store");
            store
                .get_job(&job_id)
                .expect("get")
                .expect("row")
                .monitor_hash
                .expect("hash stamped")
        };
        // The script runner strips the trailing newline from stdout.
        assert_eq!(beta_hash, monitor_output_hash("beta"));
        // Source failure: attempt fails naming the monitor, the
        // stored hash is untouched, no turn runs.
        std::fs::write(scripts.join("watch.sh"), "#!/bin/sh\nexit 3\n").expect("break script");
        let fired = runner
            .tick_profile(home, &at(T0 + 244))
            .await
            .expect("tick 4");
        assert_eq!(fired[0].outcome, TurnTickOutcome::TurnFailed);
        let error = fired[0].error.as_deref().expect("error booked");
        assert!(error.contains("Cron monitor"), "{error}");
        assert!(error.contains("source failed"), "{error}");
        assert_eq!(prompts.lock().expect("lock").len(), 2);
        let store = CronStore::open(&home.join("cron.db")).expect("store");
        assert_eq!(
            store
                .get_job(&job_id)
                .expect("get")
                .expect("row")
                .monitor_hash
                .as_deref(),
            Some(beta_hash.as_str()),
            "failure persists nothing"
        );
    }

    #[test]
    fn monitor_diff_renders_unified_hunks() {
        let diff = build_monitor_diff("a\nb\nc\n", "a\nx\nc\n");
        assert!(diff.starts_with("--- previous\n+++ current"), "{diff}");
        assert!(diff.contains("@@ -1,3 +1,3 @@"), "{diff}");
        assert!(diff.contains("\n-b"), "{diff}");
        assert!(diff.contains("\n+x"), "{diff}");
        assert!(diff.contains("\n a"), "{diff}");
    }

    #[tokio::test]
    async fn monitor_url_evaluates_against_loopback_fixture() {
        use std::io::{Read as _, Write as _};
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let body = Arc::new(std::sync::Mutex::new("one\n".to_string()));
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().expect("addr");
        let server_body = Arc::clone(&body);
        let server = std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { break };
                let mut request = [0u8; 1024];
                let _ = stream.read(&mut request);
                let text = server_body.lock().expect("body lock").clone();
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                    text.len(),
                    text
                );
                let _ = stream.write_all(response.as_bytes());
            }
        });
        let mut job = NewJob::prompt(
            crate::schedule::Schedule::interval(1).expect("interval"),
            "check the page",
        );
        job.monitor_url = Some(format!("http://{addr}/feed"));
        let created = {
            let store = CronStore::open(&home.join("cron.db")).expect("store");
            store.create_job(&job, &at(T0)).expect("job")
        };
        let allow_loopback: UrlValidator = Arc::new(|_| Ok(()));
        let first = evaluate_monitor(
            home,
            &created,
            Duration::from_secs(10),
            Some(&allow_loopback),
        )
        .await;
        match &first {
            MonitorOutcome::Changed {
                first_run, output, ..
            } => {
                assert!(*first_run);
                assert_eq!(output, "one\n");
            }
            other => panic!("first evaluation must be a baseline change: {other:?}"),
        }
        let MonitorOutcome::Changed { hash, output, .. } = first else {
            unreachable!()
        };
        persist_monitor_state(home, &created.id, &hash, &output, T0 + 60)
            .await
            .expect("persist");
        let stamped = {
            let store = CronStore::open(&home.join("cron.db")).expect("store");
            store.get_job(&created.id).expect("get").expect("row")
        };
        let again = evaluate_monitor(
            home,
            &stamped,
            Duration::from_secs(10),
            Some(&allow_loopback),
        )
        .await;
        assert_eq!(again, MonitorOutcome::Unchanged);
        *body.lock().expect("body lock") = "two\n".to_string();
        let changed = evaluate_monitor(
            home,
            &stamped,
            Duration::from_secs(10),
            Some(&allow_loopback),
        )
        .await;
        match &changed {
            MonitorOutcome::Changed {
                context_block,
                first_run,
                ..
            } => {
                assert!(!*first_run);
                assert!(context_block.contains("MONITOR CHANGE DETECTED"));
                assert!(context_block.contains("-one"));
                assert!(context_block.contains("+two"));
            }
            other => panic!("changed body must re-fire: {other:?}"),
        }
        // Default validator refuses the loopback literal before DNS.
        let refused = evaluate_monitor(home, &stamped, Duration::from_secs(10), None).await;
        match refused {
            MonitorOutcome::Failed { error } => {
                assert!(error.contains("blocked"), "{error}");
            }
            other => panic!("default validator must refuse loopback: {other:?}"),
        }
        drop(server);
    }
}
