//! Kanban worker process inspection: [`inspect_worker`] answers the
//! dashboard's `GET /api/plugins/kanban/runs/{run_id}/inspect` (the
//! upstream Python plugin's `inspect_run_endpoint`, which used psutil).
//!
//! **Identity before any read.** A recorded `worker_pid` names the
//! run's worker only while the process holding that PID carries the
//! start-time fingerprint the worker stamped at entry
//! (`worker_started_at`, sampled through
//! [`crate::pid_lock::process_start_time`]). The fingerprint is sampled
//! again before and after the metric reads, and both samples must equal
//! the recorded one: a PID recycled before or during the read is
//! reported as `process not found`, and nothing read from it is
//! returned. A run with no recorded fingerprint, or a platform without
//! one, is `worker identity unavailable` and no process file is opened —
//! the place where upstream fell back when psutil was absent.
//!
//! **What is read (Linux only).** `/proc/<pid>/stat`, `/proc/<pid>/status`
//! and the entry count of `/proc/<pid>/fd` for the run's own recorded
//! numeric PID, plus the host boot time from `/proc/stat`. Never the
//! command line or the environment: `cmdline` is always `[]`, so process
//! arguments (which can carry credentials) are never echoed. CPU percent
//! needs two samples over an interval; a single sample reports `null`.
//! A metric that cannot be read or parsed is `null`, never a stand-in.
//!
//! The stat line is parsed after its **last** `)`, the rule
//! `pid_lock::proc_state_is_dead` and `pid_lock::process_start_time`
//! use: the comm field can itself contain spaces and parentheses.

use hermes_kanban::TaskRun;
use serde_json::{Value, json};

/// Reason for a run whose row is already closed.
const REASON_ENDED: &str = "run already ended";
/// Reason for an open run that never recorded a worker PID.
const REASON_NO_PID: &str = "no worker_pid recorded";
/// Reason when the recorded worker process is gone, or its PID now
/// names a different process.
const REASON_NOT_FOUND: &str = "process not found";
/// Reason when the worker cannot be told apart from a recycled PID:
/// no recorded fingerprint, or no fingerprint support on this platform.
const REASON_IDENTITY_UNAVAILABLE: &str = "worker identity unavailable";
/// `error` value when the OS refused a metric read.
const ERROR_ACCESS_DENIED: &str = "access denied";

/// Metrics of one verified worker process. Every field is optional:
/// an unreadable or unparseable metric is reported as `null`.
#[derive(Debug, Clone, Default, PartialEq)]
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) struct ProcessSample {
    /// psutil-style status name (`running`, `sleeping`, ...).
    pub status: Option<String>,
    pub num_threads: Option<i64>,
    pub memory_rss_bytes: Option<u64>,
    pub memory_vms_bytes: Option<u64>,
    pub num_fds: Option<u64>,
    /// Process start as Unix seconds (psutil `create_time`).
    pub create_time: Option<f64>,
}

/// Why a metric sample could not be taken at all.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) enum SampleError {
    /// The process exited (or became a zombie) during the read.
    Gone,
    /// The OS refused a read of the process's files.
    AccessDenied,
    /// This platform has no process metric backend.
    #[cfg_attr(target_os = "linux", allow(dead_code))]
    Unsupported,
}

/// The process reads inspection performs, behind a seam so tests can
/// script them and never probe a real, arbitrary PID.
pub(crate) trait ProcessProbe {
    /// Whether this platform yields a start-time fingerprint at all.
    fn fingerprint_supported(&self) -> bool;
    /// Current start-time fingerprint of `pid`, or `None` when no
    /// process holds it (or it cannot be read).
    fn start_time(&self, pid: u32) -> Option<u64>;
    /// One metric sample of `pid`.
    fn sample(&self, pid: u32) -> Result<ProcessSample, SampleError>;
}

/// Production probe: the shared PID-guard fingerprint and the Linux
/// `/proc` readers.
struct LiveProbe;

impl ProcessProbe for LiveProbe {
    fn fingerprint_supported(&self) -> bool {
        cfg!(target_os = "linux")
    }

    fn start_time(&self, pid: u32) -> Option<u64> {
        crate::pid_lock::process_start_time(pid)
    }

    fn sample(&self, pid: u32) -> Result<ProcessSample, SampleError> {
        #[cfg(target_os = "linux")]
        {
            linux::sample(pid)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = pid;
            Err(SampleError::Unsupported)
        }
    }
}

/// Inspect the worker recorded on `run` (blocking: reads `/proc`).
///
/// Always a 200 body: `{run_id, alive:false, reason, pid?}` when the
/// worker cannot be verified live, the metric object when it can, and
/// `{run_id, alive:true, pid, error:"access denied"}` when the OS
/// refused the metric reads of a verified worker.
pub fn inspect_worker(run: &TaskRun) -> Value {
    inspect_with(run, &LiveProbe)
}

/// [`inspect_worker`] against an explicit probe.
pub(crate) fn inspect_with(run: &TaskRun, probe: &dyn ProcessProbe) -> Value {
    let run_id = run.id;
    if run.ended_at.is_some() {
        return json!({ "run_id": run_id, "alive": false, "reason": REASON_ENDED });
    }
    // Upstream treats a falsy PID (absent or 0) as unrecorded.
    let pid = match run.worker_pid {
        None | Some(0) => {
            return json!({ "run_id": run_id, "alive": false, "reason": REASON_NO_PID });
        }
        Some(pid) => pid,
    };
    let dead =
        |reason: &str| json!({ "run_id": run_id, "alive": false, "pid": pid, "reason": reason });

    // A negative stored fingerprint cannot match any process.
    let Some(recorded) = run
        .worker_started_at
        .and_then(|started| u64::try_from(started).ok())
    else {
        return dead(REASON_IDENTITY_UNAVAILABLE);
    };
    if !probe.fingerprint_supported() {
        return dead(REASON_IDENTITY_UNAVAILABLE);
    }
    // A stored PID outside the OS range names no process; never probed.
    let Ok(os_pid) = u32::try_from(pid) else {
        return dead(REASON_NOT_FOUND);
    };

    if probe.start_time(os_pid) != Some(recorded) {
        return dead(REASON_NOT_FOUND);
    }
    let sample = match probe.sample(os_pid) {
        Ok(sample) => Ok(sample),
        Err(SampleError::Gone) => return dead(REASON_NOT_FOUND),
        Err(SampleError::Unsupported) => return dead(REASON_IDENTITY_UNAVAILABLE),
        Err(SampleError::AccessDenied) => Err(()),
    };
    // The second sample proves the reads above came from the worker,
    // not from a process that took its PID meanwhile.
    if probe.start_time(os_pid) != Some(recorded) {
        return dead(REASON_NOT_FOUND);
    }
    match sample {
        Err(()) => json!({
            "run_id": run_id,
            "alive": true,
            "pid": pid,
            "error": ERROR_ACCESS_DENIED,
        }),
        Ok(sample) => json!({
            "run_id": run_id,
            "alive": true,
            "pid": pid,
            "cpu_percent": Value::Null,
            "memory_rss_bytes": sample.memory_rss_bytes,
            "memory_vms_bytes": sample.memory_vms_bytes,
            "num_threads": sample.num_threads,
            "num_fds": sample.num_fds,
            "status": sample.status,
            "create_time": sample.create_time,
            "cmdline": [],
        }),
    }
}

/// The `/proc/<pid>/stat` fields inspection uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
struct StatFields {
    /// Field 3: the one-letter process state.
    state: char,
    /// Field 20.
    num_threads: Option<i64>,
    /// Field 22: start time in clock ticks since boot.
    start_ticks: Option<u64>,
}

/// Index, among the fields after the comm, of field 20 (num_threads):
/// that list starts at field 3.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
const STAT_NUM_THREADS_INDEX: usize = 17;
/// Index, among the fields after the comm, of field 22 (starttime).
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
const STAT_START_TICKS_INDEX: usize = 19;

/// Parse a stat line after its last `)`. `None` when there is no
/// parenthesis or no state field; later fields are individually
/// optional.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse_stat(stat: &str) -> Option<StatFields> {
    let close = stat.rfind(')')?;
    let fields: Vec<&str> = stat[close + 1..].split_whitespace().collect();
    let state = fields.first()?.chars().next()?;
    Some(StatFields {
        state,
        num_threads: fields
            .get(STAT_NUM_THREADS_INDEX)
            .and_then(|v| v.parse().ok()),
        start_ticks: fields
            .get(STAT_START_TICKS_INDEX)
            .and_then(|v| v.parse().ok()),
    })
}

/// True for the Zombie and Dead states (`pid_lock`'s dead set): the
/// process has finished even though its PID still resolves.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn state_is_dead(state: char) -> bool {
    matches!(state, 'Z' | 'X' | 'x')
}

/// psutil's Linux status name for a stat state letter.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn status_name(state: char) -> Option<&'static str> {
    Some(match state {
        'R' => "running",
        'S' => "sleeping",
        'D' => "disk-sleep",
        'T' => "stopped",
        't' => "tracing-stop",
        'Z' => "zombie",
        'X' | 'x' => "dead",
        'K' => "wake-kill",
        'W' => "waking",
        'I' => "idle",
        'P' => "parked",
        _ => return None,
    })
}

/// Bytes of a `<key>  <n> kB` line of `/proc/<pid>/status`, or `None`
/// when the line is absent (kernel threads have no `Vm*` lines) or
/// malformed.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn status_kib_bytes(status: &str, key: &str) -> Option<u64> {
    let line = status.lines().find(|line| line.starts_with(key))?;
    let kib: u64 = line[key.len()..].split_whitespace().next()?.parse().ok()?;
    kib.checked_mul(1024)
}

/// Linux `/proc` readers. Every path is built from the fixed numeric
/// PID the caller verified; nothing else is read except the host boot
/// time.
#[cfg(target_os = "linux")]
mod linux {
    use std::io::{Error, ErrorKind};

    use super::{
        ProcessSample, SampleError, parse_stat, state_is_dead, status_kib_bytes, status_name,
    };

    /// Host-wide boot time file (`btime` line).
    const PROC_STAT: &str = "/proc/stat";

    /// Classify a read error: gone and refused abort the sample, any
    /// other failure only blanks the metrics that file carries.
    fn classify(pid: u32, what: &str, error: &Error) -> Result<(), SampleError> {
        if error.kind() == ErrorKind::NotFound || error.raw_os_error() == Some(libc::ESRCH) {
            return Err(SampleError::Gone);
        }
        if error.kind() == ErrorKind::PermissionDenied {
            return Err(SampleError::AccessDenied);
        }
        eprintln!(
            "hermes-agent dashboard: kanban worker inspect: reading {what} of pid {pid} \
             failed: {error}; reporting its metrics as null"
        );
        Ok(())
    }

    /// One file under `/proc/<pid>/`.
    fn read(pid: u32, name: &str) -> Result<Option<String>, SampleError> {
        match std::fs::read_to_string(format!("/proc/{pid}/{name}")) {
            Ok(text) => Ok(Some(text)),
            Err(error) => classify(pid, name, &error).map(|()| None),
        }
    }

    /// Entry count of `/proc/<pid>/fd`.
    fn count_fds(pid: u32) -> Result<Option<u64>, SampleError> {
        let entries = match std::fs::read_dir(format!("/proc/{pid}/fd")) {
            Ok(entries) => entries,
            Err(error) => return classify(pid, "fd", &error).map(|()| None),
        };
        let mut count = 0_u64;
        for entry in entries {
            if let Err(error) = entry {
                classify(pid, "fd", &error)?;
                return Ok(None);
            }
            count += 1;
        }
        Ok(Some(count))
    }

    /// Host boot time in Unix seconds, from `/proc/stat`.
    fn boot_time() -> Option<u64> {
        let text = match std::fs::read_to_string(PROC_STAT) {
            Ok(text) => text,
            Err(error) => {
                eprintln!(
                    "hermes-agent dashboard: kanban worker inspect: reading {PROC_STAT} \
                     failed: {error}; create_time is null"
                );
                return None;
            }
        };
        text.lines()
            .find_map(|line| line.strip_prefix("btime "))
            .and_then(|value| value.trim().parse().ok())
    }

    /// Kernel clock ticks per second (the unit of stat field 22).
    fn clock_ticks_per_second() -> Option<u64> {
        // SAFETY: sysconf has no preconditions; it reads a constant.
        let ticks = unsafe { libc::sysconf(libc::_SC_CLK_TCK) };
        u64::try_from(ticks).ok().filter(|&ticks| ticks > 0)
    }

    pub(super) fn sample(pid: u32) -> Result<ProcessSample, SampleError> {
        let stat = read(pid, "stat")?;
        let status = read(pid, "status")?;
        let num_fds = count_fds(pid)?;

        let parsed = stat.as_deref().and_then(parse_stat);
        if parsed.is_some_and(|fields| state_is_dead(fields.state)) {
            return Err(SampleError::Gone);
        }
        let create_time = parsed
            .and_then(|fields| fields.start_ticks)
            .zip(clock_ticks_per_second())
            .zip(boot_time())
            .map(|((ticks, hz), boot)| boot as f64 + ticks as f64 / hz as f64);
        Ok(ProcessSample {
            status: parsed
                .and_then(|fields| status_name(fields.state))
                .map(str::to_owned),
            num_threads: parsed.and_then(|fields| fields.num_threads),
            memory_rss_bytes: status
                .as_deref()
                .and_then(|text| status_kib_bytes(text, "VmRSS:")),
            memory_vms_bytes: status
                .as_deref()
                .and_then(|text| status_kib_bytes(text, "VmSize:")),
            num_fds,
            create_time,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hermes_kanban::TaskRun;
    use serde_json::json;
    use std::cell::RefCell;
    use std::collections::VecDeque;

    /// Scripted probe: answers start-time samples from a queue and
    /// records every PID it was asked about, so a test can prove the
    /// metric reads never touched a reused PID.
    struct FakeProbe {
        supported: bool,
        starts: RefCell<VecDeque<Option<u64>>>,
        sample: Result<ProcessSample, SampleError>,
        start_calls: RefCell<Vec<u32>>,
        sample_calls: RefCell<Vec<u32>>,
    }

    impl FakeProbe {
        fn new(starts: &[Option<u64>], sample: Result<ProcessSample, SampleError>) -> Self {
            Self {
                supported: true,
                starts: RefCell::new(starts.iter().copied().collect()),
                sample,
                start_calls: RefCell::new(Vec::new()),
                sample_calls: RefCell::new(Vec::new()),
            }
        }
    }

    impl ProcessProbe for FakeProbe {
        fn fingerprint_supported(&self) -> bool {
            self.supported
        }
        fn start_time(&self, pid: u32) -> Option<u64> {
            self.start_calls.borrow_mut().push(pid);
            self.starts
                .borrow_mut()
                .pop_front()
                .expect("unexpected extra start-time sample")
        }
        fn sample(&self, pid: u32) -> Result<ProcessSample, SampleError> {
            self.sample_calls.borrow_mut().push(pid);
            self.sample.clone()
        }
    }

    fn full_sample() -> ProcessSample {
        ProcessSample {
            status: Some("sleeping".to_owned()),
            num_threads: Some(7),
            memory_rss_bytes: Some(4096 * 1024),
            memory_vms_bytes: Some(8192 * 1024),
            num_fds: Some(12),
            create_time: Some(1_700_000_123.5),
        }
    }

    fn run(pid: Option<i64>, started: Option<i64>, ended: Option<i64>) -> TaskRun {
        TaskRun {
            id: 41,
            task_id: "t_abc".to_owned(),
            profile: Some("builder".to_owned()),
            step_key: None,
            status: if ended.is_some() {
                "completed"
            } else {
                "running"
            }
            .to_owned(),
            claim_lock: Some("lock".to_owned()),
            claim_expires: Some(2_000),
            worker_pid: pid,
            worker_started_at: started,
            max_runtime_seconds: None,
            last_heartbeat_at: None,
            started_at: 1_000,
            ended_at: ended,
            outcome: None,
            summary: None,
            metadata: None,
            error: None,
        }
    }

    #[test]
    fn inspection_never_reads_reused_pid() {
        // Fingerprint mismatch: the PID now names another process.
        // Only the identity sample ran; no metric read touched it.
        let probe = FakeProbe::new(&[Some(999)], Ok(full_sample()));
        let body = inspect_with(&run(Some(4242), Some(100), None), &probe);
        assert_eq!(
            body,
            json!({"run_id": 41, "alive": false, "pid": 4242, "reason": "process not found"})
        );
        assert_eq!(*probe.start_calls.borrow(), vec![4242]);
        assert!(probe.sample_calls.borrow().is_empty());

        // Matching first sample, reused by the second: the metrics read
        // in between are discarded, never reported.
        let probe = FakeProbe::new(&[Some(100), Some(555)], Ok(full_sample()));
        let body = inspect_with(&run(Some(4242), Some(100), None), &probe);
        assert_eq!(
            body,
            json!({"run_id": 41, "alive": false, "pid": 4242, "reason": "process not found"})
        );

        // Process gone before the first sample.
        let probe = FakeProbe::new(&[None], Ok(full_sample()));
        let body = inspect_with(&run(Some(4242), Some(100), None), &probe);
        assert_eq!(
            body,
            json!({"run_id": 41, "alive": false, "pid": 4242, "reason": "process not found"})
        );
        assert!(probe.sample_calls.borrow().is_empty());

        // Ended run: no probe at all, no pid echoed.
        let probe = FakeProbe::new(&[], Ok(full_sample()));
        let body = inspect_with(&run(Some(4242), Some(100), Some(1_500)), &probe);
        assert_eq!(
            body,
            json!({"run_id": 41, "alive": false, "reason": "run already ended"})
        );
        assert!(probe.start_calls.borrow().is_empty());

        // Missing PID (absent or zero): no probe, no pid echoed.
        for pid in [None, Some(0)] {
            let probe = FakeProbe::new(&[], Ok(full_sample()));
            let body = inspect_with(&run(pid, Some(100), None), &probe);
            assert_eq!(
                body,
                json!({"run_id": 41, "alive": false, "reason": "no worker_pid recorded"})
            );
            assert!(probe.start_calls.borrow().is_empty());
        }

        // No recorded fingerprint, an invalid one, or a platform without
        // fingerprint support: identity unavailable, nothing probed.
        for started in [None, Some(-5)] {
            let probe = FakeProbe::new(&[], Ok(full_sample()));
            let body = inspect_with(&run(Some(4242), started, None), &probe);
            assert_eq!(
                body,
                json!({"run_id": 41, "alive": false, "pid": 4242,
                       "reason": "worker identity unavailable"})
            );
            assert!(probe.start_calls.borrow().is_empty());
        }
        let mut probe = FakeProbe::new(&[], Ok(full_sample()));
        probe.supported = false;
        let body = inspect_with(&run(Some(4242), Some(100), None), &probe);
        assert_eq!(body["reason"], "worker identity unavailable");
        assert_eq!(body["alive"], false);
        assert!(probe.start_calls.borrow().is_empty());

        // A PID no process can hold is never probed.
        for pid in [-7, i64::from(u32::MAX) + 1] {
            let probe = FakeProbe::new(&[], Ok(full_sample()));
            let body = inspect_with(&run(Some(pid), Some(100), None), &probe);
            assert_eq!(
                body,
                json!({"run_id": 41, "alive": false, "pid": pid, "reason": "process not found"})
            );
            assert!(probe.start_calls.borrow().is_empty());
        }

        // The process vanished during the metric reads.
        let probe = FakeProbe::new(&[Some(100)], Err(SampleError::Gone));
        let body = inspect_with(&run(Some(4242), Some(100), None), &probe);
        assert_eq!(
            body,
            json!({"run_id": 41, "alive": false, "pid": 4242, "reason": "process not found"})
        );
    }

    #[test]
    fn verified_worker_reports_metrics_without_cmdline() {
        let probe = FakeProbe::new(&[Some(100), Some(100)], Ok(full_sample()));
        let body = inspect_with(&run(Some(4242), Some(100), None), &probe);
        assert_eq!(
            body,
            json!({
                "run_id": 41,
                "alive": true,
                "pid": 4242,
                "cpu_percent": null,
                "memory_rss_bytes": 4096 * 1024,
                "memory_vms_bytes": 8192 * 1024,
                "num_threads": 7,
                "num_fds": 12,
                "status": "sleeping",
                "create_time": 1_700_000_123.5,
                "cmdline": [],
            })
        );
        assert_eq!(*probe.sample_calls.borrow(), vec![4242]);

        // Unavailable individual metrics are null, never invented.
        let probe = FakeProbe::new(&[Some(100), Some(100)], Ok(ProcessSample::default()));
        let body = inspect_with(&run(Some(4242), Some(100), None), &probe);
        assert_eq!(body["alive"], true);
        for key in [
            "cpu_percent",
            "memory_rss_bytes",
            "memory_vms_bytes",
            "num_threads",
            "num_fds",
            "status",
            "create_time",
        ] {
            assert_eq!(body[key], Value::Null, "{key}");
        }
        assert_eq!(body["cmdline"], json!([]));

        // Permission denied on a metric read: the upstream shape.
        let probe = FakeProbe::new(&[Some(100), Some(100)], Err(SampleError::AccessDenied));
        let body = inspect_with(&run(Some(4242), Some(100), None), &probe);
        assert_eq!(
            body,
            json!({"run_id": 41, "alive": true, "pid": 4242, "error": "access denied"})
        );
    }

    #[test]
    fn stat_parser_uses_last_parenthesis() {
        // A comm with spaces and parentheses must not shift the fields.
        let mut fields = vec!["S"; 1];
        fields.extend(std::iter::repeat_n("0", 16));
        fields.push("9"); // field 20: num_threads
        fields.push("0"); // field 21: itrealvalue
        fields.push("777"); // field 22: starttime
        let stat = format!("4242 (we ird) (x) {}", fields.join(" "));
        let parsed = parse_stat(&stat).expect("parsed");
        assert_eq!(parsed.state, 'S');
        assert_eq!(parsed.num_threads, Some(9));
        assert_eq!(parsed.start_ticks, Some(777));
        assert!(parse_stat("4242 no paren").is_none());
        assert!(parse_stat("4242 (x)").is_none());

        assert_eq!(status_name('R'), Some("running"));
        assert_eq!(status_name('D'), Some("disk-sleep"));
        assert_eq!(status_name('t'), Some("tracing-stop"));
        assert_eq!(status_name('?'), None);
        assert!(state_is_dead('Z') && state_is_dead('X') && state_is_dead('x'));
        assert!(!state_is_dead('S'));
    }

    #[test]
    fn status_parser_reads_kib_lines() {
        let status = "Name:\tw\nVmSize:\t  2048 kB\nVmRSS:\t   512 kB\nThreads:\t3\n";
        assert_eq!(status_kib_bytes(status, "VmRSS:"), Some(512 * 1024));
        assert_eq!(status_kib_bytes(status, "VmSize:"), Some(2048 * 1024));
        // Kernel threads carry no Vm lines: unavailable, not zero.
        assert_eq!(status_kib_bytes("Name:\tkworker\n", "VmRSS:"), None);
        assert_eq!(status_kib_bytes("VmRSS:\tlots kB\n", "VmRSS:"), None);
    }

    /// Real readers, pointed only at this test process's own PID.
    #[cfg(target_os = "linux")]
    #[test]
    fn live_probe_reads_own_process() {
        let pid = std::process::id();
        let started = crate::pid_lock::process_start_time(pid).expect("own fingerprint");
        let mut own = run(Some(i64::from(pid)), i64::try_from(started).ok(), None);
        own.id = 7;
        let body = inspect_worker(&own);
        assert_eq!(body["alive"], true, "{body}");
        assert_eq!(body["pid"], i64::from(pid));
        assert!(
            body["memory_rss_bytes"].as_u64().is_some_and(|v| v > 0),
            "{body}"
        );
        assert!(
            body["num_threads"].as_i64().is_some_and(|v| v >= 1),
            "{body}"
        );
        assert!(body["num_fds"].as_u64().is_some_and(|v| v >= 1), "{body}");
        assert!(
            body["create_time"].as_f64().is_some_and(|v| v > 0.0),
            "{body}"
        );
        // `/proc/<pid>/stat` reports the thread-group leader's state,
        // which the test harness may hold running or sleeping.
        assert!(
            matches!(body["status"].as_str(), Some("running" | "sleeping")),
            "{body}"
        );
        assert_eq!(body["cmdline"], json!([]));
        assert_eq!(body["cpu_percent"], Value::Null);

        // The same PID under a wrong fingerprint is not this process.
        own.worker_started_at = i64::try_from(started + 1).ok();
        let body = inspect_worker(&own);
        assert_eq!(body["alive"], false);
        assert_eq!(body["reason"], "process not found");
    }
}
