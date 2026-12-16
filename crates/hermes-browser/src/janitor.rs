//! Janitor: bookkeeping and reaping for children this process spawned.
//!
//! The registry holds owned [`ChildHandle`]s keyed by pid. Reaping
//! only ever signals handles in the registry — there is intentionally
//! no by-name / by-pattern kill anywhere in this crate: a pid is
//! signalled only while its handle is unreaped, when the pid cannot
//! have been recycled to a foreign process. Pid 0 and pid 1 are
//! refused at registration, mirroring the Python launcher's
//! identity-checked stop (which also refuses pid 1).
//!
//! Escalation is SIGTERM → grace → SIGKILL → reap, shared with the
//! supervisor via [`crate::supervisor::terminate_and_reap`].
//!
//! Honest seam: this janitor reaps *in-process* owned children. The
//! Python launcher additionally records launches on disk so a later
//! Hermes process can reap the Chromium of a crashed owner; that
//! cross-process record/reap protocol is not ported here (see crate
//! docs).

use std::collections::HashMap;
use std::time::{Duration, Instant};

use crate::error::{ReapOutcome, SupervisorError};
use crate::supervisor::{ChildHandle, terminate_and_reap};

struct Tracked {
    handle: Box<dyn ChildHandle>,
    planted_at: Instant,
    label: String,
}

/// Summary of one janitor sweep. Pids appear in `exited` when already
/// dead, `terminated` after SIGTERM, `killed` after SIGKILL.
#[derive(Debug, Default, PartialEq)]
pub struct ReapReport {
    pub exited: Vec<(u32, i32)>,
    pub terminated: Vec<u32>,
    pub killed: Vec<u32>,
}

impl ReapReport {
    pub fn is_empty(&self) -> bool {
        self.exited.is_empty() && self.terminated.is_empty() && self.killed.is_empty()
    }
    pub fn total(&self) -> usize {
        self.exited.len() + self.terminated.len() + self.killed.len()
    }
}

/// Registry of owned children awaiting reap.
#[derive(Default)]
pub struct Janitor {
    tracked: HashMap<u32, Tracked>,
}

impl Janitor {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register an owned child. Refuses pid 0/1 and duplicate pids.
    pub fn track(
        &mut self,
        handle: Box<dyn ChildHandle>,
        label: impl Into<String>,
    ) -> Result<u32, SupervisorError> {
        let pid = handle.pid();
        if pid <= 1 {
            return Err(SupervisorError::RefusedPid(pid));
        }
        if self.tracked.contains_key(&pid) {
            return Err(SupervisorError::InvalidSpec(format!(
                "pid {pid} is already tracked"
            )));
        }
        self.tracked.insert(
            pid,
            Tracked {
                handle,
                planted_at: Instant::now(),
                label: label.into(),
            },
        );
        Ok(pid)
    }

    pub fn len(&self) -> usize {
        self.tracked.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tracked.is_empty()
    }

    /// Tracked pids (unordered).
    pub fn pids(&self) -> Vec<u32> {
        self.tracked.keys().copied().collect()
    }

    pub fn label(&self, pid: u32) -> Option<&str> {
        self.tracked.get(&pid).map(|t| t.label.as_str())
    }

    /// Remove and reap every child that has already exited. Running
    /// children stay tracked.
    pub fn reap_exited(&mut self) -> Result<Vec<(u32, i32)>, SupervisorError> {
        let mut done: Vec<(u32, i32)> = Vec::new();
        let pids: Vec<u32> = self.tracked.keys().copied().collect();
        for pid in pids {
            let Some(entry) = self.tracked.get_mut(&pid) else {
                continue;
            };
            if let Some(code) = entry.handle.try_wait()? {
                let _ = entry.handle.wait();
                done.push((pid, code));
            }
        }
        for (pid, _) in &done {
            self.tracked.remove(pid);
        }
        Ok(done)
    }

    /// Reap children tracked longer than `max_age` (exited ones are
    /// collected regardless of age), escalating SIGTERM → `grace`
    /// → SIGKILL for the live ones.
    pub fn reap_idle(
        &mut self,
        max_age: Duration,
        grace: Duration,
    ) -> Result<ReapReport, SupervisorError> {
        let mut report = ReapReport::default();
        let now = Instant::now();
        let pids: Vec<u32> = self.tracked.keys().copied().collect();
        for pid in pids {
            let Some(entry) = self.tracked.get_mut(&pid) else {
                continue;
            };
            if let Some(code) = entry.handle.try_wait()? {
                let _ = entry.handle.wait();
                report.exited.push((pid, code));
                continue;
            }
            if now.duration_since(entry.planted_at) < max_age {
                continue;
            }
            match terminate_and_reap(entry.handle.as_mut(), grace)? {
                ReapOutcome::AlreadyExited(code) => report.exited.push((pid, code)),
                ReapOutcome::Terminated => report.terminated.push(pid),
                ReapOutcome::Killed => report.killed.push(pid),
            }
        }
        let gone: Vec<u32> = report
            .exited
            .iter()
            .map(|(p, _)| *p)
            .chain(report.terminated.iter().copied())
            .chain(report.killed.iter().copied())
            .collect();
        for pid in gone {
            self.tracked.remove(&pid);
        }
        Ok(report)
    }

    /// Terminate every tracked child (SIGTERM → grace → SIGKILL) and
    /// empty the registry.
    pub fn shutdown_all(&mut self, grace: Duration) -> Result<ReapReport, SupervisorError> {
        let mut report = ReapReport::default();
        let pids: Vec<u32> = self.tracked.keys().copied().collect();
        for pid in pids {
            let Some(mut entry) = self.tracked.remove(&pid) else {
                continue;
            };
            match terminate_and_reap(entry.handle.as_mut(), grace)? {
                ReapOutcome::AlreadyExited(code) => report.exited.push((pid, code)),
                ReapOutcome::Terminated => report.terminated.push(pid),
                ReapOutcome::Killed => report.killed.push(pid),
            }
        }
        Ok(report)
    }
}

impl Drop for Janitor {
    fn drop(&mut self) {
        // Last-resort: never leak tracked children silently. Bounded
        // grace, errors swallowed (drop must not panic).
        let _ = self.shutdown_all(Duration::from_millis(500));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::supervisor::test_support::*;
    #[cfg(unix)]
    use crate::supervisor::{LaunchSpec, Launcher, StdLauncher};
    use std::sync::Arc;

    fn record() -> Arc<std::sync::Mutex<SpawnRecord>> {
        Arc::new(std::sync::Mutex::new(SpawnRecord::default()))
    }

    #[test]
    fn refuses_pid_zero_and_one_and_duplicates() {
        let mut j = Janitor::new();
        for pid in [0u32, 1u32] {
            let handle = FakeChildHandle::new(pid, None, true, record());
            assert!(
                matches!(j.track(Box::new(handle), "bad"), Err(SupervisorError::RefusedPid(p)) if p == pid),
                "pid {pid} must be refused"
            );
        }
        let h1 = FakeChildHandle::new(4242, None, true, record());
        assert_eq!(j.track(Box::new(h1), "a").unwrap(), 4242);
        let h2 = FakeChildHandle::new(4242, None, true, record());
        assert!(j.track(Box::new(h2), "b").is_err());
        assert_eq!(j.len(), 1);
        assert_eq!(j.label(4242), Some("a"));
    }

    #[test]
    fn reap_exited_collects_only_finished_children() {
        let mut j = Janitor::new();
        j.track(
            Box::new(FakeChildHandle::new(5001, Some(0), true, record())),
            "done",
        )
        .unwrap();
        j.track(
            Box::new(FakeChildHandle::new(5002, None, true, record())),
            "running",
        )
        .unwrap();
        let done = j.reap_exited().unwrap();
        assert_eq!(done, vec![(5001, 0)]);
        assert_eq!(j.pids(), vec![5002]);
        // Idle reap with generous max_age leaves the runner alone.
        let report = j
            .reap_idle(Duration::from_secs(60), Duration::from_millis(50))
            .unwrap();
        assert!(report.is_empty());
        assert_eq!(j.len(), 1);
    }

    #[test]
    fn reap_idle_reaps_old_children_with_escalation() {
        let mut j = Janitor::new();
        // SIGTERM-responsive old child, SIGTERM-ignoring old child.
        j.track(
            Box::new(FakeChildHandle::new(6001, None, true, record())),
            "polite",
        )
        .unwrap();
        j.track(
            Box::new(FakeChildHandle::new(6002, None, false, record())),
            "stubborn",
        )
        .unwrap();
        let report = j
            .reap_idle(Duration::ZERO, Duration::from_millis(80))
            .unwrap();
        assert_eq!(report.terminated, vec![6001]);
        assert_eq!(report.killed, vec![6002]);
        assert!(report.exited.is_empty());
        assert!(j.is_empty());
    }

    #[test]
    fn shutdown_all_empties_registry() {
        let mut j = Janitor::new();
        j.track(
            Box::new(FakeChildHandle::new(7001, Some(2), true, record())),
            "done",
        )
        .unwrap();
        j.track(
            Box::new(FakeChildHandle::new(7002, None, true, record())),
            "running",
        )
        .unwrap();
        let report = j.shutdown_all(Duration::from_millis(80)).unwrap();
        assert_eq!(report.exited, vec![(7001, 2)]);
        assert_eq!(report.terminated, vec![7002]);
        assert_eq!(report.total(), 2);
        assert!(j.is_empty());
    }

    #[cfg(unix)]
    fn spawn_real(argv: &[&str]) -> Box<dyn ChildHandle> {
        let tmp = tempfile::tempdir().unwrap();
        let spec = LaunchSpec::new(argv[0], tmp.path()).unwrap();
        let argv: Vec<String> = argv.iter().map(|s| (*s).to_owned()).collect();
        let handle = StdLauncher.spawn(&spec, &argv).unwrap();
        // tmp drops here; the child holds its stderr fd open and
        // sleep/true need nothing from the directory.
        handle
    }

    #[cfg(unix)]
    #[test]
    fn real_sleep_child_is_terminated_by_janitor() {
        let mut j = Janitor::new();
        let pid = j.track(spawn_real(&["sleep", "30"]), "sleeper").unwrap();
        std::thread::sleep(Duration::from_millis(60));
        let report = j.reap_idle(Duration::ZERO, Duration::from_secs(2)).unwrap();
        assert_eq!(report.terminated, vec![pid]);
        assert!(j.is_empty());
        // The pid is really gone (not just forgotten).
        let rc = unsafe { libc::kill(pid as libc::pid_t, 0) };
        assert_eq!(rc, -1, "reaped pid must no longer exist");
    }

    #[cfg(unix)]
    #[test]
    fn real_short_lived_child_is_collected_as_exited() {
        let mut j = Janitor::new();
        j.track(spawn_real(&["true"]), "true").unwrap();
        std::thread::sleep(Duration::from_millis(100));
        let report = j.shutdown_all(Duration::from_millis(100)).unwrap();
        assert_eq!(report.exited.len(), 1);
        assert_eq!(report.exited[0].1, 0);
        assert!(j.is_empty());
    }
}
