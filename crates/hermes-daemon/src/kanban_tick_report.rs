//! The dispatch receipt of one board tick (K26c), in the shape of
//! upstream `DispatchResult` so the dashboard's dispatch endpoint can
//! serve it as Python does.
//!
//! Every value comes from what actually happened:
//!
//! * `spawned` holds the `[task_id, assignee, workspace]` triple of each
//!   worker the dispatcher really invoked, recorded by the driver's
//!   wrapping worker as the invocation returns. A claim whose worker
//!   never ran is never reported. `workspace` is the owned workspace
//!   the production worker resolved for the run, or `null` when the
//!   worker reported none (it refused before resolving one, or it is a
//!   test double). `assignee` is the card's assignee; `""` means the
//!   card ran unassigned as its board's owner profile.
//! * `reclaimed` / `promoted` and the outcome lists come from the
//!   kernel's own tick accounting: expired leases released, rows
//!   promoted, and the per-run receipts the kernel read back from the
//!   run rows it booked (`crashed`, `rate_limited`, `auto_blocked` for
//!   a run whose failure tripped the breaker, `timed_out`, `stale`).
//! * Python-only maintenance phases this in-process dispatcher does not
//!   run — orphan reconciliation, terminal-worker reaping, the respawn
//!   guard and memory-pressure sampling — are always empty, and
//!   `memory_pressure` is always `null`.
//!
//! A dry preview additionally carries `dry_run: true` and
//! `would_spawn: [[task_id, assignee]]`; a real tick omits both keys.

use hermes_kanban::TickResult;
use serde::Serialize;

/// Run outcome a breaker trip closes a run with (the card is blocked).
const OUTCOME_GAVE_UP: &str = "gave_up";
const OUTCOME_CRASHED: &str = "crashed";
const OUTCOME_RATE_LIMITED: &str = "rate_limited";
const OUTCOME_TIMED_OUT: &str = "timed_out";
const OUTCOME_STALE: &str = "stale";

/// `[task_id, assignee, workspace]` of one invoked worker.
pub type SpawnedWorker = (String, String, Option<String>);

/// One board tick's receipt (upstream `DispatchResult` fields).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct DispatchReport {
    /// Expired leases released back to the board.
    pub reclaimed: i64,
    /// Rows promoted to `ready` (or `review`).
    pub promoted: i64,
    /// Upstream orphan reconciliation; not run here, always empty.
    pub reconciled_orphans: Vec<String>,
    /// Upstream terminal-worker reaping; not run here, always empty.
    pub reaped_terminal_workers: Vec<String>,
    /// Workers actually invoked this tick.
    pub spawned: Vec<SpawnedWorker>,
    /// Ready cards left unclaimed for want of an assignee.
    pub skipped_unassigned: Vec<String>,
    /// Ready cards the configured default assignee was applied to.
    pub auto_assigned_default: Vec<String>,
    /// Ready cards whose assignee names no installed profile.
    pub skipped_nonspawnable: Vec<String>,
    /// `[task_id, assignee, running]` deferred by the per-profile cap.
    pub skipped_per_profile_capped: Vec<(String, String, i64)>,
    /// Cards whose run this tick was booked crashed.
    pub crashed: Vec<String>,
    /// Cards whose failed run this tick tripped the breaker.
    pub auto_blocked: Vec<String>,
    /// Cards whose run this tick was booked timed out.
    pub timed_out: Vec<String>,
    /// Cards whose run this tick was booked stale.
    pub stale: Vec<String>,
    /// Upstream respawn guard `[task_id, reason]`; not run here, always
    /// empty.
    pub respawn_guarded: Vec<(String, String)>,
    /// Cards whose run this tick was released as rate limited.
    pub rate_limited: Vec<String>,
    /// A dispatch lock was held elsewhere: nothing was read or written.
    pub skipped_locked: bool,
    /// Upstream memory-pressure level; not sampled here, always `null`.
    pub memory_pressure: Option<String>,
    /// `Some(true)` on a dry preview only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dry_run: Option<bool>,
    /// `[task_id, assignee]` a real tick would claim; dry preview only.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub would_spawn: Option<Vec<(String, String)>>,
}

impl DispatchReport {
    /// The receipt of a tick that lost a dispatch lock.
    pub fn skipped_locked(dry_run: bool) -> Self {
        Self {
            skipped_locked: true,
            ..Self::idle(dry_run)
        }
    }

    /// The receipt of a tick that found nothing to do (no database yet,
    /// or the host cap already accounted for).
    pub fn idle(dry_run: bool) -> Self {
        Self {
            dry_run: dry_run.then_some(true),
            would_spawn: dry_run.then(Vec::new),
            ..Self::default()
        }
    }

    /// The receipt of a tick the kernel ran.
    ///
    /// `spawned` are the recorded worker invocations and
    /// `auto_assigned_default` the cards the driver assigned before the
    /// tick. `preview_default` is the default assignee a real tick would
    /// apply: in a dry preview it names the would-spawn rows of cards
    /// that have no assignee yet (the kernel previews them with `""`).
    pub fn from_tick(
        tick: &TickResult,
        spawned: Vec<SpawnedWorker>,
        auto_assigned_default: Vec<String>,
        preview_default: Option<&str>,
    ) -> Self {
        let with_outcome = |wanted: &str| -> Vec<String> {
            tick.receipts
                .iter()
                .filter(|(_, _, outcome)| outcome == wanted)
                .map(|(task_id, _, _)| task_id.clone())
                .collect()
        };
        let would_spawn = tick.dry_run.then(|| {
            tick.would_spawn
                .iter()
                .map(|(task_id, assignee)| {
                    let assignee = match preview_default {
                        Some(default) if assignee.is_empty() => default.to_owned(),
                        _ => assignee.clone(),
                    };
                    (task_id.clone(), assignee)
                })
                .collect()
        });
        Self {
            reclaimed: tick.lease_expired,
            promoted: tick.promoted,
            spawned,
            skipped_unassigned: tick.skipped_unassigned.clone(),
            auto_assigned_default,
            skipped_nonspawnable: tick.skipped_nonspawnable.clone(),
            skipped_per_profile_capped: tick.skipped_per_profile_capped.clone(),
            crashed: with_outcome(OUTCOME_CRASHED),
            auto_blocked: with_outcome(OUTCOME_GAVE_UP),
            timed_out: with_outcome(OUTCOME_TIMED_OUT),
            stale: with_outcome(OUTCOME_STALE),
            rate_limited: with_outcome(OUTCOME_RATE_LIMITED),
            dry_run: tick.dry_run.then_some(true),
            would_spawn,
            ..Self::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dispatch_report_serializes_python_fields_from_kernel_receipts() {
        let tick = TickResult {
            promoted: 2,
            lease_expired: 1,
            receipts: vec![
                ("t_done".into(), 1, "completed".into()),
                ("t_crash".into(), 2, "crashed".into()),
                ("t_trip".into(), 3, "gave_up".into()),
                ("t_rate".into(), 4, "rate_limited".into()),
            ],
            skipped_per_profile_capped: vec![("t_cap".into(), "w".into(), 2)],
            ..TickResult::default()
        };
        let report = DispatchReport::from_tick(
            &tick,
            vec![("t_done".into(), "w".into(), Some("/ws/t_done".into()))],
            vec!["t_auto".into()],
            None,
        );
        let json = serde_json::to_value(&report).unwrap();
        let keys: Vec<&str> = json
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        let mut expected = vec![
            "reclaimed",
            "promoted",
            "reconciled_orphans",
            "reaped_terminal_workers",
            "spawned",
            "skipped_unassigned",
            "auto_assigned_default",
            "skipped_nonspawnable",
            "skipped_per_profile_capped",
            "crashed",
            "auto_blocked",
            "timed_out",
            "stale",
            "respawn_guarded",
            "rate_limited",
            "skipped_locked",
            "memory_pressure",
        ];
        expected.sort_unstable();
        let mut keys = keys;
        keys.sort_unstable();
        assert_eq!(keys, expected, "a real tick carries no preview keys");
        assert_eq!(json["reclaimed"], 1);
        assert_eq!(json["promoted"], 2);
        assert_eq!(
            json["spawned"],
            serde_json::json!([["t_done", "w", "/ws/t_done"]])
        );
        assert_eq!(json["crashed"], serde_json::json!(["t_crash"]));
        assert_eq!(json["auto_blocked"], serde_json::json!(["t_trip"]));
        assert_eq!(json["rate_limited"], serde_json::json!(["t_rate"]));
        assert_eq!(
            json["skipped_per_profile_capped"],
            serde_json::json!([["t_cap", "w", 2]])
        );
        assert_eq!(json["memory_pressure"], serde_json::Value::Null);
        assert_eq!(json["skipped_locked"], false);
    }

    #[test]
    fn dry_preview_names_default_routed_rows_and_never_spawns() {
        let tick = TickResult {
            dry_run: true,
            would_spawn: vec![
                ("t_loose".into(), String::new()),
                ("t_a".into(), "a".into()),
            ],
            ..TickResult::default()
        };
        let report = DispatchReport::from_tick(&tick, Vec::new(), Vec::new(), Some("worker"));
        let json = serde_json::to_value(&report).unwrap();
        assert_eq!(json["dry_run"], true);
        assert_eq!(
            json["would_spawn"],
            serde_json::json!([["t_loose", "worker"], ["t_a", "a"]])
        );
        assert_eq!(json["spawned"], serde_json::json!([]));
        let locked = serde_json::to_value(DispatchReport::skipped_locked(false)).unwrap();
        assert_eq!(locked["skipped_locked"], true);
        assert!(locked.get("dry_run").is_none());
    }
}
