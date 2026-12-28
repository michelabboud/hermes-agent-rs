//! Batch execution: concurrent runs, the segment planner, and the
//! commit-point spill hook. Ported from Python `agent/tool_executor.py`
//! (`execute_tool_calls_concurrent` / `execute_tool_calls_segmented`)
//! and the planner in `agent/tool_dispatch_helpers.py`
//! (`_plan_tool_batch_segments`) — the pure ordering core, without the
//! agent-loop machinery around it (authorization/start-order gates,
//! guardrails, hooks, session persistence: those stay with the agent
//! crate and the Wave 2 security crate).
//!
//! Guarantees, matching Python:
//! - Results come back in call order, whatever order calls finish in.
//! - Parallelism is capped (`max_parallel`, hard ceiling 8); a single
//!   wedged or panicking call never takes down its batch-mates —
//!   panics are contained per call and deadlines are per call
//!   (`tokio::time::timeout`, envelope on expiry).
//! - The segment planner preserves call order exactly: a later call
//!   never crosses an earlier sequential barrier, so segmented
//!   execution is observationally sequential outside parallel runs.
//!
//! Wave 2 subset deviations, deliberate:
//! - Admission is the registration `parallel_safe` flag plus the
//!   never-parallel set. Python additionally reserves paths per run
//!   (reader/writer overlap closes a run); with writers registered
//!   non-parallel-safe the flag-only plan is equivalent for the
//!   built-in tools, and path reservation arrives with toolsets.
//! - No start-order/authorization gates and no human-wait deadline
//!   exclusions: there is no approval pipeline in this crate yet
//!   (Wave 2 security crate owns it), so nothing waits on a human
//!   inside a batch.

use std::time::Duration;

use futures::StreamExt;
use hermes_contracts::{ToolCall, ToolRegistry};
use serde_json::Value;

use crate::registry::{HermesToolRegistry, canonical_name, error_envelope, panic_message};
use crate::spill::{SpillConfig, apply_spill_to_envelope};

/// Hard ceiling on concurrent tool calls (Python: ≤8 workers).
pub const MAX_PARALLEL: usize = 8;
/// Default per-call deadline for batch execution (Python
/// `timeouts.tools.concurrent_batch`, 420s).
pub const DEFAULT_PER_CALL_TIMEOUT: Duration = Duration::from_secs(420);

/// Interactive / user-facing tools that are always sequential barriers,
/// even if registered parallel-safe (Python `_NEVER_PARALLEL_TOOLS`).
pub const NEVER_PARALLEL_TOOLS: &[&str] = &[
    "clarify",
    "computer_use",
    "manage_connections",
    "manage_catalog",
    "setup_beat",
    "set_theme",
];

/// Options for the batch executors.
#[derive(Debug, Clone)]
pub struct ExecutorOptions {
    /// Requested parallelism, clamped to `1..=MAX_PARALLEL` at use.
    pub max_parallel: usize,
    /// Per-call deadline; `None` disables it.
    pub per_call_timeout: Option<Duration>,
    /// Spill configuration for this batch; `None` falls back to the
    /// registry's configuration (see `HermesToolRegistry`).
    pub spill: Option<SpillConfig>,
}

impl Default for ExecutorOptions {
    fn default() -> Self {
        Self {
            max_parallel: MAX_PARALLEL,
            per_call_timeout: Some(DEFAULT_PER_CALL_TIMEOUT),
            spill: None,
        }
    }
}

impl ExecutorOptions {
    pub fn with_max_parallel(mut self, max_parallel: usize) -> Self {
        self.max_parallel = max_parallel;
        self
    }

    pub fn with_timeout(mut self, per_call_timeout: Option<Duration>) -> Self {
        self.per_call_timeout = per_call_timeout;
        self
    }

    pub fn with_spill(mut self, spill: Option<SpillConfig>) -> Self {
        self.spill = spill;
        self
    }

    /// Effective parallelism after clamping into `1..=MAX_PARALLEL`.
    pub fn effective_max_parallel(&self) -> usize {
        self.max_parallel.clamp(1, MAX_PARALLEL)
    }
}

/// One planned run of calls: parallel-safe calls that may overlap, or
/// sequential calls that must run one at a time in order.
#[derive(Debug, Clone, PartialEq)]
pub enum Segment {
    Parallel(Vec<ToolCall>),
    Sequential(Vec<ToolCall>),
}

impl Segment {
    pub fn calls(&self) -> &[ToolCall] {
        match self {
            Segment::Parallel(calls) | Segment::Sequential(calls) => calls,
        }
    }

    pub fn into_calls(self) -> Vec<ToolCall> {
        match self {
            Segment::Parallel(calls) | Segment::Sequential(calls) => calls,
        }
    }

    pub fn is_parallel(&self) -> bool {
        matches!(self, Segment::Parallel(_))
    }
}

/// Partition `calls` into ordered parallel/sequential segments by the
/// parallel-safe predicate (Python `_plan_tool_batch_segments` core):
/// non-parallel-safe calls and never-parallel tools are barriers,
/// adjacent sequential calls merge, and a parallel run shorter than
/// two calls demotes to sequential. The predicate receives the
/// canonical (alias-resolved) tool name. Call order is preserved
/// exactly — flattening the segments yields the input order.
pub fn plan_segments<I>(calls: Vec<ToolCall>, is_parallel_safe: I) -> Vec<Segment>
where
    I: Fn(&str) -> bool,
{
    let mut segments: Vec<Segment> = Vec::new();
    let mut current: Vec<ToolCall> = Vec::new();

    fn push_sequential(segments: &mut Vec<Segment>, calls: Vec<ToolCall>) {
        if calls.is_empty() {
            return;
        }
        match segments.last_mut() {
            Some(Segment::Sequential(existing)) => existing.extend(calls),
            _ => segments.push(Segment::Sequential(calls)),
        }
    }
    fn close_parallel(segments: &mut Vec<Segment>, current: &mut Vec<ToolCall>) {
        if current.len() >= 2 {
            segments.push(Segment::Parallel(std::mem::take(current)));
        } else {
            push_sequential(segments, std::mem::take(current));
        }
    }

    for call in calls {
        let canonical = canonical_name(&call.name);
        let admitted = !NEVER_PARALLEL_TOOLS.contains(&canonical) && is_parallel_safe(canonical);
        if admitted {
            current.push(call);
        } else {
            close_parallel(&mut segments, &mut current);
            push_sequential(&mut segments, vec![call]);
        }
    }
    close_parallel(&mut segments, &mut current);
    segments
}

/// Use the same alias, object shape and schema as handler dispatch. The
/// caller retains this owned call across the wait for a human decision.
pub fn approval_call(registry: &dyn ToolRegistry, mut call: ToolCall) -> ToolCall {
    call.name = canonical_name(&call.name).to_owned();
    if !call.arguments.is_object() {
        call.arguments = serde_json::json!({});
    }
    if let Some(spec) = registry.describe(&call.name) {
        call.arguments = crate::coerce_tool_args(&spec.parameters, call.arguments);
    }
    call
}

/// Dispatch one call under panic containment and an optional per-call
/// deadline, enveloping every failure mode (Python executor workers
/// surface handler exceptions as synthesized results, never propagate).
async fn dispatch_guarded(
    registry: &dyn ToolRegistry,
    call: ToolCall,
    timeout: Option<Duration>,
) -> Value {
    use futures::FutureExt;
    let name = canonical_name(&call.name).to_string();
    let guarded = Box::pin(std::panic::AssertUnwindSafe(async move {
        registry.dispatch(call).await
    }))
    .catch_unwind();
    let outcome = match timeout {
        Some(deadline) => match tokio::time::timeout(deadline, guarded).await {
            Ok(outcome) => outcome,
            Err(_) => {
                return error_envelope(format!(
                    "Error executing tool '{name}': timed out after {:.1}s",
                    deadline.as_secs_f64()
                ));
            }
        },
        None => guarded.await,
    };
    match outcome {
        Ok(Ok(value)) => value,
        // A foreign registry impl may return Err; this crate's own
        // dispatch never does. Envelope it (as `execute_sequential`
        // has always done) rather than dropping the batch.
        Ok(Err(error)) => error_envelope(error.to_string()),
        Err(panic) => error_envelope(format!("Tool execution failed: {}", panic_message(&panic))),
    }
}

/// Commit one envelope: apply the spill budget when configured.
/// `tool_use_id` only names the spill file; ids are batch-positional
/// here because contracts `ToolCall` carries no call id.
fn commit(envelope: Value, raw_name: &str, id_suffix: usize, spill: Option<&SpillConfig>) -> Value {
    match spill {
        Some(config) => apply_spill_to_envelope(
            envelope,
            canonical_name(raw_name),
            &format!("{raw_name}-{id_suffix}"),
            config,
        ),
        None => envelope,
    }
}

/// Run `calls` strictly in order (per-call deadline + spill commit
/// applied when configured).
pub async fn run_sequential(
    registry: &dyn ToolRegistry,
    calls: Vec<ToolCall>,
    options: &ExecutorOptions,
) -> Vec<Value> {
    run_sequential_indexed(registry, calls, options, 0).await
}

async fn run_sequential_indexed(
    registry: &dyn ToolRegistry,
    calls: Vec<ToolCall>,
    options: &ExecutorOptions,
    id_base: usize,
) -> Vec<Value> {
    let mut results = Vec::with_capacity(calls.len());
    for (index, call) in calls.into_iter().enumerate() {
        let name = call.name.clone();
        let envelope = dispatch_guarded(registry, call, options.per_call_timeout).await;
        results.push(commit(
            envelope,
            &name,
            id_base + index,
            options.spill.as_ref(),
        ));
    }
    results
}

/// Run `calls` with at most `options.effective_max_parallel()`
/// in flight, preserving input order in the results.
pub async fn run_concurrent(
    registry: &dyn ToolRegistry,
    calls: Vec<ToolCall>,
    options: &ExecutorOptions,
) -> Vec<Value> {
    run_concurrent_indexed(registry, calls, options, 0).await
}

async fn run_concurrent_indexed(
    registry: &dyn ToolRegistry,
    calls: Vec<ToolCall>,
    options: &ExecutorOptions,
    id_base: usize,
) -> Vec<Value> {
    let timeout = options.per_call_timeout;
    let spill = options.spill.as_ref();
    let futures = calls.into_iter().enumerate().map(move |(index, call)| {
        let name = call.name.clone();
        async move {
            let envelope = dispatch_guarded(registry, call, timeout).await;
            commit(envelope, &name, id_base + index, spill)
        }
    });
    let mut results = Vec::new();
    let mut stream = futures::stream::iter(futures).buffered(options.effective_max_parallel());
    while let Some(envelope) = stream.next().await {
        results.push(envelope);
    }
    results
}

/// Execute `calls` concurrently against any [`ToolRegistry`]
/// (`max_parallel` clamped to ≤8; see [`run_concurrent`]).
pub async fn execute_concurrent(
    registry: &dyn ToolRegistry,
    calls: Vec<ToolCall>,
    options: ExecutorOptions,
) -> Vec<Value> {
    run_concurrent(registry, calls, &options).await
}

/// [`execute_concurrent`] with only a parallelism limit — the
/// `execute_concurrent(calls, max_parallel<=8)` shape.
pub async fn execute_concurrent_with_limit(
    registry: &dyn ToolRegistry,
    calls: Vec<ToolCall>,
    max_parallel: usize,
) -> Vec<Value> {
    let options = ExecutorOptions::default().with_max_parallel(max_parallel);
    run_concurrent(registry, calls, &options).await
}

/// Execute `calls` segment-by-segment: parallel segments overlap,
/// sequential segments run one at a time, segments run in order.
pub async fn execute_segmented(
    registry: &HermesToolRegistry,
    calls: Vec<ToolCall>,
    options: ExecutorOptions,
) -> Vec<Value> {
    registry.execute_segmented(calls, options).await
}

impl HermesToolRegistry {
    /// Plan `calls` into segments using this registry's registrations.
    pub fn plan_segments(&self, calls: Vec<ToolCall>) -> Vec<Segment> {
        plan_segments(calls, |name| self.is_parallel_safe(name))
    }

    /// Execute `calls` concurrently (≤8 in flight), results in call
    /// order, per-call deadline and panic containment applied, spill
    /// committed from `options` or this registry's spill config.
    pub async fn execute_concurrent(
        &self,
        calls: Vec<ToolCall>,
        options: ExecutorOptions,
    ) -> Vec<Value> {
        let spill = self.effective_spill(options.spill.clone());
        let options = options.with_spill(spill);
        run_concurrent(self, calls, &options).await
    }

    /// Execute `calls` by planned segments: parallel runs overlap,
    /// barriers and singletons run sequentially, order preserved.
    pub async fn execute_segmented(
        &self,
        calls: Vec<ToolCall>,
        options: ExecutorOptions,
    ) -> Vec<Value> {
        let spill = self.effective_spill(options.spill.clone());
        let options = options.with_spill(spill);
        let segments = self.plan_segments(calls);
        let mut results = Vec::new();
        let mut id_base = 0usize;
        for segment in segments {
            let parallel = segment.is_parallel();
            let count = segment.calls().len();
            let segment_calls = segment.into_calls();
            let mut part = if parallel {
                run_concurrent_indexed(self, segment_calls, &options, id_base).await
            } else {
                run_sequential_indexed(self, segment_calls, &options, id_base).await
            };
            id_base += count;
            results.append(&mut part);
        }
        results
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn call(name: &str) -> ToolCall {
        ToolCall {
            name: name.to_string(),
            arguments: json!({}),
        }
    }

    fn safe_only(names: &[&str]) -> impl Fn(&str) -> bool {
        let owned: Vec<String> = names.iter().map(|s| s.to_string()).collect();
        move |name| owned.iter().any(|n| n == name)
    }

    #[test]
    fn planner_partitions_mixed_calls() {
        let segments = plan_segments(
            vec![
                call("read_file"),
                call("search_files"),
                call("terminal"),
                call("read_file"),
                call("patch"),
                call("patch"),
            ],
            safe_only(&["read_file", "search_files"]),
        );
        assert_eq!(segments.len(), 2);
        assert!(segments[0].is_parallel());
        assert_eq!(segments[0].calls().len(), 2);
        // Lone safe call demotes to sequential and merges with neighbors.
        assert!(!segments[1].is_parallel());
        assert_eq!(
            segments[1]
                .calls()
                .iter()
                .map(|c| c.name.as_str())
                .collect::<Vec<_>>(),
            ["terminal", "read_file", "patch", "patch"]
        );
    }

    #[test]
    fn planner_never_parallel_barrier_wins() {
        // Even a predicate admitting everything cannot parallelize the
        // never-parallel set.
        let segments = plan_segments(
            vec![call("read_file"), call("clarify"), call("read_file")],
            |_| true,
        );
        assert!(segments.iter().all(|segment| !segment.is_parallel()));
        let flattened: Vec<&str> = segments
            .iter()
            .flat_map(|s| s.calls().iter().map(|c| c.name.as_str()))
            .collect();
        assert_eq!(flattened, ["read_file", "clarify", "read_file"]);
    }

    #[test]
    fn planner_empty_and_singleton() {
        assert!(plan_segments(vec![], |_| true).is_empty());
        let single = plan_segments(vec![call("read_file")], |_| true);
        assert_eq!(single.len(), 1);
        assert!(!single[0].is_parallel(), "runs shorter than two demote");
    }

    #[test]
    fn max_parallel_clamps() {
        assert_eq!(
            ExecutorOptions::default()
                .with_max_parallel(64)
                .effective_max_parallel(),
            MAX_PARALLEL
        );
        assert_eq!(
            ExecutorOptions::default()
                .with_max_parallel(0)
                .effective_max_parallel(),
            1
        );
    }
}
