//! Extractive 3-layer context compressor (Wave 2 subset), ported from
//! Python `agent/context_compressor.py` + `agent/context_engine.py`.
//!
//! Layers, in order (Python `compress()` phases 1-4 with the summary LLM
//! replaced by deterministic extraction — no LLM call in Wave 2):
//!
//! 1. **Prune tool-result bulk**: dedupe identical tool results, then
//!    demote old tool results (over [`PRUNE_MIN_CHARS`], before the
//!    protected tail) to one-line stubs. Tool-call arguments on
//!    assistant rows are never rewritten.
//! 2. **Elide the middle**: keep the protected head (system prompt plus
//!    `protect_first_n`, decaying after the first compression as in
//!    Python) and a token-budgeted tail; replace the middle with one
//!    extractive summary record carrying the elision marker and the
//!    region's real user messages verbatim (Python fallback-summary
//!    shape, bounded).
//! 3. **Hard truncate** (last resort): if still at/over threshold,
//!    repeatedly elide the largest remaining non-system content until
//!    under threshold or nothing reducible remains.
//!
//! Pressure comes from the rough estimator in `crate::estimator`
//! (`chars / 4`, or real BPE under the `tiktoken` feature). Threshold
//! math ports Python `_compute_threshold_tokens` /
//! `_effective_threshold_percent` / lean tail budget constants.

use std::collections::{HashMap, HashSet};

use hermes_contracts::MessageRecord;

use crate::estimator::estimate_messages_tokens_rough;
use crate::marker::{elide, elide_middle, elision_marker};

/// Minimum tool-result chars worth pruning (Python `_PRUNE_MIN_CHARS`).
pub const PRUNE_MIN_CHARS: usize = 200;
/// Minimum context length (Python `MINIMUM_CONTEXT_LENGTH`).
pub const MINIMUM_CONTEXT_LENGTH: usize = 64_000;
/// Trigger ratio cap when the 64K floor binds (Python
/// `_MIN_CTX_TRIGGER_RATIO`).
pub const MIN_CTX_TRIGGER_RATIO: f64 = 0.85;
/// Windows below this get the raise-only threshold floor (Python
/// `_SMALL_CTX_WINDOW_LIMIT`).
pub const SMALL_CTX_WINDOW_LIMIT: usize = 512_000;
/// Raise-only floor percent for small windows (Python
/// `_SMALL_CTX_THRESHOLD_PERCENT`).
pub const SMALL_CTX_THRESHOLD_PERCENT: f64 = 0.75;
/// Bounded recent-message floor cap (Python `_MAX_TAIL_MESSAGE_FLOOR`).
pub const MAX_TAIL_MESSAGE_FLOOR: usize = 8;
/// Lean tail floor tokens (Python `LEAN_TAIL_FLOOR_TOKENS`).
pub const LEAN_TAIL_FLOOR_TOKENS: usize = 10_000;
/// Lean tail cap tokens (Python `LEAN_TAIL_CAP_TOKENS`).
pub const LEAN_TAIL_CAP_TOKENS: usize = 25_000;
/// Summary-alone floor for lean budget math (Python `_MIN_SUMMARY_TOKENS`).
pub const MIN_SUMMARY_TOKENS: usize = 2_000;
/// Lean tail never claims more than this share of the trigger (Python
/// `TAIL_MAX_THRESHOLD_FRACTION`).
pub const TAIL_MAX_THRESHOLD_FRACTION: f64 = 0.50;
/// Hard share of the window the verbatim tail may occupy (Python
/// `TAIL_MAX_CONTEXT_FRACTION`).
pub const TAIL_MAX_CONTEXT_FRACTION: f64 = 0.20;
/// Fallback summary total cap chars (Python `_FALLBACK_SUMMARY_MAX_CHARS`).
pub const FALLBACK_SUMMARY_MAX_CHARS: usize = 8_000;
/// Per-user-message verbatim cap in the lean section (Python
/// `_LEAN_USER_MESSAGE_MAX_CHARS`).
pub const LEAN_USER_MESSAGE_MAX_CHARS: usize = 4_000;
/// Verbatim user-section budget chars (Python
/// `_LEAN_USER_MESSAGES_BUDGET_CHARS`).
pub const LEAN_USER_MESSAGES_BUDGET_CHARS: usize = 24_000;
/// Heading for the verbatim user section (Python
/// `_LEAN_USER_MESSAGES_HEADING`).
pub const LEAN_USER_MESSAGES_HEADING: &str = "## User Messages (verbatim, newest first)";
/// Duplicate tool-output placeholder (Python `_dedupe_tool_results`).
pub const DUPLICATE_TOOL_OUTPUT: &str =
    "[Duplicate tool output — same content as a more recent call]";
/// Prune placeholder already-stubbed content carries (Python
/// `_PRUNED_TOOL_PLACEHOLDER` shape used by prune passes).
pub const PRUNED_TOOL_PLACEHOLDER_PREFIX: &str = "[Duplicate tool output";

/// Tail sizing mode (Python `tail_mode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TailMode {
    /// Small clamped recency window; summary carries continuity.
    Lean,
    /// `threshold_tokens * summary_target_ratio` tail.
    Legacy,
}

/// Compressor configuration (Python `ContextCompressor.__init__` subset).
#[derive(Debug, Clone, PartialEq)]
pub struct CompressorConfig {
    /// Model context window in tokens; must be > 0.
    pub context_length: usize,
    /// Raw trigger percent before the small-context floor (default 0.50).
    pub threshold_percent: f64,
    /// Non-system head messages protected verbatim (default 3; decays to
    /// 0 after the first successful compression, as in Python).
    pub protect_first_n: usize,
    /// Tail message-count floor source (default 20).
    pub protect_last_n: usize,
    /// Legacy tail share of the trigger, clamped to [0.10, 0.80]
    /// (default 0.20).
    pub summary_target_ratio: f64,
    /// Minimum tool-result chars worth pruning (default 200).
    pub min_prune_chars: usize,
    /// Output-token reservation carved out of the window; 0 = none.
    pub max_tokens: usize,
    /// Tail sizing mode (default [`TailMode::Lean`]).
    pub tail_mode: TailMode,
    /// Pin the first user turn forever (delegated-child briefs, Python
    /// `pin_task_turn`); effective protect-first becomes 1.
    pub pin_task_turn: bool,
}

impl Default for CompressorConfig {
    fn default() -> Self {
        Self {
            context_length: 128_000,
            threshold_percent: 0.50,
            protect_first_n: 3,
            protect_last_n: 20,
            summary_target_ratio: 0.20,
            min_prune_chars: PRUNE_MIN_CHARS,
            max_tokens: 0,
            tail_mode: TailMode::Lean,
            pin_task_turn: false,
        }
    }
}

/// Configuration validation failures.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompressorConfigError {
    /// `context_length` must be > 0.
    ZeroContextLength,
    /// `threshold_percent` must be finite and in (0, 1].
    InvalidThresholdPercent,
}

impl std::fmt::Display for CompressorConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CompressorConfigError::ZeroContextLength => {
                write!(f, "context_length must be greater than zero")
            }
            CompressorConfigError::InvalidThresholdPercent => {
                write!(f, "threshold_percent must be finite and in (0, 1]")
            }
        }
    }
}

impl std::error::Error for CompressorConfigError {}

/// Raise-only small-context floor (Python `_effective_threshold_percent`).
pub fn effective_threshold_percent(context_length: usize, threshold_percent: f64) -> f64 {
    if context_length > 0 && context_length < SMALL_CTX_WINDOW_LIMIT {
        threshold_percent.max(SMALL_CTX_THRESHOLD_PERCENT)
    } else {
        threshold_percent
    }
}

/// Usable input budget: window minus output reservation, or the whole
/// window when the reservation leaves nothing (Python
/// `_effective_input_window`).
pub fn effective_input_window(context_length: usize, max_tokens: usize) -> usize {
    let effective = context_length.saturating_sub(max_tokens);
    if effective > 0 {
        effective
    } else {
        context_length
    }
}

/// Compaction trigger tokens (Python `_compute_threshold_tokens`):
/// `(context - max_tokens) * percent`, floored at
/// [`MINIMUM_CONTEXT_LENGTH`], capped at 85% of the budget when the floor
/// binds, and at 85% when the result would reach the whole window.
pub fn compute_threshold_tokens(
    context_length: usize,
    threshold_percent: f64,
    max_tokens: usize,
) -> usize {
    let effective_window = effective_input_window(context_length, max_tokens);
    let pct_value = (effective_window as f64 * threshold_percent) as usize;
    let mut floored = pct_value.max(MINIMUM_CONTEXT_LENGTH);
    let trigger_cap = (effective_window as f64 * MIN_CTX_TRIGGER_RATIO) as usize;
    if effective_window > 0 && floored > pct_value && floored > trigger_cap {
        floored = pct_value.max(trigger_cap);
    }
    if effective_window > 0 && floored >= effective_window {
        return trigger_cap.min(effective_window - 1).max(1);
    }
    floored
}

/// Lean-mode tail budget (Python `lean_tail_budget`).
pub fn lean_tail_budget(context_length: usize, threshold_tokens: usize) -> usize {
    let mut floor = LEAN_TAIL_FLOOR_TOKENS;
    let mut window_term = LEAN_TAIL_CAP_TOKENS.min((context_length as f64 * 0.025) as usize);
    if threshold_tokens > 0 {
        let share = (threshold_tokens as f64 * TAIL_MAX_THRESHOLD_FRACTION) as usize;
        floor = floor.min(share);
        if threshold_tokens > MIN_SUMMARY_TOKENS {
            window_term = window_term.min(share);
        }
    }
    floor.max(window_term)
}

/// Which compression layer finished the job (the last layer that ran).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompressionLayer {
    /// Nothing ran (already under threshold, or nothing compressible).
    None,
    /// Layer 1 only: tool-result bulk pruned.
    PruneToolResults,
    /// Layer 2: middle elided into an extractive summary (layer 1 ran
    /// first inside the same pass).
    ElideMiddle,
    /// Layer 3: hard truncation was needed after layers 1-2.
    HardTruncate,
}

/// Pressure level for a token estimate against this compressor's
/// thresholds; layers trigger in this order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PressureLevel {
    /// Under the prune trigger: leave the transcript alone.
    BelowThreshold,
    /// At/over the prune trigger but under the compression threshold:
    /// layer 1 (tool-result prune) is warranted.
    PruneOnly,
    /// At/over the compression threshold: run the full ladder
    /// (prune, then elide, then hard-truncate as needed).
    Compress,
}

/// Outcome counters for one [`ContextCompressor::compress`] pass.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompressionReport {
    /// Last layer that ran.
    pub layer: CompressionLayer,
    /// Tool-result rows demoted/deduped in layer 1.
    pub pruned_tool_results: usize,
    /// Messages replaced by the extractive summary in layer 2.
    pub elided_messages: usize,
    /// Distinct messages hard-truncated in layer 3.
    pub truncated_messages: usize,
    /// Rough estimate before the pass.
    pub tokens_before: usize,
    /// Rough estimate after the pass.
    pub tokens_after: usize,
}

impl CompressionReport {
    fn unchanged(tokens: usize) -> Self {
        Self {
            layer: CompressionLayer::None,
            pruned_tool_results: 0,
            elided_messages: 0,
            truncated_messages: 0,
            tokens_before: tokens,
            tokens_after: tokens,
        }
    }
}

/// Stateful extractive compressor (Python `ContextCompressor` +
/// `ContextEngine` token-state subset). One instance per agent/session;
/// `compression_count` drives the Python head-protection decay.
#[derive(Debug, Clone)]
pub struct ContextCompressor {
    config: CompressorConfig,
    /// Effective (floored) threshold percent.
    threshold_percent: f64,
    /// Trigger tokens derived from the config.
    threshold_tokens: usize,
    /// Last provider-reported prompt tokens (0 = no usage yet).
    pub last_prompt_tokens: usize,
    /// Last provider-reported completion tokens.
    pub last_completion_tokens: usize,
    /// Successful compression passes this session.
    pub compression_count: usize,
}

impl ContextCompressor {
    /// Build from a validated config.
    pub fn new(config: CompressorConfig) -> Result<Self, CompressorConfigError> {
        if config.context_length == 0 {
            return Err(CompressorConfigError::ZeroContextLength);
        }
        if !config.threshold_percent.is_finite()
            || config.threshold_percent <= 0.0
            || config.threshold_percent > 1.0
        {
            return Err(CompressorConfigError::InvalidThresholdPercent);
        }
        let threshold_percent =
            effective_threshold_percent(config.context_length, config.threshold_percent);
        let threshold_tokens =
            compute_threshold_tokens(config.context_length, threshold_percent, config.max_tokens);
        Ok(Self {
            config,
            threshold_percent,
            threshold_tokens,
            last_prompt_tokens: 0,
            last_completion_tokens: 0,
            compression_count: 0,
        })
    }

    /// Build with default config for a context window.
    pub fn for_context_length(context_length: usize) -> Result<Self, CompressorConfigError> {
        Self::new(CompressorConfig {
            context_length,
            ..CompressorConfig::default()
        })
    }

    /// Config in force.
    pub fn config(&self) -> &CompressorConfig {
        &self.config
    }

    /// Effective (floored) threshold percent.
    pub fn threshold_percent(&self) -> f64 {
        self.threshold_percent
    }

    /// Compression trigger in tokens.
    pub fn threshold_tokens(&self) -> usize {
        self.threshold_tokens
    }

    /// Tail token budget for layer 2 (Python `tail_token_budget` subset).
    pub fn tail_token_budget(&self) -> usize {
        let budget = match self.config.tail_mode {
            TailMode::Lean => lean_tail_budget(self.config.context_length, self.threshold_tokens),
            TailMode::Legacy => {
                let ratio = self.config.summary_target_ratio.clamp(0.10, 0.80);
                (self.threshold_tokens as f64 * ratio) as usize
            }
        };
        let capped = if self.config.context_length > 0 {
            budget.min((self.config.context_length as f64 * TAIL_MAX_CONTEXT_FRACTION) as usize)
        } else {
            budget
        };
        capped.max(1)
    }

    /// Record provider usage after an LLM call (Python
    /// `update_from_response` subset).
    pub fn update_from_response(&mut self, prompt_tokens: usize, completion_tokens: usize) {
        self.last_prompt_tokens = prompt_tokens;
        self.last_completion_tokens = completion_tokens;
    }

    /// Reset per-session state (Python `on_session_reset`): token
    /// tracking zeroes (0 = "no real usage yet", never the -1
    /// just-compacted sentinel) and the compression count clears.
    pub fn on_session_reset(&mut self) {
        self.last_prompt_tokens = 0;
        self.last_completion_tokens = 0;
        self.compression_count = 0;
    }

    /// True when compression should fire: the given (or last reported)
    /// prompt tokens reach [`threshold_tokens`](Self::threshold_tokens).
    /// No cooldown/anti-thrash state exists in the Wave 2 subset.
    pub fn should_compress(&self, prompt_tokens: Option<usize>) -> bool {
        let tokens = prompt_tokens.unwrap_or(self.last_prompt_tokens);
        self.threshold_tokens > 0 && tokens >= self.threshold_tokens
    }

    /// [`should_compress`](Self::should_compress) with a reason; the
    /// subset never blocks, so the reason is always `None`.
    pub fn should_compress_info(&self, prompt_tokens: Option<usize>) -> (bool, Option<String>) {
        (self.should_compress(prompt_tokens), None)
    }

    /// Pressure level for an estimated token count. The prune trigger is
    /// half the compression threshold (Wave 2 subset stand-in for
    /// Python's separately configured `proactive_prune_tokens`, which
    /// stays with the caller/agent layer).
    pub fn pressure_level(&self, estimated_tokens: usize) -> PressureLevel {
        if estimated_tokens >= self.threshold_tokens && self.threshold_tokens > 0 {
            PressureLevel::Compress
        } else if estimated_tokens >= self.threshold_tokens / 2 && self.threshold_tokens > 0 {
            PressureLevel::PruneOnly
        } else {
            PressureLevel::BelowThreshold
        }
    }

    /// Pressure level from the rough estimate of `messages`.
    pub fn pressure_for_messages(&self, messages: &[MessageRecord]) -> PressureLevel {
        self.pressure_level(estimate_messages_tokens_rough(messages))
    }

    /// Effective head protection (Python `_effective_protect_first_n`):
    /// pinned briefs protect 1; after the first compression the extra
    /// head protection decays to 0.
    pub fn effective_protect_first_n(&self) -> usize {
        if self.config.pin_task_turn {
            return 1;
        }
        if self.compression_count >= 1 {
            return 0;
        }
        self.config.protect_first_n
    }

    fn protect_head_size(&self, messages: &[MessageRecord]) -> usize {
        let system = usize::from(messages.first().is_some_and(|m| m.role == "system"));
        system + self.effective_protect_first_n()
    }
}

impl ContextCompressor {
    /// Layer 1 only, no LLM (Python `prune_tool_results_only` subset):
    /// dedupe + demote tool results before the protected tail. Returns
    /// the pruned copy and how many rows changed. `current_tokens` is
    /// accepted for signature parity and currently unused beyond the
    /// caller's own gating.
    pub fn prune_tool_results_only(
        &self,
        messages: &[MessageRecord],
        _current_tokens: Option<usize>,
    ) -> (Vec<MessageRecord>, usize) {
        let mut working = messages.to_vec();
        let boundary = self.prune_boundary(&working);
        let pruned = prune_tool_bulk(&mut working, boundary, self.config.min_prune_chars);
        (working, pruned)
    }

    /// True when a non-empty compressible middle exists (Python
    /// `has_content_to_compress` subset).
    pub fn has_content_to_compress(&self, messages: &[MessageRecord]) -> bool {
        let (start, end) = self.compress_window(messages);
        start < end
    }

    /// Compress `messages` through the 3-layer ladder. Below threshold
    /// (and not `force`) the input is returned unchanged. `force`
    /// bypasses the threshold gate for layers 1-2. The input slice is
    /// never mutated; the returned vec is the compressed transcript.
    pub fn compress(
        &mut self,
        messages: &[MessageRecord],
        current_tokens: Option<usize>,
        force: bool,
    ) -> (Vec<MessageRecord>, CompressionReport) {
        let tokens_before = estimate_messages_tokens_rough(messages);
        let gate_tokens = match current_tokens.filter(|t| *t > 0) {
            Some(t) => t,
            None if self.last_prompt_tokens > 0 => self.last_prompt_tokens,
            None => tokens_before,
        };
        if !force && gate_tokens < self.threshold_tokens {
            return (
                messages.to_vec(),
                CompressionReport::unchanged(tokens_before),
            );
        }

        let mut working = messages.to_vec();
        let mut report = CompressionReport {
            layer: CompressionLayer::None,
            pruned_tool_results: 0,
            elided_messages: 0,
            truncated_messages: 0,
            tokens_before,
            tokens_after: tokens_before,
        };

        // Layer 1: drop tool-result bulk.
        let boundary = self.prune_boundary(&working);
        report.pruned_tool_results =
            prune_tool_bulk(&mut working, boundary, self.config.min_prune_chars);
        if report.pruned_tool_results > 0 {
            report.layer = CompressionLayer::PruneToolResults;
        }
        let mut tokens_now = estimate_messages_tokens_rough(&working);
        // Python `compress()` proceeds to the window plan on the pruned
        // copy whenever it is invoked (the threshold gate is the
        // caller's `should_compress`); an empty window returns the
        // pruned transcript. Layer 3 below re-checks the estimate.

        // Layer 2: elide the middle (extractive, no LLM).
        let (start, end) = self.compress_window(&working);
        if start < end {
            let head_last_role = working[..start].last().map(|m| m.role.as_str());
            let summary = extractive_summary(&working[start..end], head_last_role);
            let mut next: Vec<MessageRecord> =
                Vec::with_capacity(working.len() - (end - start) + 1);
            next.extend_from_slice(&working[..start]);
            next.push(summary);
            next.extend_from_slice(&working[end..]);
            report.elided_messages = end - start;
            report.layer = CompressionLayer::ElideMiddle;
            working = next;
            tokens_now = estimate_messages_tokens_rough(&working);
        }

        // Layer 3: hard truncate as last resort.
        if tokens_now >= self.threshold_tokens {
            let truncated = hard_truncate(
                &mut working,
                self.threshold_tokens,
                self.config.min_prune_chars,
            );
            if truncated > 0 {
                report.truncated_messages = truncated;
                report.layer = CompressionLayer::HardTruncate;
                tokens_now = estimate_messages_tokens_rough(&working);
            }
        }

        report.tokens_after = tokens_now;
        if report.layer != CompressionLayer::None {
            self.compression_count += 1;
        }
        (working, report)
    }

    /// First index of the protected tail for layer 1 (Python
    /// `_prune_boundary` subset: token-budget walk beats the count
    /// floor, count floor still applies).
    fn prune_boundary(&self, messages: &[MessageRecord]) -> usize {
        let n = messages.len();
        let min_protect = self
            .config
            .protect_last_n
            .min(n)
            .min(MAX_TAIL_MESSAGE_FLOOR);
        let walk = walk_tail_start(messages, 0, self.tail_token_budget(), min_protect);
        walk.min(n.saturating_sub(min_protect))
    }

    /// Compressible window `[start, end)` for layer 2 (Python
    /// `_compress_window` subset: head-aligned start, token-budget tail
    /// cut with last-user anchoring and tool-group alignment).
    fn compress_window(&self, messages: &[MessageRecord]) -> (usize, usize) {
        let start = align_boundary_forward(messages, self.protect_head_size(messages));
        let mut end = find_tail_cut(self, messages, start);
        // Keep the latest real user turn in the tail when the cut would
        // elide past it (Python last-user anchor, subset).
        if let Some(last_user) = last_user_index(messages, start)
            && end > last_user
        {
            end = align_boundary_backward(messages, last_user);
            end = align_boundary_forward(messages, end.max(start));
            if end <= start {
                end = start;
            }
        }
        (start, end)
    }
}

/// Walk backward from the end accumulating rough tokens until
/// `token_budget`, keeping at least `min_tail` messages; returns the
/// tail start index. Tool groups are not split by the caller alignment.
fn walk_tail_start(
    messages: &[MessageRecord],
    head_end: usize,
    token_budget: usize,
    min_tail: usize,
) -> usize {
    let n = messages.len();
    let mut cut = n;
    let mut accumulated = 0usize;
    let mut count = 0usize;
    let mut i = n;
    while i > head_end {
        i -= 1;
        let msg_tokens = estimate_messages_tokens_rough(&messages[i..=i]);
        if count >= min_tail && accumulated + msg_tokens > token_budget {
            cut = i + 1;
            break;
        }
        accumulated += msg_tokens;
        count += 1;
        cut = i;
    }
    if cut > n {
        cut = n;
    }
    cut
}

/// Tail cut for layer 2 (Python `_find_tail_cut_by_tokens` subset):
/// token-budget walk with a bounded count floor, at least one message
/// left compressible, tool-group aligned.
fn find_tail_cut(
    compressor: &ContextCompressor,
    messages: &[MessageRecord],
    head_end: usize,
) -> usize {
    let n = messages.len();
    if n <= head_end {
        return n;
    }
    let available_tail = n - head_end;
    let min_tail_floor = MAX_TAIL_MESSAGE_FLOOR
        .min(compressor.config.protect_last_n)
        .max(3);
    // Keep at least 2 messages summarizable when the tail allows it.
    let compressible_cap = available_tail.saturating_sub(2).max(3);
    let min_tail = if available_tail > 1 {
        min_tail_floor.min(compressible_cap).min(available_tail)
    } else {
        0
    };
    let mut cut = walk_tail_start(messages, head_end, compressor.tail_token_budget(), min_tail);
    cut = align_boundary_backward(messages, cut);
    if cut <= head_end {
        // Force progress: at least one non-head message in the window.
        cut = (n - min_tail).max(head_end + 1).min(n);
        cut = align_boundary_backward(messages, cut);
        if cut <= head_end {
            cut = (head_end + 1).min(n);
        }
    }
    cut.min(n)
}

/// Push a start boundary forward past orphan tool results (Python
/// `_align_boundary_forward`).
fn align_boundary_forward(messages: &[MessageRecord], mut idx: usize) -> usize {
    while idx < messages.len() && messages[idx].role == "tool" {
        idx += 1;
    }
    idx
}

/// Pull an end boundary back so a tool group is not split (Python
/// `_align_boundary_backward`): if the nearest preceding non-tool row
/// is an assistant carrying tool calls, the boundary moves before it.
fn align_boundary_backward(messages: &[MessageRecord], idx: usize) -> usize {
    if idx == 0 || idx >= messages.len() {
        return idx;
    }
    let check = (0..idx).rev().find(|&i| messages[i].role != "tool");
    if let Some(i) = check
        && messages[i].role == "assistant"
        && messages[i]
            .tool_calls
            .as_ref()
            .and_then(serde_json::Value::as_array)
            .is_some_and(|calls| !calls.is_empty())
    {
        return i;
    }
    idx
}

/// Latest index at/after `head_end` with role `user` and non-empty text.
fn last_user_index(messages: &[MessageRecord], head_end: usize) -> Option<usize> {
    (head_end..messages.len()).rev().find(|&i| {
        messages[i].role == "user"
            && messages[i]
                .content
                .as_deref()
                .is_some_and(|c| !c.trim().is_empty())
    })
}

/// Map `tool_call_id -> (tool_name, skill name if skill_view)` from
/// assistant rows (Python `_tool_calls_by_id` +
/// `skill_view_names_by_call_id` subset).
fn tool_calls_by_id(messages: &[MessageRecord]) -> HashMap<String, (String, Option<String>)> {
    let mut out: HashMap<String, (String, Option<String>)> = HashMap::new();
    for msg in messages {
        if msg.role != "assistant" {
            continue;
        }
        let Some(calls) = &msg.tool_calls else {
            continue;
        };
        let Some(calls) = calls.as_array() else {
            continue;
        };
        for call in calls {
            let id = call
                .get("id")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_owned();
            let function = call
                .get("function")
                .filter(|value| value.is_object())
                .unwrap_or(call);
            let name = function
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("unknown")
                .to_owned();
            let skill = if name == "skill_view" {
                function.get("arguments").and_then(|args| match args {
                    serde_json::Value::String(args) => {
                        serde_json::from_str::<serde_json::Value>(args)
                            .ok()
                            .and_then(|value| value["name"].as_str().map(str::to_owned))
                    }
                    value => value["name"].as_str().map(str::to_owned),
                })
            } else {
                None
            };
            out.insert(id, (name, skill));
        }
    }
    out
}

/// True when `content` is already a prune summary stub (Python
/// `_is_summary_stub` subset): bracketed one-liner with a char count,
/// duplicate placeholder, or screenshot-removed note.
fn is_summary_stub(content: &str) -> bool {
    if content.starts_with(PRUNED_TOOL_PLACEHOLDER_PREFIX)
        || content.starts_with("[Duplicate tool output")
        || content.starts_with("[screenshot removed")
    {
        return true;
    }
    content.starts_with('[') && content.contains(" chars)") && content.chars().count() < 400
}

/// Skill-pruned marker for a demoted `skill_view` body (Python
/// `_skill_pruned_marker`).
fn skill_pruned_marker(skill_name: &str) -> String {
    format!(
        "[SKILL_PRUNED: content lost in compression; reload with skill_view(name='{skill_name}')]"
    )
}

/// One-line stub for a demoted tool result (Python
/// `_summarize_tool_result` generic fallback subset, with the
/// `skill_view` ghost-defense marker).
fn summarize_tool_result(tool_name: &str, skill: Option<&str>, content: &str) -> String {
    let content_len = content.chars().count();
    let mut stub = format!(
        "[{tool_name}] ({} chars result)",
        crate::marker::group_thousands(content_len)
    );
    if tool_name == "skill_view" {
        let failed = content.starts_with("[skill_view]") && content.contains(" FAILED");
        if let Some(skill) = skill
            && !skill.is_empty()
            && !failed
        {
            stub.push(' ');
            stub.push_str(&skill_pruned_marker(skill));
        }
    }
    stub
}

/// Layer 1 prune (Python `_prune_old_tool_results` subset): pass 1
/// dedupes identical tool results keeping the newest copy; pass 2
/// demotes tool results before `prune_boundary` whose content exceeds
/// `min_prune_chars` and is not already a stub. Assistant tool-call
/// arguments are never rewritten. Returns rows changed.
fn prune_tool_bulk(
    messages: &mut [MessageRecord],
    prune_boundary: usize,
    min_prune_chars: usize,
) -> usize {
    let mut pruned = 0usize;
    // Pass 1: dedupe (newest copy wins), over the whole transcript.
    let mut seen: HashSet<String> = HashSet::new();
    for i in (0..messages.len()).rev() {
        if messages[i].role != "tool" {
            continue;
        }
        let Some(content) = messages[i].content.clone() else {
            continue;
        };
        if content.chars().count() <= min_prune_chars {
            continue;
        }
        if !seen.insert(content) {
            messages[i].content = Some(DUPLICATE_TOOL_OUTPUT.to_owned());
            pruned += 1;
        }
    }
    // Pass 2: demote old tool results before the boundary.
    let calls = tool_calls_by_id(messages);
    let boundary = prune_boundary.min(messages.len());
    for msg in &mut messages[..boundary] {
        if msg.role != "tool" {
            continue;
        }
        let Some(content) = msg.content.clone() else {
            continue;
        };
        let content_len = content.chars().count();
        if content_len <= min_prune_chars || is_summary_stub(&content) {
            continue;
        }
        let (tool_name, skill) = msg
            .tool_call_id
            .as_deref()
            .and_then(|id| calls.get(id))
            .cloned()
            .unwrap_or_else(|| ("unknown".to_owned(), None));
        msg.content = Some(summarize_tool_result(
            &tool_name,
            skill.as_deref(),
            &content,
        ));
        pruned += 1;
    }
    pruned
}

/// Verbatim user-message section for the extractive summary (Python
/// `_build_verbatim_user_section` subset): real user rows newest-first
/// under a char budget, each capped with an elision marker.
fn verbatim_user_section(messages: &[MessageRecord]) -> String {
    let mut collected: Vec<String> = Vec::new();
    let mut used = 0usize;
    for msg in messages.iter().rev() {
        if msg.role != "user" {
            continue;
        }
        let Some(content) = &msg.content else {
            continue;
        };
        let text = content.trim();
        if text.is_empty() || text.contains("HERMES-CONTEXT-COMPRESSION") {
            continue;
        }
        let remaining = LEAN_USER_MESSAGES_BUDGET_CHARS.saturating_sub(used);
        if remaining == 0 {
            break;
        }
        let capped = elide(text, LEAN_USER_MESSAGE_MAX_CHARS.min(remaining));
        used += capped.chars().count();
        collected.push(format!("> {}", capped.replace('\n', "\n> ")));
    }
    if collected.is_empty() {
        return String::new();
    }
    format!(
        "\n\n{LEAN_USER_MESSAGES_HEADING}\n{}\n(Every real user message from the compacted region, quoted verbatim. These are the user's actual words and override any paraphrase of them above.)",
        collected.join("\n\n")
    )
}

/// Build the single extractive summary record replacing `middle`
/// (Wave 2 stand-in for the Python summary LLM + fallback): elision
/// marker with accurate counts, then the verbatim user section,
/// bounded by [`FALLBACK_SUMMARY_MAX_CHARS`].
fn extractive_summary(middle: &[MessageRecord], head_last_role: Option<&str>) -> MessageRecord {
    let total_chars: usize = middle
        .iter()
        .map(|m| m.content.as_deref().map_or(0, |c| c.chars().count()))
        .sum();
    let omitted_chars = total_chars;
    let mut content = format!(
        "[Context compressed: elided {} messages by extractive summarization.]\n{}",
        middle.len(),
        elision_marker(omitted_chars, total_chars)
    );
    content.push_str(&verbatim_user_section(middle));
    if content.chars().count() > FALLBACK_SUMMARY_MAX_CHARS {
        content = elide_middle(&content, 6_000, 2_000);
    }
    let timestamp = middle
        .iter()
        .map(|m| m.timestamp)
        .filter(|t| *t > 0.0)
        .fold(0.0f64, f64::max);
    // Alternate against the head's last role so the summary never
    // stacks two same-role rows (Python `_summary_placement` subset).
    let role = if head_last_role == Some("user") {
        "assistant"
    } else {
        "user"
    };
    MessageRecord {
        role: role.into(),
        content: Some(content),
        tool_name: None,
        tool_calls: None,
        tool_call_id: None,
        timestamp,
        message_uid: None,
    }
}

/// Layer 3 hard truncation: repeatedly elide the largest non-system
/// content until the rough estimate is under `threshold_tokens` or
/// nothing remains reducible. System rows are never truncated; head
/// user/assistant rows are reachable here only as a last resort (they
/// survived layers 1-2). Returns the number of distinct messages
/// truncated.
fn hard_truncate(
    messages: &mut [MessageRecord],
    threshold_tokens: usize,
    min_chars: usize,
) -> usize {
    let mut truncated: HashSet<usize> = HashSet::new();
    loop {
        if estimate_messages_tokens_rough(messages) < threshold_tokens {
            break;
        }
        let mut largest: Option<(usize, usize)> = None;
        for (i, msg) in messages.iter().enumerate() {
            if msg.role == "system" {
                continue;
            }
            let Some(content) = &msg.content else {
                continue;
            };
            let len = content.chars().count();
            if len <= min_chars {
                continue;
            }
            if largest.is_none_or(|(_, best)| len > best) {
                largest = Some((i, len));
            }
        }
        let Some((idx, len)) = largest else { break };
        let target = (len / 2).max(min_chars).min(len - 1);
        let content = messages[idx].content.clone().unwrap_or_default();
        messages[idx].content = Some(elide(&content, target));
        truncated.insert(idx);
    }
    truncated.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::estimator::estimate_messages_tokens_rough;
    use serde_json::json;

    fn msg(role: &str, content: &str) -> MessageRecord {
        MessageRecord {
            role: role.into(),
            content: Some(content.into()),
            tool_name: None,
            tool_calls: None,
            tool_call_id: None,
            timestamp: 0.0,
            message_uid: None,
        }
    }

    fn tool_result(content: String, call_id: &str) -> MessageRecord {
        let mut m = msg("tool", &content);
        m.tool_call_id = Some(call_id.into());
        m
    }

    fn assistant_call(call_id: &str, tool: &str, args: &str) -> MessageRecord {
        let mut m = msg("assistant", "");
        m.tool_calls = Some(json!([{
            "id": call_id,
            "type": "function",
            "function": {"name": tool, "arguments": args}
        }]));
        m
    }

    /// Small-window config for tests: 8k window -> threshold floored at
    /// 75% => 6000, but the 64k minimum-context floor caps at 85% =>
    /// max(6000, 6800) = 6800. Use explicit small numbers via a 100k
    /// window instead: threshold = max(75k, 64k) = 75k too large for
    /// fixtures. So tests use threshold_percent with a 8_000 window and
    /// read the derived threshold from the compressor.
    fn small_compressor() -> ContextCompressor {
        ContextCompressor::for_context_length(8_000).unwrap()
    }

    #[test]
    fn threshold_math_matches_python() {
        // Small window: pct floored to 0.75 -> 6000; 64k floor binds but
        // caps at 85% of 8000 = 6800, and floored(6800) > pct(6000) but
        // not > cap, so trigger = 6800.
        let c = small_compressor();
        assert_eq!(c.threshold_percent(), 0.75);
        assert_eq!(c.threshold_tokens(), 6_800);
        // Large window (>=512k): no floor, pct 0.5, 64k floor below pct.
        let big = ContextCompressor::for_context_length(1_000_000).unwrap();
        assert_eq!(big.threshold_percent(), 0.50);
        assert_eq!(big.threshold_tokens(), 500_000);
        // 200k window: pct floored 0.75 -> 150k (>64k floor).
        let mid = ContextCompressor::for_context_length(200_000).unwrap();
        assert_eq!(mid.threshold_tokens(), 150_000);
        assert_eq!(compute_threshold_tokens(64_000, 0.5, 0), 54_400);
    }

    #[test]
    fn invalid_config_rejected() {
        assert_eq!(
            ContextCompressor::for_context_length(0).unwrap_err(),
            CompressorConfigError::ZeroContextLength
        );
        let bad = ContextCompressor::new(CompressorConfig {
            threshold_percent: 1.5,
            ..CompressorConfig::default()
        });
        assert_eq!(
            bad.unwrap_err(),
            CompressorConfigError::InvalidThresholdPercent
        );
    }

    #[test]
    fn should_compress_below_and_above_threshold() {
        let mut c = small_compressor();
        assert!(!c.should_compress(Some(6_799)));
        assert!(c.should_compress(Some(6_800)));
        assert!(!c.should_compress(None));
        c.update_from_response(7_000, 100);
        assert!(c.should_compress(None));
        assert_eq!(c.last_completion_tokens, 100);
        c.on_session_reset();
        assert_eq!(c.last_prompt_tokens, 0);
        assert!(!c.should_compress(None));
    }

    #[test]
    fn pressure_levels_escalate_in_order() {
        let c = small_compressor();
        assert_eq!(c.pressure_level(0), PressureLevel::BelowThreshold);
        assert_eq!(c.pressure_level(3_399), PressureLevel::BelowThreshold);
        assert_eq!(c.pressure_level(3_400), PressureLevel::PruneOnly);
        assert_eq!(c.pressure_level(6_799), PressureLevel::PruneOnly);
        assert_eq!(c.pressure_level(6_800), PressureLevel::Compress);
        assert_eq!(c.pressure_level(100_000), PressureLevel::Compress);
    }

    #[test]
    fn below_threshold_compress_is_noop() {
        let mut c = small_compressor();
        let msgs = vec![msg("system", "sys"), msg("user", "hello")];
        let (out, report) = c.compress(&msgs, None, false);
        assert_eq!(out, msgs);
        assert_eq!(report.layer, CompressionLayer::None);
        assert_eq!(c.compression_count, 0);
    }

    #[test]
    fn layer1_prunes_old_tool_bulk_keeps_tail_and_args() {
        let mut c = small_compressor();
        // 40k chars (~10k tokens) exceeds the 1,600-token lean tail
        // budget for an 8k window, putting the result before the
        // protected tail.
        let big = "x".repeat(40_000);
        let mut msgs = vec![
            msg("system", "sys"),
            msg("user", "first ask"),
            assistant_call("call-1", "read_file", "{\"path\":\"a.txt\"}"),
            tool_result(big.clone(), "call-1"),
        ];
        // Tail turns so the tool result falls before the protected tail.
        for i in 0..10 {
            msgs.push(msg("user", &format!("follow up {i}")));
            msgs.push(msg("assistant", &format!("answer {i}")));
        }
        let before_args = msgs[2].tool_calls.clone();
        let (out, report) = c.compress(&msgs, Some(100_000), false);
        // Prune ran (layer 1); the same pass then elides the middle
        // window, matching Python `compress()` phase order.
        assert_eq!(report.pruned_tool_results, 1);
        assert_eq!(report.layer, CompressionLayer::ElideMiddle);
        let stub = out[3].content.clone().unwrap();
        assert!(stub.starts_with("[read_file]"), "{stub}");
        assert!(stub.contains("40,000 chars result"), "{stub}");
        // Tool-call arguments untouched.
        assert_eq!(out[2].tool_calls, before_args);
        // Input slice not mutated.
        assert_eq!(msgs[3].content.as_deref(), Some(big.as_str()));
        assert!(report.tokens_after < report.tokens_before);
    }

    #[test]
    fn prune_recovers_skill_name_from_flat_and_nested_tool_calls() {
        for arguments in [json!({"name": "rust"}), json!(r#"{"name":"rust"}"#)] {
            for nested in [false, true] {
                let mut assistant = msg("assistant", "");
                let mut call = json!({"name": "skill_view", "arguments": arguments});
                if nested {
                    call = json!({"id": "skill_call", "type": "function", "function": call});
                } else {
                    call["id"] = json!("skill_call");
                }
                assistant.tool_calls = Some(json!([call]));
                let mut messages = [
                    assistant,
                    tool_result("skill content".repeat(40), "skill_call"),
                ];
                assert_eq!(prune_tool_bulk(&mut messages, 2, 100), 1);
                let summary = messages[1].content.as_deref().unwrap();
                assert!(summary.starts_with("[skill_view]"), "{summary}");
                assert!(
                    summary.contains("reload with skill_view(name='rust')"),
                    "{summary}"
                );
            }
        }
    }

    #[test]
    fn prune_boundary_treats_empty_tool_calls_as_an_ordinary_assistant_turn() {
        let mut assistant = msg("assistant", "answer");
        assistant.tool_calls = Some(json!([]));
        let messages = [assistant, msg("user", "follow up")];
        assert_eq!(align_boundary_backward(&messages, 1), 1);
    }

    #[test]
    fn layer1_dedupes_identical_tool_results_newest_wins() {
        let c = small_compressor();
        let big = "y".repeat(300);
        let mut msgs = vec![msg("system", "sys")];
        msgs.push(tool_result(big.clone(), "c1"));
        msgs.push(tool_result(big.clone(), "c2"));
        for i in 0..12 {
            msgs.push(msg("user", &format!("u{i}")));
        }
        let (out, pruned) = c.prune_tool_results_only(&msgs, None);
        assert!(pruned >= 1);
        // Older copy is the duplicate placeholder; newest keeps body
        // unless demoted by the boundary (boundary protects tail, c2
        // sits before it here may also demote — dedupe marker must
        // appear exactly on the older row).
        assert_eq!(out[1].content.as_deref(), Some(DUPLICATE_TOOL_OUTPUT));
    }

    #[test]
    fn layer2_elides_middle_preserves_head_and_tail_with_marker() {
        let mut c = small_compressor();
        let mut msgs = vec![
            msg("system", "system prompt"),
            msg("user", "OPENING ASK"),
            msg("assistant", "opening reply"),
            msg("user", "second ask"),
        ];
        // Bulky assistant rows: the extractive summary quotes only the
        // (small) user rows verbatim, so elision reclaims real tokens.
        for i in 0..30 {
            msgs.push(msg("user", &format!("middle user {i}")));
            msgs.push(msg(
                "assistant",
                &format!("middle answer {i} {}", "a".repeat(2_000)),
            ));
        }
        msgs.push(msg("user", "LATEST ASK"));
        msgs.push(msg("assistant", "latest reply"));
        let (out, report) = c.compress(&msgs, Some(100_000), false);
        assert_eq!(report.layer, CompressionLayer::ElideMiddle);
        assert!(report.elided_messages > 0);
        assert!(out.len() < msgs.len());
        // Head preserved verbatim (system + first user + reply).
        assert_eq!(out[0].content.as_deref(), Some("system prompt"));
        assert_eq!(out[1].content.as_deref(), Some("OPENING ASK"));
        // Tail preserved: last user ask still verbatim near the end.
        let texts: Vec<&str> = out.iter().filter_map(|m| m.content.as_deref()).collect();
        assert!(texts.iter().any(|t| t.contains("LATEST ASK")));
        // Exactly one elision summary record with the marker + verbatim user section.
        let summaries: Vec<&MessageRecord> = out
            .iter()
            .filter(|m| {
                m.content
                    .as_deref()
                    .is_some_and(|c| c.contains("HERMES-CONTEXT-COMPRESSION"))
            })
            .collect();
        assert_eq!(summaries.len(), 1);
        let summary_text = summaries[0].content.clone().unwrap();
        assert!(summary_text.contains("chars omitted"), "{summary_text}");
        assert!(
            summary_text.contains(LEAN_USER_MESSAGES_HEADING),
            "{summary_text}"
        );
        assert!(summary_text.contains("middle user 0"), "{summary_text}");
        // Summary role alternates against head's last row (the protected
        // "second ask" user row -> assistant).
        assert_eq!(summaries[0].role, "assistant");
        assert!(report.tokens_after < report.tokens_before);
    }

    #[test]
    fn layer3_hard_truncates_when_still_over_threshold() {
        let mut c = small_compressor();
        // One gigantic user message (indivisible anchor) + head/tail
        // small rows: layers 1-2 cannot reclaim enough.
        let mut msgs = vec![
            msg("system", "sys"),
            msg("user", "ask"),
            msg("assistant", "ok"),
        ];
        msgs.push(msg("user", &"z".repeat(80_000)));
        msgs.push(msg("assistant", "tail reply"));
        let (out, report) = c.compress(&msgs, Some(100_000), false);
        assert_eq!(report.layer, CompressionLayer::HardTruncate);
        assert!(report.truncated_messages >= 1);
        assert!(report.tokens_after < report.tokens_before);
        let texts: Vec<&str> = out.iter().filter_map(|m| m.content.as_deref()).collect();
        assert!(
            texts
                .iter()
                .any(|t| t.contains("HERMES-CONTEXT-COMPRESSION"))
        );
    }

    #[test]
    fn force_runs_below_threshold() {
        let mut c = small_compressor();
        let mut msgs = vec![msg("system", "sys")];
        for i in 0..10 {
            msgs.push(msg("user", &format!("u{i}")));
            msgs.push(msg("assistant", &format!("a{i}")));
        }
        let (out, report) = c.compress(&msgs, None, true);
        assert_eq!(report.layer, CompressionLayer::ElideMiddle);
        assert!(out.len() < msgs.len());
    }

    #[test]
    fn protect_first_decays_after_first_compression() {
        let mut c = small_compressor();
        assert_eq!(c.effective_protect_first_n(), 3);
        let mut msgs = vec![msg("system", "sys")];
        for i in 0..10 {
            msgs.push(msg("user", &format!("u{i}")));
            msgs.push(msg("assistant", &format!("a{i}")));
        }
        let _ = c.compress(&msgs, Some(100_000), true);
        assert_eq!(c.compression_count, 1);
        assert_eq!(c.effective_protect_first_n(), 0);
        c.on_session_reset();
        assert_eq!(c.effective_protect_first_n(), 3);
    }

    #[test]
    fn skill_view_prune_carries_reload_marker() {
        let c = small_compressor();
        let body = "s".repeat(40_000);
        let mut msgs = vec![
            msg("system", "sys"),
            assistant_call("call-s", "skill_view", "{\"name\":\"demo-skill\"}"),
            tool_result(body, "call-s"),
        ];
        for i in 0..12 {
            msgs.push(msg("user", &format!("u{i}")));
        }
        let (out, pruned) = c.prune_tool_results_only(&msgs, None);
        assert_eq!(pruned, 1);
        let stub = out[2].content.clone().unwrap();
        assert!(stub.contains("[SKILL_PRUNED:"), "{stub}");
        assert!(stub.contains("skill_view(name='demo-skill')"), "{stub}");
    }

    #[test]
    fn has_content_to_compress_cases() {
        let c = small_compressor();
        assert!(!c.has_content_to_compress(&[msg("system", "s"), msg("user", "u")]));
        let mut msgs = vec![msg("system", "s")];
        for i in 0..8 {
            msgs.push(msg("user", &format!("u{i}")));
            msgs.push(msg("assistant", &format!("a{i}")));
        }
        assert!(c.has_content_to_compress(&msgs));
        let _ = estimate_messages_tokens_rough(&msgs);
    }

    #[test]
    fn empty_and_tiny_transcripts_do_not_panic() {
        let mut c = small_compressor();
        let (out, report) = c.compress(&[], Some(100_000), true);
        assert!(out.is_empty());
        assert_eq!(report.layer, CompressionLayer::None);
        let (out, report) = c.compress(&[msg("user", &"q".repeat(50_000))], Some(100_000), false);
        assert_eq!(report.layer, CompressionLayer::HardTruncate);
        assert!(out[0].content.as_deref().unwrap().len() < 50_000);
    }
}
