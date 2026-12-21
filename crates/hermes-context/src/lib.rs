//! Tiered system-prompt assembly, bounded memory, and extractive context
//! compression for the Hermes Rust port (Wave 2, `W2-D`), ported from
//! Python `agent/system_prompt.py` (`build_system_prompt_parts` /
//! `build_system_prompt`), `agent/prompt_builder.py`,
//! `tools/memory_tool_store.py`, and `agent/context_compressor.py`.
//!
//! ## Prompt tiers
//!
//! Python joins three cache tiers with `\n\n` in stable -> context ->
//! volatile order:
//!
//! 1. `stable` — identity, help guidance, tool/model guidance, pinned
//!    auto-load skills, coding brief. Byte-identical across profiles and
//!    homes on a host (the profile line names a home path, so it never
//!    rides here), keeping the longest-prefix cache warm.
//! 2. `context` — caller system message, project context files, the
//!    Wave 1 home line, workspace snapshot and (when a workspace is
//!    present) the platform hint, mirroring Python's post-workspace
//!    placement branch.
//! 3. `volatile` — skills index first, then memory/user/external memory
//!    blocks (facts injected as data via [`memory::render_block`]),
//!    plugin sections, the active-profile line, the timestamp line,
//!    and the fenced runtime-environment block last.
//!
//! Every fact is pre-formatted caller-supplied text: this crate does no
//! I/O, no clock access, and no environment reads for prompt assembly.
//! Volatile-only changes therefore alter only the tail — the
//! byte-stable prefix property the tests pin.
//!
//! Each non-empty tier block starts with an HTML-comment tier marker so
//! consumers and tests can split the joined prompt back into tiers.
//! Python has no such markers in the prompt bytes; they are a
//! `hermes-context` convention retained from the Wave 1 `prompt_min`
//! port for compatibility. [`assemble_system_prompt_min`] delegates to
//! the full assembler.
//!
//! ## Memory and compression
//!
//! [`MemoryStore`] is the bounded curated-memory store (in-memory or
//! one injected file, Python `MEMORY.md`/`USER.md` delimiter format and
//! char caps, oldest-first eviction). [`ContextCompressor`] is the
//! extractive 3-layer compressor over `hermes_contracts::MessageRecord`
//! (prune tool bulk, elide the middle with a marker, hard-truncate as a
//! last resort) with rough (`chars / 4`) pressure estimation — real BPE
//! under the default-off `tiktoken` feature.

pub mod compressor;
pub mod estimator;
pub mod guidance;
pub mod marker;
pub mod memory;

pub use compressor::{
    CompressionLayer, CompressionReport, CompressorConfig, CompressorConfigError,
    ContextCompressor, PressureLevel, TailMode, compute_threshold_tokens, effective_input_window,
    effective_threshold_percent, lean_tail_budget,
};
#[cfg(feature = "tiktoken")]
pub use estimator::estimate_tokens_tiktoken;
pub use estimator::{
    estimate_message_tokens_rough, estimate_messages_tokens_rough, estimate_tokens,
    estimate_tokens_rough,
};
pub use guidance::{
    DEFAULT_AGENT_IDENTITY, EXECUTION_GUIDANCE_MODELS, GOOGLE_MODEL_OPERATIONAL_GUIDANCE,
    HERMES_AGENT_HELP_GUIDANCE, HERMES_AGENT_HELP_GUIDANCE_NO_SKILLS, ModelGate,
    OPENAI_MODEL_EXECUTION_GUIDANCE, PARALLEL_TOOL_CALL_GUIDANCE, SESSION_SEARCH_GUIDANCE,
    SKILLS_GUIDANCE, STEER_MARKER_CLOSE, STEER_MARKER_OPEN, TASK_COMPLETION_GUIDANCE,
    TOOL_USE_ENFORCEMENT_GUIDANCE, TOOL_USE_ENFORCEMENT_MODELS, build_memory_guidance,
    execution_guidance_text, model_gate, steer_channel_note,
};
pub use marker::{elide, elide_middle, elision_marker};
pub use memory::{
    AddOutcome, DEFAULT_MEMORY_CHAR_LIMIT, DEFAULT_USER_CHAR_LIMIT, ENTRY_DELIMITER,
    MEMORY_BLOCK_HEADER, MEMORY_FILE_NAME, MemoryCaps, MemoryError, MemoryStore, MemoryTarget,
    MemoryWriteLock, USER_BLOCK_HEADER, USER_FILE_NAME, bound_entries, char_count,
    load_profile_memory_facts, lock_memory_file, parse_entries, render_block, usage_pct,
};

/// Marker line starting the stable tier block.
pub const STABLE_MARKER: &str = "<!-- hermes-tier:stable -->";
/// Marker line starting the context tier block.
pub const CONTEXT_MARKER: &str = "<!-- hermes-tier:context -->";
/// Marker line starting the volatile tier block.
pub const VOLATILE_MARKER: &str = "<!-- hermes-tier:volatile -->";
/// Runtime-environment fence heading (Python `RUNTIME_ENVIRONMENT_HEADING`).
pub const RUNTIME_ENVIRONMENT_HEADING: &str = "# Hermes runtime environment";
/// Runtime-environment fence end (Python `RUNTIME_ENVIRONMENT_END`).
pub const RUNTIME_ENVIRONMENT_END: &str = "<!-- End Hermes runtime environment -->";

/// Facts needed to assemble the three prompt tiers. All text fields are
/// pre-formatted by the caller (identity/SOUL text, context-file block,
/// workspace snapshot, skills index, memory facts as data); this crate
/// does no I/O, clock, or environment reads.
#[derive(Debug, Clone, PartialEq)]
pub struct PromptFacts {
    /// Hermes version for the Wave 1 identity line
    /// (`"You are Hermes Agent version {version}."`). Used only when
    /// `identity` is empty; empty with empty identity falls back to
    /// Python's `DEFAULT_AGENT_IDENTITY`.
    pub version: String,
    /// SOUL/identity text (Python identity slot). Empty falls back to
    /// the version line, then the default identity.
    pub identity: String,
    /// Display form of the resolved profile home. Named by the context
    /// home line and the volatile profile line; empty omits the home
    /// line (and leaves profile-line paths empty).
    pub home_display: String,
    /// Display form of the default Hermes root (`<root>` in the Python
    /// profile line). Empty falls back to `home_display`.
    pub default_root_display: String,
    /// Active profile name (`"default"`, `"coder"`, …). Empty omits the
    /// volatile profile line (Wave 1 behavior).
    pub profile_name: String,
    /// Pre-formatted conversation-start date (Python
    /// `Conversation started: %A, %B %d, %Y`). Empty omits that line.
    pub date: String,
    /// Session id for the volatile timestamp trailer.
    pub session_id: String,
    /// Whether the session id rides the prompt trailer (Python
    /// `pass_session_id`).
    pub pass_session_id: bool,
    /// Model id: alibaba identity part, model gates, timestamp trailer.
    pub model: String,
    /// Provider id: alibaba identity part, timestamp trailer.
    pub provider: String,
    /// Platform key: steer-note suppression for `cron`, timestamp
    /// trailer.
    pub platform: String,
    /// Caller system message; first context-tier part (Python
    /// `system_message`).
    pub system_message: String,
    /// Pre-rendered project context-files block (Python
    /// `build_context_files_prompt` output, header included).
    pub context_files_text: String,
    /// Pre-rendered workspace snapshot + trailing block (Python coding
    /// workspace parts). Its presence also places `platform_hint` in
    /// the context tier instead of stable, mirroring Python.
    pub workspace_text: String,
    /// Platform hint text (Python `platform_hint` output).
    pub platform_hint: String,
    /// Coding-posture brief text (Python stable coding prefix).
    pub coding_brief_text: String,
    /// Pinned `skills.auto_load` prompt text, resolved once by the
    /// caller (Python stable auto-load slot).
    pub auto_load_text: String,
    /// Number of tool definitions loaded for the session. Gates the
    /// universal guidance blocks when `tool_names` is not supplied.
    pub tool_count: usize,
    /// Loaded tool names. When non-empty this is authoritative for
    /// per-tool guidance gates; when empty, `tool_count` decides
    /// tool presence only.
    pub tool_names: Vec<String>,
    /// Include task-completion guidance when tools are loaded
    /// (default `true`).
    pub task_completion_guidance: bool,
    /// Include parallel-tool-call guidance when tools are loaded
    /// (default `true`).
    pub parallel_tool_call_guidance: bool,
    /// Built-in memory store enabled (default `true`): memory guidance
    /// frame and the volatile memory block.
    pub memory_enabled: bool,
    /// User-profile store enabled (default `true`): guidance frame and
    /// the volatile user block.
    pub user_profile_enabled: bool,
    /// Tool-use enforcement gate (default `Auto`).
    pub tool_use_enforcement: ModelGate,
    /// Execution-guidance gate (default `Auto`).
    pub execution_guidance: ModelGate,
    /// Pre-rendered skills index text; leads the volatile tier (Python
    /// `skills_prompt`).
    pub skills_index_text: String,
    /// Memory facts injected as data; rendered with
    /// `memory::render_block` into the volatile tier.
    pub memory_facts: Vec<String>,
    /// User-profile facts injected as data; same rendering path.
    pub user_facts: Vec<String>,
    /// Char limit for the memory block usage line (default 2200).
    pub memory_char_limit: usize,
    /// Char limit for the user block usage line (default 1375).
    pub user_char_limit: usize,
    /// External memory provider block (volatile, after built-ins).
    pub external_memory_block: String,
    /// Pre-rendered plugin `after_memory` sections (volatile).
    pub plugin_sections_text: String,
    /// Runtime environment hints text; fenced with
    /// `RUNTIME_ENVIRONMENT_HEADING`/`END` at the volatile tail.
    pub environment_hints: String,
}

impl Default for PromptFacts {
    fn default() -> Self {
        Self {
            version: String::new(),
            identity: String::new(),
            home_display: String::new(),
            default_root_display: String::new(),
            profile_name: String::new(),
            date: String::new(),
            session_id: String::new(),
            pass_session_id: false,
            model: String::new(),
            provider: String::new(),
            platform: String::new(),
            system_message: String::new(),
            context_files_text: String::new(),
            workspace_text: String::new(),
            platform_hint: String::new(),
            coding_brief_text: String::new(),
            auto_load_text: String::new(),
            tool_count: 0,
            tool_names: Vec::new(),
            task_completion_guidance: true,
            parallel_tool_call_guidance: true,
            memory_enabled: true,
            user_profile_enabled: true,
            tool_use_enforcement: ModelGate::Auto,
            execution_guidance: ModelGate::Auto,
            skills_index_text: String::new(),
            memory_facts: Vec::new(),
            user_facts: Vec::new(),
            memory_char_limit: DEFAULT_MEMORY_CHAR_LIMIT,
            user_char_limit: DEFAULT_USER_CHAR_LIMIT,
            external_memory_block: String::new(),
            plugin_sections_text: String::new(),
            environment_hints: String::new(),
        }
    }
}

impl PromptFacts {
    /// True when any tools are loaded (names authoritative when given,
    /// otherwise the definitions count).
    pub fn has_tools(&self) -> bool {
        self.tool_count > 0 || !self.tool_names.is_empty()
    }

    /// True when tool `name` is loaded. With names supplied this is
    /// exact membership; count-only facts answer `false` (specific
    /// gates cannot be resolved from a count).
    pub fn name_present(&self, name: &str) -> bool {
        self.tool_names.iter().any(|n| n == name)
    }
}

/// The three ordered prompt tiers. A tier is the empty string when it has
/// no parts (mirrors Python `_join_tier` dropping empty parts).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PromptParts {
    /// Stable tier text (without its marker line).
    pub stable: String,
    /// Context tier text (without its marker line).
    pub context: String,
    /// Volatile tier text (without its marker line).
    pub volatile: String,
}

/// Join non-empty parts with `\n\n`, mirroring Python `_join_tier`.
fn join_tier(parts: &[&str]) -> String {
    parts
        .iter()
        .map(|p| p.trim())
        .filter(|p| !p.is_empty())
        .collect::<Vec<_>>()
        .join("\n\n")
}

/// Universal + tool-aware + model-gated guidance (Python
/// `_guidance_parts` + `_tool_guidance_block` subset; kanban worker
/// guidance is caller-supplied via `coding_brief_text` in Wave 2).
fn guidance_parts(facts: &PromptFacts) -> Vec<String> {
    let mut parts: Vec<String> = Vec::new();
    if facts.has_tools() {
        if facts.task_completion_guidance {
            parts.push(TASK_COMPLETION_GUIDANCE.to_owned());
        }
        if facts.parallel_tool_call_guidance {
            parts.push(PARALLEL_TOOL_CALL_GUIDANCE.to_owned());
        }
    }
    // Tool-aware block: memory guidance (only when the memory tool is
    // loaded; count-only facts assume it when tools exist), then
    // session-search and skills guidance, joined with single spaces.
    let memory_tool_present = if facts.tool_names.is_empty() {
        facts.has_tools()
    } else {
        facts.name_present("memory")
    };
    let mut tool_guidance: Vec<String> = Vec::new();
    if memory_tool_present {
        let guidance = build_memory_guidance(
            facts.memory_enabled,
            facts.user_profile_enabled,
            facts.name_present("skill_manage"),
        );
        if !guidance.is_empty() {
            tool_guidance.push(guidance);
        }
    }
    if facts.name_present("session_search") {
        tool_guidance.push(SESSION_SEARCH_GUIDANCE.to_owned());
    }
    if facts.name_present("skill_manage") {
        tool_guidance.push(SKILLS_GUIDANCE.to_owned());
    }
    if !tool_guidance.is_empty() {
        parts.push(tool_guidance.join(" "));
    }
    if !facts.has_tools() {
        return parts;
    }
    // Steering only lands inside tool results; cron agents never see it.
    if facts.platform != "cron" {
        parts.push(guidance::steer_channel_note());
    }
    if model_gate(
        &facts.tool_use_enforcement,
        &facts.model,
        TOOL_USE_ENFORCEMENT_MODELS,
    ) {
        parts.push(TOOL_USE_ENFORCEMENT_GUIDANCE.to_owned());
        let model_lower = facts.model.to_lowercase();
        if model_lower.contains("gemini") || model_lower.contains("gemma") {
            parts.push(GOOGLE_MODEL_OPERATIONAL_GUIDANCE.to_owned());
        }
    }
    if model_gate(
        &facts.execution_guidance,
        &facts.model,
        EXECUTION_GUIDANCE_MODELS,
    ) {
        let names = if facts.tool_names.is_empty() {
            None
        } else {
            Some(facts.tool_names.as_slice())
        };
        parts.push(execution_guidance_text(names));
    }
    parts
}

/// Alibaba identity part (Python `_alibaba_identity_part`).
fn alibaba_identity_part(facts: &PromptFacts) -> String {
    if facts.provider != "alibaba" || facts.model.is_empty() {
        return String::new();
    }
    let short = facts.model.rsplit('/').next().unwrap_or(&facts.model);
    format!(
        "You are powered by the model named {short}. The exact model ID is {}. When asked what model you are, always answer based on this information, not on any model name returned by the API.",
        facts.model
    )
}

/// Active-profile line (Python `_active_profile_line`); empty when no
/// profile is named (Wave 1 omission).
fn active_profile_line(facts: &PromptFacts) -> String {
    let name = facts.profile_name.trim();
    if name.is_empty() {
        return String::new();
    }
    let root = if facts.default_root_display.trim().is_empty() {
        &facts.home_display
    } else {
        &facts.default_root_display
    };
    if name == "default" {
        format!(
            "Active Hermes profile: default. Other profiles (if any) live under {root}/profiles/<name>/. Each profile has its own skills/, plugins/, cron/, and memories/ that affect a different session than this one. Do not modify another profile's skills/plugins/cron/memories unless the user explicitly directs you to."
        )
    } else {
        format!(
            "Active Hermes profile: {name}. This session reads and writes {}/. The default profile's data lives at {root}/skills/, {root}/plugins/, {root}/cron/, {root}/memories/ — those belong to a different session run from a different shell. Do NOT modify another profile's skills/plugins/cron/memories unless the user explicitly directs you to.",
            facts.home_display
        )
    }
}

/// Timestamp line plus trailer (Python `_timestamp_line` subset: zone
/// bits and the long-lived "as of" second line are caller-baked into
/// `date` in Wave 2).
fn timestamp_block(facts: &PromptFacts) -> String {
    let mut lines: Vec<String> = Vec::new();
    if !facts.date.trim().is_empty() {
        lines.push(format!("Conversation started: {}", facts.date.trim()));
    }
    if facts.pass_session_id && !facts.session_id.trim().is_empty() {
        lines.push(format!("Session ID: {}", facts.session_id));
    }
    if !facts.model.trim().is_empty() {
        lines.push(format!("Model: {}", facts.model));
    }
    if !facts.provider.trim().is_empty() {
        lines.push(format!("Provider: {}", facts.provider));
    }
    if !facts.platform.trim().is_empty() {
        lines.push(format!("Platform: {}", facts.platform));
    }
    lines.join("\n")
}

/// Assemble the full tiers from `facts`, in Python's stable -> context
/// -> volatile order (`build_system_prompt_parts`).
pub fn assemble_system_prompt_parts(facts: &PromptFacts) -> PromptParts {
    // Stable: identity, help guidance, guidance, alibaba, auto-load,
    // coding brief. No profile/home facts here.
    let identity = if !facts.identity.trim().is_empty() {
        facts.identity.clone()
    } else if !facts.version.trim().is_empty() {
        format!("You are Hermes Agent version {}.", facts.version)
    } else {
        DEFAULT_AGENT_IDENTITY.to_owned()
    };
    let help_guidance = if facts.name_present("skill_view")
        && facts.skills_index_text.contains("- hermes-agent:")
    {
        HERMES_AGENT_HELP_GUIDANCE
    } else {
        HERMES_AGENT_HELP_GUIDANCE_NO_SKILLS
    };
    let mut stable_parts: Vec<String> = vec![identity, help_guidance.to_owned()];
    stable_parts.extend(guidance_parts(facts));
    let alibaba = alibaba_identity_part(facts);
    if !alibaba.is_empty() {
        stable_parts.push(alibaba);
    }
    if !facts.auto_load_text.trim().is_empty() {
        stable_parts.push(facts.auto_load_text.clone());
    }
    if !facts.coding_brief_text.trim().is_empty() {
        stable_parts.push(facts.coding_brief_text.clone());
    }
    let workspace_present = !facts.workspace_text.trim().is_empty();
    if !workspace_present && !facts.platform_hint.trim().is_empty() {
        stable_parts.push(facts.platform_hint.clone());
    }
    let stable_refs: Vec<&str> = stable_parts.iter().map(String::as_str).collect();
    let stable = join_tier(&stable_refs);

    // Context: caller message, context files, Wave 1 home line,
    // workspace snapshot; platform hint rides here after the workspace
    // when one is present (Python post-workspace placement).
    let mut context_parts: Vec<String> = Vec::new();
    if !facts.system_message.trim().is_empty() {
        context_parts.push(facts.system_message.clone());
    }
    if !facts.context_files_text.trim().is_empty() {
        context_parts.push(facts.context_files_text.clone());
    }
    if !facts.home_display.trim().is_empty() {
        context_parts.push(format!("Hermes home: {}", facts.home_display));
    }
    if workspace_present {
        context_parts.push(facts.workspace_text.clone());
        if !facts.platform_hint.trim().is_empty() {
            context_parts.push(facts.platform_hint.clone());
        }
    }
    let context_refs: Vec<&str> = context_parts.iter().map(String::as_str).collect();
    let context = join_tier(&context_refs);

    // Volatile: skills index, memory blocks, external memory, plugin
    // sections, profile line, timestamp, environment fence.
    let mut volatile_parts: Vec<String> = Vec::new();
    if !facts.skills_index_text.trim().is_empty() {
        volatile_parts.push(facts.skills_index_text.clone());
    }
    if facts.memory_enabled {
        let caps = MemoryCaps::new(facts.memory_char_limit, facts.memory_char_limit);
        let block = render_block(MemoryTarget::Memory, &facts.memory_facts, &caps);
        if !block.is_empty() {
            volatile_parts.push(block);
        }
    }
    if facts.user_profile_enabled {
        let caps = MemoryCaps::new(facts.user_char_limit, facts.user_char_limit);
        let block = render_block(MemoryTarget::User, &facts.user_facts, &caps);
        if !block.is_empty() {
            volatile_parts.push(block);
        }
    }
    if !facts.external_memory_block.trim().is_empty() {
        volatile_parts.push(facts.external_memory_block.clone());
    }
    if !facts.plugin_sections_text.trim().is_empty() {
        volatile_parts.push(facts.plugin_sections_text.clone());
    }
    let profile_line = active_profile_line(facts);
    if !profile_line.is_empty() {
        volatile_parts.push(profile_line);
    }
    let timestamp = timestamp_block(facts);
    if !timestamp.is_empty() {
        volatile_parts.push(timestamp);
    }
    if !facts.environment_hints.trim().is_empty() {
        let hints = facts.environment_hints.replace(
            RUNTIME_ENVIRONMENT_HEADING,
            &format!("> {RUNTIME_ENVIRONMENT_HEADING}"),
        );
        volatile_parts.push(format!(
            "{RUNTIME_ENVIRONMENT_HEADING}\n\n{}\n\n{RUNTIME_ENVIRONMENT_END}",
            hints.trim()
        ));
    }
    let volatile_refs: Vec<&str> = volatile_parts.iter().map(String::as_str).collect();
    let volatile = join_tier(&volatile_refs);

    PromptParts {
        stable,
        context,
        volatile,
    }
}

fn tier_block(marker: &str, tier: &str) -> String {
    format!("{marker}\n\n{tier}")
}

/// Assemble the full system prompt: non-empty tier blocks joined with
/// `\n\n` in stable -> context -> volatile order (Python
/// `build_system_prompt`).
pub fn assemble_system_prompt(facts: &PromptFacts) -> String {
    let parts = assemble_system_prompt_parts(facts);
    let blocks = [
        (STABLE_MARKER, &parts.stable),
        (CONTEXT_MARKER, &parts.context),
        (VOLATILE_MARKER, &parts.volatile),
    ];
    blocks
        .iter()
        .filter(|(_, tier)| !tier.trim().is_empty())
        .map(|(marker, tier)| tier_block(marker, tier))
        .collect::<Vec<_>>()
        .join("\n\n")
}

/// Wave 1 minimal tiers, now delegating to the full assembler.
pub fn assemble_system_prompt_parts_min(facts: &PromptFacts) -> PromptParts {
    assemble_system_prompt_parts(facts)
}

/// Wave 1 minimal prompt, now delegating to the full assembler.
pub fn assemble_system_prompt_min(facts: &PromptFacts) -> String {
    assemble_system_prompt(facts)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn facts() -> PromptFacts {
        PromptFacts {
            version: "0.1.0".into(),
            home_display: "/tmp/hermes-home".into(),
            profile_name: "default".into(),
            date: "Monday, January 1, 2024".into(),
            ..PromptFacts::default()
        }
    }

    fn rich_facts() -> PromptFacts {
        PromptFacts {
            system_message: "caller system note".into(),
            context_files_text: "# Project Context\n\nproject rules".into(),
            workspace_text: "# Workspace\n- Root: /tmp/ws".into(),
            platform_hint: "platform hint text".into(),
            tool_names: vec![
                "memory".into(),
                "session_search".into(),
                "skill_manage".into(),
                "skill_view".into(),
                "terminal".into(),
                "read_file".into(),
            ],
            model: "gpt-5-mini".into(),
            provider: "openai".into(),
            platform: "cli".into(),
            session_id: "s-1".into(),
            pass_session_id: true,
            skills_index_text:
                "## Skills\n<available_skills>\n  - hermes-agent: help skill\n</available_skills>"
                    .into(),
            memory_facts: vec!["User prefers concise replies".into()],
            user_facts: vec!["User is Michel".into()],
            external_memory_block: "external recall".into(),
            plugin_sections_text: "plugin section".into(),
            environment_hints: "Host: Linux".into(),
            ..facts()
        }
    }

    #[test]
    fn tier_order_is_stable_context_volatile() {
        let prompt = assemble_system_prompt(&facts());
        let stable_at = prompt.find(STABLE_MARKER).expect("stable marker");
        let context_at = prompt.find(CONTEXT_MARKER).expect("context marker");
        let volatile_at = prompt.find(VOLATILE_MARKER).expect("volatile marker");
        assert!(stable_at < context_at, "stable must precede context");
        assert!(context_at < volatile_at, "context must precede volatile");

        let parts = assemble_system_prompt_parts(&facts());
        assert!(parts.stable.contains("Hermes Agent version 0.1.0"));
        assert!(parts.context.contains("/tmp/hermes-home"));
        assert!(parts.volatile.contains("Active Hermes profile: default."));
        assert!(
            parts
                .volatile
                .contains("Conversation started: Monday, January 1, 2024")
        );
        let profile_at = parts.volatile.find("Active Hermes profile").unwrap();
        let started_at = parts.volatile.find("Conversation started").unwrap();
        assert!(profile_at < started_at);
    }

    #[test]
    fn volatile_changes_do_not_alter_stable_context_prefix() {
        let base = assemble_system_prompt(&rich_facts());
        let mut changed = rich_facts();
        changed.profile_name = "coder".into();
        changed.home_display = "/srv/other/profiles/coder".into();
        changed.date = "Tuesday, January 2, 2024".into();
        // Keep the hermes-agent row: Python picks the stable help
        // variant from its presence, so removing it legitimately
        // changes the stable tier.
        changed.skills_index_text = "## Skills\n  - hermes-agent: changed desc".into();
        changed.memory_facts = vec!["different fact".into()];
        changed.environment_hints = "Host: elsewhere".into();
        let other = assemble_system_prompt(&changed);
        assert_ne!(base, other);
        // Stable tier byte-identical; context home line may differ, so
        // the prefix property is checked tier-wise plus prompt-wise
        // before the volatile marker when only volatile facts move.
        let base_parts = assemble_system_prompt_parts(&rich_facts());
        let other_parts = assemble_system_prompt_parts(&changed);
        assert_eq!(base_parts.stable, other_parts.stable);

        let mut volatile_only = rich_facts();
        volatile_only.profile_name = "coder".into();
        volatile_only.date = "Tuesday, January 2, 2024".into();
        volatile_only.memory_facts = vec!["different fact".into()];
        let changed2 = assemble_system_prompt(&volatile_only);
        let base_prefix = &base[..base.find(VOLATILE_MARKER).unwrap()];
        let changed_prefix = &changed2[..changed2.find(VOLATILE_MARKER).unwrap()];
        assert_eq!(base_prefix, changed_prefix);
    }

    #[test]
    fn stable_tier_identical_across_profiles_and_homes() {
        let base = assemble_system_prompt_parts(&facts());
        let mut other_facts = facts();
        other_facts.home_display = "/srv/other/profiles/coder".into();
        other_facts.profile_name = "coder".into();
        let other = assemble_system_prompt_parts(&other_facts);
        assert_eq!(base.stable, other.stable);
        assert_ne!(base.context, other.context);
        assert_ne!(base.volatile, other.volatile);
        assert!(other.volatile.contains("Active Hermes profile: coder."));
        assert!(other.volatile.contains("/srv/other/profiles/coder/"));
    }

    #[test]
    fn empty_context_tier_is_omitted_from_join() {
        let mut f = facts();
        f.home_display = String::new();
        let prompt = assemble_system_prompt(&f);
        assert!(!prompt.contains(CONTEXT_MARKER));
        assert!(prompt.find(STABLE_MARKER) < prompt.find(VOLATILE_MARKER));
        assert!(assemble_system_prompt_parts(&f).context.is_empty());
    }

    #[test]
    fn joined_prompt_is_marker_plus_tier_blocks() {
        let f = rich_facts();
        let parts = assemble_system_prompt_parts(&f);
        let expected = [
            format!("{STABLE_MARKER}\n\n{}", parts.stable),
            format!("{CONTEXT_MARKER}\n\n{}", parts.context),
            format!("{VOLATILE_MARKER}\n\n{}", parts.volatile),
        ]
        .join("\n\n");
        assert_eq!(assemble_system_prompt(&f), expected);
        // Min entry points delegate exactly.
        assert_eq!(assemble_system_prompt_min(&f), assemble_system_prompt(&f));
        assert_eq!(
            assemble_system_prompt_parts_min(&f),
            assemble_system_prompt_parts(&f)
        );
    }

    #[test]
    fn rich_facts_ordering_matches_python() {
        // Python test shapes: skills lead volatile, stable precedes
        // context precedes skills; context files precede workspace.
        let prompt = assemble_system_prompt(&rich_facts());
        let parts = assemble_system_prompt_parts(&rich_facts());
        let skills_at = parts.volatile.find("## Skills").unwrap();
        let memory_at = parts.volatile.find("MEMORY (your personal notes)").unwrap();
        let user_at = parts
            .volatile
            .find("USER PROFILE (who the user is)")
            .unwrap();
        let external_at = parts.volatile.find("external recall").unwrap();
        let profile_at = parts.volatile.find("Active Hermes profile").unwrap();
        let started_at = parts.volatile.find("Conversation started").unwrap();
        let env_at = parts.volatile.find(RUNTIME_ENVIRONMENT_HEADING).unwrap();
        assert!(skills_at < memory_at && memory_at < user_at);
        assert!(user_at < external_at && external_at < profile_at);
        assert!(profile_at < started_at && started_at < env_at);
        assert!(prompt.find(STABLE_MARKER) < prompt.find(CONTEXT_MARKER));
        assert!(prompt.find(CONTEXT_MARKER) < prompt.find(VOLATILE_MARKER));
        // Context order: system message, context files, workspace, hint.
        let sys_at = parts.context.find("caller system note").unwrap();
        let files_at = parts.context.find("# Project Context").unwrap();
        let ws_at = parts.context.find("# Workspace").unwrap();
        let hint_at = parts.context.find("platform hint text").unwrap();
        assert!(sys_at < files_at && files_at < ws_at && ws_at < hint_at);
        // Timestamp trailer lines.
        assert!(parts.volatile.contains("Session ID: s-1"));
        assert!(parts.volatile.contains("Model: gpt-5-mini"));
        assert!(parts.volatile.contains("Provider: openai"));
        assert!(parts.volatile.contains("Platform: cli"));
        // Memory facts rendered as data block with usage line.
        assert!(parts.volatile.contains("User prefers concise replies"));
        assert!(parts.volatile.contains("User is Michel"));
    }

    #[test]
    fn platform_hint_placement_follows_workspace_presence() {
        // No workspace: hint in stable tail (Python non-workspace branch).
        let mut f = rich_facts();
        f.workspace_text = String::new();
        let parts = assemble_system_prompt_parts(&f);
        assert!(parts.stable.contains("platform hint text"));
        assert!(!parts.context.contains("platform hint text"));
        // With workspace: hint in context after the snapshot.
        let parts = assemble_system_prompt_parts(&rich_facts());
        assert!(parts.context.contains("platform hint text"));
        assert!(!parts.stable.contains("platform hint text"));
    }

    #[test]
    fn guidance_gates_by_tools_and_model() {
        // No tools: no universal guidance, no steer, no enforcement.
        let bare = assemble_system_prompt_parts(&facts()).stable;
        assert!(!bare.contains("# Finishing the job"));
        assert!(!bare.contains("Mid-turn user steering"));
        // Tools + gpt model: enforcement + execution guidance present.
        let rich = assemble_system_prompt_parts(&rich_facts()).stable;
        assert!(rich.contains("# Finishing the job"));
        assert!(rich.contains("# Parallel tool calls"));
        assert!(rich.contains("persistent memory"));
        assert!(rich.contains("session_search to recall"));
        assert!(rich.contains("record it with skill_manage"));
        assert!(rich.contains("Mid-turn user steering"));
        assert!(rich.contains("# Tool-use enforcement"));
        assert!(rich.contains("# Execution discipline"));
        // Claude model: neither gate fires on Auto.
        let mut claude = rich_facts();
        claude.model = "claude-sonnet".into();
        let stable = assemble_system_prompt_parts(&claude).stable;
        assert!(!stable.contains("# Tool-use enforcement"));
        assert!(!stable.contains("# Execution discipline"));
        // Cron platform: steer note suppressed.
        let mut cron = rich_facts();
        cron.platform = "cron".into();
        let stable = assemble_system_prompt_parts(&cron).stable;
        assert!(!stable.contains("Mid-turn user steering"));
        // Gemini: enforcement + google operational block.
        let mut gemini = rich_facts();
        gemini.model = "gemini-2.5-pro".into();
        let stable = assemble_system_prompt_parts(&gemini).stable;
        assert!(stable.contains("# Tool-use enforcement"));
        assert!(stable.contains("# Google model operational directives"));
        assert!(!stable.contains("# Execution discipline"));
    }

    #[test]
    fn help_guidance_variant_follows_skills_index() {
        // skill_view + hermes-agent in index -> skill variant.
        let rich = assemble_system_prompt_parts(&rich_facts()).stable;
        assert!(rich.contains("load it with skill_view(name='hermes-agent')"));
        // No skill_view tool -> no-skills variant.
        let mut f = rich_facts();
        f.tool_names.retain(|n| n != "skill_view");
        let stable = assemble_system_prompt_parts(&f).stable;
        assert!(stable.contains("Point the user there"));
        // Count-only tools: name gates unresolved -> no-skills variant,
        // universal guidance present via count.
        let mut counted = facts();
        counted.tool_count = 12;
        let stable = assemble_system_prompt_parts(&counted).stable;
        assert!(stable.contains("# Finishing the job"));
        assert!(stable.contains("Point the user there"));
    }

    #[test]
    fn identity_fallback_chain() {
        assert!(
            assemble_system_prompt_parts(&facts())
                .stable
                .contains("You are Hermes Agent version 0.1.0.")
        );
        let mut soul = facts();
        soul.identity = "Custom soul identity.".into();
        let stable = assemble_system_prompt_parts(&soul).stable;
        assert!(stable.starts_with("Custom soul identity."));
        let bare = PromptFacts {
            profile_name: "default".into(),
            ..PromptFacts::default()
        };
        let stable = assemble_system_prompt_parts(&bare).stable;
        assert!(stable.starts_with("You are Hermes Agent, built by Nous Research."));
    }

    #[test]
    fn alibaba_and_environment_fence() {
        let mut f = rich_facts();
        f.provider = "alibaba".into();
        f.model = "vendor/glm-4.7".into();
        f.environment_hints = format!("before\n{RUNTIME_ENVIRONMENT_HEADING}\nafter");
        let parts = assemble_system_prompt_parts(&f);
        assert!(
            parts
                .stable
                .contains("You are powered by the model named glm-4.7.")
        );
        assert!(
            parts
                .stable
                .contains("The exact model ID is vendor/glm-4.7.")
        );
        // Embedder copies of the reserved heading are demoted; the real
        // fence still opens and closes the block once at the tail.
        assert!(
            parts
                .volatile
                .contains(&format!("> {RUNTIME_ENVIRONMENT_HEADING}"))
        );
        assert!(parts.volatile.ends_with(RUNTIME_ENVIRONMENT_END));
    }

    #[test]
    fn assembled_prompt_contains_marker_memory_and_user_facts() {
        // End-to-end injection shape used by the CLI seed: facts loaded
        // from the profile memories files land in the volatile tier of
        // the assembled prompt under their block headers.
        let mut f = facts();
        f.memory_facts = vec!["marker fact xyz".into()];
        f.user_facts = vec!["marker user fact xyz".into()];
        let prompt = assemble_system_prompt(&f);
        assert!(prompt.contains("MEMORY (your personal notes)"));
        assert!(prompt.contains("marker fact xyz"));
        assert!(prompt.contains("USER PROFILE (who the user is)"));
        assert!(prompt.contains("marker user fact xyz"));
        let parts = assemble_system_prompt_parts(&f);
        assert!(parts.volatile.contains("marker fact xyz"));
        assert!(!parts.stable.contains("marker fact xyz"));
    }

    #[test]
    fn disabled_memory_suppresses_block_and_guidance_frame() {
        let mut f = rich_facts();
        f.memory_enabled = false;
        f.user_profile_enabled = false;
        let parts = assemble_system_prompt_parts(&f);
        assert!(!parts.volatile.contains("User prefers concise replies"));
        assert!(!parts.volatile.contains("User is Michel"));
        assert!(!parts.stable.contains("persistent memory"));
        assert!(!parts.stable.contains("persistent user profile"));
    }
}
