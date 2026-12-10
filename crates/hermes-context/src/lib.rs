//! Minimal system-prompt assembly (`prompt_min` tiers only), ported from
//! the tier structure of Python `agent/system_prompt.py`
//! (`build_system_prompt_parts` / `build_system_prompt`).
//!
//! Python joins three cache tiers with `\n\n`, in this fixed order:
//!
//! 1. `stable` — identity and guidance; byte-identical across profiles and
//!    homes on a host so the longest-prefix cache stays warm;
//! 2. `context` — session-scoped material (caller message, context files,
//!    workspace snapshot in Python; the home display in this minimal port);
//! 3. `volatile` — most likely to differ on a rebuild (skills index, memory,
//!    the active-profile line, the timestamp line in Python). The profile
//!    line rides here because it names the home path: keeping home/profile
//!    facts out of the stable tier is what makes the stable prefix reusable
//!    across every profile, exactly as in Python.
//!
//! Wave 1 implements only the minimal facts below. The full assembler
//! (skills index, memory blocks, context files, workspace probe, plugin
//! sections) lands in Wave 2 (`W2-D`); see `docs/06-rust-swarm-port-plan.md`.
//!
//! Each non-empty tier block starts with an HTML-comment tier marker
//! (`<!-- hermes-tier:stable -->` and so on) so consumers and tests can
//! split the joined prompt back into tiers. Python has no such markers in
//! the prompt bytes; they are a `prompt_min`-only convention and the Wave 2
//! assembler replaces them.

/// Marker line starting the stable tier block.
pub const STABLE_MARKER: &str = "<!-- hermes-tier:stable -->";
/// Marker line starting the context tier block.
pub const CONTEXT_MARKER: &str = "<!-- hermes-tier:context -->";
/// Marker line starting the volatile tier block.
pub const VOLATILE_MARKER: &str = "<!-- hermes-tier:volatile -->";

/// Minimal facts needed to assemble the `prompt_min` tiers.
///
/// All fields are pre-formatted display strings; this crate does no I/O,
/// no clock access, and no environment reads.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PromptFacts {
    /// Hermes version string named in the stable identity line
    /// (e.g. `"0.1.0"`).
    pub version: String,
    /// Display form of the resolved profile home (context tier).
    /// Empty means the context tier is omitted.
    pub home_display: String,
    /// Active profile name named in the volatile profile line
    /// (e.g. `"default"`, `"coder"`). Empty omits that line.
    pub profile_name: String,
    /// Pre-formatted conversation-start date named in the volatile
    /// timestamp line (e.g. `"Monday, January 1, 2024"`, mirroring the
    /// Python `Conversation started: %A, %B %d, %Y` line). Empty omits
    /// that line.
    pub date: String,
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

/// Assemble the minimal tiers from `facts`, in Python's stable -> context
/// -> volatile order.
pub fn assemble_system_prompt_parts_min(facts: &PromptFacts) -> PromptParts {
    // Stable: identity only. No profile or home facts here, so this tier
    // stays byte-identical across profiles/homes (Python invariant).
    let stable = join_tier(&[&format!("You are Hermes Agent version {}.", facts.version)]);

    // Context: session-scoped home display (Python: caller system message,
    // context files, workspace snapshot).
    let home_line = if facts.home_display.trim().is_empty() {
        String::new()
    } else {
        format!("Hermes home: {}", facts.home_display)
    };
    let context = join_tier(&[&home_line]);

    // Volatile: profile line first (names the home path, so it must not
    // pollute the stable prefix), then the timestamp line — the same
    // relative order as Python's `_active_profile_line` +
    // `_timestamp_line` tail.
    let profile_line = if facts.profile_name.trim().is_empty() {
        String::new()
    } else {
        format!("Active Hermes profile: {}.", facts.profile_name)
    };
    let timestamp_line = if facts.date.trim().is_empty() {
        String::new()
    } else {
        format!("Conversation started: {}", facts.date)
    };
    let volatile = join_tier(&[&profile_line, &timestamp_line]);

    PromptParts {
        stable,
        context,
        volatile,
    }
}

fn tier_block(marker: &str, tier: &str) -> String {
    format!("{marker}\n\n{tier}")
}

/// Assemble the full minimal system prompt: non-empty tier blocks joined
/// with `\n\n` in stable -> context -> volatile order, mirroring Python
/// `build_system_prompt`.
pub fn assemble_system_prompt_min(facts: &PromptFacts) -> String {
    let parts = assemble_system_prompt_parts_min(facts);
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

/// Rough token estimate: `ceil(chars / 4)` over Unicode scalar values.
///
/// This is a budgeting heuristic only — never billing truth (the pricing
/// owner is `hermes-llm`, Wave 2). Empty text estimates to 0.
pub fn estimate_tokens_rough(text: &str) -> usize {
    let chars = text.chars().count();
    chars.div_ceil(4)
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
        }
    }

    #[test]
    fn tier_order_is_stable_context_volatile() {
        let prompt = assemble_system_prompt_min(&facts());
        let stable_at = prompt.find(STABLE_MARKER).expect("stable marker");
        let context_at = prompt.find(CONTEXT_MARKER).expect("context marker");
        let volatile_at = prompt.find(VOLATILE_MARKER).expect("volatile marker");
        assert!(stable_at < context_at, "stable must precede context");
        assert!(context_at < volatile_at, "context must precede volatile");

        let parts = assemble_system_prompt_parts_min(&facts());
        assert!(parts.stable.contains("Hermes Agent version 0.1.0"));
        assert!(parts.context.contains("/tmp/hermes-home"));
        assert!(parts.volatile.contains("Active Hermes profile: default."));
        assert!(
            parts
                .volatile
                .contains("Conversation started: Monday, January 1, 2024")
        );
        // Profile line precedes the timestamp line inside the volatile tier,
        // mirroring Python's tail order.
        let profile_at = parts.volatile.find("Active Hermes profile").unwrap();
        let started_at = parts.volatile.find("Conversation started").unwrap();
        assert!(profile_at < started_at);
    }

    #[test]
    fn volatile_changes_do_not_alter_stable_context_prefix() {
        // Cache-stable prefix property: changing volatile-only facts
        // (profile name, date) must not change any byte before the
        // volatile tier.
        let base = assemble_system_prompt_min(&facts());

        let mut changed_facts = facts();
        changed_facts.profile_name = "coder".into();
        changed_facts.date = "Tuesday, January 2, 2024".into();
        let changed = assemble_system_prompt_min(&changed_facts);
        assert_ne!(base, changed, "volatile facts must change the prompt");

        let base_prefix = &base[..base.find(VOLATILE_MARKER).unwrap()];
        let changed_prefix = &changed[..changed.find(VOLATILE_MARKER).unwrap()];
        assert_eq!(base_prefix, changed_prefix);

        let base_parts = assemble_system_prompt_parts_min(&facts());
        let changed_parts = assemble_system_prompt_parts_min(&changed_facts);
        assert_eq!(base_parts.stable, changed_parts.stable);
        assert_eq!(base_parts.context, changed_parts.context);
    }

    #[test]
    fn stable_tier_identical_across_profiles_and_homes() {
        // Python invariant: the stable prefix stays byte-identical across
        // every profile (and home) on the host.
        let base = assemble_system_prompt_parts_min(&facts());
        let mut other_facts = facts();
        other_facts.home_display = "/srv/other/profiles/coder".into();
        other_facts.profile_name = "coder".into();
        let other = assemble_system_prompt_parts_min(&other_facts);
        assert_eq!(base.stable, other.stable);
        assert_ne!(base.context, other.context);
        assert_ne!(base.volatile, other.volatile);
    }

    #[test]
    fn empty_context_tier_is_omitted_from_join() {
        let mut f = facts();
        f.home_display = String::new();
        let prompt = assemble_system_prompt_min(&f);
        assert!(!prompt.contains(CONTEXT_MARKER));
        assert!(prompt.find(STABLE_MARKER) < prompt.find(VOLATILE_MARKER));
        assert!(assemble_system_prompt_parts_min(&f).context.is_empty());
    }

    #[test]
    fn joined_prompt_is_marker_plus_tier_blocks() {
        let f = facts();
        let parts = assemble_system_prompt_parts_min(&f);
        let expected = [
            format!("{STABLE_MARKER}\n\n{}", parts.stable),
            format!("{CONTEXT_MARKER}\n\n{}", parts.context),
            format!("{VOLATILE_MARKER}\n\n{}", parts.volatile),
        ]
        .join("\n\n");
        assert_eq!(assemble_system_prompt_min(&f), expected);
    }

    #[test]
    fn token_estimate_is_chars_div_4_rounded_up() {
        assert_eq!(estimate_tokens_rough(""), 0);
        assert_eq!(estimate_tokens_rough("a"), 1);
        assert_eq!(estimate_tokens_rough("abcd"), 1);
        assert_eq!(estimate_tokens_rough("abcde"), 2);
        assert_eq!(estimate_tokens_rough("abcdefgh"), 2);
        // Counts Unicode scalar values, not bytes: "é" is 2 bytes, 1 char.
        assert_eq!(estimate_tokens_rough("éééé"), 1);
        assert_eq!(estimate_tokens_rough("ééééé"), 2);
    }
}
