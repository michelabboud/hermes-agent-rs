//! Legacy `hermes-agent` runner toolset flags: `--enabled-toolsets`,
//! `--disabled-toolsets`, and `--list-tools` (package P2).
//!
//! Python sources this mirrors, by file and line:
//! - flag definitions: `agent/legacy_cli.py:44-49` (raw `str | None` args,
//!   comma-separated, passed through to `run_agent.main`);
//! - arg parsing/echo: `run_agent.py:1521-1527` (`_parse_toolset_arg`);
//! - list output: `run_agent.py:1462-1478` (bucket sets + usage block),
//!   `1481-1518` (`_print_tool_listing`), `1578-1581` (header + early
//!   return on `list_tools`);
//! - selection semantics: `tools/toolsets.py:616-669`
//!   (`_apply_toolset_selection` + `_select_tool_names`), validation
//!   `554-557` (`validate_toolset`), legacy names `603-613`
//!   (`_LEGACY_TOOLSET_MAP`), static definitions `91-245` (`TOOLSETS`).
//!
//! Wiring contract for the integrator (clap fields + dispatch live in
//! `main.rs`; this module owns only parsing, filtering, and listing):
//!
//! ```ignore
//! mod legacy_tools;
//!
//! // clap (top level, Python aliases from legacy_cli.py:40-49):
//! //   --enabled-toolsets / --enabled_toolsets  -> enabled_toolsets: Option<String>
//! //   --disabled-toolsets / --disabled_toolsets -> disabled_toolsets: Option<String>
//! //   --list-tools / --list_tools -> list_tools: bool
//!
//! let filters = legacy_tools::ToolsetFilters::from_raw(
//!     cli.enabled_toolsets.as_deref(),
//!     cli.disabled_toolsets.as_deref(),
//! );
//! // Optional Python parity echo on the run path (run_agent.py:1526):
//! if let Some(names) = &filters.enabled {
//!     println!("{}", legacy_tools::toolset_arg_echo("🎯 Enabled toolsets", names));
//! }
//! if let Some(names) = &filters.disabled {
//!     println!("{}", legacy_tools::toolset_arg_echo("🚫 Disabled toolsets", names));
//! }
//!
//! // --list-tools path: print and exit 0 (text already ends with '\n'):
//! match legacy_tools::list_tools_text(&registry, filters.enabled.as_deref(),
//!                                     filters.disabled.as_deref()).await {
//!     Ok(text) => print!("{text}"),            // NOT println!
//!     Err(e) => eprintln!("{e}"),              // Python-shaped ⚠️ lines
//! }
//!
//! // Run path: gate specifications (and registration) by selected names.
//! // `apply_toolset_filters` returns handler-less specs sorted by name;
//! // re-run the `register_*` helpers only for tools in
//! // `selected_tool_names(...)` so handlers stay bound.
//! let selected = legacy_tools::selected_tool_names(
//!     &registry, filters.enabled.as_deref(), filters.disabled.as_deref())?;
//! ```
//!
//! Deliberate divergences from Python (each also noted at its function):
//! 1. [`parse_toolsets`] drops empty entries and de-duplicates; Python's
//!    `_parse_toolset_arg` keeps both (`run_agent.py:1525`).
//! 2. Unknown toolset names are a hard `Err` here; Python prints
//!    `⚠️  Unknown toolset: {name}` and continues (`tools/toolsets.py:641`).
//!    The error text reuses that exact line shape, one line per name.
//! 3. `--list-tools` validates the toolset filters and errors on unknown
//!    names; Python ignores the filters entirely on that path
//!    (`run_agent.py:1580-1581` — the listing is unfiltered either way).
//! 4. Resolved tool lists are intersected with tools actually registered
//!    in the Rust registry; Python resolves static `TOOLSETS` names
//!    regardless of registration/check_fn availability.
//! 5. The Rust `ToolSpec` (hermes-contracts) carries no toolset, so
//!    [`TOOLSET_DEFS`] is a static Python-derived table covering the
//!    toolsets the current Rust registry can populate (file/terminal
//!    families) plus the web/vision/search/image/safe/debugging names
//!    for validation compatibility. Python-only toolsets with no Rust
//!    tools yet (browser, skills, memory, `hermes-*` platform bundles,
//!    the `coding` posture, `research`/`development` composites, …)
//!    are unknown here until their tools land; see the return notes.

use std::collections::{BTreeSet, HashSet};

use hermes_contracts::{ToolRegistry, ToolSpec};
use hermes_tools::HermesToolRegistry;

/// Python listing bucket membership (`run_agent.py:1462`). `creative` and
/// `reasoning` have no static `TOOLSETS` entry in current Python, so they
/// can only bucket registry/plugin toolsets Python-side; no Rust entry
/// below carries them.
pub const BASIC_TOOLSETS: &[&str] = &["web", "terminal", "vision", "creative", "reasoning"];

/// Python listing bucket membership (`run_agent.py:1463`). No current
/// static `TOOLSETS` entry is in this set, so the composite section lists
/// no rows unless a future Rust toolset joins it.
pub const COMPOSITE_TOOLSETS: &[&str] = &[
    "research",
    "development",
    "analysis",
    "content_creation",
    "full_stack",
];

/// One static toolset definition, mirroring a Python `TOOLSETS` entry
/// (`tools/toolsets.py:91-245`): direct tool names plus included toolset
/// names. Resolution unions both, recursively, then intersects with the
/// tools actually registered in the Rust registry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ToolsetDef {
    pub name: &'static str,
    pub description: &'static str,
    pub tools: &'static [&'static str],
    pub includes: &'static [&'static str],
}

/// Static toolsets ported from Python `TOOLSETS`, in Python dict order
/// (the order `_print_tool_listing` iterates, `run_agent.py:1491`).
/// Descriptions and tool lists are verbatim from `tools/toolsets.py`
/// (`web` :93, `search` :94, `vision` :103, `image_gen` :105,
/// `cronjob` :134, `terminal` :119, `file` :139-143,
/// `debugging` :188, `safe` :189, `discord`/`discord_admin`
/// :184-185). The Discord entries exist for validation and
/// explicit selection only: they are default-off (see
/// [`DEFAULT_OFF_TOOLSETS`]) and no `--list-tools` probe
/// registry in this binary registers their tools.
pub const TOOLSET_DEFS: &[ToolsetDef] = &[
    ToolsetDef {
        name: "web",
        description: "Web research and content extraction tools",
        tools: &["web_search", "web_extract"],
        includes: &[],
    },
    ToolsetDef {
        name: "search",
        description: "Web search only (no content extraction/scraping)",
        tools: &["web_search"],
        includes: &[],
    },
    ToolsetDef {
        name: "vision",
        description: "Image analysis and vision tools",
        tools: &["vision_analyze"],
        includes: &[],
    },
    ToolsetDef {
        name: "image_gen",
        description: "Creative generation tools (images)",
        tools: &["image_generate"],
        includes: &[],
    },
    ToolsetDef {
        name: "cronjob",
        description: "Cronjob management tool - create, list, update, pause, resume, remove, and trigger scheduled tasks",
        tools: &["cronjob_manage"],
        includes: &[],
    },
    ToolsetDef {
        name: "terminal",
        description: "Terminal/command execution and process management tools",
        tools: &["terminal", "process_manage"],
        includes: &[],
    },
    ToolsetDef {
        name: "file",
        description: "File manipulation tools: read, write, patch (with fuzzy matching), and search (content + files)",
        tools: &["read_file", "write_file", "patch", "search_files"],
        includes: &[],
    },
    ToolsetDef {
        name: "debugging",
        description: "Debugging and troubleshooting toolkit",
        tools: &["terminal", "process_manage"],
        includes: &["web", "file"],
    },
    ToolsetDef {
        name: "safe",
        description: "Safe toolkit without terminal access",
        tools: &[],
        includes: &["web", "vision", "image_gen"],
    },
    ToolsetDef {
        name: "discord",
        description: "Discord read and participate tools (fetch messages, search members, create threads)",
        tools: &["discord"],
        includes: &[],
    },
    ToolsetDef {
        name: "discord_admin",
        description: "Discord server management (list channels/roles, pin messages, assign roles)",
        tools: &["discord_admin"],
        includes: &[],
    },
];

/// Toolsets excluded from implicit selection (Python
/// `tools/toolsets.py::_DEFAULT_OFF_TOOLSETS` parity): they
/// select nothing unless the enabled list names them
/// explicitly. Descriptions above are verbatim from the Python
/// `TOOLSETS` entries.
pub const DEFAULT_OFF_TOOLSETS: &[&str] = &["discord", "discord_admin"];

/// Legacy `*_tools` aliases (`tools/toolsets.py:603-613`,
/// `_LEGACY_TOOLSET_MAP`), accepted by `_apply_toolset_selection` even
/// though they are not `TOOLSETS` keys.
pub const LEGACY_TOOLSET_MAP: &[(&str, &[&str])] = &[
    ("web_tools", &["web_search", "web_extract"]),
    ("terminal_tools", &["terminal"]),
    ("vision_tools", &["vision_analyze"]),
    ("image_tools", &["image_generate"]),
    (
        "skills_tools",
        &["skills_list", "skill_view", "skill_manage"],
    ),
    ("cronjob_tools", &["cronjob_manage"]),
    (
        "file_tools",
        &["read_file", "write_file", "patch", "search_files"],
    ),
    ("tts_tools", &["text_to_speech"]),
];

/// Usage block printed at the end of `--list-tools`, verbatim from
/// `run_agent.py:1464-1478` (leading newline included; the Python
/// `print` adds the trailing one).
pub const LIST_TOOLS_USAGE: &str = "\n💡 Usage Examples:\n  # Use predefined toolsets\n  python run_agent.py --enabled_toolsets=research --query='search for Python news'\n  python run_agent.py --enabled_toolsets=development --query='debug this code'\n  python run_agent.py --enabled_toolsets=safe --query='analyze without terminal'\n\n  # Combine multiple toolsets\n  python run_agent.py --enabled_toolsets=web,vision --query='analyze website'\n\n  # Disable toolsets\n  python run_agent.py --disabled_toolsets=terminal --query='no command execution'\n\n  # Run with trajectory saving enabled\n  python run_agent.py --save_trajectories --query='your question here'";

/// Parse a comma-separated toolset flag value: split on `,`, trim each
/// entry, drop empties, de-duplicate preserving first-seen order.
/// Never panics on malformed input.
///
/// Python's `_parse_toolset_arg` (`run_agent.py:1525`) only strips —
/// empties and duplicates survive there; dropping them here is the
/// deliberate divergence noted in the module docs.
pub fn parse_toolsets(raw: &str) -> Vec<String> {
    let mut seen: HashSet<String> = HashSet::new();
    let mut names: Vec<String> = Vec::new();
    for part in raw.split(',') {
        let name = part.trim();
        if name.is_empty() || !seen.insert(name.to_owned()) {
            continue;
        }
        names.push(name.to_owned());
    }
    names
}

/// Mirror Python `_parse_toolset_arg` (`run_agent.py:1521-1527`) at the
/// `Option` boundary: `None` or an empty string means "flag absent"
/// (`None`); anything else is `Some(parse_toolsets(raw))`. Note the
/// Python truthiness edge: whitespace-only input is truthy there and
/// yields `[""]`, whereas here it yields `Some(vec![])` (selects no
/// toolsets when used as `--enabled-toolsets`, no-op as disabled).
pub fn parse_toolset_arg(raw: Option<&str>) -> Option<Vec<String>> {
    let raw = raw.filter(|value| !value.is_empty())?;
    Some(parse_toolsets(raw))
}

/// Parsed `--enabled-toolsets` / `--disabled-toolsets` pair, ready for
/// [`apply_toolset_filters`] / [`list_tools_text`]. `None` per side
/// means the flag was absent (Python `None`, `legacy_cli.py:44-47`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ToolsetFilters {
    pub enabled: Option<Vec<String>>,
    pub disabled: Option<Vec<String>>,
}

impl ToolsetFilters {
    /// Build from the raw clap `Option<String>` values.
    pub fn from_raw(enabled: Option<&str>, disabled: Option<&str>) -> Self {
        Self {
            enabled: parse_toolset_arg(enabled),
            disabled: parse_toolset_arg(disabled),
        }
    }

    /// True when either flag was present.
    pub fn is_present(&self) -> bool {
        self.enabled.is_some() || self.disabled.is_some()
    }
}

/// Format the echo line Python prints for a parsed toolset arg
/// (`run_agent.py:1526`): `{label}: ['name', ...]` with Python list
/// repr quoting. Pure formatting; printing is the caller's job.
pub fn toolset_arg_echo(label: &str, names: &[String]) -> String {
    let quoted: Vec<String> = names.iter().map(|n| python_str_repr(n)).collect();
    format!("{label}: [{}]", quoted.join(", "))
}

fn python_str_repr(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('\'');
    for ch in value.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\'' => out.push_str("\\'"),
            _ => out.push(ch),
        }
    }
    out.push('\'');
    out
}

/// Static definition for a toolset name, if ported in [`TOOLSET_DEFS`].
pub fn toolset_def(name: &str) -> Option<&'static ToolsetDef> {
    TOOLSET_DEFS.iter().find(|def| def.name == name)
}

/// Python `validate_toolset` (`tools/toolsets.py:554-557`) over the
/// ported universe: `all`/`*`, static [`TOOLSET_DEFS`] names, and
/// [`LEGACY_TOOLSET_MAP`] keys. Plugin/MCP/`hermes-*` bundle names are
/// not valid in this port yet (no Rust tools register into them).
pub fn is_known_toolset(name: &str) -> bool {
    name == "all"
        || name == "*"
        || toolset_def(name).is_some()
        || LEGACY_TOOLSET_MAP.iter().any(|(legacy, _)| *legacy == name)
}

/// Resolve one toolset name to the registered tool names it selects,
/// sorted. Mirrors `resolve_toolset` (`tools/toolsets.py:404-451`):
/// direct tools plus recursive `includes`, intersected with
/// `available` (divergence 4 in the module docs). `None` when `name`
/// is not a known toolset. Cycles in `includes` resolve empty for the
/// repeated branch, as Python's visited-set does (`:434-436`).
pub fn resolve_toolset(name: &str, available: &BTreeSet<&str>) -> Option<Vec<String>> {
    let mut visited: HashSet<&str> = HashSet::new();
    resolve_inner(name, available, &mut visited)
}

fn resolve_inner<'a>(
    name: &'a str,
    available: &BTreeSet<&str>,
    visited: &mut HashSet<&'a str>,
) -> Option<Vec<String>> {
    if name == "all" || name == "*" {
        return Some(available.iter().map(|tool| (*tool).to_owned()).collect());
    }
    if !visited.insert(name) {
        return Some(Vec::new());
    }
    if let Some(def) = toolset_def(name) {
        let mut tools: BTreeSet<&str> = def.tools.iter().copied().collect();
        for included in def.includes {
            if let Some(resolved) = resolve_inner(included, available, visited) {
                // `resolved` is already intersected; re-adding by name is
                // safe because every entry is in `available`.
                for tool in resolved {
                    // Leak-free lookup: find the available spelling.
                    if let Some(spelling) = available.iter().find(|a| **a == tool) {
                        tools.insert(spelling);
                    }
                }
            }
        }
        return Some(
            tools
                .into_iter()
                .filter(|tool| available.contains(tool))
                .map(str::to_owned)
                .collect(),
        );
    }
    if let Some((_, tools)) = LEGACY_TOOLSET_MAP
        .iter()
        .find(|(legacy, _)| *legacy == name)
    {
        return Some(
            tools
                .iter()
                .copied()
                .filter(|tool| available.contains(tool))
                .map(str::to_owned)
                .collect(),
        );
    }
    None
}

/// Validate both filter lists against [`is_known_toolset`]. On failure,
/// `Err` carries one Python-shaped line per unknown name
/// (`⚠️  Unknown toolset: {name}`, `tools/toolsets.py:641`), in
/// first-seen order across enabled-then-disabled, de-duplicated,
/// joined with `\n` and no trailing newline.
fn validate_filters(enabled: Option<&[String]>, disabled: Option<&[String]>) -> Result<(), String> {
    let mut unknown: Vec<&str> = Vec::new();
    for list in [enabled, disabled].into_iter().flatten() {
        for name in list {
            if !is_known_toolset(name) && !unknown.contains(&name.as_str()) {
                unknown.push(name.as_str());
            }
        }
    }
    if unknown.is_empty() {
        return Ok(());
    }
    Err(unknown
        .iter()
        .map(|name| format!("⚠️  Unknown toolset: {name}"))
        .collect::<Vec<_>>()
        .join("\n"))
}

/// Tool names selected by a filter pair, sorted — the Rust counterpart
/// of `_select_tool_names` (`tools/toolsets.py:648-669`):
/// - `enabled = Some(list)`: union of each toolset's resolved tools.
///   `Some(vec![])` selects nothing. `all`/`*` expand like `None`
///   (implicit: default-off toolsets stay out); naming a
///   default-off toolset explicitly opts it back in.
/// - `enabled = None`: every registered tool except the tools of
///   [`DEFAULT_OFF_TOOLSETS`] (Python default-off parity:
///   `discord`/`discord_admin` select only on explicit
///   enablement). Python also gates session platforms here; no
///   such gating exists in this port.
/// - `disabled` is always subtracted last, so a tool in a disabled
///   toolset is stripped even when a composite re-enables it
///   (`tools/toolsets.py:663-668`). Python's bundle-non-core special
///   case for `hermes-*` bundles/postures (`:622-635`) is not ported:
///   no bundle defs exist in [`TOOLSET_DEFS`].
///
/// Errors with the [`validate_filters`] text on any unknown name.
pub fn selected_tool_names(
    registry: &HermesToolRegistry,
    enabled: Option<&[String]>,
    disabled: Option<&[String]>,
) -> Result<Vec<String>, String> {
    validate_filters(enabled, disabled)?;
    let specs = registry.list();
    let available: BTreeSet<&str> = specs.iter().map(|spec| spec.name.as_str()).collect();
    // Tools owned by a default-off toolset (resolved against the
    // real registry, so the intersection stays exact): implicit
    // selection (`None`, `all`, `*`) skips them; only an
    // explicit toolset name opts them in.
    let default_off: BTreeSet<String> = DEFAULT_OFF_TOOLSETS
        .iter()
        .filter_map(|name| resolve_toolset(name, &available))
        .flatten()
        .collect();
    let mut selected: BTreeSet<String> = BTreeSet::new();
    match enabled {
        Some(names) => {
            for name in names {
                if name == "all" || name == "*" {
                    selected.extend(
                        available
                            .iter()
                            .map(|tool| (*tool).to_owned())
                            .filter(|tool| !default_off.contains(tool)),
                    );
                } else if let Some(resolved) = resolve_toolset(name, &available) {
                    selected.extend(resolved);
                }
            }
        }
        None => selected.extend(
            available
                .iter()
                .map(|tool| (*tool).to_owned())
                .filter(|tool| !default_off.contains(tool)),
        ),
    }
    if let Some(names) = disabled {
        for name in names {
            if let Some(resolved) = resolve_toolset(name, &available) {
                for tool in resolved {
                    selected.remove(&tool);
                }
            }
        }
    }
    Ok(selected.into_iter().collect())
}

/// Filtered tool specs for a filter pair: [`selected_tool_names`]
/// applied to `registry.list()`, sorted by name (Python
/// `get_definitions` order). Specs carry no handlers — see the module
/// wiring contract for gating `register_*` calls by selected names.
pub fn apply_toolset_filters(
    registry: &HermesToolRegistry,
    enabled: Option<&[String]>,
    disabled: Option<&[String]>,
) -> Result<Vec<ToolSpec>, String> {
    let selected = selected_tool_names(registry, enabled, disabled)?;
    let wanted: HashSet<&str> = selected.iter().map(String::as_str).collect();
    let mut specs: Vec<ToolSpec> = registry
        .list()
        .into_iter()
        .filter(|spec| wanted.contains(spec.name.as_str()))
        .collect();
    specs.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(specs)
}

/// Toolset a tool is listed under (`(from {toolset})` in `--list-tools`,
/// Python `get_toolset_for_tool(tool_name)`, `tools/schemas.py:389-390`).
/// Python stores the registration-time toolset per entry; the Rust
/// registry stores none, so this derives from [`TOOLSET_DEFS`]: first
/// def (table order) listing the tool directly, else first def whose
/// resolved (unintersected, Python-static) tools contain it, else
/// `None`.
pub fn toolset_for_tool(tool_name: &str) -> Option<&'static str> {
    if let Some(def) = TOOLSET_DEFS
        .iter()
        .find(|def| def.tools.contains(&tool_name))
    {
        return Some(def.name);
    }
    let universe: BTreeSet<&str> = TOOLSET_DEFS
        .iter()
        .flat_map(|def| def.tools.iter().copied())
        .collect();
    TOOLSET_DEFS
        .iter()
        .find(|def| {
            resolve_toolset(def.name, &universe)
                .is_some_and(|tools| tools.iter().any(|tool| tool == tool_name))
        })
        .map(|def| def.name)
}

/// `--list-tools` output text, mirroring Python `run_agent.main` +
/// `_print_tool_listing` (`run_agent.py:1578-1581`, `1481-1518`):
/// banner, basic/composite/scenario toolset sections (bucketed by
/// [`BASIC_TOOLSETS`] / [`COMPOSITE_TOOLSETS`] membership, names padded
/// to 15 or 20 columns exactly as Python's f-strings), legacy-toolset
/// availability lines, the sorted individual-tool list with derived
/// toolsets, and [`LIST_TOOLS_USAGE`]. Ends with a single `\n` (the
/// Python `print` terminator); the integrator prints it verbatim and
/// exits 0.
///
/// The listing itself is unfiltered, as in Python; the filter pair is
/// validated first and unknown names error (divergence 3 in the module
/// docs). Resolved lists intersect with registered tools (divergence
/// 4). Toolset rows that resolve to no registered tool are omitted
/// (wave B6-1): a listing must not advertise a toolset whose tools
/// dispatch cannot run in this build. The legacy section groups registered tools by
/// [`toolset_for_tool`] in first-appearance order over the name-sorted
/// tool list, with empty descriptions — Python's registry emits
/// `description: ""` there (`tools/registry.py` `get_available_toolsets`)
/// and orders by its grouping insertion order. Async for signature
/// parity with the integrator's dispatch; the current registry read
/// has no await point.
pub async fn list_tools_text(
    registry: &HermesToolRegistry,
    enabled: Option<&[String]>,
    disabled: Option<&[String]>,
) -> Result<String, String> {
    validate_filters(enabled, disabled)?;
    let specs = registry.list();
    let available: BTreeSet<&str> = specs.iter().map(|spec| spec.name.as_str()).collect();

    let mut basic: Vec<&ToolsetDef> = Vec::new();
    let mut composite: Vec<&ToolsetDef> = Vec::new();
    let mut scenario: Vec<&ToolsetDef> = Vec::new();
    for def in TOOLSET_DEFS {
        if BASIC_TOOLSETS.contains(&def.name) {
            basic.push(def);
        } else if COMPOSITE_TOOLSETS.contains(&def.name) {
            composite.push(def);
        } else {
            scenario.push(def);
        }
    }

    let mut out = String::new();
    out.push_str("🤖 AI Agent with Tool Calling\n");
    out.push_str(&"=".repeat(50));
    out.push('\n');
    out.push_str("📋 Available Tools & Toolsets:\n");
    out.push_str(&"-".repeat(50));
    out.push('\n');

    out.push_str("\n🎯 Predefined Toolsets (New System):\n");
    out.push_str(&"-".repeat(40));
    out.push('\n');

    out.push_str("\n📌 Basic Toolsets:\n");
    for def in &basic {
        let tools = resolve_toolset(def.name, &available).unwrap_or_default();
        if tools.is_empty() {
            continue;
        }
        out.push_str(&format!("  • {:<15} - {}\n", def.name, def.description));
        out.push_str(&format!("    Tools: {}\n", tools.join(", ")));
    }

    out.push_str("\n📂 Composite Toolsets (built from other toolsets):\n");
    for def in &composite {
        let tools = resolve_toolset(def.name, &available).unwrap_or_default();
        if tools.is_empty() {
            continue;
        }
        out.push_str(&format!("  • {:<15} - {}\n", def.name, def.description));
        out.push_str(&format!(
            "    Includes: {}\n",
            if def.includes.is_empty() {
                "none".to_owned()
            } else {
                def.includes.join(", ")
            }
        ));
        out.push_str(&format!("    Total tools: {}\n", tools.len()));
    }

    out.push_str("\n🎭 Scenario-Specific Toolsets:\n");
    for def in &scenario {
        let tools = resolve_toolset(def.name, &available).unwrap_or_default();
        if tools.is_empty() {
            continue;
        }
        out.push_str(&format!("  • {:<20} - {}\n", def.name, def.description));
        out.push_str(&format!("    Total tools: {}\n", tools.len()));
    }

    out.push_str("\n📦 Legacy Toolsets (for backward compatibility):\n");
    let mut group_order: Vec<Option<&'static str>> = Vec::new();
    for spec in &specs {
        let group = toolset_for_tool(&spec.name);
        if !group_order.contains(&group) {
            group_order.push(group);
        }
    }
    for group in group_order {
        let label = group.unwrap_or("None");
        out.push_str(&format!("  ✅ {label}: \n"));
    }

    out.push_str(&format!(
        "\n🔧 Individual Tools ({} available):\n",
        specs.len()
    ));
    for spec in &specs {
        let from = toolset_for_tool(&spec.name).unwrap_or("None");
        out.push_str(&format!("  📌 {} (from {from})\n", spec.name));
    }

    out.push_str(LIST_TOOLS_USAGE);
    out.push('\n');
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The real default registry `main.rs` builds for a chat turn
    /// (`run_one_turn`: `HermesToolRegistry::new()` + `register_file_read()`).
    fn default_registry() -> HermesToolRegistry {
        let registry = HermesToolRegistry::new();
        registry.register_file_read().unwrap();
        registry
    }

    /// Every tool the Rust registry can currently populate: the default
    /// plus the rest of the file family and `terminal`.
    fn full_registry() -> HermesToolRegistry {
        let registry = default_registry();
        registry.register_file_tools().unwrap();
        registry.register_terminal().unwrap();
        registry
    }

    fn names(raw: &str) -> Vec<String> {
        parse_toolsets(raw)
    }

    fn spec_names(specs: &[ToolSpec]) -> Vec<&str> {
        specs.iter().map(|spec| spec.name.as_str()).collect()
    }

    #[test]
    fn cronjob_toolset_def_and_legacy_alias_resolve() {
        // `cronjob` is a real TOOLSETS entry upstream
        // (`tools/toolsets.py:134`); the legacy `cronjob_tools` alias
        // must keep resolving to the same tool.
        assert!(is_known_toolset("cronjob"));
        assert!(is_known_toolset("cronjob_tools"));
        let def = toolset_def("cronjob").expect("cronjob def");
        assert_eq!(def.tools, &["cronjob_manage"]);
        assert_eq!(toolset_for_tool("cronjob_manage"), Some("cronjob"));
        let available: BTreeSet<&str> = ["cronjob_manage", "read_file"].into_iter().collect();
        assert_eq!(
            resolve_toolset("cronjob", &available).expect("resolve cronjob"),
            vec!["cronjob_manage".to_owned()]
        );
        assert_eq!(
            resolve_toolset("cronjob_tools", &available).expect("resolve legacy alias"),
            vec!["cronjob_manage".to_owned()]
        );
        // End-to-end through the filter validator with a registry
        // that actually carries the tool (main.rs registers it
        // unconditionally; here a spec stand-in proves selection).
        let registry = HermesToolRegistry::new();
        registry
            .register_with_handler(
                ToolSpec {
                    name: "cronjob_manage".to_owned(),
                    description: "cron".to_owned(),
                    parameters: serde_json::json!({"type": "object", "properties": {}}),
                },
                hermes_tools::handler_fn(|_| async { Ok(serde_json::Value::Null) }),
            )
            .expect("register stand-in");
        let selected = selected_tool_names(&registry, Some(&["cronjob".to_owned()]), None)
            .expect("enabled=cronjob validates");
        assert_eq!(selected, vec!["cronjob_manage".to_owned()]);
        let selected_legacy =
            selected_tool_names(&registry, Some(&["cronjob_tools".to_owned()]), None)
                .expect("enabled=cronjob_tools validates");
        assert_eq!(selected_legacy, vec!["cronjob_manage".to_owned()]);
    }

    // ---- parse_toolsets matrix ----

    #[test]
    fn parse_empty_and_commas_only() {
        assert_eq!(names(""), Vec::<String>::new());
        assert_eq!(names(","), Vec::<String>::new());
        assert_eq!(names(",,,"), Vec::<String>::new());
        assert_eq!(names("  ,  , "), Vec::<String>::new());
    }

    #[test]
    fn parse_single_and_trimmed() {
        assert_eq!(names("web"), ["web"]);
        assert_eq!(names("  web  "), ["web"]);
        assert_eq!(names("\tweb\n"), ["web"]);
    }

    #[test]
    fn parse_multiple_spaces_empties() {
        assert_eq!(names(" web , vision "), ["web", "vision"]);
        assert_eq!(names("web,,vision,"), ["web", "vision"]);
        assert_eq!(names(",web"), ["web"]);
    }

    #[test]
    fn parse_dedup_preserves_first_seen_order() {
        assert_eq!(names("web,web,web"), ["web"]);
        assert_eq!(names("vision,web,vision"), ["vision", "web"]);
        assert_eq!(names(" web ,web"), ["web"]);
    }

    #[test]
    fn parse_malformed_never_panics() {
        assert_eq!(names("wéb,web"), ["wéb", "web"]);
        assert_eq!(names("a b"), ["a b"]);
        assert_eq!(names(",'\"\\"), ["'\"\\"]);
        let _ = names("\0,\u{1f600}");
    }

    #[test]
    fn parse_toolset_arg_option_boundary() {
        assert_eq!(parse_toolset_arg(None), None);
        assert_eq!(parse_toolset_arg(Some("")), None);
        assert_eq!(parse_toolset_arg(Some("web")), Some(vec!["web".to_owned()]));
        assert_eq!(parse_toolset_arg(Some(",")), Some(Vec::<String>::new()));
        assert_eq!(parse_toolset_arg(Some("  ")), Some(Vec::<String>::new()));
    }

    #[test]
    fn filters_from_raw() {
        let filters = ToolsetFilters::from_raw(Some("file, terminal"), None);
        assert_eq!(
            filters.enabled,
            Some(vec!["file".into(), "terminal".into()])
        );
        assert_eq!(filters.disabled, None);
        assert!(filters.is_present());
        assert!(!ToolsetFilters::from_raw(None, Some("")).is_present());
        assert_eq!(
            ToolsetFilters::default(),
            ToolsetFilters::from_raw(None, None)
        );
    }

    #[test]
    fn echo_matches_python_list_repr() {
        assert_eq!(
            toolset_arg_echo("🎯 Enabled toolsets", &names("web,vision")),
            "🎯 Enabled toolsets: ['web', 'vision']"
        );
        assert_eq!(
            toolset_arg_echo("🚫 Disabled toolsets", &[]),
            "🚫 Disabled toolsets: []"
        );
        assert_eq!(toolset_arg_echo("L", &["a'b".to_owned()]), "L: ['a\\'b']");
    }

    // ---- filter semantics against the full registry (6 tools) ----

    #[test]
    fn neither_filter_selects_all() {
        let registry = full_registry();
        let specs = apply_toolset_filters(&registry, None, None).unwrap();
        assert_eq!(
            spec_names(&specs),
            [
                "patch",
                "process_manage",
                "read_file",
                "search_files",
                "terminal",
                "write_file"
            ]
        );
    }

    #[test]
    fn enabled_only_file_and_terminal() {
        let registry = full_registry();
        let file = apply_toolset_filters(&registry, Some(&names("file")), None).unwrap();
        assert_eq!(
            spec_names(&file),
            ["patch", "read_file", "search_files", "write_file"]
        );
        let terminal = apply_toolset_filters(&registry, Some(&names("terminal")), None).unwrap();
        assert_eq!(spec_names(&terminal), ["process_manage", "terminal"]);
    }

    #[test]
    fn disabled_only_subtracts() {
        let registry = full_registry();
        let no_terminal = apply_toolset_filters(&registry, None, Some(&names("terminal"))).unwrap();
        assert_eq!(
            spec_names(&no_terminal),
            ["patch", "read_file", "search_files", "write_file"]
        );
        let only_terminal = apply_toolset_filters(&registry, None, Some(&names("file"))).unwrap();
        assert_eq!(spec_names(&only_terminal), ["process_manage", "terminal"]);
    }

    #[test]
    fn disabled_subtracted_last_even_over_composite() {
        let registry = full_registry();
        // `debugging` includes `file` + `terminal`; disabling `file`
        // after enabling the composite leaves only the terminal
        // toolset's tools (tools/toolsets.py:663-668).
        let specs =
            apply_toolset_filters(&registry, Some(&names("debugging")), Some(&names("file")))
                .unwrap();
        assert_eq!(spec_names(&specs), ["process_manage", "terminal"]);
    }

    #[test]
    fn wildcards_and_legacy_aliases() {
        let registry = full_registry();
        for raw in ["all", "*"] {
            let specs = apply_toolset_filters(&registry, Some(&names(raw)), None).unwrap();
            assert_eq!(specs.len(), 6, "{raw}");
        }
        let legacy = apply_toolset_filters(&registry, Some(&names("file_tools")), None).unwrap();
        assert_eq!(
            spec_names(&legacy),
            ["patch", "read_file", "search_files", "write_file"]
        );
        let legacy_terminal =
            apply_toolset_filters(&registry, Some(&names("terminal_tools")), None).unwrap();
        assert_eq!(spec_names(&legacy_terminal), ["terminal"]);
    }

    #[test]
    fn safe_is_known_but_resolves_empty_without_web_vision_tools() {
        let registry = full_registry();
        let specs = apply_toolset_filters(&registry, Some(&names("safe")), None).unwrap();
        assert!(specs.is_empty());
        let web = apply_toolset_filters(&registry, Some(&names("web")), None).unwrap();
        assert!(web.is_empty());
    }

    #[test]
    fn empty_enabled_selects_nothing_empty_disabled_is_noop() {
        let registry = full_registry();
        let specs = apply_toolset_filters(&registry, Some(&[]), None).unwrap();
        assert!(specs.is_empty());
        let specs = apply_toolset_filters(&registry, None, Some(&[])).unwrap();
        assert_eq!(specs.len(), 6);
        let selected = selected_tool_names(&registry, Some(&[]), None).unwrap();
        assert!(selected.is_empty());
    }

    #[test]
    fn unknown_enabled_errors_with_python_line() {
        let registry = full_registry();
        let err = apply_toolset_filters(&registry, Some(&names("nope")), None).unwrap_err();
        assert_eq!(err, "⚠️  Unknown toolset: nope");
    }

    #[test]
    fn unknown_disabled_errors_with_python_line() {
        let registry = full_registry();
        let err = apply_toolset_filters(&registry, None, Some(&names("bogus"))).unwrap_err();
        assert_eq!(err, "⚠️  Unknown toolset: bogus");
    }

    #[test]
    fn multiple_unknowns_one_line_each_in_order() {
        let registry = full_registry();
        let err =
            apply_toolset_filters(&registry, Some(&names("x,y")), Some(&names("z,x"))).unwrap_err();
        assert_eq!(
            err,
            "⚠️  Unknown toolset: x\n⚠️  Unknown toolset: y\n⚠️  Unknown toolset: z"
        );
    }

    #[test]
    fn python_only_toolset_names_are_unknown_here() {
        // Documented gap: no Rust tools register into these yet.
        for raw in ["browser", "skills", "memory", "hermes-cli", "research"] {
            assert!(!is_known_toolset(raw), "{raw}");
        }
        for raw in [
            "web",
            "terminal",
            "vision",
            "file",
            "safe",
            "debugging",
            "all",
            "*",
            "file_tools",
            "terminal_tools",
        ] {
            assert!(is_known_toolset(raw), "{raw}");
        }
    }

    #[test]
    fn toolset_for_tool_derivation() {
        assert_eq!(toolset_for_tool("read_file"), Some("file"));
        assert_eq!(toolset_for_tool("write_file"), Some("file"));
        assert_eq!(toolset_for_tool("patch"), Some("file"));
        assert_eq!(toolset_for_tool("search_files"), Some("file"));
        assert_eq!(toolset_for_tool("terminal"), Some("terminal"));
        assert_eq!(toolset_for_tool("web_search"), Some("web"));
        assert_eq!(toolset_for_tool("no_such_tool"), None);
    }

    // ---- list_tools_text ----

    #[tokio::test]
    async fn list_tools_snapshot_default_registry() {
        let registry = default_registry();
        let text = list_tools_text(&registry, None, None).await.unwrap();
        let expected = concat!(
            "🤖 AI Agent with Tool Calling\n",
            "==================================================\n",
            "📋 Available Tools & Toolsets:\n",
            "--------------------------------------------------\n",
            "\n🎯 Predefined Toolsets (New System):\n",
            "----------------------------------------\n",
            // Wave B6-1: toolsets resolving to no registered tool
            // (web, vision, terminal, search, image_gen, cronjob,
            // safe against this registry) are omitted entirely —
            // the listing must not advertise what dispatch cannot
            // run.
            "\n📌 Basic Toolsets:\n",
            "\n📂 Composite Toolsets (built from other toolsets):\n",
            "\n🎭 Scenario-Specific Toolsets:\n",
            "  • file                 - File manipulation tools: read, write, patch (with fuzzy matching), and search (content + files)\n",
            "    Total tools: 1\n",
            "  • debugging            - Debugging and troubleshooting toolkit\n",
            "    Total tools: 1\n",
            "\n📦 Legacy Toolsets (for backward compatibility):\n",
            "  ✅ file: \n",
            "\n🔧 Individual Tools (1 available):\n",
            "  📌 read_file (from file)\n",
        );
        let expected = format!("{expected}{LIST_TOOLS_USAGE}\n");
        assert_eq!(text, expected);
    }

    #[tokio::test]
    async fn list_tools_full_registry_every_tool_appears() {
        let registry = full_registry();
        let text = list_tools_text(&registry, None, None).await.unwrap();
        assert!(
            text.contains("🔧 Individual Tools (6 available):"),
            "{text}"
        );
        for tool in [
            "patch",
            "process_manage",
            "read_file",
            "search_files",
            "terminal",
            "write_file",
        ] {
            assert!(
                text.contains(&format!("  📌 {tool} (from ")),
                "missing individual line for {tool}:\n{text}"
            );
        }
        assert!(text.contains("  📌 terminal (from terminal)\n"), "{text}");
        assert!(
            text.contains("  📌 process_manage (from terminal)\n"),
            "{text}"
        );
        assert!(text.contains("  📌 patch (from file)\n"), "{text}");
        assert!(
            text.contains("    Tools: process_manage, terminal\n"),
            "{text}"
        );
        assert!(text.contains("    Total tools: 4\n"), "{text}");
        // `debugging` resolves file (4) + terminal (2) in the full registry.
        assert!(text.contains("    Total tools: 6\n"), "{text}");
        assert!(
            text.ends_with(
                "python run_agent.py --save_trajectories --query='your question here'\n"
            ),
            "{text}"
        );
    }

    #[tokio::test]
    async fn list_tools_valid_filters_do_not_filter_listing() {
        let registry = full_registry();
        let unfiltered = list_tools_text(&registry, None, None).await.unwrap();
        let filtered = list_tools_text(&registry, Some(&names("file")), None)
            .await
            .unwrap();
        assert_eq!(filtered, unfiltered);
    }

    #[tokio::test]
    async fn list_tools_unknown_toolset_errors() {
        let registry = default_registry();
        let err = list_tools_text(&registry, Some(&names("nope")), None)
            .await
            .unwrap_err();
        assert_eq!(err, "⚠️  Unknown toolset: nope");
        let err = list_tools_text(&registry, None, Some(&names("bogus")))
            .await
            .unwrap_err();
        assert_eq!(err, "⚠️  Unknown toolset: bogus");
    }

    #[test]
    fn discord_toolsets_intersect_registered_actions() {
        // T4: `discord` + `discord_admin` are known toolsets with
        // the Python descriptions (`tools/toolsets.py:184-185`),
        // but default-off (`_DEFAULT_OFF_TOOLSETS` parity): an
        // absent enablement selects neither, even when the real
        // registry carries both tools.
        assert!(is_known_toolset("discord"));
        assert!(is_known_toolset("discord_admin"));
        assert_eq!(
            toolset_def("discord").expect("discord def").description,
            "Discord read and participate tools (fetch messages, search members, create threads)"
        );
        assert_eq!(
            toolset_def("discord_admin")
                .expect("discord_admin def")
                .description,
            "Discord server management (list channels/roles, pin messages, assign roles)"
        );
        let registry = HermesToolRegistry::new();
        for name in ["discord", "discord_admin", "read_file"] {
            registry
                .register_with_handler(
                    ToolSpec {
                        name: name.to_owned(),
                        description: format!("{name} stand-in"),
                        parameters: serde_json::json!({"type": "object", "properties": {}}),
                    },
                    hermes_tools::handler_fn(|_| async { Ok(serde_json::Value::Null) }),
                )
                .expect("register stand-in");
        }
        // Default-off absent: neither Discord name is selected.
        let selected = selected_tool_names(&registry, None, None).expect("no filters validate");
        assert_eq!(selected, vec!["read_file".to_owned()]);
        // Explicitly enabled: registered names resolve; the
        // intersection with the real registry stays exact.
        let selected = selected_tool_names(&registry, Some(&["discord".to_owned()]), None)
            .expect("enabled=discord validates");
        assert_eq!(selected, vec!["discord".to_owned()]);
        let selected = selected_tool_names(&registry, Some(&["discord_admin".to_owned()]), None)
            .expect("enabled=discord_admin validates");
        assert_eq!(selected, vec!["discord_admin".to_owned()]);
        let selected = selected_tool_names(
            &registry,
            Some(&["discord".to_owned(), "discord_admin".to_owned()]),
            Some(&["discord".to_owned()]),
        )
        .expect("disabled subtracts last");
        assert_eq!(selected, vec!["discord_admin".to_owned()]);
        // Intersection: enabling a Discord toolset the registry
        // does not carry selects nothing (no phantom tools).
        let bare = HermesToolRegistry::new();
        bare.register_file_read().unwrap();
        let selected = selected_tool_names(&bare, Some(&["discord".to_owned()]), None)
            .expect("enabled=discord validates");
        assert!(selected.is_empty());
    }

    #[tokio::test]
    async fn list_tools_empty_registry_is_well_formed() {
        let registry = HermesToolRegistry::new();
        let text = list_tools_text(&registry, None, None).await.unwrap();
        assert!(
            text.contains("🔧 Individual Tools (0 available):"),
            "{text}"
        );
        assert!(
            text.contains("📦 Legacy Toolsets (for backward compatibility):\n"),
            "{text}"
        );
        assert!(!text.contains("  📌 "), "{text}");
        assert!(text.ends_with('\n') && !text.ends_with("\n\n"), "{text:?}");
    }
}
