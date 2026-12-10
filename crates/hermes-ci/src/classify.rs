//! Changed-file classifier: maps a diff's paths to the crates and
//! test shards that must run.
//!
//! Rust port of the lane-routing idea in upstream
//! `scripts/ci/classify_changes.py` (see `docs/slices/15-tests-ci-build-devflows.md`),
//! reshaped for a crate workspace: instead of boolean lanes it
//! returns the affected crate set (changed crates plus their
//! transitive dependents) and the test shards those crates belong
//! to. The rules are data-driven via [`ClassifierConfig`] so the
//! integrator can amend the map without touching code.
//!
//! Contract — *fail open, never closed* (same as upstream):
//!
//! - An empty diff, a root-manifest change (`Cargo.toml`,
//!   `Cargo.lock`, `rust-toolchain.toml`, `VERSION`), any
//!   `.github/` change, an unknown crate directory, or any other
//!   unrecognized path selects *everything*: CI may run a lane it
//!   did not need, but must never skip one a change could break.
//! - Docs-only diffs (everything under `docs/`, or any `*.md`
//!   file) select *nothing*: no crate, no shard, no guards.
//! - A file under `crates/<name>/` selects that crate, every
//!   crate that transitively depends on it, and their shards.

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};

use serde::{Deserialize, Serialize};

/// One workspace crate and the test shard that runs it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CrateInfo {
    pub name: String,
    pub shard: String,
}

/// Data-driven rules for [`classify`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClassifierConfig {
    /// Every workspace crate and its test shard.
    pub crates: Vec<CrateInfo>,
    /// `(dependent, dependency)` pairs: the dependent breaks (or
    /// must at least re-test) when the dependency changes.
    pub dependents: Vec<(String, String)>,
    /// Repo-root files whose change can affect the whole build.
    pub root_manifests: Vec<String>,
    /// Path prefixes whose change can affect how CI itself runs.
    pub everything_prefixes: Vec<String>,
    /// Path prefixes that are prose only.
    pub docs_prefixes: Vec<String>,
}

/// The outcome of classifying one diff.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Classification {
    /// Crates whose tests must run, sorted. Empty when `run_everything`.
    pub affected_crates: Vec<String>,
    /// Test shards covering [`Classification::affected_crates`],
    /// sorted. Empty when nothing runs; when `run_everything`,
    /// every configured shard.
    pub affected_shards: Vec<String>,
    /// True when the diff forces the full suite (fail-open cases).
    pub run_everything: bool,
    /// True when the cheap repo guards should run: any code or
    /// config change, i.e. anything except a docs-only diff.
    pub run_guards: bool,
    /// Crates named directly by the diff, before dependent closure.
    pub changed_crates: Vec<String>,
}

fn info(name: &str, shard: &str) -> CrateInfo {
    CrateInfo {
        name: name.to_owned(),
        shard: shard.to_owned(),
    }
}

fn edge(dependent: &str, dependency: &str) -> (String, String) {
    (dependent.to_owned(), dependency.to_owned())
}

impl ClassifierConfig {
    /// The workspace map as merged at Wave 4 (34 crates) plus this
    /// crate. Shards group crates by layer so a foundation change
    /// widens to its layer's consumers' shards rather than to all.
    /// Edges were read from the sibling `Cargo.toml` dependency
    /// sections at Wave 4 merge; over-inclusion is the safe
    /// direction (fail open).
    pub fn default_config() -> Self {
        let crates = vec![
            info("hermes-yaml", "foundation"),
            info("hermes-home", "foundation"),
            info("hermes-session-rules", "foundation"),
            info("hermes-contracts", "foundation"),
            info("hermes-config", "config-secrets"),
            info("hermes-secrets", "config-secrets"),
            info("hermes-security", "config-secrets"),
            info("hermes-store", "core"),
            info("hermes-llm", "core"),
            info("hermes-providers", "core"),
            info("hermes-agent", "core"),
            info("hermes-tools", "core"),
            info("hermes-context", "core"),
            info("hermes-cli", "core"),
            info("hermes-observe", "observe"),
            info("hermes-gateway", "gateway"),
            info("hermes-telegram", "gateway"),
            info("hermes-discord", "gateway"),
            info("hermes-slack", "gateway"),
            info("hermes-matrix", "gateway"),
            info("hermes-platforms", "gateway"),
            info("hermes-tui-gateway", "gateway"),
            info("hermes-acp", "gateway"),
            info("hermes-daemon", "gateway"),
            info("hermes-skills", "extensions"),
            info("hermes-cron", "extensions"),
            info("hermes-extensions", "extensions"),
            info("hermes-lsp", "extensions"),
            info("hermes-goals", "extensions"),
            info("hermes-kanban", "extensions"),
            info("hermes-bots", "extensions"),
            info("hermes-browser", "extensions"),
            info("hermes-media", "extensions"),
            info("hermes-pm", "extensions"),
            info("hermes-ci", "ci"),
        ];
        let dependents = vec![
            edge("hermes-agent", "hermes-contracts"),
            edge("hermes-agent", "hermes-llm"),
            edge("hermes-cli", "hermes-agent"),
            edge("hermes-cli", "hermes-context"),
            edge("hermes-cli", "hermes-contracts"),
            edge("hermes-cli", "hermes-home"),
            edge("hermes-cli", "hermes-llm"),
            edge("hermes-cli", "hermes-store"),
            edge("hermes-cli", "hermes-tools"),
            edge("hermes-config", "hermes-yaml"),
            edge("hermes-context", "hermes-contracts"),
            edge("hermes-cron", "hermes-contracts"),
            edge("hermes-gateway", "hermes-contracts"),
            edge("hermes-gateway", "hermes-store"),
            edge("hermes-goals", "hermes-session-rules"),
            edge("hermes-providers", "hermes-contracts"),
            edge("hermes-providers", "hermes-llm"),
            edge("hermes-skills", "hermes-security"),
            edge("hermes-skills", "hermes-yaml"),
            edge("hermes-store", "hermes-contracts"),
            edge("hermes-tools", "hermes-contracts"),
            edge("hermes-acp", "hermes-contracts"),
            edge("hermes-bots", "hermes-gateway"),
            edge("hermes-daemon", "hermes-gateway"),
            edge("hermes-daemon", "hermes-home"),
            edge("hermes-discord", "hermes-gateway"),
            edge("hermes-matrix", "hermes-gateway"),
            edge("hermes-matrix", "hermes-store"),
            edge("hermes-platforms", "hermes-gateway"),
            edge("hermes-slack", "hermes-gateway"),
            edge("hermes-telegram", "hermes-gateway"),
        ];
        Self {
            crates,
            dependents,
            root_manifests: vec![
                "Cargo.toml".to_owned(),
                "Cargo.lock".to_owned(),
                "rust-toolchain.toml".to_owned(),
                "VERSION".to_owned(),
            ],
            everything_prefixes: vec![".github/".to_owned()],
            docs_prefixes: vec!["docs/".to_owned()],
        }
    }

    fn crate_names(&self) -> HashSet<&str> {
        self.crates.iter().map(|c| c.name.as_str()).collect()
    }

    fn shard_of(&self, name: &str) -> Option<&str> {
        self.crates
            .iter()
            .find(|c| c.name == name)
            .map(|c| c.shard.as_str())
    }

    /// Reverse edge map: dependency -> its direct dependents.
    fn reverse_edges(&self) -> HashMap<String, Vec<String>> {
        let mut map: HashMap<String, Vec<String>> = HashMap::new();
        for (dependent, dependency) in &self.dependents {
            map.entry(dependency.clone())
                .or_default()
                .push(dependent.clone());
        }
        map
    }
}

/// Normalize one changed path: trim whitespace, unify separators
/// to `/`, and drop a leading `./` or `/`.
fn normalize(path: &str) -> String {
    let unified = path.trim().replace('\\', "/");
    let stripped = unified
        .strip_prefix("./")
        .unwrap_or(unified.as_str())
        .trim_start_matches('/');
    stripped.to_owned()
}

/// Classify a diff. See the module docs for the fail-open rules.
pub fn classify(config: &ClassifierConfig, changed_files: &[String]) -> Classification {
    let known = config.crate_names();
    let mut changed: BTreeSet<String> = BTreeSet::new();
    let mut everything = changed_files.is_empty();

    for raw in changed_files {
        let path = normalize(raw);
        if path.is_empty() {
            continue;
        }
        if config.root_manifests.iter().any(|m| m == &path) {
            everything = true;
            continue;
        }
        if config
            .everything_prefixes
            .iter()
            .any(|p| path.starts_with(p.as_str()))
        {
            everything = true;
            continue;
        }
        // Repo-root CI tool configs belong to this crate's shard.
        if matches!(
            path.as_str(),
            "deny.toml" | "audit.toml" | ".config/nextest.toml"
        ) {
            if known.contains("hermes-ci") {
                changed.insert("hermes-ci".to_owned());
            } else {
                everything = true;
            }
            continue;
        }
        let is_docs = config
            .docs_prefixes
            .iter()
            .any(|p| path.starts_with(p.as_str()))
            || path.to_ascii_lowercase().ends_with(".md");
        if is_docs {
            continue;
        }
        if let Some(rest) = path.strip_prefix("crates/") {
            let name = rest.split('/').next().unwrap_or("");
            if known.contains(name) {
                changed.insert(name.to_owned());
            } else {
                // A crate directory the map does not know: fail open.
                everything = true;
            }
            continue;
        }
        // Anything else is unrecognized here: fail open rather
        // than guess that it cannot break a lane.
        everything = true;
    }

    if everything {
        let shards: BTreeSet<String> = config.crates.iter().map(|c| c.shard.clone()).collect();
        return Classification {
            affected_crates: Vec::new(),
            affected_shards: shards.into_iter().collect(),
            run_everything: true,
            run_guards: true,
            changed_crates: changed.into_iter().collect(),
        };
    }

    // Transitive dependent closure from the changed crates.
    let reverse = config.reverse_edges();
    let mut affected: BTreeSet<String> = changed.iter().cloned().collect();
    let mut queue: VecDeque<String> = changed.iter().cloned().collect();
    while let Some(current) = queue.pop_front() {
        if let Some(deps) = reverse.get(&current) {
            for dep in deps {
                if affected.insert(dep.clone()) {
                    queue.push_back(dep.clone());
                }
            }
        }
    }

    let shards: BTreeSet<String> = affected
        .iter()
        .filter_map(|name| config.shard_of(name).map(str::to_owned))
        .collect();
    Classification {
        run_guards: !affected.is_empty(),
        affected_crates: affected.into_iter().collect(),
        affected_shards: shards.into_iter().collect(),
        run_everything: false,
        changed_crates: changed.into_iter().collect(),
    }
}
