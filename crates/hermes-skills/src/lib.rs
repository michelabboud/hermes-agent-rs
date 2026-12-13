//! Skills manager core for the Hermes Rust port (Wave 2, package W2-G).
//!
//! Ports the Python skills discovery/index, slash + bundle resolution,
//! scanner guard, usage ledger, and bundled-manifest hashing
//! (`agent/skill_utils.py`, `agent/skill_commands.py`,
//! `agent/skill_bundles.py`, `tools/skill_usage.py`,
//! `tools/skills_sync.py`) into one owns-its-files crate: this crate's only
//! persistent state is the injected usage-ledger JSON path and the injected
//! manifest path under the profile skills dir. It never opens any other
//! component's database.
//!
//! The secret-scan surface is the frozen F2a contract: [`SecretScanner`] is
//! defined here exactly as `{ScanFinding { kind, start, end },
//! SecretScanner::scan_text / redact_text}` so `hermes-security` can
//! implement it later; until then callers inject any `Arc<dyn SecretScanner>`
//! (tests use a fake). Skill loading fails closed when a scanner is present
//! and reports findings.
//!
//! [`SkillsManager::discover`] mirrors Python's catalog scan
//! (parsed first 4000 chars are *not* used; the whole file is read so the
//! body is available verbatim — frontmatter is still parsed from the fence
//! block only). Deviation: Python falls back to key:value line splitting on
//! malformed YAML inside `parse_frontmatter`; here [`parse_frontmatter`] is
//! strict and returns [`SkillsError::MalformedFrontmatter`], while discovery
//! applies the Python line-split fallback leniently and records the file in
//! [`DiscoveryReport::skipped`] only when no name can be resolved at all.

pub mod audit;
pub mod backup;
pub mod bundles;
pub mod curator;
pub mod discovery;
pub mod ledger;
pub mod manage;
pub mod manifest;
#[path = "../../hermes-context/src/profile_file_lock.rs"]
mod profile_file_lock;
pub mod tar;
#[cfg(feature = "watch")]
pub mod watch;

use std::path::{Path, PathBuf};
use std::sync::Arc;

pub use audit::{AuditEntry, append_audit, audit_path, capture_hashes, list_audit};
pub use backup::{
    DEFAULT_BACKUP_KEEP, LEGACY_SNAPSHOT_ARCHIVE_NAME, RollbackOutcome, SNAPSHOT_ARCHIVE_NAME,
    SnapshotInfo, backups_root, list_snapshots, restore_single_skill, rollback_snapshot,
    snapshot_id, snapshot_skills,
};
pub use bundles::{Bundle, BundleLoad, load_bundle_file, load_bundles, resolve_bundle};
pub use curator::{
    AppliedConsolidation, CONSOLIDATION_MANIFEST_NAME, CURATOR_STAGING_DIR_NAME,
    ConsolidationCandidate, ConsolidationForkRequest, ConsolidationForkRunner,
    ConsolidationOutcome, ConsolidationProposal, CuratorStaging, ForkCandidate,
    ForkConsolidationOutcome, PruningProposal, RefusedProposal, TransitionCounts,
    TransitionOutcome, apply_automatic_transitions, apply_consolidations, archive_skill_dir,
    build_consolidation_prompt, build_fork_prompt, curator_staging_root, ensure_path_within_roots,
    ensure_path_within_staging, parse_consolidation_proposals, proposals_from_staging,
    run_consolidation_fork,
};
pub use discovery::{
    DiscoveryReport, RootTier, SkillEntry, SkillRoot, discover_skills, parse_frontmatter,
    parse_skill_file, slugify,
};
pub use ledger::{UsageLedger, UsageRecord};
pub use manage::{
    BATCH_MAX_OPS, BATCHABLE_ACTIONS, DEFAULT_SKILL_DESC_LIMIT, ESSENTIAL_SKILLS,
    MAX_DESCRIPTION_LENGTH, MAX_NAME_LENGTH, MAX_SKILL_CONTENT_CHARS, MAX_SKILL_FILE_BYTES,
    ManageContext, ManageOp, PATCH_EITHER_OR, PATCH_NEEDS_NEW_STRING, PATCH_NEEDS_OLD_STRING,
    apply_manage_batch, apply_manage_op, available_skill_files, find_skill,
    has_traversal_component, op_shape_error, resolve_skill_entry_in_roots,
    resolve_skill_file_in_roots, resolve_within_skill_dir, skill_lookup_path_error,
    validate_file_path,
};
pub use manifest::{
    Manifest, dir_hash, file_md5_hex, is_runtime_cache, verify_dir_hash, verify_file_md5,
};
#[cfg(feature = "watch")]
pub use watch::{SkillChange, watch_skill_roots};

/// Frozen F2a scan contract types, owned solely by `hermes-security`
/// (re-exported here so existing `hermes_skills::{SecretScanner,
/// ScanFinding}` paths keep working with the single real types).
pub use hermes_security::{ScanFinding, SecretScanner};

/// Errors returned by this crate. No function panics on malformed input.
#[derive(Debug, thiserror::Error)]
pub enum SkillsError {
    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("malformed frontmatter in {path}: {detail}")]
    MalformedFrontmatter { path: PathBuf, detail: String },
    #[error("malformed YAML in {path}: {detail}")]
    MalformedYaml { path: PathBuf, detail: String },
    #[error("skill not found: {0}")]
    NotFound(String),
    #[error("bundle not found: {0}")]
    BundleNotFound(String),
    #[error("skill content blocked by scanner ({count} finding(s)): {kinds:?}")]
    BlockedByScanner {
        name: String,
        count: usize,
        kinds: Vec<String>,
    },
    #[error("corrupt ledger at {path}: {detail}")]
    CorruptLedger { path: PathBuf, detail: String },
    #[error("corrupt manifest at {path}: {detail}")]
    CorruptManifest { path: PathBuf, detail: String },
    #[error("invalid bundle {path}: {detail}")]
    InvalidBundle { path: PathBuf, detail: String },
    #[error("watcher error: {0}")]
    Watch(String),
}

pub(crate) fn io_err(path: &Path, source: std::io::Error) -> SkillsError {
    SkillsError::Io {
        path: path.to_path_buf(),
        source,
    }
}

/// Atomic write via a tempfile in the same directory + persist (rename),
/// mirroring Python `utils.atomic_write_text`.
pub(crate) fn atomic_write(path: &Path, data: &[u8]) -> Result<(), SkillsError> {
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(dir).map_err(|e| io_err(dir, e))?;
    let mut tmp = tempfile::NamedTempFile::new_in(dir).map_err(|e| io_err(dir, e))?;
    use std::io::Write;
    tmp.write_all(data).map_err(|e| io_err(path, e))?;
    tmp.persist(path).map_err(|e| io_err(path, e.error))?;
    Ok(())
}

/// Skills manager: a discovered catalog plus bundles, an optional scanner
/// guard, and the usage ledger. Construct via [`SkillsManager::discover`]
/// (scan) or [`SkillsManager::new`] (pre-built catalog, e.g. in tests).
pub struct SkillsManager {
    entries: Vec<SkillEntry>,
    bundles: Vec<Bundle>,
    scanner: Option<Arc<dyn SecretScanner>>,
    ledger: Option<UsageLedger>,
}

impl SkillsManager {
    /// Build from an already-discovered catalog. `ledger_path`, when given,
    /// is this crate's own `.usage.json` path under the profile skills dir.
    pub fn new(
        entries: Vec<SkillEntry>,
        bundles: Vec<Bundle>,
        scanner: Option<Arc<dyn SecretScanner>>,
        ledger_path: Option<&Path>,
    ) -> Result<Self, SkillsError> {
        let ledger = match ledger_path {
            Some(p) => Some(UsageLedger::load(p)?),
            None => None,
        };
        Ok(Self {
            entries,
            bundles,
            scanner,
            ledger,
        })
    }

    /// Discover skills under `roots` and bundles under `bundles_dir`
    /// (missing dirs are empty, matching Python).
    pub fn discover(
        roots: &[SkillRoot],
        bundles_dir: &Path,
        scanner: Option<Arc<dyn SecretScanner>>,
        ledger_path: Option<&Path>,
    ) -> Result<(Self, DiscoveryReport), SkillsError> {
        let report = discover_skills(roots)?;
        let bundles = load_bundles(bundles_dir);
        let mgr = Self::new(report.entries.clone(), bundles, scanner, ledger_path)?;
        Ok((mgr, report))
    }

    /// The sorted catalog (by name, then path).
    pub fn entries(&self) -> &[SkillEntry] {
        &self.entries
    }

    pub fn bundles(&self) -> &[Bundle] {
        &self.bundles
    }

    pub fn ledger_mut(&mut self) -> Option<&mut UsageLedger> {
        self.ledger.as_mut()
    }

    /// Resolve a slash key (with or without leading `/`, `_` and `-`
    /// equivalent) to a skill entry. Bundles win over same-slug skills, as
    /// in Python slash dispatch.
    pub fn resolve_slash(&self, key: &str) -> Option<SlashTarget<'_>> {
        if let Some(b) = resolve_bundle(&self.bundles, key) {
            return Some(SlashTarget::Bundle(b));
        }
        self.entries()
            .iter()
            .find(|e| discovery::entry_matches_key(e, key))
            .map(SlashTarget::Skill)
    }

    /// Scan one skill's body text with the injected scanner (empty when no
    /// scanner is configured).
    pub fn scan_skill_body(&self, entry: &SkillEntry) -> Result<Vec<ScanFinding>, SkillsError> {
        let Some(scanner) = &self.scanner else {
            return Ok(Vec::new());
        };
        let parsed = discovery::parse_skill_file(&entry.path)?;
        Ok(scanner.scan_text(&parsed.body))
    }

    /// Load a skill's body text by name/slug. Fails closed
    /// ([`SkillsError::BlockedByScanner`]) when a configured scanner reports
    /// findings in the body.
    pub fn load_skill_body(&self, name: &str) -> Result<String, SkillsError> {
        let entry = self
            .entries()
            .iter()
            .find(|e| discovery::entry_matches_key(e, name))
            .ok_or_else(|| SkillsError::NotFound(name.to_string()))?;
        let parsed = discovery::parse_skill_file(&entry.path)?;
        if let Some(scanner) = &self.scanner {
            let findings = scanner.scan_text(&parsed.body);
            if !findings.is_empty() {
                return Err(SkillsError::BlockedByScanner {
                    name: entry.name.clone(),
                    count: findings.len(),
                    kinds: findings.iter().map(|f| f.kind.clone()).collect(),
                });
            }
        }
        Ok(parsed.body)
    }

    /// Load every member of a bundle in declared order, skipping (and
    /// reporting) members that are missing or scanner-blocked. Returns the
    /// joined scaffold text, loaded member names, and missing names.
    pub fn load_bundle(&self, key: &str) -> Result<BundleLoad, SkillsError> {
        let bundle = resolve_bundle(&self.bundles, key)
            .ok_or_else(|| SkillsError::BundleNotFound(key.to_string()))?;
        let mut load = BundleLoad {
            bundle_name: bundle.name.clone(),
            loaded: Vec::new(),
            missing: Vec::new(),
            text: String::new(),
        };
        let mut parts: Vec<String> = Vec::new();
        for member in &bundle.skills {
            match self.load_skill_body(member) {
                Ok(body) => {
                    load.loaded.push(member.clone());
                    parts.push(format!("[Skill: {member}]\n{body}"));
                }
                Err(_) => load.missing.push(member.clone()),
            }
        }
        load.text = parts.join("\n\n");
        if let Some(instruction) = &bundle.instruction {
            if !load.text.is_empty() {
                load.text.push_str("\n\n");
            }
            load.text
                .push_str(&format!("Bundle instruction: {instruction}"));
        }
        Ok(load)
    }
}

/// What a slash key resolved to. Bundles are checked first.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SlashTarget<'a> {
    Skill(&'a SkillEntry),
    Bundle(&'a Bundle),
}
