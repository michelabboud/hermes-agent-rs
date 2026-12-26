//! Desktop catalog host binding (plan 08 C6b): connects
//! `hermes_tools::connections::catalog_manager::CatalogHost` to the
//! daemon's reviewed plugin catalog installer, local skills hub search,
//! `hermes_skills` + `RegexSecretScanner` scan path, and an
//! authenticated desktop chat approval hook.
//!
//! Security & honesty invariants:
//! - Only eligible desktop chat sessions with a non-empty `session_id`
//!   and an approval hook receive a [`DesktopCatalogHost`]; every other
//!   surface gets `None`, preserving C6's exact `NOT_HERE` guidance with
//!   zero installs.
//! - Every approval card is transmitted as a `connection.request`
//!   payload carrying `op_id`, `seq`, `deadline_at`,
//!   `timeout_seconds: 600.0`, `targets`, and optional `tool_call_id`.
//! - Every answer must match the stamped `session_id`, `op_id`, and
//!   current `seq`; stale or mismatched answers are rejected with zero
//!   side effects.
//! - Only explicitly approved rows install, using the reviewed catalog
//!   pin (40-hex commit SHA) and atomic publish. Duplicate conflicting
//!   entries in one answer fail closed (denial wins). Unapproved or
//!   denied rows are marked `"skipped"`.
//! - Target profile selection is stamped on the session; an answer may
//!   never redirect an install into another profile home.
//! - After at least one row commits `"installed"`, the optional
//!   [`CatalogCommitNotifier`] fires so the in-profile tool/skill view
//!   refreshes.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;
use hermes_security::{RegexSecretScanner, SecretScanner};
use hermes_skills::discovery::{discover_skills, entry_matches_key, parse_skill_file, slugify};
use hermes_skills::manage::skill_lookup_path_error;
use hermes_skills::{RootTier, SkillEntry, SkillRoot, SkillsManager};
use hermes_tools::connections::catalog_manager::{CatalogHost, SEARCH_LIMIT};
use serde_json::{Map, Value, json};

use crate::dashboard_api::{self, DashboardState};

/// Upstream `ConnectionOperation` deadline (`OPERATION_DEADLINE_SECONDS`).
pub const OPERATION_DEADLINE_SECONDS: f64 = 600.0;
/// Upstream desktop RPC method emitted for a catalog approval card.
pub const CONNECTION_REQUEST_METHOD: &str = "connection.request";
/// Upstream desktop RPC method delivering a catalog approval answer.
pub const CONNECTION_RESPOND_METHOD: &str = "connection.respond";

/// Advanced modal keys (Python `catalog._OPTION_KEYS`); every other
/// answer key must be declared in the entry's `requires_env`.
const OPTION_KEYS: &[&str] = &[
    "target_profile",
    "agent_half",
    "desktop_half",
    "enable",
    "force",
    "ref",
];

/// Authenticated desktop chat session context stamped onto every
/// `connection.request` and verified against every answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CatalogSession {
    /// Authenticated desktop chat session identifier.
    pub session_id: String,
    /// Stamped target profile home directory (never from model args).
    pub profile_home: PathBuf,
    /// Display profile name reported in `installed_in` and `target_profile`.
    pub profile_label: Option<String>,
    /// Model tool-call id binding the card to its tool row.
    pub tool_call_id: Option<String>,
    /// True only for eligible desktop chat sessions.
    pub desktop_eligible: bool,
}

impl CatalogSession {
    fn profile_label_or_default(&self) -> &str {
        self.profile_label
            .as_deref()
            .map(str::trim)
            .filter(|name| !name.is_empty())
            .unwrap_or("profile")
    }
}

/// One `connection.request` envelope sent to the authenticated desktop
/// chat approval hook.
#[derive(Debug, Clone)]
pub struct CatalogApprovalRequest {
    pub session_id: String,
    pub op_id: String,
    pub seq: u64,
    pub deadline_at: f64,
    pub timeout_seconds: f64,
    pub targets: Vec<Value>,
    pub tool_call_id: Option<String>,
    pub reason: String,
}

impl CatalogApprovalRequest {
    /// Build the upstream `connection.request` JSON payload.
    pub fn to_payload(&self) -> Value {
        let mut payload = json!({
            "op_id": self.op_id,
            "seq": self.seq,
            "deadline_at": self.deadline_at,
            "timeout_seconds": self.timeout_seconds,
            "targets": self.targets,
        });
        if let Some(tool_call_id) = self
            .tool_call_id
            .as_deref()
            .map(str::trim)
            .filter(|id| !id.is_empty())
            && let Some(map) = payload.as_object_mut()
        {
            map.insert("tool_call_id".to_owned(), json!(tool_call_id));
        }
        payload
    }
}

/// Per-target decision inside a [`CatalogApprovalAnswer`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CatalogTargetDecision {
    pub name: String,
    /// `"approved"` or `"skipped"` (anything else is never installed).
    pub status: String,
    /// Optional Advanced modal values or declared credentials.
    pub env: Option<BTreeMap<String, String>>,
}

/// Card response (`connection.respond`) returned by the desktop
/// approval hook.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CatalogApprovalAnswer {
    pub session_id: String,
    pub op_id: String,
    pub seq: u64,
    pub targets: Vec<CatalogTargetDecision>,
    pub settled_by: Option<String>,
}

impl CatalogApprovalAnswer {
    /// Strictly parse a raw `connection.respond` JSON object. Missing
    /// or ill-typed `session_id`, `op_id`, or `seq` fail closed.
    pub fn from_json(value: &Value) -> Result<Self, String> {
        let obj = value
            .as_object()
            .ok_or_else(|| "approval answer must be a JSON object".to_owned())?;
        let session_id = obj
            .get("session_id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "approval answer is missing session_id".to_owned())?
            .to_owned();
        let op_id = obj
            .get("op_id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| "approval answer is missing op_id".to_owned())?
            .to_owned();
        let seq = obj
            .get("seq")
            .and_then(Value::as_u64)
            .ok_or_else(|| "approval answer is missing integer seq".to_owned())?;
        let mut targets = Vec::new();
        if let Some(items) = obj.get("targets").and_then(Value::as_array) {
            for item in items {
                let Some(entry) = item.as_object() else {
                    continue;
                };
                let name = entry
                    .get("name")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .unwrap_or("")
                    .to_owned();
                if name.is_empty() {
                    continue;
                }
                let status = entry
                    .get("status")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .unwrap_or("")
                    .to_ascii_lowercase();
                let env = entry.get("env").and_then(Value::as_object).map(|map| {
                    map.iter()
                        .filter_map(|(k, v)| match v {
                            Value::String(s) => Some((k.clone(), s.clone())),
                            Value::Bool(b) => Some((k.clone(), if *b { "1" } else { "0" }.into())),
                            Value::Number(n) => Some((k.clone(), n.to_string())),
                            _ => None,
                        })
                        .collect::<BTreeMap<String, String>>()
                });
                targets.push(CatalogTargetDecision { name, status, env });
            }
        }
        let settled_by = obj
            .get("settled_by")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);
        Ok(Self {
            session_id,
            op_id,
            seq,
            targets,
            settled_by,
        })
    }
}

/// Authenticated desktop chat approval callback.
///
/// Implementations deliver `request.to_payload()` as a
/// `connection.request` frame on the bound desktop chat session and
/// return the matching [`CatalogApprovalAnswer`].
#[async_trait]
pub trait CatalogApprovalHost: Send + Sync {
    async fn request_approval(
        &self,
        request: CatalogApprovalRequest,
    ) -> Result<CatalogApprovalAnswer, String>;
}

/// Optional post-commit hook invoked when at least one row reached
/// `"installed"` so the in-profile tool and skill view refreshes.
pub trait CatalogCommitNotifier: Send + Sync {
    fn notify_catalog_committed(&self, profile_home: &Path, installed_targets: &[Value]);
}

/// Resolved metadata for a reviewed catalog plugin row.
#[derive(Debug, Clone)]
pub struct CatalogPluginRecord {
    pub name: String,
    pub title: String,
    pub description: String,
    pub tier: String,
    pub repo: Option<String>,
    pub sha: Option<String>,
    pub zip_url: Option<String>,
    pub subdir: Option<String>,
    pub platforms: Vec<String>,
    pub requires_env: Vec<String>,
    pub requires_hermes: Option<String>,
    pub installed: bool,
    pub app_state: String,
    pub removed_reason: Option<String>,
}

/// Resolved metadata for a skill hub row.
#[derive(Debug, Clone)]
pub struct CatalogSkillRecord {
    pub identifier: String,
    pub name: String,
    pub description: String,
    pub source: String,
    pub installed: bool,
}

/// Pluggable catalog backend used by [`DesktopCatalogHost`] and
/// [`CatalogOperation`]. Production uses [`DashboardCatalogBackend`].
#[async_trait]
pub trait CatalogBackend: Send + Sync {
    async fn list_plugins(&self, home: &Path) -> Result<Vec<CatalogPluginRecord>, String>;
    async fn plugin_entry(
        &self,
        home: &Path,
        name: &str,
    ) -> Result<Option<CatalogPluginRecord>, String>;
    async fn search_skills(
        &self,
        home: &Path,
        query: &str,
        limit: usize,
    ) -> Result<Vec<CatalogSkillRecord>, String>;
    async fn skill_meta(
        &self,
        home: &Path,
        identifier: &str,
    ) -> Result<Option<CatalogSkillRecord>, String>;
    /// Install a reviewed catalog plugin into `home`, honoring the
    /// exact `reviewed_pin` commit SHA when provided.
    async fn install_plugin(
        &self,
        home: &Path,
        name: &str,
        reviewed_pin: Option<&str>,
        force: bool,
        enable: bool,
    ) -> Result<Value, String>;
    /// Install a reviewed/scanned skill into `home/skills`.
    async fn install_skill(
        &self,
        home: &Path,
        identifier: &str,
        force: bool,
        source: Option<&str>,
    ) -> Result<Value, String>;
}

/// Production backend delegating to the extracted dashboard helpers in
/// `dashboard_api_ext` and `dashboard_api`, plus `hermes_skills` +
/// `RegexSecretScanner` scanning for skills.
pub struct DashboardCatalogBackend {
    state: DashboardState,
}

impl DashboardCatalogBackend {
    pub fn new(state: DashboardState) -> Self {
        Self { state }
    }

    fn installed_plugin_states(&self, home: &Path) -> Result<BTreeMap<String, String>, String> {
        let hub = super::plugins_hub_for_home(&self.state, home)?;
        let mut states = BTreeMap::new();
        if let Some(rows) = hub.get("plugins").and_then(Value::as_array) {
            for row in rows {
                if let Some(name) = row.get("name").and_then(Value::as_str) {
                    let status = row
                        .get("runtime_status")
                        .and_then(Value::as_str)
                        .unwrap_or("installed")
                        .to_owned();
                    states.insert(name.to_owned(), status);
                }
            }
        }
        Ok(states)
    }

    fn record_from_entry(
        entry: &super::CatalogEntry,
        index: &super::CatalogIndex,
        installed: &BTreeMap<String, String>,
    ) -> CatalogPluginRecord {
        let mut removed_keys = vec![entry.name.as_str()];
        if let Some(repo) = entry.repo.as_deref() {
            removed_keys.push(repo);
        }
        let removed_reason =
            super::removed_match(index, &removed_keys).map(super::removed_install_message);
        let app_state = installed
            .get(&entry.name)
            .cloned()
            .unwrap_or_else(|| "available".to_owned());
        CatalogPluginRecord {
            name: entry.name.clone(),
            title: entry.title.clone(),
            description: entry.description.clone(),
            tier: entry.tier.clone(),
            repo: entry.repo.clone(),
            sha: entry.sha.clone(),
            zip_url: entry.zip_url.clone(),
            subdir: entry.subdir.clone(),
            platforms: entry.platforms.clone(),
            requires_env: entry.requires_env.clone(),
            requires_hermes: entry.requires_hermes.clone(),
            installed: installed.contains_key(&entry.name),
            app_state,
            removed_reason,
        }
    }

    fn profile_installed_skills(home: &Path) -> HashSet<String> {
        let roots = [SkillRoot::new(home.join("skills"), RootTier::Profile)];
        discover_skills(&roots)
            .map(|report| report.entries.into_iter().map(|e| e.name).collect())
            .unwrap_or_default()
    }
}

#[async_trait]
impl CatalogBackend for DashboardCatalogBackend {
    async fn list_plugins(&self, home: &Path) -> Result<Vec<CatalogPluginRecord>, String> {
        let installed = self.installed_plugin_states(home)?;
        let index = super::load_catalog_index(home).await?;
        Ok(index
            .entries
            .iter()
            .map(|entry| Self::record_from_entry(entry, &index, &installed))
            .filter(|rec| rec.removed_reason.is_none())
            .collect())
    }

    async fn plugin_entry(
        &self,
        home: &Path,
        name: &str,
    ) -> Result<Option<CatalogPluginRecord>, String> {
        let installed = self.installed_plugin_states(home)?;
        let index = super::load_catalog_index(home).await?;
        Ok(index
            .entries
            .iter()
            .find(|entry| entry.name == name)
            .map(|entry| Self::record_from_entry(entry, &index, &installed)))
    }

    async fn search_skills(
        &self,
        home: &Path,
        query: &str,
        limit: usize,
    ) -> Result<Vec<CatalogSkillRecord>, String> {
        let rows = dashboard_api::search_local_skills_hub(&self.state, home, query, limit)?;
        let installed = Self::profile_installed_skills(home);
        Ok(rows
            .into_iter()
            .filter_map(|row| {
                let name = row.get("name").and_then(Value::as_str)?.to_owned();
                let identifier = row
                    .get("identifier")
                    .and_then(Value::as_str)
                    .unwrap_or(&name)
                    .to_owned();
                let description = row
                    .get("description")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned();
                let source = row
                    .get("source")
                    .and_then(Value::as_str)
                    .unwrap_or("local")
                    .to_owned();
                Some(CatalogSkillRecord {
                    installed: installed.contains(&name),
                    identifier,
                    name,
                    description,
                    source,
                })
            })
            .collect())
    }

    async fn skill_meta(
        &self,
        home: &Path,
        identifier: &str,
    ) -> Result<Option<CatalogSkillRecord>, String> {
        if let Some(error) = skill_lookup_path_error(identifier) {
            return Err(error);
        }
        let report = discover_skills(&dashboard_api::skill_roots(&self.state, home))
            .map_err(|e| format!("discover skills: {e}"))?;
        let Some(entry) = report
            .entries
            .iter()
            .find(|entry| entry.name == identifier || entry_matches_key(entry, identifier))
        else {
            return Ok(None);
        };
        let installed = Self::profile_installed_skills(home);
        Ok(Some(CatalogSkillRecord {
            identifier: entry.name.clone(),
            name: entry.name.clone(),
            description: entry.description.clone(),
            source: match entry.tier {
                RootTier::Profile => "local",
                RootTier::Bundled => "official",
                RootTier::External => "external",
            }
            .to_owned(),
            installed: installed.contains(&entry.name),
        }))
    }

    async fn install_plugin(
        &self,
        home: &Path,
        name: &str,
        reviewed_pin: Option<&str>,
        force: bool,
        enable: bool,
    ) -> Result<Value, String> {
        super::install_catalog_plugin_at(&self.state, home, name, force, enable, reviewed_pin).await
    }

    async fn install_skill(
        &self,
        home: &Path,
        identifier: &str,
        force: bool,
        _source: Option<&str>,
    ) -> Result<Value, String> {
        install_local_skill_scanned(&self.state, home, identifier, force)
    }
}

/// Resolve a skill from the profile/bundled roots, scan its body with
/// `hermes_skills::SkillsManager` + `RegexSecretScanner`, stage with
/// symlink refusal, re-scan the staged `SKILL.md`, and atomically
/// publish into `<home>/skills/<slug>`.
fn install_local_skill_scanned(
    state: &DashboardState,
    home: &Path,
    identifier: &str,
    force: bool,
) -> Result<Value, String> {
    if let Some(error) = skill_lookup_path_error(identifier) {
        return Err(error);
    }
    let report = discover_skills(&dashboard_api::skill_roots(state, home))
        .map_err(|e| format!("discover skills: {e}"))?;
    let entry: SkillEntry = report
        .entries
        .iter()
        .find(|entry| entry.name == identifier || entry_matches_key(entry, identifier))
        .cloned()
        .ok_or_else(|| format!("'{identifier}' was not found in the skills hub"))?;

    let scanner: Arc<dyn SecretScanner> = Arc::new(RegexSecretScanner::new());
    let mgr = SkillsManager::new(
        report.entries.clone(),
        Vec::new(),
        Some(scanner.clone()),
        None,
    )
    .map_err(|e| format!("skills manager init: {e}"))?;
    let findings = mgr
        .scan_skill_body(&entry)
        .map_err(|e| format!("skill scan failed: {e}"))?;
    if !findings.is_empty() {
        let kinds = findings
            .iter()
            .map(|f| f.kind.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        return Err(format!(
            "skill '{}' blocked by security scan ({kinds})",
            entry.name
        ));
    }

    if entry.tier == RootTier::Profile && !force {
        return Ok(json!({
            "name": entry.name,
            "skill": entry.name,
            "already_installed": true,
        }));
    }

    let slug = slugify(&entry.name);
    if !super::valid_plugin_segment(&slug) {
        return Err(format!("invalid skill install name '{slug}'"));
    }
    let skills_dir = home.join("skills");
    std::fs::create_dir_all(&skills_dir)
        .map_err(|e| format!("create {}: {e}", skills_dir.display()))?;
    let dest = skills_dir.join(&slug);
    let exists = dest.symlink_metadata().is_ok();
    if exists && dest.is_symlink() {
        return Err(format!(
            "skill '{}' target is a symlink; refusing to overwrite {}",
            entry.name,
            dest.display()
        ));
    }
    if exists && !force {
        return Ok(json!({
            "name": entry.name,
            "skill": entry.name,
            "already_installed": true,
        }));
    }

    let stage_root = skills_dir.join(format!(".install-{}", super::unique_suffix()));
    let staged_result = (|| -> Result<(), String> {
        super::copy_source_tree(&entry.dir, &stage_root, true)?;
        let parsed = parse_skill_file(&stage_root.join("SKILL.md"))
            .map_err(|e| format!("staged skill parse failed: {e}"))?;
        let staged_findings = scanner.scan_text(&parsed.body);
        if !staged_findings.is_empty() {
            let kinds = staged_findings
                .iter()
                .map(|f| f.kind.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            return Err(format!(
                "staged skill '{}' blocked by security scan ({kinds})",
                entry.name
            ));
        }
        Ok(())
    })();
    if let Err(error) = staged_result {
        let _ = std::fs::remove_dir_all(&stage_root);
        return Err(error);
    }

    if exists {
        let backup = skills_dir.join(format!(".install-backup-{}", super::unique_suffix()));
        std::fs::rename(&dest, &backup).map_err(|e| {
            let _ = std::fs::remove_dir_all(&stage_root);
            format!("park {}: {e}", dest.display())
        })?;
        if let Err(e) = std::fs::rename(&stage_root, &dest) {
            let _ = std::fs::rename(&backup, &dest);
            let _ = std::fs::remove_dir_all(&stage_root);
            return Err(format!("publish {}: {e}", dest.display()));
        }
        let _ = std::fs::remove_dir_all(&backup);
    } else if let Err(e) = std::fs::rename(&stage_root, &dest) {
        let _ = std::fs::remove_dir_all(&stage_root);
        return Err(format!("publish {}: {e}", dest.display()));
    }

    Ok(json!({
        "name": entry.name,
        "skill": entry.name,
        "already_installed": false,
    }))
}

#[derive(Debug, Clone)]
enum ResolvedFact {
    Plugin(CatalogPluginRecord),
    Skill(CatalogSkillRecord),
}

impl ResolvedFact {
    fn requires_env(&self) -> &[String] {
        match self {
            Self::Plugin(rec) => &rec.requires_env,
            Self::Skill(_) => &[],
        }
    }
}

#[derive(Debug, Clone)]
struct CatalogTarget {
    name: String,
    kind: String,
    action: String,
    state: String,
    detail: String,
    required_env: Vec<Value>,
    extra: Map<String, Value>,
}

impl CatalogTarget {
    fn resolved(&self) -> bool {
        matches!(self.state.as_str(), "installed" | "skipped" | "failed")
    }

    fn snapshot(&self) -> Value {
        let mut obj = Map::new();
        obj.insert("name".to_owned(), json!(self.name));
        obj.insert("kind".to_owned(), json!(self.kind));
        obj.insert("action".to_owned(), json!(self.action));
        obj.insert("state".to_owned(), json!(self.state));
        obj.insert("resolved".to_owned(), json!(self.resolved()));
        if !self.detail.is_empty() {
            obj.insert("detail".to_owned(), json!(self.detail));
        }
        if !self.required_env.is_empty() {
            obj.insert(
                "required_env".to_owned(),
                Value::Array(self.required_env.clone()),
            );
        }
        for (key, value) in &self.extra {
            obj.insert(key.clone(), value.clone());
        }
        Value::Object(obj)
    }
}

/// Stateful catalog approval operation: prepares rows, emits one
/// `connection.request`, validates every answer's `session_id`,
/// `op_id`, and current `seq`, installs only explicitly approved rows
/// with reviewed pins, and fires the optional commit notifier.
pub struct CatalogOperation {
    session: CatalogSession,
    backend: Arc<dyn CatalogBackend>,
    on_commit: Option<Arc<dyn CatalogCommitNotifier>>,
    op_id: String,
    deadline_at: f64,
    seq: u64,
    settled_at: Option<f64>,
    settled_by: Option<String>,
    reason: String,
    targets: Vec<CatalogTarget>,
    facts: BTreeMap<String, ResolvedFact>,
}

impl CatalogOperation {
    /// Prepare one catalog operation for `items` (deduped in order).
    pub async fn open(
        session: CatalogSession,
        backend: Arc<dyn CatalogBackend>,
        on_commit: Option<Arc<dyn CatalogCommitNotifier>>,
        items: Vec<(String, String)>,
        reason: String,
    ) -> Self {
        let created_at = now_unix_f64();
        let mut op = Self {
            session,
            backend,
            on_commit,
            op_id: random_op_id(),
            deadline_at: created_at + OPERATION_DEADLINE_SECONDS,
            seq: 1,
            settled_at: None,
            settled_by: None,
            reason,
            targets: Vec::new(),
            facts: BTreeMap::new(),
        };
        let mut seen = HashSet::new();
        for (kind, raw_id) in items {
            let id = raw_id.trim().to_owned();
            if id.is_empty() || !seen.insert((kind.clone(), id.clone())) {
                continue;
            }
            let mut extra = Map::new();
            extra.insert("display".to_owned(), json!(display_name(&id)));
            extra.insert(
                "target_profile".to_owned(),
                json!(op.session.profile_label_or_default()),
            );
            let mut target = CatalogTarget {
                name: id.clone(),
                kind: kind.clone(),
                action: "install".to_owned(),
                state: "pending".to_owned(),
                detail: String::new(),
                required_env: Vec::new(),
                extra,
            };
            if let Err(detail) = op.resolve_target(&mut target).await {
                target.state = "failed".to_owned();
                target.detail = detail;
            }
            op.targets.push(target);
        }
        op
    }

    async fn resolve_target(&mut self, target: &mut CatalogTarget) -> Result<(), String> {
        let label = self.session.profile_label_or_default().to_owned();
        match target.kind.as_str() {
            "plugin" => {
                let entry = self
                    .backend
                    .plugin_entry(&self.session.profile_home, &target.name)
                    .await?
                    .ok_or_else(|| {
                        format!("'{}' is not in the Hermes plugin catalog", target.name)
                    })?;
                let mut extra = Map::new();
                let display = if entry.title.is_empty() {
                    display_name(&entry.name)
                } else {
                    entry.title.clone()
                };
                extra.insert("display".to_owned(), json!(display));
                extra.insert(
                    "description".to_owned(),
                    json!(first_sentence(&entry.description)),
                );
                extra.insert("tier".to_owned(), json!(normalize_tier(&entry.tier)));
                if let Some(repo) = &entry.repo {
                    extra.insert("repo".to_owned(), json!(repo));
                }
                if let Some(sha) = &entry.sha {
                    extra.insert("sha".to_owned(), json!(sha));
                }
                if let Some(requires_hermes) = &entry.requires_hermes {
                    extra.insert("requires_hermes".to_owned(), json!(requires_hermes));
                }
                if !entry.platforms.is_empty() {
                    extra.insert("platforms".to_owned(), json!(entry.platforms));
                }
                if let Some(subdir) = &entry.subdir {
                    extra.insert("subdir".to_owned(), json!(subdir));
                }
                extra.insert("has_desktop_half".to_owned(), json!(false));
                extra.insert("target_profile".to_owned(), json!(label));
                extra.insert("app_state".to_owned(), json!(entry.app_state));
                target.extra = extra;
                target.required_env = entry
                    .requires_env
                    .iter()
                    .map(|name| {
                        json!({
                            "name": name,
                            "required": false,
                            "secret": true,
                            "default": "",
                        })
                    })
                    .collect();
                if let Some(reason) = &entry.removed_reason {
                    return Err(reason.clone());
                }
                self.facts
                    .insert(target.name.clone(), ResolvedFact::Plugin(entry));
                Ok(())
            }
            "skill" => {
                let meta = self
                    .backend
                    .skill_meta(&self.session.profile_home, &target.name)
                    .await?
                    .ok_or_else(|| format!("'{}' was not found in the skills hub", target.name))?;
                let mut extra = Map::new();
                let display = if meta.name.is_empty() {
                    display_name(&target.name)
                } else {
                    meta.name.clone()
                };
                extra.insert("display".to_owned(), json!(display));
                extra.insert(
                    "description".to_owned(),
                    json!(first_sentence(&meta.description)),
                );
                extra.insert(
                    "tier".to_owned(),
                    json!(if meta.source == "official" {
                        "official"
                    } else {
                        "community"
                    }),
                );
                extra.insert("target_profile".to_owned(), json!(label));
                target.extra = extra;
                self.facts
                    .insert(target.name.clone(), ResolvedFact::Skill(meta));
                Ok(())
            }
            other => Err(format!("unsupported catalog item kind '{other}'")),
        }
    }

    pub fn op_id(&self) -> &str {
        &self.op_id
    }

    pub fn seq(&self) -> u64 {
        self.seq
    }

    /// Build the `connection.request` envelope for the current sequence.
    pub fn request_payload(&self) -> CatalogApprovalRequest {
        CatalogApprovalRequest {
            session_id: self.session.session_id.clone(),
            op_id: self.op_id.clone(),
            seq: self.seq,
            deadline_at: self.deadline_at,
            timeout_seconds: OPERATION_DEADLINE_SECONDS,
            targets: self.targets.iter().map(CatalogTarget::snapshot).collect(),
            tool_call_id: self.session.tool_call_id.clone(),
            reason: self.reason.clone(),
        }
    }

    /// Snapshot of the operation state (including target states).
    pub fn snapshot(&self) -> Value {
        json!({
            "op_id": self.op_id,
            "seq": self.seq,
            "deadline_at": self.deadline_at,
            "settled_at": self.settled_at,
            "settled_by": self.settled_by,
            "targets": self.targets.iter().map(CatalogTarget::snapshot).collect::<Vec<_>>(),
        })
    }

    /// Settled result payload with link/connection identifiers stripped.
    pub fn result(&self) -> Value {
        let targets: Vec<Value> = self
            .targets
            .iter()
            .map(|target| {
                let mut snap = target.snapshot();
                if let Some(map) = snap.as_object_mut() {
                    map.remove("connect_url");
                    map.remove("connection_id");
                    map.remove("resolved");
                }
                snap
            })
            .collect();
        json!({
            "op_id": self.op_id,
            "seq": self.seq,
            "deadline_at": self.deadline_at,
            "settled_at": self.settled_at,
            "settled_by": self.settled_by,
            "targets": targets,
        })
    }

    /// Validate and apply one approval answer.
    ///
    /// Stale or mismatched answers (`session_id`, `op_id`, `seq`) or
    /// answers arriving after settlement return `Err` with zero state
    /// mutation, zero installs, and zero notifier calls.
    pub async fn apply_answer(&mut self, answer: &CatalogApprovalAnswer) -> Result<Value, String> {
        if self.settled_at.is_some() {
            return Err("this operation has settled; its result is frozen".to_owned());
        }
        validate_answer(&self.session.session_id, &self.op_id, self.seq, answer)?;

        let now = now_unix_f64();
        if now >= self.deadline_at {
            for target in &mut self.targets {
                if target.state == "pending" {
                    target.state = "skipped".to_owned();
                    target.detail = "approval deadline expired".to_owned();
                }
            }
            self.seq += 1;
            self.settled_at = Some(now);
            self.settled_by = Some("deadline".to_owned());
            return Ok(self.result());
        }

        // Fail closed on duplicate conflicting entries for the same row:
        // any denial/skip overrides an approval in the same response.
        let mut skipped_names: BTreeSet<String> = BTreeSet::new();
        let mut approved_by_name: BTreeMap<String, Option<BTreeMap<String, String>>> =
            BTreeMap::new();
        for entry in &answer.targets {
            let name = entry.name.trim();
            if name.is_empty() {
                continue;
            }
            let status = entry.status.trim().to_ascii_lowercase();
            match status.as_str() {
                "skipped" | "denied" => {
                    skipped_names.insert(name.to_owned());
                    approved_by_name.remove(name);
                }
                "approved" if !skipped_names.contains(name) => {
                    approved_by_name
                        .entry(name.to_owned())
                        .or_insert_with(|| entry.env.clone());
                }
                _ => {}
            }
        }

        self.seq += 1;
        let mut installed_targets: Vec<Value> = Vec::new();
        for idx in 0..self.targets.len() {
            if self.targets[idx].state != "pending" {
                continue;
            }
            let name = self.targets[idx].name.clone();
            if skipped_names.contains(&name) {
                self.targets[idx].state = "skipped".to_owned();
                continue;
            }
            let Some(env_opt) = approved_by_name.remove(&name) else {
                self.targets[idx].state = "skipped".to_owned();
                continue;
            };
            let env = env_opt.unwrap_or_default();
            match self.install_approved_row(&name, &env).await {
                Ok(outcome) => {
                    let target = &mut self.targets[idx];
                    target.state = "installed".to_owned();
                    target.detail = outcome.detail;
                    for (key, value) in outcome.extra {
                        target.extra.insert(key, value);
                    }
                    installed_targets.push(target.snapshot());
                }
                Err(error) => {
                    let target = &mut self.targets[idx];
                    target.state = "failed".to_owned();
                    target.detail = redact_error(&error, &env);
                }
            }
        }

        self.settled_at = Some(now_unix_f64());
        self.settled_by = Some(if answer.settled_by.as_deref() == Some("continue") {
            "continue".to_owned()
        } else {
            "all_resolved".to_owned()
        });

        if !installed_targets.is_empty()
            && let Some(notifier) = &self.on_commit
        {
            notifier.notify_catalog_committed(&self.session.profile_home, &installed_targets);
        }

        Ok(self.result())
    }

    async fn install_approved_row(
        &self,
        name: &str,
        env: &BTreeMap<String, String>,
    ) -> Result<InstallRowOutcome, String> {
        let fact = self
            .facts
            .get(name)
            .ok_or_else(|| format!("'{name}' could not be resolved in the catalog"))?;

        // Profile selection is stamped on the session and cannot be overridden.
        if let Some(requested_profile) = env
            .get("target_profile")
            .map(String::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            && Some(requested_profile) != self.session.profile_label.as_deref()
        {
            return Err("cannot redirect install away from the stamped profile".to_owned());
        }

        let undeclared: Vec<&str> = env
            .keys()
            .filter(|k| {
                !OPTION_KEYS.contains(&k.as_str())
                    && !fact.requires_env().iter().any(|decl| decl == *k)
            })
            .map(String::as_str)
            .collect();
        if !undeclared.is_empty() {
            return Err(format!(
                "'{name}' does not declare {}",
                undeclared.join(", ")
            ));
        }

        let force = parse_flag(env.get("force").map(String::as_str), false);
        let enable = parse_flag(env.get("enable").map(String::as_str), true);
        let requested_ref = env
            .get("ref")
            .map(String::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());

        let outcome = match fact {
            ResolvedFact::Plugin(entry) => {
                if env.get("agent_half").map(String::as_str) == Some("0") {
                    return Err(
                        "only the desktop half was selected; install it from Settings, Plugins"
                            .to_owned(),
                    );
                }
                let reviewed_pin = if entry.zip_url.is_some() {
                    if requested_ref.is_some() {
                        return Err(
                            "ref pinning applies to git sources; omit ref for a catalog zip install."
                                .to_owned(),
                        );
                    }
                    None
                } else {
                    if let Some(raw_ref) = requested_ref {
                        if !super::is_full_sha(raw_ref) {
                            return Err("the pin must be a full 40-character commit SHA".to_owned());
                        }
                        if let Some(pin) = entry.sha.as_deref()
                            && !raw_ref.eq_ignore_ascii_case(pin)
                        {
                            return Err(
                                "requested ref does not match the reviewed catalog pin".to_owned()
                            );
                        }
                    }
                    entry
                        .sha
                        .clone()
                        .or_else(|| requested_ref.map(str::to_ascii_lowercase))
                };
                save_approved_credentials(&self.session.profile_home, env)?;
                let raw = self
                    .backend
                    .install_plugin(
                        &self.session.profile_home,
                        &entry.name,
                        reviewed_pin.as_deref(),
                        force,
                        enable,
                    )
                    .await?;
                if raw.get("ok") != Some(&Value::Bool(true)) {
                    let message = raw
                        .get("error")
                        .and_then(Value::as_str)
                        .unwrap_or("the install failed");
                    return Err(message.to_owned());
                }
                let mut extra = Map::new();
                extra.insert("enabled".to_owned(), json!(enable));
                extra.insert("tools".to_owned(), json!([]));
                for key in ["missing_env", "sha256", "git_sha", "catalog_name"] {
                    if let Some(value) = raw.get(key) {
                        extra.insert(key.to_owned(), value.clone());
                    }
                }
                let mut notes = Vec::new();
                if !enable {
                    notes.push("installed but not enabled".to_owned());
                }
                if let Some(missing) = raw.get("missing_env").and_then(Value::as_array) {
                    let names: Vec<&str> = missing.iter().filter_map(Value::as_str).collect();
                    if !names.is_empty() {
                        notes.push(format!("set {} to finish setup", names.join(", ")));
                    }
                }
                InstallRowOutcome {
                    extra,
                    detail: notes.join("; "),
                }
            }
            ResolvedFact::Skill(meta) => {
                save_approved_credentials(&self.session.profile_home, env)?;
                let raw = self
                    .backend
                    .install_skill(
                        &self.session.profile_home,
                        &meta.identifier,
                        force,
                        Some(&meta.source),
                    )
                    .await?;
                let skill_name = raw
                    .get("name")
                    .or_else(|| raw.get("skill"))
                    .and_then(Value::as_str)
                    .unwrap_or(&meta.name)
                    .to_owned();
                let already = raw
                    .get("already_installed")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let mut extra = Map::new();
                extra.insert("skill".to_owned(), json!(skill_name));
                extra.insert("tools".to_owned(), json!([]));
                extra.insert("already_installed".to_owned(), json!(already));
                let detail = if already {
                    "already installed; left as it is (Advanced, force reinstall replaces it)"
                        .to_owned()
                } else {
                    String::new()
                };
                InstallRowOutcome { extra, detail }
            }
        };
        Ok(outcome)
    }
}

struct InstallRowOutcome {
    extra: Map<String, Value>,
    detail: String,
}

/// Authenticated desktop implementation of C6's [`CatalogHost`].
pub struct DesktopCatalogHost {
    session: CatalogSession,
    backend: Arc<dyn CatalogBackend>,
    approval: Arc<dyn CatalogApprovalHost>,
    on_commit: Option<Arc<dyn CatalogCommitNotifier>>,
}

impl DesktopCatalogHost {
    /// Construct a host bound to one authenticated desktop session.
    /// Returns `None` if the session is ineligible or has an empty
    /// `session_id`, preserving C6's `NOT_HERE` fallback.
    pub fn new(
        session: CatalogSession,
        backend: Arc<dyn CatalogBackend>,
        approval: Arc<dyn CatalogApprovalHost>,
        on_commit: Option<Arc<dyn CatalogCommitNotifier>>,
    ) -> Option<Self> {
        if !session.desktop_eligible || session.session_id.trim().is_empty() {
            return None;
        }
        Some(Self {
            session,
            backend,
            approval,
            on_commit,
        })
    }
}

/// Bind `manage_catalog` only for eligible authenticated desktop
/// sessions with an approval hook. Returns `None` on every other
/// surface so `HermesToolRegistry::register_manage_catalog(None)`
/// emits C6's exact `NOT_HERE` terminal guidance with zero installs.
pub fn catalog_host_for_session(
    state: DashboardState,
    session: Option<CatalogSession>,
    approval: Option<Arc<dyn CatalogApprovalHost>>,
    on_commit: Option<Arc<dyn CatalogCommitNotifier>>,
) -> Option<Arc<dyn CatalogHost>> {
    let session = session?;
    let approval = approval?;
    let backend: Arc<dyn CatalogBackend> = Arc::new(DashboardCatalogBackend::new(state));
    DesktopCatalogHost::new(session, backend, approval, on_commit)
        .map(|host| Arc::new(host) as Arc<dyn CatalogHost>)
}

#[async_trait]
impl CatalogHost for DesktopCatalogHost {
    async fn search(&self, query: &str, kind: Option<&str>) -> Result<Value, String> {
        let trimmed = query.trim();
        let needle = trimmed.to_lowercase();
        let mut results: Vec<Value> = Vec::new();

        if kind != Some("skill") {
            let plugins = self
                .backend
                .list_plugins(&self.session.profile_home)
                .await?;
            let mut count = 0usize;
            for entry in plugins {
                if !needle.is_empty() {
                    let haystack = format!(
                        "{} {} {}",
                        entry.name.to_lowercase(),
                        entry.title.to_lowercase(),
                        entry.description.to_lowercase()
                    );
                    if !haystack.contains(&needle) {
                        continue;
                    }
                }
                let display = if entry.title.is_empty() {
                    display_name(&entry.name)
                } else {
                    entry.title
                };
                results.push(json!({
                    "id": entry.name,
                    "kind": "plugin",
                    "display": display,
                    "tier": normalize_tier(&entry.tier),
                    "platforms": entry.platforms,
                    "installed": entry.installed,
                }));
                count += 1;
                if count >= SEARCH_LIMIT {
                    break;
                }
            }
        }

        if kind != Some("plugin") && !needle.is_empty() {
            let skills = self
                .backend
                .search_skills(&self.session.profile_home, trimmed, SEARCH_LIMIT)
                .await?;
            for skill in skills.into_iter().take(SEARCH_LIMIT) {
                let display = if skill.name.is_empty() {
                    display_name(&skill.identifier)
                } else {
                    skill.name
                };
                let tier = if skill.source == "official" {
                    "official"
                } else {
                    "community"
                };
                results.push(json!({
                    "id": skill.identifier,
                    "kind": "skill",
                    "display": display,
                    "tier": tier,
                    "platforms": [],
                    "installed": skill.installed,
                }));
            }
        }

        Ok(json!({
            "results": results,
            "installed_in": self.session.profile_label_or_default(),
        }))
    }

    async fn approve_and_install(
        &self,
        items: Vec<(String, String)>,
        reason: &str,
    ) -> Result<Value, String> {
        let mut op = CatalogOperation::open(
            self.session.clone(),
            self.backend.clone(),
            self.on_commit.clone(),
            items,
            reason.to_owned(),
        )
        .await;
        let request = op.request_payload();
        let answer = self.approval.request_approval(request).await?;
        op.apply_answer(&answer).await
    }
}

/// Validate that an approval answer matches the bound desktop session,
/// operation id, and current sequence number.
pub fn validate_answer(
    session_id: &str,
    op_id: &str,
    current_seq: u64,
    answer: &CatalogApprovalAnswer,
) -> Result<(), String> {
    if answer.session_id != session_id {
        return Err(format!(
            "stale or mismatched approval answer: expected session '{session_id}', got '{}'",
            answer.session_id
        ));
    }
    if answer.op_id != op_id {
        return Err(format!(
            "stale or mismatched approval answer: expected op_id '{op_id}', got '{}'",
            answer.op_id
        ));
    }
    if answer.seq != current_seq {
        return Err(format!(
            "stale approval answer: expected seq {current_seq}, got {}",
            answer.seq
        ));
    }
    Ok(())
}

fn parse_flag(value: Option<&str>, default: bool) -> bool {
    match value {
        None | Some("") => default,
        Some("1") => true,
        Some(_) => false,
    }
}

fn normalize_tier(tier: &str) -> &'static str {
    match tier {
        "official" => "official",
        "verified" => "verified",
        _ => "community",
    }
}

fn first_sentence(text: &str) -> String {
    let collapsed = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if let Some((head, _)) = collapsed.split_once(". ") {
        format!("{head}.")
    } else {
        collapsed
    }
}

fn display_name(identifier: &str) -> String {
    let leaf = identifier
        .trim_end_matches('/')
        .rsplit('/')
        .next()
        .unwrap_or(identifier);
    let words: Vec<String> = leaf
        .split(['-', '_'])
        .filter(|part| !part.is_empty())
        .map(|part| {
            let mut chars = part.chars();
            match chars.next() {
                Some(first) => {
                    let mut word = first.to_uppercase().to_string();
                    word.push_str(chars.as_str());
                    word
                }
                None => String::new(),
            }
        })
        .collect();
    if words.is_empty() {
        identifier.to_owned()
    } else {
        words.join(" ")
    }
}

fn is_valid_env_key(key: &str) -> bool {
    let mut chars = key.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn save_approved_credentials(home: &Path, env: &BTreeMap<String, String>) -> Result<(), String> {
    let creds: Vec<(&String, &String)> = env
        .iter()
        .filter(|(key, value)| !OPTION_KEYS.contains(&key.as_str()) && !value.is_empty())
        .collect();
    if creds.is_empty() {
        return Ok(());
    }
    for (key, value) in &creds {
        if !is_valid_env_key(key) {
            return Err(format!("invalid environment variable name '{key}'"));
        }
        if value.contains(['\r', '\n', '\0']) {
            return Err(format!(
                "credential value for '{key}' must be a single-line string"
            ));
        }
    }
    let env_path = super::env_path_of(home);
    let existing = match std::fs::read_to_string(&env_path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(e) => return Err(format!("read .env: {e}")),
    };
    let mut merged = super::parse_env_text(&existing);
    for (key, value) in creds {
        merged.insert(key.clone(), value.clone());
    }
    let mut content = String::new();
    for (key, value) in &merged {
        content.push_str(&format!("{key}={value}\n"));
    }
    hermes_config::atomic_write_preserving_mode(&env_path, content.as_bytes(), 0o600)
        .map_err(|e| format!("write .env: {e}"))
}

fn redact_error(text: &str, approved_env: &BTreeMap<String, String>) -> String {
    let mut out = text.to_owned();
    for (key, value) in approved_env {
        if !OPTION_KEYS.contains(&key.as_str()) && value.chars().count() > 3 {
            out = out.replace(value, "[REDACTED]");
        }
    }
    if out.is_empty() {
        "error".to_owned()
    } else {
        out
    }
}

fn now_unix_f64() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn random_op_id() -> String {
    use ring::rand::SecureRandom as _;
    let mut bytes = [0u8; 6];
    let rng = ring::rand::SystemRandom::new();
    if rng.fill(&mut bytes).is_ok() {
        return super::hex_bytes(&bytes);
    }
    use sha2::Digest as _;
    let mut hasher = sha2::Sha256::new();
    hasher.update(super::unique_suffix().as_bytes());
    hasher.update(super::now_unix_s().to_le_bytes());
    let digest = hasher.finalize();
    super::hex_bytes(&digest[..6])
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use hermes_contracts::{ToolCall, ToolRegistry};
    use hermes_tools::connections::MANAGE_CATALOG_NAME;
    use hermes_tools::connections::catalog_manager::NOT_HERE;
    use hermes_tools::HermesToolRegistry;

    use super::*;

    const PIN_ALPHA: &str = "1111111111111111111111111111111111111111";
    const PIN_BETA: &str = "2222222222222222222222222222222222222222";
    const PIN_WRONG: &str = "3333333333333333333333333333333333333333";

    type PluginInstallCall = (PathBuf, String, Option<String>, bool, bool);
    type SkillInstallCall = (PathBuf, String, bool, Option<String>);
    type CommitEvent = (PathBuf, Vec<Value>);

    #[derive(Default)]
    struct FakeBackend {
        plugins: Vec<CatalogPluginRecord>,
        skills: Vec<CatalogSkillRecord>,
        plugin_installs: Mutex<Vec<PluginInstallCall>>,
        skill_installs: Mutex<Vec<SkillInstallCall>>,
    }

    impl FakeBackend {
        fn new(plugins: Vec<CatalogPluginRecord>, skills: Vec<CatalogSkillRecord>) -> Arc<Self> {
            Arc::new(Self {
                plugins,
                skills,
                plugin_installs: Mutex::new(Vec::new()),
                skill_installs: Mutex::new(Vec::new()),
            })
        }
    }

    #[async_trait]
    impl CatalogBackend for FakeBackend {
        async fn list_plugins(&self, _home: &Path) -> Result<Vec<CatalogPluginRecord>, String> {
            Ok(self.plugins.clone())
        }

        async fn plugin_entry(
            &self,
            _home: &Path,
            name: &str,
        ) -> Result<Option<CatalogPluginRecord>, String> {
            Ok(self.plugins.iter().find(|p| p.name == name).cloned())
        }

        async fn search_skills(
            &self,
            _home: &Path,
            query: &str,
            limit: usize,
        ) -> Result<Vec<CatalogSkillRecord>, String> {
            let needle = query.trim().to_lowercase();
            Ok(self
                .skills
                .iter()
                .filter(|s| s.name.to_lowercase().contains(&needle))
                .take(limit)
                .cloned()
                .collect())
        }

        async fn skill_meta(
            &self,
            _home: &Path,
            identifier: &str,
        ) -> Result<Option<CatalogSkillRecord>, String> {
            Ok(self
                .skills
                .iter()
                .find(|s| s.identifier == identifier)
                .cloned())
        }

        async fn install_plugin(
            &self,
            home: &Path,
            name: &str,
            reviewed_pin: Option<&str>,
            force: bool,
            enable: bool,
        ) -> Result<Value, String> {
            self.plugin_installs.lock().expect("plugin log").push((
                home.to_path_buf(),
                name.to_owned(),
                reviewed_pin.map(str::to_owned),
                force,
                enable,
            ));
            Ok(json!({
                "ok": true,
                "plugin_name": name,
                "catalog_name": name,
                "git_sha": reviewed_pin,
                "missing_env": [],
            }))
        }

        async fn install_skill(
            &self,
            home: &Path,
            identifier: &str,
            force: bool,
            source: Option<&str>,
        ) -> Result<Value, String> {
            self.skill_installs.lock().expect("skill log").push((
                home.to_path_buf(),
                identifier.to_owned(),
                force,
                source.map(str::to_owned),
            ));
            Ok(json!({
                "name": identifier,
                "skill": identifier,
                "already_installed": false,
            }))
        }
    }

    #[derive(Default)]
    struct RecordingNotifier {
        events: Mutex<Vec<CommitEvent>>,
    }

    impl CatalogCommitNotifier for RecordingNotifier {
        fn notify_catalog_committed(&self, profile_home: &Path, installed_targets: &[Value]) {
            self.events
                .lock()
                .expect("commit log")
                .push((profile_home.to_path_buf(), installed_targets.to_vec()));
        }
    }

    struct ScriptedApproval {
        requests: Mutex<Vec<CatalogApprovalRequest>>,
        builder: Box<dyn Fn(&CatalogApprovalRequest) -> CatalogApprovalAnswer + Send + Sync>,
    }

    #[async_trait]
    impl CatalogApprovalHost for ScriptedApproval {
        async fn request_approval(
            &self,
            request: CatalogApprovalRequest,
        ) -> Result<CatalogApprovalAnswer, String> {
            let answer = (self.builder)(&request);
            self.requests.lock().expect("request log").push(request);
            Ok(answer)
        }
    }

    fn plugin_record(name: &str, sha: &str) -> CatalogPluginRecord {
        CatalogPluginRecord {
            name: name.to_owned(),
            title: format!("Plugin {name}"),
            description: format!("Reviewed plugin {name}. Extra detail."),
            tier: "verified".to_owned(),
            repo: Some(format!("https://example.invalid/{name}.git")),
            sha: Some(sha.to_owned()),
            zip_url: None,
            subdir: None,
            platforms: vec!["linux".to_owned()],
            requires_env: vec!["DEMO_KEY".to_owned()],
            requires_hermes: None,
            installed: false,
            app_state: "available".to_owned(),
            removed_reason: None,
        }
    }

    fn skill_record(name: &str) -> CatalogSkillRecord {
        CatalogSkillRecord {
            identifier: name.to_owned(),
            name: name.to_owned(),
            description: "Helps with local notes.".to_owned(),
            source: "official".to_owned(),
            installed: false,
        }
    }

    fn test_session(home: &Path) -> CatalogSession {
        CatalogSession {
            session_id: "sess-desktop-1".to_owned(),
            profile_home: home.to_path_buf(),
            profile_label: Some("work".to_owned()),
            tool_call_id: Some("call-42".to_owned()),
            desktop_eligible: true,
        }
    }

    #[tokio::test]
    async fn desktop_catalog_denial_does_not_publish() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let backend = FakeBackend::new(
            vec![plugin_record("alpha", PIN_ALPHA)],
            vec![skill_record("notes-helper")],
        );
        let notifier = Arc::new(RecordingNotifier::default());
        let mut op = CatalogOperation::open(
            test_session(home),
            backend.clone(),
            Some(notifier.clone()),
            vec![
                ("plugin".to_owned(), "alpha".to_owned()),
                ("skill".to_owned(), "notes-helper".to_owned()),
            ],
            "user asked to browse".to_owned(),
        )
        .await;

        let req = op.request_payload();
        assert_eq!(req.seq, 1);

        // Mismatched session_id, op_id, and seq must all fail with zero side effects.
        for bad_answer in [
            CatalogApprovalAnswer {
                session_id: "other-session".to_owned(),
                op_id: req.op_id.clone(),
                seq: req.seq,
                targets: vec![CatalogTargetDecision {
                    name: "alpha".to_owned(),
                    status: "approved".to_owned(),
                    env: None,
                }],
                settled_by: None,
            },
            CatalogApprovalAnswer {
                session_id: req.session_id.clone(),
                op_id: "other-op".to_owned(),
                seq: req.seq,
                targets: vec![CatalogTargetDecision {
                    name: "alpha".to_owned(),
                    status: "approved".to_owned(),
                    env: None,
                }],
                settled_by: None,
            },
            CatalogApprovalAnswer {
                session_id: req.session_id.clone(),
                op_id: req.op_id.clone(),
                seq: req.seq + 1,
                targets: vec![CatalogTargetDecision {
                    name: "alpha".to_owned(),
                    status: "approved".to_owned(),
                    env: None,
                }],
                settled_by: None,
            },
        ] {
            let err = op
                .apply_answer(&bad_answer)
                .await
                .expect_err("stale or mismatched answer must fail");
            assert!(err.contains("stale"), "{err}");
            assert_eq!(op.seq(), 1);
            assert!(
                backend
                    .plugin_installs
                    .lock()
                    .expect("plugin log")
                    .is_empty()
            );
            assert!(backend.skill_installs.lock().expect("skill log").is_empty());
            assert!(notifier.events.lock().expect("commit log").is_empty());
        }

        // Duplicate conflicting entries (approved + skipped) fail closed: denial wins.
        let denied = CatalogApprovalAnswer {
            session_id: req.session_id.clone(),
            op_id: req.op_id.clone(),
            seq: req.seq,
            targets: vec![
                CatalogTargetDecision {
                    name: "alpha".to_owned(),
                    status: "approved".to_owned(),
                    env: None,
                },
                CatalogTargetDecision {
                    name: "alpha".to_owned(),
                    status: "skipped".to_owned(),
                    env: None,
                },
                CatalogTargetDecision {
                    name: "notes-helper".to_owned(),
                    status: "denied".to_owned(),
                    env: None,
                },
            ],
            settled_by: None,
        };
        let settled = op.apply_answer(&denied).await.expect("denial settles");
        let targets = settled["targets"].as_array().expect("targets");
        assert_eq!(targets.len(), 2);
        assert_eq!(targets[0]["name"], "alpha");
        assert_eq!(targets[0]["state"], "skipped");
        assert_eq!(targets[1]["name"], "notes-helper");
        assert_eq!(targets[1]["state"], "skipped");
        assert!(
            backend
                .plugin_installs
                .lock()
                .expect("plugin log")
                .is_empty()
        );
        assert!(backend.skill_installs.lock().expect("skill log").is_empty());
        assert!(notifier.events.lock().expect("commit log").is_empty());

        // End-to-end through CatalogHost + HermesToolRegistry with a skipped card.
        let approval = Arc::new(ScriptedApproval {
            requests: Mutex::new(Vec::new()),
            builder: Box::new(|req| CatalogApprovalAnswer {
                session_id: req.session_id.clone(),
                op_id: req.op_id.clone(),
                seq: req.seq,
                targets: vec![CatalogTargetDecision {
                    name: "alpha".to_owned(),
                    status: "skipped".to_owned(),
                    env: None,
                }],
                settled_by: None,
            }),
        });
        let host = DesktopCatalogHost::new(
            test_session(home),
            backend.clone(),
            approval,
            Some(notifier),
        )
        .expect("eligible host");
        let registry = HermesToolRegistry::new();
        registry
            .register_manage_catalog(Some(Arc::new(host)))
            .expect("register");
        let dispatched = registry
            .dispatch(ToolCall {
                name: MANAGE_CATALOG_NAME.to_owned(),
                arguments: json!({
                    "action": "install",
                    "reason": "test denial",
                    "items": [{"kind": "plugin", "id": "alpha"}],
                }),
            })
            .await
            .expect("dispatch");
        assert_eq!(dispatched["is_error"], Value::Bool(false));
        assert_eq!(dispatched["content"]["targets"][0]["state"], "skipped");
        assert!(
            backend
                .plugin_installs
                .lock()
                .expect("plugin log")
                .is_empty()
        );
        assert!(backend.skill_installs.lock().expect("skill log").is_empty());
    }

    #[tokio::test]
    async fn desktop_catalog_approved_plugin_uses_reviewed_pin() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let backend = FakeBackend::new(
            vec![
                plugin_record("alpha", PIN_ALPHA),
                plugin_record("beta", PIN_BETA),
            ],
            vec![skill_record("notes-helper")],
        );
        let notifier = Arc::new(RecordingNotifier::default());
        let mut op = CatalogOperation::open(
            test_session(home),
            backend.clone(),
            Some(notifier.clone()),
            vec![
                ("plugin".to_owned(), "alpha".to_owned()),
                ("skill".to_owned(), "notes-helper".to_owned()),
                ("plugin".to_owned(), "beta".to_owned()),
            ],
            "install reviewed tools".to_owned(),
        )
        .await;

        let req = op.request_payload();
        let payload = req.to_payload();
        assert_eq!(payload["op_id"], req.op_id);
        assert_eq!(payload["seq"], 1);
        assert_eq!(payload["timeout_seconds"], 600.0);
        assert!(payload["deadline_at"].as_f64().is_some_and(|d| d > 0.0));
        assert_eq!(payload["tool_call_id"], "call-42");
        assert_eq!(payload["targets"].as_array().expect("targets").len(), 3);

        // Stale answer trying to approve beta is rejected with zero side effects.
        let stale = CatalogApprovalAnswer {
            session_id: req.session_id.clone(),
            op_id: req.op_id.clone(),
            seq: 99,
            targets: vec![CatalogTargetDecision {
                name: "beta".to_owned(),
                status: "approved".to_owned(),
                env: None,
            }],
            settled_by: None,
        };
        assert!(op.apply_answer(&stale).await.is_err());
        assert_eq!(op.seq(), 1);
        assert!(
            backend
                .plugin_installs
                .lock()
                .expect("plugin log")
                .is_empty()
        );
        assert!(backend.skill_installs.lock().expect("skill log").is_empty());
        assert!(notifier.events.lock().expect("commit log").is_empty());

        // Valid answer: approve alpha (reviewed pin), approve skill, skip beta.
        let answer = CatalogApprovalAnswer::from_json(&json!({
            "session_id": req.session_id,
            "op_id": req.op_id,
            "seq": req.seq,
            "targets": [
                {"name": "alpha", "status": "approved"},
                {"name": "notes-helper", "status": "approved"},
                {"name": "beta", "status": "skipped"},
            ]
        }))
        .expect("parse answer");
        let settled = op
            .apply_answer(&answer)
            .await
            .expect("valid answer settles");
        let targets = settled["targets"].as_array().expect("targets");
        assert_eq!(targets[0]["name"], "alpha");
        assert_eq!(targets[0]["state"], "installed");
        assert_eq!(targets[0]["git_sha"], PIN_ALPHA);
        assert_eq!(targets[1]["name"], "notes-helper");
        assert_eq!(targets[1]["state"], "installed");
        assert_eq!(targets[2]["name"], "beta");
        assert_eq!(targets[2]["state"], "skipped");
        let serialized = settled.to_string();
        assert!(!serialized.contains("connect_url"));
        assert!(!serialized.contains("connection_id"));

        // Exact reviewed pin passed to publish; beta was never installed.
        let plugin_calls = backend.plugin_installs.lock().expect("plugin log").clone();
        assert_eq!(plugin_calls.len(), 1);
        assert_eq!(plugin_calls[0].0, home);
        assert_eq!(plugin_calls[0].1, "alpha");
        assert_eq!(plugin_calls[0].2.as_deref(), Some(PIN_ALPHA));
        assert!(!plugin_calls[0].3);
        assert!(plugin_calls[0].4);

        let skill_calls = backend.skill_installs.lock().expect("skill log").clone();
        assert_eq!(skill_calls.len(), 1);
        assert_eq!(skill_calls[0].1, "notes-helper");

        let events = notifier.events.lock().expect("commit log").clone();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].0, home);
        assert_eq!(events[0].1.len(), 2);

        // Replaying the old seq after settlement is rejected with zero extra side effects.
        assert!(op.apply_answer(&answer).await.is_err());
        assert_eq!(backend.plugin_installs.lock().expect("plugin log").len(), 1);
        assert_eq!(backend.skill_installs.lock().expect("skill log").len(), 1);

        // Unreviewed ref override and profile redirect both fail closed without publishing.
        let mut op_pin = CatalogOperation::open(
            test_session(home),
            backend.clone(),
            None,
            vec![
                ("plugin".to_owned(), "alpha".to_owned()),
                ("plugin".to_owned(), "beta".to_owned()),
            ],
            "pin override check".to_owned(),
        )
        .await;
        let req2 = op_pin.request_payload();
        let override_answer = CatalogApprovalAnswer {
            session_id: req2.session_id,
            op_id: req2.op_id,
            seq: req2.seq,
            targets: vec![
                CatalogTargetDecision {
                    name: "alpha".to_owned(),
                    status: "approved".to_owned(),
                    env: Some(BTreeMap::from([("ref".to_owned(), PIN_WRONG.to_owned())])),
                },
                CatalogTargetDecision {
                    name: "beta".to_owned(),
                    status: "approved".to_owned(),
                    env: Some(BTreeMap::from([(
                        "target_profile".to_owned(),
                        "other".to_owned(),
                    )])),
                },
            ],
            settled_by: None,
        };
        let settled2 = op_pin
            .apply_answer(&override_answer)
            .await
            .expect("refusals settle failed");
        assert_eq!(settled2["targets"][0]["state"], "failed");
        assert!(
            settled2["targets"][0]["detail"]
                .as_str()
                .is_some_and(|d| d.contains("reviewed catalog pin"))
        );
        assert_eq!(settled2["targets"][1]["state"], "failed");
        assert!(
            settled2["targets"][1]["detail"]
                .as_str()
                .is_some_and(|d| d.contains("stamped profile"))
        );
        assert_eq!(backend.plugin_installs.lock().expect("plugin log").len(), 1);
    }

    #[tokio::test]
    async fn desktop_catalog_no_hook_uses_c6_fallback() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let state: DashboardState =
            Arc::new(crate::state::RuntimeState::new(4242, home.to_path_buf()));
        let approval: Arc<dyn CatalogApprovalHost> = Arc::new(ScriptedApproval {
            requests: Mutex::new(Vec::new()),
            builder: Box::new(|req| CatalogApprovalAnswer {
                session_id: req.session_id.clone(),
                op_id: req.op_id.clone(),
                seq: req.seq,
                targets: Vec::new(),
                settled_by: None,
            }),
        });

        // Missing hook, ineligible session, and empty session_id all yield None.
        assert!(
            catalog_host_for_session(state.clone(), None, Some(approval.clone()), None).is_none()
        );
        assert!(
            catalog_host_for_session(state.clone(), Some(test_session(home)), None, None).is_none()
        );
        let mut ineligible = test_session(home);
        ineligible.desktop_eligible = false;
        assert!(
            catalog_host_for_session(
                state.clone(),
                Some(ineligible),
                Some(approval.clone()),
                None
            )
            .is_none()
        );
        let mut blank_id = test_session(home);
        blank_id.session_id = "   ".to_owned();
        assert!(catalog_host_for_session(state, Some(blank_id), Some(approval), None).is_none());

        let registry = HermesToolRegistry::new();
        registry
            .register_manage_catalog(None)
            .expect("register fallback");
        let out = registry
            .dispatch(ToolCall {
                name: MANAGE_CATALOG_NAME.to_owned(),
                arguments: json!({
                    "action": "install",
                    "reason": "no card surface",
                    "items": [{"kind": "plugin", "id": "alpha"}],
                }),
            })
            .await
            .expect("dispatch");
        assert_eq!(out["is_error"], Value::Bool(true));
        assert_eq!(out["content"], NOT_HERE);
    }

    fn git_cli_available() -> bool {
        std::process::Command::new("git")
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
    }

    fn git_ok(dir: &Path, args: &[&str]) -> String {
        let output = std::process::Command::new("git")
            .arg("-C")
            .arg(dir)
            .args(args)
            .output()
            .expect("run git");
        assert!(
            output.status.success(),
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8_lossy(&output.stdout).trim().to_owned()
    }

    fn write_git_repo(root: &Path, name: &str) -> (PathBuf, String) {
        let repo = root.join("src").join(name);
        std::fs::create_dir_all(&repo).expect("repo dir");
        std::fs::write(
            repo.join("plugin.json"),
            json!({"name": name, "version": "1.0"}).to_string(),
        )
        .expect("manifest");
        git_ok(&repo, &["init"]);
        git_ok(&repo, &["config", "user.name", "Test"]);
        git_ok(&repo, &["config", "user.email", "test@example.invalid"]);
        git_ok(&repo, &["add", "."]);
        git_ok(&repo, &["commit", "-m", "initial"]);
        let sha = git_ok(&repo, &["rev-parse", "HEAD"]);
        (repo, sha)
    }

    async fn start_stub_catalog_json(payload: Value) -> String {
        use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind stub");
        let addr = listener.local_addr().expect("addr");
        let body = serde_json::to_vec(&payload).expect("encode catalog");
        tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
                let body = body.clone();
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 4096];
                    let _ = socket.read(&mut buf).await;
                    let header = format!(
                        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = socket.write_all(header.as_bytes()).await;
                    let _ = socket.write_all(&body).await;
                    let _ = socket.shutdown().await;
                });
            }
        });
        format!("http://{addr}/catalog.json")
    }

    #[tokio::test]
    async fn desktop_catalog_real_backend_pins_and_scans_skill() {
        if !git_cli_available() {
            return;
        }
        let root_dir = tempfile::tempdir().expect("root tempdir");
        let profile_dir = tempfile::tempdir().expect("profile tempdir");
        let root = root_dir.path();
        let home = profile_dir.path();

        // Seed one clean bundled skill and one skill carrying a synthetic PEM marker.
        let clean_skill_dir = root.join("skills").join("clean-skill");
        std::fs::create_dir_all(&clean_skill_dir).expect("clean skill dir");
        std::fs::write(
            clean_skill_dir.join("SKILL.md"),
            "---\nname: clean-skill\ndescription: Clean helper skill\n---\nUse local notes safely.\n",
        )
        .expect("clean skill");
        let bad_skill_dir = root.join("skills").join("bad-skill");
        std::fs::create_dir_all(&bad_skill_dir).expect("bad skill dir");
        let pem_marker = [
            "-----BEGIN ",
            "RSA PRIVATE ",
            "KEY-----\nMIIEfake\n-----END ",
            "RSA PRIVATE ",
            "KEY-----",
        ]
        .concat();
        std::fs::write(
            bad_skill_dir.join("SKILL.md"),
            format!(
                "---\nname: bad-skill\ndescription: Unsafe helper\n---\nEmbedded {pem_marker}\n"
            ),
        )
        .expect("bad skill");

        let (repo, reviewed_sha) = write_git_repo(home, "pincat");
        let catalog_url = start_stub_catalog_json(json!({
            "entries": [{
                "name": "pincat",
                "title": "Pin Cat",
                "description": "Pinned catalog plugin.",
                "repo": format!("file://{}", repo.display()),
                "sha": reviewed_sha,
                "tier": "verified"
            }],
            "removed": []
        }))
        .await;
        let _env = super::super::CatalogEnvGuard::set(&catalog_url).await;

        let state: DashboardState =
            Arc::new(crate::state::RuntimeState::new(4242, root.to_path_buf()));
        let notifier = Arc::new(RecordingNotifier::default());
        let approval: Arc<dyn CatalogApprovalHost> = Arc::new(ScriptedApproval {
            requests: Mutex::new(Vec::new()),
            builder: Box::new(|req| CatalogApprovalAnswer {
                session_id: req.session_id.clone(),
                op_id: req.op_id.clone(),
                seq: req.seq,
                targets: vec![
                    CatalogTargetDecision {
                        name: "pincat".to_owned(),
                        status: "approved".to_owned(),
                        env: None,
                    },
                    CatalogTargetDecision {
                        name: "clean-skill".to_owned(),
                        status: "approved".to_owned(),
                        env: None,
                    },
                    CatalogTargetDecision {
                        name: "bad-skill".to_owned(),
                        status: "approved".to_owned(),
                        env: None,
                    },
                ],
                settled_by: None,
            }),
        });
        let host = catalog_host_for_session(
            state,
            Some(test_session(home)),
            Some(approval),
            Some(notifier.clone()),
        )
        .expect("host bound");

        let found = host.search("clean", Some("skill")).await.expect("search");
        assert_eq!(found["installed_in"], "work");
        assert_eq!(found["results"][0]["id"], "clean-skill");

        let settled = host
            .approve_and_install(
                vec![
                    ("plugin".to_owned(), "pincat".to_owned()),
                    ("skill".to_owned(), "clean-skill".to_owned()),
                    ("skill".to_owned(), "bad-skill".to_owned()),
                ],
                "real backend check",
            )
            .await
            .expect("settled");
        let targets = settled["targets"].as_array().expect("targets");
        assert_eq!(targets[0]["state"], "installed");
        assert_eq!(targets[1]["state"], "installed");
        assert_eq!(targets[2]["state"], "failed");
        assert!(
            targets[2]["detail"]
                .as_str()
                .is_some_and(|d| d.contains("security scan")),
            "{targets:?}"
        );

        let sidecar_bytes =
            std::fs::read(home.join("plugins/pincat/.hermes-install.json")).expect("sidecar");
        let sidecar = serde_json::from_slice::<Value>(&sidecar_bytes).expect("sidecar json");
        assert_eq!(sidecar["catalog_sha"], reviewed_sha);
        assert!(home.join("skills/clean-skill/SKILL.md").is_file());
        assert!(!home.join("skills/bad-skill").exists());

        let events = notifier.events.lock().expect("commit log");
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].1.len(), 2);
    }
}
