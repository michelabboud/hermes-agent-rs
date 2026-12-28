//! Shared approval policy snapshot, skill-lock guard, protected
//! write classification, and emergency-stop sentinel: extracted
//! from `hermes-cli` (Wave 10 hardening) so the CLI's interactive
//! gate and the daemon's unattended gate run the SAME snapshot
//! construction and refusal semantics. `hermes-cli` calls
//! [`build_policy_snapshot`] here (no forked copy); the daemon
//! gate in [`crate::turn_factory`] builds it with
//! `force_unattended=true` so profile deny globs, protected
//! instruction patterns, and skill locks apply unattended.
//!
//! This module only reads `config.yaml`, the skills usage ledger
//! (`<profile>/skills/.usage.json`, a skills file never a
//! database), and the ESTOP sentinel files. It never opens any
//! `state.db`.

use std::path::{Path, PathBuf};
use std::time::Duration;

use hermes_security::ApprovalPolicy;

/// Default per-prompt approval wait (`approvals.timeout` overrides).
pub const DEFAULT_APPROVAL_TIMEOUT_SECS: u64 = 300;
/// Upper bound honored for a configured `approvals.timeout`.
const MAX_APPROVAL_TIMEOUT_SECS: f64 = 3600.0;
/// Default smart-judge timeout (`auxiliary.approval.timeout`
/// overrides; upstream `config_defaults.py` `_aux(30)`).
pub const DEFAULT_JUDGE_TIMEOUT_SECS: u64 = 30;
/// Default consecutive guardian-denial breaker threshold
/// (`approvals.denial_breaker_threshold` overrides, <= 0 disables;
/// upstream default 3).
pub const DEFAULT_DENIAL_BREAKER_THRESHOLD: i64 = 3;
/// Environment flag read once at startup into the frozen yolo bit.
const YOLO_ENV: &str = "HERMES_YOLO_MODE";
/// Env var whose presence (non-empty) configures sudo passwords.
const SUDO_PASSWORD_ENV: &str = "SUDO_PASSWORD";

/// Protected agent-instruction basenames (upstream
/// `_PROTECTED_INSTRUCTION_BASENAMES`): matched case-insensitively
/// in ANY directory, because project-context instruction files are
/// loaded from cwd trees.
pub const PROTECTED_INSTRUCTION_BASENAMES: [&str; 4] =
    ["agents.md", "claude.md", "soul.md", ".cursorrules"];
/// Directory name whose immediate children are protected when the
/// dir is project-local (upstream `.hermes` component rule).
const PROJECT_HERMES_DIR_NAME: &str = ".hermes";
/// Approval class key for writes to `~/.ssh/config` (upstream
/// `write_approval_key`).
const SSH_CONFIG_WRITE_KEY: &str = "ssh_config_write";
/// Approval class key for writes to login shell rc files.
const SHELL_RC_WRITE_KEY: &str = "shell_rc_write";
/// Skills dir name under the profile home holding the lock ledger.
const SKILLS_DIR_NAME: &str = "skills";
/// Lock ledger file name (upstream `skill_usage._usage_file`).
const LOCK_LEDGER_FILENAME: &str = ".usage.json";
/// Lock-record refusal when the target IS the ledger (upstream
/// `RECORD_REFUSAL`).
const LOCK_RECORD_REFUSAL: &str = "skills/.usage.json holds the user's skill locks, so the \
agent cannot change it while any skill is locked.";
/// Unlock refusal for agent-run unlock commands (upstream
/// `UNLOCK_REFUSAL`, `/curator` spelling for this build).
const LOCK_UNLOCK_REFUSAL: &str = "Only the user can unlock a skill. Ask them to run \
`/curator unlock <skill>` themselves in the terminal UI.";

/// Locked-skill refusal naming the skill (upstream `skill_refusal`,
/// honestly scoped to the write paths this gate enforces).
pub fn locked_skill_refusal(name: &str) -> String {
    format!(
        "Skill '{name}' is locked by the user, so the agent cannot change it: \
         write_file, patch and terminal commands that write there all refuse. \
         Don't retry or work around it (no copying it under another name); \
         tell the user what you would change. They can unlock it with \
         `/curator unlock {name}`."
    )
}

/// Unreadable-lock-record refusal (upstream
/// `UNREADABLE_RECORD_REFUSAL`): the lock set is unknown, so every
/// skill is judged locked.
pub fn locked_unreadable_refusal(detail: &str) -> String {
    format!(
        "skills/.usage.json holds the user's skill locks but cannot be read right now \
         ({detail}), so the agent cannot tell which skills are locked and refuses to \
         change any of them. Don't retry or work around it (no copying a skill under \
         another name); tell the user their lock record is damaged — repairing or \
         deleting that file restores the guards."
    )
}

/// Login shell rc basenames in the user home (upstream
/// `agent/file_safety.py` `SHELL_RC_FILES`).
const SHELL_RC_FILE_NAMES: [&str; 5] = [
    ".bashrc",
    ".zshrc",
    ".profile",
    ".bash_profile",
    ".zprofile",
];
/// `HERMES_YOLO_MODE` truthiness: `1`/`true`/`on`/`yes`
/// (case-insensitive); anything else, including unset, is off.
pub fn yolo_env_enabled() -> bool {
    match std::env::var(YOLO_ENV) {
        Ok(value) => matches!(
            value.trim().to_lowercase().as_str(),
            "1" | "true" | "on" | "yes"
        ),
        Err(_) => false,
    }
}

/// Sudo password configured when `SUDO_PASSWORD` is set non-empty
/// in the live process environment. The value is never read
/// beyond presence/emptiness here. Snapshot-backed callers pass
/// their resolved presence to [`build_policy_snapshot_with_sudo`]
/// instead of consulting this.
pub fn sudo_password_configured_in_env() -> bool {
    std::env::var(SUDO_PASSWORD_ENV)
        .map(|value| !value.trim().is_empty())
        .unwrap_or(false)
}
/// Profile config read for policy building. A missing file reads
/// empty; a file that exists but cannot be read, parsed, or is not
/// a mapping sets `malformed` (callers fail closed unattended).
pub struct ConfigRead {
    pub value: serde_json::Value,
    pub malformed: bool,
}

pub fn read_profile_config(home: &Path) -> ConfigRead {
    let path = home.join("config.yaml");
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return ConfigRead {
                value: serde_json::json!({}),
                malformed: false,
            };
        }
        Err(_) => {
            return ConfigRead {
                value: serde_json::json!({}),
                malformed: true,
            };
        }
    };
    match hermes_yaml::parse_yaml_to_value(&text) {
        Ok(serde_json::Value::Null) => ConfigRead {
            value: serde_json::json!({}),
            malformed: false,
        },
        Ok(object @ serde_json::Value::Object(_)) => ConfigRead {
            value: object,
            malformed: false,
        },
        _ => ConfigRead {
            value: serde_json::json!({}),
            malformed: true,
        },
    }
}

/// Check YAML key types before the general JSON adapter can stringify them.
#[derive(serde::Deserialize)]
struct ApprovalDocument {
    approvals: Option<ApprovalSection>,
}

#[derive(serde::Deserialize)]
struct ApprovalSection {
    #[serde(rename = "tools")]
    _tools: Option<std::collections::BTreeMap<RuleKey, serde::de::IgnoredAny>>,
}

#[derive(Ord, PartialOrd, Eq, PartialEq)]
struct RuleKey(String);

impl<'de> serde::Deserialize<'de> for RuleKey {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        match serde_json::Value::deserialize(deserializer)? {
            serde_json::Value::String(key) => Ok(Self(key)),
            _ => Err(serde::de::Error::custom("expected a string rule")),
        }
    }
}

/// Config failures must not be indistinguishable from an absent policy.
pub fn read_tool_config(home: &Path) -> Result<serde_json::Value, &'static str> {
    let directory = std::env::var("HERMES_MANAGED_DIR").ok();
    let managed = hermes_config::managed_scope::managed_dir(directory.as_deref());
    tool_config_at(home, &managed)
}

fn tool_config_at(home: &Path, managed: &Path) -> Result<serde_json::Value, &'static str> {
    let user = read_tool_layer(home)?;
    let administrator = read_tool_layer(managed)?;
    // Only the tool rules are consumed here. Do not open a dotenv file or
    // change the existing shell classifier's separate settings.
    let Some(rules) = administrator
        .pointer("/approvals/tools")
        .filter(|v| !v.is_null())
    else {
        return Ok(user);
    };
    let expanded = hermes_config::expand_env_refs(rules, &|name| std::env::var(name).ok());
    let overlay = serde_json::json!({"approvals": {"tools": expanded}});
    Ok(hermes_config::deep_merge(&user, &overlay))
}

fn read_tool_layer(home: &Path) -> Result<serde_json::Value, &'static str> {
    let path = home.join("config.yaml");
    let source = match std::fs::read_to_string(&path) {
        Ok(source) => source,
        Err(e)
            if e.kind() == std::io::ErrorKind::NotFound
                && matches!(std::fs::symlink_metadata(&path), Err(err) if err.kind() == std::io::ErrorKind::NotFound) =>
        {
            return Ok(serde_json::json!({}));
        }
        Err(_) => return Err(TOOL_POLICY_REFUSAL),
    };
    let value = hermes_yaml::parse_yaml_to_value(&source).map_err(|_| TOOL_POLICY_REFUSAL)?;
    if value.is_null() {
        return Ok(serde_json::json!({}));
    }
    if !value.is_object() {
        return Err(TOOL_POLICY_REFUSAL);
    }
    if value
        .get("approvals")
        .is_some_and(|v| !v.is_object() && !v.is_null())
        || value
            .pointer("/approvals/tools")
            .is_some_and(|v| !v.is_object() && !v.is_null())
    {
        return Err(TOOL_POLICY_REFUSAL);
    }
    if value.pointer("/approvals/tools").is_some() {
        let document = hermes_yaml::parse_typed::<ApprovalDocument>(&source)
            .map_err(|_| TOOL_POLICY_REFUSAL)?;
        if document.approvals.is_none() {
            return Err(TOOL_POLICY_REFUSAL);
        }
    }
    Ok(value)
}

pub const TOOL_POLICY_REFUSAL: &str = "BLOCKED: approvals.tools denied this invocation or could not be evaluated. Check the profile policy before retrying.";
pub const TOOL_POLICY_REASON: &str = "approvals.tools requires approval for these exact arguments";

pub fn tool_decision(
    home: &Path,
    call: &hermes_contracts::ToolCall,
) -> Result<(serde_json::Value, hermes_security::tool_policy::Evaluation), &'static str> {
    let config = read_tool_config(home)?;
    let evaluation = hermes_security::tool_policy::evaluate(&config, &call.name, &call.arguments)?;
    Ok((config, evaluation))
}

/// String list at `value[section][key]` (or a lone string as a
/// one-element list); non-string entries are dropped.
pub fn config_string_list(value: &serde_json::Value, section: &str, key: &str) -> Vec<String> {
    config_string_list_top(value, &[section, key])
}

/// String list at a top-level key (or a lone string).
pub fn config_string_list_top(value: &serde_json::Value, path: &[&str]) -> Vec<String> {
    let mut current = value;
    for part in path {
        let Some(next) = current.get(*part) else {
            return Vec::new();
        };
        current = next;
    }
    match current {
        serde_json::Value::Array(items) => items
            .iter()
            .filter_map(serde_json::Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .collect(),
        serde_json::Value::String(single) => {
            let trimmed = single.trim();
            if trimmed.is_empty() {
                Vec::new()
            } else {
                vec![trimmed.to_owned()]
            }
        }
        _ => Vec::new(),
    }
}

/// `approvals.mode` label after normalization: `off` and `smart`
/// stay themselves; everything else (including unknown values)
/// is manual.
fn approval_mode_label(raw: &str) -> &'static str {
    match raw.trim().to_ascii_lowercase().as_str() {
        "off" => "off",
        "smart" => "smart",
        _ => "manual",
    }
}

/// Configured `auxiliary.approval.timeout` in seconds: a positive
/// finite value wins; anything else uses
/// [`DEFAULT_JUDGE_TIMEOUT_SECS`].
fn judge_timeout(value: &serde_json::Value) -> Duration {
    let raw = value
        .get("auxiliary")
        .and_then(|a| a.get("approval"))
        .and_then(|a| a.get("timeout"));
    if let Some(secs) = raw.and_then(serde_json::Value::as_f64)
        && secs.is_finite()
        && secs > 0.0
    {
        return Duration::from_secs_f64(secs);
    }
    Duration::from_secs(DEFAULT_JUDGE_TIMEOUT_SECS)
}

/// `approvals.smart_policy` (trimmed; default empty).
fn config_smart_policy(value: &serde_json::Value) -> String {
    value
        .get("approvals")
        .and_then(|a| a.get("smart_policy"))
        .and_then(serde_json::Value::as_str)
        .map(|s| s.trim().to_owned())
        .unwrap_or_default()
}

/// `approvals.denial_breaker_threshold` (default 3; a non-integer
/// keeps the default; <= 0 disables the breaker downstream).
pub fn config_breaker_threshold(value: &serde_json::Value) -> i64 {
    value
        .get("approvals")
        .and_then(|a| a.get("denial_breaker_threshold"))
        .and_then(serde_json::Value::as_i64)
        .unwrap_or(DEFAULT_DENIAL_BREAKER_THRESHOLD)
}

/// Configured `approvals.timeout` as a duration. Integer seconds
/// win; a fractional value in (0, MAX] is honored (tests inject
/// millisecond waits this way); anything else uses the default.
pub fn approval_timeout(value: &serde_json::Value) -> Duration {
    let Some(raw) = value.get("approvals").and_then(|a| a.get("timeout")) else {
        return Duration::from_secs(DEFAULT_APPROVAL_TIMEOUT_SECS);
    };
    if let Some(secs) = raw.as_u64()
        && secs > 0
    {
        return Duration::from_secs(secs);
    }
    if let Some(secs) = raw.as_f64()
        && secs > 0.0
        && secs <= MAX_APPROVAL_TIMEOUT_SECS
    {
        return Duration::from_secs_f64(secs);
    }
    Duration::from_secs(DEFAULT_APPROVAL_TIMEOUT_SECS)
}
/// One turn's policy snapshot, rebuilt per gated dispatch so config
/// edits and `/yolo` toggles apply to the very next command.
pub struct PolicySnapshot {
    pub policy: ApprovalPolicy,
    pub timeout: Duration,
    pub mode_label: &'static str,
    pub malformed: bool,
    /// `approvals.smart_policy` for the guardian system prompt.
    pub smart_policy: String,
    /// `approvals.denial_breaker_threshold` (default 3).
    pub breaker_threshold: i64,
    /// `auxiliary.approval.timeout` for one guardian call.
    pub judge_timeout: Duration,
    /// `security.protected_instruction_files` (default on; a
    /// malformed or non-bool value keeps the gate on, mirroring
    /// upstream `_protected_instruction_config`).
    pub protected_enabled: bool,
    /// `security.protected_instruction_extra_patterns` fnmatch
    /// patterns over basenames.
    pub protected_extra_patterns: Vec<String>,
    /// Locked skills as `(display name, canonical dir)` resolved
    /// from the usage ledger this dispatch; EVERY discovered skill
    /// when the ledger is unreadable (fail closed).
    pub locked_skills: Vec<(String, PathBuf)>,
    /// Lexical `<profile>/skills/.usage.json` path.
    pub lock_record_lexical: PathBuf,
    /// Canonical lock-record path when resolvable.
    pub lock_record_canonical: Option<PathBuf>,
    /// `Some(detail)` when the ledger exists but cannot be read or
    /// parsed (`UsageLedger::load` error); a missing ledger is a
    /// readable empty lock set, not unreadable.
    pub lock_unreadable: Option<String>,
}

pub fn build_policy_snapshot(
    home: &Path,
    effective_yolo: bool,
    force_unattended: bool,
) -> PolicySnapshot {
    build_policy_snapshot_with_sudo(home, effective_yolo, force_unattended, None)
}

/// [`build_policy_snapshot`] with the sudo-password presence
/// supplied by the caller: `Some(bool)` from a resolved secrets
/// snapshot (the daemon's per-profile gate), `None` to read the
/// live process env ([`sudo_password_configured_in_env`]). Only
/// presence/emptiness crosses this boundary, never the value.
pub fn build_policy_snapshot_with_sudo(
    home: &Path,
    effective_yolo: bool,
    force_unattended: bool,
    sudo_password_configured: Option<bool>,
) -> PolicySnapshot {
    let config = read_profile_config(home);
    let mode_raw = config
        .value
        .get("approvals")
        .and_then(|a| a.get("mode"))
        .and_then(serde_json::Value::as_str)
        .unwrap_or("")
        .trim()
        .to_lowercase();
    let mode_label = approval_mode_label(&mode_raw);
    let timeout = approval_timeout(&config.value);
    let policy = ApprovalPolicy {
        yolo_or_off: mode_label == "off" || effective_yolo,
        unattended: config.malformed || force_unattended,
        deny_globs: config_string_list(&config.value, "approvals", "deny"),
        allowlist: config_string_list_top(&config.value, &["command_allowlist"]),
        sudo_password_configured: sudo_password_configured
            .unwrap_or_else(sudo_password_configured_in_env),
    };
    let protected_enabled = match config
        .value
        .get("security")
        .and_then(|s| s.get("protected_instruction_files"))
    {
        Some(serde_json::Value::Bool(enabled)) => *enabled,
        _ => true,
    };
    let protected_extra_patterns = config_string_list(
        &config.value,
        "security",
        "protected_instruction_extra_patterns",
    );
    let (locked_skills, lock_record_lexical, lock_record_canonical, lock_unreadable) =
        resolve_lock_state(home);
    PolicySnapshot {
        policy,
        timeout,
        mode_label,
        malformed: config.malformed,
        smart_policy: config_smart_policy(&config.value),
        breaker_threshold: config_breaker_threshold(&config.value),
        judge_timeout: judge_timeout(&config.value),
        protected_enabled,
        protected_extra_patterns,
        locked_skills,
        lock_record_lexical,
        lock_record_canonical,
        lock_unreadable,
    }
}
/// One discovered skill directory under a skills root:
/// `(frontmatter name when parseable, directory name, dir path)`.
fn discover_skill_dirs(skills_root: &Path) -> Vec<(Option<String>, String, PathBuf)> {
    fn walk(root: &Path, dir: &Path, out: &mut Vec<(Option<String>, String, PathBuf)>) {
        let Ok(rd) = std::fs::read_dir(dir) else {
            return;
        };
        let mut entries: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|e| e.path())).collect();
        entries.sort();
        for path in entries {
            let name = path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            if path.is_dir() && !path.is_symlink() {
                // Hidden state dirs (.curator_backups, .archive,
                // .hub, .git, ...) never hold live skills.
                if name.starts_with('.') {
                    continue;
                }
                walk(root, &path, out);
            } else if name == "SKILL.md"
                && let Some(parent) = path.parent()
            {
                let dir_name = parent
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default();
                let frontmatter = hermes_skills::parse_skill_file(&path).ok().and_then(|p| {
                    p.frontmatter
                        .get("name")
                        .and_then(serde_json::Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned)
                });
                out.push((frontmatter, dir_name, parent.to_path_buf()));
            }
        }
        let _ = root;
    }
    let mut out = Vec::new();
    walk(skills_root, skills_root, &mut out);
    out
}

/// Resolve the lock state for one snapshot (upstream
/// `_guard_state`): locked names from the ledger matched against
/// discovered skills by directory name OR frontmatter name (the
/// TUI locks by frontmatter `entry.name`; upstream keys by
/// dirname — match either). An unreadable ledger fails closed
/// over every discovered skill.
type LockState = (
    Vec<(String, PathBuf)>,
    PathBuf,
    Option<PathBuf>,
    Option<String>,
);

fn resolve_lock_state(home: &Path) -> LockState {
    let skills_root = home.join(SKILLS_DIR_NAME);
    let record_lexical = normalize_lexically(&skills_root.join(LOCK_LEDGER_FILENAME));
    let record_canonical = std::fs::canonicalize(&record_lexical).ok().or_else(|| {
        let parent = record_lexical.parent()?;
        let name = record_lexical.file_name()?;
        std::fs::canonicalize(parent).ok().map(|p| p.join(name))
    });
    let ledger_path = skills_root.join(LOCK_LEDGER_FILENAME);
    let (locked_names, unreadable): (std::collections::HashSet<String>, Option<String>) =
        match hermes_skills::UsageLedger::load(&ledger_path) {
            Ok(ledger) => (ledger.locked_skill_names().into_iter().collect(), None),
            Err(e) => (std::collections::HashSet::new(), Some(e.to_string())),
        };
    if unreadable.is_none() && locked_names.is_empty() {
        return (Vec::new(), record_lexical, record_canonical, None);
    }
    let mut locked = Vec::new();
    for (frontmatter, dir_name, dir) in discover_skill_dirs(&skills_root) {
        let matched = unreadable.is_some()
            || locked_names.contains(&dir_name)
            || frontmatter
                .as_deref()
                .is_some_and(|fm| locked_names.contains(fm));
        if !matched {
            continue;
        }
        let display = frontmatter.unwrap_or(dir_name);
        let canonical = std::fs::canonicalize(&dir).unwrap_or_else(|_| normalize_lexically(&dir));
        locked.push((display, canonical));
    }
    (locked, record_lexical, record_canonical, unreadable)
}

/// Lock refusal for one judged write candidate set, or `None`
/// (upstream `path_refusal`): the lock record itself, or any path
/// inside a locked skill (lexical or canonical form). Unreadable
/// wraps every hit in the unreadable text.
pub fn locked_write_refusal(
    candidates: &WriteCandidates,
    snapshot: &PolicySnapshot,
) -> Option<String> {
    if snapshot.lock_unreadable.is_none() && snapshot.locked_skills.is_empty() {
        return None;
    }
    let mut reason: Option<String> = None;
    for candidate in candidates.all() {
        if *candidate == snapshot.lock_record_lexical
            || snapshot.lock_record_canonical.as_deref() == Some(candidate)
        {
            reason = Some(LOCK_RECORD_REFUSAL.to_owned());
            break;
        }
        if let Some((name, _)) = snapshot
            .locked_skills
            .iter()
            .find(|(_, dir)| candidate.starts_with(dir))
        {
            reason = Some(locked_skill_refusal(name));
            break;
        }
    }
    match (reason, &snapshot.lock_unreadable) {
        (Some(_), Some(detail)) => Some(locked_unreadable_refusal(detail)),
        (Some(r), None) => Some(r),
        (None, _) => None,
    }
}
/// Terminal verbs whose every path operand is written (upstream
/// `_WRITES_EVERY_OPERAND` + `tee`, subset honestly limited to the
/// commands below).
const LOCK_TERMINAL_WRITE_EVERY: [&str; 19] = [
    "rm", "rmdir", "unlink", "truncate", "shred", "touch", "chmod", "chown", "chgrp", "chattr",
    "setfacl", "mkdir", "mv", "patch", "dos2unix", "unix2dos", "xattr", "tee", "install",
];
/// Terminal verbs writing only to their LAST operand (upstream
/// `_WRITES_LAST_OPERAND`).
const LOCK_TERMINAL_WRITE_LAST: [&str; 4] = ["cp", "ln", "rsync", "scp"];
/// Write-verbs reaching INTO a directory operand recursively
/// (upstream `_RECURSIVE`): an ancestor of a locked skill counts.
const LOCK_TERMINAL_RECURSIVE: [&str; 7] =
    ["rm", "mv", "chmod", "chown", "chgrp", "chattr", "rsync"];
/// In-place editors checked when `-i` is present (upstream
/// `_INPLACE_EDITORS`).
const LOCK_TERMINAL_INPLACE_EDITORS: [&str; 3] = ["sed", "perl", "ruby"];
/// Git subcommands mutating the tree (upstream `_GIT_MUTATIONS`).
const LOCK_TERMINAL_GIT_MUTATIONS: [&str; 17] = [
    "add",
    "am",
    "apply",
    "checkout",
    "clean",
    "commit",
    "merge",
    "mv",
    "pull",
    "rebase",
    "reset",
    "restore",
    "revert",
    "rm",
    "stash",
    "switch",
    "cherry-pick",
];
/// Leading wrapper words skipped before the verb (upstream
/// `_WRAPPERS`).
const LOCK_TERMINAL_WRAPPERS: [&str; 10] = [
    "sudo", "env", "command", "builtin", "exec", "nohup", "setsid", "time", "nice", "xargs",
];
/// Interpreter basenames whose inline code gets the writeish scan
/// (upstream `_INTERPRETERS`).
const LOCK_TERMINAL_INTERPRETERS: [&str; 14] = [
    "node",
    "nodejs",
    "deno",
    "bun",
    "ruby",
    "perl",
    "php",
    "bash",
    "sh",
    "zsh",
    "dash",
    "ksh",
    "pwsh",
    "powershell",
];

/// One shell token for the lock terminal scan (subset tokenizer:
/// quotes and escapes honored; heredoc bodies are NOT skipped —
/// they tokenize as ordinary words, a documented subset limit).
#[derive(Debug, Clone, PartialEq, Eq)]
enum LockTok {
    Word(String),
    Sep,
    Out,
    In,
}

#[allow(unused_assignments)]
fn tokenize_for_lock(command: &str) -> Vec<LockTok> {
    let chars: Vec<char> = command.chars().collect();
    let mut toks: Vec<LockTok> = Vec::new();
    let mut cur = String::new();
    let mut has_cur = false;
    let mut quote: Option<char> = None;
    let mut i = 0usize;
    macro_rules! flush {
        () => {
            if has_cur {
                toks.push(LockTok::Word(std::mem::take(&mut cur)));
                has_cur = false;
            }
        };
    }
    while i < chars.len() {
        let ch = chars[i];
        if quote == Some('\'') {
            if ch == '\'' {
                quote = None;
            } else {
                cur.push(ch);
                has_cur = true;
            }
            i += 1;
            continue;
        }
        if ch == '\\' && quote != Some('\'') && i + 1 < chars.len() {
            cur.push(chars[i + 1]);
            has_cur = true;
            i += 2;
            continue;
        }
        if Some(ch) == quote || (quote.is_none() && (ch == '\'' || ch == '"')) {
            quote = if quote.is_none() { Some(ch) } else { None };
            i += 1;
            continue;
        }
        if quote.is_some() {
            cur.push(ch);
            has_cur = true;
            i += 1;
            continue;
        }
        match ch {
            ' ' | '\t' | '\r' => {
                flush!();
                i += 1;
            }
            '\n' | ';' | '(' | ')' => {
                flush!();
                toks.push(LockTok::Sep);
                i += 1;
            }
            '&' => {
                flush!();
                if chars.get(i + 1) == Some(&'&') {
                    i += 2;
                } else if chars.get(i + 1) == Some(&'>') {
                    i += 1; // &>file: consume &, > handled next round
                    continue;
                } else {
                    i += 1;
                }
                toks.push(LockTok::Sep);
            }
            '|' => {
                flush!();
                if chars.get(i + 1) == Some(&'|') {
                    i += 2;
                } else {
                    i += 1;
                }
                toks.push(LockTok::Sep);
            }
            '>' => {
                flush!();
                i += 1;
                if matches!(chars.get(i), Some('>') | Some('|') | Some('&')) {
                    i += 1;
                }
                toks.push(LockTok::Out);
            }
            '<' => {
                flush!();
                i += 1;
                if chars.get(i) == Some(&'<') {
                    i += 1;
                    if chars.get(i) == Some(&'<') {
                        i += 1; // <<< here-string: target word follows
                    }
                }
                toks.push(LockTok::In);
            }
            _ => {
                cur.push(ch);
                has_cur = true;
                i += 1;
            }
        }
    }
    flush!();
    toks
}

/// Expand one shell word to an absolute lexical path (upstream
/// `_expand` subset): `$VAR`/`${VAR}` from `env` (unknown stays
/// literal), `~`/`~/`, relative-to-`cwd`, lexical normalization;
/// a glob's literal directory prefix stands in for the match set.
fn expand_lock_word(
    word: &str,
    cwd: &Path,
    env: &std::collections::HashMap<String, String>,
) -> PathBuf {
    let mut out = String::with_capacity(word.len());
    let chars: Vec<char> = word.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i] == '$' && i + 1 < chars.len() {
            if chars[i + 1] == '{' {
                if let Some(close) = chars[i + 2..].iter().position(|&c| c == '}') {
                    let name: String = chars[i + 2..i + 2 + close].iter().collect();
                    match env.get(&name) {
                        Some(v) => out.push_str(v),
                        None => {
                            out.push_str("${");
                            out.push_str(&name);
                            out.push('}');
                        }
                    }
                    i = i + 2 + close + 1;
                    continue;
                }
            } else if chars[i + 1].is_ascii_alphabetic() || chars[i + 1] == '_' {
                let mut j = i + 1;
                while j < chars.len() && (chars[j].is_ascii_alphanumeric() || chars[j] == '_') {
                    j += 1;
                }
                let name: String = chars[i + 1..j].iter().collect();
                match env.get(&name) {
                    Some(v) => out.push_str(v),
                    None => {
                        out.push('$');
                        out.push_str(&name);
                    }
                }
                i = j;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    let mut expanded = out;
    if (expanded == "~" || expanded.starts_with("~/"))
        && let Some(home) = env.get("HOME").filter(|h| !h.is_empty())
    {
        expanded = format!("{home}{}", &expanded[1..]);
    }
    if expanded.contains(['*', '?', '[']) {
        let cut = expanded
            .char_indices()
            .find(|(_, c)| matches!(c, '*' | '?' | '['))
            .map(|(idx, _)| idx)
            .unwrap_or(expanded.len());
        let prefix = &expanded[..cut];
        let dir = prefix
            .rsplit_once('/')
            .map(|(d, _)| d)
            .filter(|d| !d.is_empty())
            .unwrap_or("");
        let base = if dir.is_empty() {
            cwd.to_path_buf()
        } else if Path::new(dir).is_absolute() {
            PathBuf::from(dir)
        } else {
            cwd.join(dir)
        };
        return normalize_lexically(&base);
    }
    let path = PathBuf::from(expanded);
    if path.is_absolute() {
        normalize_lexically(&path)
    } else {
        normalize_lexically(&cwd.join(path))
    }
}

/// Raw lock reason when `path` hits the record or a locked skill
/// (lexical + canonical forms; `ancestor` also counts an ancestor
/// of a locked skill for recursive verbs).
fn lock_path_reason(path: &Path, snapshot: &PolicySnapshot, ancestor: bool) -> Option<String> {
    let candidates = write_candidates(&path.to_string_lossy(), path);
    for form in candidates.all() {
        if *form == snapshot.lock_record_lexical
            || snapshot.lock_record_canonical.as_deref() == Some(form)
        {
            return Some(LOCK_RECORD_REFUSAL.to_owned());
        }
        for (name, dir) in &snapshot.locked_skills {
            if form.starts_with(dir)
                || (ancestor && form.as_os_str() != "/" && dir.starts_with(form))
            {
                return Some(locked_skill_refusal(name));
            }
        }
    }
    None
}

fn wrap_lock_reason(reason: String, snapshot: &PolicySnapshot) -> String {
    match &snapshot.lock_unreadable {
        Some(detail) => locked_unreadable_refusal(detail),
        None => reason,
    }
}

/// `NAME=value` shell assignment word (segment-leading only).
fn lock_assignment(word: &str) -> Option<(String, String)> {
    let (name, value) = word.split_once('=')?;
    let valid = !name.is_empty()
        && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        && name
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '_');
    valid.then(|| (name.to_owned(), value.to_owned()))
}

fn lock_writeish_code(code: &str) -> bool {
    const MARKERS: [&str; 13] = [
        "open(",
        ".write",
        "writeFile",
        "unlink",
        "rmtree",
        "rename(",
        "mkdir",
        "makedirs",
        "shutil.",
        "sed -i",
        "cp ",
        "mv ",
        "rm ",
    ];
    code.contains('>') || MARKERS.iter().any(|m| code.contains(m))
}

fn lock_is_interpreter(verb: &str) -> bool {
    LOCK_TERMINAL_INTERPRETERS.contains(&verb)
        || (verb.starts_with("python")
            && verb[6..].chars().all(|c| c.is_ascii_digit() || c == '.')
            && verb.len() > 6)
}

/// The ONE workdir resolver both gates and the terminal
/// executor must agree on: leading-`~`/`~/` expansion against
/// `$HOME` only (the executor's `expand_tilde` semantics);
/// every other character — `$VAR` references and glob
/// metacharacters included — is treated LITERALLY, never
/// env- or glob-expanded. Relative paths join `base_dir`,
/// absolute paths stay absolute, and `.`/`..` normalize
/// lexically. This is deliberately NOT [`expand_lock_word`]
/// (which env/glob-expands shell command words for lock
/// judgment): a real workspace directory whose name contains
/// a `$` or `*` must be judged as the directory the executor
/// will actually enter. The executor (`hermes-tools`
/// `terminal`) implements this same algorithm and then
/// canonicalizes + confines inside the base dir; crate
/// direction (`hermes-agent` depends on `hermes-tools`, never
/// the reverse) is the only reason the body is mirrored
/// there instead of called — agreement is pinned by matching
/// unit tests on both sides.
pub fn resolve_workdir_lexically(base_dir: &Path, workdir: Option<&str>) -> PathBuf {
    let Some(workdir) = workdir.filter(|w| !w.trim().is_empty()) else {
        return base_dir.to_path_buf();
    };
    let expanded = expand_tilde_path(workdir);
    if expanded.is_absolute() {
        normalize_lexically(&expanded)
    } else {
        normalize_lexically(&base_dir.join(expanded))
    }
}

/// Effective starting cwd for a `terminal` call: the call's
/// `workdir` argument resolved lexically against the registry
/// base dir via [`resolve_workdir_lexically`] (the same
/// resolution the executor applies before canonical
/// confinement). Gates judge relative command paths against
/// THIS cwd — the executor runs there — never against the
/// base alone, so a `workdir` pointing into a locked skill
/// cannot smuggle a relative write past the lock guard.
pub fn effective_terminal_cwd(base_dir: &Path, workdir: Option<&str>) -> PathBuf {
    resolve_workdir_lexically(base_dir, workdir)
}

/// Terminal lock subset at an explicit starting cwd (see
/// [`locked_terminal_refusal`] for the refusal rules; gates pass
/// [`effective_terminal_cwd`] so a per-call `workdir` is judged
/// where the command will actually run).
pub fn locked_terminal_refusal_at(
    command: &str,
    cwd: &Path,
    snapshot: &PolicySnapshot,
) -> Option<String> {
    locked_terminal_refusal_inner(command, cwd, snapshot)
}

/// Terminal lock refusal judged from the registry base dir (the
/// no-`workdir` case of [`locked_terminal_refusal_at`]).
pub fn locked_terminal_refusal(
    command: &str,
    base_dir: &Path,
    snapshot: &PolicySnapshot,
) -> Option<String> {
    locked_terminal_refusal_inner(command, base_dir, snapshot)
}

/// Terminal lock subset (upstream `command_refusal`, honestly
/// subsetted): refuse when a redirect target, a write-verb
/// operand, an in-place editor target, a `find -delete/-exec`
/// path, a mutating `git` path (or a locked `cwd`), or writeish
/// interpreter `-c`/`-e` code naming a path lands in a locked
/// skill or on the lock record; refuse `curator unlock` token
/// sequences outright. `cd` only retargets later relative paths.
/// Scripts writing through their own logic are not seen.
fn locked_terminal_refusal_inner(
    command: &str,
    base_dir: &Path,
    snapshot: &PolicySnapshot,
) -> Option<String> {
    if snapshot.lock_unreadable.is_none() && snapshot.locked_skills.is_empty() {
        return None;
    }
    let mut env: std::collections::HashMap<String, String> = std::env::vars().collect();
    let toks = tokenize_for_lock(command);
    let mut segments: Vec<Vec<LockTok>> = vec![Vec::new()];
    for tok in &toks {
        match tok {
            LockTok::Sep => segments.push(Vec::new()),
            other => segments.last_mut().expect("segment").push(other.clone()),
        }
    }
    let mut cwd = base_dir.to_path_buf();
    for seg in &segments {
        // Words vs redirect targets (the word after Out/In is a
        // target, not an operand).
        let mut words: Vec<String> = Vec::new();
        let mut redirects: Vec<String> = Vec::new();
        let mut skip_next_word = false;
        let mut pending_out = false;
        for tok in seg {
            match tok {
                LockTok::Word(w) => {
                    if skip_next_word {
                        if pending_out {
                            redirects.push(w.clone());
                        }
                        skip_next_word = false;
                        pending_out = false;
                    } else {
                        words.push(w.clone());
                    }
                }
                LockTok::Out => {
                    skip_next_word = true;
                    pending_out = true;
                }
                LockTok::In => {
                    skip_next_word = true;
                    pending_out = false;
                }
                LockTok::Sep => {}
            }
        }
        for target in &redirects {
            let path = expand_lock_word(target, &cwd, &env);
            if let Some(reason) = lock_path_reason(&path, snapshot, false) {
                return Some(wrap_lock_reason(reason, snapshot));
            }
        }
        // Agent-run unlock is refused regardless of target skill.
        if words
            .windows(2)
            .any(|w| w[0].eq_ignore_ascii_case("curator") && w[1].eq_ignore_ascii_case("unlock"))
        {
            return Some(LOCK_UNLOCK_REFUSAL.to_owned());
        }
        // Leading assignments update the env overlay; wrappers
        // (and their flags) are skipped to reach the verb.
        let mut idx = 0usize;
        let mut wrapped = false;
        while idx < words.len() {
            if let Some((name, value)) = lock_assignment(&words[idx]) {
                env.insert(name, value);
                idx += 1;
                continue;
            }
            let base = words[idx]
                .rsplit('/')
                .next()
                .unwrap_or(&words[idx])
                .to_lowercase();
            if LOCK_TERMINAL_WRAPPERS.contains(&base.as_str()) {
                wrapped = true;
                idx += 1;
                continue;
            }
            if wrapped && words[idx].starts_with('-') {
                idx += 1;
                continue;
            }
            break;
        }
        if idx >= words.len() {
            continue;
        }
        let rest = &words[idx..];
        let verb = rest[0]
            .rsplit('/')
            .next()
            .unwrap_or(&rest[0])
            .to_lowercase();
        let operands: Vec<&String> = rest[1..]
            .iter()
            .filter(|w| !w.starts_with('-') || w.as_str() == "-")
            .collect();
        let check = |word: &str, ancestor: bool, cwd: &Path, snapshot: &PolicySnapshot| {
            let path = expand_lock_word(word, cwd, &env);
            lock_path_reason(&path, snapshot, ancestor).map(|r| wrap_lock_reason(r, snapshot))
        };
        if verb == "cd" {
            if let Some(op) = operands.first() {
                cwd = expand_lock_word(op, &cwd, &env);
            }
            continue;
        }
        if LOCK_TERMINAL_WRITE_EVERY.contains(&verb.as_str()) {
            let ancestor = LOCK_TERMINAL_RECURSIVE.contains(&verb.as_str());
            for op in &operands {
                if let Some(text) = check(op, ancestor, &cwd, snapshot) {
                    return Some(text);
                }
            }
            continue;
        }
        if LOCK_TERMINAL_WRITE_LAST.contains(&verb.as_str()) {
            if let Some(op) = operands.last()
                && let Some(text) = check(
                    op,
                    LOCK_TERMINAL_RECURSIVE.contains(&verb.as_str()),
                    &cwd,
                    snapshot,
                )
            {
                return Some(text);
            }
            continue;
        }
        if LOCK_TERMINAL_INPLACE_EDITORS.contains(&verb.as_str())
            && rest[1..].iter().any(|a| a.starts_with("-i"))
        {
            for op in &operands {
                if let Some(text) = check(op, false, &cwd, snapshot) {
                    return Some(text);
                }
            }
            continue;
        }
        if verb == "find"
            && rest
                .iter()
                .any(|w| matches!(w.as_str(), "-delete" | "-exec" | "-execdir"))
        {
            for op in &operands {
                if let Some(text) = check(op, true, &cwd, snapshot) {
                    return Some(text);
                }
            }
            continue;
        }
        if verb == "git" {
            let sub = rest.get(1).map(|s| s.to_lowercase()).unwrap_or_default();
            if LOCK_TERMINAL_GIT_MUTATIONS.contains(&sub.as_str()) {
                if let Some(reason) = lock_path_reason(&cwd, snapshot, false) {
                    return Some(wrap_lock_reason(reason, snapshot));
                }
                for op in rest[2..].iter().filter(|w| !w.starts_with('-')) {
                    if let Some(text) = check(op, false, &cwd, snapshot) {
                        return Some(text);
                    }
                }
            }
            continue;
        }
        if lock_is_interpreter(&verb) {
            let code_at = rest
                .iter()
                .position(|w| w == "-c" || w == "-e")
                .and_then(|p| rest.get(p + 1));
            if let Some(code) = code_at
                && lock_writeish_code(code)
            {
                let mut probes: Vec<String> = rest.to_vec();
                for piece in code.split(|c: char| {
                    c.is_whitespace() || matches!(c, ',' | ';' | '(' | ')' | '"' | '\'')
                }) {
                    if !piece.is_empty() {
                        probes.push(piece.to_owned());
                    }
                }
                for w in &probes {
                    if let Some(text) = check(w, false, &cwd, snapshot) {
                        return Some(text);
                    }
                }
            }
            continue;
        }
    }
    None
}
fn expand_tilde_path(path: &str) -> PathBuf {
    if (path == "~" || path.starts_with("~/"))
        && let Ok(home) = std::env::var("HOME")
        && !home.is_empty()
    {
        return PathBuf::from(format!("{home}{}", &path[1..]));
    }
    PathBuf::from(path)
}

/// Normalize `.`/`..` lexically (no filesystem access), mirroring
/// `hermes-tools`' crate-private `normalize_lexically`.
pub fn normalize_lexically(path: &Path) -> PathBuf {
    use std::path::Component;
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    out.push("..");
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    if out.as_os_str().is_empty() {
        out.push(".");
    }
    out
}

/// The two judged forms of a write target, mirroring upstream's
/// normalized-input + realpath pair: the lexical resolution
/// (tilde-expanded, joined under `base_dir` when relative,
/// `.`/`..` normalized) and, when the filesystem allows, the
/// canonical form (the file itself if it exists, else its
/// canonicalized parent plus the final component — so a symlink
/// pointing AT a protected file still matches).
pub struct WriteCandidates {
    pub lexical: PathBuf,
    pub canonical: Option<PathBuf>,
}

pub fn write_candidates(raw: &str, base_dir: &Path) -> WriteCandidates {
    let expanded = expand_tilde_path(raw);
    let joined = if expanded.is_absolute() {
        expanded
    } else {
        base_dir.join(expanded)
    };
    let lexical = normalize_lexically(&joined);
    let canonical = std::fs::canonicalize(&lexical).ok().or_else(|| {
        let parent = lexical.parent()?;
        let name = lexical.file_name()?;
        std::fs::canonicalize(parent).ok().map(|p| p.join(name))
    });
    WriteCandidates { lexical, canonical }
}

impl WriteCandidates {
    pub fn all(&self) -> Vec<&Path> {
        match &self.canonical {
            Some(canonical) => vec![&self.lexical, canonical],
            None => vec![&self.lexical],
        }
    }
}

/// Hermes homes exempt from the project-`.hermes` component rule
/// (upstream `_hermes_exempt_homes`): the active profile home,
/// plus the Hermes root when the profile home is a named profile
/// (`<root>/profiles/<name>`). Both lexical and canonical forms
/// are included so either judged candidate can match.
fn hermes_exempt_homes(profile_home: &Path) -> Vec<PathBuf> {
    let mut homes = vec![profile_home.to_path_buf()];
    if let Ok(canonical) = std::fs::canonicalize(profile_home) {
        homes.push(canonical);
    }
    let mut roots: Vec<PathBuf> = Vec::new();
    for home in homes.clone() {
        if home.file_name().is_some_and(|n| n == "profiles") {
            continue;
        }
        if let Some(profiles) = home.parent()
            && profiles.file_name().is_some_and(|n| n == "profiles")
            && let Some(root) = profiles.parent()
        {
            roots.push(root.to_path_buf());
        }
    }
    homes.extend(roots);
    homes
}

fn is_under_any(path: &Path, roots: &[PathBuf]) -> bool {
    roots.iter().any(|root| path.starts_with(root))
}

/// `fnmatch`-style basename match supporting `*`, `?`, and
/// `[...]` classes (with ranges and `[!...]` negation). Both
/// inputs are expected already case-folded by the caller.
pub fn fnmatch_basename(pattern: &str, name: &str) -> bool {
    let pattern: Vec<char> = pattern.chars().collect();
    let name: Vec<char> = name.chars().collect();
    fn inner(pattern: &[char], name: &[char]) -> bool {
        if pattern.is_empty() {
            return name.is_empty();
        }
        match pattern[0] {
            '*' => (0..=name.len()).any(|skip| inner(&pattern[1..], &name[skip..])),
            '?' => !name.is_empty() && inner(&pattern[1..], &name[1..]),
            '[' => {
                if name.is_empty() {
                    return false;
                }
                let (negated, rest) = match pattern.get(1) {
                    Some('!') => (true, &pattern[2..]),
                    _ => (false, &pattern[1..]),
                };
                let Some(close) = rest.iter().position(|&c| c == ']') else {
                    // Unterminated class: `[` matches literally.
                    return name[0] == '[' && inner(&pattern[1..], &name[1..]);
                };
                let class = &rest[..close];
                let mut hit = false;
                let mut i = 0;
                while i < class.len() {
                    if i + 2 < class.len() && class[i + 1] == '-' {
                        hit |= (class[i]..=class[i + 2]).contains(&name[0]);
                        i += 3;
                    } else {
                        hit |= class[i] == name[0];
                        i += 1;
                    }
                }
                (hit != negated) && inner(&rest[close + 1..], &name[1..])
            }
            expected => !name.is_empty() && name[0] == expected && inner(&pattern[1..], &name[1..]),
        }
    }
    inner(&pattern, &name)
}

/// Protected-instruction label for a write target, or `None` when
/// the path may proceed past this gate. The label is the matched
/// basename for instruction/pattern matches, or the candidate
/// path for the project-`.hermes` rule (upstream returns the
/// candidate for the latter). Residual vs upstream: Rust
/// `to_lowercase` does not apply full Unicode case folding
/// (`ß`→`ss`, `ſ`→`s`), so exotic APFS-fold spellings are not
/// matched here.
pub fn protected_instruction_label(
    candidates: &WriteCandidates,
    profile_home: &Path,
    extra_patterns: &[String],
) -> Option<String> {
    for candidate in candidates.all() {
        let base = candidate.file_name()?.to_string_lossy().into_owned();
        let folded = base.to_lowercase();
        if PROTECTED_INSTRUCTION_BASENAMES.contains(&folded.as_str()) {
            return Some(base);
        }
        if extra_patterns
            .iter()
            .any(|pattern| fnmatch_basename(&pattern.to_lowercase(), &folded))
        {
            return Some(base);
        }
    }
    let exempt = hermes_exempt_homes(profile_home);
    for candidate in candidates.all() {
        if is_under_any(candidate, &exempt) {
            continue;
        }
        let parent_name = candidate.parent().and_then(|p| p.file_name());
        if parent_name.is_some_and(|n| n.eq_ignore_ascii_case(PROJECT_HERMES_DIR_NAME)) {
            return Some(candidate.display().to_string());
        }
    }
    None
}

/// User home for the approval-required paths (`$HOME`, mirroring
/// upstream `expanduser`); `None` when unset/empty.
pub fn user_home() -> Option<PathBuf> {
    std::env::var("HOME")
        .ok()
        .filter(|home| !home.trim().is_empty())
        .map(PathBuf::from)
}

/// Approval class key gating a write target (`ssh_config_write` /
/// `shell_rc_write`), or `None`. Both the judged candidates and
/// the expected paths are compared in lexical and canonical form.
pub fn write_approval_class(
    candidates: &WriteCandidates,
    home: Option<&Path>,
) -> Option<&'static str> {
    let home = home?;
    let mut expected: Vec<(PathBuf, &'static str)> =
        vec![(home.join(".ssh").join("config"), SSH_CONFIG_WRITE_KEY)];
    for name in SHELL_RC_FILE_NAMES {
        expected.push((home.join(name), SHELL_RC_WRITE_KEY));
    }
    for (path, key) in &expected {
        let lexical_expected = normalize_lexically(path);
        let canonical_expected = std::fs::canonicalize(path).ok();
        for candidate in candidates.all() {
            if *candidate == lexical_expected || canonical_expected.as_deref() == Some(candidate) {
                return Some(key);
            }
        }
    }
    None
}

/// Emergency-stop sentinel file name (upstream `agent/estop.py`).
pub const ESTOP_SENTINEL_NAME: &str = "ESTOP";

/// Candidate sentinel paths: the profile home plus the fleet root
/// when the profile sits under `<root>/profiles/<name>`.
pub fn estop_sentinel_paths(profile_home: &Path) -> Vec<PathBuf> {
    let mut paths = vec![profile_home.join(ESTOP_SENTINEL_NAME)];
    if let Some(profiles_dir) = profile_home.parent()
        && profiles_dir.file_name().is_some_and(|n| n == "profiles")
        && let Some(root) = profiles_dir.parent()
    {
        let root_path = root.join(ESTOP_SENTINEL_NAME);
        if !paths.contains(&root_path) {
            paths.push(root_path);
        }
    }
    paths
}

/// Whether the emergency stop is engaged; a stat error on an
/// existing candidate fails safe to engaged (upstream parity).
pub fn estop_is_engaged(profile_home: &Path) -> bool {
    estop_sentinel_paths(profile_home)
        .iter()
        .any(|path| match std::fs::metadata(path) {
            Ok(_) => true,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
            Err(_) => path.exists(),
        })
}

/// Candidate sentinel paths that currently exist, primary first
/// (upstream `_candidate_sentinel_paths` filtered by existence).
pub fn estop_present_paths(profile_home: &Path) -> Vec<PathBuf> {
    estop_sentinel_paths(profile_home)
        .into_iter()
        .filter(|path| path.exists())
        .collect()
}

/// Reason recorded in the sentinel, when readable JSON. Mirrors
/// upstream `get_state` precedence: candidates in order (primary,
/// then fleet root); the first candidate that parses as a JSON
/// object decides (its `reason`, possibly absent); an unreadable
/// or unparseable candidate does not stop the scan — the next
/// candidate is tried, exactly as upstream's suppressed-parse
/// loop continues past a corrupt primary to the fleet root.
pub fn estop_reason(profile_home: &Path) -> Option<String> {
    for path in estop_sentinel_paths(profile_home) {
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        let Ok(value) = serde_json::from_str::<serde_json::Value>(&text) else {
            continue;
        };
        if !value.is_object() {
            continue;
        }
        return value
            .get("reason")
            .and_then(serde_json::Value::as_str)
            .filter(|reason| !reason.is_empty())
            .map(str::to_owned);
    }
    None
}

/// Exact paused notice shown when a new turn is refused.
pub fn estop_paused_notice(profile_home: &Path) -> String {
    match estop_reason(profile_home) {
        Some(reason) => format!(
            "Hermes is paused ({reason}). New work is on hold; run /pause off to pick things back up."
        ),
        None => "Hermes is paused. New work is on hold; run /pause off to pick things back up."
            .to_owned(),
    }
}

/// Engage the emergency stop: write the JSON sentinel (reason +
/// engaged_at) to the PRIMARY (profile-home) sentinel only —
/// upstream `engage` parity. Reads honor both candidates, so a
/// fleet-root sentinel written by an operator still pauses every
/// profile, but pausing one named profile never creates or
/// updates the fleet-root sentinel (which would stop sibling
/// profiles). On write failure the primary is touched empty so
/// the pause still engages fail-safe; `Err` is returned only when
/// neither the JSON write nor the empty touch landed.
pub fn estop_engage(profile_home: &Path, reason: &str) -> Result<(), String> {
    let engaged_at = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0);
    let body = format!(
        "{{\n  \"reason\": {},\n  \"engaged_at\": {engaged_at}\n}}\n",
        serde_json::to_string(reason).unwrap_or_else(|_| "\"\"".to_owned())
    );
    let path = profile_home.join(ESTOP_SENTINEL_NAME);
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    match std::fs::write(&path, &body) {
        Ok(()) => Ok(()),
        Err(write_err) => match std::fs::write(&path, "") {
            Ok(()) => Ok(()),
            Err(_) => Err(format!(
                "cannot write ESTOP sentinel at {}: {write_err}",
                path.display()
            )),
        },
    }
}

/// Locked-skill refusal for write-ish `execute_code` Python
/// source, or `None`. The source is scanned for quoted string
/// literals and bare path-shaped tokens; a candidate landing on
/// the lock record or inside a locked skill refuses (the same
/// [`lock_path_reason`] semantics as terminal writes). Only
/// write-ish source (see the lock terminal write markers:
/// `open(`, `.write`, `shutil.`, …) is judged — a pure read of a
/// locked skill is not a lock violation. This is a subset: paths
/// built by concatenation or `chr()` evasion are not seen, which
/// is why Python classification prompts/denies independently.
pub fn locked_python_refusal(
    code: &str,
    base_dir: &Path,
    snapshot: &PolicySnapshot,
) -> Option<String> {
    if snapshot.lock_unreadable.is_none() && snapshot.locked_skills.is_empty() {
        return None;
    }
    if !lock_writeish_code(code) {
        return None;
    }
    let mut candidates: Vec<String> = Vec::new();
    let mut chars = code.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '"' || ch == '\'' {
            let quote = ch;
            let mut current = String::new();
            while let Some(next) = chars.next() {
                if next == '\\' {
                    if let Some(escaped) = chars.next() {
                        current.push(escaped);
                    }
                } else if next == quote {
                    break;
                } else {
                    current.push(next);
                }
            }
            if current.contains('/') || current.contains('\\') {
                candidates.push(current);
            }
        }
    }
    for token in code.split(|c: char| {
        c.is_whitespace() || matches!(c, ',' | ';' | '(' | ')' | '[' | ']' | '"' | '\'' | '=')
    }) {
        if token.contains('/') && !token.starts_with('#') {
            candidates.push(token.to_owned());
        }
    }
    for candidate in candidates {
        let path = expand_lock_word(&candidate, base_dir, &std::env::vars().collect());
        if let Some(reason) = lock_path_reason(&path, snapshot, false) {
            return Some(wrap_lock_reason(reason, snapshot));
        }
    }
    None
}

/// Disengage everywhere; true when any sentinel was removed.
pub fn estop_disengage(profile_home: &Path) -> bool {
    let mut removed = false;
    for path in estop_sentinel_paths(profile_home) {
        if std::fs::remove_file(&path).is_ok() {
            removed = true;
        }
    }
    removed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effective_terminal_cwd_resolves_workdir_against_base() {
        let base = PathBuf::from("/tmp/hermes-test-base");
        assert_eq!(effective_terminal_cwd(&base, None), base);
        assert_eq!(effective_terminal_cwd(&base, Some("  ")), base);
        assert_eq!(
            effective_terminal_cwd(&base, Some("skills/alpha")),
            base.join("skills").join("alpha")
        );
        assert_eq!(
            effective_terminal_cwd(&base, Some("skills/alpha/../beta")),
            base.join("skills").join("beta"),
            "`..` segments normalize lexically"
        );
        assert_eq!(
            effective_terminal_cwd(&base, Some("/elsewhere/dir")),
            PathBuf::from("/elsewhere/dir"),
            "absolute workdir stays absolute"
        );
        assert_eq!(
            effective_terminal_cwd(&base, Some("./skills/./alpha")),
            base.join("skills").join("alpha")
        );
    }

    #[test]
    fn workdir_resolver_tilde_only_rest_literal() {
        // Regression (M2): the gate must resolve `workdir`
        // exactly like the executor — leading `~` expanded,
        // `$VAR` and glob characters literal, never env/glob
        // expanded. Before the fix the gate env-expanded
        // `$HOME/...` and glob-truncated `a/*/b`, judging a
        // different directory than the executor enters.
        let base = PathBuf::from("/tmp/hermes-test-base");
        assert_eq!(
            resolve_workdir_lexically(&base, Some("$HOME/notes")),
            base.join("$HOME").join("notes"),
            "$VAR stays literal (executor treats it literally)"
        );
        assert_eq!(
            resolve_workdir_lexically(&base, Some("${HOME}/notes")),
            base.join("${HOME}").join("notes"),
            "${{VAR}} stays literal"
        );
        assert_eq!(
            resolve_workdir_lexically(&base, Some("a/*/b")),
            base.join("a").join("*").join("b"),
            "glob metacharacters stay literal, no prefix truncation"
        );
        assert_eq!(
            resolve_workdir_lexically(&base, Some("$weird/../plain")),
            base.join("plain"),
            "literal $ segment still normalizes with `..`"
        );
        if let Ok(home) = std::env::var("HOME")
            && !home.is_empty()
        {
            assert_eq!(
                resolve_workdir_lexically(&base, Some("~")),
                PathBuf::from(&home),
                "bare `~` expands to $HOME like the executor"
            );
            assert_eq!(
                resolve_workdir_lexically(&base, Some("~/notes")),
                PathBuf::from(&home).join("notes")
            );
        }
        assert_eq!(
            resolve_workdir_lexically(&base, Some("~user/notes")),
            base.join("~user").join("notes"),
            "`~user` is not expanded (executor parity)"
        );
        // The gate entry points consumers actually call must
        // agree with the resolver (this is what regressed:
        // `effective_terminal_cwd` env/glob-expanded).
        for workdir in ["$HOME/notes", "a/*/b", "skills/alpha/../beta"] {
            assert_eq!(
                effective_terminal_cwd(&base, Some(workdir)),
                resolve_workdir_lexically(&base, Some(workdir)),
                "effective_terminal_cwd({workdir:?}) must use the literal resolver"
            );
        }
    }

    #[test]
    fn locked_terminal_refusal_at_judges_relative_writes_from_workdir() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let skill_dir = home.join("skills").join("alpha");
        std::fs::create_dir_all(&skill_dir).expect("skill dir");
        std::fs::write(
            skill_dir.join("SKILL.md"),
            "---\nname: alpha\ndescription: test skill\n---\nbody\n",
        )
        .expect("skill file");
        let ledger_path = home.join("skills").join(".usage.json");
        let mut ledger = hermes_skills::UsageLedger::load(&ledger_path).expect("ledger");
        ledger.set_locked("alpha", true).expect("lock");
        drop(ledger);
        let snapshot = build_policy_snapshot(home, false, true);
        // Judged from the base dir, a relative `rm` names a base
        // path outside the locked skill: no refusal (the escape).
        assert!(
            locked_terminal_refusal("rm notes.txt", home, &snapshot).is_none(),
            "base-cwd judgement misses the locked target"
        );
        // Judged from the effective workdir inside the locked
        // skill, the same relative write refuses.
        let cwd = effective_terminal_cwd(home, Some("skills/alpha"));
        let refusal =
            locked_terminal_refusal_at("rm notes.txt", &cwd, &snapshot).expect("lock refusal");
        assert!(refusal.contains("locked"), "{refusal}");
        // A workdir outside the locked skill still passes.
        let cwd = effective_terminal_cwd(home, Some("notes"));
        assert!(
            locked_terminal_refusal_at("rm notes.txt", &cwd, &snapshot).is_none(),
            "unlocked workdir must not refuse"
        );
        // `..` in the workdir that lands back inside the locked
        // skill refuses too (lexical normalization).
        let cwd = effective_terminal_cwd(home, Some("notes/../skills/alpha"));
        assert!(
            locked_terminal_refusal_at("rm notes.txt", &cwd, &snapshot).is_some(),
            "normalized workdir into the locked skill must refuse"
        );
    }

    #[test]
    fn estop_engage_writes_primary_only_and_reads_fleet_root() {
        // Upstream parity (agent/estop.py): engage writes only the
        // profile sentinel; reads honor the fleet root too, so a
        // named-profile pause must not stop sibling profiles.
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();
        let profile = root.join("profiles").join("alice");
        std::fs::create_dir_all(&profile).expect("profile dir");
        estop_engage(&profile, "alice halt").expect("engage");
        assert!(
            profile.join(ESTOP_SENTINEL_NAME).exists(),
            "primary written"
        );
        assert!(
            !root.join(ESTOP_SENTINEL_NAME).exists(),
            "fleet-root sentinel must NOT be written by a profile pause"
        );
        assert!(estop_is_engaged(&profile));
        assert_eq!(estop_reason(&profile).as_deref(), Some("alice halt"));
        // Fleet-root-only sentinel still engages + reasons the profile.
        let other = root.join("profiles").join("bob");
        std::fs::create_dir_all(&other).expect("other profile dir");
        assert!(!estop_is_engaged(&other));
        std::fs::write(
            root.join(ESTOP_SENTINEL_NAME),
            "{\"reason\": \"fleet halt\"}\n",
        )
        .expect("root sentinel");
        assert!(estop_is_engaged(&other), "root sentinel pauses profiles");
        assert_eq!(estop_reason(&other).as_deref(), Some("fleet halt"));
        // Primary precedence: alice's own reason wins over the root's.
        assert_eq!(estop_reason(&profile).as_deref(), Some("alice halt"));
        // Disengage lifts visible sentinels everywhere.
        assert!(estop_disengage(&profile));
        assert!(!estop_is_engaged(&profile));
        assert!(!estop_is_engaged(&other));
    }

    #[test]
    fn estop_reason_skips_corrupt_primary_to_fleet_root() {
        // Upstream get_state: an unparseable primary does not stop
        // the scan; the fleet root's reason is reported.
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path();
        let profile = root.join("profiles").join("alice");
        std::fs::create_dir_all(&profile).expect("profile dir");
        std::fs::write(profile.join(ESTOP_SENTINEL_NAME), "not json").expect("corrupt primary");
        std::fs::write(
            root.join(ESTOP_SENTINEL_NAME),
            "{\"reason\": \"fleet halt\"}\n",
        )
        .expect("root sentinel");
        assert_eq!(estop_reason(&profile).as_deref(), Some("fleet halt"));
        // A parseable primary object without a reason decides (None).
        std::fs::write(profile.join(ESTOP_SENTINEL_NAME), "{}\n").expect("empty object primary");
        assert_eq!(estop_reason(&profile), None);
        let present = estop_present_paths(&profile);
        assert_eq!(present.len(), 2, "both candidates present: {present:?}");
    }

    #[test]
    fn snapshot_sudo_presence_override_wins_over_env() {
        // `Some(_)` is authoritative (snapshot-backed gates);
        // `None` keeps the live-env read exactly as before.
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        assert!(
            build_policy_snapshot_with_sudo(home, false, true, Some(true))
                .policy
                .sudo_password_configured
        );
        assert!(
            !build_policy_snapshot_with_sudo(home, false, true, Some(false))
                .policy
                .sudo_password_configured
        );
        assert_eq!(
            build_policy_snapshot_with_sudo(home, false, true, None)
                .policy
                .sudo_password_configured,
            sudo_password_configured_in_env()
        );
        assert_eq!(
            build_policy_snapshot(home, false, true)
                .policy
                .sudo_password_configured,
            sudo_password_configured_in_env()
        );
    }
}

#[cfg(test)]
mod tool_policy_read_tests {
    use super::*;

    #[test]
    fn tool_policy_applies_managed_rules_even_without_a_user_file() {
        let home = tempfile::tempdir().expect("home");
        let managed = tempfile::tempdir().expect("managed");
        let config = managed.path().join("config.yaml");
        std::fs::write(&config, "approvals: {tools: {terminal: deny}}").expect("admin");
        let read = || tool_config_at(home.path(), managed.path());
        assert_eq!(
            read().expect("admin only")["approvals"]["tools"]["terminal"],
            "deny"
        );
        std::fs::write(
            home.path().join("config.yaml"),
            "approvals: {tools: {terminal: allow, echo: ask}}",
        )
        .expect("user");
        let combined = read().expect("combined");
        assert_eq!(
            combined["approvals"]["tools"],
            serde_json::json!({"terminal":"deny","echo":"ask"})
        );
        std::fs::write(&config, "approvals: {tools: {false: deny}}").expect("bad admin");
        assert!(read().is_err());
    }

    #[test]
    fn tool_policy_rejects_non_string_yaml_rule_keys() {
        let home = tempfile::tempdir().expect("scratch");
        for source in [
            "approvals: {tools: {42: deny}}",
            "approvals: {tools: {true: ask}}",
        ] {
            std::fs::write(home.path().join("config.yaml"), source).expect("policy");
            assert!(read_tool_config(home.path()).is_err());
        }
        std::fs::write(
            home.path().join("config.yaml"),
            "approvals: {tools: {'42': deny}}",
        )
        .expect("policy");
        assert!(read_tool_config(home.path()).is_ok());
    }

    #[cfg(unix)]
    #[test]
    fn tool_policy_refuses_dangling_configuration_links() {
        let home = tempfile::tempdir().expect("scratch");
        assert!(read_tool_config(home.path()).is_ok());
        std::os::unix::fs::symlink("missing", home.path().join("config.yaml")).expect("link");
        assert!(read_tool_config(home.path()).is_err());
    }
}
