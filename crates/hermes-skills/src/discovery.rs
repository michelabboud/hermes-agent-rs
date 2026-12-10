//! Skill discovery + frontmatter parsing.
//!
//! Mirrors `agent/skill_utils.py` (`parse_frontmatter`,
//! `iter_skill_index_files`, `is_excluded_skill_path`) and slice 08 W1:
//! walk each injected root, prune excluded/support dirs, parse the
//! `---` YAML fence, name = frontmatter `name` (≤64 chars) or the skill
//! directory name, description = frontmatter `description` (≤1024) or the
//! first non-heading body line. The index is sorted by (name, root order,
//! path) so resolution has one deterministic winner, matching Python's
//! tier-winner pick.

use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::{SkillsError, io_err};

/// Directories Python scanners always prune (`EXCLUDED_SKILL_DIRS`).
pub const EXCLUDED_DIRS: &[&str] = &[
    ".git",
    ".github",
    ".hub",
    ".archive",
    ".curator_backups",
    ".locks",
    ".hermes-dist",
    ".venv",
    "venv",
    "node_modules",
    "site-packages",
    "__pycache__",
    ".tox",
    ".nox",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
];

/// Support directories inside a skill package: never scanned as standalone
/// skills when a `SKILL.md` sits in the skill dir above them
/// (`SKILL_SUPPORT_DIRS`).
pub const SUPPORT_DIRS: &[&str] = &["references", "templates", "assets", "scripts"];

/// Which tree a root belongs to (informational; priority is root order).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RootTier {
    /// The profile skills dir (`<profile>/skills`).
    Profile,
    /// The bundled skills dir shipped with the app.
    Bundled,
    /// An external dir from config (`skills.external_dirs`).
    External,
}

/// One injected search root. Roots are walked in slice order; earlier
/// roots win name resolution (Python tier order).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillRoot {
    pub path: PathBuf,
    pub tier: RootTier,
}

impl SkillRoot {
    pub fn new(path: impl Into<PathBuf>, tier: RootTier) -> Self {
        Self {
            path: path.into(),
            tier,
        }
    }
}

/// One catalog row (progressive disclosure: name + description only).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillEntry {
    pub name: String,
    pub description: String,
    /// Category path relative to the root (`""` when directly under it).
    pub category: String,
    pub tier: RootTier,
    /// Position of the root in the `discover_skills` input slice.
    pub root_index: usize,
    /// The root this entry was found under.
    pub root: PathBuf,
    /// Path to the skill's `SKILL.md`.
    pub path: PathBuf,
    /// The skill directory (`path.parent()`).
    pub dir: PathBuf,
}

/// Outcome of a discovery scan. Unparseable files are skipped (Python
/// logs and skips unreadable/unparseable files during catalog scan).
#[derive(Debug, Clone, Default)]
pub struct DiscoveryReport {
    pub entries: Vec<SkillEntry>,
    /// `(path, reason)` for files skipped during the scan.
    pub skipped: Vec<(PathBuf, String)>,
}

/// A parsed `SKILL.md`: frontmatter mapping + markdown body after the fence.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedSkill {
    pub frontmatter: Value,
    pub body: String,
}

/// Truncate to `n` chars (Python truncates by character count).
fn truncate_chars(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

/// Python `slugify_skill_name`: lowercase, spaces and `_` become `-`,
/// characters outside `[a-z0-9-]` are stripped, repeated `-` collapse,
/// leading/trailing `-` trimmed.
pub fn slugify(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for ch in name.to_lowercase().chars() {
        let ch = if ch == ' ' || ch == '_' { '-' } else { ch };
        if ch.is_ascii_lowercase() || ch.is_ascii_digit() || ch == '-' {
            out.push(ch);
        }
    }
    let mut collapsed = String::with_capacity(out.len());
    let mut prev_dash = false;
    for ch in out.chars() {
        if ch == '-' {
            if prev_dash {
                continue;
            }
            prev_dash = true;
        } else {
            prev_dash = false;
        }
        collapsed.push(ch);
    }
    collapsed.trim_matches('-').to_string()
}

/// Does `key` (a typed name or slash key) resolve to this entry? Matches
/// on slugified frontmatter name or directory name.
pub fn entry_matches_key(entry: &SkillEntry, key: &str) -> bool {
    let key = key.trim().trim_start_matches('/');
    if key.is_empty() {
        return false;
    }
    let slug = slugify(key);
    let dir_name = entry
        .dir
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    if !slug.is_empty() && (slug == slugify(&entry.name) || slug == slugify(&dir_name)) {
        return true;
    }
    // Exact (case-sensitive) name/dir match as a fallback.
    key == entry.name || key == dir_name
}

/// Split `content` into (frontmatter YAML value, body) at the `---` fences.
///
/// Strict: malformed YAML, or a fence block that is not a mapping, is
/// [`SkillsError::MalformedFrontmatter`] — never a panic. No fence block
/// yields an empty mapping and the whole content as body (Python parity).
/// A leading BOM is stripped first.
pub fn parse_frontmatter(content: &str) -> Result<(Value, String), SkillsError> {
    let content = content.strip_prefix('\u{feff}').unwrap_or(content);
    let Some(rest) = content.strip_prefix("---") else {
        return Ok((Value::Object(Default::default()), content.to_string()));
    };
    // Find the closing fence "\n---\s*\n" within `rest` (Python searches
    // content[3:] for the same pattern).
    let bytes = rest.as_bytes();
    let mut i = 0;
    let mut close: Option<(usize, usize)> = None; // (fence_start, body_start) in rest
    while i + 1 < bytes.len() {
        if bytes[i] == b'\n' && bytes[i + 1] == b'-' {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j] == b'-' {
                j += 1;
            }
            // Fence is exactly "---" (\s* may not swallow extra dashes).
            if j - (i + 1) == 3 {
                let mut k = j;
                while k < bytes.len()
                    && (bytes[k] == b' ' || bytes[k] == b'\t' || bytes[k] == b'\r')
                {
                    k += 1;
                }
                if k < bytes.len() && bytes[k] == b'\n' {
                    close = Some((i, k + 1));
                    break;
                }
                if k == bytes.len() {
                    // Python requires the trailing newline; no match.
                    break;
                }
            }
            i = j;
        } else {
            i += 1;
        }
    }
    let Some((fence_start, body_start)) = close else {
        return Ok((Value::Object(Default::default()), content.to_string()));
    };
    let yaml_text = &rest[..fence_start];
    let body = rest[body_start..].to_string();
    let value = hermes_yaml::parse_yaml_to_value(yaml_text).map_err(|e| {
        SkillsError::MalformedFrontmatter {
            path: PathBuf::new(),
            detail: e.to_string(),
        }
    })?;
    if !value.is_object() && !value.is_null() {
        return Err(SkillsError::MalformedFrontmatter {
            path: PathBuf::new(),
            detail: "frontmatter is not a mapping".to_string(),
        });
    }
    let value = if value.is_null() {
        Value::Object(Default::default())
    } else {
        value
    };
    Ok((value, body))
}

/// Python's lenient fallback: `key: value` line splitting over the fence
/// block. Used by discovery only, after the strict parse fails.
fn line_split_frontmatter(content: &str) -> (Value, String) {
    let content = content.strip_prefix('\u{feff}').unwrap_or(content);
    let Some(rest) = content.strip_prefix("---") else {
        return (Value::Object(Default::default()), content.to_string());
    };
    // Reuse the fence finder by attempting strict parse boundaries: fall
    // back to a simple line scan for the next "---" line.
    let mut yaml_end = None;
    let mut body_start = None;
    let mut offset = 3usize; // after opening fence in `content`
    for line in content[3..].split_inclusive('\n') {
        let trimmed = line.trim();
        if trimmed == "---" {
            yaml_end = Some(offset);
            body_start = Some(offset + line.len());
            break;
        }
        offset += line.len();
    }
    let (Some(yend), Some(bstart)) = (yaml_end, body_start) else {
        return (Value::Object(Default::default()), content.to_string());
    };
    let _ = rest;
    let yaml_text = &content[3..yend];
    let mut map = serde_json::Map::new();
    for line in yaml_text.lines() {
        if let Some((k, v)) = line.split_once(':') {
            map.insert(k.trim().to_string(), Value::String(v.trim().to_string()));
        }
    }
    (Value::Object(map), content[bstart..].to_string())
}

/// Read and strictly parse one `SKILL.md` file. Bytes are decoded lossily
/// (Python reads with `errors="replace"`).
pub fn parse_skill_file(path: &Path) -> Result<ParsedSkill, SkillsError> {
    let bytes = std::fs::read(path).map_err(|e| io_err(path, e))?;
    let text = String::from_utf8_lossy(&bytes);
    let (frontmatter, body) = parse_frontmatter(&text).map_err(|e| match e {
        SkillsError::MalformedFrontmatter { detail, .. } => SkillsError::MalformedFrontmatter {
            path: path.to_path_buf(),
            detail,
        },
        other => other,
    })?;
    Ok(ParsedSkill { frontmatter, body })
}

fn frontmatter_str(frontmatter: &Value, key: &str) -> Option<String> {
    match frontmatter.get(key) {
        Some(Value::String(s)) if !s.trim().is_empty() => Some(s.trim().to_string()),
        _ => None,
    }
}

fn first_body_description(body: &str) -> String {
    for line in body.lines() {
        let t = line.trim();
        if !t.is_empty() && !t.starts_with('#') {
            return truncate_chars(t, 1024);
        }
    }
    String::new()
}

/// True when `path` (under `root`) sits inside a support dir of a skill:
/// some component is a support dir and a `SKILL.md` exists in the dir
/// above that component (Python `is_skill_support_path`).
fn is_support_path(root: &Path, path: &Path) -> bool {
    let Ok(rel) = path.strip_prefix(root) else {
        return false;
    };
    let parts: Vec<_> = rel.components().collect();
    for idx in 0..parts.len().saturating_sub(1) {
        let name = parts[idx].as_os_str().to_string_lossy();
        if SUPPORT_DIRS.contains(&name.as_ref()) {
            let mut skill_dir = root.to_path_buf();
            for p in &parts[..idx] {
                skill_dir.push(p.as_os_str());
            }
            if skill_dir.join("SKILL.md").is_file() {
                return true;
            }
        }
    }
    false
}

/// Walk `roots` and build the sorted catalog. Missing roots are empty.
/// Files that cannot be read or parsed even leniently are reported in
/// [`DiscoveryReport::skipped`]; the scan itself only fails on walker IO
/// errors at the root level.
pub fn discover_skills(roots: &[SkillRoot]) -> Result<DiscoveryReport, SkillsError> {
    let mut report = DiscoveryReport::default();
    for (root_index, root) in roots.iter().enumerate() {
        if !root.path.is_dir() {
            continue;
        }
        let root_path = root.path.clone();
        let walker = ignore::WalkBuilder::new(&root.path)
            .standard_filters(false)
            .hidden(false)
            .git_ignore(false)
            .git_global(false)
            .git_exclude(false)
            .parents(false)
            .follow_links(false)
            .filter_entry(move |entry| {
                let path = entry.path();
                if path == root_path {
                    return true;
                }
                let name = entry.file_name().to_string_lossy();
                if entry.file_type().is_some_and(|t| t.is_dir())
                    && EXCLUDED_DIRS.contains(&name.as_ref())
                {
                    return false;
                }
                !is_support_path(&root_path, path)
            })
            .build();
        for entry in walker {
            let entry = match entry {
                Ok(e) => e,
                Err(err) => {
                    report.skipped.push((root.path.clone(), err.to_string()));
                    continue;
                }
            };
            let path = entry.path();
            if !entry.file_type().is_some_and(|t| t.is_file()) {
                continue;
            }
            if path.file_name().is_none_or(|n| n != "SKILL.md") {
                continue;
            }
            match entry_from_skill_md(root, root_index, path) {
                Ok(e) => report.entries.push(e),
                Err(reason) => report.skipped.push((path.to_path_buf(), reason)),
            }
        }
    }
    report.entries.sort_by(|a, b| {
        a.name
            .cmp(&b.name)
            .then(a.root_index.cmp(&b.root_index))
            .then(a.path.cmp(&b.path))
    });
    Ok(report)
}

fn entry_from_skill_md(
    root: &SkillRoot,
    root_index: usize,
    path: &Path,
) -> Result<SkillEntry, String> {
    let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
    let text = String::from_utf8_lossy(&bytes);
    let (frontmatter, body) = match parse_frontmatter(&text) {
        Ok(v) => v,
        Err(_) => line_split_frontmatter(&text),
    };
    let dir = path.parent().unwrap_or(path).to_path_buf();
    let dir_name = dir
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let name = frontmatter_str(&frontmatter, "name")
        .map(|n| truncate_chars(&n, 64))
        .filter(|n| !n.is_empty())
        .unwrap_or(dir_name);
    let description = frontmatter_str(&frontmatter, "description")
        .map(|d| truncate_chars(&d, 1024))
        .unwrap_or_else(|| first_body_description(&body));
    let category = dir
        .strip_prefix(&root.path)
        .ok()
        .and_then(|rel| rel.parent())
        .map(|p| {
            p.components()
                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join("/")
        })
        .unwrap_or_default();
    Ok(SkillEntry {
        name,
        description,
        category,
        tier: root.tier,
        root_index,
        root: root.path.clone(),
        path: path.to_path_buf(),
        dir,
    })
}
