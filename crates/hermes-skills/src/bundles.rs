//! Skill bundles (`agent/skill_bundles.py`): YAML files in a bundles dir
//! (`name`, `description`, `skills: [...]`, optional `instruction`); the
//! file stem is the fallback name. A bundle wins over a same-slug skill in
//! slash dispatch. Bad files are skipped by [`load_bundles`] (Python logs
//! and skips) but [`load_bundle_file`] is strict.

use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::SkillsError;
use crate::discovery::slugify;
use crate::io_err;

/// One parsed bundle file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bundle {
    pub name: String,
    pub slug: String,
    pub description: String,
    /// Member skill names in declared load order.
    pub skills: Vec<String>,
    pub instruction: Option<String>,
    pub path: PathBuf,
}

/// Result of loading a bundle's members (see `SkillsManager::load_bundle`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BundleLoad {
    pub bundle_name: String,
    /// Members actually loaded, in declared order.
    pub loaded: Vec<String>,
    /// Members skipped (missing or scanner-blocked), in declared order.
    pub missing: Vec<String>,
    /// Joined scaffold text (`[Skill: name]` blocks + optional instruction).
    pub text: String,
}

fn yaml_str(v: &Value, key: &str) -> Option<String> {
    match v.get(key) {
        Some(Value::String(s)) if !s.trim().is_empty() => Some(s.trim().to_string()),
        _ => None,
    }
}

/// Strictly parse one bundle YAML file. Name falls back to the file stem;
/// the slug must be non-empty and `skills` a non-empty list.
pub fn load_bundle_file(path: &Path) -> Result<Bundle, SkillsError> {
    let invalid = |detail: String| SkillsError::InvalidBundle {
        path: path.to_path_buf(),
        detail,
    };
    let text = std::fs::read_to_string(path).map_err(|e| io_err(path, e))?;
    let data = hermes_yaml::parse_yaml_to_value(&text).map_err(|e| invalid(e.to_string()))?;
    if !data.is_object() {
        return Err(invalid("is not a mapping".to_string()));
    }
    let stem = path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    let name = yaml_str(&data, "name").unwrap_or(stem);
    if name.trim().is_empty() {
        return Err(invalid("has no name".to_string()));
    }
    let skills: Vec<String> = match data.get("skills") {
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(|i| match i {
                Value::String(s) if !s.trim().is_empty() => Some(s.trim().to_string()),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    };
    if skills.is_empty() {
        return Err(invalid("has no skills list".to_string()));
    }
    let slug = slugify(&name);
    if slug.is_empty() {
        return Err(invalid("yielded empty slug".to_string()));
    }
    Ok(Bundle {
        name,
        slug,
        description: yaml_str(&data, "description").unwrap_or_default(),
        skills,
        instruction: yaml_str(&data, "instruction"),
        path: path.to_path_buf(),
    })
}

/// Scan a bundles dir: `*.yaml` (sorted) then `*.yml` (sorted), bad files
/// skipped, duplicate slugs keep the first (Python `scan_bundles`).
/// A missing dir yields an empty list.
pub fn load_bundles(dir: &Path) -> Vec<Bundle> {
    let mut files: Vec<PathBuf> = Vec::new();
    for ext in ["yaml", "yml"] {
        let mut matched: Vec<PathBuf> = match std::fs::read_dir(dir) {
            Ok(rd) => rd
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().is_some_and(|x| x == ext) && p.is_file())
                .collect(),
            Err(_) => Vec::new(),
        };
        matched.sort();
        files.extend(matched);
    }
    let mut out: Vec<Bundle> = Vec::new();
    for f in files {
        if let Ok(b) = load_bundle_file(&f)
            && !out.iter().any(|x: &Bundle| x.slug == b.slug)
        {
            out.push(b);
        }
    }
    out
}

/// Resolve a slash key to a bundle by slug (leading `/` stripped,
/// `_`/`-` equivalent via slugify).
pub fn resolve_bundle<'a>(bundles: &'a [Bundle], key: &str) -> Option<&'a Bundle> {
    let slug = slugify(key.trim().trim_start_matches('/'));
    if slug.is_empty() {
        return None;
    }
    bundles.iter().find(|b| b.slug == slug)
}
