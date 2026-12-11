//! `skill_view` tool: load one discovered skill's full `SKILL.md`
//! by name from the caller's skills roots (profile first, then the
//! effective-root and Python-home catalogs when diverted). This is
//! the loading half of the skills catalog the context assembler
//! advertises in the system prompt (the `hermes-skills` crate owns
//! discovery/indexing; this tool owns the model-facing read).

use std::path::PathBuf;

use hermes_contracts::ToolSpec;
use serde_json::{Value, json};

use crate::registry::{HermesToolRegistry, RegistrationOptions, ToolHandler, handler_fn};

/// Canonical (Python) tool name.
pub const SKILL_VIEW_NAME: &str = "skill_view";
/// Cap on returned skill body characters (skills are prompts, not
/// data dumps; anything past this is truncated with a note).
const MAX_SKILL_CHARS: usize = 200_000;

/// The hand-written JSON schema for `skill_view`.
pub fn skill_view_spec() -> ToolSpec {
    ToolSpec {
        name: SKILL_VIEW_NAME.to_string(),
        description: "Load the full instructions of one skill by name (from the skills catalog in the system prompt). Returns the SKILL.md content so you can follow it for this task.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Skill name exactly as listed in the catalog (e.g. 'github-code-review')"
                }
            },
            "required": ["name"]
        }),
    }
}

impl HermesToolRegistry {
    /// Register `skill_view` bound to the given skills roots
    /// (earlier roots win, matching discovery tier order).
    pub fn register_skill_view(
        &self,
        roots: Vec<PathBuf>,
    ) -> hermes_contracts::ContractsResult<()> {
        self.register_with_handler_opts(
            skill_view_spec(),
            skill_view_handler(roots),
            RegistrationOptions {
                parallel_safe: true,
            },
        )
    }
}

/// Build the `skill_view` handler over `roots`.
pub fn skill_view_handler(roots: Vec<PathBuf>) -> ToolHandler {
    handler_fn(move |args: Value| {
        let roots = roots.clone();
        async move { Ok(skill_view_payload(&roots, &args)) }
    })
}

fn error_payload(message: String) -> Value {
    json!({"error": message, "is_error": true})
}

/// Find `<root>/[<category>/]<name>/SKILL.md` for `name`, first root
/// winning. Flat skills sit directly under the root; categorized
/// skills sit one level deeper.
fn find_skill_file(roots: &[PathBuf], name: &str) -> Option<PathBuf> {
    for root in roots {
        let flat = root.join(name).join("SKILL.md");
        if flat.is_file() {
            return Some(flat);
        }
        let Ok(categories) = std::fs::read_dir(root) else {
            continue;
        };
        for category in categories.flatten() {
            let candidate = category.path().join(name).join("SKILL.md");
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

fn skill_view_payload(roots: &[PathBuf], args: &Value) -> Value {
    let Some(name) = args.get("name").and_then(Value::as_str) else {
        return error_payload("skill_view: missing required field 'name'".to_string());
    };
    let name = name.trim();
    if name.is_empty() {
        return error_payload("skill_view: missing required field 'name'".to_string());
    }
    let Some(path) = find_skill_file(roots, name) else {
        return error_payload(format!(
            "skill_view: no skill named '{name}' found in the configured skills directories"
        ));
    };
    match std::fs::read_to_string(&path) {
        Ok(text) => {
            let (content, truncated) = if text.chars().count() > MAX_SKILL_CHARS {
                let head: String = text.chars().take(MAX_SKILL_CHARS).collect();
                (format!("{head}\n…(truncated)"), true)
            } else {
                (text, false)
            };
            json!({
                "name": name,
                "path": path.display().to_string(),
                "content": content,
                "truncated": truncated,
            })
        }
        Err(e) => error_payload(format!("skill_view: cannot read {}: {e}", path.display())),
    }
}

/// The skill file path type alias kept for callers that only need
/// existence checks (tests, catalog builders).
pub fn skill_file_for(roots: &[PathBuf], name: &str) -> Option<PathBuf> {
    find_skill_file(roots, name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::path::Path;

    fn write_skill(root: &Path, category: &str, name: &str, body: &str) -> PathBuf {
        let dir = root.join(category).join(name);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let file = dir.join("SKILL.md");
        std::fs::write(&file, body).expect("write");
        file
    }

    #[test]
    fn loads_categorized_and_flat_skills_first_root_wins() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().join("skills");
        write_skill(&root, "general", "demo", "demo body");
        let payload = skill_view_payload(std::slice::from_ref(&root), &json!({"name": "demo"}));
        assert_eq!(payload["content"], "demo body");
        assert_eq!(payload["name"], "demo");

        // Flat layout directly under the root.
        let flat_dir = root.join("flatty");
        std::fs::create_dir_all(&flat_dir).expect("mkdir");
        std::fs::write(flat_dir.join("SKILL.md"), "flat body").expect("write");
        let payload = skill_view_payload(std::slice::from_ref(&root), &json!({"name": "flatty"}));
        assert_eq!(payload["content"], "flat body");

        // Earlier root wins over later roots.
        let other = dir.path().join("other");
        write_skill(&other, "general", "demo", "other body");
        let payload = skill_view_payload(&[root.clone(), other], &json!({"name": "demo"}));
        assert_eq!(payload["content"], "demo body");
    }

    #[test]
    fn missing_name_and_unknown_skill_are_error_payloads() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().join("skills");
        let payload = skill_view_payload(std::slice::from_ref(&root), &json!({}));
        assert_eq!(payload["is_error"], true);
        let payload = skill_view_payload(&[root], &json!({"name": "nope"}));
        assert_eq!(payload["is_error"], true);
        assert!(payload["error"].as_str().expect("msg").contains("nope"));
    }
}
