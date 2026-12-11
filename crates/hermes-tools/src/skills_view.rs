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

/// The hand-written JSON schema for `skill_view` (upstream
/// `SKILL_VIEW_SCHEMA` subset: `name` + `file_path`; plugin-qualified
/// names and template preprocessing are not ported).
pub fn skill_view_spec() -> ToolSpec {
    ToolSpec {
        name: SKILL_VIEW_NAME.to_string(),
        description: "Load a skill's SKILL.md, or one of its linked references, templates or scripts. The first call returns SKILL.md; call again with file_path to read one linked file.".to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "The skill name (use skills_list to see available skills)"
                },
                "file_path": {
                    "type": "string",
                    "description": "OPTIONAL: Path to a linked file within the skill (e.g., 'references/api.md', 'templates/config.yaml', 'scripts/validate.py'). Omit to get the main SKILL.md content."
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

/// Serve one linked file inside a skill directory (upstream
/// `_serve_skill_file` subset): traversal refused, containment
/// enforced by `hermes_skills::resolve_within_skill_dir`, binary
/// files reported by size instead of decoded.
fn serve_skill_file(skill_dir: &std::path::Path, name: &str, file_path: &str) -> Value {
    if hermes_skills::has_traversal_component(file_path) {
        return error_payload("skill_view: Path traversal ('..') is not allowed.".to_string());
    }
    let target = match hermes_skills::resolve_within_skill_dir(skill_dir, file_path) {
        Ok(target) => target,
        Err(e) => return error_payload(format!("skill_view: {e}")),
    };
    if !target.is_file() {
        return json!({
            "error": format!("skill_view: File '{file_path}' not found in skill '{name}'."),
            "available_files": hermes_skills::available_skill_files(skill_dir),
            "hint": "Use one of the available file paths listed above",
            "is_error": true,
        });
    }
    let bytes = match std::fs::read(&target) {
        Ok(bytes) => bytes,
        Err(e) => {
            return error_payload(format!("skill_view: cannot read '{file_path}': {e}"));
        }
    };
    let file_name = target
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| file_path.to_string());
    let Ok(text) = String::from_utf8(bytes.clone()) else {
        return json!({
            "name": name,
            "file": file_path,
            "is_binary": true,
            "content": format!("[Binary file: {file_name}, size: {} bytes]", bytes.len()),
        });
    };
    let (content, truncated) = if text.chars().count() > MAX_SKILL_CHARS {
        let head: String = text.chars().take(MAX_SKILL_CHARS).collect();
        (format!("{head}\n…(truncated)"), true)
    } else {
        (text, false)
    };
    let file_type = target
        .extension()
        .map(|ext| format!(".{}", ext.to_string_lossy()))
        .unwrap_or_default();
    json!({
        "name": name,
        "file": file_path,
        "content": content,
        "file_type": file_type,
        "truncated": truncated,
    })
}

pub(crate) fn skill_view_payload(roots: &[PathBuf], args: &Value) -> Value {
    let Some(name) = args.get("name").and_then(Value::as_str) else {
        return error_payload("skill_view: missing required field 'name'".to_string());
    };
    let name = name.trim();
    if name.is_empty() {
        return error_payload("skill_view: missing required field 'name'".to_string());
    }
    if let Some(err) = hermes_skills::skill_lookup_path_error(name) {
        return error_payload(format!("skill_view: {err}"));
    }
    let Some(path) = find_skill_file(roots, name) else {
        return error_payload(format!(
            "skill_view: no skill named '{name}' found in the configured skills directories"
        ));
    };
    if let Some(file_path) = args
        .get("file_path")
        .and_then(Value::as_str)
        .filter(|p| !p.trim().is_empty())
        && let Some(skill_dir) = path.parent()
    {
        return serve_skill_file(skill_dir, name, file_path);
    }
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
    fn serves_linked_files_and_binary_and_refuses_traversal() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().join("skills");
        let file = write_skill(&root, "general", "demo", "demo body");
        let skill_dir = file.parent().expect("skill dir");
        std::fs::create_dir_all(skill_dir.join("references")).expect("mkdir");
        std::fs::write(skill_dir.join("references/api.md"), "api body").expect("write");
        std::fs::write(skill_dir.join("references/blob.bin"), [0xff, 0xfe, 0x00]).expect("write");
        std::fs::write(dir.path().join("secret.txt"), "outside").expect("write");

        let payload = skill_view_payload(
            std::slice::from_ref(&root),
            &json!({"name": "demo", "file_path": "references/api.md"}),
        );
        assert_eq!(payload["content"], "api body");
        assert_eq!(payload["file"], "references/api.md");
        assert_eq!(payload["file_type"], ".md");

        let payload = skill_view_payload(
            std::slice::from_ref(&root),
            &json!({"name": "demo", "file_path": "references/blob.bin"}),
        );
        assert_eq!(payload["is_binary"], true);
        assert_eq!(payload["content"], "[Binary file: blob.bin, size: 3 bytes]");

        let payload = skill_view_payload(
            std::slice::from_ref(&root),
            &json!({"name": "demo", "file_path": "../secret.txt"}),
        );
        assert_eq!(payload["is_error"], true);
        assert!(
            payload["error"]
                .as_str()
                .expect("msg")
                .contains("traversal"),
            "{payload}"
        );

        let payload = skill_view_payload(
            std::slice::from_ref(&root),
            &json!({"name": "demo", "file_path": "references/missing.md"}),
        );
        assert_eq!(payload["is_error"], true);
        assert_eq!(
            payload["available_files"]["references"][0],
            "references/api.md"
        );

        // Traversal / absolute skill names never escape the roots.
        for evil in ["../secret", "/etc/passwd", "..\\secret"] {
            let payload = skill_view_payload(std::slice::from_ref(&root), &json!({"name": evil}));
            assert_eq!(payload["is_error"], true, "{evil}: {payload}");
        }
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
