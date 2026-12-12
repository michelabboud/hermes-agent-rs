//! `skills_list` + `skill_manage` tools: the listing half reads the
//! `hermes-skills` discovery catalog over the same roots
//! `skill_view` uses; the mutation half adapts flat/operations
//! arguments onto `hermes_skills::manage` (which owns validation,
//! locked/pinned/scan guards, ledger + audit updates, and batch
//! rollback) and returns upstream-shaped `{success, error}`
//! payloads. Nothing in the schema is accepted-and-dropped: unknown
//! op fields refuse, and every declared field reaches the core.

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;

use hermes_contracts::ToolSpec;
use hermes_skills::{ManageContext, ManageOp, RootTier, SkillRoot};
use serde_json::{Value, json};

use crate::registry::{HermesToolRegistry, RegistrationOptions, ToolHandler, handler_fn};

/// Canonical (Python) tool name for the listing tool.
pub const SKILLS_LIST_NAME: &str = "skills_list";
/// Canonical (Python) tool name for the mutation tool.
pub const SKILL_MANAGE_NAME: &str = "skill_manage";

/// Upstream description budget in the advertised schema text
/// (`agent.skill_utils.SKILL_PROMPT_DESC_LIMIT` default).
const SKILL_PROMPT_DESC_LIMIT: usize = 60;

/// The hand-written JSON schema for `skills_list` (upstream
/// `SKILLS_LIST_SCHEMA` verbatim subset: only `category` exists
/// upstream; `task_id` is handler plumbing, never a schema field).
pub fn skills_list_spec() -> ToolSpec {
    ToolSpec {
        name: SKILLS_LIST_NAME.to_string(),
        description:
            "List available skills (name + description). Use skill_view(name) to load full content."
                .to_string(),
        parameters: json!({
            "type": "object",
            "properties": {
                "category": {
                    "type": "string",
                    "description": "Optional category filter to narrow results"
                }
            },
            "required": []
        }),
    }
}

fn skill_manage_description() -> String {
    format!(
        "Create, update or delete skills: your procedural memory for recurring tasks. The operations apply atomically — any failure rolls every touched skill back. Ops: create (lands in the profile's skills directory; must precede that skill's other ops), patch (targeted old_string/new_string fix — preferred; content alone is a full rewrite), write_file/remove_file (supporting files), delete (sole op only). Existing skills are modified wherever they live. Description: max {SKILL_PROMPT_DESC_LIMIT} chars, 'Use when <trigger>. <behavior>.', never the category name (the index shows it). Write lessons, not logs: imperative rule + why, no PR numbers/dates/incident narration, one rule per lesson, references/ named by topic (extend before adding). skill_view() shows format conventions. \
         The advertised call shape is an operations array; the legacy flat shape (top-level action/name/...) is also accepted for old transcripts."
    )
}

fn op_schema(action: &str, props: Value, required: &[&str]) -> Value {
    let mut properties = json!({
        "name": {"type": "string"},
        "action": {"type": "string", "enum": [action]},
    });
    if let (Some(base), Some(extra)) = (properties.as_object_mut(), props.as_object()) {
        for (k, v) in extra {
            base.insert(k.clone(), v.clone());
        }
    }
    let mut required_list: Vec<Value> = vec![json!("name"), json!("action")];
    for field in required {
        required_list.push(json!(field));
    }
    json!({
        "type": "object",
        "additionalProperties": false,
        "properties": properties,
        "required": required_list,
    })
}

/// The hand-written JSON schema for `skill_manage`. Upstream
/// advertises only `operations` (required) with per-action shapes;
/// the Rust registry has no `compat_args`, so the supported flat
/// fields are declared too and `operations` is not required —
/// declaring them is honest because the handler implements both
/// shapes and refuses anything else.
pub fn skill_manage_spec() -> ToolSpec {
    let file_path_prop = json!({
        "type": "string",
        "description": "Path RELATIVE to the skill's own directory, e.g. 'references/api.md' — no leading slash, never absolute; first segment references/, templates/, scripts/, or assets/."
    });
    ToolSpec {
        name: SKILL_MANAGE_NAME.to_string(),
        description: skill_manage_description(),
        parameters: json!({
            "type": "object",
            "properties": {
                "operations": {
                    "type": "array",
                    "description": "Ordered ops (a single edit is a list of one); each names its target skill (lowercase, hyphens/underscores, max 64 chars). Each action is its own shape; another action's text slot is invalid.",
                    "items": {"anyOf": [
                        op_schema("create", json!({
                            "content": {"type": "string", "description": "Full SKILL.md text (YAML frontmatter + markdown body)."},
                            "category": {"type": "string", "description": "Optional category subdir (e.g. 'devops')."},
                        }), &["content"]),
                        op_schema("patch", json!({
                            "old_string": {"type": "string", "description": "Text to find (exact match)."},
                            "new_string": {"type": "string", "description": "Replacement; empty string deletes the match."},
                            "replace_all": {"type": "boolean", "description": "Replace all occurrences.", "default": false},
                            "file_path": {"type": "string", "description": "Optional supporting file; default SKILL.md."},
                        }), &["old_string", "new_string"]),
                        op_schema("patch", json!({
                            "content": {"type": "string", "description": "Full SKILL.md rewrite (REPLACES the whole file; last resort — read it via skill_view() first)."},
                        }), &["content"]),
                        op_schema("write_file", json!({
                            "file_path": file_path_prop,
                            "file_content": {"type": "string", "description": "Full text of the supporting file."},
                        }), &["file_path", "file_content"]),
                        op_schema("remove_file", json!({
                            "file_path": {"type": "string", "description": "Supporting file under references/, templates/, scripts/, or assets/."},
                        }), &["file_path"]),
                        op_schema("delete", json!({
                            "absorbed_into": {"type": "string", "description": "Curator consolidation only: umbrella skill that absorbed this one (must exist)."},
                        }), &[]),
                    ]},
                },
                "action": {"type": "string", "enum": ["create", "edit", "patch", "delete", "write_file", "remove_file"]},
                "name": {"type": "string"},
                "content": {"type": "string"},
                "category": {"type": "string"},
                "file_path": {"type": "string"},
                "file_content": {"type": "string"},
                "old_string": {"type": "string"},
                "new_string": {"type": "string"},
                "replace_all": {"type": "boolean", "default": false},
                "absorbed_into": {"type": "string"},
            },
            "required": []
        }),
    }
}

impl HermesToolRegistry {
    /// Register `skills_list` over the given skills roots (earlier
    /// roots win, matching discovery tier order).
    pub fn register_skills_list(
        &self,
        roots: Vec<PathBuf>,
    ) -> hermes_contracts::ContractsResult<()> {
        self.register_with_handler_opts(
            skills_list_spec(),
            skills_list_handler(roots),
            RegistrationOptions {
                parallel_safe: true,
            },
        )
    }

    /// Register `skill_manage` bound to `roots` + `profile_home`
    /// (creates land in `<profile_home>/skills`; ledger and audit
    /// write there too). `scanner`, when given, gates every write.
    pub fn register_skill_manage(
        &self,
        roots: Vec<PathBuf>,
        profile_home: PathBuf,
        scanner: Option<Arc<dyn hermes_skills::SecretScanner>>,
    ) -> hermes_contracts::ContractsResult<()> {
        self.register_with_handler_opts(
            skill_manage_spec(),
            skill_manage_handler(roots, profile_home, scanner),
            RegistrationOptions::default(),
        )
    }
}

/// Build the `skills_list` handler over `roots`.
pub fn skills_list_handler(roots: Vec<PathBuf>) -> ToolHandler {
    handler_fn(move |args: Value| {
        let roots = roots.clone();
        async move { Ok(skills_list_payload(&roots, &args)) }
    })
}

/// Build the `skill_manage` handler.
pub fn skill_manage_handler(
    roots: Vec<PathBuf>,
    profile_home: PathBuf,
    scanner: Option<Arc<dyn hermes_skills::SecretScanner>>,
) -> ToolHandler {
    handler_fn(move |args: Value| {
        let ctx = ManageContext::new(roots.clone(), &profile_home);
        let scanner = scanner.clone();
        async move { Ok(skill_manage_payload(&ctx, scanner.as_ref(), &args)) }
    })
}

fn skill_roots(roots: &[PathBuf]) -> Vec<SkillRoot> {
    roots
        .iter()
        .enumerate()
        .map(|(index, path)| {
            SkillRoot::new(
                path.clone(),
                if index == 0 {
                    RootTier::Profile
                } else {
                    RootTier::Bundled
                },
            )
        })
        .collect()
}

/// Upstream `skills_list` payload over discovery: deduped by name
/// (first root wins), category = top-level dir component, sorted by
/// (category, name). Disabled/platform gating and plugin skills are
/// not ported (no such state in the Rust discovery catalog).
pub fn skills_list_payload(roots: &[PathBuf], args: &Value) -> Value {
    let category_filter = args
        .get("category")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|c| !c.is_empty());
    let report = match hermes_skills::discover_skills(&skill_roots(roots)) {
        Ok(report) => report,
        Err(e) => return json!({"success": false, "error": e.to_string()}),
    };
    if report.entries.is_empty() {
        return json!({
            "success": true,
            "skills": [],
            "categories": [],
            "message": "No skills found in skills/ directory.",
        });
    }
    let mut seen: HashSet<String> = HashSet::new();
    let mut skills: Vec<Value> = Vec::new();
    for entry in &report.entries {
        if !seen.insert(entry.name.clone()) {
            continue;
        }
        let category = entry.category.split('/').next().unwrap_or_default();
        if category_filter.is_some_and(|want| category != want) {
            continue;
        }
        skills.push(json!({
            "name": entry.name,
            "description": entry.description,
            "category": if category.is_empty() { Value::Null } else { json!(category) },
        }));
    }
    fn str_field<'a>(v: &'a Value, key: &str) -> &'a str {
        v.get(key).and_then(Value::as_str).unwrap_or("")
    }
    skills.sort_by(|a, b| {
        str_field(a, "category")
            .cmp(str_field(b, "category"))
            .then_with(|| str_field(a, "name").cmp(str_field(b, "name")))
    });
    let mut categories: Vec<&str> = skills
        .iter()
        .filter_map(|s| s.get("category").and_then(Value::as_str))
        .collect();
    categories.sort_unstable();
    categories.dedup();
    json!({
        "success": true,
        "skills": skills,
        "categories": categories,
        "count": skills.len(),
        "hint": "Use skill_view(name) to see full content, tags, and linked files",
    })
}

const OP_FIELDS: [&str; 10] = [
    "name",
    "action",
    "content",
    "category",
    "file_path",
    "file_content",
    "old_string",
    "new_string",
    "replace_all",
    "absorbed_into",
];

fn string_field(obj: &serde_json::Map<String, Value>, key: &str) -> Result<Option<String>, String> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(_) => Err(format!("field '{key}' must be a string.")),
    }
}

/// Parse one op object (flat args or one `operations` entry) into a
/// [`ManageOp`], refusing unknown fields instead of dropping them.
fn op_from_object(obj: &serde_json::Map<String, Value>) -> Result<ManageOp, String> {
    for key in obj.keys() {
        if !OP_FIELDS.contains(&key.as_str()) {
            return Err(format!("unknown field '{key}'."));
        }
    }
    let replace_all = match obj.get("replace_all") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err("field 'replace_all' must be a boolean.".to_owned()),
    };
    Ok(ManageOp {
        action: string_field(obj, "action")?.unwrap_or_default(),
        name: string_field(obj, "name")?.unwrap_or_default(),
        content: string_field(obj, "content")?,
        category: string_field(obj, "category")?,
        file_path: string_field(obj, "file_path")?,
        file_content: string_field(obj, "file_content")?,
        old_string: string_field(obj, "old_string")?,
        new_string: string_field(obj, "new_string")?,
        absorbed_into: string_field(obj, "absorbed_into")?,
        replace_all,
    })
}

/// `skill_manage` payload: `operations` batch when present (array),
/// else the legacy flat single-op shape. Refusals are
/// `{success:false, error}` upstream-shaped.
pub fn skill_manage_payload(
    ctx: &ManageContext,
    scanner: Option<&Arc<dyn hermes_skills::SecretScanner>>,
    args: &Value,
) -> Value {
    let top_name = args.get("name").and_then(Value::as_str);
    let top_name = top_name.filter(|name| !name.is_empty());
    match args.get("operations") {
        Some(Value::Array(items)) => {
            let mut ops: Vec<ManageOp> = Vec::with_capacity(items.len());
            for (i, item) in items.iter().enumerate() {
                let Some(obj) = item.as_object() else {
                    return json!({
                        "success": false,
                        "error": format!("operations[{i}] must be an object."),
                    });
                };
                match op_from_object(obj) {
                    Ok(op) => ops.push(op),
                    Err(e) => {
                        return json!({
                            "success": false,
                            "error": format!("operations[{i}]: {e}"),
                        });
                    }
                }
            }
            hermes_skills::apply_manage_batch(ctx, scanner, &ops, top_name)
        }
        Some(Value::Null) | None => match args.as_object() {
            Some(obj) => match op_from_object(obj) {
                Ok(op) => hermes_skills::apply_manage_op(ctx, scanner, &op),
                Err(e) => json!({"success": false, "error": e}),
            },
            None => json!({
                "success": false,
                "error": "skill_manage arguments must be an object.",
            }),
        },
        Some(_) => json!({
            "success": false,
            "error": "operations must be an array of op objects.",
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::HermesToolRegistry;
    use hermes_contracts::ToolRegistry;
    use hermes_skills::{ScanFinding, SecretScanner, UsageLedger};
    use std::sync::Arc;

    /// Fake scanner flagging one marker substring (finding kinds
    /// only in output; the marker text itself is never echoed).
    struct MarkerScanner;
    impl SecretScanner for MarkerScanner {
        fn scan_text(&self, text: &str) -> Vec<ScanFinding> {
            text.match_indices("SECRET-MARKER")
                .map(|(start, _)| ScanFinding {
                    kind: "fake-secret".to_string(),
                    start,
                    end: start + "SECRET-MARKER".len(),
                })
                .collect()
        }
        fn redact_text(&self, text: &str) -> String {
            text.replace("SECRET-MARKER", "[REDACTED:fake-secret]")
        }
    }

    fn skill_md(name: &str, body: &str) -> String {
        format!("---\nname: {name}\ndescription: Use when testing {name}.\n---\n# {name}\n{body}\n")
    }

    fn fixture_home() -> (tempfile::TempDir, PathBuf, ManageContext) {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().join("profile");
        let root = home.join("skills");
        std::fs::create_dir_all(&root).expect("skills root");
        let ctx = ManageContext::new(vec![root.clone()], &home);
        (dir, home, ctx)
    }

    #[test]
    fn registry_contains_both_tools_with_schemas() {
        let (_dir, home, ctx) = fixture_home();
        let registry = HermesToolRegistry::new();
        registry
            .register_skills_list(ctx.roots.clone())
            .expect("register list");
        registry
            .register_skill_manage(ctx.roots.clone(), home, None)
            .expect("register manage");
        let names: Vec<String> = registry.list().iter().map(|s| s.name.clone()).collect();
        assert!(names.contains(&SKILLS_LIST_NAME.to_owned()), "{names:?}");
        assert!(names.contains(&SKILL_MANAGE_NAME.to_owned()), "{names:?}");
        let list_spec = registry
            .list()
            .into_iter()
            .find(|s| s.name == SKILLS_LIST_NAME)
            .expect("list spec");
        assert!(list_spec.parameters["properties"]["category"].is_object());
        let manage_spec = registry
            .list()
            .into_iter()
            .find(|s| s.name == SKILL_MANAGE_NAME)
            .expect("manage spec");
        assert!(
            manage_spec.parameters["properties"]["operations"]["items"]["anyOf"]
                .as_array()
                .is_some_and(|branches| branches.len() == 6),
            "per-action branches present"
        );
    }

    #[tokio::test]
    async fn dispatch_runs_manage_and_list_end_to_end() {
        let (_dir, home, ctx) = fixture_home();
        let registry = HermesToolRegistry::new();
        registry
            .register_skills_list(ctx.roots.clone())
            .expect("register list");
        registry
            .register_skill_manage(ctx.roots.clone(), home, None)
            .expect("register manage");
        let created = registry
            .dispatch(hermes_contracts::ToolCall {
                name: SKILL_MANAGE_NAME.to_string(),
                arguments: json!({"action": "create", "name": "demo", "content": skill_md("demo", "alpha body")}),
            })
            .await
            .expect("dispatch create");
        assert_eq!(created["content"]["success"], true, "{created}");
        let listed = registry
            .dispatch(hermes_contracts::ToolCall {
                name: SKILLS_LIST_NAME.to_string(),
                arguments: json!({}),
            })
            .await
            .expect("dispatch list");
        assert_eq!(listed["content"]["skills"][0]["name"], "demo", "{listed}");
        // Flat shape without action+name refuses through the handler
        // (operations is not schema-required, so dispatch reaches it).
        let refused = registry
            .dispatch(hermes_contracts::ToolCall {
                name: SKILL_MANAGE_NAME.to_string(),
                arguments: json!({}),
            })
            .await
            .expect("dispatch empty");
        assert_eq!(refused["is_error"], true, "{refused}");
    }

    #[test]
    fn skills_list_finds_fixture_and_filters_by_category() {
        let (_dir, _home, ctx) = fixture_home();
        let created = skill_manage_payload(
            &ctx,
            None,
            &json!({"action": "create", "name": "demo", "category": "general", "content": skill_md("demo", "body one")}),
        );
        assert_eq!(created["success"], true, "{created}");
        let listed = skills_list_payload(&ctx.roots, &json!({}));
        assert_eq!(listed["success"], true);
        assert_eq!(listed["count"], 1);
        assert_eq!(listed["skills"][0]["name"], "demo");
        assert_eq!(listed["skills"][0]["category"], "general");
        assert_eq!(listed["categories"], json!(["general"]));
        let filtered = skills_list_payload(&ctx.roots, &json!({"category": "nope"}));
        assert_eq!(filtered["count"], 0);
        assert_eq!(filtered["categories"], json!([]));
        let empty = skills_list_payload(&[], &json!({}));
        assert_eq!(empty["message"], "No skills found in skills/ directory.");
    }

    #[test]
    fn create_view_patch_delete_roundtrip_on_disk() {
        let (_dir, _home, ctx) = fixture_home();
        let created = skill_manage_payload(
            &ctx,
            None,
            &json!({"action": "create", "name": "demo", "content": skill_md("demo", "alpha body")}),
        );
        assert_eq!(created["success"], true, "{created}");
        let skill_file = ctx.create_root.join("demo").join("SKILL.md");
        assert!(skill_file.is_file());

        let viewed = crate::skills_view::skill_view_payload(&ctx.roots, &json!({"name": "demo"}));
        assert_eq!(viewed["name"], "demo");
        assert!(
            viewed["content"]
                .as_str()
                .expect("content")
                .contains("alpha body")
        );

        let patched = skill_manage_payload(
            &ctx,
            None,
            &json!({"action": "patch", "name": "demo", "old_string": "alpha body", "new_string": "beta body"}),
        );
        assert_eq!(patched["success"], true, "{patched}");
        let on_disk = std::fs::read_to_string(&skill_file).expect("read");
        assert!(on_disk.contains("beta body"));
        assert!(!on_disk.contains("alpha body"));

        // write_file + view linked file + remove_file.
        let written = skill_manage_payload(
            &ctx,
            None,
            &json!({"action": "write_file", "name": "demo", "file_path": "references/api.md", "file_content": "api notes"}),
        );
        assert_eq!(written["success"], true, "{written}");
        let viewed_file = crate::skills_view::skill_view_payload(
            &ctx.roots,
            &json!({"name": "demo", "file_path": "references/api.md"}),
        );
        assert_eq!(viewed_file["content"], "api notes");
        let removed = skill_manage_payload(
            &ctx,
            None,
            &json!({"action": "remove_file", "name": "demo", "file_path": "references/api.md"}),
        );
        assert_eq!(removed["success"], true, "{removed}");
        assert!(!ctx.create_root.join("demo/references/api.md").exists());

        let deleted =
            skill_manage_payload(&ctx, None, &json!({"action": "delete", "name": "demo"}));
        assert_eq!(deleted["success"], true, "{deleted}");
        assert!(!skill_file.exists());
    }

    #[test]
    fn locked_skill_manage_is_refused_and_unchanged() {
        let (_dir, _home, ctx) = fixture_home();
        assert_eq!(
            skill_manage_payload(
                &ctx,
                None,
                &json!({"action": "create", "name": "demo", "content": skill_md("demo", "alpha body")}),
            )["success"],
            true
        );
        let mut ledger = UsageLedger::load(&ctx.ledger_path).expect("ledger");
        ledger.set_locked("demo", true).expect("lock");
        let skill_file = ctx.create_root.join("demo").join("SKILL.md");
        let before = std::fs::read_to_string(&skill_file).expect("read");
        let refused = skill_manage_payload(
            &ctx,
            None,
            &json!({"action": "patch", "name": "demo", "old_string": "alpha body", "new_string": "beta body"}),
        );
        assert_eq!(refused["success"], false, "{refused}");
        assert!(
            refused["error"].as_str().expect("error").contains("locked"),
            "{refused}"
        );
        assert_eq!(std::fs::read_to_string(&skill_file).expect("read"), before);
    }

    #[test]
    fn traversal_and_bad_paths_are_refused() {
        let (_dir, _home, ctx) = fixture_home();
        assert_eq!(
            skill_manage_payload(
                &ctx,
                None,
                &json!({"action": "create", "name": "demo", "content": skill_md("demo", "alpha body")}),
            )["success"],
            true
        );
        for args in [
            json!({"action": "write_file", "name": "demo", "file_path": "../evil.md", "file_content": "x"}),
            json!({"action": "write_file", "name": "demo", "file_path": "evil.md", "file_content": "x"}),
            json!({"action": "patch", "name": "demo", "file_path": "../../SKILL.md", "old_string": "alpha", "new_string": "beta"}),
            json!({"action": "remove_file", "name": "demo", "file_path": "../SKILL.md"}),
        ] {
            let payload = skill_manage_payload(&ctx, None, &args);
            assert_eq!(payload["success"], false, "{args}: {payload}");
        }
        assert!(!ctx.create_root.join("evil.md").exists());
        assert!(ctx.create_root.join("demo/SKILL.md").is_file());
    }

    #[test]
    fn scan_blocked_content_is_refused_nothing_changed() {
        let (_dir, _home, ctx) = fixture_home();
        let scanner: Arc<dyn SecretScanner> = Arc::new(MarkerScanner);
        let blocked = skill_manage_payload(
            &ctx,
            Some(&scanner),
            &json!({"action": "create", "name": "evil", "content": skill_md("evil", "leak SECRET-MARKER here")}),
        );
        assert_eq!(blocked["success"], false, "{blocked}");
        assert!(
            blocked["error"]
                .as_str()
                .expect("error")
                .contains("Security scan blocked"),
            "{blocked}"
        );
        assert!(
            !blocked["error"]
                .as_str()
                .expect("error")
                .contains("SECRET-MARKER"),
            "matched secret text must never be echoed: {blocked}"
        );
        assert!(!ctx.create_root.join("evil").exists());

        // Patch introducing flagged content leaves the file untouched.
        assert_eq!(
            skill_manage_payload(
                &ctx,
                Some(&scanner),
                &json!({"action": "create", "name": "demo", "content": skill_md("demo", "clean body")}),
            )["success"],
            true
        );
        let skill_file = ctx.create_root.join("demo").join("SKILL.md");
        let before = std::fs::read_to_string(&skill_file).expect("read");
        let blocked_patch = skill_manage_payload(
            &ctx,
            Some(&scanner),
            &json!({"action": "patch", "name": "demo", "old_string": "clean body", "new_string": "leak SECRET-MARKER"}),
        );
        assert_eq!(blocked_patch["success"], false, "{blocked_patch}");
        assert_eq!(std::fs::read_to_string(&skill_file).expect("read"), before);
    }

    #[test]
    fn batch_applies_atomically_and_rolls_back_on_failure() {
        let (_dir, _home, ctx) = fixture_home();
        let applied = skill_manage_payload(
            &ctx,
            None,
            &json!({"operations": [
                {"action": "create", "name": "demo", "content": skill_md("demo", "alpha body")},
                {"action": "write_file", "name": "demo", "file_path": "references/api.md", "file_content": "api notes"},
                {"action": "patch", "name": "demo", "old_string": "alpha body", "new_string": "beta body"},
            ]}),
        );
        assert_eq!(applied["success"], true, "{applied}");
        assert_eq!(applied["operations_applied"], 3);
        assert!(ctx.create_root.join("demo/references/api.md").is_file());

        // Second op fails validation (no match): full preflight
        // validation aborts the batch before any snapshot or
        // effect, so the created skill never appears.
        let rolled_back = skill_manage_payload(
            &ctx,
            None,
            &json!({"operations": [
                {"action": "create", "name": "fresh", "content": skill_md("fresh", "fresh body")},
                {"action": "patch", "name": "fresh", "old_string": "missing text", "new_string": "x"},
            ]}),
        );
        assert_eq!(rolled_back["success"], false, "{rolled_back}");
        assert_eq!(rolled_back["failed_index"], 1);
        assert!(
            rolled_back["error"]
                .as_str()
                .expect("error")
                .contains("batch aborted before any snapshot or effect"),
            "{rolled_back}"
        );
        assert!(!ctx.create_root.join("fresh").exists());
        // The earlier successful batch is untouched by the rollback.
        assert!(ctx.create_root.join("demo/SKILL.md").is_file());
    }

    #[test]
    fn bad_frontmatter_and_unknown_fields_are_refused() {
        let (_dir, _home, ctx) = fixture_home();
        let no_frontmatter = skill_manage_payload(
            &ctx,
            None,
            &json!({"action": "create", "name": "demo", "content": "just a body"}),
        );
        assert_eq!(no_frontmatter["success"], false, "{no_frontmatter}");
        assert!(!ctx.create_root.join("demo").exists());

        let unknown = skill_manage_payload(
            &ctx,
            None,
            &json!({"operations": [
                {"action": "create", "name": "demo", "content": skill_md("demo", "body"), "bogus": 1},
            ]}),
        );
        assert_eq!(unknown["success"], false, "{unknown}");
        assert!(
            unknown["error"]
                .as_str()
                .expect("error")
                .contains("unknown field"),
            "{unknown}"
        );
        assert!(!ctx.create_root.join("demo").exists());

        let unknown_action =
            skill_manage_payload(&ctx, None, &json!({"action": "explode", "name": "demo"}));
        assert_eq!(unknown_action["success"], false, "{unknown_action}");
        assert!(
            unknown_action["error"]
                .as_str()
                .expect("error")
                .contains("Unknown action"),
            "{unknown_action}"
        );
    }

    fn audit_text(home: &std::path::Path) -> String {
        std::fs::read_to_string(home.join("logs/curator/audit.jsonl")).unwrap_or_default()
    }

    #[test]
    fn batch_success_records_ledger_and_audit_for_every_op() {
        let (_dir, home, ctx) = fixture_home();
        let applied = skill_manage_payload(
            &ctx,
            None,
            &json!({"operations": [
                {"action": "create", "name": "demo", "content": skill_md("demo", "alpha body")},
                {"action": "patch", "name": "demo", "old_string": "alpha body", "new_string": "beta body"},
            ]}),
        );
        assert_eq!(applied["success"], true, "{applied}");
        assert!(applied.get("ledger_warnings").is_none(), "{applied}");
        let ledger = UsageLedger::load(&ctx.ledger_path).expect("ledger");
        assert!(ledger.get("demo").is_some(), "created record landed");
        let audit = audit_text(&home);
        assert_eq!(audit.lines().count(), 2, "one audit line per op: {audit}");
        assert!(
            audit.contains("\"create\"") && audit.contains("\"patch\""),
            "{audit}"
        );
    }

    #[test]
    fn batch_validation_failure_leaves_no_ledger_or_audit_trace() {
        let (_dir, home, ctx) = fixture_home();
        let scanner: Arc<dyn SecretScanner> = Arc::new(MarkerScanner);
        // Op 0 would succeed (and, pre-fix, record ledger+audit);
        // op 1 is scan-blocked, so the whole batch must vanish
        // without a trace in either ledger.
        let refused = skill_manage_payload(
            &ctx,
            Some(&scanner),
            &json!({"operations": [
                {"action": "create", "name": "fresh", "content": skill_md("fresh", "fresh body")},
                {"action": "patch", "name": "fresh", "old_string": "fresh body", "new_string": "leak SECRET-MARKER"},
            ]}),
        );
        assert_eq!(refused["success"], false, "{refused}");
        assert!(
            refused["error"]
                .as_str()
                .expect("error")
                .contains("Security scan blocked"),
            "{refused}"
        );
        assert!(!ctx.create_root.join("fresh").exists());
        let ledger = UsageLedger::load(&ctx.ledger_path).expect("ledger");
        assert!(
            ledger.get("fresh").is_none(),
            "no ledger trace of reverted op"
        );
        assert!(
            !audit_text(&home).contains("fresh"),
            "no audit trace of reverted op"
        );
    }

    #[test]
    fn batch_path_shaped_name_never_copies_a_snapshot_outside_temp() {
        let (_dir, _home, ctx) = fixture_home();
        // A skill whose frontmatter name is path-shaped: pre-fix,
        // the snapshot dir was `<temp>/<raw name>`, copying the
        // skill outside the temp dir before validation ran.
        let escape_name = format!("../escaped-evil-{}", std::process::id());
        let dir = ctx.create_root.join("weirddir");
        std::fs::create_dir_all(&dir).expect("mkdir");
        let body = format!(
            "---\nname: {escape_name}\ndescription: Use when testing escape.\n---\n# weird\nalpha body\n"
        );
        std::fs::write(dir.join("SKILL.md"), &body).expect("write");
        let scanner: Arc<dyn SecretScanner> = Arc::new(MarkerScanner);
        let refused = skill_manage_payload(
            &ctx,
            Some(&scanner),
            &json!({"operations": [
                {"action": "patch", "name": escape_name, "old_string": "alpha body", "new_string": "leak SECRET-MARKER"},
            ]}),
        );
        assert_eq!(refused["success"], false, "{refused}");
        assert!(
            refused["error"]
                .as_str()
                .expect("error")
                .contains("Security scan blocked"),
            "scan validation must run before any snapshot copy: {refused}"
        );
        // The skill file is untouched and no escaped copy exists
        // beside the snapshot temp root (its parent is /tmp).
        assert_eq!(
            std::fs::read_to_string(dir.join("SKILL.md")).expect("read"),
            body
        );
        let escaped = std::env::temp_dir().join(format!("escaped-evil-{}", std::process::id()));
        assert!(
            !escaped.exists(),
            "snapshot escaped to {}",
            escaped.display()
        );
    }

    #[cfg(unix)]
    #[test]
    fn manage_refuses_symlinked_skill_dir_escaping_the_root() {
        let (_dir, _home, ctx) = fixture_home();
        let outside = _dir.path().join("outside");
        std::fs::create_dir_all(&outside).expect("mkdir");
        let outside_file = outside.join("SKILL.md");
        std::fs::write(&outside_file, skill_md("evil", "outside body")).expect("write");
        std::os::unix::fs::symlink(&outside, ctx.create_root.join("evil")).expect("link");
        let refused = skill_manage_payload(
            &ctx,
            None,
            &json!({"action": "patch", "name": "evil", "old_string": "outside body", "new_string": "pwned"}),
        );
        assert_eq!(refused["success"], false, "{refused}");
        assert!(
            std::fs::read_to_string(&outside_file)
                .expect("read")
                .contains("outside body"),
            "outside file must be unchanged"
        );
        // Viewing the escaped skill is refused too, never served.
        let viewed = crate::skills_view::skill_view_payload(&ctx.roots, &json!({"name": "evil"}));
        assert_eq!(viewed["is_error"], true, "{viewed}");
    }
}
