//! Wave 2 file-tool tests: `write_file` atomic writes, `patch`
//! unique-match rules, `search_files` pagination/output modes, and
//! the foreground `terminal` tool. All filesystem work happens under
//! per-test `TempDir`s; no test binds a port or touches a real home.

use hermes_contracts::{ToolCall, ToolRegistry};
use hermes_tools::HermesToolRegistry;
use serde_json::{Value, json};
use tempfile::TempDir;

fn registry(dir: &TempDir) -> HermesToolRegistry {
    let registry = HermesToolRegistry::with_base_dir(dir.path());
    registry.register_file_tools().unwrap();
    registry.register_terminal().unwrap();
    registry.register_file_read().unwrap();
    registry
}

async fn call(registry: &HermesToolRegistry, name: &str, arguments: Value) -> Value {
    registry
        .dispatch(ToolCall {
            name: name.to_string(),
            arguments,
        })
        .await
        .unwrap()
}

// --- write_file ---

#[tokio::test]
async fn write_creates_parent_dirs_atomically_and_verifies() {
    let dir = TempDir::new().unwrap();
    let registry = registry(&dir);
    let out = call(
        &registry,
        "write_file",
        json!({"path": "a/b/c.txt", "content": "hello\n"}),
    )
    .await;
    assert_eq!(out["is_error"], json!(false), "{out}");
    let payload = &out["content"];
    assert_eq!(payload["bytes_written"], json!(6));
    assert_eq!(payload["dirs_created"], json!(true));
    assert_eq!(payload["verified"], json!(true));
    assert!(
        payload["resolved_path"]
            .as_str()
            .unwrap()
            .ends_with("a/b/c.txt"),
        "{payload}"
    );
    assert_eq!(payload["files_modified"][0], payload["resolved_path"]);
    assert_eq!(
        std::fs::read_to_string(dir.path().join("a/b/c.txt")).unwrap(),
        "hello\n"
    );
}

#[tokio::test]
async fn write_overwrite_reports_no_dir_creation_and_preserves_crlf() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("f.txt");
    std::fs::write(&path, "a\r\nb\r\n").unwrap();
    let registry = registry(&dir);
    let out = call(
        &registry,
        "write_file",
        json!({"path": "f.txt", "content": "x\ny\n"}),
    )
    .await;
    assert_eq!(out["content"]["dirs_created"], json!(false), "{out}");
    assert_eq!(std::fs::read(&path).unwrap(), b"x\r\ny\r\n");
}

#[tokio::test]
async fn write_refuses_read_file_display_text_and_directories() {
    let dir = TempDir::new().unwrap();
    std::fs::create_dir(dir.path().join("subdir")).unwrap();
    let registry = registry(&dir);

    let out = call(
        &registry,
        "write_file",
        json!({"path": "x.txt", "content": "1|alpha\n2|beta\n3|gamma\n"}),
    )
    .await;
    assert_eq!(out["is_error"], json!(true), "{out}");
    assert!(
        out["error"]
            .as_str()
            .unwrap()
            .contains("internal read_file"),
        "{out}"
    );
    assert!(!dir.path().join("x.txt").exists());

    let out = call(
        &registry,
        "write_file",
        json!({"path": "subdir", "content": "data"}),
    )
    .await;
    assert_eq!(out["is_error"], json!(true), "{out}");
    assert!(
        out["error"].as_str().unwrap().contains("Is a directory"),
        "{out}"
    );
}

// --- patch ---

#[tokio::test]
async fn patch_unique_match_returns_diff_and_writes() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("f.txt");
    std::fs::write(&path, "one\ntwo\nthree\n").unwrap();
    let registry = registry(&dir);
    let out = call(
        &registry,
        "patch",
        json!({"path": "f.txt", "old_string": "two", "new_string": "TWO"}),
    )
    .await;
    assert_eq!(out["is_error"], json!(false), "{out}");
    let payload = &out["content"];
    assert_eq!(payload["success"], json!(true), "{payload}");
    let diff = payload["diff"].as_str().unwrap();
    assert!(diff.contains("-two\n+TWO\n"), "{diff}");
    assert!(diff.contains("@@"), "{diff}");
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "one\nTWO\nthree\n");
}

#[tokio::test]
async fn patch_refuses_ambiguous_match_without_replace_all() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("f.txt");
    std::fs::write(&path, "dup\ndup\n").unwrap();
    let registry = registry(&dir);
    let out = call(
        &registry,
        "patch",
        json!({"path": "f.txt", "old_string": "dup", "new_string": "x"}),
    )
    .await;
    assert_eq!(out["is_error"], json!(true), "{out}");
    assert!(
        out["error"].as_str().unwrap().contains("must be unique"),
        "{out}"
    );
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "dup\ndup\n");

    // replace_all lifts the refusal.
    let out = call(
        &registry,
        "patch",
        json!({"path": "f.txt", "old_string": "dup", "new_string": "x", "replace_all": true}),
    )
    .await;
    assert_eq!(out["is_error"], json!(false), "{out}");
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "x\nx\n");
}

#[tokio::test]
async fn patch_not_found_missing_file_and_empty_old_string() {
    let dir = TempDir::new().unwrap();
    std::fs::write(dir.path().join("f.txt"), "abc\n").unwrap();
    let registry = registry(&dir);

    let out = call(
        &registry,
        "patch",
        json!({"path": "f.txt", "old_string": "zzz", "new_string": "q"}),
    )
    .await;
    assert_eq!(out["is_error"], json!(true), "{out}");
    assert!(
        out["error"]
            .as_str()
            .unwrap()
            .contains("Could not find match"),
        "{out}"
    );

    let out = call(
        &registry,
        "patch",
        json!({"path": "missing.txt", "old_string": "a", "new_string": "b"}),
    )
    .await;
    assert!(
        out["error"]
            .as_str()
            .unwrap()
            .contains("Failed to read file"),
        "{out}"
    );

    let out = call(
        &registry,
        "patch",
        json!({"path": "f.txt", "old_string": "", "new_string": "b"}),
    )
    .await;
    assert!(
        out["error"].as_str().unwrap().contains("must not be empty"),
        "{out}"
    );
}

#[tokio::test]
async fn patch_already_applied_is_success_noop() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("f.txt");
    std::fs::write(&path, "one\nTWO\nthree\n").unwrap();
    let registry = registry(&dir);
    let out = call(
        &registry,
        "patch",
        json!({"path": "f.txt", "old_string": "two", "new_string": "TWO"}),
    )
    .await;
    assert_eq!(out["is_error"], json!(false), "{out}");
    let payload = &out["content"];
    assert_eq!(payload["success"], json!(true));
    assert_eq!(payload["no_change"], json!(true));
    assert!(
        payload["note"]
            .as_str()
            .unwrap()
            .contains("already applied"),
        "{payload}"
    );
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "one\nTWO\nthree\n");
}

// --- search_files ---

fn search_tree() -> TempDir {
    let dir = TempDir::new().unwrap();
    std::fs::write(
        dir.path().join("a.rs"),
        "fn needle() {}\nsafe line\nneedle again\n",
    )
    .unwrap();
    std::fs::write(dir.path().join("b.py"), "needle in py\n").unwrap();
    std::fs::create_dir(dir.path().join("sub")).unwrap();
    std::fs::write(dir.path().join("sub/c.txt"), "nothing here\n").unwrap();
    std::fs::write(dir.path().join(".hidden"), "needle hidden\n").unwrap();
    dir
}

#[tokio::test]
async fn search_content_pagination_and_truncation() {
    let dir = search_tree();
    let registry = registry(&dir);
    let root = dir.path().to_string_lossy().to_string();

    let out = call(
        &registry,
        "search_files",
        json!({"pattern": "needle", "path": root}),
    )
    .await;
    assert_eq!(out["is_error"], json!(false), "{out}");
    let payload = &out["content"];
    assert_eq!(payload["total_count"], json!(3), "{payload}");
    assert!(payload.get("truncated").is_none(), "{payload}");
    let matches = payload["matches"]
        .as_array()
        .expect("matches array (<5 rows)");
    assert_eq!(matches.len(), 3);
    assert!(matches[0]["path"].as_str().unwrap().ends_with("a.rs"));
    assert_eq!(matches[0]["line"], json!(1));
    assert_eq!(matches[1]["line"], json!(3));
    assert!(matches[2]["path"].as_str().unwrap().ends_with("b.py"));
    // The dotfile is hidden-filtered by the walker.
    assert!(payload.to_string().contains("a.rs"));

    let out = call(
        &registry,
        "search_files",
        json!({"pattern": "needle", "path": root, "limit": 2}),
    )
    .await;
    let payload = &out["content"];
    assert_eq!(payload["matches"].as_array().unwrap().len(), 2);
    assert_eq!(payload["truncated"], json!(true));
    assert_eq!(payload["total_count_is_lower_bound"], json!(true));

    let out = call(
        &registry,
        "search_files",
        json!({"pattern": "needle", "path": root, "limit": 2, "offset": 2}),
    )
    .await;
    let payload = &out["content"];
    assert_eq!(payload["matches"].as_array().unwrap().len(), 1);
    assert!(
        payload["matches"][0]["path"]
            .as_str()
            .unwrap()
            .ends_with("b.py")
    );
}

#[tokio::test]
async fn search_modes_glob_context_and_file_target() {
    let dir = search_tree();
    let registry = registry(&dir);
    let root = dir.path().to_string_lossy().to_string();

    // Regex, not literal.
    let out = call(
        &registry,
        "search_files",
        json!({"pattern": "nee.*le", "path": root}),
    )
    .await;
    assert_eq!(out["content"]["total_count"], json!(3), "{out}");

    // count mode.
    let out = call(
        &registry,
        "search_files",
        json!({"pattern": "needle", "path": root, "output_mode": "count"}),
    )
    .await;
    let payload = &out["content"];
    assert_eq!(payload["total_count"], json!(3), "{payload}");
    let counts = payload["counts"].as_object().unwrap();
    assert_eq!(counts.len(), 2);
    assert!(counts.values().all(|v| v.as_u64().is_some()));

    // files_only mode.
    let out = call(
        &registry,
        "search_files",
        json!({"pattern": "needle", "path": root, "output_mode": "files_only"}),
    )
    .await;
    assert_eq!(
        out["content"]["files"].as_array().unwrap().len(),
        2,
        "{out}"
    );

    // file_glob filter.
    let out = call(
        &registry,
        "search_files",
        json!({"pattern": "needle", "path": root, "file_glob": "*.rs"}),
    )
    .await;
    assert_eq!(out["content"]["total_count"], json!(2), "{out}");

    // Context rows.
    std::fs::write(dir.path().join("ctx.txt"), "before\nneedle\n after\n").unwrap();
    let out = call(
        &registry,
        "search_files",
        json!({"pattern": "needle", "path": dir.path().join("ctx.txt").to_string_lossy(), "context": 1}),
    )
    .await;
    let matches = out["content"]["matches"].as_array().expect("context rows");
    let lines: Vec<u64> = matches
        .iter()
        .map(|m| m["line"].as_u64().unwrap())
        .collect();
    assert_eq!(lines, [1, 2, 3], "{matches:?}");

    // target=files with a glob.
    let out = call(
        &registry,
        "search_files",
        json!({"pattern": "*.rs", "target": "files", "path": root}),
    )
    .await;
    let files = out["content"]["files"].as_array().expect("files list");
    assert_eq!(files.len(), 1, "{out}");
    assert!(files[0].as_str().unwrap().ends_with("a.rs"));

    let out = call(
        &registry,
        "search_files",
        json!({"pattern": "c.txt", "target": "files", "path": root}),
    )
    .await;
    let files = out["content"]["files"].as_array().expect("files list");
    assert_eq!(files.len(), 1, "{out}");
    assert!(files[0].as_str().unwrap().ends_with("c.txt"));
}

#[tokio::test]
async fn search_errors_are_payloads() {
    let dir = search_tree();
    let registry = registry(&dir);

    let out = call(
        &registry,
        "search_files",
        json!({"pattern": "(", "path": dir.path().to_string_lossy()}),
    )
    .await;
    assert_eq!(out["is_error"], json!(true), "{out}");
    assert!(
        out["error"].as_str().unwrap().contains("Invalid regex"),
        "{out}"
    );

    let out = call(
        &registry,
        "search_files",
        json!({"pattern": "", "path": dir.path().to_string_lossy()}),
    )
    .await;
    assert_eq!(out["is_error"], json!(true), "{out}");
    assert!(
        out["error"]
            .as_str()
            .unwrap()
            .contains("missing required argument(s): pattern"),
        "{out}"
    );

    let out = call(
        &registry,
        "search_files",
        json!({"pattern": "x", "path": dir.path().join("missing_dir").to_string_lossy()}),
    )
    .await;
    assert!(
        out["error"].as_str().unwrap().contains("Path not found"),
        "{out}"
    );
}

#[tokio::test]
async fn search_many_matches_densify_path_grouped() {
    let dir = TempDir::new().unwrap();
    let mut body = String::new();
    for i in 0..8 {
        body.push_str(&format!("needle {i}\n"));
    }
    std::fs::write(dir.path().join("many.txt"), body).unwrap();
    let registry = registry(&dir);
    let out = call(
        &registry,
        "search_files",
        json!({"pattern": "needle", "path": dir.path().to_string_lossy()}),
    )
    .await;
    let payload = &out["content"];
    assert_eq!(payload["total_count"], json!(8), "{payload}");
    let text = payload["matches_text"]
        .as_str()
        .expect("densified >=5 rows");
    assert!(text.contains("many.txt\n  1: needle 0"), "{text}");
    assert!(text.contains("  8: needle 7"), "{text}");
}

// --- terminal (foreground) ---

#[tokio::test]
async fn terminal_runs_and_reports_exit_code() {
    let dir = TempDir::new().unwrap();
    let registry = registry(&dir);
    let out = call(
        &registry,
        "terminal",
        json!({"command": "printf 'hello\\nworld\\n'"}),
    )
    .await;
    assert_eq!(out["is_error"], json!(false), "{out}");
    assert_eq!(out["content"]["output"], json!("hello\nworld"), "{out}");
    assert_eq!(out["content"]["exit_code"], json!(0));

    let out = call(
        &registry,
        "terminal",
        json!({"command": "echo out; echo err >&2; exit 3"}),
    )
    .await;
    // Error payloads hoist (Wave 1 envelope): exit_code/output are
    // envelope siblings and content doubles as the error string.
    assert_eq!(out["exit_code"], json!(3), "{out}");
    let output = out["output"].as_str().unwrap();
    assert!(output.contains("out") && output.contains("err"), "{output}");
    // A nonzero exit is a failed tool call: the envelope marks
    // is_error (aligned with other tools' failures) while the
    // output stays attached for the model. Success-evidence
    // counters downstream must never count it as successful work.
    assert_eq!(out["is_error"], json!(true), "{out}");
    assert!(out["error"].as_str().unwrap().contains("code 3"), "{out}");
}

#[tokio::test]
async fn terminal_timeout_kills_and_reports_124() {
    let dir = TempDir::new().unwrap();
    let registry = registry(&dir);
    let out = call(
        &registry,
        "terminal",
        json!({"command": "sleep 5", "timeout": 1}),
    )
    .await;
    assert_eq!(out["is_error"], json!(true), "{out}");
    // Error payloads hoist: exit_code/output stay envelope siblings
    // and `content` doubles as the error string (Wave 1 envelope).
    assert_eq!(out["exit_code"], json!(124), "{out}");
    assert_eq!(out["output"], json!(""), "{out}");
    assert!(
        out["error"]
            .as_str()
            .unwrap()
            .contains("timed out after 1 seconds"),
        "{out}"
    );
}

#[tokio::test]
async fn terminal_refusals_background_pty_timeout_bounds() {
    let dir = TempDir::new().unwrap();
    let registry = registry(&dir);

    // background=true really starts a tracked process (wave 11
    // W5): the start payload carries its session_id, and
    // process_manage can wait it to completion.
    let out = call(
        &registry,
        "terminal",
        json!({"command": "echo hi", "background": true}),
    )
    .await;
    assert_eq!(out["is_error"], json!(false), "{out}");
    let session_id = out["content"]["session_id"].as_str().unwrap().to_string();
    assert_eq!(out["content"]["status"], json!("running"), "{out}");
    let waited = call(
        &registry,
        "process_manage",
        json!({"action": "wait", "session_id": session_id, "timeout": 10}),
    )
    .await;
    assert_eq!(waited["content"]["status"], json!("exited"), "{waited}");
    assert!(
        waited["content"]["output"].as_str().unwrap().contains("hi"),
        "{waited}"
    );

    let out = call(
        &registry,
        "terminal",
        json!({"command": "echo hi", "pty": true}),
    )
    .await;
    assert!(out["error"].as_str().unwrap().contains("pty"), "{out}");

    let out = call(
        &registry,
        "terminal",
        json!({"command": "echo hi", "timeout": 0}),
    )
    .await;
    assert!(
        out["error"]
            .as_str()
            .unwrap()
            .contains("positive number of seconds"),
        "{out}"
    );

    let out = call(
        &registry,
        "terminal",
        json!({"command": "echo hi", "timeout": 601}),
    )
    .await;
    assert!(out["error"].as_str().unwrap().contains("600s cap"), "{out}");
}

#[tokio::test]
async fn terminal_code_param_guard_points_at_execute_code() {
    let dir = TempDir::new().unwrap();
    // Direct handler call: via dispatch the schema's required check
    // refuses first (Python exempts `code` via compat_args, which
    // this registry does not model yet).
    let handler = hermes_tools::terminal_handler(dir.path().to_path_buf());
    let payload = handler(json!({"code": "print(1)"})).await.unwrap();
    assert!(
        payload["error"].as_str().unwrap().contains("execute_code"),
        "{payload}"
    );
}

#[tokio::test]
async fn terminal_workdir_confined_to_base_dir() {
    let dir = TempDir::new().unwrap();
    let sub = dir.path().join("sub");
    std::fs::create_dir(&sub).unwrap();
    let registry = registry(&dir);

    let out = call(
        &registry,
        "terminal",
        json!({"command": "pwd", "workdir": sub.to_string_lossy()}),
    )
    .await;
    assert_eq!(out["is_error"], json!(false), "{out}");
    assert!(
        out["content"]["output"].as_str().unwrap().ends_with("sub"),
        "{out}"
    );

    // Escape via parent of the base dir.
    let parent = dir.path().parent().unwrap().to_string_lossy().to_string();
    let out = call(
        &registry,
        "terminal",
        json!({"command": "pwd", "workdir": parent}),
    )
    .await;
    assert_eq!(out["is_error"], json!(true), "{out}");
    assert!(
        out["error"]
            .as_str()
            .unwrap()
            .contains("outside the workspace"),
        "{out}"
    );

    // Relative escape.
    let out = call(
        &registry,
        "terminal",
        json!({"command": "pwd", "workdir": "../"}),
    )
    .await;
    assert!(
        out["error"]
            .as_str()
            .unwrap()
            .contains("outside the workspace"),
        "{out}"
    );

    // Missing workdir: named dirs are never silently swapped.
    let out = call(
        &registry,
        "terminal",
        json!({"command": "pwd", "workdir": dir.path().join("nope").to_string_lossy()}),
    )
    .await;
    assert!(
        out["error"].as_str().unwrap().contains("does not exist"),
        "{out}"
    );
}

#[tokio::test]
async fn terminal_output_head_tail_truncation() {
    let dir = TempDir::new().unwrap();
    let registry = registry(&dir);
    let out = call(
        &registry,
        "terminal",
        json!({"command": "head -c 60000 /dev/zero | tr '\\0' 'a'"}),
    )
    .await;
    let output = out["content"]["output"]
        .as_str()
        .expect("output")
        .to_string();
    assert!(
        output.contains("[OUTPUT TRUNCATED - 10,000 chars omitted out of 60,000 total]"),
        "marker missing from {} chars",
        output.len()
    );
    assert!(output.len() < 60_000, "kept text must fit the 50k budget");
}
