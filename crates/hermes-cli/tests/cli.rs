//! Binary tests for the Wave 1 `hermes` skeleton.
//!
//! Every test runs the real binary with `HOME` and `HERMES_HOME`
//! pointed at a fresh temp dir. Nothing here touches the developer's
//! real Hermes home or any database: the binary writes only its own
//! profile `state.db` inside the temp home (opened through
//! `hermes-store`, whose live-Python-DB guard also protects the dev
//! machine). No provider key is set, so turns fail loudly with the
//! no-key instruction instead of faking a reply.

use std::io::Write;
use std::path::Path;
use std::process::{Command, Output, Stdio};

fn run(home: &Path, args: &[&str]) -> Output {
    run_with_stdin(home, args, None)
}

fn run_with_stdin(home: &Path, args: &[&str], stdin: Option<&str>) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_hermes-agent"));
    command
        .args(args)
        .env("HOME", home)
        .env("HERMES_HOME", home)
        .env_remove("OPENAI_API_KEY")
        .env_remove("HERMES_LLM_API_KEY")
        .stdin(if stdin.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = command.spawn().expect("spawn hermes binary");
    if let Some(input) = stdin {
        child
            .stdin
            .as_mut()
            .expect("piped stdin")
            .write_all(input.as_bytes())
            .expect("write stdin");
    }
    child.wait_with_output().expect("wait for hermes binary")
}

fn stdout(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn stderr(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn stored_roles(db: &Path) -> Vec<String> {
    let store =
        hermes_store::ReadOnlyStore::open_read_only(db).expect("open own state.db read-only");
    store
        .load_messages(&hermes_contracts::SessionId::new("chat-demo"))
        .expect("load chat-demo messages")
        .iter()
        .map(|m| m.role.clone())
        .collect()
}

#[test]
fn version_exits_zero_before_any_home_or_config_work() {
    let home = tempfile::tempdir().unwrap();
    let out = run(home.path(), &["--version"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    assert!(
        stdout(&out).starts_with("Hermes Agent v"),
        "got: {}",
        stdout(&out)
    );
    // Pre-config: the temp home must still be completely empty.
    assert_eq!(std::fs::read_dir(home.path()).unwrap().count(), 0);

    // Version wins even over an invalid pre-scanned profile: the
    // version scan runs before profile validation/resolution.
    let out = run(home.path(), &["-p", "BAD PROFILE!", "--version"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    assert!(stdout(&out).starts_with("Hermes Agent v"));
    assert_eq!(std::fs::read_dir(home.path()).unwrap().count(), 0);

    let out = run(home.path(), &["-V"]);
    assert!(out.status.success());
}

#[test]
fn profile_prescan_selects_profile_home() {
    let home = tempfile::tempdir().unwrap();
    let out = run(home.path(), &["-p", "coder", "doctor"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let text = stdout(&out);
    let coder_home = home.path().join("profiles").join("coder");
    assert!(text.contains("profile: coder"), "got: {text}");
    assert!(
        text.contains(&coder_home.display().to_string()),
        "doctor must print the pre-scanned profile home; got: {text}"
    );

    // The same pre-scan re-homes chat persistence into the profile:
    // the store opens under coder/ even though the turn itself then
    // fails for lack of a provider key.
    let out = run(home.path(), &["-p", "coder", "chat", "--oneshot", "hello"]);
    assert!(!out.status.success(), "stderr: {}", stderr(&out));
    assert!(
        stderr(&out).contains("no LLM API key configured"),
        "got: {}",
        stderr(&out)
    );
    assert!(coder_home.join("state.db").is_file());
}

#[test]
fn oneshot_without_key_fails_loudly_and_persists_no_turn() {
    let home = tempfile::tempdir().unwrap();
    let out = run(home.path(), &["chat", "--oneshot", "hello hermes"]);
    assert!(!out.status.success(), "stderr: {}", stderr(&out));
    assert!(
        stderr(&out).contains("no LLM API key configured"),
        "got: {}",
        stderr(&out)
    );
    assert!(!stdout(&out).contains("echo:"), "got: {}", stdout(&out));

    let db = home.path().join("state.db");
    assert!(db.is_file(), "own state.db must exist under temp home");
    // The turn never ran, so nothing was seeded or appended.
    assert_eq!(stored_roles(&db), Vec::<String>::new());
}

#[test]
fn message_alias_and_top_level_oneshot_both_require_a_key() {
    let home = tempfile::tempdir().unwrap();
    for args in [
        &["chat", "--message", "alias hi"][..],
        &["--oneshot", "top level"][..],
    ] {
        let out = run(home.path(), args);
        assert!(!out.status.success(), "stderr: {}", stderr(&out));
        assert!(
            stderr(&out).contains("no LLM API key configured"),
            "got: {}",
            stderr(&out)
        );
    }
}

#[test]
fn cron_create_list_pause_resume_delete_roundtrip() {
    let home = tempfile::tempdir().unwrap();
    let out = run(
        home.path(),
        &["cron", "create", "every", "30m", "nightly", "summary"],
    );
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let text = stdout(&out);
    assert!(text.contains("Added job"), "got: {text}");
    assert!(text.contains("every 30m"), "got: {text}");
    assert!(text.contains("Next:"), "got: {text}");
    assert!(home.path().join("cron.db").is_file());

    let out = run(home.path(), &["cron", "list"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let text = stdout(&out);
    assert!(text.contains("Cron jobs (1):"), "got: {text}");
    assert!(text.contains("every 30m"), "got: {text}");
    let id12 = text
        .lines()
        .nth(1)
        .and_then(|line| line.split_whitespace().next())
        .expect("job line")
        .to_owned();

    let out = run(home.path(), &["cron", "pause", &id12]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    assert!(stdout(&out).contains("Paused job"), "got: {}", stdout(&out));

    let out = run(home.path(), &["cron", "resume", &id12]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    assert!(
        stdout(&out).contains("Resumed job"),
        "got: {}",
        stdout(&out)
    );

    let out = run(home.path(), &["cron", "delete", &id12]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    assert!(
        stdout(&out).contains("Deleted job"),
        "got: {}",
        stdout(&out)
    );

    let out = run(home.path(), &["cron"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    assert!(
        stdout(&out).contains("No scheduled jobs."),
        "got: {}",
        stdout(&out)
    );

    // Alias + bare-duration grammar share the same store.
    let out = run(home.path(), &["cron", "add", "45m", "quick", "check"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    assert!(stdout(&out).contains("every 45m"), "got: {}", stdout(&out));
}

#[test]
fn cron_run_edit_missing_store_fail_honestly() {
    let home = tempfile::tempdir().unwrap();
    for verb in ["run", "edit"] {
        let out = run(home.path(), &["cron", verb, "abc123"]);
        assert!(!out.status.success(), "{verb} must exit nonzero");
        // run reports the missing store; edit with no field flags
        // is a usage error before any store access.
        let expected = if verb == "run" {
            "No scheduled jobs yet. Nothing was changed."
        } else {
            "Usage: hermes cron edit <id>"
        };
        assert!(
            stderr(&out).contains(expected),
            "{verb} got: {}",
            stderr(&out)
        );
    }
    assert!(
        !home.path().join("cron.db").exists(),
        "refusals must not create the store"
    );
    // Missing id is a clap usage error (exit 2), like upstream.
    let out = run(home.path(), &["cron", "pause"]);
    assert_eq!(out.status.code(), Some(2), "stderr: {}", stderr(&out));
    // A schedule with no prompt refuses and writes nothing.
    let out = run(home.path(), &["cron", "create", "0", "9", "*", "*", "*"]);
    assert!(!out.status.success());
    assert!(
        stderr(&out).contains("Usage:") || stderr(&out).contains("Cannot"),
        "got: {}",
        stderr(&out)
    );
    assert!(!home.path().join("cron.db").exists());
}

#[test]
fn cron_list_on_missing_store_creates_nothing() {
    let home = tempfile::tempdir().unwrap();
    for args in [&["cron"][..], &["cron", "list"][..]] {
        let out = run(home.path(), args);
        assert!(out.status.success(), "stderr: {}", stderr(&out));
        assert!(
            stdout(&out).contains("No scheduled jobs."),
            "got: {}",
            stdout(&out)
        );
    }
    assert!(!home.path().join("cron.db").exists());
}

#[test]
fn model_show_set_refresh_and_empty_name() {
    let home = tempfile::tempdir().unwrap();
    // Bare model is read-only and lists the built-in catalog.
    let out = run(home.path(), &["model"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let text = stdout(&out);
    assert!(text.contains("Current model:"), "got: {text}");
    assert!(text.contains("Known models:"), "got: {text}");
    assert!(!home.path().join("config.yaml").exists());
    // A named model saves the profile default.
    let out = run(home.path(), &["model", "gpt-4o", "--provider", "openai"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    assert!(
        stdout(&out).contains("Model switched to openai/gpt-4o (saved)."),
        "got: {}",
        stdout(&out)
    );
    let config = std::fs::read_to_string(home.path().join("config.yaml")).unwrap();
    assert!(config.contains("gpt-4o"), "got: {config}");
    let out = run(home.path(), &["model"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    assert!(
        stdout(&out).contains("Current model: gpt-4o"),
        "got: {}",
        stdout(&out)
    );
    // Refresh-only is a no-op success with the honest line.
    let out = run(home.path(), &["model", "--refresh"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    assert!(
        stdout(&out).contains("Model list is built in; nothing to refresh."),
        "got: {}",
        stdout(&out)
    );
    // Whitespace-only name is a usage error (exit 2).
    let out = run(home.path(), &["model", " "]);
    assert_eq!(out.status.code(), Some(2), "stderr: {}", stderr(&out));
}

#[test]
fn setup_summary_model_write_and_unavailable_sections() {
    let home = tempfile::tempdir().unwrap();
    std::fs::write(home.path().join("config.yaml"), "custom_key: keepme\n").unwrap();
    // Bare setup prints the summary and creates nothing.
    let out = run(home.path(), &["setup"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let text = stdout(&out);
    assert!(text.contains("model:"), "got: {text}");
    assert!(text.contains("terminal:"), "got: {text}");
    assert!(text.contains("agent.max_turns:"), "got: {text}");
    assert!(!home.path().join("state.db").exists());
    // `setup model` applies through the wizard transaction and
    // preserves unrelated config keys.
    let out = run(home.path(), &["setup", "model", "gpt-4o"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    assert!(
        stdout(&out).contains("Setup saved."),
        "got: {}",
        stdout(&out)
    );
    let config = std::fs::read_to_string(home.path().join("config.yaml")).unwrap();
    assert!(config.contains("gpt-4o"), "got: {config}");
    assert!(config.contains("keepme"), "got: {config}");
    // Missing MODEL is a usage error; other sections say so.
    let out = run(home.path(), &["setup", "model"]);
    assert_eq!(out.status.code(), Some(2), "stderr: {}", stderr(&out));
    let out = run(home.path(), &["setup", "tts"]);
    assert!(!out.status.success());
    assert!(
        stderr(&out).contains("hermes setup tts: not available in this build"),
        "got: {}",
        stderr(&out)
    );
    let out = run(home.path(), &["setup", "bogus"]);
    assert_eq!(out.status.code(), Some(2), "stderr: {}", stderr(&out));
}

#[test]
fn cron_model_setup_help_exits_zero() {
    let home = tempfile::tempdir().unwrap();
    for name in ["cron", "model", "setup"] {
        let out = run(home.path(), &[name, "--help"]);
        assert!(
            out.status.success(),
            "{name} --help stderr: {}",
            stderr(&out)
        );
    }
}

#[test]
fn server_subcommands_help_lists_gateway_tui_and_acp() {
    let home = tempfile::tempdir().unwrap();
    for name in ["gateway", "tui-gateway", "acp"] {
        let out = run(home.path(), &[name, "--help"]);
        assert!(
            out.status.success(),
            "{name} --help stderr: {}",
            stderr(&out)
        );
    }
    let out = run(home.path(), &["--help"]);
    let text = stdout(&out);
    for name in ["gateway", "tui-gateway", "acp"] {
        assert!(text.contains(name), "help lists {name}: {text}");
    }
}

#[test]
fn doctor_prints_resolved_paths_for_default_profile() {
    let home = tempfile::tempdir().unwrap();
    let out = run(home.path(), &["doctor"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let text = stdout(&out);
    assert!(text.contains("profile: default"), "got: {text}");
    assert!(
        text.contains(&home.path().display().to_string()),
        "got: {text}"
    );
    assert!(text.contains("profile_home:"), "got: {text}");
    assert!(text.contains("state_db:"), "got: {text}");
    // Doctor is read-only: it must not create the profile home.
    assert_eq!(std::fs::read_dir(home.path()).unwrap().count(), 0);
}

#[test]
fn invalid_profile_is_rejected_before_parse() {
    let home = tempfile::tempdir().unwrap();
    let out = run(home.path(), &["-p", "BAD!", "doctor"]);
    assert!(!out.status.success());
    assert!(
        stderr(&out).contains("invalid profile"),
        "got: {}",
        stderr(&out)
    );
}

#[test]
fn legacy_list_tools_lists_registered_tools_without_home_work() {
    let home = tempfile::tempdir().unwrap();
    let out = run(home.path(), &["--list-tools"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let text = stdout(&out);
    assert!(text.contains("read_file"), "got: {text}");
    assert!(text.contains("terminal"), "got: {text}");
    // Listing never opens a database or creates the profile home.
    assert_eq!(std::fs::read_dir(home.path()).unwrap().count(), 0);
}

#[test]
fn legacy_positional_and_query_require_key_and_conflict_errors() {
    let home = tempfile::tempdir().unwrap();
    // Positional prompt words join into one query; without a key the
    // run fails loudly instead of echoing.
    let out = run(home.path(), &["hello", "wide", "world"]);
    assert!(!out.status.success(), "stderr: {}", stderr(&out));
    assert!(
        stderr(&out).contains("no LLM API key configured"),
        "got: {}",
        stderr(&out)
    );
    // -q/--query runs the same single turn.
    let out = run(home.path(), &["-q", "via query"]);
    assert!(!out.status.success(), "stderr: {}", stderr(&out));
    assert!(
        stderr(&out).contains("no LLM API key configured"),
        "got: {}",
        stderr(&out)
    );
    // Both positional and --query is the Python hard error, exit 2.
    let out = run(home.path(), &["hello", "--query", "world"]);
    assert_eq!(out.status.code(), Some(2), "stderr: {}", stderr(&out));
    assert!(
        stderr(&out).contains("pass the query either positionally or via --query, not both"),
        "got: {}",
        stderr(&out)
    );
    // Unknown toolsets error before any turn runs.
    let out = run(
        home.path(),
        &["--query", "x", "--enabled-toolsets", "nosuchset"],
    );
    assert_eq!(out.status.code(), Some(2), "stderr: {}", stderr(&out));
    assert!(stderr(&out).contains("Unknown toolset: nosuchset"));
}

#[test]
fn legacy_no_query_prints_help_and_exits_zero() {
    // A legacy flag without a query mirrors legacy_cli.py:72-75:
    // help plus the "No query given" line, exit 0, no home work.
    let home = tempfile::tempdir().unwrap();
    let out = run(home.path(), &["--verbose"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    assert!(stdout(&out).contains("No query given"));
    assert_eq!(std::fs::read_dir(home.path()).unwrap().count(), 0);
}

#[test]
fn chat_falls_back_to_rust_home_when_default_home_is_python_live() {
    // Bare `hermes` with no HERMES_HOME resolves its DB under
    // ~/.hermes/state.db (the Python live path the store must refuse).
    // The CLI should fall back to ~/.hermes-rs with a notice instead
    // of failing, and must never create/open the Python-live DB.
    let home = tempfile::tempdir().unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_hermes-agent"))
        .env("HOME", home.path())
        .env_remove("HERMES_HOME")
        .env_remove("OPENAI_API_KEY")
        .env_remove("HERMES_LLM_API_KEY")
        .args(["chat", "--oneshot", "hi"])
        .output()
        .unwrap();
    // The turn fails for lack of a key, but only after the fallback
    // diverted the store into the Rust home.
    assert!(!out.status.success(), "stderr: {}", stderr(&out));
    assert!(
        stderr(&out).contains("no LLM API key configured"),
        "got: {}",
        stderr(&out)
    );
    assert!(!stdout(&out).contains("echo:"), "got: {}", stdout(&out));
    assert!(
        stderr(&out).contains(".hermes-rs"),
        "fallback notice expected, got: {}",
        stderr(&out)
    );
    assert!(home.path().join(".hermes-rs").join("state.db").is_file());
    assert!(!home.path().join(".hermes").join("state.db").exists());
}

#[test]
fn chat_with_piped_stdin_reports_missing_key_and_exits_at_eof() {
    // Non-interactive REPL path: no TTY in CI, so stdin lines are read
    // through the same channel the reedline thread feeds on a TTY.
    // The turn fails loudly (no key), the REPL survives it, and EOF
    // still exits the process successfully.
    let home = tempfile::tempdir().unwrap();
    let out = run_with_stdin(home.path(), &["chat"], Some("hello piped\n"));
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    assert!(
        stderr(&out).contains("no LLM API key configured"),
        "got: {}",
        stderr(&out)
    );
    assert!(!stdout(&out).contains("echo:"), "got: {}", stdout(&out));
    assert!(home.path().join("state.db").is_file());
}
