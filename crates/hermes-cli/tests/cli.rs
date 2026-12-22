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

fn run_with_env(home: &Path, args: &[&str], extra_env: &[(&str, &str)]) -> Output {
    run_bin_with_env(
        Path::new(env!("CARGO_BIN_EXE_hermes-agent")),
        home,
        args,
        extra_env,
    )
}

/// Same hermes invocation environment as [`run_with_env`] but
/// through an explicit binary path (for the renamed-copy
/// lifecycle test, where argv[0]'s basename is unfamiliar).
fn run_bin_with_env(bin: &Path, home: &Path, args: &[&str], extra_env: &[(&str, &str)]) -> Output {
    let mut command = Command::new(bin);
    command
        .args(args)
        .env("HOME", home)
        .env("HERMES_HOME", home)
        .env("PORT_GATEWAY", "0")
        .env("PORT_DASHBOARD", "0")
        .env("PORT_TUI_WS", "0")
        .env_remove("OPENAI_API_KEY")
        .env_remove("ANTHROPIC_API_KEY")
        .env_remove("HERMES_LLM_API_KEY")
        .env_remove("HERMES_LLM_BASE_URL")
        .env_remove("HERMES_LLM_MODEL")
        // Managed-scope tests pin HERMES_MANAGED_DIR process-wide in the
        // lib-test binary; integration runs stay scope-less unless a test
        // passes the variable explicitly through extra_env.
        .env_remove("HERMES_MANAGED_DIR")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for (key, value) in extra_env {
        command.env(key, value);
    }
    command.output().expect("run hermes binary")
}

fn run_with_stdin(home: &Path, args: &[&str], stdin: Option<&str>) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_hermes-agent"));
    command
        .args(args)
        .env("HOME", home)
        .env("HERMES_HOME", home)
        .env("PORT_GATEWAY", "0")
        .env("PORT_DASHBOARD", "0")
        .env("PORT_TUI_WS", "0")
        .env_remove("OPENAI_API_KEY")
        .env_remove("ANTHROPIC_API_KEY")
        .env_remove("HERMES_LLM_API_KEY")
        .env_remove("HERMES_LLM_BASE_URL")
        .env_remove("HERMES_LLM_MODEL")
        .env_remove("HERMES_MANAGED_DIR")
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

    // The same pre-scan re-homes the attended credential preflight
    // into the profile: the keyless refusal names the CODER home's
    // .env, and (R6) fires before any state DB opens anywhere.
    let out = run(home.path(), &["-p", "coder", "chat", "--oneshot", "hello"]);
    assert!(!out.status.success(), "stderr: {}", stderr(&out));
    assert!(
        stderr(&out).contains("no LLM API key configured"),
        "got: {}",
        stderr(&out)
    );
    assert!(
        stderr(&out).contains(&coder_home.display().to_string()),
        "preflight must name the pre-scanned profile home; got: {}",
        stderr(&out)
    );
    assert!(!coder_home.join("state.db").exists());
    assert!(!home.path().join("state.db").exists());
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

    // The attended credential preflight (R6) refuses before the
    // store opens, so a run that cannot proceed creates no DB.
    let db = home.path().join("state.db");
    assert!(
        !db.exists(),
        "preflight must refuse before any DB is created under temp home"
    );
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
    assert!(text.contains("Models:"), "got: {text}");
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
    // Refresh-only re-lists for the effective provider and
    // succeeds (honest live-list line when no key is configured).
    let out = run(home.path(), &["model", "--refresh"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    assert!(
        stdout(&out).contains("Refreshing the model list for the effective provider..."),
        "got: {}",
        stdout(&out)
    );
    // Bare `--provider` lists that provider (read-only): the
    // anthropic curated names, not the openai list the saved
    // config provider would give.
    let out = run(home.path(), &["model", "--provider", "anthropic"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let text = stdout(&out);
    assert!(text.contains("Provider: anthropic"), "got: {text}");
    assert!(text.contains("Model source: curated"), "got: {text}");
    assert!(text.contains("claude-fable-5-2"), "got: {text}");
    assert!(!text.contains("gpt-4o-mini"), "got: {text}");
    // `--provider auto` defers to the effective (config) provider.
    let out = run(home.path(), &["model", "--provider", "auto"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let text = stdout(&out);
    assert!(text.contains("Provider: openai"), "got: {text}");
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
    // Bare positional words are an unknown command head since the
    // prescan fix (wave 11.1): they refuse by name instead of
    // falling through to a prompt. Quoted positional forms still
    // reach chat (see quoted_multiword_prompt_routes_to_chat).
    let out = run(home.path(), &["hello", "wide", "world"]);
    assert!(!out.status.success(), "stderr: {}", stderr(&out));
    assert!(
        stderr(&out).contains("unknown command hermes hello"),
        "got: {}",
        stderr(&out)
    );
    assert!(
        stderr(&out).contains("nothing was run"),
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

/// Loopback fake OpenAI server: records each raw request on the
/// channel and answers `reply` as assistant text (SSE when the
/// client streams, JSON otherwise). Bound to `127.0.0.1:0`; the
/// thread serves until the test process exits.
fn spawn_fake_openai_server(reply: &'static str) -> (String, std::sync::mpsc::Receiver<String>) {
    use std::io::{Read, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let addr = listener.local_addr().expect("local addr");
    let (sender, receiver) = std::sync::mpsc::channel::<String>();
    std::thread::spawn(move || {
        for _ in 0..8 {
            let Ok((mut stream, _)) = listener.accept() else {
                return;
            };
            stream
                .set_read_timeout(Some(std::time::Duration::from_secs(10)))
                .ok();
            let mut buf: Vec<u8> = Vec::new();
            let mut chunk = [0u8; 4096];
            let header_end = loop {
                match stream.read(&mut chunk) {
                    Ok(0) | Err(_) => break None,
                    Ok(n) => {
                        buf.extend_from_slice(&chunk[..n]);
                        match buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            Some(pos) => break Some(pos + 4),
                            None => continue,
                        }
                    }
                }
            };
            let Some(header_end) = header_end else {
                return;
            };
            let headers = String::from_utf8_lossy(&buf[..header_end]).into_owned();
            let content_length: usize = headers
                .lines()
                .find_map(|l| {
                    let (name, value) = l.split_once(':')?;
                    if name.trim().eq_ignore_ascii_case("content-length") {
                        value.trim().parse().ok()
                    } else {
                        None
                    }
                })
                .unwrap_or(0);
            while buf.len() - header_end < content_length {
                match stream.read(&mut chunk) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => buf.extend_from_slice(&chunk[..n]),
                }
            }
            let raw = String::from_utf8_lossy(&buf).into_owned();
            let streaming = raw.contains("\"stream\":true");
            if sender.send(raw).is_err() {
                return;
            }
            let (content_type, body) = if streaming {
                let delta = format!("{{\"choices\":[{{\"delta\":{{\"content\":\"{reply}\"}}}}]}}");
                let finish = "{\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}";
                (
                    "text/event-stream",
                    format!("data: {delta}\n\ndata: {finish}\n\ndata: [DONE]\n\n"),
                )
            } else {
                (
                    "application/json",
                    format!(
                        "{{\"choices\":[{{\"message\":{{\"role\":\"assistant\",\"content\":\"{reply}\"}},\"finish_reason\":\"stop\"}}]}}"
                    ),
                )
            };
            let response = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: {content_type}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
            if stream.write_all(response.as_bytes()).is_err() {
                return;
            }
        }
    });
    (format!("http://{addr}/v1"), receiver)
}

#[test]
fn legacy_query_uses_profile_dotenv_key_and_endpoint_only() {
    // Regression: the legacy single-query path read process env
    // directly, so a key/endpoint recorded only in the profile
    // `.env` looked missing (or silently fell back to the default
    // OpenAI endpoint). With NO key/base/model in the shell env,
    // `-q` must resolve all three through the profile snapshot —
    // the same construction chat uses — and reach this server
    // with the profile key.
    let (base_url, requests) = spawn_fake_openai_server("legacy reply ok");
    let home = tempfile::tempdir().unwrap();
    std::fs::write(
        home.path().join(".env"),
        format!(
            "OPENAI_API_KEY=profile-only-key\nHERMES_LLM_BASE_URL={base_url}\nHERMES_LLM_MODEL=legacy-test-model\n"
        ),
    )
    .unwrap();
    let out = run(home.path(), &["-q", "hello from legacy"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    assert!(
        stdout(&out).contains("legacy reply ok"),
        "got: {}",
        stdout(&out)
    );
    let raw = requests
        .recv_timeout(std::time::Duration::from_secs(10))
        .expect("fake server must receive the legacy turn request");
    assert!(
        raw.contains("/chat/completions"),
        "request must target the profile endpoint path: {raw}"
    );
    assert!(
        raw.contains("Bearer profile-only-key"),
        "request must carry the profile .env key: {raw}"
    );
    assert!(
        raw.contains("legacy-test-model"),
        "request must use the profile .env model: {raw}"
    );
}

#[test]
fn legacy_query_uses_registry_model_id_for_local_endpoint() {
    let home = tempfile::tempdir().unwrap();
    // The legacy turn persists the request model before the invalid endpoint
    // fails, so the real query path can be checked without a network listener.
    let out = run(
        home.path(),
        &[
            "-q",
            "hello",
            "--model",
            "ollama/qwen3:8b",
            "--base-url",
            "http://[",
        ],
    );
    assert_eq!(out.status.code(), Some(1), "{}", stderr(&out));
    let store = hermes_store::ReadOnlyStore::open_read_only(&home.path().join("state.db")).unwrap();
    let model: String = store
        .with_connection(|conn| {
            Ok(conn.query_row("SELECT model FROM sessions", [], |row| row.get(0))?)
        })
        .unwrap();
    assert_eq!(model, "qwen3:8b");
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
fn redirected_stderr_omits_fallback_notice_and_doctor_reports_rust_home() {
    let home = tempfile::tempdir().unwrap();
    let python_home = home.path().join(".hermes");
    let rust_home = home.path().join(".hermes-rs");
    let run_default = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_hermes-agent"))
            .env("HOME", home.path())
            .env("PORT_GATEWAY", "0")
            .env("PORT_DASHBOARD", "0")
            .env("PORT_TUI_WS", "0")
            .env_remove("HERMES_HOME")
            .env_remove("HERMES_DATA_DIR_SUFFIX")
            .env_remove("HERMES_TUI")
            .args(args)
            .output()
            .expect("run with the default home")
    };
    let out = run_default(&[]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    assert!(
        !stderr(&out).contains("Python live home"),
        "{}",
        stderr(&out)
    );
    assert!(rust_home.join("state.db").is_file());
    assert!(!python_home.exists());

    std::fs::create_dir(&python_home).expect("Python fixture home");
    std::fs::write(python_home.join("config.yaml"), "display: {}\n").expect("Python data");
    let out = run_default(&["doctor"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    assert!(stdout(&out).contains(&format!("profile_home: {}", rust_home.display())));
    assert!(
        !stderr(&out).contains("Python live home"),
        "{}",
        stderr(&out)
    );
    assert!(!python_home.join("state.db").exists());
}

#[test]
fn chat_frontend_overrides_and_one_shots_with_redirected_stdio() {
    let home = tempfile::tempdir().unwrap();
    let env = &[("HERMES_TUI", "1")];
    for args in [&[][..], &["chat"]] {
        let out = run_with_env(home.path(), args, env);
        assert!(out.status.success(), "{args:?}: {}", stderr(&out));
    }
    for args in [&["--tui"][..], &["chat", "--tui"]] {
        let out = run_with_env(home.path(), args, env);
        assert_eq!(out.status.code(), Some(2), "{args:?}: {}", stderr(&out));
        assert!(stderr(&out).contains("requires a terminal on stdin and stdout"));
    }
    for args in [&["--cli", "--tui"][..], &["--tui", "chat", "--cli"]] {
        let out = run_with_env(home.path(), args, env);
        assert!(out.status.success(), "{args:?}: {}", stderr(&out));
    }
    for args in [&["-q", "hello"][..], &["chat", "-z", "hello"]] {
        let out = run_with_env(home.path(), args, env);
        assert!(
            stderr(&out).contains("no LLM API key configured"),
            "{args:?}: {}",
            stderr(&out)
        );
    }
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

#[test]
fn unknown_top_level_command_prints_one_honest_line_and_exits_1() {
    let home = tempfile::tempdir().unwrap();
    // A bogus single word and an upstream command this build does
    // not implement both refuse with one honest line (exit 1, no
    // usage spam, no panic, no home work).
    for args in [&["boguscmd_xyz"][..], &["approvals", "list"][..]] {
        let out = run(home.path(), args);
        assert_eq!(out.status.code(), Some(1), "stderr: {}", stderr(&out));
        let err = stderr(&out);
        assert!(err.contains("is not available in this build"), "{err}");
        assert!(err.contains("Nothing was changed."), "{err}");
        assert!(!err.contains("panic"), "{err}");
        assert!(!err.contains("Usage:"), "no usage spam: {err}");
    }
    assert_eq!(std::fs::read_dir(home.path()).unwrap().count(), 0);
    // --help still lists the real commands and exits 0.
    let out = run(home.path(), &["--help"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let text = stdout(&out);
    for name in ["gateway", "cron", "doctor", "model"] {
        assert!(text.contains(name), "help lists {name}: {text}");
    }
    // A bare multi-word argv is an unknown command head and
    // refuses by name (prescan fix, wave 11.1) — it must neither
    // reach the legacy chat path nor print usage spam.
    let out = run(home.path(), &["hello", "wide", "world"]);
    assert!(!out.status.success(), "stderr: {}", stderr(&out));
    assert!(
        stderr(&out).contains("unknown command hermes hello"),
        "got: {}",
        stderr(&out)
    );
}

#[test]
fn quoted_multiword_prompt_routes_to_chat_not_unknown_command() {
    let home = tempfile::tempdir().unwrap();
    // Literal-quoted forms reach the legacy chat path (no-key
    // failure): one argv token holding literal double quotes, one
    // holding literal single quotes. Bare unquoted words (one
    // token or many) refuse as unknown commands (pinned by the
    // tests above, wave 11.1 prescan fix), and neither quoted
    // form may print the unknown-command refusal.
    for args in [&["\"hello wide world\""][..], &["'hello wide world'"][..]] {
        let out = run(home.path(), args);
        let err = stderr(&out);
        assert!(!out.status.success(), "{args:?} stderr: {err}");
        assert!(
            !err.contains("is not available in this build"),
            "{args:?} must not refuse as unknown command: {err}"
        );
        assert!(
            err.contains("no LLM API key configured"),
            "{args:?} must reach the chat path: {err}"
        );
    }
}

#[test]
fn tui_flag_with_oneshot_or_prompt_refuses_before_starting() {
    let home = tempfile::tempdir().unwrap();
    // --tui starts the interactive frontend, which has no
    // surface for --oneshot/--query/positional prompts: refuse
    // by name (exit 2, nothing started, no home work) instead
    // of silently discarding the prompt.
    for (args, needle) in [
        (&["chat", "--tui", "--oneshot", "hi"][..], "--oneshot"),
        (&["--oneshot", "hi", "--tui"][..], "--oneshot"),
        (
            &["chat", "--tui", "hello", "there"][..],
            "positional prompt",
        ),
        (&["--tui", "hello", "there"][..], "positional prompt"),
        (&["chat", "--tui", "--query", "hi"][..], "--query"),
    ] {
        let out = run(home.path(), args);
        assert_eq!(
            out.status.code(),
            Some(2),
            "{args:?} stderr: {}",
            stderr(&out)
        );
        let err = stderr(&out);
        assert!(
            err.contains("--tui cannot be combined with") && err.contains(needle),
            "{args:?} refusal must name the combination: {err}"
        );
        assert!(err.contains("Nothing was changed."), "{err}");
    }
    assert_eq!(
        std::fs::read_dir(home.path()).unwrap().count(),
        0,
        "refusals must not start the TUI or create home work"
    );
}

#[test]
fn raw_global_flags_refuse_send_before_dispatch() {
    // Hexe #6: raw tails-A dispatch must honor leading global
    // refusals instead of silently dropping them and sending.
    let home = tempfile::tempdir().unwrap();
    let out = run(home.path(), &["--safe-mode", "send", "hello"]);
    assert_eq!(out.status.code(), Some(1), "stderr: {}", stderr(&out));
    assert!(
        stderr(&out).contains("--safe-mode"),
        "got: {}",
        stderr(&out)
    );
    let out = run(home.path(), &["--tui", "send", "hello"]);
    assert_eq!(out.status.code(), Some(2), "stderr: {}", stderr(&out));
    assert!(stderr(&out).contains("--tui"), "got: {}", stderr(&out));
    assert!(!home.path().join("state.db").exists());
}

fn seed_prepared_pair(
    home: &Path,
    recovered: &str,
    interrupted: &str,
    recovered_env: Option<&str>,
) {
    std::fs::write(home.join("config.yaml.hermes-bak"), recovered).expect("previous config");
    std::fs::write(home.join("config.yaml"), interrupted).expect("interrupted config");
    if let Some(env) = recovered_env {
        std::fs::write(home.join(".env.hermes-bak"), env).expect("previous environment");
        std::fs::write(home.join(".env"), "TERMINAL_ENV=local\n").expect("interrupted environment");
    }
    std::fs::write(
        home.join(hermes_config::AUX_MANIFEST_NAME),
        serde_json::json!({
            "generation": "cli-regression",
            "state": "prepared",
            "env_existed": recovered_env.is_some(),
            "config_existed": true,
        })
        .to_string(),
    )
    .expect("prepared journal");
}

fn recovered_config(home: &Path) -> serde_json::Value {
    assert!(!hermes_config::ConfigWriteLock::recovery_pending(home).expect("check artifacts"));
    hermes_yaml::parse_yaml_to_value(
        &std::fs::read_to_string(home.join("config.yaml")).expect("read config"),
    )
    .expect("parse config")
}

#[test]
fn doctor_ack_edits_the_recovered_profile_config() {
    let home = tempfile::tempdir().expect("tempdir");
    let home = home.path();
    seed_prepared_pair(home, "model: recovered\n", "model: interrupted\n", None);
    let out = run(home, &["doctor", "--ack", "shai-hulud-2026-05"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let config = recovered_config(home);
    assert_eq!(config["model"], "recovered");
    assert_eq!(
        config["security"]["acked_advisories"],
        serde_json::json!(["shai-hulud-2026-05"])
    );
}

#[test]
fn config_show_masks_managed_and_set_refuses() {
    // E3 end-to-end: show banners + masks, set refuses with exit 1,
    // get --raw never reveals the managed value.
    let home = tempfile::tempdir().expect("tempdir");
    let home = home.path();
    std::fs::write(
        home.join("config.yaml"),
        "e3cli:\n  locked: user-val\n  free: user-free\n",
    )
    .expect("config");
    let managed = home.join("managed");
    std::fs::create_dir(&managed).expect("managed dir");
    std::fs::write(managed.join("config.yaml"), "e3cli:\n  locked: admin-val\n").expect("scope");
    let scope = managed.to_string_lossy().into_owned();

    let out = run_with_env(home, &["config", "show"], &[("HERMES_MANAGED_DIR", &scope)]);
    assert!(out.status.success(), "{}", stderr(&out));
    let text = stdout(&out);
    assert!(
        text.contains("Some settings are managed by your administrator"),
        "{text}"
    );
    assert!(text.contains("e3cli.locked"), "{text}");
    assert!(text.contains("[managed]"), "{text}");
    assert!(!text.contains("admin-val"), "{text}");
    assert!(text.contains("user-free"), "{text}");

    let out = run_with_env(
        home,
        &["config", "get", "e3cli.locked", "--raw"],
        &[("HERMES_MANAGED_DIR", &scope)],
    );
    assert!(out.status.success(), "{}", stderr(&out));
    assert_eq!(stdout(&out).trim(), "[managed]");

    let before = std::fs::read(home.join("config.yaml")).expect("read");
    let out = run_with_env(
        home,
        &["config", "set", "e3cli.locked", "evil"],
        &[("HERMES_MANAGED_DIR", &scope)],
    );
    assert_eq!(out.status.code(), Some(1), "{}", stdout(&out));
    assert!(stderr(&out).contains("e3cli.locked"), "{}", stderr(&out));
    assert_eq!(
        std::fs::read(home.join("config.yaml")).expect("read"),
        before
    );
}

#[test]
fn config_unset_checks_keys_in_the_recovered_config() {
    let home = tempfile::tempdir().expect("tempdir");
    let home = home.path();
    seed_prepared_pair(
        home,
        "model: recovered\nextra: true\n",
        "model: interrupted\n",
        None,
    );
    let out = run(home, &["config", "unset", "extra"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let config = recovered_config(home);
    assert_eq!(config["model"], "recovered");
    assert!(config.get("extra").is_none());

    let config_path = home.join("config.yaml");
    let bytes = b"# leave this document byte-identical\nmodel: recovered\n";
    std::fs::write(&config_path, bytes).expect("config with formatting");
    let out = run(home, &["config", "unset", "extra"]);
    assert_eq!(out.status.code(), Some(1));
    assert_eq!(std::fs::read(config_path).expect("unchanged config"), bytes);
}

#[test]
fn fallback_add_validates_and_appends_to_the_recovered_chain() {
    let home = tempfile::tempdir().expect("tempdir");
    let home = home.path();
    let recovered = "model: {provider: openai, default: primary}\nfallback_providers: [{provider: anthropic, model: recovered}]\n";
    let interrupted = "model: {provider: openai, default: interrupted}\nfallback_providers: [{provider: anthropic, model: interrupted}]\n";
    seed_prepared_pair(home, recovered, interrupted, None);
    let out = run(home, &["fallback", "add", "openai", "primary"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(stdout(&out).contains("matches the current primary"));
    assert_eq!(
        std::fs::read_to_string(home.join("config.yaml")).expect("no rewrite"),
        recovered
    );

    seed_prepared_pair(home, recovered, interrupted, None);
    let out = run(home, &["fallback", "add", "openai", "secondary"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let config = recovered_config(home);
    let chain = config["fallback_providers"]
        .as_array()
        .expect("fallback chain");
    assert_eq!(chain.len(), 2);
    assert_eq!(chain[0]["model"], "recovered");
    assert_eq!(chain[1]["model"], "secondary");
}

#[test]
fn fallback_remove_selects_an_index_in_the_recovered_chain() {
    let home = tempfile::tempdir().expect("tempdir");
    let home = home.path();
    seed_prepared_pair(
        home,
        "fallback_providers: [{provider: openai, model: first}, {provider: anthropic, model: keep}]\n",
        "fallback_providers: [{provider: anthropic, model: keep}, {provider: openai, model: first}]\n",
        None,
    );
    let out = run(home, &["fallback", "remove", "1"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let config = recovered_config(home);
    let chain = config["fallback_providers"]
        .as_array()
        .expect("fallback chain");
    assert_eq!(chain.len(), 1);
    assert_eq!(chain[0]["model"], "keep");
}

#[test]
fn fallback_confirmed_clear_uses_the_recovered_chain() {
    let home = tempfile::tempdir().expect("tempdir");
    let home = home.path();
    seed_prepared_pair(
        home,
        "model: recovered\nfallback_providers: [{provider: openai, model: secondary}]\n",
        "model: interrupted\nfallback_providers: []\n",
        None,
    );
    let out = run(home, &["fallback", "clear", "--yes"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let config = recovered_config(home);
    assert_eq!(config["model"], "recovered");
    assert_eq!(config["fallback_providers"], serde_json::json!([]));
}

#[test]
fn setup_model_builds_its_draft_from_recovered_config_and_environment() {
    let home = tempfile::tempdir().expect("tempdir");
    let home = home.path();
    let recovered_env = "TERMINAL_ENV=docker\nRECOVERY_MARKER=preserved\n";
    seed_prepared_pair(
        home,
        "model: previous\nterminal: {backend: docker}\nagent: {max_turns: 42}\n",
        "model: interrupted\nterminal: {backend: local}\nagent: {max_turns: 7}\n",
        Some(recovered_env),
    );
    let out = run(home, &["setup", "model", "gpt-4o"]);
    assert!(out.status.success(), "{}", stderr(&out));
    let config = recovered_config(home);
    assert_eq!(config["model"], "gpt-4o");
    assert_eq!(config["terminal"]["backend"], "docker");
    assert_eq!(config["agent"]["max_turns"], 42);
    assert_eq!(
        std::fs::read_to_string(home.join(".env")).expect("environment"),
        recovered_env
    );
}

#[test]
fn raw_lsp_refuses_missing_or_invalid_trailing_profile_before_mutation() {
    let home = tempfile::tempdir().expect("tempdir");
    let config = home.path().join("config.yaml");
    let original = b"lsp:\n  servers:\n    pyright:\n      disabled: true\n";
    std::fs::write(&config, original).expect("config");
    for flags in [
        &["--profile"][..],
        &["-p"],
        &["--profile=Uppercase"],
        &["--profile", "--"],
    ] {
        let mut args = vec!["lsp", "enable", "pyright"];
        args.extend(flags);
        let out = run(home.path(), &args);
        assert_eq!(out.status.code(), Some(2), "{args:?}");
        assert_eq!(std::fs::read(&config).expect("default config"), original);
    }
    let out = run(
        home.path(),
        &["-p", "default", "-p", "--tui", "lsp", "enable", "pyright"],
    );
    assert_eq!(out.status.code(), Some(2));
    assert_eq!(std::fs::read(&config).expect("default config"), original);
}

#[test]
fn raw_lsp_trailing_profile_routes_writes_and_leading_selection_wins() {
    let home = tempfile::tempdir().expect("tempdir");
    let default = home.path().join("config.yaml");
    let leading = home.path().join("profiles/leading");
    let trailing = home.path().join("profiles/trailing");
    let original = b"lsp:\n  servers:\n    pyright:\n      disabled: true\n";
    std::fs::write(&default, original).expect("default config");
    for profile in [&leading, &trailing] {
        std::fs::create_dir_all(profile).expect("profile");
        std::fs::write(profile.join("config.yaml"), original).expect("profile config");
    }

    let out = run(
        home.path(),
        &["lsp", "enable", "pyright", "--profile=trailing"],
    );
    assert!(out.status.success(), "{}", stderr(&out));
    let trailing_after = std::fs::read(trailing.join("config.yaml")).expect("trailing config");
    assert_ne!(trailing_after, original);
    let out = run(
        home.path(),
        &[
            "-p",
            "leading",
            "lsp",
            "enable",
            "pyright",
            "--profile",
            "trailing",
        ],
    );
    assert!(out.status.success(), "{}", stderr(&out));
    assert_eq!(
        std::fs::read(leading.join("config.yaml")).expect("leading config"),
        trailing_after
    );
    assert_eq!(
        std::fs::read(trailing.join("config.yaml")).expect("trailing config"),
        trailing_after
    );
    assert_eq!(std::fs::read(default).expect("default config"), original);
}

#[test]
fn raw_quiet_send_honors_trailing_profile_and_preserves_option_values() {
    let home = tempfile::tempdir().expect("tempdir");
    let other = home.path().join("profiles/other");
    std::fs::create_dir_all(&other).expect("other");
    for (profile, chat) in [(home.path(), 11), (&other, 22)] {
        std::fs::write(
            profile.join("config.yaml"),
            format!("platforms:\n  telegram:\n    home_channel: '{chat}'\n"),
        )
        .expect("config");
    }
    for flags in [&["--profile=other"][..], &["-p", "other"]] {
        let mut args = vec!["send", "-q"];
        args.extend(flags);
        args.extend([
            "--to",
            "telegram",
            "--subject",
            "-pliteral",
            "--dry-run",
            "--json",
            "--",
            "hello",
            "--profile=literal",
        ]);
        let out = run_with_env(
            home.path(),
            &args,
            &[
                ("TELEGRAM_BOT_TOKEN", "test-token"),
                ("TELEGRAM_HOME_CHANNEL", ""),
            ],
        );
        assert!(out.status.success(), "{}", stderr(&out));
        let payload: serde_json::Value = serde_json::from_slice(&out.stdout).expect("dry-run JSON");
        assert_eq!(payload["chat_id"], "22");
        assert_eq!(payload["text"], "-pliteral hello --profile=literal");
    }
}

#[test]
fn message_resume_preflight_precedes_resume_lookup() {
    // Hexe #6 R11: keyless --resume refuses on the missing key
    // before any resume lookup or DB open; with a key, the
    // unknown-session error still names the id.
    let home = tempfile::tempdir().unwrap();
    let out = run(home.path(), &["--message", "hi", "--resume", "nope"]);
    assert_eq!(out.status.code(), Some(1), "stderr: {}", stderr(&out));
    assert!(
        stderr(&out).contains("no LLM API key configured"),
        "got: {}",
        stderr(&out)
    );
    assert!(
        !home.path().join("state.db").exists(),
        "preflight must precede any DB open"
    );
    let out = run_with_env(
        home.path(),
        &["--message", "hi", "--resume", "nope"],
        &[("OPENAI_API_KEY", "test-fake-key-for-resume-test")],
    );
    assert_eq!(out.status.code(), Some(1), "stderr: {}", stderr(&out));
    assert!(stderr(&out).contains("nope"), "got: {}", stderr(&out));
}

#[test]
fn resumed_chat_records_unknown_cwd_only_after_explicit_workspace_selection() {
    use hermes_contracts::{EnsureSessionRequest, SessionId};
    use hermes_store::{ReadOnlyStore, SessionRepo, StoreHolder};

    let home = tempfile::tempdir().unwrap();
    let workspace = tempfile::tempdir().unwrap();
    let cwd = workspace.path().canonicalize().unwrap();
    let db = home.path().join("state.db");
    let session_id = "older-session";
    let store = StoreHolder::open_own_db(&db).unwrap();
    store
        .ensure_session(&EnsureSessionRequest {
            session_id: SessionId::new(session_id),
            source: "cli".to_owned(),
            parent_session_id: None,
            model: None,
            user_id: None,
            session_key: None,
        })
        .unwrap();
    drop(store);

    for (index, directory) in [None, Some(cwd.as_path()), Some(home.path())]
        .into_iter()
        .enumerate()
    {
        let mut args = vec!["chat", "--resume", session_id, "-q", "continue here"];
        if let Some(directory) = directory {
            args.extend(["--in", directory.to_str().unwrap()]);
        }
        // Fail after persisting the turn, without accessing a socket.
        let out = run_with_env(
            home.path(),
            &args,
            &[
                ("OPENAI_API_KEY", "test-key"),
                ("HERMES_LLM_BASE_URL", "http://["),
            ],
        );
        assert_eq!(out.status.code(), Some(1), "{}", stderr(&out));
        let store = ReadOnlyStore::open_read_only(&db).unwrap();
        let (saved, user_turns): (Option<String>, i64) = store.with_connection(|conn| {
            Ok(conn.query_row(
                "SELECT cwd, (SELECT COUNT(*) FROM messages WHERE session_id = sessions.id AND role = 'user') \
                 FROM sessions WHERE id = ?1",
                [session_id],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )?)
        }).unwrap();
        assert_eq!(
            user_turns,
            i64::try_from(index + 1).unwrap(),
            "{}",
            stderr(&out)
        );
        assert_eq!(
            saved.as_deref().map(Path::new),
            directory.map(|_| cwd.as_path())
        );
    }
}

#[test]
fn oneshot_failed_turn_exits_nonzero_in_all_output_formats() {
    for (prompt_flag, format) in [("-z", "text"), ("-q", "stream-json")] {
        let home = tempfile::tempdir().unwrap();
        // An invalid endpoint exercises a failed turn without opening a socket.
        let out = run_with_env(
            home.path(),
            &[
                prompt_flag,
                "hello",
                "--provider",
                "openai",
                "--format",
                format,
            ],
            &[
                ("OPENAI_API_KEY", "test-key"),
                ("HERMES_LLM_MODEL", "gpt-4o-mini"),
                ("HERMES_LLM_BASE_URL", "http://["),
            ],
        );
        let diagnostic = stderr(&out);
        assert_eq!(out.status.code(), Some(1), "{format}: {diagnostic}");
        assert!(
            diagnostic.contains("provider error:") || diagnostic.contains("transport error:"),
            "{format}: {diagnostic}"
        );
        let stdout = stdout(&out);
        if format == "stream-json" {
            let last = stdout.lines().last().expect("terminal result");
            let result: serde_json::Value = serde_json::from_str(last).unwrap();
            assert_eq!(result["type"], "result");
            assert_eq!(result["exit_code"], 1);
            assert!(result["error"].is_string());
        } else {
            assert!(stdout.is_empty(), "{stdout}");
        }
    }
}

#[test]
fn message_unknown_toolset_refuses_exit2() {
    let home = tempfile::tempdir().unwrap();
    let out = run(
        home.path(),
        &["--message", "hi", "--enabled-toolsets", "nosuchset"],
    );
    assert_eq!(out.status.code(), Some(2), "stderr: {}", stderr(&out));
    assert!(
        stderr(&out).contains("Unknown toolset: nosuchset"),
        "got: {}",
        stderr(&out)
    );
}

#[test]
fn toolsets_all_and_composite_select_tools() {
    let home = tempfile::tempdir().unwrap();
    // --toolsets all/debugging resolve through the legacy
    // resolver on the listing surface: tools are present, and
    // the debugging composite includes the file tools.
    let out = run(home.path(), &["--list-tools", "--toolsets", "all"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let text = stdout(&out);
    assert!(text.contains("read_file"), "all lists file tools: {text}");
    assert!(text.contains("terminal"), "all lists terminal: {text}");
    let out = run(home.path(), &["--list-tools", "--toolsets", "debugging"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let text = stdout(&out);
    assert!(
        text.contains("read_file"),
        "debugging composite includes file tools: {text}"
    );
    assert!(
        text.contains("terminal"),
        "debugging lists terminal: {text}"
    );
    // The chat surface accepts --toolsets all (it reaches the
    // turn and fails only on the missing key) instead of
    // erroring on or silently emptying the selection. Unknown
    // names still refuse by name (pinned elsewhere).
    let out = run(
        home.path(),
        &["chat", "--oneshot", "hi", "--toolsets", "all"],
    );
    let err = stderr(&out);
    assert!(!out.status.success(), "stderr: {err}");
    assert!(
        err.contains("no LLM API key"),
        "chat --toolsets all must reach the turn: {err}"
    );
    assert!(!err.contains("Unknown toolset"), "{err}");
}

#[test]
fn refused_flag_family_exits_1_and_changes_nothing() {
    // Every defined-but-unwired flag refuses by name with exit 1
    // before any home/profile work (never an accept-and-ignore).
    let home = tempfile::tempdir().unwrap();
    let cases: &[(&[&str], &str)] = &[
        (&["--safe-mode", "chat", "--oneshot", "hi"], "--safe-mode"),
        (&["chat", "--dev", "--oneshot", "hi"], "--dev"),
        (
            &["chat", "--oneshot", "hi", "--cpu-profile", "/tmp/x.prof"],
            "--cpu-profile",
        ),
        (
            &["chat", "--ignore-user-config", "--oneshot", "hi"],
            "--ignore-user-config",
        ),
        (&["--yolo", "doctor"], "--yolo"),
        (&["dashboard", "--insecure"], "--insecure"),
        (&["dashboard", "--host", "0.0.0.0"], "--host '0.0.0.0'"),
        (&["gateway", "proxy"], "gateway proxy"),
        (&["update", "--branch", "foo", "--check"], "--branch"),
        (&["update", "--channel", "beta", "--check"], "--channel"),
        (&["update", "--yes"], "--yes"),
        (&["setup", "--reset"], "--reset"),
        (&["setup", "--portal"], "--portal"),
        (&["setup", "--quick"], "--quick"),
        (&["setup", "--reconfigure"], "--reconfigure"),
        (
            &["import", "nope.zip", "--messaging-off"],
            "--messaging-off",
        ),
        (
            &["import", "nope.zip", "--routines-paused"],
            "--routines-paused",
        ),
    ];
    for (args, needle) in cases {
        let out = run(home.path(), args);
        assert_eq!(
            out.status.code(),
            Some(1),
            "{args:?} must exit 1, stderr: {}",
            stderr(&out)
        );
        let err = stderr(&out);
        assert!(err.contains(needle), "{args:?} must name {needle}: {err}");
        assert!(
            err.contains("Nothing was changed"),
            "{args:?} must state nothing changed: {err}"
        );
    }
    // No refusal created or modified anything under the temp home.
    assert_eq!(std::fs::read_dir(home.path()).unwrap().count(), 0);
    // --non-interactive is honored (prints status, changes nothing).
    let out = run(home.path(), &["setup", "--non-interactive"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    assert!(
        stdout(&out).contains("setup --non-interactive: printed the current configuration"),
        "got: {}",
        stdout(&out)
    );
    assert_eq!(std::fs::read_dir(home.path()).unwrap().count(), 0);
}

#[test]
fn doctor_fix_repairs_backed_items_and_skips_absent_state() {
    let home = tempfile::tempdir().unwrap();
    let out = run(home.path(), &["doctor", "--fix"]);
    // D3: every repair item is backed now, so a fresh home fully succeeds.
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let text = stdout(&out);
    assert!(text.contains("doctor --fix: created"), "got: {text}");
    assert!(text.contains("SOUL.md (basic template)"), "got: {text}");
    // D1: an absent config skips with a message instead of refusing.
    assert!(text.contains("config repair skipped"), "got: {text}");
    assert!(
        !text.contains("config drift repair is not available in this build"),
        "got: {text}"
    );
    // D2: a missing .env is created empty, and the old refusal line is gone.
    assert!(text.contains("Created empty"), "got: {text}");
    assert!(
        !text.contains("env file repair is not available in this build"),
        "got: {text}"
    );
    assert_eq!(
        std::fs::read(home.path().join(".env")).unwrap(),
        b"",
        ".env must be created empty"
    );
    // D3: a missing state.db skips without creating one, and the last
    // refusal line is gone with the unavailable list.
    assert!(text.contains("state repair skipped"), "got: {text}");
    assert!(
        !text.contains("is not available in this build"),
        "got: {text}"
    );
    assert!(
        !home.path().join("state.db").exists(),
        "skip must not create state.db"
    );
    for dir in ["cron", "sessions", "logs", "skills", "memories"] {
        assert!(home.path().join(dir).is_dir(), "{dir} must be created");
    }
    assert!(home.path().join("SOUL.md").is_file());
    // Second run: everything backed already exists; still green.
    let out = run(home.path(), &["doctor", "--fix"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    assert!(stdout(&out).contains("exists"), "got: {}", stdout(&out));
    // --ack: unknown id is exit 2 naming the catalog; known persists.
    let out = run(home.path(), &["doctor", "--ack", "bogus-id"]);
    assert_eq!(out.status.code(), Some(2), "stderr: {}", stderr(&out));
    assert!(
        stderr(&out).contains("Unknown advisory ID: 'bogus-id'"),
        "got: {}",
        stderr(&out)
    );
    let out = run(home.path(), &["doctor", "--ack", "shai-hulud-2026-05"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let config = std::fs::read_to_string(home.path().join("config.yaml")).unwrap();
    assert!(config.contains("shai-hulud-2026-05"), "got: {config}");
    assert!(config.contains("acked_advisories"), "got: {config}");
    // Plain doctor stays read-only and successful.
    let out = run(home.path(), &["doctor"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
}

#[test]
fn doctor_live_skips_without_key_and_fails_honestly_on_closed_port() {
    let home = tempfile::tempdir().unwrap();
    let out = run(home.path(), &["doctor", "--live"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let text = stdout(&out);
    assert!(text.contains("live probe:"), "got: {text}");
    assert!(text.contains("not configured"), "got: {text}");
    assert!(text.contains("skipped"), "got: {text}");
    // With a (fake) key in the profile .env and a closed loopback
    // endpoint, the probe is attempted for real and fails honestly.
    // The key value must never be printed.
    let closed_port = {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.local_addr().unwrap().port()
    };
    std::fs::write(
        home.path().join(".env"),
        "OPENAI_API_KEY=dummy-probe-key-not-real\n",
    )
    .unwrap();
    std::fs::write(
        home.path().join("config.yaml"),
        format!(
            "model:\n  provider: openai\n  default: gpt-4o-mini\n  base_url: http://127.0.0.1:{closed_port}/v1\n"
        ),
    )
    .unwrap();
    let out = run(home.path(), &["doctor", "--live"]);
    assert_eq!(out.status.code(), Some(1), "stderr: {}", stderr(&out));
    let text = stdout(&out);
    assert!(text.contains("FAILED"), "got: {text}");
    assert!(
        !text.contains("dummy-probe-key-not-real") && !stderr(&out).contains("dummy-probe-key"),
        "key material must never print: {text} {}",
        stderr(&out)
    );
}

#[test]
fn chat_flag_validation_errors_name_the_problem_and_change_nothing() {
    let home = tempfile::tempdir().unwrap();
    let cases: &[(&[&str], i32, &str)] = &[
        (
            &["chat", "--oneshot", "hi", "--toolsets", "nosuchset"],
            2,
            "Unknown toolset: nosuchset",
        ),
        (
            &["chat", "--oneshot", "hi", "--provider", "bogus"],
            1,
            "--provider 'bogus'",
        ),
        (
            &["chat", "--oneshot", "hi", "--skills", "nosuchskill"],
            1,
            "unknown skill 'nosuchskill'",
        ),
        // Hexe #6 R11: resume lookup is deferred until after the
        // credential preflight passes, so keyless runs refuse on
        // the missing key first (still exit 1, still no store
        // opened — asserted below); the named unknown-resume
        // error fires once credentials pass.
        (
            &["chat", "--oneshot", "hi", "--resume", "nosuchsession"],
            1,
            "no LLM API key configured",
        ),
        (
            &["chat", "--oneshot", "hi", "--continue"],
            1,
            "no LLM API key configured",
        ),
        (
            &["chat", "--oneshot", "hi", "--max-turns", "0"],
            1,
            "--max-turns 0",
        ),
        (&["chat", "--oneshot"], 2, "--oneshot needs a prompt"),
        (
            &["chat", "--oneshot", "hi", "--reasoning", "bogus"],
            2,
            "invalid reasoning level 'bogus'",
        ),
        (
            &[
                "chat",
                "--oneshot",
                "hi",
                "--in",
                "/nonexistent-hermes-dir-xyz",
            ],
            1,
            "--in '/nonexistent-hermes-dir-xyz'",
        ),
    ];
    for (args, code, needle) in cases {
        let out = run(home.path(), args);
        assert_eq!(
            out.status.code(),
            Some(*code),
            "{args:?} stderr: {}",
            stderr(&out)
        );
        assert!(
            stderr(&out).contains(needle),
            "{args:?} must name {needle}: {}",
            stderr(&out)
        );
    }
    // Validation runs before any profile database opens.
    assert!(
        !home.path().join("state.db").exists(),
        "validation failures must not create the store"
    );
    // Top-level -m wires the model into the chat turn (the no-key
    // error names the overridden model), and bare -z takes the
    // following words as its prompt.
    let out = run(home.path(), &["-m", "foo-model", "--oneshot", "hi"]);
    assert!(!out.status.success(), "stderr: {}", stderr(&out));
    assert!(
        stderr(&out).contains("chat with model foo-model"),
        "got: {}",
        stderr(&out)
    );
    let out = run(home.path(), &["-z", "hello", "world"]);
    assert!(!out.status.success(), "stderr: {}", stderr(&out));
    assert!(
        stderr(&out).contains("no LLM API key configured"),
        "got: {}",
        stderr(&out)
    );
    // A known skill preloads (turn proceeds to the no-key failure);
    // an unknown member of the comma list refuses by name instead.
    std::fs::create_dir_all(home.path().join("skills").join("demo")).unwrap();
    std::fs::write(
        home.path().join("skills").join("demo").join("SKILL.md"),
        "demo body",
    )
    .unwrap();
    let out = run(
        home.path(),
        &["chat", "-s", "demo,nosuch", "--oneshot", "hi"],
    );
    assert_eq!(out.status.code(), Some(1), "stderr: {}", stderr(&out));
    assert!(
        stderr(&out).contains("unknown skill 'nosuch'"),
        "got: {}",
        stderr(&out)
    );
    let out = run(home.path(), &["chat", "-s", "demo", "--oneshot", "hi"]);
    assert!(
        stderr(&out).contains("no LLM API key configured"),
        "known skill must reach the turn: {}",
        stderr(&out)
    );
}

#[test]
fn cron_pin_refusals_store_nothing_and_tz_grace_roundtrip() {
    let home = tempfile::tempdir().unwrap();
    // W12-B: --model/--script/--monitor-* are wired into the store
    // now (see below); the refusal that remains is --no-agent
    // without a script (store invariant): exit 1, stores nothing.
    let out = run(
        home.path(),
        &["cron", "create", "every", "1h", "say", "hi", "--no-agent"],
    );
    assert_eq!(out.status.code(), Some(1), "stderr: {}", stderr(&out));
    assert!(
        stderr(&out).contains("Nothing was changed"),
        "{}",
        stderr(&out)
    );
    // The --no-agent refusal comes from the store invariant (the
    // empty schema file may exist); no job row may be stored.
    let out = run(home.path(), &["cron", "list", "--all"]);
    assert!(
        stdout(&out).contains("No scheduled jobs"),
        "refused creates must not store anything: {}",
        stdout(&out)
    );
    // C2: --reasoning-effort is wired now — a valid level stores, a
    // bad spelling fails before the writer opens.
    let effort_home = tempfile::tempdir().unwrap();
    let out = run(
        effort_home.path(),
        &[
            "cron",
            "create",
            "every",
            "1h",
            "say",
            "hi",
            "--reasoning-effort",
            "high",
        ],
    );
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let out = run(
        effort_home.path(),
        &[
            "cron",
            "create",
            "every",
            "1h",
            "say",
            "hi",
            "--reasoning-effort",
            "hgih",
        ],
    );
    assert_eq!(out.status.code(), Some(1), "stderr: {}", stderr(&out));
    assert!(
        stderr(&out).contains("Invalid reasoning_effort"),
        "got: {}",
        stderr(&out)
    );
    // Real pins round-trip through create + edit.
    let out = run(
        home.path(),
        &[
            "cron",
            "create",
            "every",
            "1h",
            "say",
            "hi",
            "--paused",
            "--timezone",
            "Asia/Hong_Kong",
            "--grace-minutes",
            "30",
        ],
    );
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let out = run(home.path(), &["cron", "list", "--all"]);
    let text = stdout(&out);
    assert!(text.contains("paused"), "paused pin must show: {text}");
    let id12 = text
        .lines()
        .nth(1)
        .and_then(|line| line.split_whitespace().next())
        .expect("job line")
        .to_owned();
    // W12-B: --provider is wired now — the edit succeeds and persists.
    let out = run(
        home.path(),
        &["cron", "edit", &id12, "--provider", "anthropic"],
    );
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    // C2: --reasoning-effort is wired now — the edit succeeds and
    // persists.
    let out = run(
        home.path(),
        &["cron", "edit", &id12, "--reasoning-effort", "high"],
    );
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    assert!(
        stdout(&out).contains("Updated job"),
        "got: {}",
        stdout(&out)
    );
    let out = run(
        home.path(),
        &[
            "cron",
            "edit",
            &id12,
            "--timezone",
            "Europe/Berlin",
            "--grace-minutes",
            "45",
        ],
    );
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    assert!(
        stdout(&out).contains("Updated job"),
        "got: {}",
        stdout(&out)
    );
    let out = run(home.path(), &["cron", "edit", &id12, "--timezone", ""]);
    assert_eq!(out.status.code(), Some(1), "stderr: {}", stderr(&out));
    assert!(
        stderr(&out).contains("--timezone ''"),
        "got: {}",
        stderr(&out)
    );
    let out = run(home.path(), &["cron", "edit", &id12, "--grace-minutes", ""]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
}

#[test]
fn gateway_and_dashboard_status_verbs_without_daemon() {
    let home = tempfile::tempdir().unwrap();
    for args in [&["gateway", "status"][..], &["gateway", "list"][..]] {
        let out = run(home.path(), args);
        assert!(out.status.success(), "{args:?} stderr: {}", stderr(&out));
        assert!(
            stdout(&out).contains("not running"),
            "{args:?} got: {}",
            stdout(&out)
        );
    }
    for args in [&["gateway", "stop"][..], &["dashboard", "--stop"][..]] {
        let out = run(home.path(), args);
        assert_eq!(
            out.status.code(),
            Some(1),
            "{args:?} stderr: {}",
            stderr(&out)
        );
        assert!(
            stderr(&out).contains("Nothing was changed"),
            "{args:?}: {}",
            stderr(&out)
        );
    }
    for args in [
        &["dashboard", "--status"][..],
        &["serve", "--status"][..],
        &["serve", "--host", "127.0.0.1", "--status"][..],
    ] {
        let out = run(home.path(), args);
        assert!(out.status.success(), "{args:?} stderr: {}", stderr(&out));
        assert!(
            stdout(&out).contains("not running"),
            "{args:?} got: {}",
            stdout(&out)
        );
    }
    for verb in [
        "attach",
        "tickets",
        "enroll",
        "migrate",
        "migrate-legacy",
        "ensure",
        "setup",
        "proxy",
    ] {
        let out = run(home.path(), &["gateway", verb]);
        assert_eq!(
            out.status.code(),
            Some(1),
            "gateway {verb} stderr: {}",
            stderr(&out)
        );
        assert!(
            stderr(&out).contains(&format!("gateway {verb}:")),
            "gateway {verb} must name itself: {}",
            stderr(&out)
        );
    }
    // I10: install/uninstall/service-status are real verbs now. Against an
    // empty home uninstall is an idempotent no-op; service-status reports
    // the absent definition (or a one-line manager error where no user bus
    // exists); install refuses without a concrete loopback plan.
    let out = run(home.path(), &["gateway", "uninstall"]);
    assert!(
        out.status.success(),
        "gateway uninstall stderr: {}",
        stderr(&out)
    );
    let out = run(home.path(), &["gateway", "service-status"]);
    let status_ok = out.status.success() && stdout(&out).contains("installed=no");
    let status_err =
        out.status.code() == Some(1) && !stderr(&out).contains("not wired in this build");
    assert!(
        status_ok || status_err,
        "gateway service-status: {} / {}",
        stdout(&out),
        stderr(&out)
    );
    let out = run(home.path(), &["gateway", "install"]);
    assert_eq!(
        out.status.code(),
        Some(1),
        "gateway install stderr: {}",
        stderr(&out)
    );
    assert!(
        stderr(&out).contains("gateway install:"),
        "gateway install must name itself: {}",
        stderr(&out)
    );
    assert!(!home.path().join("gateway.pid").exists());
}

/// Exact positive status form (`"<verb>: running (pid N..."` at
/// line start) — a bare substring like `running (pid` would
/// also match looser negative phrasings, so readiness polls and
/// assertions must pin the exact positive line shape.
fn status_is_running(output: &str, verb: &str) -> bool {
    let prefix = format!("{verb}: running (pid ");
    output.lines().any(|line| line.starts_with(&prefix))
}

#[test]
fn gateway_start_status_stop_lifecycle_on_ephemeral_ports() {
    // Real detached-daemon lifecycle on OS-assigned loopback ports
    // (127.0.0.1:0 via the PORT_* env the daemon binds from).
    let home = tempfile::tempdir().unwrap();
    let env: &[(&str, &str)] = &[
        ("PORT_GATEWAY", "127.0.0.1:0"),
        ("PORT_DASHBOARD", "127.0.0.1:0"),
        ("PORT_TUI_WS", "127.0.0.1:0"),
    ];
    let start = run_with_env(home.path(), &["gateway", "start"], env);
    let mut running = String::new();
    for _ in 0..100 {
        let out = run(home.path(), &["gateway", "status"]);
        running = stdout(&out);
        if status_is_running(&running, "gateway") {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    let dash = run(home.path(), &["dashboard", "--status"]);
    // Always stop what we started, whatever the asserts below find.
    let stop = run(home.path(), &["gateway", "stop"]);
    let after = run(home.path(), &["gateway", "status"]);
    assert!(start.status.success(), "start stderr: {}", stderr(&start));
    assert!(
        stdout(&start)
            .lines()
            .any(|line| line.starts_with("gateway: started (pid ")),
        "exact started form required, got: {}",
        stdout(&start)
    );
    assert!(
        status_is_running(&running, "gateway"),
        "exact positive form required, got: {running}"
    );
    assert!(
        status_is_running(&stdout(&dash), "dashboard"),
        "dashboard status got: {}",
        stdout(&dash)
    );
    assert!(stop.status.success(), "stop stderr: {}", stderr(&stop));
    assert!(
        stdout(&after).contains("not running"),
        "got: {}",
        stdout(&after)
    );
}

/// True while /proc says `pid` is still OUR gateway: argv[0]
/// carries the renamed-copy marker and argv[1] is the service
/// verb. A missing /proc entry or any other image reads false,
/// so a recycled PID never counts as our process.
#[cfg(target_os = "linux")]
fn proc_is_renamed_gateway(pid: u32, marker: &str) -> bool {
    let bytes = match std::fs::read(format!("/proc/{pid}/cmdline")) {
        Ok(bytes) => bytes,
        Err(_) => return false,
    };
    let mut fields = bytes.split(|b| *b == 0);
    let arg0 = fields
        .next()
        .map(|part| String::from_utf8_lossy(part).into_owned())
        .unwrap_or_default();
    let arg1 = fields
        .next()
        .map(|part| String::from_utf8_lossy(part).into_owned())
        .unwrap_or_default();
    arg0.contains(marker) && arg1 == "gateway"
}

/// Parse the pid from an exact `<verb>: <state> (pid N...)` line
/// (the pid is followed by `,` or `)` depending on the verb).
#[cfg(target_os = "linux")]
fn status_line_pid(output: &str, prefix: &str) -> Option<u32> {
    output.lines().find_map(|line| {
        let rest = line.strip_prefix(prefix)?;
        let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
        if digits.is_empty() {
            None
        } else {
            digits.parse().ok()
        }
    })
}

#[cfg(target_os = "linux")]
#[test]
fn renamed_gateway_start_status_stop() {
    // A gateway started from a renamed copy of this binary must
    // still be identified — by kernel executable, never basename —
    // for start readiness, status, and stop.
    let home = tempfile::tempdir().unwrap();
    let bins = tempfile::tempdir().unwrap();
    let renamed = bins.path().join("alternate-hermes");
    std::fs::copy(env!("CARGO_BIN_EXE_hermes-agent"), &renamed).expect("copy renamed binary");
    // Emergency teardown: if any assert below fails, stop through
    // the renamed binary itself — its stop path re-verifies the
    // settled identity before signalling, so a recycled PID is
    // never touched. Disarmed by the clean stop path.
    struct StopOnDrop {
        bin: std::path::PathBuf,
        home: std::path::PathBuf,
        armed: bool,
    }
    impl Drop for StopOnDrop {
        fn drop(&mut self) {
            if self.armed {
                let _ = run_bin_with_env(&self.bin, &self.home, &["gateway", "stop"], &[]);
            }
        }
    }
    let mut guard = StopOnDrop {
        bin: renamed.clone(),
        home: home.path().to_path_buf(),
        armed: true,
    };
    let env: &[(&str, &str)] = &[("PORT_GATEWAY", "0"), ("PORT_DASHBOARD", "0")];
    let start = run_bin_with_env(&renamed, home.path(), &["gateway", "start"], env);
    assert!(start.status.success(), "start stderr: {}", stderr(&start));
    let started_out = stdout(&start);
    let started_pid = status_line_pid(&started_out, "gateway: started (pid ")
        .unwrap_or_else(|| panic!("exact started form required, got: {started_out}"));
    let mut running = String::new();
    for _ in 0..100 {
        let out = run_bin_with_env(&renamed, home.path(), &["gateway", "status"], env);
        running = stdout(&out);
        if status_is_running(&running, "gateway") {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    assert!(
        status_is_running(&running, "gateway"),
        "exact positive form required, got: {running}"
    );
    let status_pid = status_line_pid(&running, "gateway: running (pid ")
        .expect("status carries the verified pid");
    assert_eq!(
        status_pid, started_pid,
        "status must report the verified started PID"
    );
    let stop = run_bin_with_env(&renamed, home.path(), &["gateway", "stop"], env);
    let after = run_bin_with_env(&renamed, home.path(), &["gateway", "status"], env);
    guard.armed = false;
    assert!(stop.status.success(), "stop stderr: {}", stderr(&stop));
    assert!(
        stdout(&after).contains("not running"),
        "got: {}",
        stdout(&after)
    );
    for _ in 0..50 {
        if !proc_is_renamed_gateway(started_pid, "alternate-hermes") {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    assert!(
        !proc_is_renamed_gateway(started_pid, "alternate-hermes"),
        "renamed gateway process must be gone after stop"
    );
}

#[test]
fn dashboard_launched_daemon_is_visible_to_gateway_status_and_stop() {
    // A daemon launched via the `dashboard` subcommand (not
    // `gateway start`) must be recognised by gateway
    // status/stop identity checks: all serving subcommands run
    // the same daemon behind the one pid record.
    let home = tempfile::tempdir().unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_hermes-agent"))
        .args(["dashboard"])
        .env("HOME", home.path())
        .env("HERMES_HOME", home.path())
        .env("PORT_GATEWAY", "127.0.0.1:0")
        .env("PORT_DASHBOARD", "127.0.0.1:0")
        .env("PORT_TUI_WS", "127.0.0.1:0")
        .env_remove("OPENAI_API_KEY")
        .env_remove("HERMES_LLM_API_KEY")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn dashboard daemon");
    // Poll gateway status for the exact positive form.
    let mut running = String::new();
    for _ in 0..100 {
        let out = run(home.path(), &["gateway", "status"]);
        running = stdout(&out);
        if status_is_running(&running, "gateway") {
            break;
        }
        if let Ok(Some(_)) = child.try_wait() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    let dash_status = run(home.path(), &["dashboard", "--status"]);
    // Gateway stop must reach the dashboard-launched daemon.
    let stop = run(home.path(), &["gateway", "stop"]);
    // Reap the child (bounded), killing it if stop did not land.
    let mut exited = false;
    for _ in 0..50 {
        match child.try_wait() {
            Ok(Some(_)) => {
                exited = true;
                break;
            }
            Ok(None) => std::thread::sleep(std::time::Duration::from_millis(100)),
            Err(_) => break,
        }
    }
    if !exited {
        let _ = child.kill();
        let _ = child.wait();
    }
    let after = run(home.path(), &["gateway", "status"]);
    assert!(
        status_is_running(&running, "gateway"),
        "gateway status must see the dashboard-launched daemon, got: {running}"
    );
    assert!(
        status_is_running(&stdout(&dash_status), "dashboard"),
        "dashboard status got: {}",
        stdout(&dash_status)
    );
    assert!(stop.status.success(), "stop stderr: {}", stderr(&stop));
    assert!(
        exited,
        "dashboard child must exit after gateway stop (stop output: {})",
        stdout(&stop)
    );
    assert!(
        stdout(&after).contains("not running"),
        "got: {}",
        stdout(&after)
    );
}

#[test]
fn tui_prompt_cross_surface_forms_refuse_before_profile_open() {
    // Global --oneshot + chat --tui, and global prompt flags +
    // the direct `tui` subcommand, must refuse (exit 2) before
    // any profile store opens: nothing is created in the home.
    let home = tempfile::tempdir().unwrap();
    for args in [
        &["--oneshot", "hi", "chat", "--tui"][..],
        &["--oneshot", "hi", "tui"][..],
        &["--query", "hi", "chat", "--tui"][..],
        &["--tui", "chat", "--oneshot", "hi"][..],
    ] {
        let out = run(home.path(), args);
        assert_eq!(
            out.status.code(),
            Some(2),
            "args {args:?} stderr: {}",
            stderr(&out)
        );
        assert!(
            stderr(&out).contains("cannot be combined"),
            "args {args:?} got: {}",
            stderr(&out)
        );
    }
    assert!(
        !home.path().join("state.db").exists(),
        "refusal must precede any profile/store open"
    );
}

/// Extract the pid from a `gateway: started (pid N, ...)` line.
fn started_pid(output: &str) -> Option<u32> {
    let line = output
        .lines()
        .find(|l| l.starts_with("gateway: started (pid "))?;
    let rest = line.strip_prefix("gateway: started (pid ")?;
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

#[test]
fn concurrent_gateway_starts_one_winner_loser_honest_winner_untouched() {
    // Two `gateway start` invocations race on one home: exactly
    // one may report "started"; the loser must report "already
    // running" honestly (never a second started pid, never a
    // silent success for its own dead spawn) and must leave the
    // winner's daemon and pid record untouched.
    let home = tempfile::tempdir().unwrap();
    let env: &[(&str, &str)] = &[
        ("PORT_GATEWAY", "127.0.0.1:0"),
        ("PORT_DASHBOARD", "127.0.0.1:0"),
        ("PORT_TUI_WS", "127.0.0.1:0"),
    ];
    let spawn_start = || {
        let mut command = Command::new(env!("CARGO_BIN_EXE_hermes-agent"));
        command
            .args(["gateway", "start"])
            .env("HOME", home.path())
            .env("HERMES_HOME", home.path())
            .env_remove("OPENAI_API_KEY")
            .env_remove("HERMES_LLM_API_KEY")
            .env_remove("HERMES_LLM_BASE_URL")
            .env_remove("HERMES_LLM_MODEL")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        for (key, value) in env {
            command.env(key, value);
        }
        command.spawn().expect("spawn racing gateway start")
    };
    // Both processes are live at once; waits happen after both
    // spawns so the starts genuinely overlap.
    let first = spawn_start();
    let second = spawn_start();
    let out1 = first.wait_with_output().expect("first start output");
    let out2 = second.wait_with_output().expect("second start output");
    let text1 = format!("{}{}", stdout(&out1), stderr(&out1));
    let text2 = format!("{}{}", stdout(&out2), stderr(&out2));

    let status = run(home.path(), &["gateway", "status"]);
    let record_text = std::fs::read_to_string(home.path().join("gateway.pid")).unwrap_or_default();
    // Always stop whatever won, whatever the asserts below find.
    let stop = run(home.path(), &["gateway", "stop"]);
    let after = run(home.path(), &["gateway", "status"]);

    let started: Vec<Option<u32>> = [started_pid(&text1), started_pid(&text2)]
        .into_iter()
        .filter(|pid| pid.is_some())
        .collect();
    assert_eq!(
        started.len(),
        1,
        "exactly one invocation may report started; got: {text1} | {text2}"
    );
    let winner_pid = started[0].expect("winner pid");
    let loser_text = if started_pid(&text1).is_some() {
        &text2
    } else {
        &text1
    };
    assert!(
        loser_text.contains("already running"),
        "loser must honestly report already running, got: {loser_text}"
    );
    assert!(
        record_text.contains(&format!("\"pid\":{winner_pid}")),
        "pid record must name the winner {winner_pid}, got: {record_text}"
    );
    assert!(
        status_is_running(&stdout(&status), "gateway"),
        "winner must still be running after the race, got: {}",
        stdout(&status)
    );
    assert!(
        stdout(&status).contains(&format!("pid {winner_pid}")),
        "status must name the untouched winner {winner_pid}, got: {}",
        stdout(&status)
    );
    assert!(stop.status.success(), "stop stderr: {}", stderr(&stop));
    assert!(
        stdout(&after).contains("not running"),
        "got: {}",
        stdout(&after)
    );
}

#[test]
fn longtail_commands_run_end_to_end() {
    let home = tempfile::tempdir().unwrap();
    let root = home.path();
    // Seed: one skill, one auth.json provider, one MCP server,
    // one memory file — all inside the temp HERMES_HOME.
    let skill = root.join("skills").join("alpha");
    std::fs::create_dir_all(&skill).unwrap();
    std::fs::write(
        skill.join("SKILL.md"),
        "---\nname: alpha\ndescription: Alpha skill\n---\nbody\n",
    )
    .unwrap();
    std::fs::write(
        root.join("auth.json"),
        r#"{"providers":{"nous":{"access_token":"tok-secret-abcdef123456"}}}"#,
    )
    .unwrap();
    std::fs::write(
        root.join("config.yaml"),
        "mcp_servers:\n  srv:\n    command: npx\n    args: [\"-y\", \"pkg\"]\n    env:\n      API_KEY: supersecretvalue\n",
    )
    .unwrap();
    let memories = root.join("memories");
    std::fs::create_dir_all(&memories).unwrap();
    std::fs::write(memories.join("MEMORY.md"), "one fact\n§\ntwo facts\n").unwrap();

    // auth list: presence only, never the token value or tail.
    let out = run(root, &["auth", "list"]);
    assert!(out.status.success(), "auth list stderr: {}", stderr(&out));
    let text = stdout(&out);
    assert!(text.contains("nous"), "{text}");
    assert!(text.contains("logged in"), "{text}");
    assert!(!text.contains("tok-secret"), "token leaked: {text}");
    assert!(!text.contains("abcdef123456"), "token tail leaked: {text}");

    // skills install: exact refusal line on stderr, exit 1.
    let out = run(root, &["skills", "install", "owner/repo/skill"]);
    assert_eq!(out.status.code(), Some(1), "stderr: {}", stderr(&out));
    assert!(
        stderr(&out).contains(
            "hermes skills install is not available in this build: no skill registry client is wired in this build, so hub/URL installs are unavailable (installed skills can be listed, searched, and inspected). Nothing was changed."
        ),
        "got: {}",
        stderr(&out)
    );

    // skills list over the seeded skill.
    let out = run(root, &["skills", "list"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    assert!(stdout(&out).contains("alpha"), "got: {}", stdout(&out));

    // backup create + list over the seeded skills tree.
    let out = run(root, &["backup", "create", "--label", "e2e"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let out = run(root, &["backup", "list"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    assert!(stdout(&out).contains("e2e"), "got: {}", stdout(&out));

    // curator status + pause, round-trip through the state file.
    let out = run(root, &["curator", "status"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    assert!(stdout(&out).contains("Curator:"), "got: {}", stdout(&out));
    let out = run(root, &["curator", "pause"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let state: serde_json::Value = serde_json::from_str(
        &std::fs::read_to_string(root.join("skills").join(".curator_state")).unwrap(),
    )
    .unwrap();
    assert_eq!(state["paused"], serde_json::json!(true));

    // tools list: live registry rows with enabled state.
    let out = run(root, &["tools", "list"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let text = stdout(&out);
    assert!(text.contains("file [cli]"), "{text}");
    assert!(text.contains("read_file"), "{text}");

    // memory status over the seeded MEMORY.md (2 entries).
    let out = run(root, &["memory", "status"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    assert!(stdout(&out).contains("2 entries"), "got: {}", stdout(&out));

    // mcp list: server present, env secret never printed.
    let out = run(root, &["mcp", "list"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let text = stdout(&out);
    assert!(text.contains("srv"), "{text}");
    assert!(!text.contains("supersecretvalue"), "env leaked: {text}");

    // mcp test: exact refusal, exit 1.
    let out = run(root, &["mcp", "test", "srv"]);
    assert_eq!(out.status.code(), Some(1), "stderr: {}", stderr(&out));
    assert!(
        stderr(&out).contains(
            "hermes mcp test is not available in this build: MCP servers are not spawned by this build, so a live probe is not available. Nothing was changed."
        ),
        "got: {}",
        stderr(&out)
    );

    // Unknown sub-verb under a long-tail head: prescan refusal, exit 1.
    let out = run(root, &["skills", "bogusverb"]);
    assert_eq!(out.status.code(), Some(1), "stderr: {}", stderr(&out));
    assert!(
        stderr(&out).contains("skills bogusverb is not available in this build:"),
        "got: {}",
        stderr(&out)
    );
    assert!(
        stderr(&out).contains("Nothing was changed."),
        "got: {}",
        stderr(&out)
    );
}

#[test]
fn kanban_cli_board_lifecycle_smoke() {
    // Stage-2 wiring: `hermes kanban` runs the profile-local board
    // verbs for real over <profile>/kanban.db; unsupported board
    // verbs refuse by name with exit 1.
    let home = tempfile::tempdir().unwrap();
    let root = home.path();

    let out = run(root, &["kanban", "init"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    assert!(stdout(&out).contains("kanban.db"), "got: {}", stdout(&out));

    let out = run(root, &["kanban", "create", "smoke task one"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let created = stdout(&out);
    let task_id = created
        .split_whitespace()
        .next()
        .expect("create prints the task id first")
        .to_owned();
    assert!(task_id.starts_with("t_"), "got: {created}");

    let out = run(root, &["kanban", "list"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    assert!(
        stdout(&out).contains("smoke task one"),
        "got: {}",
        stdout(&out)
    );

    let out = run(root, &["kanban", "show", &task_id]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    assert!(stdout(&out).contains(&task_id), "got: {}", stdout(&out));

    let out = run(root, &["kanban", "comment", &task_id, "smoke", "note"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));

    let out = run(root, &["kanban", "complete", &task_id, "--result", "done"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));

    let out = run(root, &["kanban", "stats", "--json"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let stats: serde_json::Value =
        serde_json::from_str(&stdout(&out)).expect("stats --json parses");
    assert_eq!(stats["by_status"]["done"], 1, "got: {stats}");

    let out = run(root, &["kanban", "dispatch"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    assert!(stdout(&out).contains("promoted"), "got: {}", stdout(&out));

    let out = run(root, &["kanban", "gc"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));

    let out = run(root, &["kanban", "repair"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    assert!(
        stdout(&out).contains("integrity ok"),
        "got: {}",
        stdout(&out)
    );

    // Unsupported multi-board verb: named refusal, exit 1.
    let out = run(root, &["kanban", "boards", "create", "other-board"]);
    assert_eq!(out.status.code(), Some(1), "stderr: {}", stderr(&out));
    assert!(
        stderr(&out).contains("hermes kanban boards create: not available in this build:"),
        "got: {}",
        stderr(&out)
    );
    assert!(
        stderr(&out).contains("Nothing was changed."),
        "got: {}",
        stderr(&out)
    );

    // Unknown sub-verb: prescan refusal before clap, exit 1.
    let out = run(root, &["kanban", "bogusverb"]);
    assert_eq!(out.status.code(), Some(1), "stderr: {}", stderr(&out));
    assert!(
        stderr(&out).contains("kanban bogusverb is not available in this build:"),
        "got: {}",
        stderr(&out)
    );
}

/// Wave 11.3 integration smokes: delivered tails verbs dispatch for
/// real (clap tails-C `pause`/`resume`, raw tails-A `send --list`),
/// bare `migrate` keeps its named module refusal, and an undelivered
/// verb (`vault`) keeps the 11.1 prescan named refusal. TempDir
/// own-profile home only.
#[test]
fn wave113_tails_dispatch_smokes() {
    let home = tempfile::tempdir().expect("tempdir");
    let out = run(home.path(), &["pause"]);
    assert!(out.status.success(), "pause stderr: {}", stderr(&out));
    assert!(stdout(&out).contains("paused"), "pause: {}", stdout(&out));

    let out = run(home.path(), &["resume"]);
    assert!(out.status.success(), "resume stderr: {}", stderr(&out));
    assert!(stdout(&out).contains("resumed"), "resume: {}", stdout(&out));

    let out = run(home.path(), &["send", "--list"]);
    assert!(out.status.success(), "send --list stderr: {}", stderr(&out));
    assert!(
        stdout(&out).contains("telegram"),
        "send --list: {}",
        stdout(&out)
    );

    let out = run(home.path(), &["migrate"]);
    assert!(!out.status.success(), "bare migrate must refuse by name");

    // Vault list runs over the native encrypted store (F24): a
    // fresh temp profile prints the exact empty-store line and
    // exits 0. `vault key migrate --to keychain` refuses by name
    // (F25): no OS keychain provider is wired into this build, and
    // the key file `vault list` created stays untouched.
    let out = run(home.path(), &["vault", "list"]);
    assert_eq!(out.status.code(), Some(0), "stderr: {}", stderr(&out));
    assert!(
        stdout(&out).contains("Vault is empty. Add an item with hermes vault add."),
        "got: {}",
        stdout(&out)
    );
    let out = run(
        home.path(),
        &["vault", "key", "migrate", "--to", "keychain"],
    );
    assert_eq!(out.status.code(), Some(1), "stderr: {}", stderr(&out));
    assert!(
        stderr(&out).contains("hermes vault key migrate:")
            && stderr(&out).contains("no OS keychain provider is wired into this build"),
        "got: {}",
        stderr(&out)
    );
}

#[test]
fn backup_zip_e2e_under_temp_home() {
    // Real whole-home backup: seed the temp Rust profile home,
    // run `hermes backup -o <zip under the temp home>`, and the
    // archive must exist with the seeded (non-secret) members.
    let home = tempfile::tempdir().unwrap();
    std::fs::write(home.path().join("config.yaml"), "model: e2e\n").unwrap();
    let skill_dir = home.path().join("skills").join("demo");
    std::fs::create_dir_all(&skill_dir).unwrap();
    std::fs::write(skill_dir.join("SKILL.md"), "# e2e backup skill\n").unwrap();

    let dest = home.path().join("hermes-backup-e2e.zip");
    let out = run(home.path(), &["backup", "-o", &dest.display().to_string()]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let text = stdout(&out);
    assert!(text.contains("Backup complete:"), "got: {text}");
    assert!(text.contains("Restore with: hermes import"), "got: {text}");
    assert!(dest.is_file(), "zip must exist under the temp home");
    let bytes = std::fs::read(&dest).unwrap();
    assert!(bytes.len() > 4 && &bytes[..4] == b"PK\x03\x04", "zip magic");
    // No staging partial survives a successful run.
    let leftovers: Vec<String> = std::fs::read_dir(home.path())
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|name| name.starts_with(".hermes-partial-") || name.contains(".partial"))
        .collect();
    assert!(leftovers.is_empty(), "partials left: {leftovers:?}");
    // The archive does not contain itself (member names are
    // deflate-compressed, so assert on the stored filename
    // bytes only via the lock/report surface above; the unit
    // readback test covers member-level exclusion).
}

#[test]
fn worktree_outside_fixture_repo_refuses_without_changing_outer_gitignore() {
    fn git(dir: &Path, args: &[&str]) -> String {
        let output = Command::new("git")
            .args(args)
            .current_dir(dir)
            .env("GIT_AUTHOR_NAME", "Hermes Test")
            .env("GIT_AUTHOR_EMAIL", "test@localhost")
            .env("GIT_COMMITTER_NAME", "Hermes Test")
            .env("GIT_COMMITTER_EMAIL", "test@localhost")
            .env_remove("GIT_DIR")
            .env_remove("GIT_WORK_TREE")
            .env_remove("GIT_COMMON_DIR")
            .env_remove("GIT_INDEX_FILE")
            .env_remove("GIT_OBJECT_DIRECTORY")
            .env_remove("GIT_ALTERNATE_OBJECT_DIRECTORIES")
            .env_remove("GIT_NAMESPACE")
            .env_remove("GIT_CEILING_DIRECTORIES")
            .output()
            .expect("git runs");
        assert!(
            output.status.success(),
            "git {args:?}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8_lossy(&output.stdout).trim().to_owned()
    }

    let root = tempfile::tempdir().unwrap();
    let outer = root.path().join("outer");
    let scratch = outer.join("scratch");
    let plain = scratch.join("plain");
    std::fs::create_dir_all(&plain).unwrap();
    git(&outer, &["init", "-q"]);
    let sentinel: &[u8] = b"sentinel-outer-gitignore\n";
    std::fs::write(outer.join(".gitignore"), sentinel).unwrap();
    std::fs::write(outer.join("file.txt"), "hello\n").unwrap();
    git(&outer, &["add", "."]);
    git(&outer, &["commit", "-q", "-m", "seed"]);

    // Control: without a ceiling, plain discovers the fixture outer
    // repo, so an unceilinged run would write the outer .gitignore.
    let toplevel = git(&plain, &["rev-parse", "--show-toplevel"]);
    assert_eq!(
        std::fs::canonicalize(&toplevel).unwrap(),
        std::fs::canonicalize(&outer).unwrap(),
        "fixture discovery must resolve to the outer repo"
    );

    let hermes_home = root.path().join("hermes-home");
    std::fs::create_dir_all(&hermes_home).unwrap();
    let ceiling = std::fs::canonicalize(&scratch).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_hermes-agent"))
        .args(["chat", "--worktree", "--oneshot", "hello"])
        .current_dir(&plain)
        .env("HOME", &hermes_home)
        .env("HERMES_HOME", &hermes_home)
        .env("PORT_GATEWAY", "0")
        .env("PORT_DASHBOARD", "0")
        .env("PORT_TUI_WS", "0")
        .env("GIT_CEILING_DIRECTORIES", &ceiling)
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_COMMON_DIR")
        .env_remove("GIT_INDEX_FILE")
        .env_remove("GIT_OBJECT_DIRECTORY")
        .env_remove("GIT_ALTERNATE_OBJECT_DIRECTORIES")
        .env_remove("GIT_NAMESPACE")
        .env_remove("OPENAI_API_KEY")
        .env_remove("ANTHROPIC_API_KEY")
        .env_remove("HERMES_LLM_API_KEY")
        .env_remove("HERMES_LLM_BASE_URL")
        .env_remove("HERMES_LLM_MODEL")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("run hermes binary");

    assert!(!out.status.success(), "stderr: {}", stderr(&out));
    assert!(
        stderr(&out).contains("requires being inside a git repository"),
        "got: {}",
        stderr(&out)
    );
    assert!(
        !stdout(&out).contains("Worktree created"),
        "got: {}",
        stdout(&out)
    );
    assert_eq!(
        std::fs::read(outer.join(".gitignore")).unwrap(),
        sentinel,
        "outer .gitignore must be byte-identical after the refusal"
    );
    assert!(
        !outer.join(".worktrees").exists(),
        "no worktree tree may be created under the outer repo"
    );
}
