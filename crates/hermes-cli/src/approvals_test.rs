//! Read-only `hermes approvals test`: compose the actual Rust command and
//! per-tool policy evaluators, without constructing tools, running commands,
//! opening sessions, prompting, writing grants or changing configuration.
//!
//! Wire/report semantics follow pinned upstream `hermes_cli/approvals_test.py`.
//! The Rust command classifier exposes no normalized-variant trace and its
//! runtime has no isolated-container bypass. Reports name those limits rather
//! than simulating Python-only guard behavior. Tool aliases are canonicalized;
//! arguments are raw JSON because this path has no populated tool schemas.

use std::io::Write;
use std::path::Path;
use std::process::ExitCode;

use clap::{Args, Subcommand};
use hermes_agent::policy::{config_string_list, config_string_list_top};
use hermes_security::tool_policy::{self, Verb};
use hermes_security::{
    ApprovalDecision, ApprovalPolicy, RiskClass, classify_command, decide, glob_match,
};
use serde_json::{Value, json};

const EXIT_ALLOW: u8 = 0;
const EXIT_USAGE: u8 = 1;
const EXIT_ASK: u8 = 2;
const EXIT_DENY: u8 = 3;
const TRACE_LIMITATION: &str = "Only the original command is exposed; the Rust classifier's internal token normalization is not exported.";

#[derive(Args, Debug)]
pub(super) struct ApprovalsArgs {
    #[command(subcommand)]
    pub command: Option<ApprovalsCommand>,
}

#[derive(Subcommand, Debug)]
pub(super) enum ApprovalsCommand {
    /// Preview an approval verdict without running, prompting or persisting.
    #[command(
        after_help = "Exit codes: 0 allow, 1 usage error, 2 ask, 3 deny. Use -- before the command to protect its flags. Tool arguments are raw JSON: no tool schema coercion runs in this preview. Command previews use the Rust runtime guards for every backend; no isolated-container bypass is implemented. Internal normalized-command variants are not exposed by this runtime."
    )]
    Test(TestArgs),
}

#[derive(Args, Debug, Default)]
pub(super) struct TestArgs {
    /// Terminal backend label; the Rust runtime applies its guards to all backends.
    #[arg(long = "env-type", default_value = "local")]
    pub env_type: String,
    /// Emit one machine-readable JSON report.
    #[arg(long)]
    pub json: bool,
    /// Preview approvals.tools for this tool instead of a shell command.
    #[arg(long, value_name = "NAME")]
    pub tool: Option<String>,
    /// Raw tool arguments as a JSON object (default: {}).
    #[arg(long = "args", value_name = "JSON")]
    pub tool_args: Option<String>,
    /// Command to preview. Prefix with -- to protect the command's own flags.
    #[arg(
        value_name = "COMMAND",
        trailing_var_arg = true,
        allow_hyphen_values = true
    )]
    pub command_words: Vec<String>,
}

enum Target {
    Command { text: String, env_type: String },
    Tool { name: String, arguments: Value },
}

struct Preview {
    payload: Value,
    exit: u8,
}

fn parse_target(args: &TestArgs) -> Result<Target, String> {
    let words = args
        .command_words
        .strip_prefix(&["--".to_owned()])
        .unwrap_or(&args.command_words);
    if let Some(name) = args.tool.as_deref() {
        if !words.is_empty() {
            return Err(
                "usage: pass either --tool NAME [--args JSON] or a command, not both".into(),
            );
        }
        let name = name.trim();
        if name.is_empty() {
            return Err("usage: --tool needs a non-empty tool name".into());
        }
        let arguments = match args.tool_args.as_deref() {
            None => json!({}),
            Some(raw) => {
                serde_json::from_str(raw).map_err(|_| "--args must be a JSON object".to_owned())?
            }
        };
        if !arguments.is_object() {
            return Err("--args must be a JSON object".into());
        }
        return Ok(Target::Tool {
            name: hermes_tools::canonical_name(name).to_owned(),
            arguments,
        });
    }
    if args.tool_args.is_some() {
        return Err(
            "usage: --args needs --tool NAME (hermes approvals test --tool NAME --args JSON)"
                .into(),
        );
    }
    if words.is_empty() {
        return Err(
            "usage: hermes approvals test [--env-type TYPE] [--json] -- <command...>".into(),
        );
    }
    Ok(Target::Command {
        text: words.join(" "),
        env_type: if args.env_type.is_empty() {
            "local".to_owned()
        } else {
            args.env_type.clone()
        },
    })
}

fn tool_preview(config: Result<&Value, &'static str>, name: &str, arguments: &Value) -> Preview {
    let invocation = tool_policy::display_invocation(name, arguments);
    let evaluation = config.and_then(|config| tool_policy::evaluate(config, name, arguments));
    let (verb, deciding, matched, detail) = match evaluation {
        Ok(evaluation) => {
            let detail = match evaluation.verb {
                Verb::Allow => "runs without an approvals.tools prompt (other guards still apply)",
                Verb::Ask => {
                    "asks a person every time; a session/always answer covers only these exact arguments"
                }
                Verb::Deny => "blocked, even under --yolo or approvals.mode: off",
            };
            (
                evaluation.verb,
                evaluation.deciding_rules,
                evaluation.matched,
                detail,
            )
        }
        Err(error) => (Verb::Deny, Vec::new(), Vec::new(), error),
    };
    let exit = match verb {
        Verb::Allow => EXIT_ALLOW,
        Verb::Ask => EXIT_ASK,
        Verb::Deny => EXIT_DENY,
    };
    Preview {
        payload: json!({"tool": name, "invocation": invocation, "verdict": verb,
        "deciding_rules": deciding, "matched": matched, "detail": detail}),
        exit,
    }
}

fn command_preview(
    config: Result<&Value, &'static str>,
    command: &str,
    env_type: &str,
    yolo: bool,
    sudo_password: bool,
) -> Preview {
    let scanner = hermes_security::RegexSecretScanner::new();
    let shown = hermes_security::SecretScanner::redact_text(&scanner, command);
    let result = |verdict: &str, exit: u8, rule: Option<String>, detail: &str| Preview {
        payload: json!({"command": shown, "env_type": env_type, "verdict": verdict,
            "exit_code": exit, "rule": rule, "detail": detail,
            "normalized_variants": [], "command_trace": [shown], "trace_detail": TRACE_LIMITATION}),
        exit,
    };
    let config = match config {
        Ok(config) => config,
        Err(error) => return result("user-deny", EXIT_DENY, None, error),
    };
    let terminal = match tool_policy::evaluate(config, "terminal", &json!({"command":command})) {
        Ok(evaluation) => evaluation,
        Err(error) => return result("user-deny", EXIT_DENY, None, error),
    };
    if terminal.verb == Verb::Deny {
        return result(
            "user-deny",
            EXIT_DENY,
            terminal.deciding_rules.first().cloned(),
            "blocked by approvals.tools",
        );
    }
    let off = config
        .get("approvals")
        .and_then(|section| section.get("mode"))
        .and_then(Value::as_str)
        .is_some_and(|mode| mode.trim().eq_ignore_ascii_case("off"));
    let policy = ApprovalPolicy {
        yolo_or_off: yolo || off,
        unattended: false,
        deny_globs: config_string_list(config, "approvals", "deny"),
        allowlist: config_string_list_top(config, &["command_allowlist"]),
        sudo_password_configured: sudo_password,
    };
    let assessment = classify_command(command);
    let decision = decide(command, &assessment, &policy);
    let reason = || assessment.reasons.first().cloned();
    match decision {
        ApprovalDecision::Deny if assessment.risk == RiskClass::Hardline => result(
            "hardline-deny",
            EXIT_DENY,
            reason(),
            "matches a runtime hardline floor (never bypassed by --yolo or approvals.mode: off)",
        ),
        ApprovalDecision::Deny if assessment.sudo_stdin && !policy.sudo_password_configured => {
            result(
                "hardline-deny",
                EXIT_DENY,
                reason(),
                "sudo stdin guard (no configured sudo password)",
            )
        }
        ApprovalDecision::Deny => {
            let lowered = command.trim().to_lowercase();
            let matched = policy
                .deny_globs
                .iter()
                .find(|pattern| {
                    let pattern = pattern.trim().to_lowercase();
                    !pattern.is_empty() && glob_match(&pattern, &lowered)
                })
                .cloned();
            result(
                "user-deny",
                EXIT_DENY,
                matched,
                "matches approvals.deny (blocked even under --yolo or approvals.mode: off)",
            )
        }
        ApprovalDecision::Ask | ApprovalDecision::Allow if terminal.verb == Verb::Ask => result(
            "ask-approval",
            EXIT_ASK,
            terminal.deciding_rules.first().cloned(),
            "approvals.tools requires a human decision for this invocation",
        ),
        ApprovalDecision::Ask => result(
            "ask-approval",
            EXIT_ASK,
            reason(),
            if assessment.risk == RiskClass::ScanIncomplete {
                "the Rust runtime could not finish scanning this command and requires a human decision"
            } else {
                "matches a dangerous-command pattern; the runtime would raise an interactive approval prompt"
            },
        ),
        ApprovalDecision::Allow => result(
            "allow",
            EXIT_ALLOW,
            None,
            "the runtime's command approval decision allows this command",
        ),
    }
}

fn preview(
    args: &TestArgs,
    config: Result<&Value, &'static str>,
    yolo: bool,
    sudo: bool,
) -> Result<Preview, String> {
    Ok(match parse_target(args)? {
        Target::Command { text, env_type } => command_preview(config, &text, &env_type, yolo, sudo),
        Target::Tool { name, arguments } => tool_preview(config, &name, &arguments),
    })
}

fn render(outcome: &Preview, json_output: bool) -> Result<String, String> {
    if json_output {
        return serde_json::to_string_pretty(&outcome.payload)
            .map(|text| format!("{text}\n"))
            .map_err(|_| "could not serialize approval preview".to_owned());
    }
    let payload = &outcome.payload;
    let text = |key: &str| payload[key].as_str().unwrap_or_default();
    let mut lines = Vec::new();
    if payload.get("tool").is_some() {
        lines.push(format!("tool    : {}", text("invocation")));
    } else {
        lines.push(format!("command : {}", text("command")));
        lines.push(format!("env-type: {}", text("env_type")));
    }
    lines.push(format!(
        "verdict : {}  (exit {})",
        text("verdict"),
        outcome.exit
    ));
    if let Some(rule) = payload.get("rule").and_then(Value::as_str) {
        lines.push(format!("rule    : {rule}"));
    }
    if let Some(rules) = payload.get("deciding_rules").and_then(Value::as_array) {
        let rules = rules.iter().filter_map(Value::as_str).collect::<Vec<_>>();
        if !rules.is_empty() {
            lines.push(format!("rule    : {}", rules.join(", ")));
        }
    }
    lines.push(format!("detail  : {}", text("detail")));
    if let Some(matched) = payload.get("matched").and_then(Value::as_array) {
        lines.push(
            "matching approvals.tools rules (strictest wins: deny, then ask, then allow):".into(),
        );
        if matched.is_empty() {
            lines.push("  - (none): -".into());
        }
        for row in matched {
            lines.push(format!(
                "  - {}: {}",
                row["rule"].as_str().unwrap_or_default(),
                row["verb"].as_str().unwrap_or_default()
            ));
        }
    } else {
        lines.push("command trace (original input passed to the runtime classifier):".into());
        lines.push(format!("  - {}", text("command")));
        lines.push(TRACE_LIMITATION.into());
    }
    Ok(format!("{}\n", lines.join("\n")))
}

fn write_text(output: &mut dyn Write, text: &str, exit: u8) -> u8 {
    match output.write_all(text.as_bytes()) {
        Ok(()) => exit,
        Err(error) => {
            eprintln!("could not write approval preview: {error}");
            EXIT_USAGE
        }
    }
}

fn run_at(home: &Path, args: &TestArgs, yolo: bool, sudo: bool, output: &mut dyn Write) -> u8 {
    if let Err(error) = parse_target(args) {
        return write_text(output, &format!("{error}\n"), EXIT_USAGE);
    }
    let config = hermes_agent::policy::read_tool_config(home);
    let result = preview(args, config.as_ref().map_err(|error| *error), yolo, sudo)
        .and_then(|outcome| render(&outcome, args.json).map(|text| (text, outcome.exit)));
    match result {
        Ok((text, exit)) => write_text(output, &text, exit),
        Err(error) => write_text(output, &format!("{error}\n"), EXIT_USAGE),
    }
}

pub(super) fn run(profile: &str, args: ApprovalsArgs, cli_yolo: bool) -> ExitCode {
    let Some(ApprovalsCommand::Test(args)) = args.command else {
        eprintln!("usage: hermes approvals test [--tool NAME --args JSON | -- COMMAND]");
        return ExitCode::from(EXIT_USAGE);
    };
    if let Err(error) = parse_target(&args) {
        eprintln!("{error}");
        return ExitCode::from(EXIT_USAGE);
    }
    let paths = match super::cli_command_paths(profile) {
        Ok(paths) => paths,
        Err(error) => {
            eprintln!("{error}");
            return ExitCode::from(EXIT_USAGE);
        }
    };
    let yolo = cli_yolo || hermes_agent::policy::yolo_env_enabled();
    let sudo = hermes_agent::policy::sudo_password_configured_in_env();
    ExitCode::from(run_at(
        &paths.profile_home,
        &args,
        yolo,
        sudo,
        &mut std::io::stdout().lock(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn shell(command: &str) -> TestArgs {
        TestArgs {
            env_type: "local".into(),
            command_words: vec![command.into()],
            ..TestArgs::default()
        }
    }
    fn tool(name: &str, args: &str) -> TestArgs {
        TestArgs {
            tool: Some(name.into()),
            tool_args: Some(args.into()),
            ..TestArgs::default()
        }
    }

    #[test]
    fn approvals_shell_preview_applies_tool_policy_even_under_yolo() {
        for (verb, exit) in [("deny", 3), ("ask", 2), ("unknown", 3), ("allow", 0)] {
            let config = json!({"approvals":{"tools":{"terminal(command=echo *)":verb}}});
            let output = preview(&shell("echo hello"), Ok(&config), true, false).expect("preview");
            assert_eq!(output.exit, exit, "{verb}");
            let hardline = preview(&shell("rm -rf /"), Ok(&config), true, false).expect("floor");
            assert_eq!(hardline.exit, 3);
        }
    }

    #[test]
    fn approvals_preview_uses_runtime_command_floors_and_interactive_outcomes() {
        let empty = json!({});
        for (command, yolo, verdict, code) in [
            ("echo hello", false, "allow", 0),
            ("rm -rf ./build", false, "ask-approval", 2),
            ("rm -rf ./build", true, "allow", 0),
            ("rm -rf /", false, "hardline-deny", 3),
            ("rm -rf /", true, "hardline-deny", 3),
            ("sudo -S true", false, "hardline-deny", 3),
        ] {
            let output = preview(&shell(command), Ok(&empty), yolo, false).unwrap();
            assert_eq!(output.exit, code, "{command}: {}", output.payload);
            assert_eq!(output.payload["verdict"], verdict);
            assert_eq!(output.payload["command"], command);
            assert_eq!(output.payload["exit_code"], code);
            assert_eq!(output.payload["normalized_variants"], json!([]));
            assert_eq!(output.payload["command_trace"], json!([command]));
        }
    }

    #[test]
    fn approvals_preview_deny_allowlist_mode_off_and_scan_limit_follow_rust_runtime() {
        let denied = json!({"approvals":{"mode":"off","deny":["*restricted*"]},"command_allowlist":["echo restricted"]});
        let mut args = shell("echo restricted");
        args.env_type = "docker".into();
        let output = preview(&args, Ok(&denied), true, false).unwrap();
        assert_eq!(output.exit, 3);
        assert_eq!(output.payload["verdict"], "user-deny");
        assert_eq!(output.payload["rule"], "*restricted*");
        let allowlisted = json!({"command_allowlist":["rm -rf ./build"]});
        assert_eq!(
            preview(&shell("rm -rf ./build"), Ok(&allowlisted), false, false)
                .unwrap()
                .exit,
            0
        );
        let off = json!({"approvals":{"mode":"off"}});
        assert_eq!(
            preview(&shell("rm -rf ./build"), Ok(&off), false, false)
                .unwrap()
                .exit,
            0
        );
        let long = "a".repeat(hermes_security::approval::MAX_COMMAND_CHARS + 1);
        assert_eq!(
            preview(&shell(&long), Ok(&json!({})), true, false)
                .unwrap()
                .exit,
            2,
            "the current Rust runtime always asks on an incomplete scan, including yolo"
        );
    }

    #[test]
    fn approvals_tool_preview_keeps_strictest_rule_and_normalizes_runtime_aliases() {
        let config = json!({"approvals":{"tools":{
            "send_message":"allow","send_*":"ask","send_message(target=telegram:*)":"deny",
            "read_file":"deny"
        }}});
        for (target, verdict, code) in [("telegram:123", "deny", 3), ("discord:456", "ask", 2)] {
            let output = preview(
                &tool("send_message", &json!({"target":target}).to_string()),
                Ok(&config),
                true,
                false,
            )
            .unwrap();
            assert_eq!(output.payload["verdict"], verdict);
            assert_eq!(output.exit, code);
            assert!(
                !output.payload["deciding_rules"]
                    .as_array()
                    .unwrap()
                    .is_empty()
            );
            assert!(output.payload["matched"].as_array().unwrap().len() >= 2);
            assert!(
                output.payload["invocation"]
                    .as_str()
                    .unwrap()
                    .starts_with("send_message")
            );
        }
        let alias = preview(
            &tool("file_read", "{\"path\":\"x\"}"),
            Ok(&config),
            false,
            false,
        )
        .unwrap();
        assert_eq!(alias.payload["tool"], "read_file");
        assert_eq!(alias.exit, 3);
        let unknown = preview(&tool("not_registered", "{}"), Ok(&json!({})), false, false).unwrap();
        assert_eq!(unknown.exit, 0);
        assert!(
            unknown.payload["detail"]
                .as_str()
                .unwrap()
                .contains("other guards still apply")
        );
    }

    #[test]
    fn approvals_preview_unreadable_policy_is_a_machine_readable_deny() {
        for args in [shell("echo hello"), tool("send_message", "{}")] {
            let outcome = preview(&args, Err("policy unreadable"), true, false).unwrap();
            assert_eq!(outcome.exit, 3);
            assert_eq!(outcome.payload["detail"], "policy unreadable");
            assert!(
                outcome.payload["verdict"]
                    .as_str()
                    .unwrap()
                    .contains("deny")
            );
        }
        let malformed = json!({"approvals":{"tools":{"read_file":"not-a-verb"}}});
        assert_eq!(
            preview(&tool("read_file", "{}"), Ok(&malformed), true, false)
                .unwrap()
                .exit,
            3
        );
    }

    #[test]
    fn approvals_preview_usage_errors_never_create_profile_state() {
        let mut both = tool("read_file", "{}");
        both.command_words.push("echo hello".into());
        let missing_tool = TestArgs {
            tool_args: Some("{}".into()),
            ..TestArgs::default()
        };
        for args in [
            both,
            missing_tool,
            TestArgs::default(),
            tool("read_file", "[]"),
            tool("read_file", "{broken"),
            tool(" ", "{}"),
        ] {
            let profile = tempfile::tempdir().unwrap();
            let mut output = Vec::new();
            assert_eq!(run_at(profile.path(), &args, false, false, &mut output), 1);
            assert!(!output.is_empty());
            assert_eq!(std::fs::read_dir(profile.path()).unwrap().count(), 0);
        }
    }

    #[test]
    fn approvals_dry_run_reads_config_once_without_execution_prompt_or_persistence() {
        let profile = tempfile::tempdir().unwrap();
        let path = profile.path().join("config.yaml");
        let original = "approvals:\n  tools:\n    read_file: deny\n";
        std::fs::write(&path, original).unwrap();
        let mut args = tool("file_read", "{\"path\":\"never-opened\"}");
        args.json = true;
        let mut stdout = Vec::new();
        assert_eq!(run_at(profile.path(), &args, false, false, &mut stdout), 3);
        let payload: Value = serde_json::from_slice(&stdout).unwrap();
        assert_eq!(payload["verdict"], "deny");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), original);
        assert_eq!(std::fs::read_dir(profile.path()).unwrap().count(), 1);
        let marker = profile.path().join("must-not-exist");
        let mut args = shell(&format!("touch {}", marker.display()));
        args.json = true;
        stdout.clear();
        assert_eq!(run_at(profile.path(), &args, false, false, &mut stdout), 0);
        assert!(!marker.exists());
        assert_eq!(std::fs::read_dir(profile.path()).unwrap().count(), 1);
        assert!(
            serde_json::from_slice::<Value>(&stdout).is_ok(),
            "JSON has no human preamble"
        );
    }
}
