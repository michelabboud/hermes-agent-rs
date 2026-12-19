//! `hermes pairing`: the operator's side of chat-bot pairing.
//!
//! A stranger who messages the bot is sent a one-time code; the operator
//! lists the waiting requests, approves one by its request id or by that
//! code, and takes an approval back. Every verb runs the same locked
//! transactions as the dashboard
//! ([`hermes_daemon::dashboard_api_messaging::pairing`]) on the home of
//! the profile selected with `-p`.
//!
//! Codes, salts and hashes are never printed. Neither is a word the
//! operator typed that was not recognised: it may be a code in the wrong
//! place. That includes clap's own usage errors, which quote the
//! offending argument (see [`usage_error`]).
//!
//! Exit codes: 0 done, 1 refused or failed, 2 usage.

use std::fmt::Write as _;
use std::process::ExitCode;

use clap::{Args, Subcommand};
use hermes_agent::turn_factory::ProcessEnvSnapshot;
use hermes_daemon::cron_ticker::ProfileInfo;
use hermes_daemon::dashboard_api_messaging::pairing as store;
use serde_json::Value;

/// Top-level command word.
const HEAD: &str = "pairing";
/// Exit code of a usage error, as clap's.
pub(crate) const USAGE_EXIT: u8 = 2;

const USAGE: &str = "\
error: these are not valid arguments for `pairing` (they are not repeated here, in case one is a pairing code)

Usage: hermes-agent pairing [list]
       hermes-agent pairing approve <PLATFORM> <CODE_OR_REQUEST_ID>
       hermes-agent pairing revoke <PLATFORM> <USER_ID>
       hermes-agent pairing clear-pending

Quote a code that has spaces in it. For more information, try 'hermes-agent pairing --help'.";

#[derive(Args, Debug)]
pub(crate) struct PairingArgs {
    #[command(subcommand)]
    command: Option<PairingCommand>,
}

#[derive(Subcommand, Debug)]
enum PairingCommand {
    /// Show waiting requests and approved users (the default)
    List,
    /// Approve a waiting request
    Approve {
        /// Chat platform, such as `telegram`
        #[arg(value_name = "PLATFORM")]
        platform: String,
        /// Request id from `pairing list`, or the code the bot sent the user
        #[arg(value_name = "CODE_OR_REQUEST_ID")]
        target: String,
    },
    /// Take a user off the approved list (configured allowlists stay)
    Revoke {
        /// Chat platform, such as `telegram`
        #[arg(value_name = "PLATFORM")]
        platform: String,
        /// User id from `pairing list`
        #[arg(value_name = "USER_ID")]
        user_id: String,
    },
    /// Drop every waiting request; approved users stay
    ClearPending,
}

/// What one command prints, and its exit code.
#[derive(Debug, Default, PartialEq, Eq)]
struct Report {
    out: String,
    err: String,
    code: u8,
}

impl Report {
    fn done(out: String) -> Self {
        Self {
            out,
            ..Self::default()
        }
    }

    fn refused(err: String) -> Self {
        Self {
            err,
            code: 1,
            ..Self::default()
        }
    }
}

/// The text to print in place of clap's `error` when the command word
/// `head` is ours: clap quotes the argument it rejects, which here can be
/// a pairing code. `None` leaves the error, or the help text, to clap.
pub(crate) fn usage_error(head: Option<&str>, error: &clap::Error) -> Option<String> {
    (error.use_stderr() && head.is_some_and(|head| head.eq_ignore_ascii_case(HEAD)))
        .then(|| USAGE.to_owned())
}

/// Whether `head` is our command word in a case clap does not accept.
pub(crate) fn is_miscased_head(head: &str) -> bool {
    head != HEAD && head.eq_ignore_ascii_case(HEAD)
}

/// `hermes pairing` for the selected `profile`.
pub(crate) async fn run(profile: &str, args: PairingArgs) -> ExitCode {
    let paths = match crate::cli_command_paths(profile) {
        Ok(paths) => paths,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let profile = ProfileInfo {
        name: profile.to_owned(),
        home: paths.profile_home,
        root: paths.root,
        python_root: paths.python_root,
    };
    // The store blocks on its file lock.
    let task = tokio::task::spawn_blocking(move || {
        execute(&profile, &ProcessEnvSnapshot::capture(), args)
    });
    match task.await {
        Ok(report) => {
            print!("{}", report.out);
            eprint!("{}", report.err);
            ExitCode::from(report.code)
        }
        Err(e) => {
            eprintln!("error: cannot finish the pairing command: {e}");
            ExitCode::FAILURE
        }
    }
}

fn execute(profile: &ProfileInfo, env: &ProcessEnvSnapshot, args: PairingArgs) -> Report {
    match args.command.unwrap_or(PairingCommand::List) {
        PairingCommand::List => list(profile),
        PairingCommand::Approve { platform, target } => approve(profile, &platform, &target),
        PairingCommand::Revoke { platform, user_id } => revoke(profile, env, &platform, &user_id),
        PairingCommand::ClearPending => match store::clear_pending(&profile.home) {
            Ok(0) => Report::done("No pending requests to clear.\n".to_owned()),
            Ok(n) => Report::done(format!("Cleared {n} pending pairing request(s).\n")),
            Err(e) => failed(&e),
        },
    }
}

/// The command line that reaches this profile again.
fn command(profile: &ProfileInfo) -> String {
    if profile.name == hermes_home::DEFAULT_PROFILE {
        format!("hermes-agent {HEAD}")
    } else {
        format!("hermes-agent -p {} {HEAD}", profile.name)
    }
}

/// A store failure. Its text is one of the store's fixed messages, which
/// carry no path, input or secret.
fn failed(error: &str) -> Report {
    Report::refused(format!("error: {error}\n"))
}

fn list(profile: &ProfileInfo) -> Report {
    let listing = match store::list(&profile.home) {
        Ok(listing) => listing,
        Err(e) => return failed(&e),
    };
    let mut report = Report::default();
    let out = &mut report.out;
    if !listing.pending.is_empty() {
        let _ = writeln!(out, "Pending pairing requests ({}):", listing.pending.len());
        table_row(out, ["Platform", "Request ID", "User ID", "Name", "Age"]);
        for row in &listing.pending {
            let request_id = match text(row, "request_id") {
                id if id.is_empty() => "-".to_owned(),
                id => id,
            };
            let age = row["age_minutes"].as_i64().unwrap_or_default().max(0);
            table_row(
                out,
                [
                    &text(row, "platform"),
                    &request_id,
                    &text(row, "user_id"),
                    &text(row, "user_name"),
                    &format!("{age}m ago"),
                ],
            );
        }
        let _ = writeln!(
            out,
            "Approve with: {} approve <platform> <request-id>\n\
             The code the bot sent the user also works, if they relay it.",
            command(profile)
        );
    } else if listing.unreadable_pending.is_empty() {
        out.push_str("No pending pairing requests.\n");
    }
    out.push('\n');
    if !listing.approved.is_empty() {
        let _ = writeln!(out, "Approved users ({}):", listing.approved.len());
        table_row(out, ["Platform", "User ID", "Name"]);
        for row in &listing.approved {
            table_row(
                out,
                [
                    &text(row, "platform"),
                    &text(row, "user_id"),
                    &text(row, "user_name"),
                ],
            );
        }
    } else if listing.unreadable_approved.is_empty() {
        out.push_str("No approved users.\n");
    }
    for (kind, platforms) in [
        ("pending requests", &listing.unreadable_pending),
        ("approved users", &listing.unreadable_approved),
    ] {
        for platform in platforms {
            report.code = 1;
            let _ = writeln!(
                report.err,
                "error: {}: the file of {kind} is malformed or not a regular file; \
                 its entries are not shown. Nothing was changed.",
                printable(platform)
            );
        }
    }
    report
}

/// One line of a table; every column but the last is padded.
fn table_row<const N: usize>(out: &mut String, cells: [&str; N]) {
    let mut line = String::new();
    for cell in cells {
        let _ = write!(line, "  {cell:<18}");
    }
    out.push_str(line.trim_end());
    out.push('\n');
}

/// A text field of a store row, safe to print.
fn text(row: &Value, key: &str) -> String {
    printable(row[key].as_str().unwrap_or_default())
}

/// `raw` without the characters that could drive the terminal or reorder
/// the line: a display name is whatever the stranger chose.
fn printable(raw: &str) -> String {
    raw.chars()
        .map(|c| match c {
            '\u{200e}' | '\u{200f}' | '\u{2028}'..='\u{202e}' | '\u{2066}'..='\u{2069}' => {
                char::REPLACEMENT_CHARACTER
            }
            c if c.is_control() => char::REPLACEMENT_CHARACTER,
            c => c,
        })
        .collect()
}

/// The registered platform the operator named, or the refusal. The word
/// itself is not repeated: it may be a code typed in the wrong place.
fn platform_of(name: &str) -> Result<&'static str, Report> {
    store::registered_platform(name).map_err(|_| {
        let known: Vec<&str> = store::registered_platforms().collect();
        Report::refused(format!(
            "error: that is not a registered platform. Registered platforms: {}.\n",
            known.join(", ")
        ))
    })
}

fn approve(profile: &ProfileInfo, platform: &str, target: &str) -> Report {
    let platform = match platform_of(platform) {
        Ok(platform) => platform,
        Err(refusal) => return refusal,
    };
    match store::approve(&profile.home, platform, target) {
        Ok(user) => Report::done(format!(
            "Approved: user {} on {platform} can now use the bot.\n\
             They'll be recognized automatically on their next message.\n",
            printable(&user)
        )),
        Err(e) if e == store::ERR_LOCKED => Report::refused(format!(
            "error: {platform} is locked out after too many failed codes; codes are refused for \
             up to {} minutes. A request id from `{} list` still works.\n",
            store::LOCKOUT_SECONDS / 60,
            command(profile)
        )),
        Err(e) if e == store::ERR_NOT_FOUND => Report::refused(format!(
            "error: pairing request or code not found or expired on {platform}. \
             Run `{} list` to see pending requests.\n",
            command(profile)
        )),
        Err(e) => failed(&e),
    }
}

fn revoke(profile: &ProfileInfo, env: &ProcessEnvSnapshot, platform: &str, user: &str) -> Report {
    let platform = match platform_of(platform) {
        Ok(platform) => platform,
        Err(refusal) => return refusal,
    };
    let user = user.trim();
    let mut report = match store::revoke(&profile.home, platform, user) {
        Ok(true) => Report::done(format!(
            "Removed user {} from the approved list on {platform}.\n",
            printable(user)
        )),
        Ok(false) => Report::refused(format!(
            "error: that user is not in the approved list on {platform}. Nothing was changed.\n"
        )),
        Err(e) => return failed(&e),
    };
    // An approval is only one way in. What the settings grant stays, and
    // saying otherwise would leave the operator falsely reassured.
    match store::configured_grants(profile, env, platform, user) {
        Ok(grants) if grants.is_empty() => {}
        Ok(grants) => {
            let note = format!(
                "This user may still have access through settings this command does not change: \
                 {}.\n",
                grants.join(", ")
            );
            if report.code == 0 {
                report.out.push_str(&note);
            } else {
                report.err.push_str(&note);
            }
        }
        Err(_) => report.err.push_str(
            "warning: the profile's .env or config.yaml could not be read, so access granted \
             there was not checked. This user may still have access through it.\n",
        ),
    }
    report
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use clap::Parser as _;
    use hermes_daemon::dashboard_api_messaging::pairing::Offer;

    use super::*;
    use crate::{Cli, Command};

    const P: &str = "telegram";

    fn now() -> u64 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock after 1970")
            .as_secs()
    }

    fn argv(words: &[&str]) -> Vec<String> {
        words.iter().map(|w| (*w).to_owned()).collect()
    }

    fn profile(name: &str, home: &Path) -> ProfileInfo {
        ProfileInfo {
            name: name.to_owned(),
            home: home.to_path_buf(),
            root: home.to_path_buf(),
            python_root: None,
        }
    }

    /// Parse `hermes-agent <words>` as `main` does and run it at `home`.
    fn hermes_as(name: &str, home: &Path, words: &[&str]) -> Report {
        let full = std::iter::once("hermes-agent").chain(words.iter().copied());
        match Cli::try_parse_from(full).expect("argv parses").command {
            Some(Command::Pairing(args)) => {
                execute(&profile(name, home), &ProcessEnvSnapshot::default(), args)
            }
            other => panic!("expected the pairing command, got {other:?}"),
        }
    }

    fn hermes(home: &Path, words: &[&str]) -> Report {
        hermes_as("default", home, words)
    }

    fn issue(home: &Path, platform: &str, user: &str) -> String {
        match store::issue(home, platform, user, now()).expect("issue") {
            Offer::Code(code) => code,
            other => panic!("expected a code, got {other:?}"),
        }
    }

    /// Every salt and hash in a pending store file.
    fn secrets_of(home: &Path, platform: &str) -> Vec<String> {
        let path = home.join(format!("platforms/pairing/{platform}-pending.json"));
        let text = std::fs::read_to_string(path).expect("pending file");
        let map: serde_json::Value = serde_json::from_str(&text).expect("pending json");
        map.as_object()
            .expect("object")
            .values()
            .flat_map(|entry| [&entry["salt"], &entry["hash"]])
            .map(|secret| secret.as_str().expect("text").to_owned())
            .collect()
    }

    fn assert_hides(report: &Report, secrets: &[String]) {
        let shown = format!("{}{}", report.out, report.err).to_lowercase();
        for secret in secrets {
            assert!(
                !shown.contains(&secret.to_lowercase()),
                "a pairing secret was printed: {report:?}"
            );
        }
    }

    #[test]
    fn cli_pairing_roundtrip() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();

        // An empty home lists nothing and stays empty; list is the default.
        for words in [&["pairing"][..], &["pairing", "list"]] {
            let empty = hermes(home, words);
            assert_eq!(empty.code, 0, "{empty:?}");
            assert_eq!(empty.err, "");
            assert!(empty.out.contains("No pending pairing requests."));
            assert!(empty.out.contains("No approved users."));
        }
        assert_eq!(std::fs::read_dir(home).expect("home").count(), 0);

        let code = issue(home, P, "user-9");
        let mut secrets = secrets_of(home, P);
        secrets.push(code.clone());
        let request_id = store::pending(home).expect("rows")[0]["request_id"]
            .as_str()
            .expect("request id")
            .to_owned();

        let listed = hermes(home, &["pairing", "list"]);
        assert_eq!(listed.code, 0);
        for shown in [request_id.as_str(), "user-9", "telegram", "0m ago"] {
            assert!(listed.out.contains(shown), "{shown}: {listed:?}");
        }
        assert!(listed.out.contains("No approved users."));
        assert_hides(&listed, &secrets);

        let approved = hermes(home, &["pairing", "approve", " TeleGram ", &request_id]);
        assert_eq!(approved.code, 0, "{approved:?}");
        assert!(approved.out.contains("user-9"));
        assert!(
            approved
                .out
                .contains("They'll be recognized automatically on their next message.")
        );
        assert_hides(&approved, &secrets);
        assert!(store::allowed(home, P, "user-9").expect("allowed"));

        let listed = hermes(home, &["pairing", "list"]);
        assert!(listed.out.contains("No pending pairing requests."));
        assert!(listed.out.contains("user-9"));
        assert!(!listed.out.contains("No approved users."));

        let revoked = hermes(home, &["pairing", "revoke", P, "user-9"]);
        assert_eq!(revoked.code, 0, "{revoked:?}");
        assert!(!revoked.out.contains("may still"), "{revoked:?}");
        assert!(!store::allowed(home, P, "user-9").expect("denied"));
        // Nothing left to revoke is an unknown request.
        assert_eq!(hermes(home, &["pairing", "revoke", P, "user-9"]).code, 1);

        // A relayed code works in any case and with spaces in it.
        let code = issue(home, "discord", "user-10");
        let relayed = format!(" {} {} ", code[..4].to_lowercase(), &code[4..]);
        let approved = hermes(home, &["pairing", "approve", "discord", &relayed]);
        assert_eq!(approved.code, 0, "{approved:?}");
        assert!(store::allowed(home, "discord", "user-10").expect("allowed"));

        issue(home, "slack", "user-11");
        let cleared = hermes(home, &["pairing", "clear-pending"]);
        assert_eq!(cleared.code, 0);
        assert!(cleared.out.contains("Cleared 1 pending"), "{cleared:?}");
        assert!(store::pending(home).expect("rows").is_empty());
        let cleared = hermes(home, &["pairing", "clear-pending"]);
        assert_eq!(cleared.code, 0);
        assert!(cleared.out.contains("No pending requests to clear."));
        // Approved users survive clearing the pending ones.
        assert!(store::allowed(home, "discord", "user-10").expect("allowed"));
    }

    #[test]
    fn cli_pairing_wrong_profile() {
        struct Env(PathBuf);
        impl hermes_home::EnvSource for Env {
            fn var(&self, key: &str) -> Option<String> {
                (key == "HERMES_HOME").then(|| self.0.to_string_lossy().into_owned())
            }
            fn home_dir(&self) -> Option<PathBuf> {
                Some(self.0.clone())
            }
        }
        let dir = tempfile::tempdir().expect("tempdir");
        let resolver = hermes_home::HomeResolver::new(Env(dir.path().to_path_buf()));
        let home_for = |words: &[&str]| {
            let name = crate::extract_profile(&argv(words)).unwrap_or_else(|| "default".to_owned());
            crate::effective_profile_paths(&resolver, &name)
                .expect("paths")
                .profile_home
        };
        let home = home_for(&["pairing", "list"]);
        let other = home_for(&["-p", "coder", "pairing", "list"]);
        assert_ne!(home, other);
        std::fs::create_dir_all(&other).expect("empty profile");

        let code = issue(&home, P, "user-9");
        let refused = hermes_as(
            "coder",
            &other,
            &["-p", "coder", "pairing", "approve", P, &code],
        );
        assert_eq!(refused.code, 1, "{refused:?}");
        assert!(refused.err.contains("not found or expired"), "{refused:?}");
        assert!(
            refused.err.contains("hermes-agent -p coder pairing list"),
            "the hint names the profile that was searched: {refused:?}"
        );
        assert_hides(&refused, std::slice::from_ref(&code));
        assert_eq!(
            std::fs::read_dir(&other).expect("other").count(),
            0,
            "a refused approval leaves the empty home empty"
        );

        // The request is still good where it was issued.
        assert_eq!(hermes(&home, &["pairing", "approve", P, &code]).code, 0);
        assert!(store::allowed(&home, P, "user-9").expect("allowed"));
        assert!(!store::allowed(&other, P, "user-9").expect("not here"));
    }

    #[test]
    fn cli_pairing_invalid() {
        // Nothing that starts with `pairing` is refused as unknown, and
        // nothing incomplete parses into a prompt: it is usage, exit 2.
        for words in [
            &["pairing", "approve"][..],
            &["pairing", "approve", "telegram"],
            &["pairing", "approve", "ABCD2345"],
            &["pairing", "revoke"],
            &["pairing", "revoke", "telegram"],
            &["pairing", "ABCD2345"],
            &["pairing", "approve", "telegram", "ABCD", "2345"],
            &["pairing", "approve", "telegram", "--code=ABCD2345"],
            &["pairing", "--", "approve", "telegram", "ABCD2345"],
            &["pairing", "list", "ABCD2345"],
        ] {
            let raw = argv(words);
            assert_eq!(crate::prescan_unknown_command(&raw), None, "{words:?}");
            assert_eq!(crate::prescan_unknown_subverb(&raw), None, "{words:?}");
            let full = std::iter::once("hermes-agent".to_owned()).chain(raw.clone());
            let error = Cli::try_parse_from(full).expect_err("usage error");
            assert_eq!(error.exit_code(), 2, "{words:?}");
            let head = crate::scan_arg_roles(&raw).head;
            let text = usage_error(head.as_deref(), &error).expect("pairing owns its usage error");
            assert!(text.contains("hermes-agent pairing approve"), "{text}");
            for code in ["ABCD", "2345"] {
                assert!(!text.contains(code), "{words:?} echoed: {text}");
            }
        }
        // Help stays clap's, and so do the other commands' errors.
        let help = Cli::try_parse_from(["hermes-agent", "pairing", "--help"]).expect_err("help");
        assert_eq!(usage_error(Some("pairing"), &help), None);
        let other = Cli::try_parse_from(["hermes-agent", "kanban", "--bogus"]).expect_err("flag");
        assert_eq!(usage_error(Some("kanban"), &other), None);
        // clap knows `pairing` only as written; any other case would be
        // a prompt, and the code in it would reach the model.
        assert!(
            crate::prescan_unknown_command(&argv(&["Pairing", "approve", P, "ABCD2345"])).is_some()
        );
        assert!(!crate::UNIMPLEMENTED_TOP_LEVEL_COMMANDS.contains(&"pairing"));
        assert!(crate::UNIMPLEMENTED_TOP_LEVEL_COMMANDS.contains(&"webhook"));
        assert_eq!(
            crate::raw_global_refusal(&argv(&["--tui", "pairing", "list"]), "pairing")
                .map(|(code, _)| code),
            Some(2)
        );

        // Well-formed but wrong: exit 1, and no path from a bad platform.
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().join("home");
        std::fs::create_dir(&home).expect("home");
        for words in [
            &["pairing", "approve", "ABCD2345", "telegram"][..],
            &["pairing", "approve", "../../x", "ABCD2345"],
            &["pairing", "approve", "", "ABCD2345"],
            &["pairing", "approve", "telegram", ""],
            &["pairing", "approve", "telegram", "ABCD2345"],
            &["pairing", "approve", "telegram", "abcd234567abcdef"],
            &["pairing", "revoke", "../../x", "ABCD2345"],
            &["pairing", "revoke", "telegram", ""],
            &["pairing", "revoke", "telegram", "ABCD2345"],
        ] {
            let refused = hermes(&home, words);
            assert_eq!(refused.code, 1, "{words:?}: {refused:?}");
            assert_eq!(refused.out, "", "{words:?}");
            assert!(!refused.err.is_empty(), "{words:?}");
            assert_hides(&refused, &argv(&["ABCD2345", "abcd234567abcdef", "../x"]));
        }
        assert_eq!(std::fs::read_dir(&home).expect("home").count(), 0);
        assert_eq!(std::fs::read_dir(dir.path()).expect("dir").count(), 1);
    }

    #[test]
    fn cli_pairing_lockout_and_expiry() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        // An expired code is refused like an unknown one.
        let old = now() - store::CODE_TTL_SECONDS - 5;
        let Offer::Code(expired) = store::issue(home, P, "late", old).expect("issue") else {
            panic!("code");
        };
        let refused = hermes(home, &["pairing", "approve", P, &expired]);
        assert_eq!(refused.code, 1);
        assert!(!store::allowed(home, P, "late").expect("denied"));

        let code = issue(home, "discord", "user-9");
        for _ in 0..store::MAX_FAILED_ATTEMPTS {
            assert_eq!(
                hermes(home, &["pairing", "approve", "discord", "ZZZZZZZZ"]).code,
                1
            );
        }
        let locked = hermes(home, &["pairing", "approve", "discord", &code]);
        assert_eq!(locked.code, 1);
        assert!(locked.err.contains("locked out"), "{locked:?}");
        assert_hides(&locked, std::slice::from_ref(&code));
        assert!(!store::allowed(home, "discord", "user-9").expect("denied"));
    }

    #[test]
    fn cli_pairing_revoke_reports_configured_access() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let dotenv = "TELEGRAM_ALLOWED_USERS=user-9\nOTHER_TOKEN=private-value\n";
        std::fs::write(home.join(".env"), dotenv).expect("env fixture");
        let code = issue(home, P, "user-9");
        assert_eq!(hermes(home, &["pairing", "approve", P, &code]).code, 0);

        let revoked = hermes(home, &["pairing", "revoke", P, "user-9"]);
        assert_eq!(revoked.code, 0);
        assert!(revoked.out.contains("may still"), "{revoked:?}");
        assert!(revoked.out.contains("TELEGRAM_ALLOWED_USERS"));
        assert!(!format!("{revoked:?}").contains("private-value"));
        assert!(!store::allowed(home, P, "user-9").expect("grant removed"));
        assert_eq!(
            std::fs::read_to_string(home.join(".env")).expect("env"),
            dotenv,
            "revoke never rewrites the environment file"
        );

        // Not in the approved list, yet configured: say both, exit 1.
        let again = hermes(home, &["pairing", "revoke", P, "user-9"]);
        assert_eq!(again.code, 1);
        assert!(again.err.contains("approved list"), "{again:?}");
        assert!(again.err.contains("TELEGRAM_ALLOWED_USERS"), "{again:?}");

        // Settings that cannot be read are never reported as no access.
        let code = issue(home, "discord", "user-9");
        assert_eq!(
            hermes(home, &["pairing", "approve", "discord", &code]).code,
            0
        );
        std::fs::write(home.join("config.yaml"), "a: [unclosed\n").expect("bad config");
        let revoked = hermes(home, &["pairing", "revoke", "discord", "user-9"]);
        assert_eq!(revoked.code, 0);
        assert!(revoked.err.contains("could not be read"), "{revoked:?}");
    }

    #[test]
    fn cli_pairing_list_is_honest_about_bad_entries() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path();
        let pairing = home.join("platforms/pairing");
        std::fs::create_dir_all(&pairing).expect("pairing dir");
        // A display name is the stranger's own text: no terminal codes,
        // no direction overrides, no second line.
        let approved = serde_json::json!({
            "user-1": { "user_name": "Eve\u{1b}[2J\n\u{202e}x", "approved_at": 1.0 }
        });
        std::fs::write(pairing.join("telegram-approved.json"), approved.to_string())
            .expect("approved");
        let listed = hermes(home, &["pairing"]);
        assert_eq!(listed.code, 0);
        assert!(listed.out.contains("user-1"));
        assert!(
            !listed.out.contains(['\u{1b}', '\u{202e}']),
            "{:?}",
            listed.out
        );

        std::fs::write(pairing.join("telegram-pending.json"), "{oops").expect("garbage");
        let listed = hermes(home, &["pairing"]);
        assert_eq!(listed.code, 1, "{listed:?}");
        assert!(listed.err.contains("telegram"), "{listed:?}");
        assert!(
            !listed.out.contains("No pending pairing requests."),
            "{listed:?}"
        );
        assert!(listed.out.contains("user-1"));

        // Clearing refuses rather than destroying what it cannot read.
        let cleared = hermes(home, &["pairing", "clear-pending"]);
        assert_eq!(cleared.code, 1);
        assert_eq!(
            std::fs::read(pairing.join("telegram-pending.json")).expect("bytes"),
            b"{oops"
        );
    }
}
