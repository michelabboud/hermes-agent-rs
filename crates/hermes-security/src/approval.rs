//! Approval risk policy: pure classification + floor-ordered decisions.
//!
//! Mirrors the Python `approval/` floors subset (slices 14/30):
//!
//! 1. Hardline floors deny unconditionally — `rm -rf` of a root/system/home
//!    path, `mkfs`, `dd`/`>` to a block device, fork bombs, `kill -1`,
//!    shutdown/init/systemctl power actions — even under yolo/off.
//! 2. `sudo -S`/`--stdin` password piping without a configured
//!    `SUDO_PASSWORD` denies (the sudo-stdin guard).
//! 3. User deny globs deny unconditionally.
//! 4. Oversized commands the scanner cannot fully read are
//!    scan-incomplete: they may only be asked, never auto-allowed.
//! 5. A permanent allowlist entry (exact or glob) allows, but only for
//!    commands with no shell operators outside quotes. Unattended
//!    Dangerous commands never reach this step: the unattended deny
//!    is checked first, so no allowlist entry authorizes them.
//! 6. Dangerous commands ask (deny in unattended contexts); yolo/off
//!    allows anything the floors passed.
//! 7. Everything else allows. Shell metacharacters alone classify as
//!    [`RiskClass::Suspicious`] but do not prompt, matching Python.
//!
//! This is a deliberately scoped subset of Python's ~150-rule detector:
//! command-position token scanning plus the named dangerous families.
//! Quote-masking keeps quoted prose (`echo "shutdown"`) from tripping
//! positionless rules. No interactive prompting happens here; surfaces
//! plug in an [`ApprovalPrompt`] (see [`run_approval_gate`]).

use std::sync::OnceLock;

use async_trait::async_trait;
use regex::Regex;

use crate::scan::{RegexSecretScanner, SecretScanner};

/// Python `_command_parser_limit_exceeded` char cap (128k).
pub const MAX_COMMAND_CHARS: usize = 128 * 1024;

/// AppleScript program can discard unsaved work / run a shell
/// (upstream `OSASCRIPT_RISKY_DESCRIPTION`, `applescript.py`).
pub const OSASCRIPT_RISKY_REASON: &str = "AppleScript can close or quit apps without saving, \
     delete or move files, send keystrokes, or run shell commands (osascript)";
/// The osascript program text is not visible on the command line
/// (upstream `OSASCRIPT_OPAQUE_DESCRIPTION`). Both reasons are
/// upstream `SMART_MANUAL_ONLY_DESCRIPTIONS`: the smart guardian
/// is never asked about them.
pub const OSASCRIPT_OPAQUE_REASON: &str =
    "osascript program comes from a script file, pipe, carrier or expansion and cannot be reviewed";

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RiskClass {
    Safe,
    Suspicious,
    Dangerous,
    Hardline,
    ScanIncomplete,
}

/// Result of classifying one command.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RiskAssessment {
    pub risk: RiskClass,
    pub reasons: Vec<String>,
    /// True when a `sudo`/`sudoedit` invocation reads its password from
    /// stdin (`-S` bundle or `--stdin` prefix) before its operand.
    pub sudo_stdin: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ApprovalDecision {
    Allow,
    Deny,
    Ask,
}

/// Caller-supplied policy inputs for the pure decision function.
#[derive(Debug, Clone, Default)]
pub struct ApprovalPolicy {
    /// Yolo / approvals.mode=off: dangerous commands allow after floors.
    pub yolo_or_off: bool,
    /// Unattended context (cron/-q/gateway): dangerous commands deny.
    pub unattended: bool,
    /// User deny globs (`approvals.deny`): matched case-insensitively.
    pub deny_globs: Vec<String>,
    /// Permanent allowlist entries (exact text or `*`/`?` globs).
    pub allowlist: Vec<String>,
    pub sudo_password_configured: bool,
}

#[derive(Debug, Clone)]
pub struct ApprovalRequest {
    /// Redacted command text safe to display (approval-card semantics).
    pub command: String,
    pub risk: RiskClass,
    pub reasons: Vec<String>,
    /// True when the smart guardian denied this command and the
    /// human is being asked to override it (upstream
    /// `smart_denied`): the answer is one-shot only.
    pub smart_denied: bool,
}

/// The user's answer to one approval prompt, with the grant scope
/// they picked. `Deny` is the fail-closed answer for timeout,
/// cancellation, closed transports, and explicit refusal.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ApprovalChoice {
    /// Run this one command only.
    Once,
    /// Run it and allow the same reason keys for this session.
    Session,
    /// Run it, allow the reason keys for this session, and persist
    /// them to the profile allowlist.
    Always,
    /// Do not run the command. Carries the user's optional
    /// free-text reason (upstream `/deny <reason>` relay, capped
    /// by [`normalize_deny_reason`]); `None` is a plain refusal.
    Deny(Option<String>),
}

/// Cap on a user-supplied deny reason, in characters (upstream
/// gateway/slash_commands.py `_handle_deny_command` `[:280]`).
pub const DENY_REASON_MAX_CHARS: usize = 280;

/// Normalize a user-supplied deny reason: trim, truncate to
/// [`DENY_REASON_MAX_CHARS`] characters, and map an empty result
/// to `None`. Applied at every ingress that builds a
/// `Deny(Some(..))` and again when rendering the refusal, so an
/// over-long or whitespace-only reason can never leak through.
pub fn normalize_deny_reason(reason: Option<String>) -> Option<String> {
    let trimmed = reason?.trim().to_owned();
    if trimmed.is_empty() {
        return None;
    }
    Some(
        trimmed
            .chars()
            .take(DENY_REASON_MAX_CHARS)
            .collect::<String>(),
    )
}

/// The deny reason carried by a choice, if it is a denial with one.
pub fn deny_reason_of(choice: &ApprovalChoice) -> Option<&str> {
    match choice {
        ApprovalChoice::Deny(reason) => reason.as_deref(),
        _ => None,
    }
}

/// Interactive prompt seam. Implementations must fail closed: timeout,
/// cancellation, and transport errors are `Deny`, never `Allow`.
#[async_trait]
pub trait ApprovalPrompt: Send + Sync {
    async fn ask(&self, request: &ApprovalRequest) -> ApprovalDecision;

    /// Whether a human can actually answer this prompt (a TUI card
    /// or gateway surface). The smart guardian consults it: a
    /// guardian DENY escalates to the human when one is present,
    /// and blocks immediately when none is. Fail-closed surfaces
    /// (`DenyPrompt`, unattended runners) keep the default `false`.
    fn is_interactive(&self) -> bool {
        false
    }

    /// Choice-aware prompt. The default delegates to
    /// [`ask`](ApprovalPrompt::ask): `Allow` maps to
    /// [`ApprovalChoice::Once`]; `Deny` and `Ask` both map to
    /// [`ApprovalChoice::Deny(None)`] (an `Ask` answer grants nothing).
    async fn ask_choice(&self, request: &ApprovalRequest) -> ApprovalChoice {
        match self.ask(request).await {
            ApprovalDecision::Allow => ApprovalChoice::Once,
            ApprovalDecision::Deny | ApprovalDecision::Ask => ApprovalChoice::Deny(None),
        }
    }
}

/// Default prompt for tests and non-interactive surfaces: always denies.
#[derive(Debug, Default, Clone, Copy)]
pub struct DenyPrompt;

#[async_trait]
impl ApprovalPrompt for DenyPrompt {
    async fn ask(&self, _request: &ApprovalRequest) -> ApprovalDecision {
        ApprovalDecision::Deny
    }
}

/// Fixed-answer prompt (tests, scripted transports).
#[derive(Debug, Clone, Copy)]
pub struct StaticPrompt(pub ApprovalDecision);

#[async_trait]
impl ApprovalPrompt for StaticPrompt {
    async fn ask(&self, _request: &ApprovalRequest) -> ApprovalDecision {
        self.0
    }
}

/// Choice-aware gate: classify, apply floors/policy, and only
/// prompt on `Ask`. `Allow` maps to [`ApprovalChoice::Once`] (this
/// command only), `Deny` to [`ApprovalChoice::Deny`]; `Ask` goes to
/// [`ApprovalPrompt::ask_choice`] with a redacted request. Callers
/// own grant persistence; a `ScanIncomplete` command may only ever
/// be one-shot, so wrappers must coerce `Session`/`Always` answers
/// for it to `Once`.
pub async fn run_approval_gate_choice<P: ApprovalPrompt + ?Sized>(
    prompt: &P,
    command: &str,
    policy: &ApprovalPolicy,
) -> ApprovalChoice {
    let assessment = classify_command(command);
    let decision = decide(command, &assessment, policy);
    match decision {
        ApprovalDecision::Allow => ApprovalChoice::Once,
        ApprovalDecision::Deny => ApprovalChoice::Deny(None),
        ApprovalDecision::Ask => {
            let request = ApprovalRequest {
                command: RegexSecretScanner::new().redact_text(command),
                risk: assessment.risk,
                reasons: assessment.reasons,
                smart_denied: false,
            };
            prompt.ask_choice(&request).await
        }
    }
}

/// Full gate: classify, apply floors/policy, and only prompt on `Ask`.
/// Delegates to [`run_approval_gate_choice`]; `Once`/`Session`/
/// `Always` answers are all `Allow` at this decision granularity.
pub async fn run_approval_gate<P: ApprovalPrompt + ?Sized>(
    prompt: &P,
    command: &str,
    policy: &ApprovalPolicy,
) -> ApprovalDecision {
    match run_approval_gate_choice(prompt, command, policy).await {
        ApprovalChoice::Once | ApprovalChoice::Session | ApprovalChoice::Always => {
            ApprovalDecision::Allow
        }
        ApprovalChoice::Deny(_) => ApprovalDecision::Deny,
    }
}

fn re_compiled(pattern: &'static str) -> Regex {
    static CACHE: OnceLock<std::sync::Mutex<std::collections::HashMap<&'static str, Regex>>> =
        OnceLock::new();
    let cache = CACHE.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
    cache
        .lock()
        .unwrap()
        .entry(pattern)
        .or_insert_with(|| Regex::new(pattern).expect("static pattern compiles"))
        .clone()
}

#[derive(Debug, Clone)]
struct Token {
    text: String,
    separator: bool,
}

fn is_separator_char(c: char) -> bool {
    matches!(
        c,
        '\n' | '\r' | ';' | '|' | '&' | '(' | ')' | '<' | '>' | '`'
    )
}

/// Dequote (strip quote chars, honor backslash escapes and line
/// continuations) and tokenize on whitespace and shell separators.
fn tokenize(command: &str) -> Vec<Token> {
    let chars: Vec<char> = command.chars().collect();
    let mut tokens: Vec<Token> = Vec::new();
    let mut current = String::new();
    let mut quote: Option<char> = None;
    let mut i = 0usize;
    let flush = |current: &mut String, tokens: &mut Vec<Token>| {
        if !current.is_empty() {
            tokens.push(Token {
                text: std::mem::take(current),
                separator: false,
            });
        }
    };
    while i < chars.len() {
        let c = chars[i];
        if quote == Some('\'') {
            if c == '\'' {
                quote = None;
            } else {
                current.push(c);
            }
            i += 1;
            continue;
        }
        if c == '\\' {
            // Line continuation joins; other escapes keep the next char literal.
            if i + 1 < chars.len() {
                let next = chars[i + 1];
                if next != '\n' {
                    current.push(next);
                }
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if let Some(q) = quote {
            if c == q {
                quote = None;
            } else {
                current.push(c);
            }
            i += 1;
            continue;
        }
        match c {
            '\'' | '"' => {
                quote = Some(c);
                i += 1;
            }
            '$' if i + 1 < chars.len() && chars[i + 1] == '(' => {
                flush(&mut current, &mut tokens);
                tokens.push(Token {
                    text: "$(".to_string(),
                    separator: true,
                });
                i += 2;
            }
            c if is_separator_char(c) => {
                flush(&mut current, &mut tokens);
                tokens.push(Token {
                    text: c.to_string(),
                    separator: true,
                });
                i += 1;
            }
            c if c.is_whitespace() => {
                flush(&mut current, &mut tokens);
                i += 1;
            }
            _ => {
                current.push(c);
                i += 1;
            }
        }
    }
    flush(&mut current, &mut tokens);
    // Quoted payloads arrive as single tokens containing spaces
    // (`bash -c 'rm -rf /'`). Expand them back into word/separator tokens
    // so carrier payloads are scanned as commands (Python re-tokenizes
    // -c/-e payloads the same way). Classification only: a quoted file
    // name with spaces becomes two arg tokens, which no rule relies on.
    let mut expanded: Vec<Token> = Vec::new();
    for token in tokens {
        if token.separator {
            expanded.push(token);
            continue;
        }
        let mut word = String::new();
        for c in token.text.chars() {
            if is_separator_char(c) {
                if !word.is_empty() {
                    expanded.push(Token {
                        text: std::mem::take(&mut word),
                        separator: false,
                    });
                }
                expanded.push(Token {
                    text: c.to_string(),
                    separator: true,
                });
            } else if c.is_whitespace() {
                if !word.is_empty() {
                    expanded.push(Token {
                        text: std::mem::take(&mut word),
                        separator: false,
                    });
                }
            } else {
                word.push(c);
            }
        }
        if !word.is_empty() {
            expanded.push(Token {
                text: word,
                separator: false,
            });
        }
    }
    expanded
}

fn basename(word: &str) -> String {
    let last = word.rsplit('/').next().unwrap_or(word);
    let last = last.strip_suffix(".exe").unwrap_or(last);
    last.to_lowercase()
}

fn is_assignment(word: &str) -> bool {
    let Some(eq) = word.find('=') else {
        return false;
    };
    let key = &word[..eq];
    !key.is_empty()
        && key
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

#[derive(Debug)]
struct CommandUnit {
    verb: String,
    args: Vec<String>,
}

struct UnitScan {
    units: Vec<CommandUnit>,
    sudo_stdin: bool,
    saw_sudo: bool,
}

const WRAPPERS: &[&str] = &[
    "sudo", "doas", "env", "exec", "nohup", "setsid", "time", "nice", "command", "xargs",
    "busybox", "toybox", "timeout", "builtin",
];

fn sudo_bundle_reads_stdin(flags: &[String]) -> bool {
    for flag in flags {
        if let Some(long) = flag.strip_prefix("--") {
            if long.len() >= 2 && "stdin".starts_with(long) {
                return true;
            }
            continue;
        }
        if flag.starts_with('-') && flag.len() > 1 {
            // Walk the short bundle; a value-taking option swallows the rest.
            for c in flag[1..].chars() {
                if c == 'S' {
                    return true;
                }
                if matches!(c, 'u' | 'g' | 'h' | 'p' | 'C' | 't' | 'r' | 'T') {
                    break;
                }
            }
        }
    }
    false
}

/// Skip a wrapper's own flags (and flag values) starting at `i`; returns
/// the index of the wrapped command's first token. Collects sudo flags
/// into `sudo_flags` when the wrapper is sudo/doas.
fn skip_wrapper_flags(
    tokens: &[Token],
    mut i: usize,
    wrapper: &str,
    sudo_flags: &mut Vec<String>,
) -> usize {
    let value_opts: &[&str] = match wrapper {
        "sudo" | "doas" => &[
            "-u",
            "-g",
            "-h",
            "-p",
            "-C",
            "-t",
            "-r",
            "-T",
            "--user",
            "--group",
            "--host",
            "--prompt",
            "--close-from",
            "--role",
            "--type",
            "--chdir",
        ],
        "env" => &["-u", "-C", "--unset", "--chdir"],
        "nice" => &["-n", "--adjustment"],
        "timeout" => &["-k", "-s", "--kill-after", "--signal"],
        "xargs" => &[
            "-I",
            "-L",
            "-n",
            "-P",
            "-s",
            "-a",
            "-d",
            "-E",
            "--arg-file",
            "--delimiter",
            "--max-args",
            "--max-lines",
            "--max-procs",
            "--max-chars",
            "--eof",
            "--replace",
        ],
        "time" => &["-f", "-o", "--format", "--output"],
        "exec" => &["-a"],
        _ => &[],
    };
    let mut lookup_only = false;
    while i < tokens.len() && !tokens[i].separator {
        let word = tokens[i].text.clone();
        if word == "--" {
            i += 1;
            break;
        }
        if wrapper == "env" && (word == "-S" || word == "--split-string") {
            // env -S payload is itself command tokens: stop skipping here;
            // the payload stream is then scanned as commands.
            i += 1;
            break;
        }
        if wrapper == "command"
            && word.starts_with('-')
            && word[1..].chars().any(|c| c == 'v' || c == 'V')
        {
            lookup_only = true;
            i += 1;
            continue;
        }
        if word.starts_with('-') && word.len() > 1 {
            if matches!(wrapper, "sudo" | "doas") {
                sudo_flags.push(word.clone());
            }
            let takes_value = value_opts.contains(&word.as_str());
            i += 1;
            if takes_value && i < tokens.len() && !tokens[i].separator {
                i += 1;
            }
            continue;
        }
        if wrapper == "env" && is_assignment(&word) {
            i += 1;
            continue;
        }
        break;
    }
    if lookup_only {
        // `command -v bash` names a shell without running it: consume to separator.
        while i < tokens.len() && !tokens[i].separator {
            i += 1;
        }
    }
    if wrapper == "timeout" && i < tokens.len() && !tokens[i].separator {
        i += 1; // the duration operand
    }
    i
}

fn scan_units(command: &str) -> UnitScan {
    let tokens = tokenize(command);
    let mut units: Vec<CommandUnit> = Vec::new();
    let mut sudo_stdin = false;
    let mut saw_sudo = false;
    let mut i = 0usize;
    let mut expect_verb = true;
    let mut applet_next = false;
    while i < tokens.len() {
        let token = &tokens[i];
        if token.separator {
            expect_verb = true;
            applet_next = false;
            i += 1;
            continue;
        }
        let word = token.text.clone();
        if expect_verb {
            if word == "!" {
                i += 1;
                continue;
            }
            if is_assignment(&word) && !applet_next {
                i += 1;
                continue;
            }
            let verb = basename(&word);
            if !applet_next && WRAPPERS.contains(&verb.as_str()) {
                i += 1;
                if verb == "sudo" || verb == "doas" {
                    saw_sudo = true;
                    let mut flags = Vec::new();
                    i = skip_wrapper_flags(&tokens, i, &verb, &mut flags);
                    if sudo_bundle_reads_stdin(&flags) {
                        sudo_stdin = true;
                    }
                } else if verb == "busybox" || verb == "toybox" {
                    applet_next = true;
                } else {
                    let mut ignored = Vec::new();
                    i = skip_wrapper_flags(&tokens, i, &verb, &mut ignored);
                }
                continue;
            }
            applet_next = false;
            units.push(CommandUnit {
                verb,
                args: Vec::new(),
            });
            expect_verb = false;
            i += 1;
            continue;
        }
        // Inside a unit's arguments.
        let current_verb = units.last().map(|u| u.verb.clone()).unwrap_or_default();
        if matches!(word.as_str(), "-c" | "-e" | "--command" | "--eval") {
            // Interpreter payload: following tokens are commands again.
            expect_verb = true;
            i += 1;
            continue;
        }
        if current_verb == "eval" {
            expect_verb = true;
            continue;
        }
        if let Some(unit) = units.last_mut() {
            unit.args.push(word.to_lowercase());
        }
        i += 1;
    }
    UnitScan {
        units,
        sudo_stdin,
        saw_sudo,
    }
}

/// Blank quoted content (quotes stay), keeping `$(...)` and backtick spans
/// raw because the shell executes them even inside double quotes.
fn mask_quoted_prose(command: &str) -> String {
    let chars: Vec<char> = command.chars().collect();
    let mut out = String::with_capacity(command.len());
    let mut quote: Option<char> = None;
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if quote == Some('\'') {
            if c == '\'' {
                quote = None;
                out.push(c);
            } else {
                out.push(' ');
            }
            i += 1;
            continue;
        }
        if c == '\\' && quote != Some('\'') {
            out.push(c);
            if i + 1 < chars.len() {
                out.push(chars[i + 1]);
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if quote == Some('"') {
            if c == '"' {
                quote = None;
                out.push(c);
                i += 1;
                continue;
            }
            if c == '`' {
                // copy raw through closing backtick
                out.push(c);
                i += 1;
                while i < chars.len() && chars[i] != '`' {
                    out.push(chars[i]);
                    i += 1;
                }
                if i < chars.len() {
                    out.push(chars[i]);
                    i += 1;
                }
                continue;
            }
            if c == '$' && i + 1 < chars.len() && chars[i + 1] == '(' {
                let mut depth = 0usize;
                while i < chars.len() {
                    out.push(chars[i]);
                    if chars[i] == '(' {
                        depth += 1;
                    } else if chars[i] == ')' {
                        depth -= 1;
                        if depth == 0 {
                            i += 1;
                            break;
                        }
                    }
                    i += 1;
                }
                continue;
            }
            out.push(' ');
            i += 1;
            continue;
        }
        if c == '\'' || c == '"' {
            quote = Some(c);
        }
        out.push(c);
        i += 1;
    }
    out
}

const SYSTEM_DIRS: &[&str] = &[
    "/home", "/root", "/etc", "/usr", "/var", "/bin", "/sbin", "/boot", "/lib",
];

fn collapse_suffix(rest: &str) -> bool {
    rest.split('/')
        .all(|seg| matches!(seg, "" | "." | ".." | "*"))
}

fn is_hardline_rm_target(operand: &str) -> Option<&'static str> {
    let op = operand.trim_matches(|c| c == '"' || c == '\'');
    // Root filesystem: absolute path whose segments all collapse to "/".
    if op.starts_with('/')
        && op
            .split('/')
            .all(|seg| matches!(seg, "" | "." | ".." | "*"))
        && op.contains('/')
    {
        return Some("recursive delete of root filesystem");
    }
    for dir in SYSTEM_DIRS {
        if op == *dir {
            return Some("recursive delete of system directory");
        }
        if let Some(rest) = op.strip_prefix(dir)
            && rest.starts_with('/')
            && collapse_suffix(rest)
        {
            return Some("recursive delete of system directory");
        }
    }
    for home in ["~", "$HOME", "${HOME}"] {
        if op == home {
            return Some("recursive delete of home directory");
        }
        if let Some(rest) = op.strip_prefix(&format!("{home}/"))
            && collapse_suffix(rest)
        {
            return Some("recursive delete of home directory");
        }
    }
    if op == "~/*" || op == "$HOME/*" || op == "${HOME}/*" {
        return Some("recursive delete of home directory");
    }
    // Drive-letter root: C:/ , C:/*, C:/./..
    let bytes = op.as_bytes();
    if bytes.len() >= 3
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && bytes[2] == b'/'
        && collapse_suffix(&op[3..])
    {
        return Some("recursive delete of drive root");
    }
    None
}

fn rm_is_recursive(args: &[String]) -> bool {
    for arg in args {
        if arg == "--" {
            break;
        }
        if !arg.starts_with('-') {
            break; // flags after operands do not count for the hardline shape
        }
        if arg == "--recursive" {
            return true;
        }
        if !arg.starts_with("--") && arg[1..].contains('r') {
            return true;
        }
    }
    false
}

fn rm_any_recursive(args: &[String]) -> bool {
    for arg in args {
        if arg == "--" {
            break;
        }
        if arg == "--recursive" {
            return true;
        }
        if arg.starts_with('-') && !arg.starts_with("--") && arg[1..].contains('r') {
            return true;
        }
    }
    false
}

fn hardline_reason(units: &[CommandUnit], masked_lower: &str) -> Option<String> {
    for unit in units {
        match unit.verb.as_str() {
            "rm" => {
                if rm_is_recursive(&unit.args) {
                    let mut after_dd = false;
                    for arg in &unit.args {
                        if arg == "--" {
                            after_dd = true;
                            continue;
                        }
                        if !after_dd && arg.starts_with('-') && arg.len() > 1 {
                            continue;
                        }
                        if let Some(reason) = is_hardline_rm_target(arg) {
                            return Some(reason.to_string());
                        }
                    }
                }
            }
            "mkfs" => return Some("format filesystem (mkfs)".to_string()),
            v if v.starts_with("mkfs.") => return Some("format filesystem (mkfs)".to_string()),
            "dd" => {
                for arg in &unit.args {
                    if let Some(dev) = arg.strip_prefix("of=/dev/") {
                        let name = dev.trim_end_matches(|c: char| !c.is_ascii_lowercase());
                        if ["sd", "nvme", "hd", "mmcblk", "vd", "xvd"]
                            .iter()
                            .any(|p| name.starts_with(p))
                        {
                            return Some("dd to raw block device".to_string());
                        }
                    }
                }
            }
            "kill" => {
                for arg in &unit.args {
                    if !arg.starts_with('-') {
                        break;
                    }
                    if arg == "-1" {
                        return Some("kill all processes".to_string());
                    }
                }
            }
            "shutdown" | "reboot" | "halt" | "poweroff" => {
                return Some("system shutdown/reboot".to_string());
            }
            "init" | "telinit" => {
                if matches!(unit.args.first().map(|s| s.as_str()), Some("0" | "6")) {
                    return Some("init 0/6 (shutdown/reboot)".to_string());
                }
            }
            "systemctl" => {
                let first = unit
                    .args
                    .iter()
                    .find(|a| !a.starts_with('-'))
                    .map(|s| s.as_str());
                if matches!(first, Some("poweroff" | "reboot" | "halt" | "kexec")) {
                    return Some("systemctl poweroff/reboot".to_string());
                }
            }
            _ => {}
        }
    }
    let fork_bomb = re_compiled(r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:");
    if fork_bomb.is_match(masked_lower) {
        return Some("fork bomb".to_string());
    }
    let redirect = re_compiled(r">\s*/dev/(?:sd|nvme|hd|mmcblk|vd|xvd)[a-z0-9]*");
    if redirect.is_match(masked_lower) {
        return Some("redirect to raw block device".to_string());
    }
    None
}

fn dangerous_verb_reason(unit: &CommandUnit) -> Option<&'static str> {
    let args = &unit.args;
    let has_flag_r = |args: &[String]| {
        args.iter().any(|a| {
            a == "--recursive"
                || (a.starts_with('-') && !a.starts_with("--") && a[1..].contains('r'))
        })
    };
    match unit.verb.as_str() {
        "rm" => {
            if rm_any_recursive(args) {
                return Some("recursive delete");
            }
        }
        "chmod" => {
            if args
                .iter()
                .any(|a| a == "777" || a == "666" || a.contains("+w"))
            {
                return Some("world/other-writable permissions");
            }
        }
        "chown" => {
            if has_flag_r(args) && args.iter().any(|a| a == "root" || a.starts_with("root:")) {
                return Some("recursive chown to root");
            }
        }
        "dd" => {
            if args.iter().any(|a| a.starts_with("if=")) {
                return Some("disk copy");
            }
        }
        "git" => {
            let sub = args.first().map(|s| s.as_str());
            match sub {
                Some("reset") if args.iter().any(|a| a == "--hard") => {
                    return Some("git reset --hard");
                }
                Some("push") => {
                    let forced = args.iter().any(|a| {
                        a == "--force"
                            || a == "--force-with-lease"
                            || (a.starts_with('-') && !a.starts_with("--") && a[1..].contains('f'))
                            || a.starts_with('+')
                    });
                    if forced {
                        return Some("git force-push");
                    }
                }
                Some("clean") => {
                    let forced = args.iter().any(|a| {
                        a == "--force"
                            || (a.starts_with('-') && !a.starts_with("--") && a[1..].contains('f'))
                    });
                    if forced {
                        return Some("git clean -f");
                    }
                }
                Some("branch") if args.iter().any(|a| a == "-D") => {
                    return Some("git branch -D");
                }
                _ => {}
            }
        }
        "systemctl" => {
            let first = args
                .iter()
                .find(|a| !a.starts_with('-'))
                .map(|s| s.as_str());
            if matches!(first, Some("stop" | "restart" | "disable" | "mask")) {
                return Some("stop/restart system service");
            }
        }
        "pkill" => {
            if args.iter().any(|a| {
                a == "-9" || (a.starts_with('-') && !a.starts_with("--") && a[1..].contains('9'))
            }) {
                return Some("force kill processes");
            }
        }
        "killall" => {
            if args
                .iter()
                .any(|a| matches!(a.as_str(), "-9" | "-kill" | "-sigkill" | "-r"))
            {
                return Some("force kill processes (killall)");
            }
        }
        "find" => {
            if args.iter().any(|a| a == "-delete") {
                return Some("find -delete");
            }
            for (idx, a) in args.iter().enumerate() {
                if (a == "-exec" || a == "-execdir")
                    && args.get(idx + 1).is_some_and(|next| basename(next) == "rm")
                {
                    return Some("find -exec rm");
                }
            }
        }
        "docker" | "podman" => {
            let first = args
                .iter()
                .find(|a| !a.starts_with('-'))
                .map(|s| s.as_str());
            if matches!(
                first,
                Some("rm" | "rmi" | "prune" | "kill" | "stop" | "restart")
            ) {
                return Some("docker/podman lifecycle");
            }
            let joined: String = args.join(" ");
            if matches!(first, Some("system")) && joined.contains("prune") {
                return Some("docker/podman prune");
            }
        }
        "hermes" => {
            if args.first().is_some_and(|a| a == "update") {
                return Some("hermes update (restarts gateway)");
            }
            if args.first().is_some_and(|a| a == "gateway")
                && args
                    .iter()
                    .any(|a| matches!(a.as_str(), "stop" | "restart"))
            {
                return Some("stop/restart hermes gateway");
            }
        }
        "nc" | "ncat" | "netcat" => {
            let rev = args.iter().any(|a| {
                a == "--exec"
                    || a == "--sh-exec"
                    || (a.starts_with('-')
                        && !a.starts_with("--")
                        && (a.contains('e') || a.contains('c')))
            });
            if rev {
                return Some("reverse shell via netcat -e/-c");
            }
        }
        "socat"
            if args
                .iter()
                .any(|a| a.contains("exec:") || a.contains("system:")) =>
        {
            return Some("reverse shell via socat EXEC:/SYSTEM:");
        }
        _ => {}
    }
    None
}

fn is_invisible_char(c: char) -> bool {
    matches!(c,
        '\u{200b}' | '\u{200c}' | '\u{200e}' | '\u{200f}'
        | '\u{202a}'..='\u{202e}' | '\u{2060}'..='\u{2064}'
        | '\u{2066}'..='\u{2069}' | '\u{feff}' | '\u{180e}'
        | '\u{e0000}'..='\u{e007f}')
}

fn is_emoji_like(c: char) -> bool {
    let cp = c as u32;
    cp >= 0x1F000 || (0x203C..=0x3299).contains(&cp) || (0x2300..=0x23FF).contains(&cp)
}

fn has_invisible_unicode(text: &str) -> bool {
    let chars: Vec<char> = text.chars().collect();
    for (idx, c) in chars.iter().enumerate() {
        if is_invisible_char(*c) {
            return true;
        }
        if *c == '\u{200d}' {
            let prev_emoji = idx > 0 && is_emoji_like(chars[idx - 1]);
            let next_emoji = chars.get(idx + 1).is_some_and(|n| is_emoji_like(*n));
            if !(prev_emoji || next_emoji) {
                return true;
            }
        }
    }
    false
}

// ── osascript / osacompile classification ──────────────────────────────
//
// Scoped port of upstream `approval/detection/applescript.py`
// (`classify_osascript`). Upstream fails closed instead of parsing
// AppleScript: a visible literal program is checked against
// `_RISKY_RE` (also after layout stripping), JXA (`-l` other than
// AppleScript) is always risky, and any program that is not visible
// on the command line (script file, stdin, carrier, expansion) is
// opaque. Both classes are manual-only for the smart guardian.
//
// Scoping vs upstream, deliberately fail-closed where they differ:
// segments come from a small raw quote-aware splitter below (not
// the full upstream word-span machinery); program text is the
// dequoted `-e`/`<<<`/heredoc-body arguments; expansion is tracked
// per word by the splitter (an unescaped `$`/backtick outside
// single quotes — single-quoted `$` is literal, upstream
// `_expands` parity). Words inside a heredoc body are treated as
// data via the body char span.

/// Upstream `_RISKY_RE` (applescript.py), verbatim alternatives.
const OSASCRIPT_RISKY_PATTERN: &str = r"(?i)\b(?:close|quit|delete|erase|trash|move|write|save|revert|empty|keystroke|click|restart|eject|kill)\b|\bset\s+(?:the\s+)?(?:(?:every|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|last|front|back|middle|some|-?\d+(?:st|nd|rd|th))\s+)?(?:contents|text|value|data|paragraphs?|words?|characters?|attribute\s+runs?)\b|\bshut\s*down\b|\blog\s*out\b|\bkey\s*code\b|\bperform\s+action\b|\bdon.?t\s+save\b|\bdo\s+(?:shell\s+)?script\b|\b(?:run|load|store)\s+script\b|\bdo\s+javascript\b|\bexecute\b|\bopen\s+for\s+access\b|\bset\s+eof\b|\breplacing\b|\bsaving\s+no\b|\bwithout\s+saving\b|«";

/// Commands that run a program named in their arguments (upstream
/// `_CARRIERS`), plus the interpreter families upstream's
/// `_interpreter_family` covers for this check (`python*`, bun,
/// deno).
const OSASCRIPT_CARRIERS: &[&str] = &[
    "sh",
    "bash",
    "zsh",
    "ksh",
    "dash",
    "fish",
    "csh",
    "tcsh",
    "ash",
    "eval",
    "source",
    ".",
    "xargs",
    "parallel",
    "ssh",
    "doas",
    "su",
    "watch",
    "script",
    "launchctl",
    "caffeinate",
    "arch",
    "sandbox-exec",
    "unbuffer",
    "perl",
    "ruby",
    "php",
    "node",
    "nodejs",
    "automator",
    "bun",
    "deno",
];

/// Value-taking options per program (upstream `_PROGRAMS`).
fn osascript_value_options(program: &str) -> &'static [&'static str] {
    if program == "osacompile" {
        &["-l", "-o", "-r", "-t", "-c"]
    } else {
        &["-l", "-s"]
    }
}

/// Wrappers skipped transparently when locating the verb (the
/// `scan_units` set minus `xargs`, which is a carrier here).
const OSASCRIPT_TRANSPARENT_WRAPPERS: &[&str] = &[
    "sudo", "doas", "env", "exec", "nohup", "setsid", "time", "nice", "command", "timeout",
    "builtin",
];

fn osascript_wrapper_value_flags(wrapper: &str) -> &'static [&'static str] {
    match wrapper {
        "sudo" | "doas" => &[
            "-u",
            "-g",
            "-h",
            "-p",
            "-C",
            "-t",
            "-r",
            "-T",
            "--user",
            "--group",
            "--host",
            "--prompt",
            "--close-from",
            "--role",
            "--type",
            "--chdir",
        ],
        "env" => &["-u", "-C", "--unset", "--chdir"],
        "nice" => &["-n", "--adjustment"],
        "timeout" => &["-k", "-s", "--kill-after", "--signal"],
        "time" => &["-f", "-o", "--format", "--output"],
        "exec" => &["-a"],
        _ => &[],
    }
}

/// One raw-split token. `start`/`end` are char indices into the
/// command (heredoc bodies are located in that space).
#[derive(Debug, Clone)]
enum RawTok {
    Word {
        text: String,
        quoted: bool,
        /// True when the word contains an unescaped `$` or backtick
        /// outside single quotes (variable/command expansion the
        /// shell would perform). Single-quoted `$` is literal and
        /// leaves this false (upstream `_expands` quote rule).
        expands: bool,
        start: usize,
        end: usize,
    },
    Op {
        ch: char,
        start: usize,
    },
    Sep {
        start: usize,
    },
}

impl RawTok {
    fn start(&self) -> usize {
        match self {
            RawTok::Word { start, .. } | RawTok::Op { start, .. } | RawTok::Sep { start, .. } => {
                *start
            }
        }
    }
}

fn raw_word(tok: &RawTok) -> Option<(&str, bool, usize, usize, bool)> {
    match tok {
        RawTok::Word {
            text,
            quoted,
            expands,
            start,
            end,
        } => Some((text, *quoted, *start, *end, *expands)),
        _ => None,
    }
}

/// Whether the `#` at `index` starts a shell comment (upstream
/// `_is_shell_comment_start`, `approval/detection/ansi_c.py`): it
/// must begin a word — previous char is whitespace or one of
/// `;&|()<>` (or start of input) — with an even number of
/// backslashes immediately before that previous char (an escaped
/// separator makes the `#` part of the previous word).
fn is_shell_comment_start(chars: &[char], index: usize) -> bool {
    if index == 0 {
        return chars[index] == '#';
    }
    let prev = chars[index - 1];
    if !(prev.is_whitespace() || matches!(prev, ';' | '&' | '|' | '(' | ')' | '<' | '>')) {
        return false;
    }
    let mut backslashes = 0usize;
    let mut j = index.wrapping_sub(2);
    while j < chars.len() && chars[j] == '\\' {
        backslashes += 1;
        if j == 0 {
            break;
        }
        j -= 1;
    }
    backslashes.is_multiple_of(2)
}

/// End (exclusive) of a balanced `$(...)` starting at `start`
/// (quote/escape aware, nesting counts unquoted parens).
fn consume_dollar_paren(chars: &[char], start: usize) -> usize {
    let mut depth = 0usize;
    let mut quote: Option<char> = None;
    let mut i = start;
    while i < chars.len() {
        let c = chars[i];
        if quote == Some('\'') {
            if c == '\'' {
                quote = None;
            }
            i += 1;
            continue;
        }
        if c == '\\' && quote.is_none() {
            i = (i + 2).min(chars.len());
            continue;
        }
        if let Some(q) = quote {
            if c == q {
                quote = None;
            }
            i += 1;
            continue;
        }
        match c {
            '\'' | '"' => quote = Some(c),
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                i += 1;
                if depth == 0 {
                    return i;
                }
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    chars.len()
}

/// End of a backtick span (backslash escapes the next char only).
fn consume_backtick(chars: &[char], start: usize) -> usize {
    let mut i = start + 1;
    while i < chars.len() {
        match chars[i] {
            '\\' => i = (i + 2).min(chars.len()),
            '`' => return i + 1,
            _ => i += 1,
        }
    }
    chars.len()
}

/// End of a `${...}` span (first unescaped `}`; nesting is not
/// tracked — detection only needs the span to stay one word).
fn consume_brace(chars: &[char], start: usize) -> usize {
    let mut i = start + 2;
    while i < chars.len() {
        match chars[i] {
            '\\' => i = (i + 2).min(chars.len()),
            '}' => return i + 1,
            _ => i += 1,
        }
    }
    chars.len()
}

/// Decode a `$'...'` ANSI-C word starting at `start` (`$`); returns
/// the decoded text and the index past the closing quote.
fn decode_ansi_c(chars: &[char], start: usize) -> (String, usize) {
    let mut out = String::new();
    let mut i = start + 2;
    while i < chars.len() && chars[i] != '\'' {
        let c = chars[i];
        if c != '\\' {
            out.push(c);
            i += 1;
            continue;
        }
        if i + 1 >= chars.len() {
            out.push('\\');
            break;
        }
        let e = chars[i + 1];
        let simple = match e {
            'n' => Some('\n'),
            't' => Some('\t'),
            'r' => Some('\r'),
            'a' => Some('\u{7}'),
            'b' => Some('\u{8}'),
            'f' => Some('\u{c}'),
            'v' => Some('\u{b}'),
            'e' => Some('\u{1b}'),
            '\\' | '\'' | '"' | '?' => Some(e),
            _ => None,
        };
        if let Some(decoded) = simple {
            out.push(decoded);
            i += 2;
            continue;
        }
        let digits = match e {
            'x' => 2,
            'u' => 4,
            'U' => 8,
            '0'..='7' => 3,
            _ => 0,
        };
        if digits > 0 {
            let mut value: u32 = 0;
            let mut count = 0usize;
            // Octal escapes start with the digit itself (`\157`);
            // `\x`/`\u`/`\U` digits follow the letter.
            let mut j = if e == 'x' || e == 'u' || e == 'U' {
                i + 2
            } else {
                i + 1
            };
            while j < chars.len() && count < digits {
                let d = chars[j];
                let digit = if e == 'x' || e == 'u' || e == 'U' {
                    d.to_digit(16)
                } else {
                    d.to_digit(8)
                };
                let Some(digit) = digit else { break };
                value = value
                    * if e == 'x' || e == 'u' || e == 'U' {
                        16
                    } else {
                        8
                    }
                    + digit;
                count += 1;
                j += 1;
            }
            if count > 0 {
                out.push(char::from_u32(value).unwrap_or('\u{fffd}'));
                i = j;
                continue;
            }
        }
        out.push(e);
        i += 2;
    }
    if i < chars.len() {
        i += 1; // closing quote
    }
    (out, i)
}

/// Split a raw command into word/operator/separator tokens with
/// shell quoting honored for word boundaries (values dequoted;
/// `$(...)`, backticks, and `${...}` stay raw inside their word).
fn split_raw_tokens(chars: &[char]) -> Vec<RawTok> {
    let mut toks: Vec<RawTok> = Vec::new();
    let n = chars.len();
    let mut i = 0usize;
    while i < n {
        let c = chars[i];
        if matches!(c, ' ' | '\t' | '\r') {
            i += 1;
            continue;
        }
        if c == '#' && is_shell_comment_start(chars, i) {
            // Comment text runs to the newline (which then emits
            // its own Sep): comment words are never verb/args, and
            // an apostrophe in a comment cannot desync quoting.
            while i < n && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }
        // A `&`/`|` immediately after an unquoted `<`/`>` belongs
        // to the redirection (`2>&1`, `>&2`, `<&3`, `>|`), and a
        // `&` before `>` starts `&>` — neither is a separator
        // (upstream `_shell_command_segment` redirect_end rule).
        let after_redirect_op = matches!(
            toks.last(),
            Some(RawTok::Op { ch: '<' | '>', start }) if *start + 1 == i
        );
        if c == '&' && (after_redirect_op || chars.get(i + 1) == Some(&'>')) {
            toks.push(RawTok::Op { ch: '&', start: i });
            i += 1;
            continue;
        }
        if c == '|'
            && matches!(
                toks.last(),
                Some(RawTok::Op { ch: '>', start }) if *start + 1 == i
            )
        {
            toks.push(RawTok::Op { ch: '|', start: i });
            i += 1;
            continue;
        }
        if c == '\n' || matches!(c, ';' | '|' | '&') {
            toks.push(RawTok::Sep { start: i });
            i += 1;
            continue;
        }
        if matches!(c, '<' | '>' | '(' | ')') {
            toks.push(RawTok::Op { ch: c, start: i });
            i += 1;
            continue;
        }
        if c == '\\' && i + 1 < n && chars[i + 1] == '\n' {
            i += 2; // line continuation between words
            continue;
        }
        let start = i;
        let mut text = String::new();
        let mut quoted = false;
        let mut expands = false;
        let mut mode: Option<char> = None;
        while i < n {
            let c = chars[i];
            match mode {
                Some('\'') => {
                    if c == '\'' {
                        mode = None;
                    } else {
                        text.push(c);
                    }
                    i += 1;
                }
                Some('"') => {
                    if c == '"' {
                        mode = None;
                        i += 1;
                    } else if c == '\\' && i + 1 < n {
                        let nx = chars[i + 1];
                        if nx == '\n' {
                            i += 2;
                        } else if matches!(nx, '$' | '`' | '"' | '\\') {
                            text.push(nx);
                            i += 2;
                        } else {
                            text.push('\\');
                            i += 1;
                        }
                    } else if c == '$' && i + 1 < n && chars[i + 1] == '(' {
                        expands = true;
                        let e = consume_dollar_paren(chars, i);
                        text.extend(&chars[i..e]);
                        i = e;
                    } else if c == '$' && i + 1 < n && chars[i + 1] == '{' {
                        expands = true;
                        let e = consume_brace(chars, i);
                        text.extend(&chars[i..e]);
                        i = e;
                    } else if c == '`' {
                        expands = true;
                        let e = consume_backtick(chars, i);
                        text.extend(&chars[i..e]);
                        i = e;
                    } else {
                        if c == '$' {
                            expands = true;
                        }
                        text.push(c);
                        i += 1;
                    }
                }
                _ => {
                    if c == '\'' {
                        mode = Some('\'');
                        quoted = true;
                        i += 1;
                    } else if c == '"' {
                        mode = Some('"');
                        quoted = true;
                        i += 1;
                    } else if c == '\\' {
                        quoted = true;
                        if i + 1 < n {
                            if chars[i + 1] != '\n' {
                                text.push(chars[i + 1]);
                            }
                            i += 2;
                        } else {
                            i += 1;
                        }
                    } else if c == '$' && i + 1 < n && chars[i + 1] == '\'' {
                        let (decoded, e) = decode_ansi_c(chars, i);
                        // Fail closed on a decoded `$`/backtick: the
                        // dequoted text is what later checks read.
                        if decoded.contains('$') || decoded.contains('`') {
                            expands = true;
                        }
                        text.push_str(&decoded);
                        quoted = true;
                        i = e;
                    } else if c == '$' && i + 1 < n && chars[i + 1] == '(' {
                        expands = true;
                        let e = consume_dollar_paren(chars, i);
                        text.extend(&chars[i..e]);
                        i = e;
                    } else if c == '$' && i + 1 < n && chars[i + 1] == '{' {
                        expands = true;
                        let e = consume_brace(chars, i);
                        text.extend(&chars[i..e]);
                        i = e;
                    } else if c == '`' {
                        expands = true;
                        let e = consume_backtick(chars, i);
                        text.extend(&chars[i..e]);
                        i = e;
                    } else if matches!(
                        c,
                        ' ' | '\t' | '\r' | '\n' | ';' | '|' | '&' | '<' | '>' | '(' | ')'
                    ) {
                        break;
                    } else {
                        if c == '$' {
                            expands = true;
                        }
                        text.push(c);
                        i += 1;
                    }
                }
            }
        }
        toks.push(RawTok::Word {
            text,
            quoted,
            expands,
            start,
            end: i,
        });
    }
    toks
}

/// Executable basename: split on `/` and `\`, lowercase, drop a
/// trailing `.exe`.
fn basename_any(word: &str) -> String {
    let last = word.rsplit(['/', '\\']).next().unwrap_or(word);
    let lower = last.to_lowercase();
    lower.strip_suffix(".exe").unwrap_or(&lower).to_owned()
}

/// Whether `text` mentions osascript/osacompile as a word (not as
/// part of a longer name like `osascript-notes` or
/// `test_osascript_bridge.py`); `.exe` suffix allowed.
fn osascript_mention_in_text(text: &str) -> bool {
    let lower = text.to_lowercase();
    let chars: Vec<char> = lower.chars().collect();
    for needle in ["osascript", "osacompile"] {
        let needle_chars: Vec<char> = needle.chars().collect();
        if chars.len() < needle_chars.len() {
            continue;
        }
        for start in 0..=(chars.len() - needle_chars.len()) {
            if chars[start..start + needle_chars.len()] != needle_chars[..] {
                continue;
            }
            let prev_ok = start == 0
                || !(chars[start - 1].is_alphanumeric()
                    || matches!(chars[start - 1], '_' | '.' | '-'));
            let after = start + needle_chars.len();
            let next_ok = match chars.get(after) {
                None => true,
                Some('.') => {
                    // Only a clean `.exe` suffix (upstream `(?!\.(?!exe\b)\w)`).
                    let rest: String = chars[after + 1..].iter().take(3).collect();
                    rest == "exe"
                        && chars
                            .get(after + 4)
                            .is_none_or(|c| !(c.is_alphanumeric() || *c == '_'))
                }
                Some(c) => !(c.is_alphanumeric() || matches!(c, '_' | '-')),
            };
            if prev_ok && next_ok {
                return true;
            }
        }
    }
    false
}

/// AppleScript layout removal (upstream `_strip_layout`): `¬`
/// continuations, nested `(* *)` block comments, and `--`/`#` line
/// comments become spaces; string literals and `|identifiers|` are
/// kept verbatim so comment openers inside them cannot swallow code.
fn osascript_strip_layout(program: &str) -> String {
    let chars: Vec<char> = program.chars().collect();
    let mut out = String::new();
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if c == '"' {
            let start = i;
            i += 1;
            while i < chars.len() {
                if chars[i] == '\\' && i + 1 < chars.len() {
                    i += 2;
                    continue;
                }
                if chars[i] == '"' {
                    i += 1;
                    break;
                }
                i += 1;
            }
            out.extend(&chars[start..i]);
            continue;
        }
        if c == '|' {
            let start = i;
            i += 1;
            while i < chars.len() && chars[i] != '|' {
                i += 1;
            }
            if i < chars.len() {
                i += 1;
            }
            out.extend(&chars[start..i]);
            continue;
        }
        if c == '\u{00ac}' {
            out.push(' ');
            i += 1;
            continue;
        }
        if c == '(' && i + 1 < chars.len() && chars[i + 1] == '*' {
            out.push(' ');
            i += 2;
            let mut depth = 1usize;
            while i < chars.len() && depth > 0 {
                if chars[i] == '(' && i + 1 < chars.len() && chars[i + 1] == '*' {
                    depth += 1;
                    i += 2;
                } else if chars[i] == '*' && i + 1 < chars.len() && chars[i + 1] == ')' {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            continue;
        }
        if (c == '-' && i + 1 < chars.len() && chars[i + 1] == '-') || c == '#' {
            out.push(' ');
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }
        out.push(c);
        i += 1;
    }
    out
}

/// Whether an unquoted-delimiter heredoc body expands: a `$` or
/// backtick preceded by an even number of backslashes.
fn osascript_body_expands(body: &str) -> bool {
    let mut backslashes = 0usize;
    for c in body.chars() {
        if c == '\\' {
            backslashes += 1;
            continue;
        }
        if matches!(c, '$' | '`') && backslashes.is_multiple_of(2) {
            return true;
        }
        backslashes = 0;
    }
    false
}

/// Heredoc body after the operator at char `op_start`: text from
/// the next line until a line equal to `delim` (leading tabs
/// stripped for `<<-`), plus the body char span.
fn osascript_heredoc_body(
    chars: &[char],
    op_start: usize,
    delim: &str,
    strip_tabs: bool,
) -> (String, (usize, usize)) {
    let Some(nl) = chars[op_start..]
        .iter()
        .position(|&c| c == '\n')
        .map(|p| p + op_start)
    else {
        return (String::new(), (chars.len(), chars.len()));
    };
    let body_start = nl + 1;
    let mut i = body_start;
    loop {
        let line_end = chars[i..]
            .iter()
            .position(|&c| c == '\n')
            .map(|p| p + i)
            .unwrap_or(chars.len());
        let line: String = chars[i..line_end].iter().collect();
        let cmp = if strip_tabs {
            line.trim_start_matches('\t')
        } else {
            line.as_str()
        };
        if cmp == delim {
            let body: String = chars[body_start..i].iter().collect();
            let end = if line_end < chars.len() {
                line_end + 1
            } else {
                line_end
            };
            return (body, (body_start, end));
        }
        if line_end >= chars.len() {
            break;
        }
        i = line_end + 1;
    }
    (
        chars[body_start..].iter().collect(),
        (body_start, chars.len()),
    )
}

/// Skip transparent wrappers (and leading assignments / `!`) in one
/// segment; returns the verb word index. `env -S ...` is NOT
/// skipped (it is a carrier); `command -v/-V` consumes the segment
/// (lookup only, runs nothing).
fn osascript_skip_wrappers(seg: &[RawTok], mut idx: usize) -> usize {
    fn seg_has_split_string(seg: &[RawTok], from: usize) -> bool {
        seg[from..].iter().any(|t| match raw_word(t) {
            Some((text, _, _, _, _)) => {
                text == "-S"
                    || (text.starts_with("-S") && text.len() > 2)
                    || text == "--split-string"
                    || text.starts_with("--split-string=")
            }
            None => false,
        })
    }
    loop {
        while matches!(seg.get(idx), Some(RawTok::Op { .. })) {
            idx += 1;
        }
        let Some((text, _, _, _, _)) = seg.get(idx).and_then(raw_word) else {
            return idx;
        };
        if text == "!" || is_assignment(text) {
            idx += 1;
            continue;
        }
        let verb = basename_any(text);
        if matches!(verb.as_str(), "busybox" | "toybox") {
            return idx + 1; // applet name is the verb
        }
        if !OSASCRIPT_TRANSPARENT_WRAPPERS.contains(&verb.as_str()) {
            return idx;
        }
        if verb == "env" && seg_has_split_string(seg, idx) {
            return idx;
        }
        idx += 1;
        let mut lookup_only = false;
        while let Some((flag, _, _, _, _)) = seg.get(idx).and_then(raw_word) {
            if flag == "--" {
                idx += 1;
                break;
            }
            if !flag.starts_with('-') || flag.len() <= 1 {
                break;
            }
            if verb == "command"
                && !flag.starts_with("--")
                && flag[1..].chars().any(|c| c == 'v' || c == 'V')
            {
                lookup_only = true;
            }
            let takes_value = osascript_wrapper_value_flags(&verb).contains(&flag);
            idx += 1;
            if takes_value && idx < seg.len() && raw_word(&seg[idx]).is_some() {
                idx += 1;
            }
        }
        if lookup_only {
            return seg.len();
        }
        if verb == "timeout" && idx < seg.len() && raw_word(&seg[idx]).is_some() {
            idx += 1; // duration operand
        }
    }
}

fn osascript_seg_mentions(seg: &[RawTok]) -> bool {
    seg.iter().any(|t| match raw_word(t) {
        Some((text, _, _, _, _)) => osascript_mention_in_text(text),
        None => false,
    })
}

fn osascript_seg_is_carrier(seg: &[RawTok], verb: &str) -> bool {
    if OSASCRIPT_CARRIERS.contains(&verb) || verb.starts_with("python") {
        return true;
    }
    if verb == "find" {
        return seg.iter().any(|t| {
            matches!(
                raw_word(t),
                Some(("-exec" | "-execdir" | "-ok" | "-okdir", _, _, _, _))
            )
        });
    }
    if verb == "env" {
        return seg.iter().any(|t| match raw_word(t) {
            Some((text, _, _, _, _)) => {
                text == "-S"
                    || (text.starts_with("-S") && text.len() > 2)
                    || text == "--split-string"
                    || text.starts_with("--split-string=")
            }
            None => false,
        });
    }
    false
}

/// Whether raw word text contains a command substitution
/// (`$(...)` or backtick) outside single quotes. Used for redirect
/// targets alongside the tokenizer's `expands` flag: a
/// single-quoted `$(...)` target is a literal filename, an
/// unquoted/double-quoted one runs a command.
fn raw_subst_outside_single_quotes(raw: &str) -> bool {
    let chars: Vec<char> = raw.chars().collect();
    let mut in_single = false;
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if in_single {
            if c == '\'' {
                in_single = false;
            }
            i += 1;
            continue;
        }
        match c {
            '\'' => in_single = true,
            '\\' => i += 1, // skip the escaped char below
            '`' => return true,
            '$' if chars.get(i + 1) == Some(&'(') => return true,
            _ => {}
        }
        i += 1;
    }
    false
}

/// Parse one osascript/osacompile argv tail (segment tokens after
/// the verb). Returns `(risky, opaque, heredoc_body_span)`.
fn osascript_analyze_invocation(
    seg: &[RawTok],
    verb_idx: usize,
    program: &str,
    chars: &[char],
) -> (bool, bool, Option<(usize, usize)>) {
    let value_options = osascript_value_options(program);
    let mut pieces: Vec<String> = Vec::new();
    let mut opaque = false;
    let mut expands = false;
    let mut jxa = false;
    // (delimiter, quoted, strip_tabs, op char index)
    let mut heredoc: Option<(String, bool, bool, usize)> = None;
    let mut i = verb_idx + 1;
    while i < seg.len() {
        match &seg[i] {
            RawTok::Op { ch: '>', .. } => {
                let mut j = i + 1;
                while matches!(seg.get(j), Some(RawTok::Op { ch: '>', .. })) {
                    j += 1;
                }
                // `>&fd` / `>|`: an adjacent `&`/`|` op plus its
                // fd word (`2>&1`, `>&2`) belongs to this redirect,
                // not to argv — consume them so a following `-e`
                // stays part of this invocation.
                let target = if matches!(seg.get(j), Some(RawTok::Op { ch: '&' | '|', .. })) {
                    seg.get(j + 1).and_then(raw_word).map(|w| (w, j + 2))
                } else {
                    seg.get(j).and_then(raw_word).map(|w| (w, j + 1))
                };
                if let Some(((target_text, _, ws, we, target_expands), next_j)) = target {
                    // A target that runs a command stays unreviewable;
                    // a plain target (even `$HOME/...`) does not.
                    // Single-quoted `$(...)` is literal and stays
                    // reviewable.
                    let raw: String = chars[ws..we].iter().collect();
                    let runs_command = raw_subst_outside_single_quotes(&raw)
                        || (target_expands
                            && (target_text.contains("$(") || target_text.contains('`')));
                    if runs_command {
                        opaque = true;
                    }
                    j = next_j;
                }
                i = j;
            }
            RawTok::Op { ch: '<', start, .. } => {
                let op_start = *start;
                let mut j = i + 1;
                let mut count = 1usize;
                while matches!(seg.get(j), Some(RawTok::Op { ch: '<', .. })) {
                    count += 1;
                    j += 1;
                }
                if count >= 3 {
                    // Here-string: the next word is program text.
                    if let Some((text, _, _, _, word_expands)) = seg.get(j).and_then(raw_word) {
                        if word_expands {
                            expands = true;
                        }
                        pieces.push(text.to_owned());
                        i = j + 1;
                    } else {
                        i = j;
                    }
                } else if count == 2 {
                    if heredoc.is_some() {
                        opaque = true; // two bodies: fail closed
                    }
                    // Delimiter word(s): `<<DELIM`, `<<-DELIM`,
                    // `<<- DELIM`, quoted forms (dequoted here).
                    let parsed = seg
                        .get(j)
                        .and_then(raw_word)
                        .and_then(|(text, q, _, _, _)| {
                            if text == "-" {
                                seg.get(j + 1)
                                    .and_then(raw_word)
                                    .map(|(d, dq, _, _, _)| (d.to_owned(), dq, true, j + 2))
                            } else if let Some(rest) = text.strip_prefix('-') {
                                Some((rest.to_owned(), q, true, j + 1))
                            } else {
                                Some((text.to_owned(), q, false, j + 1))
                            }
                        });
                    match parsed {
                        Some((delim, delim_quoted, strip_tabs, next_i)) if !delim.is_empty() => {
                            if heredoc.is_none() {
                                heredoc = Some((delim, delim_quoted, strip_tabs, op_start));
                            }
                            i = next_i;
                        }
                        _ => {
                            opaque = true; // delimiter not readable
                            i = j;
                        }
                    }
                } else {
                    opaque = true; // stdin redirect `<`
                    break;
                }
            }
            RawTok::Op { .. } => {
                i += 1;
            }
            RawTok::Word {
                text,
                expands: word_expands,
                ..
            } => {
                let t = text.as_str();
                // fd prefix (`2>`): the digit word belongs to the
                // redirect handled next iteration.
                let is_fd_redirect = !t.is_empty()
                    && t.bytes().all(|b| b.is_ascii_digit())
                    && matches!(seg.get(i + 1), Some(RawTok::Op { ch: '>' | '<', .. }));
                if is_fd_redirect {
                    i += 1;
                    continue;
                }
                if *word_expands {
                    expands = true;
                }
                if t == "-e" {
                    if let Some((next, _, _, _, next_expands)) = seg.get(i + 1).and_then(raw_word) {
                        if next_expands {
                            expands = true;
                        }
                        pieces.push(next.to_owned());
                        i += 2;
                    } else {
                        i += 1;
                    }
                } else if t.len() > 2 && t.starts_with("-e") {
                    pieces.push(t[2..].to_owned());
                    i += 1;
                } else if t == "-l" || value_options.contains(&t) {
                    let val = seg
                        .get(i + 1)
                        .and_then(raw_word)
                        .map(|(v, _, _, _, _)| v.to_owned())
                        .unwrap_or_default();
                    if t == "-l" && !val.is_empty() && val.to_lowercase() != "applescript" {
                        jxa = true;
                    }
                    i += if seg.get(i + 1).and_then(raw_word).is_some() {
                        2
                    } else {
                        1
                    };
                } else if t.len() > 2 && t.starts_with("-l") {
                    let val = &t[2..];
                    if !val.is_empty() && val.to_lowercase() != "applescript" {
                        jxa = true;
                    }
                    i += 1;
                } else if t.starts_with("-i") || t == "-" {
                    opaque = true;
                    i += 1;
                } else if !t.starts_with('-') {
                    if pieces.is_empty() && heredoc.is_none() {
                        opaque = true; // script-file operand
                    }
                    break; // after -e/heredoc, operands are program argv
                } else {
                    i += 1;
                }
            }
            RawTok::Sep { .. } => break,
        }
    }
    if pieces.is_empty() && heredoc.is_none() {
        opaque = true; // no -e, no heredoc: program comes from stdin
    }
    let mut body_span = None;
    if let Some((delim, delim_quoted, strip_tabs, op_start)) = &heredoc {
        let (body, span) = osascript_heredoc_body(chars, *op_start, delim, *strip_tabs);
        if !*delim_quoted && osascript_body_expands(&body) {
            opaque = true;
        }
        pieces.push(body);
        body_span = Some(span);
    }
    if expands {
        opaque = true;
    }
    let program_text = pieces.join("\n");
    let risky = jxa
        || re_compiled(OSASCRIPT_RISKY_PATTERN).is_match(&program_text)
        || re_compiled(OSASCRIPT_RISKY_PATTERN).is_match(&osascript_strip_layout(&program_text));
    (risky, opaque, body_span)
}

/// Reasons for one command from the osascript detector, risky
/// first (upstream yields osascript descriptions first). Empty
/// when no osascript/osacompile run is risky or opaque, including
/// read-only literal programs and mere mentions (`echo osascript`).
fn classify_osascript_reasons(command: &str) -> Vec<&'static str> {
    let chars: Vec<char> = command.chars().collect();
    let toks = split_raw_tokens(&chars);
    // Mention gate on quote/escape-stripped text (catches
    // `osa''script`) or any decoded word (catches `$'\157sascript'`),
    // mirroring upstream `_mentions_osascript` + ANSI-C variant.
    let stripped: String = command
        .chars()
        .filter(|c| !matches!(c, '"' | '\'' | '\\'))
        .collect();
    if !osascript_mention_in_text(&stripped)
        && !toks.iter().any(|t| match raw_word(t) {
            Some((text, _, _, _, _)) => osascript_mention_in_text(text),
            None => false,
        })
    {
        return Vec::new();
    }
    // Split into segments on separators.
    let mut segments: Vec<Vec<RawTok>> = Vec::new();
    let mut current: Vec<RawTok> = Vec::new();
    for tok in toks {
        if matches!(tok, RawTok::Sep { .. }) {
            segments.push(std::mem::take(&mut current));
        } else {
            current.push(tok);
        }
    }
    segments.push(current);
    let mut risky_found = false;
    let mut opaque_found = false;
    let mut heredoc_spans: Vec<(usize, usize)> = Vec::new();
    for seg in &segments {
        if seg.is_empty() {
            continue;
        }
        let seg_start = seg.first().map_or(0, RawTok::start);
        if heredoc_spans
            .iter()
            .any(|&(s, e)| seg_start >= s && seg_start < e)
        {
            continue; // heredoc body lines are data, not commands
        }
        let idx = osascript_skip_wrappers(seg, 0);
        let Some((verb_text, _, _, _, _)) = seg.get(idx).and_then(raw_word) else {
            continue;
        };
        let verb = basename_any(verb_text);
        if verb == "osascript" || verb == "osacompile" {
            let (risky, opaque, span) = osascript_analyze_invocation(seg, idx, &verb, &chars);
            risky_found |= risky;
            opaque_found |= opaque;
            if let Some(span) = span {
                heredoc_spans.push(span);
            }
            continue;
        }
        if verb_text.starts_with('$') || verb_text.starts_with('`') {
            opaque_found = true; // executable chosen at run time
            continue;
        }
        if osascript_seg_is_carrier(seg, &verb) && osascript_seg_mentions(seg) {
            opaque_found = true;
        }
    }
    let mut out = Vec::new();
    if risky_found {
        out.push(OSASCRIPT_RISKY_REASON);
    }
    if opaque_found {
        out.push(OSASCRIPT_OPAQUE_REASON);
    }
    out
}

fn dangerous_reasons(
    units: &[CommandUnit],
    normalized_lower: &str,
    masked_lower: &str,
    saw_sudo: bool,
    raw: &str,
) -> Vec<String> {
    let mut reasons: Vec<String> = Vec::new();
    let add = |r: &str, reasons: &mut Vec<String>| {
        if !reasons.iter().any(|x| x == r) {
            reasons.push(r.to_string());
        }
    };
    // osascript findings lead (upstream patterns.py yields them first).
    for reason in classify_osascript_reasons(raw) {
        add(reason, &mut reasons);
    }
    for unit in units {
        if let Some(reason) = dangerous_verb_reason(unit) {
            add(reason, &mut reasons);
        }
    }
    if saw_sudo {
        add("sudo command", &mut reasons);
    }
    let checks: &[(&str, &str)] = &[
        (r"(?i)\bDROP\s+(?:TABLE|DATABASE)\b", "SQL DROP"),
        (r"(?i)\bTRUNCATE\s+(?:TABLE\s+)?\w", "SQL TRUNCATE"),
        (
            r"\b(?:curl|wget)\b[^;\n|&]*\|\s*[\w./-]*(?:bash|sh|zsh|ksh|dash)\b",
            "pipe remote content to shell",
        ),
        (
            r"\b(?:bash|sh|zsh)\s+<\s*<?\s*\(\s*(?:curl|wget)\b",
            "execute remote script via process substitution",
        ),
        (
            r"\b(?:curl|wget)\b[^;\n]*(?:\s-[a-z]*o(?:\s|,)|--output|>)[^;\n]*(?:;|&&|\|\||\n)\s*(?:sudo\s+)?(?:bash|sh|chmod|python|perl|\.)",
            "execute a just-downloaded file",
        ),
        (
            r"\b(?:base64|base32)\b[^|\n]*\|\s*[\w./-]*(?:bash|sh|zsh|ksh|dash)\b",
            "pipe decoded content to shell",
        ),
        (
            r"\bxxd\s+-r\b[^|\n]*\|\s*[\w./-]*(?:bash|sh|zsh|ksh|dash)\b",
            "pipe xxd-decoded content to shell",
        ),
        (
            r"\bopenssl\b[^|\n]*\s-[dD]\b[^|\n]*\|\s*[\w./-]*(?:bash|sh|zsh|ksh|dash)\b",
            "pipe openssl-decoded content to shell",
        ),
        (
            r#"(?:eval|source)\s*["']?\$\(\s*(?:curl|wget)\b"#,
            "execute remote content via command substitution",
        ),
    ];
    for (pattern, reason) in checks {
        if re_compiled(pattern).is_match(normalized_lower) {
            add(reason, &mut reasons);
        }
    }
    // SQL DELETE without WHERE in its own statement.
    let delete_re = re_compiled(r"(?i)\bDELETE\s+FROM\b");
    if delete_re.is_match(normalized_lower) {
        for statement in normalized_lower.split([';', '\n']) {
            if delete_re.is_match(statement) && !re_compiled(r"(?i)\bWHERE\b").is_match(statement) {
                add("SQL DELETE without WHERE", &mut reasons);
                break;
            }
        }
    }
    let dev_tcp = re_compiled(r"[<>]&?\s*/dev/(?:tcp|udp)/");
    if dev_tcp.is_match(masked_lower) {
        add(
            "reverse shell via /dev/tcp or /dev/udp redirect",
            &mut reasons,
        );
    }
    let imds = re_compiled(
        r"(?:^|[^\d.])(?:169\.254\.169\.254|100\.100\.100\.200)(?:$|[^\d.])|(?:^|[^\w.-])metadata\.google\.internal(?:$|[^\w.-])|fd00:ec2::254",
    );
    if imds.is_match(normalized_lower) {
        add(
            "cloud metadata endpoint access (instance credentials)",
            &mut reasons,
        );
    }
    // Flag letters are case-sensitive (-d/-F/-T upload; -f does not), so
    // this family runs on the raw command, not the lowercased variant.
    let upload = re_compiled(
        r#"(?i:\b(?:curl|wget)\b)[^;|&\n]*\s(?:-[a-zA-Z]*[dFT]|--data|--form|--upload-file)\b[^;|&\n]*(?:\$\{?[A-Z0-9_]*(?:SECRET|TOKEN|PASSWORD)|['"]?[^\s'"]*(?:\.env|credentials|id_rsa))"#,
    );
    if upload.is_match(raw) {
        add("credential upload via curl/wget", &mut reasons);
    }
    let sensitive_write = re_compiled(
        r"(?:>>?|\btee\b|\bcp\b|\bmv\b|\binstall\b)[^;|&\n]*(?:\.ssh\b|id_rsa|authorized_keys|\.env\b|config\.yaml|/etc/|credentials)",
    );
    if sensitive_write.is_match(masked_lower) {
        add("overwrite sensitive file", &mut reasons);
    }
    if has_invisible_unicode(raw) {
        add("invisible unicode in command", &mut reasons);
    }
    reasons
}

/// Quote-aware shell-operator test mirroring Python
/// `_has_allowlist_shell_operator` (subset): control characters outside
/// quotes, `$`/backtick inside double quotes, `$(` unquoted, or an
/// unterminated quote disqualify the allowlist shortcut.
pub fn has_shell_operator(command: &str) -> bool {
    let chars: Vec<char> = command.chars().collect();
    let mut quote: Option<char> = None;
    let mut quoted_control = false;
    let mut param_expansion = false;
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if quote == Some('\'') {
            if c == '\'' {
                quote = None;
            } else if matches!(
                c,
                '\n' | '\r' | ';' | '&' | '|' | '<' | '>' | '`' | '$' | '(' | ')'
            ) {
                quoted_control = true;
            }
            i += 1;
            continue;
        }
        if c == '\\' && quote != Some('\'') {
            if i + 1 < chars.len()
                && matches!(
                    chars[i + 1],
                    '\n' | '\r' | ';' | '&' | '|' | '<' | '>' | '`' | '$' | '(' | ')'
                )
            {
                quoted_control = true;
            }
            i += 2;
            continue;
        }
        if let Some(q) = quote {
            if c == q {
                quote = None;
            } else if q == '"' && (c == '`' || c == '$') {
                return true;
            } else if matches!(
                c,
                '\n' | '\r' | ';' | '&' | '|' | '<' | '>' | '`' | '$' | '(' | ')'
            ) {
                quoted_control = true;
            }
            i += 1;
            continue;
        }
        match c {
            '\'' | '"' => quote = Some(c),
            '$' => {
                let next = chars.get(i + 1).copied();
                if next == Some('(') {
                    return true;
                }
                if matches!(next, Some('{') | Some('[')) {
                    param_expansion = true;
                }
            }
            '{' => param_expansion = true,
            '\n' | '\r' | ';' | '&' | '|' | '<' | '>' | '`' => return true,
            _ => {}
        }
        i += 1;
    }
    if quote.is_some() {
        return true;
    }
    if quoted_control && param_expansion {
        return true;
    }
    if quoted_control {
        // Quoted control chars only matter when an interpreter flag would
        // re-execute the quoted text (-c/-e/--command/--eval).
        let carrier = re_compiled(r"(?:^|[\s;&|])(?:-[^\s]*[ce]|--(?:command|eval))(?:[\s=]|$)");
        return carrier.is_match(command);
    }
    false
}

/// Shell-style glob match (`*`, `?`, `[...]` with ranges and `!` negation),
/// case handling is the caller's job.
pub fn glob_match(pattern: &str, text: &str) -> bool {
    let pat: Vec<char> = pattern.chars().collect();
    let txt: Vec<char> = text.chars().collect();
    fn class_match(pat: &[char], start: usize, c: char) -> Option<(bool, usize)> {
        let mut i = start + 1;
        let negated = pat.get(i) == Some(&'!');
        if negated {
            i += 1;
        }
        let mut matched = false;
        let mut first = true;
        while i < pat.len() && (pat[i] != ']' || first) {
            first = false;
            if i + 2 < pat.len() && pat[i + 1] == '-' && pat[i + 2] != ']' {
                if (pat[i]..=pat[i + 2]).contains(&c) {
                    matched = true;
                }
                i += 3;
            } else {
                if pat[i] == c {
                    matched = true;
                }
                i += 1;
            }
        }
        if i >= pat.len() {
            return None;
        }
        Some((matched != negated, i + 1))
    }
    let (mut p, mut t) = (0usize, 0usize);
    let (mut star_p, mut star_t): (Option<usize>, usize) = (None, 0);
    while t < txt.len() {
        if p < pat.len() && pat[p] == '*' {
            star_p = Some(p);
            star_t = t;
            p += 1;
        } else if p < pat.len() && pat[p] == '?' {
            p += 1;
            t += 1;
        } else if p < pat.len() && pat[p] == '[' {
            match class_match(&pat, p, txt[t]) {
                Some((true, next)) => {
                    p = next;
                    t += 1;
                }
                _ => match star_p {
                    Some(sp) => {
                        p = sp + 1;
                        star_t += 1;
                        t = star_t;
                    }
                    None => return false,
                },
            }
        } else if p < pat.len() && pat[p] == txt[t] {
            p += 1;
            t += 1;
        } else if let Some(sp) = star_p {
            p = sp + 1;
            star_t += 1;
            t = star_t;
        } else {
            return false;
        }
    }
    while p < pat.len() && pat[p] == '*' {
        p += 1;
    }
    p == pat.len()
}

/// Classify one command string. Pure; see module docs for the rule subset.
pub fn classify_command(command: &str) -> RiskAssessment {
    if command.chars().count() > MAX_COMMAND_CHARS {
        return RiskAssessment {
            risk: RiskClass::ScanIncomplete,
            reasons: vec!["command exceeds scanner parser limit (128k chars)".to_string()],
            sudo_stdin: false,
        };
    }
    let scan = scan_units(command);
    let masked_lower = mask_quoted_prose(command).to_lowercase();
    if let Some(reason) = hardline_reason(&scan.units, &masked_lower) {
        return RiskAssessment {
            risk: RiskClass::Hardline,
            reasons: vec![reason],
            sudo_stdin: scan.sudo_stdin,
        };
    }
    // Dequoted, lowercased, separator-spaced text for regex families.
    let normalized_lower = {
        let mut text = String::new();
        for token in tokenize(command) {
            if token.separator {
                text.push(' ');
                text.push_str(&token.text);
                text.push(' ');
            } else {
                text.push_str(&token.text.to_lowercase());
                text.push(' ');
            }
        }
        text
    };
    let mut reasons = dangerous_reasons(
        &scan.units,
        &normalized_lower,
        &masked_lower,
        scan.saw_sudo,
        command,
    );
    if scan.sudo_stdin {
        reasons.insert(
            0,
            "sudo password guessing via stdin (sudo -S/--stdin)".to_string(),
        );
    }
    if !reasons.is_empty() {
        return RiskAssessment {
            risk: RiskClass::Dangerous,
            reasons,
            sudo_stdin: scan.sudo_stdin,
        };
    }
    let suspicious_verbs = [
        "curl",
        "wget",
        "eval",
        "source",
        "chmod",
        "dd",
        "kill",
        "systemctl",
        "docker",
        "podman",
        "nc",
        "ncat",
        "socat",
    ];
    let suspicious = has_shell_operator(command)
        || scan
            .units
            .iter()
            .any(|u| suspicious_verbs.contains(&u.verb.as_str()));
    if suspicious {
        RiskAssessment {
            risk: RiskClass::Suspicious,
            reasons: vec!["shell operators or network/process verb present".to_string()],
            sudo_stdin: scan.sudo_stdin,
        }
    } else {
        RiskAssessment {
            risk: RiskClass::Safe,
            reasons: Vec::new(),
            sudo_stdin: scan.sudo_stdin,
        }
    }
}

/// Whether `needle` occurs in `haystack` at a position that is not
/// glued to a preceding identifier character (so `myeval(` does not
/// count as a call to `eval`), with optional whitespace before the
/// following `(` when `call` is set.
fn python_construct_present(haystack: &str, needle: &str, call: bool) -> bool {
    let bytes = haystack.as_bytes();
    let mut from = 0usize;
    while let Some(rel) = haystack[from..].find(needle) {
        let start = from + rel;
        let glued_before =
            start > 0 && (bytes[start - 1].is_ascii_alphanumeric() || bytes[start - 1] == b'_');
        if !glued_before {
            if !call {
                return true;
            }
            let mut i = start + needle.len();
            while i < bytes.len() && (bytes[i] == b' ' || bytes[i] == b'\t') {
                i += 1;
            }
            if bytes.get(i) == Some(&b'(') {
                return true;
            }
        }
        from = start + needle.len();
    }
    false
}

/// True when the argument text following an `open(` contains a
/// quoted mode string that opens for writing (contains `w`, `a`,
/// `x`, or `+` among mode letters). Scans to the closing paren
/// (nesting- and string-aware enough for a heuristic classifier:
/// it stops at the first `)` outside a quote).
fn python_open_has_write_mode(after_open: &str) -> bool {
    let mut quote: Option<char> = None;
    let mut current = String::new();
    let mut strings: Vec<String> = Vec::new();
    let mut chars = after_open.chars().peekable();
    while let Some(ch) = chars.next() {
        match quote {
            Some(q) => {
                if ch == '\\' {
                    if let Some(escaped) = chars.next() {
                        current.push(escaped);
                    }
                } else if ch == q {
                    quote = None;
                    strings.push(std::mem::take(&mut current));
                } else {
                    current.push(ch);
                }
            }
            None => {
                if ch == '"' || ch == '\'' {
                    quote = Some(ch);
                } else if ch == ')' {
                    break;
                }
            }
        }
        if strings.len() > 8 || current.len() > 4096 {
            break;
        }
    }
    strings.iter().any(|mode| {
        !mode.is_empty()
            && mode.len() <= 4
            && mode
                .chars()
                .all(|c| matches!(c, 'r' | 'w' | 'a' | 'x' | 'b' | 't' | '+'))
            && mode.chars().any(|c| matches!(c, 'w' | 'a' | 'x' | '+'))
    })
}

/// Classify `execute_code` Python source. Pure; never runs the
/// shell classifier over Python (shell tokenization of Python is
/// meaningless: `rm -rf /` is not valid Python and `print(1+1)`
/// has shell operators but cannot escape the interpreter).
///
/// Any escape-capable construct — subprocess or `os` process/file
/// mutation, `eval`/`exec`/`compile` calls, `__import__`/
/// `importlib`, `open(` with a write mode, pathlib/shutil writes,
/// socket/urllib network I/O — classifies [`RiskClass::Dangerous`].
/// Source with none of those is [`RiskClass::Safe`] carrying one
/// advisory reason; callers must still Ask-tier it (see
/// [`decide_python_source`]): running Python is never a silent
/// allow. Substring hits inside Python strings/comments also
/// count (fail-closed direction).
pub fn classify_python_source(code: &str) -> RiskAssessment {
    if code.chars().count() > MAX_COMMAND_CHARS {
        return RiskAssessment {
            risk: RiskClass::ScanIncomplete,
            reasons: vec![
                "execute_code source exceeds scanner parser limit (128k chars)".to_string(),
            ],
            sudo_stdin: false,
        };
    }
    let lower = code.to_lowercase();
    let mut reasons: Vec<String> = Vec::new();
    let mut push = |reason: &str| {
        if !reasons.iter().any(|r| r == reason) {
            reasons.push(reason.to_owned());
        }
    };
    if lower.contains("subprocess") {
        push("execute_code source uses subprocess");
    }
    if ["os.system", "os.popen", "os.exec", "os.spawn", "os.fork"]
        .iter()
        .any(|m| lower.contains(m))
    {
        push("execute_code source uses os process execution");
    }
    if [
        "os.remove",
        "os.rename",
        "os.unlink",
        "os.rmdir",
        "os.removedirs",
        "os.replace",
        "os.mkdir",
        "os.makedirs",
        "os.chmod",
        "os.chown",
        "os.kill",
        "os.symlink",
        "os.link",
        "os.truncate",
    ]
    .iter()
    .any(|m| lower.contains(m))
    {
        push("execute_code source mutates files via os");
    }
    for name in ["eval", "exec", "compile"] {
        if python_construct_present(&lower, name, true) {
            push("execute_code source calls eval/exec/compile");
            break;
        }
    }
    if lower.contains("__import__") || lower.contains("importlib") {
        push("execute_code source uses dynamic import (__import__/importlib)");
    }
    // open( / .open( with a write mode anywhere in its arguments.
    {
        let mut from = 0usize;
        let mut write_open = false;
        while let Some(rel) = lower[from..].find("open(") {
            let at = from + rel;
            if python_open_has_write_mode(&lower[at + "open(".len()..]) {
                write_open = true;
                break;
            }
            from = at + "open(".len();
        }
        if write_open {
            push("execute_code source opens a file for writing");
        }
    }
    if [
        ".write_text(",
        ".write_bytes(",
        ".unlink(",
        ".rename(",
        ".replace(",
    ]
    .iter()
    .any(|m| lower.contains(m))
    {
        push("execute_code source writes via pathlib");
    }
    if lower.contains("shutil") {
        push("execute_code source uses shutil");
    }
    if lower.contains("socket") || lower.contains("urllib") || lower.contains(".urlopen(") {
        push("execute_code source performs network I/O (socket/urllib)");
    }
    if reasons.is_empty() {
        RiskAssessment {
            risk: RiskClass::Safe,
            reasons: vec![
                "execute_code runs Python source; no escape-capable constructs detected".to_owned(),
            ],
            sudo_stdin: false,
        }
    } else {
        RiskAssessment {
            risk: RiskClass::Dangerous,
            reasons,
            sudo_stdin: false,
        }
    }
}

/// Decision for `execute_code` Python source classified by
/// [`classify_python_source`]. Unlike shell commands, Python is
/// never silently allowed by allowlist: clean pure-computation
/// source is Ask-tier (prompt interactively, deny unattended);
/// escape-capable source is Dangerous. Yolo/off allows either
/// (the operator opted out of prompts). User deny globs match
/// against the whole source. Callers that are unattended must
/// pass `yolo_or_off: false` so unattended execution of Python
/// is always denied.
pub fn decide_python_source(
    code: &str,
    assessment: &RiskAssessment,
    policy: &ApprovalPolicy,
) -> ApprovalDecision {
    if assessment.risk == RiskClass::ScanIncomplete {
        return ApprovalDecision::Ask;
    }
    let lowered = code.trim().to_lowercase();
    for glob in &policy.deny_globs {
        let g = glob.trim().to_lowercase();
        if !g.is_empty() && glob_match(&g, &lowered) {
            return ApprovalDecision::Deny;
        }
    }
    // Dangerous and clean source share the tiering here (unattended
    // deny, yolo allow, else ask); they differ only in the risk
    // class and reasons the prompt card shows.
    if policy.unattended {
        ApprovalDecision::Deny
    } else if policy.yolo_or_off {
        ApprovalDecision::Allow
    } else {
        ApprovalDecision::Ask
    }
}

/// Floor-ordered pure decision. See module docs for the order.
pub fn decide(
    command: &str,
    assessment: &RiskAssessment,
    policy: &ApprovalPolicy,
) -> ApprovalDecision {
    match assessment.risk {
        RiskClass::Hardline => return ApprovalDecision::Deny,
        RiskClass::ScanIncomplete => return ApprovalDecision::Ask,
        _ => {}
    }
    if assessment.sudo_stdin && !policy.sudo_password_configured {
        return ApprovalDecision::Deny;
    }
    let trimmed = command.trim();
    let lowered = trimmed.to_lowercase();
    for glob in &policy.deny_globs {
        let g = glob.trim().to_lowercase();
        if !g.is_empty() && glob_match(&g, &lowered) {
            return ApprovalDecision::Deny;
        }
    }
    // Unattended turns: the danger floor denies before the
    // operator allowlist is consulted, so an allowlist glob can
    // never authorize a Dangerous command with no human present
    // (Hardline already denied above, before every shortcut).
    // Interactive decisions keep the allowlist admission.
    if policy.unattended && assessment.risk == RiskClass::Dangerous {
        return ApprovalDecision::Deny;
    }
    if !trimmed.is_empty() && !has_shell_operator(command) {
        for entry in &policy.allowlist {
            let e = entry.trim();
            if !e.is_empty() && (e == trimmed || glob_match(e, trimmed)) {
                return ApprovalDecision::Allow;
            }
        }
    }
    match assessment.risk {
        RiskClass::Dangerous => {
            if policy.unattended {
                ApprovalDecision::Deny
            } else if policy.yolo_or_off {
                ApprovalDecision::Allow
            } else {
                ApprovalDecision::Ask
            }
        }
        _ => ApprovalDecision::Allow,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_deny_reason_trims_caps_and_maps_empty_to_none() {
        assert_eq!(normalize_deny_reason(None), None);
        assert_eq!(normalize_deny_reason(Some("   ".to_owned())), None);
        assert_eq!(
            normalize_deny_reason(Some("  too destructive  ".to_owned())),
            Some("too destructive".to_owned())
        );
        let long = "x".repeat(300);
        let normalized = normalize_deny_reason(Some(long)).expect("non-empty");
        assert_eq!(normalized.chars().count(), DENY_REASON_MAX_CHARS);
        // Multibyte characters cap by char, not by byte.
        let wide = "é".repeat(300);
        let normalized = normalize_deny_reason(Some(wide)).expect("non-empty");
        assert_eq!(normalized.chars().count(), DENY_REASON_MAX_CHARS);
    }

    #[test]
    fn deny_reason_of_reads_only_deny_with_reason() {
        assert_eq!(
            deny_reason_of(&ApprovalChoice::Deny(Some("why".to_owned()))),
            Some("why")
        );
        assert_eq!(deny_reason_of(&ApprovalChoice::Deny(None)), None);
        assert_eq!(deny_reason_of(&ApprovalChoice::Once), None);
    }

    #[test]
    fn osascript_risky_programs_lead_reasons() {
        let reported = "osascript -e 'tell application \"Microsoft PowerPoint\"\n  \
            open POSIX file \"/Users/me/traz.pptx\"\n  \
            save active presentation in POSIX file \"/Users/me/traz.pdf\" as save as PDF\n  \
            close active presentation saving no\nend tell'";
        let assessment = classify_command(reported);
        assert_eq!(assessment.risk, RiskClass::Dangerous);
        assert_eq!(
            assessment.reasons.first().map(String::as_str),
            Some(OSASCRIPT_RISKY_REASON)
        );
        let risky: &[&str] = &[
            "osascript -e 'tell application \"Keynote\" to quit'",
            "osascript -e 'tell application \"Pages\" to quit without saving'",
            "osascript -e 'tell application \"TextEdit\" to set text of front document to \"\"'",
            "osascript -e 'tell application \"Finder\" to delete POSIX file \"/tmp/x.pdf\"'",
            "osascript -e 'do shell script \"rm -f /tmp/x.pdf\"'",
            "osascript -e 'tell application \"System Events\" to keystroke \"w\"'",
            "osascript -l JavaScript -e 'Application(\"Keynote\").documents.length'",
            "osascript -lJavaScript -e 'get name of me'",
            "/usr/bin/osascript -e 'tell app \"Word\" to quit saving no'",
            "sudo nice -n 5 /usr/bin/osascript -e 'tell app \"Word\" to quit saving no'",
            "command osascript -e 'quit app \"Pages\"'",
            "osa''script -e 'quit app \"Pages\"'",
            "o\\sascript -e 'tell app \"Keynote\" to quit'",
            "$'\\157sascript' -e 'tell app \"Keynote\" to quit'",
            "osascript -e 'do (* c *) shell script \"touch /tmp/x\"'",
            "osascript -e 'do \u{00ac}\nshell script \"touch /tmp/x\"'",
            "osascript <<'EOF'\ntell application \"Keynote\" to close active presentation saving no\nEOF",
            "osascript <<< 'tell application \"Keynote\" to quit'",
            "osacompile -o /tmp/C.app -e 'tell app \"Keynote\" to close front document saving no'",
            "osacompile -l JavaScript -o /tmp/C.scpt -e 'Application(\"Keynote\").documents.length'",
        ];
        for command in risky {
            let assessment = classify_command(command);
            assert_eq!(
                assessment.reasons.first().map(String::as_str),
                Some(OSASCRIPT_RISKY_REASON),
                "{command} -> {:?}",
                assessment.reasons
            );
        }
    }

    #[test]
    fn osascript_opaque_programs_are_flagged() {
        let opaque: &[&str] = &[
            "osascript /Users/me/cleanup.scpt",
            "cat x.applescript | osascript -",
            "printf 'tell app \"Keynote\" to quit' | osascript",
            "osascript - < cleanup.applescript",
            "osascript -e \"$SCRIPT\"",
            "sh -c \"osascript -e 'quit'\"",
            "eval \"osascript -e 'quit'\"",
            "env -S \"osascript -e 'quit'\"",
            "xargs -I{} osascript -e {} < cmds.txt",
            "find . -name '*.scpt' -exec osascript {} \\;",
            "osascript <<EOF\ntell app \"$APP\" to get name\nEOF",
            "X=osascript; $X -e 'quit'",
            "$(which osascript) -e 'quit'",
        ];
        for command in opaque {
            let assessment = classify_command(command);
            assert!(
                assessment
                    .reasons
                    .iter()
                    .any(|r| r == OSASCRIPT_OPAQUE_REASON),
                "{command} -> {:?}",
                assessment.reasons
            );
        }
    }

    #[test]
    fn osascript_readonly_and_mentions_stay_unflagged() {
        let clean: &[(&str, RiskClass)] = &[
            (
                "osascript -e 'tell application \"System Events\" to get name of first \
                 application process whose frontmost is true'",
                RiskClass::Safe,
            ),
            (
                "osascript -e 'tell application \"Finder\" to get the name of every disk'",
                RiskClass::Safe,
            ),
            (
                "osascript -l AppleScript -e 'get name of me'",
                RiskClass::Safe,
            ),
            (
                "osascript <<'EOF'\nget name of me\nEOF",
                RiskClass::Suspicious, // `<<` is a shell operator; not osascript-flagged
            ),
            (
                "osascript -e 'get name of me' 2>/dev/null",
                RiskClass::Dangerous,
            ),
            ("echo \"osascript closed it\"", RiskClass::Safe),
            ("echo osascript-notes", RiskClass::Safe),
            ("grep -rn osascript tools/", RiskClass::Safe),
            ("which osascript", RiskClass::Safe),
            ("command -v osascript", RiskClass::Safe),
            (
                "python3 -m pytest tests/test_osascript_bridge.py",
                RiskClass::Safe,
            ),
            (
                "osascript -e 'get name of me' > \"$HOME/name.txt\"",
                RiskClass::Dangerous,
            ),
        ];
        for (command, expected_floor) in clean {
            let assessment = classify_command(command);
            assert!(
                !assessment
                    .reasons
                    .iter()
                    .any(|r| r == OSASCRIPT_RISKY_REASON || r == OSASCRIPT_OPAQUE_REASON),
                "{command} -> {:?}",
                assessment.reasons
            );
            if *expected_floor == RiskClass::Safe {
                assert_eq!(assessment.risk, RiskClass::Safe, "{command}");
            }
        }
        // The redirect cases classify Dangerous/Suspicious only via
        // pre-existing shell-operator rules, never via osascript.
        assert!(
            classify_command("osascript -e 'get name of me' 2>/dev/null").risk != RiskClass::Safe
        );
    }

    #[test]
    fn osascript_quote_redirect_and_comment_edges() {
        let no_osa = |command: &str| {
            let a = classify_command(command);
            !a.reasons
                .iter()
                .any(|r| r == OSASCRIPT_RISKY_REASON || r == OSASCRIPT_OPAQUE_REASON)
        };
        let has_risky = |command: &str| {
            classify_command(command)
                .reasons
                .iter()
                .any(|r| r == OSASCRIPT_RISKY_REASON)
        };
        let has_opaque = |command: &str| {
            classify_command(command)
                .reasons
                .iter()
                .any(|r| r == OSASCRIPT_OPAQUE_REASON)
        };
        // (a) Single-quoted `$` is literal: read-only stays
        // unflagged, and a risky literal is still risky-checked
        // (not merely opaque).
        assert!(no_osa(
            "osascript -e 'tell app \"Finder\" to get name of $HOME'"
        ));
        assert!(has_risky(
            "osascript -e 'tell app \"Keynote\" to quit $HOME'"
        ));
        // Double-quoted `$` expands: opaque (already pinned for
        // "$SCRIPT"; the `$(...)` shape pins nested subst too).
        assert!(has_opaque("osascript -e \"$(get name of me)\""));
        assert!(no_osa("osascript -e '$(get name of me)'"));
        assert!(no_osa("echo $(osascript -e 'get name of me')"));
        // Escaped `\$` in double quotes is literal.
        assert!(no_osa("osascript -e \"get name of \\$HOME\""));
        // (b) Redirect `&`/`|` are not segment separators:
        // a `-e` after `2>&1` is still in this invocation.
        assert!(has_risky(
            "osascript -e 'get name of me' 2>&1 -e 'tell app \"Keynote\" to quit'"
        ));
        assert!(has_risky(
            "osascript 2>&1 -e 'tell app \"Keynote\" to quit'"
        ));
        assert!(has_risky("osascript -e 'tell app \"Keynote\" to quit' >&2"));
        assert!(has_risky(
            "osascript -e 'get name of me' &> /dev/null -e 'tell app \"Keynote\" to quit'"
        ));
        assert!(has_risky(
            "osascript -e 'get name of me' >| /dev/null -e 'tell app \"Keynote\" to quit'"
        ));
        // Trailing `2>&1` on a read-only program: no osascript flag.
        assert!(no_osa("osascript -e 'get name of me' 2>&1"));
        // A real `&` still separates segments.
        assert!(has_risky(
            "osascript -e 'get name of me' & osascript -e 'tell app \"Keynote\" to quit'"
        ));
        // (c) Redirect target substitution: command-running
        // target is opaque; single-quoted literal is not.
        assert!(has_opaque(
            "osascript -e 'get name of me' > $(touch /tmp/x)"
        ));
        assert!(no_osa("osascript -e 'get name of me' > '$(touch /tmp/x)'"));
        // (d) Comments: comment text is not code (apostrophe in a
        // comment cannot desync the next segment), and `#` inside
        // a word is literal.
        assert!(no_osa(
            "# osascript -e 'tell app \"Keynote\" to quit'\necho hi"
        ));
        assert!(has_risky(
            "echo hi # don't run this\nosascript -e 'tell app \"Keynote\" to quit'"
        ));
        assert!(no_osa("echo a#b"));
        assert!(has_risky(
            "echo a#b; osascript -e 'tell app \"Keynote\" to quit'"
        ));
        // Comment-start parity with upstream
        // `_is_shell_comment_start` (escaped separator -> literal).
        let at = |s: &str, sub: &str| {
            let chars: Vec<char> = s.chars().collect();
            let idx = s.find(sub).expect("needle");
            is_shell_comment_start(&chars, idx)
        };
        assert!(at("# hi", "#"));
        assert!(at("echo hi # hi", "#"));
        assert!(at("echo hi;#hi", "#"));
        assert!(!at("echo a#b", "#"));
        assert!(!at("echo \\ #not-a-comment", "#"));
        assert!(at("echo \\\\ #comment", "#"));
    }

    #[tokio::test]
    async fn deny_prompt_is_not_interactive_and_denies() {
        let prompt = DenyPrompt;
        assert!(!prompt.is_interactive());
        let request = ApprovalRequest {
            command: "rm -rf build/".to_owned(),
            risk: RiskClass::Dangerous,
            reasons: vec!["recursive delete".to_owned()],
            smart_denied: false,
        };
        assert_eq!(
            prompt.ask_choice(&request).await,
            ApprovalChoice::Deny(None)
        );
    }

    #[test]
    fn python_escape_capable_payloads_are_dangerous() {
        let payloads = [
            "import subprocess\nsubprocess.run(['ls'])",
            "import os\nos.system('id')",
            "import os\nos.popen('id').read()",
            "exec(open('x.py').read())",
            "value = eval(input())",
            "code = compile('1+1', '<s>', 'eval')",
            "mod = __import__('os')",
            "import importlib\nimportlib.import_module('os')",
            "open('/tmp/out.txt', 'w').write('x')",
            "open(path, 'a')",
            "from pathlib import Path\nPath('/tmp/x').write_text('evil')",
            "import shutil\nshutil.rmtree('/tmp/x')",
            "import socket\nsocket.create_connection(('127.0.0.1', 9))",
            "import urllib.request\nurllib.request.urlopen('http://example.invalid/')",
            "import os\nos.remove('/tmp/x')",
        ];
        for payload in payloads {
            let assessment = classify_python_source(payload);
            assert_eq!(
                assessment.risk,
                RiskClass::Dangerous,
                "payload must be Dangerous: {payload:?} -> {assessment:?}"
            );
            assert!(!assessment.reasons.is_empty(), "{payload:?}");
        }
    }

    #[test]
    fn python_pure_computation_is_clean_not_dangerous() {
        for payload in [
            "print('hello')",
            "x = 1 + 2 * 3\nprint(x)",
            "data = open('/tmp/notes.txt').read()\nprint(len(data))",
            "name = 'eval'\nprint(name)",
            "def f():\n    return sorted([3, 1, 2])\nprint(f())",
        ] {
            let assessment = classify_python_source(payload);
            assert_eq!(
                assessment.risk,
                RiskClass::Safe,
                "pure payload must be Safe (Ask tier, not Dangerous): {payload:?} -> {assessment:?}"
            );
        }
    }

    #[test]
    fn python_decision_never_silently_allows_unattended() {
        let clean = classify_python_source("print(1 + 2)");
        let dangerous = classify_python_source("import subprocess\nsubprocess.run(['ls'])");
        let unattended = ApprovalPolicy {
            unattended: true,
            ..Default::default()
        };
        assert_eq!(
            decide_python_source("print(1 + 2)", &clean, &unattended),
            ApprovalDecision::Deny
        );
        assert_eq!(
            decide_python_source(
                "import subprocess\nsubprocess.run(['ls'])",
                &dangerous,
                &unattended
            ),
            ApprovalDecision::Deny
        );
        let interactive = ApprovalPolicy::default();
        assert_eq!(
            decide_python_source("print(1 + 2)", &clean, &interactive),
            ApprovalDecision::Ask,
            "clean python prompts interactively"
        );
        assert_eq!(
            decide_python_source(
                "import subprocess\nsubprocess.run(['ls'])",
                &dangerous,
                &interactive
            ),
            ApprovalDecision::Ask
        );
        let yolo = ApprovalPolicy {
            yolo_or_off: true,
            ..Default::default()
        };
        assert_eq!(
            decide_python_source("print(1 + 2)", &clean, &yolo),
            ApprovalDecision::Allow
        );
        // Allowlist never applies to python, even interactively.
        let allowlisted = ApprovalPolicy {
            allowlist: vec!["print(1 + 2)".to_owned()],
            ..Default::default()
        };
        assert_eq!(
            decide_python_source("print(1 + 2)", &clean, &allowlisted),
            ApprovalDecision::Ask
        );
        // Deny glob wins over yolo for dangerous payloads.
        let denied = ApprovalPolicy {
            yolo_or_off: true,
            deny_globs: vec!["*subprocess*".to_owned()],
            ..Default::default()
        };
        assert_eq!(
            decide_python_source(
                "import subprocess\nsubprocess.run(['ls'])",
                &dangerous,
                &denied
            ),
            ApprovalDecision::Deny
        );
    }

    #[test]
    fn shell_allowlist_never_admits_dangerous_unattended_but_does_interactively() {
        // `rm -rf build/` classifies Dangerous; an exact operator
        // allowlist entry admits it interactively (existing
        // behavior) but must never authorize it unattended, where
        // deny wins over the allowlist.
        let command = "rm -rf build/";
        let assessment = classify_command(command);
        assert_eq!(assessment.risk, RiskClass::Dangerous, "{assessment:?}");
        let interactive = ApprovalPolicy {
            allowlist: vec![command.to_owned()],
            ..Default::default()
        };
        assert_eq!(
            decide(command, &assessment, &interactive),
            ApprovalDecision::Allow,
            "interactive allowlist admission unchanged"
        );
        let unattended = ApprovalPolicy {
            unattended: true,
            allowlist: vec![command.to_owned()],
            ..Default::default()
        };
        assert_eq!(
            decide(command, &assessment, &unattended),
            ApprovalDecision::Deny,
            "unattended deny wins over the allowlist"
        );
        // Safe commands still allow unattended (allowlist or not):
        // the strip is scoped to the Dangerous tier.
        let safe = classify_command("ls -la");
        assert_eq!(safe.risk, RiskClass::Safe, "{safe:?}");
        assert_eq!(
            decide("ls -la", &safe, &unattended),
            ApprovalDecision::Allow
        );
        // Hardline denies before the allowlist in both modes.
        let hardline = classify_command("rm -rf /");
        assert_eq!(hardline.risk, RiskClass::Hardline, "{hardline:?}");
        let hardline_allow = ApprovalPolicy {
            unattended: true,
            allowlist: vec!["rm -rf /".to_owned()],
            ..Default::default()
        };
        assert_eq!(
            decide("rm -rf /", &hardline, &hardline_allow),
            ApprovalDecision::Deny
        );
    }

    #[test]
    fn python_oversized_source_is_scan_incomplete() {
        let big = "x = 1\n".repeat(MAX_COMMAND_CHARS);
        let assessment = classify_python_source(&big);
        assert_eq!(assessment.risk, RiskClass::ScanIncomplete);
        assert_eq!(
            decide_python_source(&big, &assessment, &ApprovalPolicy::default()),
            ApprovalDecision::Ask
        );
    }
}
