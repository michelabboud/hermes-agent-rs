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
//!    commands with no shell operators outside quotes.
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
}
