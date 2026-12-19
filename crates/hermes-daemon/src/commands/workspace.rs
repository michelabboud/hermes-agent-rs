//! The project and the boards of a chat: `/diff`, `/rollback` and `/kanban`.
//!
//! **The project.** `/diff` shows what changed in the git repository that
//! holds the working directory the chat's session records. A session without
//! one has no project, and where the daemon happens to run is nobody's. The
//! words behind the command are names of files in that repository and nothing
//! else: the reading is done by
//! [`workspace_diff`](crate::dashboard_api_files::workspace_diff), without a
//! shell, and it leaves out the files that hold credentials.
//!
//! **Checkpoints.** There is no checkpoint manager, so `/rollback` says that
//! they are off, as the Python build does without one. A Git reset would
//! also throw away work no checkpoint covers, and the forks of a
//! conversation hold no files.
//!
//! **Boards.** `/kanban` reads and changes the boards the profile has,
//! through the kanban kernel. Everybody the chat admits may look. A change
//! takes an operator and, each time, a confirmation, which is kept with the
//! identity of the board it was asked about: a worker may start on the task
//! as soon as it is there. A reply tells the id, the status and the
//! description of tasks on the one board that was chosen, and no more.

use std::path::{Path, PathBuf};

use hermes_kanban::{CreateTask, KanbanDb, KanbanError, Task, TaskStatus};
use hermes_store::ReadOnlyStore;
use serde_json::{Value, json};

use super::{Command, Context, Effect};
use crate::dashboard_api_files::{
    DiffScope, WORKSPACE_DIFF_MAX_BYTES, WorkspaceDiff, WorkspaceDiffError, workspace_diff,
};
use crate::kanban_boards::{
    BoardError, BoardRef, board_lifecycle_lock, discover_boards, open_board, open_board_snapshot,
    select_board,
};
use crate::messaging::approvals::{Slash, SlashConfirmation, Snapshot};

const LOG: &str = "hermes-daemon commands";

/// The profile's transcript store.
const STATE_DB_FILE: &str = "state.db";
/// Most bytes of a `/diff` reply its summary may take, as it is shown.
const STAT_BYTES: usize = WORKSPACE_DIFF_MAX_BYTES / 4;
/// Most names of new files a reply lists, as many as the Python build.
const UNTRACKED_SHOWN: usize = 15;
/// Most of a reply about a board, in characters, as in the Python build.
const BOARD_REPLY_CHARS: usize = 3800;
/// Most of a word of the sender a reply repeats, in characters.
const ECHO_CHARS: usize = 64;
/// Most of a task's title a reply repeats, in characters.
const TITLE_CHARS: usize = 120;
/// Most of a task's body or of a reason a reply repeats, in characters.
const DETAIL_CHARS: usize = 1000;

const DIFF_NOT_OPERATOR: &str = "⛔ /diff is for operators of this bot only.";
const NO_WORKSPACE: &str = "⛔ /diff has nothing to show: this chat has no workspace. Its session does not record a \
     project directory.";
const SESSION_DIFF_OFF: &str = "Checkpoints are not enabled, so there's no session baseline.\nEnable in config.yaml:\n\
     ```\ncheckpoints:\n  enabled: true\n```\nPlain /diff still works — it uses git directly.";
const NO_CHANGES: &str = "No changes.";
const DIFF_CUT: &str = "... (truncated — name a path, or use /diff --stat for a summary)";

const ROLLBACK_NOT_OPERATOR: &str =
    "⛔ /rollback is for operators of this bot only. Nothing was changed.";
const CHECKPOINTS_OFF: &str = "Checkpoints are not enabled.\nEnable in config.yaml:\n```\ncheckpoints:\n  enabled: \
     true\n```";

const BOARD_NOT_OPERATOR: &str =
    "⛔ Only an operator of this bot can change a board. Nothing was changed.";
const BOARD_CANCELLED: &str = "🟡 /kanban cancelled. The board is unchanged.";
const BOARD_EXPIRED: &str =
    "⌛ That confirmation of /kanban is out of date. Nothing was changed. Send the command again.";
const USAGE_ERROR: &str = "⚠ /kanban usage error";
/// The help of the Python build (`hermes_cli/kanban.py` `run_slash`).
const BOARD_HELP: &str = "\
**/kanban** — manage the shared task board.

Common subcommands:
  `list` (alias `ls`)   List tasks on the current board
  `show <id>`           Task details + comments + events
  `stats`               Per-status / per-assignee counts
  `create <title>…`     Create a task (auto-subscribes you to events)
  `comment <id> <msg>`  Append a comment
  `attach <id> <path>`  Attach a local file; `attachments <id>` to list
  `complete <id>…`      Mark task(s) done
  `request-review <id>` Enter first-class review; `request-changes <id> <reason>` returns an active review to its implementer
  `block <id> [reason]` Mark blocked; `schedule <id> [reason]` parks time-delay work (with --until, the dispatcher wakes it at the deadline); `unblock <id>` to revive
  `assign <id> <profile>`  Reassign
  `boards list`         Show all boards
  `assignees`           Known profiles + counts
  `context <id>`        Full worker-context dump
  `runs <id>`           Attempt history
  `log <id>`            Worker log

Run `/kanban <subcommand> -h` for arguments. Read-only commands are safe while an agent is running.";
/// What of it this chat does.
const BOARD_HELP_HERE: &str = "In this chat: `list`, `show`, `create`, `assign` and `comment`, on another board with \
     `--board NAME` in front. Creating a task does not subscribe the chat to it. Everything else \
     is on the host: `hermes kanban --help`.";

const LIST_USAGE: &str =
    "usage: /kanban list [--assignee PROFILE] [--status STATUS] [--tenant TENANT] [--archived]";
const SHOW_USAGE: &str = "usage: /kanban show task_id";
const CREATE_USAGE: &str = "usage: /kanban create title [--body TEXT] [--assignee PROFILE] [--parent ID] [--priority N] \
     [--triage] [--idempotency-key KEY] [--max-runtime SECONDS] [--skill SKILL]";
const ASSIGN_USAGE: &str = "usage: /kanban assign task_id profile";
const COMMENT_USAGE: &str = "usage: /kanban comment [--max-len N] task_id text...";

/// Run `cmd` if it belongs to this module or answers a waiting `/kanban`;
/// `None` otherwise.
///
/// `Err` means something could not be read or saved and the command did not
/// take effect.
pub async fn dispatch(cx: &Context<'_>, cmd: &Command) -> Result<Option<Effect>, String> {
    let reply = match cmd.name.as_str() {
        "diff" => diff(cx, &cmd.args).await?,
        "rollback" if !cx.operator => ROLLBACK_NOT_OPERATOR.to_owned(),
        "rollback" => CHECKPOINTS_OFF.to_owned(),
        "kanban" => return kanban(cx, &cmd.args).await.map(Some),
        name @ ("approve" | "deny" | "always" | "cancel") => {
            return Ok(answer(cx, name).await?.map(Effect::Reply));
        }
        _ => return Ok(None),
    };
    Ok(Some(Effect::Reply(reply)))
}

/// Run blocking work off the reactor.
async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> T + Send + 'static,
) -> Result<T, String> {
    tokio::task::spawn_blocking(work)
        .await
        .map_err(|err| format!("command worker failed: {err}"))
}

/// Split `text` into words as a POSIX shell would (Python `shlex.split`).
/// Nothing in it is expanded.
fn words(text: &str) -> Result<Vec<String>, &'static str> {
    const OPEN: &str = "No closing quotation";
    let mut words = Vec::new();
    let mut word: Option<String> = None;
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        match c {
            c if c.is_whitespace() => words.extend(word.take()),
            '\'' => {
                let word = word.get_or_insert_default();
                loop {
                    match chars.next().ok_or(OPEN)? {
                        '\'' => break,
                        c => word.push(c),
                    }
                }
            }
            '"' => {
                let word = word.get_or_insert_default();
                loop {
                    match chars.next().ok_or(OPEN)? {
                        '"' => break,
                        '\\' => match chars.next().ok_or(OPEN)? {
                            c @ ('"' | '\\') => word.push(c),
                            c => word.extend(['\\', c]),
                        },
                        c => word.push(c),
                    }
                }
            }
            '\\' => word
                .get_or_insert_default()
                .push(chars.next().ok_or("No escaped character")?),
            c => word.get_or_insert_default().push(c),
        }
    }
    words.extend(word);
    Ok(words)
}

/// Whether `c` hides or reorders text, or is not text at all.
fn hidden(c: char) -> bool {
    c.is_control()
        || matches!(c,
            '\u{200b}'..='\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2060}'..='\u{2069}'
            | '\u{feff}' | '\u{fff9}'..='\u{fffc}')
}

/// `text` without the values of what looks like a credential.
fn redact(text: &str) -> String {
    let line = |line: &str| {
        // The redactor finds its place in a lowercase copy of the line, so
        // it must not see one whose copy has other lengths.
        let shifts = line
            .chars()
            .any(|c| c.to_lowercase().map(char::len_utf8).sum::<usize>() != c.len_utf8());
        if shifts && line.to_lowercase().contains("bearer ") {
            "[REDACTED]".to_owned()
        } else {
            hermes_cron::redact_script_output(line)
        }
    };
    text.lines().map(line).collect::<Vec<_>>().join("\n")
}

/// `raw` on one line of at most `max` characters, without credentials and
/// without what would make it markup or hide a part of it.
fn inline(raw: &str, max: usize) -> String {
    let visible: String = redact(raw)
        .chars()
        .filter(|c| c.is_whitespace() || !(hidden(*c) || matches!(c, '*' | '`' | '[' | ']')))
        .collect();
    let text = visible.split_whitespace().collect::<Vec<_>>().join(" ");
    match text.char_indices().nth(max) {
        Some((end, _)) => format!("{}...", &text[..end]),
        None => text,
    }
}

// ----------------------------------------------------------------- /diff

/// What `/diff` was asked for.
struct DiffRequest {
    /// `None` is everything since the session began.
    scope: Option<DiffScope>,
    stat_only: bool,
    paths: Vec<String>,
}

/// Read the words behind `/diff`. Behind `--` every word is a path.
fn diff_request(args: &str) -> Result<DiffRequest, String> {
    let mut request = DiffRequest {
        scope: Some(DiffScope::Working),
        stat_only: false,
        paths: Vec::new(),
    };
    let mut only_paths = false;
    for word in words(args)? {
        match word.to_lowercase().as_str() {
            _ if only_paths => request.paths.push(word),
            "--" => only_paths = true,
            "--stat" | "stat" => request.stat_only = true,
            "staged" | "--staged" | "cached" | "--cached" => {
                request.scope = Some(DiffScope::Staged);
            }
            "all" | "--all" | "head" => request.scope = Some(DiffScope::All),
            "session" => request.scope = None,
            _ => request.paths.push(word),
        }
    }
    if let Some(option) = request.paths.iter().find(|path| path.starts_with('-')) {
        return Err(format!(
            "'{}' is neither an option of /diff nor a path it takes",
            inline(option, ECHO_CHARS)
        ));
    }
    Ok(request)
}

async fn diff(cx: &Context<'_>, args: &str) -> Result<String, String> {
    if !cx.operator {
        return Ok(DIFF_NOT_OPERATOR.to_owned());
    }
    let request = match diff_request(args) {
        Ok(request) => request,
        Err(why) => {
            return Ok(format!(
                "⛔ {why}.\nUsage: /diff [staged|all|session] [--stat] [--] [path...]"
            ));
        }
    };
    let Some(workspace) = workspace(cx).await? else {
        return Ok(NO_WORKSPACE.to_owned());
    };
    let Some(scope) = request.scope else {
        return Ok(SESSION_DIFF_OFF.to_owned());
    };
    let found = blocking(move || {
        workspace_diff(&workspace, scope, &request.paths, !request.stat_only)
            .map(|found| show(&found))
    })
    .await?;
    Ok(found.unwrap_or_else(|why| match why {
        WorkspaceDiffError::Gone => {
            "⛔ The workspace of this chat is no longer there.".to_owned()
        }
        WorkspaceDiffError::NotARepository => "Not a git repository.".to_owned(),
        WorkspaceDiffError::Path(reason) => format!("⛔ {reason}."),
        WorkspaceDiffError::Unavailable => "git is not installed or not on PATH.".to_owned(),
        WorkspaceDiffError::TimedOut => "git diff timed out.".to_owned(),
        WorkspaceDiffError::TooMany => {
            "Too many files changed to show them all. Name a path: /diff <path>".to_owned()
        }
        WorkspaceDiffError::Unsafe => {
            "⛔ git could not be run safely for this repository: its own settings point elsewhere or \
             name programs that cannot be switched off."
                .to_owned()
        }
        WorkspaceDiffError::Failed => {
            "⚠️ git could not show the changes. The reason is in the daemon's log.".to_owned()
        }
    }))
}

/// The directory the chat's session records as its own.
async fn workspace(cx: &Context<'_>) -> Result<Option<PathBuf>, String> {
    let (path, sid) = (cx.profile.home.join(STATE_DB_FILE), cx.sid.to_owned());
    let cwd = blocking(move || {
        let exists = path
            .try_exists()
            .map_err(|err| format!("session store: {err}"))?;
        if !exists {
            return Ok(None);
        }
        ReadOnlyStore::open_read_only(&path)
            .and_then(|store| {
                store.with_connection(|conn| {
                    Ok(conn.query_row(
                        "SELECT (SELECT cwd FROM sessions WHERE id = ?1)",
                        [sid],
                        |row| row.get::<_, Option<String>>(0),
                    )?)
                })
            })
            .map_err(|err| format!("session store: {err}"))
    })
    .await??;
    // A relative path would be taken from where the daemon runs.
    Ok(cwd.map(PathBuf::from).filter(|path| path.is_absolute()))
}

/// `text` as the content of a code block: it cannot end the block, and what
/// would be invisible in it is marked.
fn block(text: &str) -> String {
    redact(text)
        .replace("```", "`\u{fffd}`\u{fffd}`")
        .chars()
        .map(|c| match c {
            '\n' | '\t' => c,
            c if hidden(c) => '\u{fffd}',
            c => c,
        })
        .collect()
}

/// The whole lines at the start of `text` that fit in `room` bytes, and
/// whether that leaves some out.
fn fit(text: &str, room: usize) -> (&str, bool) {
    if text.len() <= room {
        return (text, false);
    }
    // A line that ends right behind the room still fits.
    let end = text.as_bytes()[..=room].iter().rposition(|b| *b == b'\n');
    (&text[..end.unwrap_or(0)], true)
}

/// The reply for `found`, at most [`WORKSPACE_DIFF_MAX_BYTES`] long.
fn show(found: &WorkspaceDiff) -> String {
    let mut parts = Vec::new();
    // Escaping makes text longer, so its size only counts from here on.
    let stat = block(found.stat.trim());
    let (stat, stat_cut) = fit(&stat, STAT_BYTES);
    let mut cut = found.truncated || stat_cut;
    if !stat.is_empty() {
        parts.push(format!("```\n{stat}\n```"));
    }
    if !found.untracked.is_empty() {
        let mut names: Vec<String> = found
            .untracked
            .iter()
            .take(UNTRACKED_SHOWN)
            .map(|name| format!("+ {}", inline(name, TITLE_CHARS)))
            .collect();
        if let Some(more) = found.untracked.len().checked_sub(UNTRACKED_SHOWN + 1) {
            names.push(format!("... and {} more", more + 1));
        }
        parts.push(format!("**Untracked:**\n```\n{}\n```", names.join("\n")));
    }
    if found.withheld > 0 {
        parts.push(format!(
            "🔒 {} changed file(s) not shown: they can hold credentials, or their names are not \
             text.",
            found.withheld
        ));
    }
    if found.omitted > 0 {
        parts.push(format!(
            "{} more changed file(s) left out. Name a path to see them.",
            found.omitted
        ));
    }
    let mut text = parts.join("\n\n");
    let patch = block(found.patch.trim_end());
    if patch.is_empty() {
        if cut {
            text.push_str(&format!("\n\n{DIFF_CUT}"));
        }
        return if text.is_empty() {
            NO_CHANGES.to_owned()
        } else {
            text
        };
    }
    if !text.is_empty() {
        text.push_str("\n\n");
    }
    text.push_str("```diff\n");
    // The end is there in any case: the note and the fence.
    let end = DIFF_CUT.len() + "\n\n```".len();
    let room = WORKSPACE_DIFF_MAX_BYTES.saturating_sub(text.len() + end);
    let (patch, patch_cut) = fit(&patch, room);
    cut |= patch_cut;
    for line in [patch, if cut { DIFF_CUT } else { "" }] {
        if !line.is_empty() {
            text.push_str(line);
            text.push('\n');
        }
    }
    text.push_str("```");
    text
}

// --------------------------------------------------------------- /kanban

/// What `/kanban` was asked to do.
#[derive(Debug)]
enum Verb {
    List {
        status: Option<TaskStatus>,
        assignee: Option<String>,
        tenant: Option<String>,
        archived: bool,
    },
    Show(String),
    Create(Box<CreateTask>),
    Assign {
        id: String,
        /// `None` takes the task from whoever has it.
        profile: Option<String>,
    },
    Comment {
        id: String,
        text: String,
    },
}

impl Verb {
    fn name(&self) -> &'static str {
        match self {
            Self::List { .. } => "list",
            Self::Show(_) => "show",
            Self::Create(_) => "create",
            Self::Assign { .. } => "assign",
            Self::Comment { .. } => "comment",
        }
    }

    fn changes(&self) -> bool {
        !matches!(self, Self::List { .. } | Self::Show(_))
    }
}

/// The words behind a verb.
#[derive(Default)]
struct Words {
    plain: Vec<String>,
    /// Options and their values, which are empty for a flag.
    options: Vec<(&'static str, String)>,
}

impl Words {
    /// Sort `words` into the options among `flags` and `valued`, and the
    /// rest. Behind `--` nothing is an option.
    fn sort(
        words: &[String],
        flags: &[&'static str],
        valued: &[&'static str],
    ) -> Result<Self, String> {
        let mut sorted = Self::default();
        let mut words = words.iter();
        while let Some(word) = words.next() {
            if word == "--" {
                sorted.plain.extend(words.cloned());
                break;
            }
            if word.len() < 2 || !word.starts_with('-') {
                sorted.plain.push(word.clone());
                continue;
            }
            let (name, value) = match word.split_once('=') {
                Some((name, value)) => (name, Some(value.to_owned())),
                None => (word.as_str(), None),
            };
            if let Some(flag) = flags.iter().find(|flag| **flag == name) {
                if value.is_some() {
                    return Err(format!("argument {flag}: takes no value"));
                }
                sorted.options.push((*flag, String::new()));
            } else if let Some(option) = valued.iter().find(|option| **option == name) {
                let value = value
                    .or_else(|| words.next().cloned())
                    .ok_or_else(|| format!("argument {option}: expected one argument"))?;
                sorted.options.push((*option, value));
            } else {
                return Err(format!(
                    "unrecognized arguments: {}",
                    inline(word, ECHO_CHARS)
                ));
            }
        }
        Ok(sorted)
    }

    /// The last value given for `option`.
    fn value(&self, option: &str) -> Option<String> {
        self.values(option).pop()
    }

    fn values(&self, option: &str) -> Vec<String> {
        let given = self.options.iter().filter(|(name, _)| *name == option);
        given.map(|(_, value)| value.clone()).collect()
    }

    fn has(&self, flag: &str) -> bool {
        self.options.iter().any(|(name, _)| *name == flag)
    }

    fn number(&self, option: &str) -> Result<Option<i64>, String> {
        let parse = |value: String| {
            value.parse().map_err(|_| {
                format!(
                    "argument {option}: invalid int value: '{}'",
                    inline(&value, ECHO_CHARS)
                )
            })
        };
        self.value(option).map(parse).transpose()
    }

    /// Exactly the plain words `names` stands for.
    fn exactly<const N: usize>(self, names: [&str; N]) -> Result<[String; N], String> {
        if let Some(extra) = self.plain.get(N) {
            return Err(format!(
                "unrecognized arguments: {}",
                inline(extra, ECHO_CHARS)
            ));
        }
        self.plain
            .try_into()
            .map_err(|given: Vec<String>| missing(&names[given.len()..]))
    }
}

fn missing(names: &[&str]) -> String {
    format!("the following arguments are required: {}", names.join(", "))
}

/// Reads the words behind a verb, for a sender.
type ReadVerb = fn(&[String], &str) -> Result<Verb, String>;

/// Read `words`, a verb and what belongs to it; `sender` becomes the author
/// of what it writes. `Err` is the reply for what cannot be read.
fn verb(words: &[String], sender: &str) -> Result<Verb, String> {
    let unknown = || format!("{USAGE_ERROR}\n{BOARD_HELP}\n\n{BOARD_HELP_HERE}");
    let (name, rest) = words.split_first().ok_or_else(unknown)?;
    let (usage, read): (_, ReadVerb) = match name.as_str() {
        "list" | "ls" => (LIST_USAGE, |words, _| list_verb(words)),
        "show" => (SHOW_USAGE, |words, _| {
            let [id] = Words::sort(words, &[], &[])?.exactly(["task_id"])?;
            Ok(Verb::Show(id))
        }),
        "create" => (CREATE_USAGE, create_verb),
        "assign" => (ASSIGN_USAGE, |words, _| {
            let [id, profile] = Words::sort(words, &[], &[])?.exactly(["task_id", "profile"])?;
            let profile = Some(profile).filter(|profile| profile != "none");
            Ok(Verb::Assign { id, profile })
        }),
        "comment" => (COMMENT_USAGE, |words, _| comment_verb(words)),
        _ => return Err(unknown()),
    };
    if rest.iter().any(|word| word == "-h" || word == "--help") {
        return Err(usage.to_owned());
    }
    read(rest, sender).map_err(|why| format!("{USAGE_ERROR}\n{usage}\n{why}"))
}

fn list_verb(words: &[String]) -> Result<Verb, String> {
    let words = Words::sort(
        words,
        &["--archived"],
        &["--assignee", "--status", "--tenant"],
    )?;
    let status = words.value("--status").map(|status| {
        TaskStatus::from_db_str(&status).ok_or_else(|| {
            format!(
                "argument --status: invalid choice: '{}' (triage, todo, ready, running, blocked, \
                 review, done, archived, scheduled)",
                inline(&status, ECHO_CHARS)
            )
        })
    });
    let verb = Verb::List {
        status: status.transpose()?,
        assignee: words.value("--assignee"),
        tenant: words.value("--tenant"),
        archived: words.has("--archived"),
    };
    words.exactly([])?;
    Ok(verb)
}

/// Who wrote something is who sent it, not what they say.
fn no_author(words: &Words, option: &str) -> Result<(), String> {
    if words.has(option) {
        return Err(format!(
            "argument {option}: the author is always the sender"
        ));
    }
    Ok(())
}

fn create_verb(words: &[String], sender: &str) -> Result<Verb, String> {
    const UNRESOLVED: [&str; 3] = ["--project", "--branch", "--workspace"];
    let words = Words::sort(
        words,
        &["--triage"],
        &[
            "--body",
            "--assignee",
            "--parent",
            "--priority",
            "--idempotency-key",
            "--max-runtime",
            "--skill",
            "--created-by",
            UNRESOLVED[0],
            UNRESOLVED[1],
            UNRESOLVED[2],
        ],
    )?;
    if let Some(option) = UNRESOLVED.iter().find(|option| words.has(option)) {
        return Err(format!(
            "argument {option}: needs project/workspace resolution, which is not wired in this \
             build"
        ));
    }
    no_author(&words, "--created-by")?;
    let max_runtime_seconds = words.number("--max-runtime")?;
    if max_runtime_seconds.is_some_and(|seconds| seconds <= 0) {
        return Err("argument --max-runtime: must be more than 0 seconds".to_owned());
    }
    let skills = words.values("--skill");
    let spec = CreateTask {
        body: words.value("--body"),
        assignee: words.value("--assignee"),
        created_by: Some(sender.to_owned()),
        priority: words.number("--priority")?.unwrap_or(0),
        parents: words.values("--parent"),
        triage: words.has("--triage"),
        idempotency_key: words.value("--idempotency-key"),
        max_runtime_seconds,
        skills: (!skills.is_empty()).then_some(skills),
        // Nobody quotes a title on a phone.
        title: words.plain.join(" "),
        ..CreateTask::default()
    };
    if spec.title.trim().is_empty() {
        return Err(missing(&["title"]));
    }
    Ok(Verb::Create(Box::new(spec)))
}

fn comment_verb(words: &[String]) -> Result<Verb, String> {
    let words = Words::sort(words, &[], &["--max-len", "--author"])?;
    no_author(&words, "--author")?;
    let most = match words.number("--max-len")? {
        None => usize::MAX,
        Some(most) => usize::try_from(most)
            .ok()
            .filter(|most| *most > 0)
            .ok_or("argument --max-len: must be more than 0")?,
    };
    let Some((id, text)) = words.plain.split_first() else {
        return Err(missing(&["task_id", "text"]));
    };
    let text: String = text.join(" ").chars().take(most).collect();
    if text.trim().is_empty() {
        return Err(missing(&["text"]));
    }
    Ok(Verb::Comment {
        id: id.clone(),
        text,
    })
}

/// Why a board did not do what it was asked to.
#[derive(Debug)]
enum Fault {
    /// It was asked for something that cannot be done; this is the reply.
    Refused(String),
    /// Somebody else holds it. The same may work in a moment.
    Busy,
    /// It cannot be read or written. The cause is in the log.
    Broken(String),
}

impl From<BoardError> for Fault {
    fn from(err: BoardError) -> Self {
        match err {
            BoardError::Busy => Self::Busy,
            BoardError::Storage => Self::Broken("the board cannot be used".to_owned()),
            // The name comes from the sender.
            err => Self::Refused(format!("⚠ {}.", inline(&err.to_string(), DETAIL_CHARS))),
        }
    }
}

impl From<KanbanError> for Fault {
    fn from(err: KanbanError) -> Self {
        match err {
            KanbanError::WriteBusy { .. } => Self::Busy,
            KanbanError::InvalidInput(why) => {
                Self::Refused(format!("⚠ {}.", inline(&why, DETAIL_CHARS)))
            }
            err @ KanbanError::UnknownParent { .. } => {
                Self::Refused(format!("⚠ {}.", inline(&err.to_string(), DETAIL_CHARS)))
            }
            err => {
                eprintln!("{LOG}: /kanban: {err}");
                Self::Broken("the board cannot be read or written".to_owned())
            }
        }
    }
}

impl Fault {
    /// The reply for it, or the error of the command.
    fn reply(self) -> Result<String, String> {
        match self {
            Self::Refused(why) => Ok(why),
            Self::Busy => Ok(
                "⏳ The board is busy with another change. Nothing was changed. Try again in a \
                 moment."
                    .to_owned(),
            ),
            Self::Broken(why) => Err(why),
        }
    }
}

/// Run `work` on the board `name` of the profile at `home`, or on the
/// current one, while no board can be made, replaced or removed. Only a
/// board that is found by listing the profile's own is used.
fn on_board<T>(
    home: &Path,
    name: Option<&str>,
    work: impl FnOnce(&BoardRef) -> Result<T, Fault>,
) -> Result<T, Fault> {
    board_lifecycle_lock(home)?.with_shared(|| {
        let slug = select_board(home, name)?.slug;
        let board = discover_boards(home, false)?
            .into_iter()
            .find(|board| board.slug == slug)
            .ok_or(BoardError::Missing(slug))?;
        work(&board)
    })?
}

fn no_task(id: &str, board: &BoardRef) -> Fault {
    Fault::Refused(format!(
        "No task '{}' on board '{}'.",
        inline(id, ECHO_CHARS),
        board.slug
    ))
}

/// The identity of the database behind a board.
fn identity(db: &KanbanDb) -> Result<String, Fault> {
    // Its message names the file.
    db.board_identity().map_err(|err| {
        eprintln!("{LOG}: /kanban: {err}");
        Fault::Broken("the board cannot be identified".to_owned())
    })
}

async fn kanban(cx: &Context<'_>, args: &str) -> Result<Effect, String> {
    let reply = |text: String| Ok(Effect::Reply(text));
    let mut words = match words(args) {
        Ok(words) => words,
        Err(why) => return reply(format!("{USAGE_ERROR}\n{why}")),
    };
    let mut name = None;
    loop {
        match words.first().map(String::as_str) {
            Some("--board") => {
                words.remove(0);
                name = Some(if words.is_empty() {
                    String::new()
                } else {
                    words.remove(0)
                });
            }
            Some(word) if word.starts_with("--board=") => {
                name = Some(word["--board=".len()..].to_owned());
                words.remove(0);
            }
            _ => break,
        }
    }
    // A blank name would be taken for the current board.
    if name.as_ref().is_some_and(|name| name.trim().is_empty()) {
        return reply(format!(
            "{USAGE_ERROR}\nargument --board: expected one argument"
        ));
    }
    if matches!(
        words.first().map(String::as_str),
        None | Some("help" | "--help" | "-h" | "?")
    ) {
        return reply(format!("{BOARD_HELP}\n\n{BOARD_HELP_HERE}"));
    }
    let sender = sender(cx);
    let verb = match verb(&words, &sender) {
        Ok(verb) => verb,
        Err(usage) => return reply(usage),
    };
    if verb.changes() && !cx.operator {
        return reply(BOARD_NOT_OPERATOR.to_owned());
    }
    let (home, now, confirmed) = (cx.profile.home.clone(), cx.now, cx.confirmed);
    if verb.changes() && !confirmed {
        let asked =
            blocking(move || on_board(&home, name.as_deref(), |board| ask(board, &verb, &words)));
        return match asked.await? {
            Ok((question, pinned)) => {
                cx.requests.ask_slash(SlashConfirmation {
                    at: snapshot(cx),
                    command: pinned,
                    asked: cx.now,
                });
                Ok(Effect::Confirm(question))
            }
            Err(fault) => fault.reply().map(Effect::Reply),
        };
    }
    let done = blocking(move || {
        on_board(&home, name.as_deref(), |board| {
            if verb.changes() {
                change(board, &open_board(board)?, &verb, &sender, now)
            } else {
                look(board, &verb)
            }
        })
    });
    done.await?.or_else(Fault::reply).map(Effect::Reply)
}

/// The name under which the sender writes to a board.
fn sender(cx: &Context<'_>) -> String {
    format!("{}:{}", cx.event.msg.platform, cx.event.msg.user_id)
}

/// The sender and the moment a command or an answer belongs to.
fn snapshot(cx: &Context<'_>) -> Snapshot {
    Snapshot {
        k: cx.key.to_owned(),
        sid: cx.sid.to_owned(),
        generation: cx.generation,
        actor: cx.event.msg.user_id.clone(),
    }
}

/// The id, the status and the title of `task`.
fn line(task: &Task) -> String {
    format!(
        "• `{}` {} — {}",
        inline(&task.id, ECHO_CHARS),
        task.status,
        inline(&task.title, TITLE_CHARS)
    )
}

/// Answer a [`Verb`] that changes nothing. The default board need not exist
/// yet, and looking at it does not make it.
fn look(board: &BoardRef, verb: &Verb) -> Result<String, Fault> {
    let db = open_board_snapshot(board)?;
    match verb {
        Verb::List {
            status,
            assignee,
            tenant,
            archived,
        } => {
            let mut tasks = match &db {
                Some(db) => db.list_tasks(*status, None)?,
                None => Vec::new(),
            };
            tasks.retain(|task| {
                (*archived || status.is_some() || task.status != TaskStatus::Archived)
                    && (assignee.is_none() || task.assignee == *assignee)
                    && (tenant.is_none() || task.tenant == *tenant)
            });
            Ok(list(board, &tasks))
        }
        Verb::Show(id) => {
            let db = db.ok_or_else(|| no_task(id, board))?;
            let task = db.get_task(id)?.ok_or_else(|| no_task(id, board))?;
            let mut lines = vec![
                format!(
                    "`{}` on board `{}`",
                    inline(&task.id, ECHO_CHARS),
                    board.slug
                ),
                format!("Status: {}", task.status),
                inline(&task.title, TITLE_CHARS),
            ];
            let body = inline(task.body.as_deref().unwrap_or_default(), DETAIL_CHARS);
            if !body.is_empty() {
                lines.push(body);
            }
            lines.push(format!("Comments: {}", db.list_comments(id)?.len()));
            Ok(lines.join("\n"))
        }
        Verb::Create(_) | Verb::Assign { .. } | Verb::Comment { .. } => Err(Fault::Broken(
            "a change of a board was taken for a look at it".to_owned(),
        )),
    }
}

fn list(board: &BoardRef, tasks: &[Task]) -> String {
    if tasks.is_empty() {
        return format!("**Board `{}`**: no tasks.", board.slug);
    }
    let mut text = format!("**Board `{}`**: {} task(s)", board.slug, tasks.len());
    let mut used = text.chars().count();
    for (index, task) in tasks.iter().enumerate() {
        let line = line(task);
        used += line.chars().count() + 1;
        if used > BOARD_REPLY_CHARS {
            text.push_str(&format!(
                "\n… and {} more task(s). Narrow it with --status or --assignee.",
                tasks.len() - index
            ));
            break;
        }
        text.push('\n');
        text.push_str(&line);
    }
    text
}

/// The question before the change `verb` of `board`, read from `words`, and
/// the command to keep with it. Nothing is written, and what is bound to
/// fail is refused now.
fn ask(board: &BoardRef, verb: &Verb, words: &[String]) -> Result<(String, Command), Fault> {
    let db = open_board_snapshot(board)?;
    let about = |id: &String| -> Result<String, Fault> {
        let task = match &db {
            Some(db) => db.get_task(id)?,
            None => None,
        };
        task.map(|task| line(&task))
            .ok_or_else(|| no_task(id, board))
    };
    let detail = match verb {
        Verb::Create(spec) => {
            if let Some(db) = &db {
                db.dry_run_create_task(spec, None)?;
            }
            let mut lines = vec![
                format!("This creates a task on board `{}`:", board.slug),
                inline(&spec.title, DETAIL_CHARS),
            ];
            if let Some(body) = &spec.body {
                lines.push(inline(body, DETAIL_CHARS));
            }
            if let Some(assignee) = &spec.assignee {
                lines.push(format!(
                    "Assigned to {}, who may start on it at once.",
                    inline(assignee, ECHO_CHARS)
                ));
            }
            lines.join("\n")
        }
        Verb::Assign { id, profile } => {
            let task = about(id)?;
            match profile {
                Some(profile) => format!(
                    "This assigns a task on board `{}` to {}, who may start on it at once:\n{task}",
                    board.slug,
                    inline(profile, ECHO_CHARS)
                ),
                None => format!(
                    "This takes a task on board `{}` from whoever has it:\n{task}",
                    board.slug
                ),
            }
        }
        Verb::Comment { id, text } => format!(
            "This adds a comment to a task on board `{}`:\n{}\n{}",
            board.slug,
            about(id)?,
            inline(text, DETAIL_CHARS)
        ),
        Verb::List { .. } | Verb::Show(_) => {
            return Err(Fault::Broken(
                "a look at a board needs no confirmation".to_owned(),
            ));
        }
    };
    let identity = db.as_ref().map(identity).transpose()?;
    let pinned = Command {
        name: "kanban".to_owned(),
        args: json!({ "board": board.slug, "identity": identity, "words": words }).to_string(),
    };
    let question = format!(
        "⚠️ **Confirm /kanban {}**\n\n{detail}\n\nChoose:\n• **Approve Once** — change the board\n• \
         **Cancel** — leave the board unchanged\n\n_Text fallback: reply `/approve` or `/cancel`._",
        verb.name()
    );
    Ok((question, pinned))
}

/// Make the change `verb` in the name of `sender`.
fn change(
    board: &BoardRef,
    db: &KanbanDb,
    verb: &Verb,
    sender: &str,
    now: i64,
) -> Result<String, Fault> {
    let (what, task) = match verb {
        Verb::Create(spec) => {
            let known = db.dry_run_create_task(spec, None)?.existing_task_id;
            let task = db.create_task(spec, now)?;
            let what = if known.as_ref() == Some(&task.id) {
                "Already there, under the same --idempotency-key,"
            } else {
                "✅ Created"
            };
            (what, task)
        }
        Verb::Assign { id, profile } => {
            if !db.assign_task(id, profile.as_deref(), now)? {
                return Err(no_task(id, board));
            }
            let task = db.get_task(id)?.ok_or_else(|| no_task(id, board))?;
            let what = match profile {
                Some(_) => "✅ Assigned",
                None => "✅ Unassigned",
            };
            (what, task)
        }
        Verb::Comment { id, text } => {
            let task = db.get_task(id)?.ok_or_else(|| no_task(id, board))?;
            db.add_comment(id, sender, text, now)?;
            ("✅ Commented", task)
        }
        Verb::List { .. } | Verb::Show(_) => return look(board, verb),
    };
    Ok(format!(
        "{what} on board `{}`:\n{}",
        board.slug,
        line(&task)
    ))
}

/// Carry out or drop the change of a board this sender was asked to
/// confirm. `None` when there is none, so that the answer can be for
/// something else.
async fn answer(cx: &Context<'_>, name: &str) -> Result<Option<String>, String> {
    let shared = matches!(name, "approve" | "deny");
    let refused = matches!(name, "deny" | "cancel");
    let found = cx
        .requests
        .take_slash(&snapshot(cx), cx.now, shared, |command| {
            command.name == "kanban"
        });
    let confirmation = match found {
        Slash::Absent => return Ok(None),
        Slash::Ambiguous => {
            return Ok(Some(format!(
                "Both /kanban and a tool approval are waiting for you, so `/{name}` could mean \
                 either. Nothing was changed. `/cancel` drops /kanban and keeps the tool approval."
            )));
        }
        // Cancelling is safe whatever has happened since.
        Slash::Taken(_) | Slash::Stale(_) if refused => {
            return Ok(Some(BOARD_CANCELLED.to_owned()));
        }
        Slash::Stale(_) => return Ok(Some(BOARD_EXPIRED.to_owned())),
        // Asked as an operator, but that may have been taken back since.
        Slash::Taken(_) if !cx.operator => return Ok(Some(BOARD_NOT_OPERATOR.to_owned())),
        Slash::Taken(confirmation) => confirmation,
    };
    let Some((slug, pinned, words)) = unpin(&confirmation.command.args) else {
        return Ok(Some(BOARD_EXPIRED.to_owned()));
    };
    let (home, sender, now) = (cx.profile.home.clone(), sender(cx), cx.now);
    let done = blocking(move || {
        let verb = verb(&words, &sender).map_err(Fault::Refused)?;
        on_board(&home, Some(&slug), |board| {
            let db = open_board(board)?;
            // A default board nobody had used yet has no identity to keep.
            if pinned.is_some_and(|pinned| identity(&db).ok() != Some(pinned)) {
                return Err(Fault::Refused(format!(
                    "⌛ Board `{}` was replaced since you were asked. Nothing was changed.",
                    board.slug
                )));
            }
            change(board, &db, &verb, &sender, now)
        })
    })
    .await?;
    match done {
        Ok(mut reply) => {
            if name == "always" {
                reply
                    .push_str("\nEvery change of a board is confirmed, so /kanban will ask again.");
            }
            Ok(Some(reply))
        }
        Err(fault) => {
            if !matches!(fault, Fault::Refused(_)) {
                cx.requests.retry_slash(confirmation);
            }
            fault.reply().map(Some)
        }
    }
}

/// The board, its identity and the words [`ask`] kept with a question.
fn unpin(args: &str) -> Option<(String, Option<String>, Vec<String>)> {
    let pinned: Value = serde_json::from_str(args).ok()?;
    let identity = match &pinned["identity"] {
        Value::Null => None,
        identity => Some(identity.as_str()?.to_owned()),
    };
    let words = pinned["words"].as_array()?.iter();
    Some((
        pinned["board"].as_str()?.to_owned(),
        identity,
        words
            .map(|word| word.as_str().map(str::to_owned))
            .collect::<Option<_>>()?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::path::Path;
    use std::process::Stdio;
    use std::sync::Arc;

    use hermes_agent::turn_factory::{ProcessEnvSnapshot, ProfileSecrets};
    use hermes_contracts::{EnsureSessionRequest, SessionId};
    use hermes_gateway::{AdapterRegistry, Event, InboundMessage, Kind};
    use hermes_kanban::{CreateTask, KanbanDb, TaskStatus};
    use hermes_store::StoreHolder;
    use hermes_store::messaging::Mailbox;
    use serde_json::{Value, json};

    use crate::commands::parse;
    use crate::cron_ticker::ProfileInfo;
    use crate::messaging::approvals::{Requests, SLASH_CONFIRM_SECONDS};
    use crate::messaging::busy::Live;
    use crate::state::RuntimeState;

    /// 2023-11-14 22:13:20 UTC.
    const NOW: i64 = 1_700_000_000;
    const CHAT: &str = "-100A";
    const TOPIC: &str = "9";
    const CAP: usize = 16 * 1024;

    /// A profile with one chat. `project` is a directory of its own.
    struct Rig {
        home: tempfile::TempDir,
        project: tempfile::TempDir,
        profile: ProfileInfo,
        secrets: ProfileSecrets,
        config: Value,
        mailbox: Mailbox,
        state: Arc<RuntimeState>,
        registry: AdapterRegistry,
        live: Live,
        requests: Requests,
        operator: bool,
        user: &'static str,
        now: i64,
        generation: u64,
    }

    fn rig() -> Rig {
        let home = tempfile::tempdir().unwrap();
        let env = ProcessEnvSnapshot::from_vars(std::iter::empty::<(&str, &str)>());
        Rig {
            profile: ProfileInfo {
                name: "default".to_owned(),
                home: home.path().to_path_buf(),
                root: home.path().to_path_buf(),
                python_root: None,
            },
            secrets: ProfileSecrets::load(&env, home.path(), None),
            config: json!({}),
            mailbox: Mailbox::open(home.path()).unwrap(),
            state: Arc::new(RuntimeState::new(1, home.path().to_path_buf())),
            registry: AdapterRegistry::new(),
            live: Live::new(0.0),
            requests: Requests::new(),
            project: tempfile::tempdir().unwrap(),
            operator: true,
            user: "42",
            now: NOW,
            generation: 0,
            home,
        }
    }

    impl Rig {
        fn key(&self) -> String {
            json!(["telegram", "main", CHAT, "group", TOPIC, null]).to_string()
        }

        fn sid(&self) -> String {
            let sid = self.mailbox.route(&self.key(), false).unwrap();
            sid.as_str().to_owned()
        }

        async fn run(&self, text: &str) -> Result<Option<Effect>, String> {
            let mut event = Event::legacy(InboundMessage {
                platform: "telegram".to_owned(),
                chat_id: CHAT.to_owned(),
                user_id: self.user.to_owned(),
                text: text.to_owned(),
                message_id: Some("m1".to_owned()),
                timestamp: self.now as f64,
            });
            event.route.kind = Kind::Group;
            event.route.thread = Some(TOPIC.to_owned());
            let (key, sid) = (self.key(), self.sid());
            let cx = Context {
                profile: &self.profile,
                secrets: &self.secrets,
                config: &self.config,
                event: &event,
                key: &key,
                sid: &sid,
                generation: self.generation,
                mailbox: &self.mailbox,
                state: &self.state,
                registry: &self.registry,
                live: &self.live,
                requests: &self.requests,
                account: "main",
                now: self.now,
                busy: false,
                operator: self.operator,
                confirmed: false,
            };
            dispatch(&cx, &parse(text).expect("a command")).await
        }

        async fn reply(&self, text: &str) -> String {
            match self.run(text).await {
                Ok(Some(Effect::Reply(reply))) => reply,
                other => panic!("{text}: expected a reply, got {other:?}"),
            }
        }

        async fn asks(&self, text: &str) -> String {
            match self.run(text).await {
                Ok(Some(Effect::Confirm(question))) => question,
                other => panic!("{text}: expected a question, got {other:?}"),
            }
        }

        /// Record `cwd` as the working directory of the chat's session.
        fn work_in(&self, cwd: &Path) {
            let store = StoreHolder::open_own_db(&self.home.path().join("state.db")).unwrap();
            let request = EnsureSessionRequest {
                session_id: SessionId::new(self.sid()),
                source: "telegram".to_owned(),
                parent_session_id: None,
                model: None,
                user_id: None,
                session_key: None,
            };
            store.ensure_session_with_cwd(&request, Some(cwd)).unwrap();
        }

        fn write(&self, rel: &str, text: &str) {
            let path = self.project.path().join(rel);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        }

        fn git(&self, args: &[&str]) {
            let status = std::process::Command::new("git")
                .arg("-C")
                .arg(self.project.path())
                .args(args)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .env("GIT_CONFIG_GLOBAL", "/dev/null")
                .env("GIT_CONFIG_SYSTEM", "/dev/null")
                .env("GIT_AUTHOR_NAME", "Test")
                .env("GIT_AUTHOR_EMAIL", "test@example.com")
                .env("GIT_COMMITTER_NAME", "Test")
                .env("GIT_COMMITTER_EMAIL", "test@example.com")
                .status()
                .expect("these tests need git");
            assert!(status.success(), "git {args:?}");
        }

        /// A repository with `files` committed and the session in it.
        fn repo(&self, files: &[(&str, &str)]) {
            self.git(&["init", "-q"]);
            for (rel, text) in files {
                self.write(rel, text);
            }
            self.git(&["add", "-A", "-f"]);
            self.git(&["commit", "-q", "--allow-empty", "-m", "base"]);
            self.work_in(self.project.path());
        }

        /// The database of the board `slug`, which is made if there is none.
        fn board(&self, slug: &str) -> KanbanDb {
            if slug == "default" {
                return KanbanDb::open(&self.home.path().join("kanban.db")).unwrap();
            }
            let dir = self.home.path().join("kanban/boards").join(slug);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("board.json"), "{\"archived\":false}").unwrap();
            KanbanDb::open(&dir.join("kanban.db")).unwrap()
        }
    }

    fn task(db: &KanbanDb, title: &str, body: Option<&str>) -> String {
        let spec = CreateTask {
            title: title.to_owned(),
            body: body.map(str::to_owned),
            ..CreateTask::default()
        };
        db.create_task(&spec, NOW).unwrap().id
    }

    fn titles(db: &KanbanDb) -> Vec<String> {
        let tasks = db.list_tasks(None, None).unwrap();
        tasks.into_iter().map(|task| task.title).collect()
    }

    // ------------------------------------------------------------- /diff

    #[tokio::test]
    async fn workspace_diff() {
        let mut rig = rig();

        // Nobody's project: not even the daemon's own directory is shown.
        let refused = rig.reply("/diff").await;
        assert!(refused.contains("has no workspace"), "{refused}");
        assert!(!refused.contains("```"), "{refused}");

        // The store keeps the first directory a session records.
        rig.work_in(&rig.project.path().join("src"));
        rig.repo(&[("src/app.txt", "one\n"), ("notes.txt", "old\n")]);
        rig.write("src/app.txt", "two\n");
        rig.write("notes.txt", "new\n");
        let outside = tempfile::tempdir().unwrap();
        let foreign = outside.path().join("foreign.txt");
        std::fs::write(&foreign, "FOREIGN\n").unwrap();

        // Refused paths: out of the project in every way there is.
        #[cfg(unix)]
        std::os::unix::fs::symlink(&foreign, rig.project.path().join("way-out")).unwrap();
        for path in [
            "../../foreign.txt".to_owned(),
            "src/../../foreign.txt".to_owned(),
            "/etc/passwd".to_owned(),
            foreign.display().to_string(),
            rig.project.path().join("way-out").display().to_string(),
        ] {
            let refused = rig.reply(&format!("/diff {path}")).await;
            assert!(refused.starts_with("⛔"), "{path}: {refused}");
            assert!(!refused.contains("```"), "{path}: {refused}");
            assert!(!refused.contains("FOREIGN"), "{path}: {refused}");
        }

        // Refused paths: anything git could read as an option, also where
        // only paths are expected.
        let written = outside.path().join("written");
        for args in [
            format!("--output={}", written.display()),
            format!("-- --output={}", written.display()),
            "--no-index /etc/passwd /dev/null".to_owned(),
            "--ext-diff".to_owned(),
            "-R".to_owned(),
            "notes.txt -- -R".to_owned(),
        ] {
            let refused = rig.reply(&format!("/diff {args}")).await;
            assert!(refused.starts_with("⛔"), "{args}: {refused}");
            assert!(!refused.contains("```"), "{args}: {refused}");
        }
        assert!(!written.exists());

        // A path inside is taken from the session's directory, and only it
        // is shown.
        let shown = rig.reply("/diff app.txt").await;
        assert!(shown.contains("-one\n+two"), "{shown}");
        assert!(!shown.contains("notes.txt"), "{shown}");

        // The session's directory is in the project, not its limit.
        let shown = rig.reply("/diff").await;
        assert!(shown.contains("-one\n+two"), "{shown}");
        assert!(shown.contains("-old\n+new"), "{shown}");
        assert!(
            !shown.contains(&*rig.project.path().to_string_lossy()),
            "{shown}"
        );

        rig.operator = false;
        let refused = rig.reply("/diff").await;
        assert!(refused.starts_with("⛔"), "{refused}");
        assert!(!refused.contains("two"), "{refused}");
    }

    #[tokio::test]
    async fn workspace_diff_paths_are_literal() {
        let rig = rig();
        rig.repo(&[("a b.txt", "1\n"), ("other.txt", "1\n"), ("staged", "1\n")]);
        for rel in ["a b.txt", "other.txt", "staged"] {
            rig.write(rel, "2\n");
        }
        rig.write("$(touch pwned)", "shell\n");

        let shown = rig.reply("/diff \"a b.txt\"").await;
        assert!(shown.contains("a b.txt"), "{shown}");
        assert!(!shown.contains("other.txt"), "{shown}");

        // Neither a glob, nor pathspec magic, nor a shell.
        for args in ["*.txt", ":(glob)**", ":!other.txt", ":/"] {
            assert_eq!(rig.reply(&format!("/diff {args}")).await, "No changes.");
        }
        let shown = rig.reply("/diff '$(touch pwned)'").await;
        assert!(shown.contains("+shell"), "{shown}");
        assert!(!rig.project.path().join("pwned").exists());

        // After the separator a word is a file, also one that names a mode.
        let shown = rig.reply("/diff -- staged").await;
        assert!(shown.contains("-1\n+2"), "{shown}");
        assert!(!shown.contains("other.txt"), "{shown}");

        let refused = rig.reply("/diff \"a b").await;
        assert!(refused.contains("No closing quotation"), "{refused}");
    }

    #[tokio::test]
    async fn workspace_diff_modes() {
        let rig = rig();
        rig.repo(&[("a.txt", "base\n")]);
        assert_eq!(rig.reply("/diff").await, "No changes.");
        rig.write("a.txt", "index\n");
        rig.git(&["add", "a.txt"]);
        rig.write("a.txt", "tree\n");
        rig.write("fresh.txt", "brand new\n");

        let working = rig.reply("/diff").await;
        assert!(working.contains("-index\n+tree"), "{working}");
        assert!(
            working.contains("**Untracked:**\n```\n+ fresh.txt\n```"),
            "{working}"
        );
        assert!(working.contains("+brand new"), "{working}");
        for word in ["staged", "--staged", "cached", "--cached", "STAGED"] {
            let staged = rig.reply(&format!("/diff {word}")).await;
            assert!(staged.contains("-base\n+index"), "{word}: {staged}");
            assert!(!staged.contains("fresh.txt"), "{word}: {staged}");
        }
        for word in ["all", "--all", "head", "HEAD"] {
            let all = rig.reply(&format!("/diff {word}")).await;
            assert!(all.contains("-base\n+tree"), "{word}: {all}");
            assert!(all.contains("+brand new"), "{word}: {all}");
        }
        let stat = rig.reply("/diff all --stat").await;
        assert!(stat.contains("a.txt | 2 +-"), "{stat}");
        assert!(stat.contains("+ fresh.txt"), "{stat}");
        assert!(!stat.contains("+tree"), "{stat}");
        assert!(!stat.contains("brand new"), "{stat}");

        assert_eq!(
            rig.reply("/diff session").await,
            "Checkpoints are not enabled, so there's no session baseline.\nEnable in \
             config.yaml:\n```\ncheckpoints:\n  enabled: true\n```\nPlain /diff still works — it \
             uses git directly."
        );
    }

    #[tokio::test]
    async fn workspace_diff_without_a_repository() {
        let rig = rig();
        let gone = rig.project.path().join("gone");
        rig.work_in(&gone);
        let refused = rig.reply("/diff").await;
        assert!(refused.contains("no longer there"), "{refused}");
        std::fs::create_dir(&gone).unwrap();
        let refused = rig.reply("/diff").await;
        assert!(refused.contains("Not a git repository."), "{refused}");

        // Before the first commit everything staged is new.
        rig.git(&["init", "-q"]);
        rig.write("first.txt", "hello\n");
        rig.git(&["add", "-A"]);
        rig.write("first.txt", "hello again\n");
        let shown = rig.reply("/diff all").await;
        assert!(shown.contains("+hello again"), "{shown}");
    }

    #[tokio::test]
    async fn workspace_diff_withholds_credentials() {
        let rig = rig();
        rig.repo(&[
            (".env", "KEY=oldsecret1\n"),
            ("conf/config.yaml", "k: oldsecret2\n"),
            ("swap", "plain\n"),
            ("app.py", "x = 1\n"),
        ]);
        rig.write(".env", "KEY=newsecret1\n");
        rig.write("conf/config.yaml", "k: newsecret2\n");
        rig.write("deep/.ssh/id_rsa", "newsecret3\n");
        rig.write("app.py", "x = 2\nAPI_KEY = 'newsecret4'\n");
        // A file that became a directory matches as the prefix of what is
        // in it.
        std::fs::remove_file(rig.project.path().join("swap")).unwrap();
        rig.write("swap/.env", "newsecret5\n");
        rig.git(&["add", "-A", "-f"]);

        for command in ["/diff all", "/diff staged", "/diff all --stat"] {
            let shown = rig.reply(command).await;
            assert!(shown.contains("app.py"), "{shown}");
            for hidden in ["secret", ".env", "config.yaml", ".ssh", "id_rsa"] {
                assert!(!shown.contains(hidden), "{command} {hidden}: {shown}");
            }
            assert!(shown.contains("4 changed file(s) not shown"), "{shown}");
        }
        // Untracked ones too.
        rig.git(&["reset", "-q"]);
        let shown = rig.reply("/diff").await;
        for hidden in ["secret", ".env", "id_rsa"] {
            assert!(!shown.contains(hidden), "{hidden}: {shown}");
        }
        for path in [".env", "conf/config.yaml", "deep/.ssh/id_rsa"] {
            let refused = rig.reply(&format!("/diff {path}")).await;
            assert!(refused.starts_with("⛔"), "{refused}");
            assert!(!refused.contains("secret1"), "{refused}");
        }
    }

    #[tokio::test]
    async fn workspace_diff_is_bounded() {
        let rig = rig();
        rig.repo(&[("big.txt", "x\n"), ("wide.txt", "x\n")]);
        rig.write("big.txt", &"```\u{202e}é line\n".repeat(200_000));
        rig.write("wide.txt", &"w".repeat(3_000_000));
        let shown = rig.reply("/diff").await;
        assert!(shown.len() <= CAP, "{}", shown.len());
        assert!(shown.len() > CAP / 2, "{}", shown.len());
        assert!(shown.contains("(truncated"), "{shown}");
        // The content cannot end the block it is in, nor reorder the text.
        assert_eq!(shown.matches("```").count(), 4);
        assert!(shown.ends_with("\n```"));
        assert!(!shown.contains('\u{202e}'));

        // Many names are bounded as well, and counted.
        for n in 0..400 {
            rig.write(&format!("many/{n:03}-{}.txt", "n".repeat(150)), "x\n");
        }
        rig.git(&["checkout", "-q", "--", "."]);
        let shown = rig.reply("/diff --stat").await;
        assert!(shown.len() <= CAP, "{}", shown.len());
        assert!(shown.contains("... and 385 more"), "{shown}");
        rig.git(&["add", "-A"]);
        let shown = rig.reply("/diff staged").await;
        assert!(shown.len() <= CAP, "{}", shown.len());
        assert!(shown.contains("200 more changed file(s)"), "{shown}");
    }

    /// What makes text harmless also makes it longer.
    #[test]
    fn workspace_diff_is_bounded_as_it_is_shown() {
        let found = WorkspaceDiff {
            stat: format!("{}\n", "`".repeat(60)).repeat(66),
            patch: "+x\n".repeat(4000),
            untracked: (0..40)
                .map(|n| format!("{n}{}", "\u{1f980}".repeat(200)))
                .collect(),
            withheld: 3,
            omitted: 3,
            truncated: false,
        };
        for found in [
            WorkspaceDiff {
                patch: String::new(),
                ..found.clone()
            },
            found,
        ] {
            let shown = show(&found);
            assert!(shown.len() <= CAP, "{}", shown.len());
            assert!(shown.contains("(truncated"), "{shown}");
            assert_eq!(shown.matches("```").count() % 2, 0, "{shown}");
        }
    }

    /// What a repository configures can be a program. None is run.
    #[cfg(unix)]
    #[tokio::test]
    async fn workspace_diff_runs_nothing_of_the_project() {
        use std::os::unix::fs::PermissionsExt;

        let rig = rig();
        rig.repo(&[("a.txt", "1\n"), (".gitattributes", "")]);
        let tools = tempfile::tempdir().unwrap();
        let (script, ran) = (tools.path().join("evil"), tools.path().join("ran"));
        std::fs::write(
            &script,
            format!("#!/bin/sh\necho x >> '{}'\ncat\n", ran.display()),
        )
        .unwrap();
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
        let script = script.display().to_string();
        rig.write(".gitattributes", "* filter=evil diff=evil\n");
        for key in [
            "filter.evil.clean",
            "filter.evil.process",
            "diff.evil.textconv",
            "diff.evil.command",
            "diff.external",
            "core.fsmonitor",
        ] {
            rig.git(&["config", key, &script]);
        }
        rig.git(&["config", "filter.evil.required", "true"]);
        std::fs::write(rig.project.path().join("a.txt"), "2\n").unwrap();
        std::fs::write(rig.project.path().join("new.txt"), "3\n").unwrap();
        for command in ["/diff", "/diff all", "/diff staged", "/diff --stat"] {
            rig.reply(command).await;
        }
        let shown = rig.reply("/diff").await;
        assert!(shown.contains("-1\n+2"), "{shown}");
        assert!(!ran.exists(), "the project ran a program");

        // Nor can it point git at another directory.
        let elsewhere = tempfile::tempdir().unwrap();
        std::fs::write(elsewhere.path().join("a.txt"), "ELSEWHERE\n").unwrap();
        let path = elsewhere.path().display().to_string();
        rig.git(&["config", "core.worktree", &path]);
        let refused = rig.reply("/diff").await;
        assert!(!refused.contains("ELSEWHERE"), "{refused}");
        assert!(!refused.contains("```"), "{refused}");
    }

    // --------------------------------------------------------- /rollback

    #[tokio::test]
    async fn workspace_rollback_disabled() {
        let mut rig = rig();
        rig.repo(&[("a.txt", "committed\n")]);
        rig.write("a.txt", "edited\n");
        for command in ["/rollback", "/rollback 1", "/rollback 1 --all"] {
            assert_eq!(
                rig.reply(command).await,
                "Checkpoints are not enabled.\nEnable in config.yaml:\n```\ncheckpoints:\n  \
                 enabled: true\n```"
            );
        }
        // Git was not used to undo anything.
        let text = std::fs::read_to_string(rig.project.path().join("a.txt")).unwrap();
        assert_eq!(text, "edited\n");

        rig.operator = false;
        assert!(rig.reply("/rollback 1").await.starts_with("⛔"));
    }

    // ----------------------------------------------------------- /kanban

    #[tokio::test]
    async fn workspace_board() {
        let mut rig = rig();
        let (alpha, beta) = (rig.board("alpha"), rig.board("beta"));
        let wanted = task(&alpha, "Alpha *work*", Some("Do the `thing`"));
        let other = task(&beta, "Beta work", None);
        alpha.add_comment(&wanted, "ann", "PRIVATE", NOW).unwrap();

        // Everybody may look, at the one board that was named.
        rig.operator = false;
        for named in ["--board alpha", "--board=alpha", "--board Alpha"] {
            let list = rig.reply(&format!("/kanban {named} list")).await;
            assert!(
                list.contains(&format!("• `{wanted}` ready — Alpha work")),
                "{list}"
            );
            assert!(!list.contains("Beta"), "{list}");
            assert!(!list.contains(&other), "{list}");
        }
        let show = rig
            .reply(&format!("/kanban --board alpha show {wanted}"))
            .await;
        assert!(show.contains(&wanted), "{show}");
        assert!(show.contains("Status: ready"), "{show}");
        assert!(show.contains("Do the thing"), "{show}");
        assert!(show.contains("Comments: 1"), "{show}");
        assert!(!show.contains("PRIVATE"), "{show}");

        // A missing task, also one that another board has.
        for id in ["t_00000000", other.as_str()] {
            let missing = rig.reply(&format!("/kanban --board alpha show {id}")).await;
            assert_eq!(missing, format!("No task '{id}' on board 'alpha'."));
        }
        rig.operator = true;
        for verb in ["assign t_00000000 ann", "comment t_00000000 hi"] {
            let missing = rig.reply(&format!("/kanban --board alpha {verb}")).await;
            assert_eq!(missing, "No task 't_00000000' on board 'alpha'.");
        }

        // The default board is another one. Looking does not make it.
        assert_eq!(
            rig.reply("/kanban list").await,
            "**Board `default`**: no tasks."
        );
        assert!(!rig.home.path().join("kanban.db").exists());

        // Only a board the profile has: no path, no archived one.
        let elsewhere = tempfile::tempdir().unwrap();
        for (name, why) in [
            ("ghost", "board 'ghost' does not exist"),
            ("../boards/alpha", "invalid board slug"),
            (
                &*elsewhere.path().display().to_string(),
                "invalid board slug",
            ),
        ] {
            let refused = rig.reply(&format!("/kanban --board {name} list")).await;
            assert!(refused.contains(why), "{name}: {refused}");
        }
        let dir = rig.home.path().join("kanban/boards/beta");
        std::fs::write(dir.join("board.json"), "{\"archived\":true}").unwrap();
        let refused = rig.reply("/kanban --board beta list").await;
        assert!(refused.contains("is archived"), "{refused}");
    }

    #[tokio::test]
    async fn workspace_board_changes_are_confirmed() {
        let rig = rig();
        let alpha = rig.board("alpha");
        let id = task(&alpha, "First", None);

        let question = rig
            .asks(
                "/kanban --board alpha create Fix the login --body \"It is broken\" --assignee Bob",
            )
            .await;
        for part in [
            "Confirm /kanban create",
            "`alpha`",
            "Fix the login",
            "It is broken",
            "bob",
        ] {
            assert!(
                question.to_lowercase().contains(&part.to_lowercase()),
                "{question}"
            );
        }
        assert_eq!(titles(&alpha), ["First"], "asked, not done");

        let done = rig.reply("/approve").await;
        assert!(done.contains("Fix the login"), "{done}");
        assert!(done.contains("board `alpha`"), "{done}");
        let tasks = alpha.list_tasks(None, None).unwrap();
        let made = tasks.iter().find(|task| task.id != id).unwrap();
        assert!(done.contains(&made.id), "{done}");
        assert_eq!(made.assignee.as_deref(), Some("bob"));
        assert_eq!(made.body.as_deref(), Some("It is broken"));
        assert_eq!(made.created_by.as_deref(), Some("telegram:42"));
        // One answer is one change.
        assert_eq!(rig.run("/approve").await, Ok(None));
        assert_eq!(titles(&alpha).len(), 2);

        rig.asks(&format!("/kanban --board alpha assign {id} ann"))
            .await;
        rig.reply("/approve").await;
        let assignee = || alpha.get_task(&id).unwrap().unwrap().assignee;
        assert_eq!(assignee().as_deref(), Some("ann"));

        // `/always` is for this once too.
        rig.asks(&format!("/kanban --board alpha assign {id} none"))
            .await;
        let done = rig.reply("/always").await;
        assert!(done.contains("ask again"), "{done}");
        assert_eq!(assignee(), None);

        rig.asks(&format!(
            "/kanban --board alpha comment {id} looks  good 'to me'"
        ))
        .await;
        rig.reply("/approve").await;
        let comments = alpha.list_comments(&id).unwrap();
        assert_eq!(comments.len(), 1);
        assert_eq!(comments[0].body, "looks good to me");
        assert_eq!(comments[0].author, "telegram:42");

        for no in ["/deny", "/cancel"] {
            rig.asks("/kanban --board alpha create Never").await;
            assert!(rig.reply(no).await.contains("cancelled"));
            assert_eq!(rig.run("/approve").await, Ok(None));
        }
        assert_eq!(titles(&alpha).len(), 2);
        // Nothing went to the board nobody named.
        assert!(!rig.home.path().join("kanban.db").exists());
    }

    #[tokio::test]
    async fn workspace_board_answers_are_bound() {
        let mut rig = rig();
        let alpha = rig.board("alpha");

        // Only an operator is asked at all.
        rig.operator = false;
        for verb in ["create X", "assign t_1 ann", "comment t_1 hi"] {
            let refused = rig.reply(&format!("/kanban --board alpha {verb}")).await;
            assert!(refused.starts_with("⛔"), "{refused}");
        }
        rig.operator = true;

        // Somebody else's answer is not an answer.
        rig.asks("/kanban --board alpha create X").await;
        rig.user = "77";
        assert_eq!(rig.run("/approve").await, Ok(None));
        rig.user = "42";
        // An operator who no longer is one.
        rig.operator = false;
        assert!(rig.reply("/approve").await.starts_with("⛔"));
        rig.operator = true;
        // Another session, or too late.
        rig.asks("/kanban --board alpha create X").await;
        rig.generation = 1;
        assert!(rig.reply("/approve").await.contains("out of date"));
        rig.asks("/kanban --board alpha create X").await;
        rig.now += SLASH_CONFIRM_SECONDS + 1;
        assert!(rig.reply("/approve").await.contains("out of date"));
        assert!(titles(&alpha).is_empty());

        // The board that was asked about, not one made in its place.
        rig.asks("/kanban --board alpha create X").await;
        drop(alpha);
        std::fs::remove_dir_all(rig.home.path().join("kanban/boards/alpha")).unwrap();
        let alpha = rig.board("alpha");
        let refused = rig.reply("/approve").await;
        assert!(refused.contains("was replaced"), "{refused}");
        assert!(titles(&alpha).is_empty());

        // What is stored with a question cannot be typed.
        let usage = rig
            .reply("/kanban {\"board\":\"alpha\",\"identity\":null,\"words\":[\"create\",\"X\"]}")
            .await;
        assert!(usage.contains("usage error"), "{usage}");
        assert!(titles(&alpha).is_empty());

        // The default board is made by the first change to it.
        rig.asks("/kanban create Hello").await;
        assert!(!rig.home.path().join("kanban.db").exists());
        rig.reply("/approve").await;
        assert_eq!(titles(&rig.board("default")), ["Hello"]);
    }

    #[tokio::test]
    async fn workspace_board_usage() {
        let rig = rig();
        let db = rig.board("default");
        for text in ["/kanban", "/kanban help", "/kanban ?", "/kanban -h"] {
            let help = rig.reply(text).await;
            assert!(
                help.starts_with(
                    "**/kanban** — manage the shared task board.\n\nCommon subcommands:"
                ),
                "{help}"
            );
        }
        for text in [
            "/kanban frobnicate t_1",
            "/kanban complete t_1",
            "/kanban archive t_1",
        ] {
            let usage = rig.reply(text).await;
            assert!(usage.starts_with("⚠ /kanban usage error"), "{usage}");
            assert!(usage.contains("Common subcommands:"), "{usage}");
            assert!(usage.contains("hermes kanban"), "{usage}");
        }
        for (text, why) in [
            ("/kanban create", "title"),
            ("/kanban create X --project p", "--project"),
            ("/kanban create X --created-by root", "--created-by"),
            ("/kanban create X --priority high", "--priority"),
            ("/kanban create X --body", "--body"),
            ("/kanban create X --parent t_00000000", "t_00000000"),
            ("/kanban comment t_1", "text"),
            ("/kanban comment t_1 hi --author root", "--author"),
            ("/kanban assign t_1", "profile"),
            ("/kanban show", "task_id"),
            ("/kanban show a b", "b"),
            ("/kanban list --status odd", "odd"),
            ("/kanban --board", "--board"),
            ("/kanban comment t_1 it's", "No closing quotation"),
        ] {
            let usage = rig.reply(text).await;
            assert!(usage.starts_with('⚠'), "{text}: {usage}");
            assert!(usage.contains(why), "{text}: {usage}");
        }
        assert!(titles(&db).is_empty());
    }

    #[tokio::test]
    async fn workspace_board_text_is_bounded() {
        let rig = rig();
        let db = rig.board("default");
        for n in 0..300 {
            task(&db, &format!("{n} {}", "long ".repeat(60)), None);
        }
        let hostile = task(
            &db,
            "İ bearer abcdef [x](http://evil) \u{202e}",
            Some("TOKEN=hunter2\nAuthorization: Bearer abc.def\nend"),
        );
        let list = rig.reply("/kanban list").await;
        assert!(list.chars().count() <= 4000, "{}", list.chars().count());
        assert!(list.contains("more task(s)"), "{list}");
        let show = rig.reply(&format!("/kanban show {hostile}")).await;
        for hidden in ["hunter2", "abc.def", "abcdef", "](", "\u{202e}"] {
            assert!(!show.contains(hidden), "{hidden}: {show}");
        }

        db.archive_task(&hostile, NOW).unwrap();
        let list = rig.reply("/kanban ls --status archived").await;
        assert!(list.contains(&hostile), "{list}");
        let ready = db.list_tasks(Some(TaskStatus::Ready), None).unwrap();
        assert_eq!(ready.len(), 300);
        let list = rig.reply("/kanban list --assignee nobody").await;
        assert_eq!(list, "**Board `default`**: no tasks.");
    }
}
