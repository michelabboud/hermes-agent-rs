//! The commands that work on a chat's own past: `/undo`, `/retry`,
//! `/title`, `/branch` (and its alias `/fork`) and `/resume`, and the
//! answers to `/undo`'s confirmation.
//!
//! **Ownership.** A chat reaches only the sessions its route has had, as
//! recorded in the mailbox ([`Mailbox::owns`]). `/resume` takes an exact
//! owned id or an owned title. A session of another chat, of the terminal
//! or of a scheduled job gets the answer a made-up name gets, so a guess
//! reveals nothing, and a session's source is never consulted.
//!
//! **Guard.** A change to the transcript opens `state.db` through the
//! exclusive [`StoreHolder`] a turn also needs, so no turn of the profile
//! can run meanwhile, and registers the session as in use, so the
//! dashboard does not delete it. Once the store is open the chat is looked
//! at again: a turn that started, or a route that moved, while this waited
//! refuses the command. The store is closed before the command returns;
//! the turn `/retry` asks for can then open it.
//!
//! **Failure.** The route moves last, in one mailbox transaction that
//! still requires the session the sender saw. Whatever fails before that
//! leaves the chat where it was and is returned as an error.

use std::path::{Path, PathBuf};

use hermes_agent::agent::DEFAULT_IMAGE_CAPTION;
use hermes_contracts::{EnsureSessionRequest, SessionId};
use hermes_store::messaging::Mailbox;
use hermes_store::{ReadOnlyStore, SessionRepo as _, StoreHolder, StoreResult};

use super::session::{confirm, must_confirm};
use super::{Command, Context, Effect};
use crate::dashboard_api_files::read_confined_file;
use crate::messaging::approvals::{Slash, Snapshot, remember_slash};
use crate::messaging::media::MAX_FILE_BYTES;

const LOG: &str = "hermes-daemon commands";

/// The profile's transcript store.
const STATE_DB_FILE: &str = "state.db";
/// Where inbound attachments are kept, below the profile home.
const MEDIA_DIR: &str = "cache/messaging";

const EXPIRED: &str =
    "This confirmation has expired. Nothing was changed. Send the command again to get a new one.";
const MOVED: &str = "This chat moved to another session in the meantime. Nothing was changed. Send the command \
     again if you still want it.";
const NOTHING_TO_UNDO: &str = "Nothing to undo.";
const UNDO_CANCELLED: &str = "🟡 /undo cancelled. Conversation unchanged.";
const NOTHING_TO_RETRY: &str = "No previous message to retry.";
const RETRY_FAILED: &str = "Retry failed; transcript was not changed.";
const MEDIA_LOST: &str = "⚠️ Some attachments of that message are no longer available, so it is \
     retried without them.";
const NOTHING_TO_BRANCH: &str = "No conversation to branch — send a message first.";
const BRANCH_NOT_SWITCHED: &str = "Branch created but failed to switch to it.";
const NO_THREAD: &str =
    "No thread could be created here, so the branch replaced this chat's session.";
const EMPTY_TITLE: &str = "Title is empty after cleanup. Please use printable characters.";
const NO_SESSIONS: &str = "No sessions found in this chat.\nUse `/title My Session` to name your \
     current session, then `/resume My Session` to return to it later.";

/// Longest session title, in characters.
const TITLE_MAX_CHARS: usize = 100;
/// How much of an undone message its reply repeats, in characters.
const PREVIEW_CHARS: usize = 200;
/// Most sessions one listing shows.
const LIST_MAX: usize = 20;
/// The title a branch of an untitled conversation starts from.
const BRANCH_TITLE: &str = "branch";
/// Keeps a branch in this chat where a new thread would be the default.
const BRANCH_HERE_FLAG: &str = "--here";
/// Platforms on which a branch is meant to open a thread of its own.
const THREAD_PLATFORMS: [&str; 4] = ["discord", "telegram", "slack", "matrix"];

/// What stands before the path of a cached file in a recorded prompt, as
/// [`crate::messaging::media`] writes it.
const FILE_MARKERS: [&str; 6] = [
    "[Attached video: ",
    "[Attached document: ",
    "[Voice message attached: ",
    "[Audio attached: ",
    "[User sent audio: ",
    "the audio is saved at ",
];
/// What stands before the path of an image. The agent adds these as the
/// last lines of the message.
const IMAGE_MARKER: &str = "@image:";
const UNAVAILABLE: &str = "no longer available";

/// Handle `cmd` when it belongs to this module.
///
/// `None` for every other command, and for an answer (`/approve`,
/// `/deny`, `/always`, `/cancel`) when no `/undo` of this sender is
/// waiting. An `Err` means the store failed and the chat is where it was.
/// [`Effect::Turn`] comes from `/retry` alone: the message has left the
/// transcript by then, so the caller must run that turn.
pub async fn dispatch(cx: &Context<'_>, cmd: &Command) -> Result<Option<Effect>, String> {
    match cmd.name.as_str() {
        "undo" => undo(cx, cmd).await.map(Some),
        "retry" => retry(cx).await.map(Some),
        "title" => title(cx, &cmd.args).await.map(reply),
        "branch" => branch(cx, &cmd.args).await.map(reply),
        "resume" => resume(cx, &cmd.args).await.map(reply),
        "approve" | "deny" | "always" | "cancel" => answer(cx, &cmd.name).await.map(reply_if),
        _ => Ok(None),
    }
}

fn reply(text: String) -> Option<Effect> {
    Some(Effect::Reply(text))
}

fn reply_if(text: Option<String>) -> Option<Effect> {
    text.map(Effect::Reply)
}

// ---------------------------------------------------------------- /undo

/// The rows an undo removes: those from `target` up to `tail`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Cut {
    /// User turns removed.
    turns: usize,
    /// Row id of the first one's user message.
    target: i64,
    /// Row id of the last live row. Anything newer was never confirmed.
    tail: i64,
}

/// What `/undo` was asked to do.
#[derive(Debug, PartialEq, Eq)]
enum UndoRequest {
    /// Remove this many user turns.
    Turns(usize),
    /// Remove exactly what the sender confirmed.
    Pinned(Cut),
}

/// Read the arguments of `/undo`: nothing, or a count. `confirmed` also
/// allows the three numbers [`pinned`] stores with a question.
fn parse_undo(args: &str, confirmed: bool) -> Option<UndoRequest> {
    let args = args.trim();
    if args.is_empty() {
        return Some(UndoRequest::Turns(1));
    }
    if let Ok(count) = args.parse::<i64>() {
        return Some(UndoRequest::Turns(
            usize::try_from(count).unwrap_or(1).max(1),
        ));
    }
    let words: Vec<&str> = args.split_whitespace().collect();
    match words[..] {
        [turns, target, tail] if confirmed => Some(UndoRequest::Pinned(Cut {
            turns: turns.parse().ok()?,
            target: target.parse().ok()?,
            tail: tail.parse().ok()?,
        })),
        _ => None,
    }
}

/// The `/undo` that removes exactly `cut`, to be stored with its question.
fn pinned(cut: Cut) -> Command {
    Command {
        name: "undo".to_owned(),
        args: format!("{} {} {}", cut.turns, cut.target, cut.tail),
    }
}

/// The last `turns` user turns of session `sid`, or all there are, with
/// the text of the first. `None` when it has none.
fn last_turns(
    store: &ReadOnlyStore,
    sid: &SessionId,
    turns: usize,
) -> StoreResult<Option<(Cut, String)>> {
    let mut users = store.load_user_turns(sid)?;
    let turns = turns.min(users.len());
    let first = users.len() - turns;
    let tail = store.load_transcript_rows(sid)?.last().map(|row| row.id);
    let (Some(tail), true) = (tail, turns > 0) else {
        return Ok(None);
    };
    let user = users.swap_remove(first);
    let cut = Cut {
        turns,
        target: user.row_id,
        tail,
    };
    Ok(Some((cut, user.text)))
}

async fn undo(cx: &Context<'_>, cmd: &Command) -> Result<Effect, String> {
    let Some(request) = parse_undo(&cmd.args, cx.confirmed) else {
        return Ok(Effect::Reply(format!(
            "Invalid count \"{}\" — use /undo or /undo N.",
            echo(&cmd.args)
        )));
    };
    if let Some(refusal) = refused(cx, "undo").await? {
        return Ok(Effect::Reply(refusal));
    }
    if let UndoRequest::Turns(turns) = request
        && must_confirm(cx, cmd).await
    {
        let sid = SessionId::new(cx.sid);
        let found = read(cx, move |store| last_turns(store, &sid, turns)).await?;
        let Some((cut, _)) = found.flatten() else {
            return Ok(Effect::Reply(NOTHING_TO_UNDO.to_owned()));
        };
        let detail = if cut.turns == 1 {
            "This removes the last user/assistant exchange from history.".to_owned()
        } else {
            format!(
                "This removes the last {} user turns from history.",
                cut.turns
            )
        };
        return Ok(confirm(cx, &pinned(cut), &detail));
    }
    Ok(Effect::Reply(match remove(cx, request).await? {
        Undo::Done(reply) | Undo::Failed(reply) | Undo::Blocked(reply) => reply,
    }))
}

/// How an attempted undo ended.
enum Undo {
    /// The turns are gone; this is the reply.
    Done(String),
    /// Nothing changed, and the same answer would fail again.
    Failed(String),
    /// Nothing changed because the chat is busy or has moved on.
    Blocked(String),
}

/// Remove what `request` names, if it is still what the session ends with.
async fn remove(cx: &Context<'_>, request: UndoRequest) -> Result<Undo, String> {
    if !has_store(cx).await? {
        return Ok(Undo::Failed(NOTHING_TO_UNDO.to_owned()));
    }
    let done = exclusive(cx, "undo", move |at| {
        let turns = match request {
            UndoRequest::Turns(turns) => turns,
            UndoRequest::Pinned(cut) => cut.turns,
        };
        let found = last_turns(&at.reader()?, &at.sid, turns)?;
        if let UndoRequest::Pinned(cut) = request
            && found.as_ref().map(|(now, _)| *now) != Some(cut)
        {
            return Ok(Undo::Failed(EXPIRED.to_owned()));
        }
        let Some((cut, text)) = found else {
            return Ok(Undo::Failed(NOTHING_TO_UNDO.to_owned()));
        };
        let removed = at.store.undo_to_message(&at.sid, cut.target)?;
        if removed == 0 {
            return Ok(Undo::Failed(EXPIRED.to_owned()));
        }
        let mut preview: String = text.chars().take(PREVIEW_CHARS).collect();
        if text.chars().nth(PREVIEW_CHARS).is_some() {
            preview.push_str("...");
        }
        Ok(Undo::Done(format!(
            "↩️ Undid {} turn(s) ({removed} message(s)).\nBacked up to: \"{preview}\"\nCopy/edit \
             the text above and send it to re-prompt from here.",
            cut.turns
        )))
    })
    .await?;
    Ok(match done {
        Outcome::Done(undo) => undo,
        Outcome::Refused(reply) => Undo::Blocked(reply),
    })
}

/// Answer this sender's waiting `/undo` with the command `name`. `None`
/// when there is none.
async fn answer(cx: &Context<'_>, name: &str) -> Result<Option<String>, String> {
    let at = Snapshot {
        k: cx.key.to_owned(),
        sid: cx.sid.to_owned(),
        generation: cx.generation,
        actor: cx.event.msg.user_id.clone(),
    };
    let shared = matches!(name, "approve" | "deny");
    let declined = matches!(name, "deny" | "cancel");
    let found = cx
        .requests
        .take_slash(&at, cx.now, shared, |command| command.name == "undo");
    let confirmation = match found {
        Slash::Absent => return Ok(None),
        Slash::Ambiguous => {
            return Ok(Some(format!(
                "Both /undo and a tool approval are waiting for you, so `/{name}` could mean \
                 either. Nothing was changed. `/cancel` drops /undo and keeps the tool \
                 approval; `/stop` ends the running turn."
            )));
        }
        // Cancelling is safe whatever has happened since.
        Slash::Taken(_) | Slash::Stale(_) if declined => {
            return Ok(Some(UNDO_CANCELLED.to_owned()));
        }
        Slash::Stale(_) => return Ok(Some(EXPIRED.to_owned())),
        Slash::Taken(confirmation) => confirmation,
    };
    // Every question of ours stores the rows it was about.
    let Some(request @ UndoRequest::Pinned(_)) = parse_undo(&confirmation.command.args, true)
    else {
        return Ok(Some(EXPIRED.to_owned()));
    };
    match remove(cx, request).await {
        Ok(Undo::Done(mut reply)) => {
            if name == "always" {
                reply.push_str(&keep_preference(cx, &at.actor).await);
            }
            Ok(Some(reply))
        }
        Ok(Undo::Failed(reply)) => Ok(Some(reply)),
        Ok(Undo::Blocked(reply)) => {
            cx.requests.retry_slash(confirmation);
            Ok(Some(reply))
        }
        Err(err) => {
            cx.requests.retry_slash(confirmation);
            Err(err)
        }
    }
}

/// Save `/always` for `/undo`, and say whether that worked. The undo
/// itself is already done.
async fn keep_preference(cx: &Context<'_>, actor: &str) -> String {
    let actor = actor.to_owned();
    let saved = mailbox(cx, move |mailbox, k| {
        remember_slash(mailbox, k, &actor, "undo")
    })
    .await;
    match saved {
        Ok(()) => "\n/undo will not ask you again in this chat.".to_owned(),
        Err(err) => {
            eprintln!("{LOG}: could not save the confirmation preference for /undo: {err}");
            "\n⚠️ Your choice could not be saved, so /undo will ask again next time.".to_owned()
        }
    }
}

// --------------------------------------------------------------- /retry

async fn retry(cx: &Context<'_>) -> Result<Effect, String> {
    if let Some(refusal) = refused(cx, "retry").await? {
        return Ok(Effect::Reply(refusal));
    }
    if !has_store(cx).await? {
        return Ok(Effect::Reply(NOTHING_TO_RETRY.to_owned()));
    }
    let home = cx.profile.home.clone();
    let done = exclusive(cx, "retry", move |at| {
        let Some((cut, text)) = last_turns(&at.reader()?, &at.sid, 1)? else {
            return Ok(Effect::Reply(NOTHING_TO_RETRY.to_owned()));
        };
        // Settled before anything is removed: a refusal costs nothing.
        let replay = match replay(&text, |path| is_cached_media(&home, path)) {
            Ok(replay) => replay,
            Err(reason) => {
                return Ok(Effect::Reply(format!(
                    "Cannot retry that message safely: {reason}."
                )));
            }
        };
        if at.store.undo_to_message(&at.sid, cut.target)? == 0 {
            return Ok(Effect::Reply(RETRY_FAILED.to_owned()));
        }
        Ok(Effect::Turn {
            prompt: replay.prompt,
            notice: replay.incomplete.then(|| MEDIA_LOST.to_owned()),
            model: None,
        })
    })
    .await?;
    Ok(match done {
        Outcome::Done(effect) => effect,
        Outcome::Refused(reply) => Effect::Reply(reply),
    })
}

/// A recorded user message, ready to be sent again.
#[derive(Debug, PartialEq, Eq)]
struct Replay {
    prompt: String,
    /// An attachment had to be left out.
    incomplete: bool,
}

/// Prepare the recorded message `text` for another turn. It is returned
/// exactly as recorded, except that an attachment `usable` rejects is
/// replaced by a note. The error says why there is nothing left to send.
fn replay(text: &str, usable: impl Fn(&Path) -> bool) -> Result<Replay, &'static str> {
    if text.trim().is_empty() {
        return Err("it has no text");
    }
    let (body, images) = split_images(text);
    let mut prompt = String::with_capacity(text.len());
    // What the sender said, without any attachment.
    let mut words = String::with_capacity(body.len());
    let (mut kept, mut lost) = (0_usize, 0_usize);
    let mut rest = body;
    while let Some((start, marker)) = next_marker(rest) {
        let (before, found) = rest.split_at(start);
        let after = &found[marker.len()..];
        prompt.push_str(before);
        prompt.push_str(marker);
        words.push_str(before);
        let Some((path, length)) = cached_file(after) else {
            // Typed text that only looks like an attachment.
            words.push_str(marker);
            rest = after;
            continue;
        };
        let (reference, tail) = after.split_at(length);
        // The note ends at the bracket; speech notes have a sentence first.
        let end = tail.find(']').map_or(tail.len(), |index| index + 1);
        if usable(path) {
            kept += 1;
            prompt.push_str(reference);
            prompt.push_str(&tail[..end]);
        } else {
            lost += 1;
            prompt.push_str(UNAVAILABLE);
            prompt.push(']');
        }
        rest = &tail[end..];
    }
    prompt.push_str(rest);
    words.push_str(rest);
    for path in images {
        if !prompt.is_empty() {
            prompt.push('\n');
        }
        if usable(Path::new(path)) {
            kept += 1;
            prompt.push_str(IMAGE_MARKER);
            prompt.push_str(path);
        } else {
            lost += 1;
            prompt.push_str("[Attached image: ");
            prompt.push_str(UNAVAILABLE);
            prompt.push(']');
        }
    }
    if lost == 0 {
        return Ok(Replay {
            prompt: text.to_owned(),
            incomplete: false,
        });
    }
    let words = words.trim();
    if kept == 0 && (words.is_empty() || words == DEFAULT_IMAGE_CAPTION) {
        return Err("its attachments are no longer available");
    }
    Ok(Replay {
        prompt,
        incomplete: true,
    })
}

/// Split off the image lines that end `text`, in their order.
fn split_images(text: &str) -> (&str, Vec<&str>) {
    let mut body = text;
    let mut images = Vec::new();
    while !body.is_empty() {
        let start = body.rfind('\n').map_or(0, |index| index + 1);
        let Some(path) = body[start..]
            .strip_prefix(IMAGE_MARKER)
            .filter(|path| Path::new(path).is_absolute())
        else {
            break;
        };
        images.push(path);
        body = &body[..start.saturating_sub(1)];
    }
    images.reverse();
    (body, images)
}

/// The first attachment marker in `text` and where it starts.
fn next_marker(text: &str) -> Option<(usize, &'static str)> {
    FILE_MARKERS
        .into_iter()
        .filter_map(|marker| Some((text.find(marker)?, marker)))
        .min()
}

/// The path at the start of `text` when `(type/subtype, N bytes)` follows
/// it on the same line, and the length of both together.
fn cached_file(text: &str) -> Option<(&Path, usize)> {
    let line = text.lines().next()?;
    // Bare bracket form (`[User sent audio: <path>]`, failure-note
    // saved-at path): the absolute path runs to the closing bracket.
    if let Some(close) = line.find(']') {
        let path = Path::new(&line[..close]);
        if path.is_absolute() && !line[..close].contains(" (") {
            return Some((path, close));
        }
    }
    line.match_indices(" (").find_map(|(index, open)| {
        let details = &line[index + open.len()..];
        let close = details.find(')')?;
        let (mime, size) = details[..close].split_once(", ")?;
        let size = size.strip_suffix(" bytes")?;
        let path = Path::new(&line[..index]);
        (mime.contains('/')
            && !size.is_empty()
            && size.bytes().all(|b| b.is_ascii_digit())
            && path.is_absolute())
        .then_some((path, index + open.len() + close + 1))
    })
}

/// Whether `path` is a readable file in the attachment cache of the
/// profile at `home`. No link is followed below the cache. Blocking.
fn is_cached_media(home: &Path, path: &Path) -> bool {
    let Ok(home) = home.canonicalize() else {
        return false;
    };
    read_confined_file(&home.join(MEDIA_DIR), path, MAX_FILE_BYTES as u64).is_ok()
}

// --------------------------------------------------------------- /title

async fn title(cx: &Context<'_>, args: &str) -> Result<String, String> {
    if args.trim().is_empty() {
        return show_title(cx).await;
    }
    if let Some(refusal) = refused(cx, "title").await? {
        return Ok(refusal);
    }
    let title = match clean_title(args) {
        Ok(title) => title,
        Err(refusal) => return Ok(format!("⚠️ {refusal}")),
    };
    // The first command of a new chat: its session has no row yet.
    let session = EnsureSessionRequest {
        session_id: SessionId::new(cx.sid),
        source: cx.event.msg.platform.clone(),
        parent_session_id: None,
        model: None,
        user_id: Some(cx.event.msg.user_id.clone()),
        session_key: Some(cx.key.to_owned()),
    };
    let wanted = title.clone();
    let done = exclusive(cx, "title", move |at| {
        if title_taken(&at.store, &wanted, &at.sid)? {
            return Ok(false);
        }
        at.store.ensure_session(&session)?;
        at.store.set_session_title(&at.sid, &wanted)?;
        // A title still queued for this session would replace this one.
        at.mailbox.clear_pending_title(&at.k, at.sid.as_str())?;
        Ok(true)
    })
    .await?;
    Ok(match done {
        Outcome::Done(true) => format!("✏️ Session title set: **{title}**"),
        Outcome::Done(false) => in_use(&title),
        Outcome::Refused(reply) => reply,
    })
}

async fn show_title(cx: &Context<'_>) -> Result<String, String> {
    let sid = cx.sid.to_owned();
    let stored = read(cx, move |store| store.session_title(&sid)).await?;
    let title = match stored.flatten().filter(|title| !title.is_empty()) {
        Some(title) => Some(title),
        None => {
            let sid = cx.sid.to_owned();
            mailbox(cx, move |mailbox, k| mailbox.pending_title(k, &sid)).await?
        }
    };
    let sid = cx.sid;
    Ok(match title {
        Some(title) => format!("📌 Session: `{sid}`\nTitle: **{title}**"),
        None => {
            format!("📌 Session: `{sid}`\nNo title set. Usage: `/title My Session Name`")
        }
    })
}

/// Whether a session other than `sid` carries `title`. Titles are unique
/// within a profile.
fn title_taken(store: &StoreHolder, title: &str, sid: &SessionId) -> StoreResult<bool> {
    store.with_connection(|conn| {
        Ok(conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM sessions WHERE title = ?1 AND id <> ?2)",
            [title, sid.as_str()],
            |row| row.get(0),
        )?)
    })
}

fn in_use(title: &str) -> String {
    format!("⚠️ Title '{title}' is already in use")
}

/// `raw` without control and invisible characters (direction marks,
/// zero-width characters) and with its whitespace collapsed.
fn clean(raw: &str) -> String {
    let visible: String = raw
        .chars()
        .filter(|c| {
            !matches!(c,
                '\0'..='\u{8}' | '\u{b}' | '\u{c}' | '\u{e}'..='\u{1f}' | '\u{7f}'
                | '\u{200b}'..='\u{200f}' | '\u{2028}'..='\u{202e}' | '\u{2060}'..='\u{2069}'
                | '\u{feff}' | '\u{fff9}'..='\u{fffc}')
        })
        .collect();
    visible.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The session title to use for what the sender typed, or why there is
/// none.
fn clean_title(raw: &str) -> Result<String, String> {
    let title = clean(raw);
    let chars = title.chars().count();
    if title.is_empty() {
        Err(EMPTY_TITLE.to_owned())
    } else if chars > TITLE_MAX_CHARS {
        Err(format!(
            "Title too long ({chars} chars, max {TITLE_MAX_CHARS})"
        ))
    } else {
        Ok(title)
    }
}

/// What the sender typed, fit to be repeated in a reply.
fn echo(raw: &str) -> String {
    let text = clean(raw);
    match text.char_indices().nth(TITLE_MAX_CHARS) {
        Some((end, _)) => format!("{}…", &text[..end]),
        None => text,
    }
}

// -------------------------------------------------------------- /branch

/// Split the arguments of `/branch` into whether it stays here and the
/// name. Only a leading `--here` is an option; the rest is the name.
fn parse_branch(args: &str) -> (bool, &str) {
    let args = args.trim();
    let (first, rest) = args.split_once(char::is_whitespace).unwrap_or((args, ""));
    if first.eq_ignore_ascii_case(BRANCH_HERE_FLAG) {
        (true, rest.trim())
    } else {
        (false, args)
    }
}

/// How an attempted branch ended.
enum Branch {
    /// The chat is on the copy.
    Done { title: String, turns: usize },
    /// The session has no messages.
    Empty,
    /// Another session has the title that was asked for.
    TitleTaken,
    /// The copy exists and the chat is still on the original.
    NotSwitched,
}

async fn branch(cx: &Context<'_>, args: &str) -> Result<String, String> {
    if let Some(refusal) = refused(cx, "branch").await? {
        return Ok(refusal);
    }
    let (here, name) = parse_branch(args);
    let name = if name.is_empty() {
        None
    } else {
        match clean_title(name) {
            Ok(title) => Some(title),
            Err(refusal) => return Ok(format!("⚠️ {refusal}")),
        }
    };
    if !has_store(cx).await? {
        return Ok(NOTHING_TO_BRANCH.to_owned());
    }
    let child = SessionId::fresh();
    let (wanted, new) = (name.clone(), child.clone());
    let done = exclusive(cx, "branch", move |at| {
        let reader = at.reader()?;
        if reader.load_transcript_rows(&at.sid)?.is_empty() {
            return Ok(Branch::Empty);
        }
        let turns = reader.load_user_turns(&at.sid)?.len();
        let titled = reader
            .session_title(at.sid.as_str())?
            .is_some_and(|title| !title.is_empty());
        // A titled conversation numbers its own branches.
        let title = match wanted {
            None if !titled => Some(free_branch_title(&at.store, &new)?),
            wanted => wanted,
        };
        if let Some(title) = &title
            && title_taken(&at.store, title, &new)?
        {
            return Ok(Branch::TitleTaken);
        }
        at.store
            .fork_session(&at.sid, &new, title.as_deref(), None)?;
        let title = reader.session_title(new.as_str())?.unwrap_or_default();
        match at.mailbox.branch(&at.k, at.sid.as_str(), new.as_str()) {
            Ok(true) => Ok(Branch::Done { title, turns }),
            Ok(false) => Ok(Branch::NotSwitched),
            Err(err) => {
                eprintln!("{LOG}: could not switch a chat to its new branch: {err}");
                Ok(Branch::NotSwitched)
            }
        }
    })
    .await?;
    let (title, turns) = match done {
        Outcome::Done(Branch::Done { title, turns }) => (title, turns),
        Outcome::Done(Branch::Empty) => return Ok(NOTHING_TO_BRANCH.to_owned()),
        Outcome::Done(Branch::TitleTaken) => return Ok(in_use(&name.unwrap_or_default())),
        Outcome::Done(Branch::NotSwitched) => return Ok(BRANCH_NOT_SWITCHED.to_owned()),
        Outcome::Refused(reply) => return Ok(reply),
    };
    cx.requests.reset(cx.key);
    let noun = if turns == 1 { "message" } else { "messages" };
    let mut reply = format!(
        "⑂ Branched to **{title}** ({turns} {noun} copied)\nOriginal: `{}`\nBranch: \
         `{child}`\nUse `/resume` to switch back to the original.",
        cx.sid
    );
    // No adapter can open a thread yet, so every branch stays in its chat.
    if !here && THREAD_PLATFORMS.contains(&cx.event.msg.platform.as_str()) {
        reply.push('\n');
        reply.push_str(NO_THREAD);
    }
    Ok(reply)
}

/// The first title of the series `branch`, `branch #2`, … that is free.
fn free_branch_title(store: &StoreHolder, child: &SessionId) -> StoreResult<String> {
    let mut title = BRANCH_TITLE.to_owned();
    let mut number = 1_u64;
    while title_taken(store, &title, child)? {
        number += 1;
        title = format!("{BRANCH_TITLE} #{number}");
    }
    Ok(title)
}

// -------------------------------------------------------------- /resume

/// A stored session the route owns.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Owned {
    sid: String,
    title: Option<String>,
}

impl Owned {
    fn name(&self) -> &str {
        self.title.as_deref().unwrap_or(&self.sid)
    }
}

/// The stored sessions of route `cx.key`, the most recently acquired
/// first. A session without a row was deleted, or nothing was ever said in
/// it; there is nothing to return to.
async fn owned(cx: &Context<'_>) -> Result<Vec<Owned>, String> {
    let sids = mailbox(cx, |mailbox, k| mailbox.owned(k)).await?;
    let found = read(cx, move |store| {
        let mut found = Vec::new();
        for sid in sids {
            let id = SessionId::new(sid.as_str());
            if store.load_session(&id)?.is_some() {
                let title = store.session_title(&sid)?.filter(|title| !title.is_empty());
                found.push(Owned { sid, title });
            }
        }
        Ok(found)
    })
    .await?;
    Ok(found.unwrap_or_default())
}

/// What `/resume` was asked to do.
#[derive(Debug, PartialEq, Eq)]
enum ResumeRequest<'a> {
    /// Show the sessions, those whose title contains this if it is given.
    List(Option<&'a str>),
    /// Return to the one with this id or title.
    Switch(&'a str),
}

fn parse_resume(args: &str) -> ResumeRequest<'_> {
    let args = args.trim();
    let (first, rest) = args.split_once(char::is_whitespace).unwrap_or((args, ""));
    if args.is_empty() || args.eq_ignore_ascii_case("all") || args.eq_ignore_ascii_case("full") {
        ResumeRequest::List(None)
    } else if first.eq_ignore_ascii_case("search") && !rest.trim().is_empty() {
        ResumeRequest::List(Some(rest.trim()))
    } else {
        ResumeRequest::Switch(args)
    }
}

/// The session `target` stands for: an exact id first, then an exact
/// title, then either without the quotes or brackets around it. The error
/// is the reply.
fn choose(sessions: &[Owned], target: &str) -> Result<Owned, String> {
    let bare = target.trim_matches(['"', '\'', '<', '>', '[', ']', '“', '”']);
    for wanted in [target, bare.trim()] {
        if let Some(session) = sessions.iter().find(|session| session.sid == wanted) {
            return Ok(session.clone());
        }
        let mut titled = sessions
            .iter()
            .filter(|session| session.title.as_deref() == Some(wanted));
        match (titled.next(), titled.next()) {
            (Some(session), None) => return Ok(session.clone()),
            (Some(_), Some(_)) => {
                return Err(format!(
                    "More than one session is named '**{}**'. Use its id instead; `/resume` \
                     with no arguments shows them.",
                    echo(wanted)
                ));
            }
            (None, _) => {}
        }
    }
    Err(not_found(target))
}

/// The one answer for a session that does not exist and for one that is
/// not this chat's.
fn not_found(target: &str) -> String {
    format!(
        "No session found matching '**{}**'.\nUse `/resume` with no arguments to see available \
         sessions.",
        echo(target)
    )
}

async fn resume(cx: &Context<'_>, args: &str) -> Result<String, String> {
    let target = match parse_resume(args) {
        ResumeRequest::List(filter) => return list(cx, filter).await,
        ResumeRequest::Switch(target) => target,
    };
    if let Some(refusal) = refused(cx, "resume").await? {
        return Ok(refusal);
    }
    let session = match choose(&owned(cx).await?, target) {
        Ok(session) => session,
        Err(refusal) => return Ok(refusal),
    };
    if session.sid == cx.sid {
        return Ok(format!("📌 Already on session **{}**.", session.name()));
    }
    // From here on the dashboard does not delete it. It may have done so,
    // or a turn may have started, since it was looked up.
    let _in_use = cx
        .state
        .track_inflight_session(&cx.profile.home, &session.sid);
    let Some(session) = owned(cx)
        .await?
        .into_iter()
        .find(|now| now.sid == session.sid)
    else {
        return Ok(not_found(target));
    };
    let id = SessionId::new(session.sid.as_str());
    let turns = read(cx, move |store| Ok(store.load_user_turns(&id)?.len())).await?;
    if let Some(refusal) = refused(cx, "resume").await? {
        return Ok(refusal);
    }
    let (from, to) = (cx.sid.to_owned(), session.sid.clone());
    // Ownership is checked once more by the transaction that switches.
    if !mailbox(cx, move |mailbox, k| mailbox.resume(k, &from, &to)).await? {
        return Ok(MOVED.to_owned());
    }
    cx.requests.reset(cx.key);
    let count = match turns.unwrap_or_default() {
        0 => String::new(),
        1 => " (1 message)".to_owned(),
        turns => format!(" ({turns} messages)"),
    };
    Ok(format!(
        "↻ Resumed session **{}**{count}. Conversation restored.",
        session.name()
    ))
}

/// The sessions of this chat, newest first.
async fn list(cx: &Context<'_>, filter: Option<&str>) -> Result<String, String> {
    let mut sessions = owned(cx).await?;
    if let Some(filter) = filter {
        let filter = filter.to_lowercase();
        sessions.retain(|session| {
            session
                .title
                .as_ref()
                .is_some_and(|title| title.to_lowercase().contains(&filter))
        });
    }
    if sessions.is_empty() {
        return Ok(match filter {
            Some(filter) => format!("No session title here contains '**{}**'.", echo(filter)),
            None => NO_SESSIONS.to_owned(),
        });
    }
    let mut lines = vec!["📋 **Sessions**".to_owned(), String::new()];
    for session in sessions.iter().take(LIST_MAX) {
        let title = session.title.as_deref().unwrap_or("—");
        let current = if session.sid == cx.sid {
            " (current)"
        } else {
            ""
        };
        lines.push(format!("• **{title}**{current} — `{}`", session.sid));
    }
    let hidden = sessions.len().saturating_sub(LIST_MAX);
    if hidden > 0 {
        lines.push(format!(
            "(+{hidden} more — `/resume search <words>` finds one by title)"
        ));
    }
    lines.push(String::new());
    lines.push("Usage: `/resume <session id or title>`".to_owned());
    Ok(lines.join("\n"))
}

// --------------------------------------------------------------- shared

/// Why `/name` may not change this chat right now: a turn is running, or
/// the route has left the session the sender saw.
async fn refused(cx: &Context<'_>, name: &str) -> Result<Option<String>, String> {
    if cx.busy || cx.live.view(cx.key).await.is_some() {
        return Ok(Some(format!(
            "⏳ Agent is running — `/{name}` can't run mid-turn. Wait for the current response \
             or `/stop` first."
        )));
    }
    let current = mailbox(cx, |mailbox, k| mailbox.route(k, false)).await?;
    Ok((current.as_str() != cx.sid).then(|| MOVED.to_owned()))
}

/// How a change made under [`exclusive`] ended.
enum Outcome<T> {
    /// The work ran; this is its result.
    Done(T),
    /// It did not run, and this is why.
    Refused(String),
}

/// What a change works with while no turn of the profile can run.
struct Held {
    store: StoreHolder,
    path: PathBuf,
    mailbox: Mailbox,
    k: String,
    sid: SessionId,
}

impl Held {
    /// A reader of the same store, for the queries the writer lacks.
    fn reader(&self) -> StoreResult<ReadOnlyStore> {
        ReadOnlyStore::open_read_only(&self.path)
    }
}

/// Run `work` for `/name` while this holds the profile's store, the guard
/// a turn takes, and has the session registered as in use.
///
/// Opening the store waits for a turn of another chat and fails when that
/// outlasts the store's patience. The chat is looked at again afterwards.
async fn exclusive<T: Send + 'static>(
    cx: &Context<'_>,
    name: &str,
    work: impl FnOnce(&Held) -> StoreResult<T> + Send + 'static,
) -> Result<Outcome<T>, String> {
    let _in_use = cx.state.track_inflight_session(&cx.profile.home, cx.sid);
    let path = store_path(cx);
    let store = {
        let path = path.clone();
        blocking(move || StoreHolder::open_own_db(&path))
            .await?
            .map_err(state_error)?
    };
    let held = Held {
        store,
        path,
        mailbox: cx.mailbox.clone(),
        k: cx.key.to_owned(),
        sid: SessionId::new(cx.sid),
    };
    let refusal = refused(cx, name).await;
    // Closing the store is file work too, so it ends on the worker.
    blocking(move || match refusal {
        Ok(None) => work(&held).map(Outcome::Done).map_err(state_error),
        Ok(Some(refusal)) => {
            drop(held);
            Ok(Outcome::Refused(refusal))
        }
        Err(err) => {
            drop(held);
            Err(err)
        }
    })
    .await?
}

fn store_path(cx: &Context<'_>) -> PathBuf {
    cx.profile.home.join(STATE_DB_FILE)
}

/// Whether the profile has a transcript store. A command that only looks
/// for something does not create one.
async fn has_store(cx: &Context<'_>) -> Result<bool, String> {
    let path = store_path(cx);
    blocking(move || path.try_exists())
        .await?
        .map_err(|err| format!("session store: {err}"))
}

/// Read the profile's transcript store off the reactor. `None` when there
/// is none yet.
async fn read<T: Send + 'static>(
    cx: &Context<'_>,
    query: impl FnOnce(&ReadOnlyStore) -> StoreResult<T> + Send + 'static,
) -> Result<Option<T>, String> {
    if !has_store(cx).await? {
        return Ok(None);
    }
    let path = store_path(cx);
    blocking(move || query(&ReadOnlyStore::open_read_only(&path)?))
        .await?
        .map(Some)
        .map_err(state_error)
}

/// Run one mailbox operation on this route off the reactor.
async fn mailbox<T: Send + 'static>(
    cx: &Context<'_>,
    operation: impl FnOnce(&Mailbox, &str) -> StoreResult<T> + Send + 'static,
) -> Result<T, String> {
    let (mailbox, k) = (cx.mailbox.clone(), cx.key.to_owned());
    blocking(move || operation(&mailbox, &k))
        .await?
        .map_err(|err| format!("messaging store: {err}"))
}

fn state_error(err: hermes_store::StoreError) -> String {
    format!("session store: {err}")
}

/// Run blocking work off the reactor.
async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> T + Send + 'static,
) -> Result<T, String> {
    tokio::task::spawn_blocking(work)
        .await
        .map_err(|err| format!("command worker failed: {err}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::Arc;

    use hermes_agent::turn_factory::{ProcessEnvSnapshot, ProfileSecrets};
    use hermes_contracts::{AppendMessagesRequest, MessageRecord};
    use hermes_gateway::{AdapterRegistry, Event, InboundMessage};
    use hermes_store::MessageRepo as _;
    use serde_json::{Value, json};

    use crate::commands::parse;
    use crate::cron_ticker::ProfileInfo;
    use crate::messaging::approvals::{Requests, SLASH_CONFIRM_SECONDS};
    use crate::messaging::busy::{self, Arrival, Lease, Live, Mode, Queued, Turn};
    use crate::state::RuntimeState;

    const NOW: i64 = 1_000;
    const TWO_TURNS: [(&str, &str); 4] = [
        ("user", "first question"),
        ("assistant", "first answer"),
        ("user", "second question"),
        ("assistant", "second answer"),
    ];
    const CANCELLED: &str = "🟡 /undo cancelled. Conversation unchanged.";

    /// One profile with its chats. Commands run as `actor` in `chat`, with
    /// the session id and generation the chat has at that moment.
    struct Rig {
        home: tempfile::TempDir,
        profile: ProfileInfo,
        secrets: ProfileSecrets,
        config: Value,
        mailbox: Mailbox,
        state: Arc<RuntimeState>,
        registry: AdapterRegistry,
        live: Arc<Live>,
        requests: Arc<Requests>,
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
            live: Arc::new(Live::new(0.0)),
            requests: Arc::new(Requests::new()),
            home,
        }
    }

    fn key(chat: &str) -> String {
        json!(["telegram", "main", chat, "dm", null, null]).to_string()
    }

    fn event(chat: &str, actor: &str, text: &str) -> Event {
        Event::legacy(InboundMessage {
            platform: "telegram".to_owned(),
            chat_id: chat.to_owned(),
            user_id: actor.to_owned(),
            text: text.to_owned(),
            message_id: Some("m1".to_owned()),
            timestamp: NOW as f64,
        })
    }

    /// What a test changes about the moment a command is handled.
    #[derive(Default)]
    struct Moment {
        sid: Option<String>,
        later: i64,
        confirmed: bool,
    }

    impl Rig {
        fn sid(&self, chat: &str) -> String {
            let sid = self.mailbox.route(&key(chat), false).unwrap();
            sid.as_str().to_owned()
        }

        fn db(&self) -> PathBuf {
            self.home.path().join(STATE_DB_FILE)
        }

        /// Append `messages` to session `sid`, creating it as `source`.
        fn seed(&self, sid: &str, source: &str, messages: &[(&str, &str)]) {
            let store = StoreHolder::open_own_db(&self.db()).unwrap();
            store
                .ensure_session(&EnsureSessionRequest {
                    session_id: SessionId::new(sid),
                    source: source.to_owned(),
                    parent_session_id: None,
                    model: None,
                    user_id: None,
                    session_key: None,
                })
                .unwrap();
            store
                .append_messages(&AppendMessagesRequest {
                    session_id: SessionId::new(sid),
                    messages: messages
                        .iter()
                        .map(|(role, text)| MessageRecord {
                            role: (*role).to_owned(),
                            content: Some((*text).to_owned()),
                            tool_name: None,
                            tool_calls: None,
                            tool_call_id: None,
                            timestamp: 1.0,
                            message_uid: None,
                        })
                        .collect(),
                })
                .unwrap();
        }

        fn name(&self, sid: &str, title: &str) {
            StoreHolder::open_own_db(&self.db())
                .unwrap()
                .set_session_title(&SessionId::new(sid), title)
                .unwrap();
        }

        /// The chat's session with two turns in it.
        fn talked(&self, chat: &str) -> String {
            let sid = self.sid(chat);
            self.seed(&sid, "telegram", &TWO_TURNS);
            sid
        }

        fn title(&self, sid: &str) -> Option<String> {
            let store = ReadOnlyStore::open_read_only(&self.db()).unwrap();
            store.session_title(sid).unwrap()
        }

        fn texts(&self, sid: &str) -> Vec<String> {
            let store = ReadOnlyStore::open_read_only(&self.db()).unwrap();
            let rows = store.load_messages(&SessionId::new(sid)).unwrap();
            rows.into_iter().filter_map(|row| row.content).collect()
        }

        async fn send(
            &self,
            chat: &str,
            actor: &str,
            text: &str,
        ) -> Result<Option<Effect>, String> {
            self.send_at(chat, actor, text, Moment::default()).await
        }

        async fn send_at(
            &self,
            chat: &str,
            actor: &str,
            text: &str,
            moment: Moment,
        ) -> Result<Option<Effect>, String> {
            let event = event(chat, actor, text);
            let k = key(chat);
            let sid = moment.sid.unwrap_or_else(|| self.sid(chat));
            let view = self.live.view(&k).await;
            let cx = Context {
                profile: &self.profile,
                secrets: &self.secrets,
                config: &self.config,
                event: &event,
                key: &k,
                sid: &sid,
                generation: view.as_ref().map_or(0, |view| view.generation),
                mailbox: &self.mailbox,
                state: &self.state,
                registry: &self.registry,
                live: &self.live,
                requests: &self.requests,
                account: "main",
                now: NOW + moment.later,
                busy: view.is_some(),
                operator: false,
                confirmed: moment.confirmed,
            };
            dispatch(&cx, &parse(text).expect("a command")).await
        }

        async fn reply(&self, chat: &str, actor: &str, text: &str) -> String {
            match self.send(chat, actor, text).await {
                Ok(Some(Effect::Reply(reply))) => reply,
                other => panic!("{text}: expected a reply, got {other:?}"),
            }
        }

        async fn asks(&self, chat: &str, actor: &str, text: &str) -> String {
            match self.send(chat, actor, text).await {
                Ok(Some(Effect::Confirm(prompt))) => prompt,
                other => panic!("{text}: expected a question, got {other:?}"),
            }
        }

        /// Run a turn in `chat`, up to the point where the agent works.
        async fn running(&self, chat: &str) -> (Lease, Turn) {
            let arrival = Arrival {
                k: key(chat),
                id: json!(["telegram", "main", chat, "first"]).to_string(),
                mode: Mode::Queue,
                queued: Queued {
                    event: event(chat, "u1", "first"),
                    model: None,
                    parent: None,
                    fork: false,
                },
                now: NOW as f64,
            };
            let admitted = self.live.accept(&self.mailbox, arrival).await.unwrap();
            let lease = admitted.lease.expect("an idle chat");
            let turn = self.live.begin(&self.mailbox, &lease).await.unwrap();
            let turn = turn.expect("a waiting row");
            assert!(self.live.running(&turn, &self.sid(chat)).await);
            (lease, turn)
        }

        /// A cached inbound file, as the media cache stores it.
        fn cached(&self, name: &str) -> PathBuf {
            let dir = self
                .home
                .path()
                .canonicalize()
                .unwrap()
                .join("cache/messaging")
                .join("0".repeat(32));
            std::fs::create_dir_all(&dir).unwrap();
            let path = dir.join(name);
            std::fs::write(&path, b"data").unwrap();
            path
        }
    }

    fn turn(prompt: &str) -> Result<Option<Effect>, String> {
        Ok(Some(Effect::Turn {
            prompt: prompt.to_owned(),
            notice: None,
            model: None,
        }))
    }

    fn unknown(name: &str) -> String {
        format!(
            "No session found matching '**{name}**'.\nUse `/resume` with no arguments to see \
             available sessions."
        )
    }

    #[test]
    fn replay_strips_sent_audio_and_saved_at_paths() {
        let lost = replay(
            "hello\n[User sent audio: /home/u/.hermes-redacted/cache/voice.ogg]\n\ncaption",
            |_| false,
        )
        .unwrap();
        assert!(lost.incomplete);
        assert!(!lost.prompt.contains("/home/u/"), "{}", lost.prompt);
        assert!(lost.prompt.contains(UNAVAILABLE), "{}", lost.prompt);

        let kept = replay(
            "[voice message could not be transcribed automatically; the audio is saved at /home/u/.hermes-redacted/cache/voice.ogg]",
            |_| true,
        )
        .unwrap();
        assert!(!kept.incomplete);
        assert!(kept.prompt.contains("/home/u/"), "{}", kept.prompt);
    }

    #[tokio::test]
    async fn history_isolation() {
        let rig = rig();
        let (a, b) = (rig.talked("A"), rig.talked("B"));
        rig.name(&a, "Mine");
        rig.name(&b, "Theirs");
        // Sessions of the same profile that no chat ever had, one of them
        // with this platform's source.
        for (sid, source) in [("cron-1", "cron"), ("cli-1", "cli"), ("tg-1", "telegram")] {
            rig.seed(sid, source, &TWO_TURNS);
            rig.name(sid, &format!("Title of {sid}"));
        }

        for target in [
            b.as_str(),
            "Theirs",
            "\"Theirs\"",
            "cron-1",
            "Title of cron-1",
            "cli-1",
            "Title of cli-1",
            "tg-1",
            "Title of tg-1",
            "1",
        ] {
            let reply = rig.reply("A", "u1", &format!("/resume {target}")).await;
            // The same words as for a session that does not exist.
            assert_eq!(reply, unknown(target));
            assert_eq!(rig.sid("A"), a, "{target}");
        }
        assert_eq!(
            rig.reply("A", "u1", "/resume nothing").await,
            unknown("nothing")
        );
        for text in ["/resume", "/resume all", "/resume full", "/resume search t"] {
            let listing = rig.reply("A", "u1", text).await;
            for foreign in [b.as_str(), "Theirs", "Title of", "cron-1", "cli-1", "tg-1"] {
                assert!(!listing.contains(foreign), "{text}: {listing}");
            }
        }
        let listing = rig.reply("A", "u1", "/resume").await;
        assert!(
            listing.contains("Mine") && listing.contains(&a),
            "{listing}"
        );
        assert!(!rig.mailbox.owns(&key("A"), &b).unwrap());
        assert_eq!(rig.sid("B"), b);
    }

    #[tokio::test]
    async fn history_branch() {
        let rig = rig();
        let parent = rig.talked("A");
        rig.mailbox.set_model(&key("A"), Some("m")).unwrap();

        let reply = rig.reply("A", "u1", "/branch --here My idea").await;
        let child = rig.sid("A");
        assert_ne!(child, parent);
        assert_eq!(
            reply,
            format!(
                "⑂ Branched to **My idea** (2 messages copied)\nOriginal: `{parent}`\nBranch: \
                 `{child}`\nUse `/resume` to switch back to the original."
            )
        );
        assert_eq!(rig.title(&child).as_deref(), Some("My idea"));
        assert_eq!(rig.texts(&child), rig.texts(&parent));
        assert_eq!(rig.texts(&child).len(), 4);
        assert_eq!(rig.mailbox.model(&key("A")).unwrap().as_deref(), Some("m"));

        assert_eq!(
            rig.reply("A", "u1", "/title Second name").await,
            "✏️ Session title set: **Second name**"
        );
        assert_eq!(rig.title(&child).as_deref(), Some("Second name"));
        assert_eq!(rig.title(&parent), None);

        // Back to the parent by its exact id, and to the child by title.
        // The original has no title, so its id stands in.
        assert_eq!(
            rig.reply("A", "u1", &format!("/resume {parent}")).await,
            format!("↻ Resumed session **{parent}** (2 messages). Conversation restored.")
        );
        assert_eq!(rig.sid("A"), parent);
        assert_eq!(rig.mailbox.model(&key("A")).unwrap(), None);
        assert_eq!(
            rig.reply("A", "u1", "/resume <Second name>").await,
            "↻ Resumed session **Second name** (2 messages). Conversation restored."
        );
        assert_eq!(rig.sid("A"), child);
        assert_eq!(
            rig.reply("A", "u1", "/resume Second name").await,
            "📌 Already on session **Second name**."
        );
    }

    #[tokio::test]
    async fn history_branch_refusals_and_default_names() {
        let rig = rig();
        assert_eq!(
            rig.reply("A", "u1", "/branch").await,
            "No conversation to branch — send a message first."
        );
        assert!(!rig.db().exists(), "asking creates no store");
        let parent = rig.talked("A");
        rig.name(&parent, "Taken");

        // A refused name leaves the chat where it is.
        assert_eq!(
            rig.reply("A", "u1", "/fork Taken").await,
            "⚠️ Title 'Taken' is already in use"
        );
        assert_eq!(
            rig.reply("A", "u1", "/fork \u{200b}").await,
            "⚠️ Title is empty after cleanup. Please use printable characters."
        );
        assert_eq!(rig.sid("A"), parent);
        assert_eq!(rig.mailbox.owned(&key("A")).unwrap(), [parent.as_str()]);

        // Without a name the branch takes the next one of its lineage.
        let reply = rig.reply("A", "u1", "/fork").await;
        assert!(reply.starts_with("⑂ Branched to **Taken #2** "), "{reply}");
        assert!(
            reply.ends_with(
                "No thread could be created here, so the branch replaced this chat's session."
            ),
            "{reply}"
        );
        // An untitled conversation still gives its branch a name.
        rig.talked("B");
        let reply = rig.reply("B", "u1", "/branch").await;
        assert!(reply.starts_with("⑂ Branched to **branch** "), "{reply}");
        rig.talked("C");
        let reply = rig.reply("C", "u1", "/branch --HERE").await;
        assert!(reply.starts_with("⑂ Branched to **branch #2** "), "{reply}");
    }

    #[tokio::test]
    async fn history_undo_cancel() {
        let rig = rig();
        let sid = rig.talked("A");
        let before = rig.texts(&sid);

        let prompt = rig.asks("A", "u1", "/undo").await;
        assert!(
            prompt.starts_with(
                "⚠️ **Confirm /undo**\n\nThis removes the last user/assistant exchange from \
                 history.\n\n"
            ),
            "{prompt}"
        );
        assert_eq!(rig.texts(&sid), before, "asking changes nothing");
        assert_eq!(rig.reply("A", "u1", "/cancel").await, CANCELLED);
        assert_eq!(rig.texts(&sid), before);
        // Nothing is pending any more: the answer is not ours.
        assert_eq!(rig.send("A", "u1", "/approve").await, Ok(None));
        assert_eq!(rig.texts(&sid), before);

        rig.asks("A", "u1", "/undo").await;
        assert_eq!(rig.reply("A", "u1", "/deny").await, CANCELLED);
        // Somebody else cannot answer, and neither can a late answer.
        rig.asks("A", "u1", "/undo").await;
        assert_eq!(rig.send("A", "u2", "/approve").await, Ok(None));
        let late = Moment {
            later: SLASH_CONFIRM_SECONDS + 1,
            ..Moment::default()
        };
        assert_eq!(
            rig.send_at("A", "u1", "/approve", late).await,
            Ok(Some(Effect::Reply(EXPIRED.to_owned())))
        );
        assert_eq!(rig.texts(&sid), before);
        assert_eq!(rig.sid("A"), sid);
    }

    #[tokio::test]
    async fn history_undo_confirmed() {
        let rig = rig();
        let sid = rig.talked("A");
        rig.seed(&sid, "telegram", &[("user", "third"), ("assistant", "3")]);

        let prompt = rig.asks("A", "u1", "/undo 2").await;
        assert!(
            prompt.contains("This removes the last 2 user turns from history."),
            "{prompt}"
        );
        assert_eq!(
            rig.reply("A", "u1", "/approve").await,
            "↩️ Undid 2 turn(s) (4 message(s)).\nBacked up to: \"second question\"\nCopy/edit \
             the text above and send it to re-prompt from here."
        );
        assert_eq!(rig.texts(&sid), ["first question", "first answer"]);
        // One approval, one undo.
        assert_eq!(rig.send("A", "u1", "/approve").await, Ok(None));

        // More than there is means everything, and then nothing is left.
        rig.asks("A", "u1", "/undo 99").await;
        rig.reply("A", "u1", "/approve").await;
        assert!(rig.texts(&sid).is_empty());
        assert_eq!(rig.reply("A", "u1", "/undo").await, "Nothing to undo.");
        assert_eq!(rig.sid("A"), sid);
    }

    #[tokio::test]
    async fn history_undo_rechecks_the_confirmed_tail() {
        let rig = rig();
        let sid = rig.talked("A");
        rig.asks("A", "u1", "/undo").await;
        rig.seed(&sid, "telegram", &[("user", "new"), ("assistant", "n")]);
        let now = rig.texts(&sid);
        assert_eq!(rig.reply("A", "u1", "/approve").await, EXPIRED);
        assert_eq!(rig.texts(&sid), now, "only what was confirmed is removed");

        // A confirmation outlives neither its session nor a new one.
        rig.asks("A", "u1", "/undo").await;
        rig.mailbox.route(&key("A"), true).unwrap();
        assert_eq!(rig.reply("A", "u1", "/approve").await, EXPIRED);
        assert_eq!(rig.texts(&sid), now);
    }

    #[tokio::test]
    async fn history_undo_counts_and_preferences() {
        let mut rig = rig();
        assert_eq!(rig.reply("A", "u1", "/undo").await, "Nothing to undo.");
        assert!(!rig.db().exists());
        let sid = rig.talked("A");
        let before = rig.texts(&sid);
        for bad in ["two", "1.5", "1 2", "1 2 3"] {
            assert_eq!(
                rig.reply("A", "u1", &format!("/undo {bad}")).await,
                format!("Invalid count \"{bad}\" — use /undo or /undo N.")
            );
        }
        assert_eq!(rig.texts(&sid), before);

        // At least one turn is meant, whatever the number.
        for least in ["0", "-3"] {
            let prompt = rig.asks("A", "u1", &format!("/undo {least}")).await;
            assert!(prompt.contains("the last user/assistant exchange"));
            rig.reply("A", "u1", "/cancel").await;
        }
        rig.asks("A", "u1", "/undo").await;
        let reply = rig.reply("A", "u1", "/always").await;
        assert!(
            reply.ends_with("\n/undo will not ask you again in this chat."),
            "{reply}"
        );
        assert_eq!(rig.texts(&sid).len(), 2);
        let reply = rig.reply("A", "u1", "/undo").await;
        assert!(reply.starts_with("↩️ Undid 1 turn(s) (2 message(s))."));
        assert!(rig.texts(&sid).is_empty());

        // The preference is this sender's. Switched off, nobody is asked.
        rig.seed(&sid, "telegram", &TWO_TURNS);
        rig.asks("A", "u2", "/undo").await;
        rig.config = json!({"approvals": {"destructive_slash_confirm": false}});
        rig.reply("A", "u2", "/undo").await;
        assert_eq!(rig.texts(&sid).len(), 2);
    }

    /// A caller that resolves the question itself hands back the stored
    /// command with `confirmed` set; its pinned rows are still checked.
    #[tokio::test]
    async fn history_undo_pinned_command() {
        let rig = rig();
        let (a, b) = (rig.talked("A"), rig.talked("B"));
        let rows = |sid: &str| -> Vec<i64> {
            let store = ReadOnlyStore::open_read_only(&rig.db()).unwrap();
            let rows = store.load_transcript_rows(&SessionId::new(sid)).unwrap();
            rows.into_iter().map(|row| row.id).collect()
        };
        let confirmed = || Moment {
            confirmed: true,
            ..Moment::default()
        };
        let (own, foreign) = (rows(&a), rows(&b));
        for ids in [&foreign[2..], &[own[0], own[3]], &[own[2], own[2]]] {
            let text = format!("/undo 1 {} {}", ids[0], ids[ids.len() - 1]);
            assert_eq!(
                rig.send_at("A", "u1", &text, confirmed()).await,
                Ok(Some(Effect::Reply(EXPIRED.to_owned()))),
                "{text}"
            );
        }
        assert_eq!((rows(&a), rows(&b)), (own.clone(), foreign.clone()));
        let text = format!("/undo 1 {} {}", own[2], own[3]);
        rig.send_at("A", "u1", &text, confirmed()).await.unwrap();
        assert_eq!((rows(&a), rows(&b)), (own[..2].to_vec(), foreign));
    }

    #[tokio::test]
    async fn history_retry_empty() {
        let rig = rig();
        let none = "No previous message to retry.";
        assert_eq!(rig.reply("A", "u1", "/retry").await, none);
        assert!(!rig.db().exists(), "asking creates no store");
        let sid = rig.sid("A");
        // Another chat's messages are not this one's.
        rig.talked("B");
        assert_eq!(rig.reply("A", "u1", "/retry").await, none);
        rig.seed(&sid, "telegram", &[("assistant", "hello")]);
        assert_eq!(rig.reply("A", "u1", "/retry").await, none);
        assert_eq!(rig.texts(&sid), ["hello"]);
    }

    #[tokio::test]
    async fn history_retry_replays_the_recorded_text() {
        let rig = rig();
        let sid = rig.talked("A");
        let text = "  Do /this,\n\n\tthen \"that\" — [Attached document: none]  ";
        rig.seed(&sid, "telegram", &[("user", text), ("assistant", "done")]);
        assert_eq!(rig.send("A", "u1", "/retry").await, turn(text));
        // The turn that runs next records the message again.
        assert_eq!(
            rig.texts(&sid),
            TWO_TURNS.map(|(_, text)| text),
            "the retried turn is gone"
        );
        assert_eq!(rig.sid("A"), sid);
    }

    #[tokio::test]
    async fn history_retry_media() {
        let rig = rig();
        let sid = rig.sid("A");
        let (doc, image) = (rig.cached("1-document.pdf"), rig.cached("2-image.png"));
        let outside = rig.home.path().canonicalize().unwrap().join("secret.txt");
        std::fs::write(&outside, b"secret").unwrap();
        #[cfg(unix)]
        let link = {
            let link = rig.cached("3-link.pdf");
            std::fs::remove_file(&link).unwrap();
            std::os::unix::fs::symlink(&outside, &link).unwrap();
            link
        };
        let file = |path: &Path| {
            format!(
                "[Attached document: {} (application/pdf, 4 bytes)]",
                path.display()
            )
        };

        // Owned and readable: exactly what was recorded.
        let whole = format!("Compare\n{}\n@image:{}", file(&doc), image.display());
        rig.seed(&sid, "telegram", &[("user", &whole), ("assistant", "ok")]);
        assert_eq!(rig.send("A", "u1", "/retry").await, turn(&whole));

        // Outside the chat media cache, behind a link, or gone.
        let gone = doc.with_file_name("9-gone.pdf");
        #[cfg(unix)]
        let lost_paths = [&outside, &link, &gone];
        #[cfg(not(unix))]
        let lost_paths = [&outside, &gone];
        for lost in lost_paths {
            let text = format!("Read\n{}\n{}", file(lost), file(&doc));
            rig.seed(&sid, "telegram", &[("user", &text), ("assistant", "ok")]);
            assert_eq!(
                rig.send("A", "u1", "/retry").await,
                Ok(Some(Effect::Turn {
                    prompt: format!(
                        "Read\n[Attached document: no longer available]\n{}",
                        file(&doc)
                    ),
                    notice: Some(MEDIA_LOST.to_owned()),
                    model: None,
                }))
            );
        }

        // Nothing but attachments that are gone: there is nothing to ask.
        let caption = hermes_agent::agent::DEFAULT_IMAGE_CAPTION;
        for text in [
            file(&gone),
            format!("{caption}\n@image:{}", gone.display()),
            format!(
                "[Voice message attached: {} (audio/ogg, 4 bytes). Speech-to-text is not \
                 available, so it was not transcribed.]",
                gone.display()
            ),
        ] {
            rig.seed(&sid, "telegram", &[("user", &text), ("assistant", "ok")]);
            let before = rig.texts(&sid);
            assert_eq!(
                rig.reply("A", "u1", "/retry").await,
                "Cannot retry that message safely: its attachments are no longer available."
            );
            assert_eq!(rig.texts(&sid), before);
        }
    }

    #[tokio::test]
    async fn history_title() {
        let rig = rig();
        let first = rig.sid("A");
        assert_eq!(
            rig.reply("A", "u1", "/title").await,
            format!("📌 Session: `{first}`\nNo title set. Usage: `/title My Session Name`")
        );
        assert!(!rig.db().exists(), "reading creates no store");

        // A title queued for a session without a first turn is shown, and
        // a new one replaces it for good.
        let sid = rig.mailbox.rotate(&key("A"), &first, Some("Queued"));
        let sid = sid.unwrap().unwrap().as_str().to_owned();
        assert_eq!(
            rig.reply("A", "u1", "/title").await,
            format!("📌 Session: `{sid}`\nTitle: **Queued**")
        );
        assert_eq!(
            rig.reply("A", "u1", "/title  My\u{202e}   trip \u{0}")
                .await,
            "✏️ Session title set: **My trip**"
        );
        assert_eq!(rig.title(&sid).as_deref(), Some("My trip"));
        assert_eq!(rig.mailbox.pending_title(&key("A"), &sid).unwrap(), None);
        assert_eq!(
            rig.reply("A", "u1", "/title").await,
            format!("📌 Session: `{sid}`\nTitle: **My trip**")
        );
        // The session exists now, so it can be left and resumed.
        rig.mailbox.route(&key("A"), true).unwrap();
        assert_eq!(
            rig.reply("A", "u1", "/resume My trip").await,
            "↻ Resumed session **My trip**. Conversation restored."
        );

        rig.talked("B");
        for (text, refusal) in [
            ("/title My trip", "⚠️ Title 'My trip' is already in use"),
            (
                "/title \u{200b}\u{0}",
                "⚠️ Title is empty after cleanup. Please use printable characters.",
            ),
        ] {
            assert_eq!(rig.reply("B", "u1", text).await, refusal);
        }
        assert_eq!(
            rig.reply("B", "u1", &format!("/title {}", "x".repeat(101)))
                .await,
            "⚠️ Title too long (101 chars, max 100)"
        );
        assert_eq!(rig.title(&rig.sid("B")), None);
        // Giving a session the name it has is not a clash.
        rig.reply("A", "u1", "/title My trip").await;
    }

    #[tokio::test]
    async fn history_resume_needs_a_stored_session() {
        let rig = rig();
        let first = rig.sid("A");
        assert!(
            rig.reply("A", "u1", "/resume")
                .await
                .starts_with("No sessions found in this chat.")
        );
        assert_eq!(rig.reply("A", "u1", "/resume x").await, unknown("x"));
        // Owned, but nothing was ever said in it.
        let sid = rig.mailbox.route(&key("A"), true).unwrap();
        rig.seed(sid.as_str(), "telegram", &TWO_TURNS);
        assert_eq!(
            rig.reply("A", "u1", &format!("/resume {first}")).await,
            unknown(&first)
        );
        let listing = rig.reply("A", "u1", "/resume").await;
        assert!(!listing.contains(&first), "{listing}");
        assert!(listing.contains("(current)"), "{listing}");
        assert_eq!(rig.sid("A"), sid.as_str());
        // What is echoed is bounded and free of control characters.
        let reply = rig
            .reply(
                "A",
                "u1",
                &format!("/resume a\u{202e}b\n{}", "x".repeat(500)),
            )
            .await;
        assert!(reply.starts_with("No session found matching '**ab xxx"));
        assert!(reply.chars().count() < 250, "{reply}");
    }

    #[tokio::test]
    async fn history_refused_while_running() {
        let rig = rig();
        let old = rig.talked("A");
        let sid = rig.mailbox.route(&key("A"), true).unwrap();
        let sid = sid.as_str().to_owned();
        rig.seed(&sid, "telegram", &TWO_TURNS);
        let (lease, turn) = rig.running("A").await;
        for (name, args) in [
            ("undo", ""),
            ("retry", ""),
            ("branch", " x"),
            ("title", " x"),
            ("resume", &format!(" {old}")),
        ] {
            assert_eq!(
                rig.reply("A", "u1", &format!("/{name}{args}")).await,
                format!(
                    "⏳ Agent is running — `/{name}` can't run mid-turn. Wait for the current \
                     response or `/stop` first."
                )
            );
        }
        assert!(!turn.cancel.is_cancelled(), "the turn is left alone");
        assert_eq!(rig.sid("A"), sid);
        assert_eq!(rig.texts(&sid).len(), 4);
        assert_eq!(rig.title(&sid), None);

        rig.live
            .complete(&rig.mailbox, &lease, &turn, busy::Outcome::Done, NOW as f64)
            .await
            .unwrap();
        rig.reply("A", "u1", &format!("/resume {old}")).await;
        assert_eq!(rig.sid("A"), old);
    }

    #[tokio::test]
    async fn history_refused_from_a_stale_session() {
        let rig = rig();
        let old = rig.talked("A");
        let sid = rig.mailbox.route(&key("A"), true).unwrap();
        let sid = sid.as_str().to_owned();
        rig.seed(&sid, "telegram", &TWO_TURNS);
        for text in [
            "/undo".to_owned(),
            "/retry".to_owned(),
            "/branch x".to_owned(),
            "/title x".to_owned(),
            format!("/resume {sid}"),
        ] {
            for confirmed in [false, true] {
                let stale = Moment {
                    sid: Some(old.clone()),
                    confirmed,
                    ..Moment::default()
                };
                assert_eq!(
                    rig.send_at("A", "u1", &text, stale).await,
                    Ok(Some(Effect::Reply(MOVED.to_owned()))),
                    "{text}"
                );
            }
        }
        assert_eq!(rig.sid("A"), sid);
        for session in [&old, &sid] {
            assert_eq!(rig.texts(session).len(), 4);
            assert_eq!(rig.title(session), None);
        }
    }

    #[tokio::test]
    async fn history_store_failure_keeps_the_route() {
        let rig = rig();
        let old = rig.talked("A");
        let sid = rig.mailbox.route(&key("A"), true).unwrap();
        let sid = sid.as_str().to_owned();
        std::fs::write(
            rig.db(),
            b"this is not a database, only some text".repeat(40),
        )
        .unwrap();
        for text in [
            "/undo".to_owned(),
            "/retry".to_owned(),
            "/branch x".to_owned(),
            "/title x".to_owned(),
            "/resume".to_owned(),
            format!("/resume {old}"),
        ] {
            let result = rig.send("A", "u1", &text).await;
            assert!(result.is_err(), "{text}: {result:?}");
            assert_eq!(rig.sid("A"), sid, "{text}");
        }
    }

    /// Another chat's turn holds the profile's store: the wait ends in an
    /// error and nothing has changed.
    #[tokio::test]
    async fn history_locked_store_keeps_the_route() {
        let rig = rig();
        let sid = rig.talked("A");
        let turn = StoreHolder::open_own_db(&rig.db()).unwrap();
        let confirmed = Moment {
            confirmed: true,
            ..Moment::default()
        };
        let (undo, retry, branch, title) = tokio::join!(
            rig.send_at("A", "u1", "/undo", confirmed),
            rig.send("A", "u1", "/retry"),
            rig.send("A", "u1", "/branch x"),
            rig.send("A", "u1", "/title x"),
        );
        for result in [undo, retry, branch, title] {
            assert!(result.is_err(), "{result:?}");
        }
        assert_eq!(rig.sid("A"), sid);
        assert_eq!(rig.texts(&sid).len(), 4);
        assert_eq!(rig.title(&sid), None);
        drop(turn);
        rig.reply("A", "u1", "/title x").await;
        assert_eq!(rig.title(&sid).as_deref(), Some("x"));
    }

    /// The chat moves on while a command waits for the store: it must not
    /// act on what it saw before the wait.
    #[tokio::test]
    async fn history_looks_again_after_the_wait() {
        const WAIT: std::time::Duration = std::time::Duration::from_millis(300);
        let confirmed = || Moment {
            confirmed: true,
            ..Moment::default()
        };

        // The route moves.
        let moved = rig();
        let sid = moved.talked("A");
        let other = StoreHolder::open_own_db(&moved.db()).unwrap();
        let (undo, retry, branch, title, ()) = tokio::join!(
            moved.send_at("A", "u1", "/undo", confirmed()),
            moved.send("A", "u1", "/retry"),
            moved.send("A", "u1", "/branch x"),
            moved.send("A", "u1", "/title x"),
            async {
                tokio::time::sleep(WAIT).await;
                moved.mailbox.route(&key("A"), true).unwrap();
                drop(other);
            },
        );
        for result in [undo, retry, branch, title] {
            assert_eq!(result, Ok(Some(Effect::Reply(MOVED.to_owned()))));
        }
        assert_eq!(moved.texts(&sid).len(), 4);
        assert_eq!(moved.title(&sid), None);

        // A turn starts. The confirmation is kept for after it.
        let busy = rig();
        let sid = busy.talked("A");
        busy.asks("A", "u1", "/undo").await;
        let other = StoreHolder::open_own_db(&busy.db()).unwrap();
        let (reply, _turn) = tokio::join!(busy.reply("A", "u1", "/approve"), async {
            tokio::time::sleep(WAIT).await;
            let turn = busy.running("A").await;
            drop(other);
            turn
        });
        assert!(reply.starts_with("⏳ Agent is running"), "{reply}");
        assert_eq!(busy.texts(&sid).len(), 4);
        // The turn gave the chat a new generation, so the late answer is
        // recognised and refused rather than lost.
        let reply = busy.reply("A", "u1", "/approve").await;
        assert_eq!(reply, EXPIRED);
        assert_eq!(busy.texts(&sid).len(), 4);
    }

    #[tokio::test]
    async fn history_leaves_other_commands_alone() {
        let rig = rig();
        for text in ["/new", "/model", "/status", "/approve", "/cancel"] {
            assert_eq!(rig.send("A", "u1", text).await, Ok(None), "{text}");
        }
        // A question of another module is not answered here.
        rig.requests
            .ask_slash(crate::messaging::approvals::SlashConfirmation {
                at: crate::messaging::approvals::Snapshot {
                    k: key("A"),
                    sid: rig.sid("A"),
                    generation: 0,
                    actor: "u1".to_owned(),
                },
                command: parse("/new").unwrap(),
                asked: NOW,
            });
        assert_eq!(rig.send("A", "u1", "/approve").await, Ok(None));
    }
}
