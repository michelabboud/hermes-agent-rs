//! Chat media: inbound preparation and outbound extraction.
//!
//! **Inbound.** [`prepare`] runs only after the event was admitted. It
//! downloads the event's files through the adapter's bounded
//! `download` verb (at most [`MAX_FILES`] files, each at most
//! [`MAX_FILE_BYTES`], and [`MAX_EVENT_BYTES`] in total, counting the
//! larger of the declared and the received size), checks each file's
//! content signature against the kind it claims, and caches it in a
//! private per-turn directory `home/cache/messaging/<random>` (mode
//! 0700) under a generated basename (mode 0600, created exclusively).
//! The provider's filename and MIME type never name anything on disk.
//! Verified images are returned for the runner to attach directly; other
//! files become a typed reference in the prompt. Voice and audio (plan
//! 07 S15) go to the [`Speech`] integration when one is supplied: a
//! nonblank transcript is quoted before the caption over the owned
//! cache path, and every other outcome — no integration, a blank or
//! failed transcription, an over-cap, unverifiable or undownloaded
//! clip — keeps the media marker behind the fixed
//! "[voice message could not be transcribed automatically]" note, with
//! the saved-at path clause only while a verified cache file remains.
//! A repeated remote audio id reuses its staged file, transcript and
//! note. Failures are labelled in fixed words, never with the
//! provider's error text.
//!
//! **Outbound.** [`extract`] finds `MEDIA:<path>` tags and the message-
//! wide `[[audio_as_voice]]` and `[[as_document]]` directives outside
//! fenced or inline code, block quotes and JSON string values, so
//! examples and stored tool output are never delivered. A tag is honoured
//! only when its path is, byte for byte, one of this turn's trusted
//! artifacts (the tool-result list or this turn's inbound cache) and the
//! file passes [`read_artifact`]: inside the verified profile cache, no
//! link in any component, not sensitive, a regular file whose identity
//! did not change between lookup and open, and at most
//! [`MAX_FILE_BYTES`]. The bytes are read from the verified handle, so a
//! model-supplied path or URL is never forwarded to an adapter. Anything
//! else is replaced by [`UNAVAILABLE`]; no failure names a path.

use std::collections::HashSet;
use std::ffi::OsStr;
use std::io::Read as _;
use std::path::{Component, Path, PathBuf};

use async_trait::async_trait;
use hermes_gateway::{FileKind, MediaMessage, MediaSource, PlatformAdapter, RemoteFile};

use crate::dashboard_api_files::{ConfinedFileError, read_confined_file};
use crate::delivery::Part;

/// Largest single file accepted in either direction (the Telegram cloud
/// Bot API download ceiling).
pub const MAX_FILE_BYTES: usize = 20 * 1024 * 1024;

/// Most files downloaded for one inbound event, and most attachments
/// delivered for one reply.
pub const MAX_FILES: usize = 10;

/// Aggregate download budget for one inbound event.
pub const MAX_EVENT_BYTES: usize = 20 * 1024 * 1024;

/// The only words a refused outbound attachment produces.
pub const UNAVAILABLE: &str = "Attachment unavailable.";

/// The only file name an exported conversation is delivered under.
pub const TRANSCRIPT_FILE_NAME: &str = "conversation.md";

/// Profile cache directory, relative to the profile home.
const CACHE_DIR: &str = "cache";

/// Inbound chat media directory, relative to the profile cache.
const MESSAGING_DIR: &str = "messaging";

/// Random bytes in a per-turn directory name (hex encoded).
const TURN_NAME_BYTES: usize = 16;

/// Kernel entropy source for per-turn directory names.
const ENTROPY_SOURCE: &str = "/dev/urandom";

/// Longest outbound basename preserved as the delivered file name.
const MAX_SAFE_BASENAME: usize = 128;

/// Delivered file name stem when an artifact's own name is not safe.
const FALLBACK_STEM: &str = "attachment";

const VOICE_DIRECTIVE: &str = "[[audio_as_voice]]";
const DOCUMENT_DIRECTIVE: &str = "[[as_document]]";
const MEDIA_TAG: &str = "MEDIA:";

/// Credential-store basenames never delivered (lowercase), mirroring
/// the dashboard file browser's refusal list.
const SENSITIVE_BASENAMES: &[&str] = &[
    "auth.json",
    "auth.lock",
    "credentials",
    "credentials.db",
    "config.yaml",
    "state.db",
    "cron.db",
    "messaging.db",
    ".anthropic_oauth.json",
    "google_token.json",
    "google_client_secret.json",
    "google_oauth.json",
    "webhook_subscriptions.json",
    "vault.key",
    "vault.json.enc",
    ".netrc",
    ".npmrc",
    ".git-credentials",
    ".envrc",
];

/// Path components (lowercase) whose subtree is credential material.
const SENSITIVE_DIR_PARTS: &[&str] = &[".ssh", ".aws", ".gnupg", "mcp-tokens"];

/// Speech-to-text for an inbound voice or audio file.
///
/// Implementations receive a file inside this turn's private cache and
/// return the transcript. Their error text is never shown to the user
/// or the model.
#[async_trait]
pub trait Speech: Send + Sync {
    /// Transcribe the audio file at `path`.
    async fn transcribe(&self, path: &Path) -> Result<String, String>;
}

/// The fixed note for an audio clip that produced no transcript while
/// no verified cache file remains (plan 07 S15): the saved-at path
/// clause is omitted because there is no path to name.
const VOICE_FAILURE_NOTE: &str = "[voice message could not be transcribed automatically]";

/// [`prepare_with`] without a speech integration: voice and audio are
/// cached and labelled with the untranscribed-audio note.
pub async fn prepare(
    home: &Path,
    e: &hermes_gateway::Event,
    a: &dyn PlatformAdapter,
) -> Result<(String, Vec<PathBuf>), String> {
    prepare_with(home, e, a, None).await
}

/// Download, verify and cache the files of an admitted event `e`, and
/// build the turn's prompt.
///
/// Returns the prompt and the verified image paths to attach. Call this
/// only after admission: it spends provider bandwidth and disk. A file
/// that is too large, cannot be downloaded or does not match its claimed
/// kind is skipped and labelled in the prompt; an error is returned only
/// when the private cache itself cannot be used, and never names a path.
pub async fn prepare_with(
    home: &Path,
    e: &hermes_gateway::Event,
    a: &dyn PlatformAdapter,
    speech: Option<&dyn Speech>,
) -> Result<(String, Vec<PathBuf>), String> {
    if e.files.is_empty() {
        return Ok((e.msg.text.clone(), Vec::new()));
    }
    let mut turn: Option<PathBuf> = None;
    let mut notes: Vec<String> = Vec::new();
    let mut voice_blocks: Vec<String> = Vec::new();
    let mut seen_audio: HashSet<String> = HashSet::new();
    let mut images: Vec<PathBuf> = Vec::new();
    let mut budget = MAX_EVENT_BYTES;

    for (index, file) in e.files.iter().take(MAX_FILES).enumerate() {
        let label = kind_label(file.kind);
        let audio = matches!(file.kind, FileKind::Voice | FileKind::Audio);
        // Plan 07 S15: a repeated remote audio id reuses the staged
        // file, its memoized transcript and its one prompt block; it
        // is never downloaded or transcribed again.
        if audio && !seen_audio.insert(file.id.clone()) {
            continue;
        }
        let declared = file
            .size
            .map(|size| usize::try_from(size).unwrap_or(usize::MAX));
        let cap = MAX_FILE_BYTES.min(budget);
        if cap == 0 || declared.is_some_and(|size| size > cap) {
            if audio {
                voice_blocks.push(VOICE_FAILURE_NOTE.to_owned());
            } else {
                notes.push(format!(
                    "[{label} was too large and was not downloaded.]",
                    label = capitalized(label)
                ));
            }
            continue;
        }
        let Ok(download) = a.download(file, cap).await else {
            if audio {
                voice_blocks.push(VOICE_FAILURE_NOTE.to_owned());
            } else {
                notes.push(format!(
                    "[{label} could not be downloaded.]",
                    label = capitalized(label)
                ));
            }
            continue;
        };
        let bytes = download.bytes;
        if bytes.len() > cap {
            if audio {
                voice_blocks.push(VOICE_FAILURE_NOTE.to_owned());
            } else {
                notes.push(format!(
                    "[{label} was too large and was not downloaded.]",
                    label = capitalized(label)
                ));
            }
            continue;
        }
        budget = budget.saturating_sub(declared.unwrap_or(0).max(bytes.len()));
        let Some(sig) = verify(file, &bytes) else {
            if audio {
                voice_blocks.push(VOICE_FAILURE_NOTE.to_owned());
            } else {
                notes.push(format!(
                    "[{label} could not be verified and was not saved.]",
                    label = capitalized(label)
                ));
            }
            continue;
        };
        let dir = match &turn {
            Some(dir) => dir.clone(),
            None => {
                let home = home.to_path_buf();
                let dir = blocking(move || create_turn_dir(&home)).await?;
                turn = Some(dir.clone());
                dir
            }
        };
        let size = bytes.len();
        let path = dir.join(format!("{}-{}.{}", index + 1, sig.class.stem(), sig.ext));
        {
            let path = path.clone();
            blocking(move || write_private(&path, &bytes)).await?;
        }
        match sig.class {
            Class::Image => images.push(path),
            Class::Audio => voice_blocks.push(audio_block(&path, speech).await),
            Class::Video => notes.push(format!(
                "[Attached video: {} ({}, {size} bytes)]",
                path.display(),
                sig.mime
            )),
            Class::Document => notes.push(format!(
                "[Attached document: {} ({}, {size} bytes)]",
                path.display(),
                sig.mime
            )),
        }
    }
    if e.files.len() > MAX_FILES {
        notes.push(format!(
            "[{} more attachments were not downloaded: at most {MAX_FILES} are accepted per message.]",
            e.files.len() - MAX_FILES
        ));
    }

    let caption = if !e.msg.text.trim().is_empty() {
        e.msg.text.clone()
    } else if images.is_empty() {
        String::new()
    } else {
        hermes_agent::agent::DEFAULT_IMAGE_CAPTION.to_owned()
    };
    // Plan 07 S15: each voice block (quoted transcript over its owned
    // cache path, or the failure note) precedes the caption once,
    // separated by a blank line; the remaining notes follow as before.
    let mut prompt = String::new();
    for block in &voice_blocks {
        if !prompt.is_empty() {
            prompt.push('\n');
        }
        prompt.push_str(block);
    }
    if !caption.is_empty() {
        if !prompt.is_empty() {
            prompt.push_str("\n\n");
        }
        prompt.push_str(&caption);
    }
    for note in notes {
        if !prompt.is_empty() {
            prompt.push('\n');
        }
        prompt.push_str(&note);
    }
    Ok((prompt, images))
}

/// The prompt block for one cached voice or audio file (plan 07 S15).
///
/// A nonblank transcript is quoted as user content over the owned
/// cache path — never redispatched as a command. Every other outcome
/// (no speech integration, a blank transcript, a provider failure)
/// keeps the media marker behind the fixed failure note with its
/// saved-at clause, because the verified audio remains cached. The
/// speech seam's error text is never shown.
async fn audio_block(path: &Path, speech: Option<&dyn Speech>) -> String {
    let transcript = match speech {
        Some(speech) => speech.transcribe(path).await,
        None => Err(String::new()),
    };
    match transcript {
        Ok(transcript) if !transcript.trim().is_empty() => {
            format!(
                "\"{}\"\n[User sent audio: {}]",
                transcript.trim(),
                path.display()
            )
        }
        _ => format!(
            "[voice message could not be transcribed automatically; the audio is saved at {}]",
            path.display()
        ),
    }
}

/// Recognise outbound media in a model reply.
///
/// `home` is the profile home whose `cache` directory is the only place
/// an attachment may come from; `artifacts` are this turn's trusted file
/// paths (tool results and the inbound cache). Returns the reply text
/// with honoured tags and directives removed, and one byte-carrying
/// part per distinct attachment, in order: [`Part::Document`] when
/// `[[as_document]]` is present, otherwise [`Part::Media`] with the
/// voice flag set only for audio under `[[audio_as_voice]]`. A refused
/// tag becomes an [`UNAVAILABLE`] line. Errors only when the reply has
/// tags and the profile cache exists but is not a plain directory, and
/// never name a path.
pub fn extract(
    home: &Path,
    text: &str,
    artifacts: &[PathBuf],
) -> Result<(String, Vec<Part>), String> {
    let scan = Scan::new(text);
    if scan.tags.is_empty() && !scan.voice && !scan.document {
        return Ok((text.to_owned(), Vec::new()));
    }
    let cache = if scan.tags.is_empty() {
        None
    } else {
        verified_cache(home)?
    };

    let mut parts: Vec<Part> = Vec::new();
    let mut refused = 0usize;
    let mut seen: Vec<&str> = Vec::new();
    for tag in &scan.tags {
        if seen.contains(&tag.path.as_str()) {
            continue;
        }
        seen.push(&tag.path);
        let trusted = artifacts
            .iter()
            .find(|artifact| artifact.as_os_str() == OsStr::new(&tag.path));
        let file = match (&cache, trusted) {
            (Some(cache), Some(artifact)) if parts.len() < MAX_FILES => {
                read_artifact(cache, artifact).ok()
            }
            _ => None,
        };
        let Some((bytes, file_name, audio)) = file else {
            refused += 1;
            continue;
        };
        let msg = MediaMessage {
            chat_id: String::new(),
            source: MediaSource::Bytes(bytes),
            caption: None,
            file_name: Some(file_name),
            reply_to: None,
        };
        parts.push(if scan.document {
            Part::Document(msg)
        } else {
            Part::Media(msg, scan.voice && audio)
        });
    }

    let mut out = collapse_blank_lines(&scan.without_directives());
    for _ in 0..refused {
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(UNAVAILABLE);
    }
    Ok((out, parts))
}

/// An exported conversation as a document for `chat`, to be sent as
/// [`Part::Document`].
///
/// It carries the UTF-8 bytes of `markdown` themselves, so nothing is
/// written to disk and no path is involved, and its name is always
/// [`TRANSCRIPT_FILE_NAME`]. `None` when it is larger than
/// [`MAX_FILE_BYTES`].
pub fn transcript(chat: &str, markdown: String) -> Option<MediaMessage> {
    (markdown.len() <= MAX_FILE_BYTES).then(|| MediaMessage {
        chat_id: chat.to_owned(),
        source: MediaSource::Bytes(markdown.into_bytes()),
        caption: None,
        file_name: Some(TRANSCRIPT_FILE_NAME.to_owned()),
        reply_to: None,
    })
}

/// One `MEDIA:` tag found outside protected text.
struct Tag {
    /// Byte span of the whole tag in the scanned text.
    span: (usize, usize),
    /// The normalised path the tag names.
    path: String,
}

/// The directives and tags of one reply, located outside code, block
/// quotes and JSON string values.
struct Scan<'a> {
    text: &'a str,
    tags: Vec<Tag>,
    voice: bool,
    document: bool,
    /// Byte spans of the directives outside protected text.
    spans: Vec<(usize, usize)>,
}

impl<'a> Scan<'a> {
    fn new(text: &'a str) -> Self {
        let protected = protected_mask(text);
        let open = |at: usize| !protected[at];
        let mut spans = Vec::new();
        let mut voice = false;
        let mut document = false;
        for (directive, flag) in [
            (VOICE_DIRECTIVE, &mut voice),
            (DOCUMENT_DIRECTIVE, &mut document),
        ] {
            for (at, _) in text.match_indices(directive) {
                if open(at) {
                    *flag = true;
                    spans.push((at, at + directive.len()));
                }
            }
        }
        let mut tags = Vec::new();
        let mut from = 0;
        while let Some(found) = find_ascii_ci(&text[from..], MEDIA_TAG) {
            let at = from + found;
            from = at + MEDIA_TAG.len();
            if !open(at) {
                continue;
            }
            if let Some((end, path)) = tag_path(text, from) {
                tags.push(Tag {
                    span: (at, end),
                    path,
                });
                from = end;
            }
        }
        Self {
            text,
            tags,
            voice,
            document,
            spans,
        }
    }

    /// The text with every honoured tag and directive deleted.
    fn without_directives(&self) -> String {
        let mut spans = self.spans.clone();
        spans.extend(self.tags.iter().map(|tag| tag.span));
        spans.sort_unstable();
        let mut out = String::with_capacity(self.text.len());
        let mut cursor = 0;
        for (start, end) in spans {
            if start > cursor {
                out.push_str(&self.text[cursor..start]);
            }
            cursor = cursor.max(end);
        }
        out.push_str(&self.text[cursor.min(self.text.len())..]);
        out
    }
}

/// The path after a `MEDIA:` keyword ending at byte `from`, and the end
/// of the tag. Quoted paths (`"…"` or `'…'`) may hold spaces; a bare path
/// runs to the next whitespace, without trailing punctuation.
fn tag_path(text: &str, from: usize) -> Option<(usize, String)> {
    let rest = &text[from..];
    let skipped = rest.len() - rest.trim_start_matches([' ', '\t']).len();
    let start = from + skipped;
    let body = &text[start..];
    let first = body.chars().next()?;
    if first == '"' || first == '\'' {
        let inner = &body[1..];
        let line = inner.split('\n').next().unwrap_or("");
        let close = line.find(first)?;
        let path = line[..close].trim();
        if path.is_empty() {
            return None;
        }
        return Some((start + 1 + close + 1, path.to_owned()));
    }
    let token_len = body.find(char::is_whitespace).unwrap_or(body.len());
    let token = &body[..token_len];
    let path = token.trim_end_matches(['`', '"', '\'', ',', '.', ';', ':', ')', '}', ']']);
    if path.is_empty() {
        return None;
    }
    Some((start + token_len, path.to_owned()))
}

/// ASCII case-insensitive search for `needle` in `hay`.
fn find_ascii_ci(hay: &str, needle: &str) -> Option<usize> {
    let (hay, needle) = (hay.as_bytes(), needle.as_bytes());
    if needle.len() > hay.len() {
        return None;
    }
    (0..=hay.len() - needle.len()).find(|&i| hay[i..i + needle.len()].eq_ignore_ascii_case(needle))
}

/// Per-byte flag: `true` inside a fenced code block, inline code, a
/// block-quote line, or a JSON string value that holds a `MEDIA:` tag.
fn protected_mask(text: &str) -> Vec<bool> {
    let bytes = text.as_bytes();
    let mut mask = vec![false; bytes.len() + 1];
    let mut fenced = false;
    let mut line_start = 0;
    while line_start < bytes.len() {
        let line_end = text[line_start..]
            .find('\n')
            .map_or(bytes.len(), |i| line_start + i);
        let line = &text[line_start..line_end];
        let trimmed = line.trim_start();
        let indent = line.len() - trimmed.len();
        let fence = indent <= 3 && (trimmed.starts_with("```") || trimmed.starts_with("~~~"));
        if fenced || fence || trimmed.starts_with('>') {
            mask[line_start..line_end].fill(true);
            if fence {
                fenced = !fenced;
            }
        } else {
            protect_inline_code(line, line_start, &mut mask);
        }
        line_start = line_end + 1;
    }
    protect_json_strings(text, &mut mask);
    mask
}

/// Protect `` `…` `` spans within one unfenced line.
fn protect_inline_code(line: &str, offset: usize, mask: &mut [bool]) {
    let mut from = 0;
    while let Some(open) = line[from..].find('`') {
        let open = from + open;
        let Some(close) = line[open + 1..].find('`') else {
            break;
        };
        let close = open + 1 + close;
        mask[offset + open..=offset + close].fill(true);
        from = close + 1;
    }
}

/// Protect the bodies of JSON string values (a quote after `:`, `,`,
/// `{` or `[`) that contain a `MEDIA:` tag: stored tool output, not a
/// directive.
fn protect_json_strings(text: &str, mask: &mut [bool]) {
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] != b'"' || mask[i] {
            i += 1;
            continue;
        }
        let before = text[..i].trim_end().as_bytes().last().copied();
        if !matches!(before, Some(b':' | b',' | b'{' | b'[')) {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        let mut closed = None;
        while j < bytes.len() {
            match bytes[j] {
                b'\\' => j += 2,
                b'\n' => break,
                b'"' => {
                    closed = Some(j);
                    break;
                }
                _ => j += 1,
            }
        }
        let Some(close) = closed else {
            i += 1;
            continue;
        };
        if find_ascii_ci(&text[i + 1..close], MEDIA_TAG).is_some() {
            mask[i + 1..close].fill(true);
        }
        i = close + 1;
    }
}

/// Collapse runs of three or more newlines to two and trim the ends.
fn collapse_blank_lines(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut newlines = 0;
    for ch in text.chars() {
        if ch == '\n' {
            newlines += 1;
            if newlines > 2 {
                continue;
            }
        } else {
            newlines = 0;
        }
        out.push(ch);
    }
    out.trim().to_owned()
}

/// The canonical profile cache, `None` when it does not exist yet (so
/// nothing in it can be trusted), or an error when it is a link or not
/// a directory.
fn verified_cache(home: &Path) -> Result<Option<PathBuf>, String> {
    let home = match home.canonicalize() {
        Ok(home) => home,
        Err(_) => return Err("the profile home is unavailable".to_owned()),
    };
    let cache = home.join(CACHE_DIR);
    match std::fs::symlink_metadata(&cache) {
        Ok(meta) if meta.file_type().is_dir() => Ok(Some(cache)),
        Ok(_) => Err("the profile cache is not a plain directory".to_owned()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(_) => Err("the profile cache is unavailable".to_owned()),
    }
}

/// Why an artifact was refused. Never shown; every refusal reads as
/// [`UNAVAILABLE`].
#[derive(Debug)]
enum Refusal {
    NotCanonical,
    OutsideCache,
    Sensitive,
    NotRegular,
    Changed,
    TooLarge,
    Io,
}

/// Read one trusted artifact from under `cache`, returning its bytes,
/// the delivered file name and whether its content is audio.
///
/// The path must already be canonical (no link, `.` or `..` in any
/// component), lie strictly under `cache`, and not be sensitive. It is
/// read through descriptor-pinned ancestors without following links,
/// bounded to [`MAX_FILE_BYTES`] on the opened handle, and must still be
/// the same unmodified regular file afterwards.
fn read_artifact(cache: &Path, artifact: &Path) -> Result<(Vec<u8>, String, bool), Refusal> {
    if !artifact.is_absolute()
        || artifact
            .components()
            .any(|c| matches!(c, Component::ParentDir | Component::CurDir))
    {
        return Err(Refusal::NotCanonical);
    }
    let canonical = artifact.canonicalize().map_err(|_| Refusal::Io)?;
    if canonical.as_os_str() != artifact.as_os_str() {
        return Err(Refusal::NotCanonical);
    }
    let relative = artifact
        .strip_prefix(cache)
        .map_err(|_| Refusal::OutsideCache)?;
    if relative.as_os_str().is_empty() {
        return Err(Refusal::OutsideCache);
    }
    if is_sensitive(relative) {
        return Err(Refusal::Sensitive);
    }
    let seen = std::fs::symlink_metadata(artifact).map_err(|_| Refusal::Io)?;
    if !seen.file_type().is_file() {
        return Err(Refusal::NotRegular);
    }
    if seen.len() > MAX_FILE_BYTES as u64 {
        return Err(Refusal::TooLarge);
    }
    // Every ancestor is pinned by descriptor and opened without following
    // a link, so a directory swapped after the checks above cannot
    // redirect the read; the leaf must be a regular file and the read is
    // bounded on the opened handle.
    let bytes =
        read_confined_file(cache, artifact, MAX_FILE_BYTES as u64).map_err(
            |error| match error {
                ConfinedFileError::TooLarge => Refusal::TooLarge,
                ConfinedFileError::Unavailable => Refusal::NotRegular,
                ConfinedFileError::Missing | ConfinedFileError::Io(_) => Refusal::Io,
            },
        )?;
    let after = std::fs::symlink_metadata(artifact).map_err(|_| Refusal::Io)?;
    if !same_file(&seen, &after) || bytes.len() as u64 != after.len() {
        return Err(Refusal::Changed);
    }
    let audio = sniff(&bytes).is_some_and(|sig| sig.class == Class::Audio);
    let ext = artifact.extension().and_then(OsStr::to_str);
    let name = artifact
        .file_name()
        .and_then(OsStr::to_str)
        .filter(|name| safe_basename(name))
        .map(str::to_owned)
        .unwrap_or_else(|| fallback_name(ext));
    Ok((bytes, name, audio))
}

/// Whether a path relative to the cache names credential material.
fn is_sensitive(relative: &Path) -> bool {
    let name_sensitive = relative
        .file_name()
        .and_then(OsStr::to_str)
        .is_some_and(|name| {
            let lowered = name.to_lowercase();
            lowered == ".env"
                || lowered.starts_with(".env.")
                || lowered.starts_with("auth.json.")
                || lowered.starts_with("config.yaml.")
                || SENSITIVE_BASENAMES.contains(&lowered.as_str())
        });
    name_sensitive
        || relative.components().any(|c| match c {
            Component::Normal(part) => {
                SENSITIVE_DIR_PARTS.contains(&part.to_string_lossy().to_lowercase().as_str())
            }
            _ => false,
        })
}

/// A basename safe to show as the delivered file name.
fn safe_basename(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= MAX_SAFE_BASENAME
        && !name.starts_with('.')
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_'))
}

/// `attachment` plus the artifact's extension when that is plain.
fn fallback_name(ext: Option<&str>) -> String {
    match ext {
        Some(ext)
            if !ext.is_empty()
                && ext.len() <= 8
                && ext.chars().all(|c| c.is_ascii_alphanumeric()) =>
        {
            format!("{FALLBACK_STEM}.{}", ext.to_ascii_lowercase())
        }
        _ => FALLBACK_STEM.to_owned(),
    }
}

/// Whether two lookups of one path saw the same, unmodified file.
#[cfg(unix)]
fn same_file(before: &std::fs::Metadata, after: &std::fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt as _;
    before.dev() == after.dev()
        && before.ino() == after.ino()
        && before.len() == after.len()
        && before.mtime() == after.mtime()
        && before.mtime_nsec() == after.mtime_nsec()
}

/// Without inode identity the lookups cannot be compared: refuse.
#[cfg(not(unix))]
fn same_file(_before: &std::fs::Metadata, _after: &std::fs::Metadata) -> bool {
    false
}

/// Create `home/cache/messaging/<random>` (0700), refusing links on the
/// way and an existing directory at the end.
fn create_turn_dir(home: &Path) -> Result<PathBuf, String> {
    let home = home
        .canonicalize()
        .map_err(|_| "the profile home is unavailable".to_owned())?;
    let cache = ensure_plain_dir(&home.join(CACHE_DIR))?;
    let messaging = ensure_plain_dir(&cache.join(MESSAGING_DIR))?;
    let name: String = random_bytes(TURN_NAME_BYTES)?
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let dir = messaging.join(name);
    private_dir_builder()
        .create(&dir)
        .map_err(|_| "could not create a private media directory for this turn".to_owned())?;
    Ok(dir)
}

/// `path` as an existing plain directory, created private when missing.
fn ensure_plain_dir(path: &Path) -> Result<PathBuf, String> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_dir() => return Ok(path.to_path_buf()),
        Ok(_) => return Err("the chat media cache is not a plain directory".to_owned()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(_) => return Err("the chat media cache is unavailable".to_owned()),
    }
    match private_dir_builder().create(path) {
        Ok(()) => Ok(path.to_path_buf()),
        // Lost a creation race: accept only a plain directory.
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
            match std::fs::symlink_metadata(path) {
                Ok(meta) if meta.file_type().is_dir() => Ok(path.to_path_buf()),
                _ => Err("the chat media cache is not a plain directory".to_owned()),
            }
        }
        Err(_) => Err("could not create the chat media cache".to_owned()),
    }
}

fn private_dir_builder() -> std::fs::DirBuilder {
    let mut builder = std::fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt as _;
        builder.mode(0o700);
    }
    builder
}

/// Create `path` exclusively (0600, never through a link) and write
/// `bytes` to it.
fn write_private(path: &Path, bytes: &[u8]) -> Result<(), String> {
    use std::io::Write as _;
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC);
    }
    let mut file = options
        .open(path)
        .map_err(|_| "could not cache an attachment".to_owned())?;
    file.write_all(bytes)
        .and_then(|()| file.flush())
        .map_err(|_| "could not cache an attachment".to_owned())
}

/// `n` bytes from the kernel's entropy source. Fails closed: a turn
/// directory name is never predictable.
fn random_bytes(n: usize) -> Result<Vec<u8>, String> {
    let mut buf = vec![0u8; n];
    std::fs::File::open(ENTROPY_SOURCE)
        .and_then(|mut source| source.read_exact(&mut buf))
        .map_err(|_| "no entropy source for a private media directory".to_owned())?;
    Ok(buf)
}

/// Run blocking filesystem work off the async executor.
async fn blocking<T: Send + 'static>(
    f: impl FnOnce() -> Result<T, String> + Send + 'static,
) -> Result<T, String> {
    tokio::task::spawn_blocking(f)
        .await
        .map_err(|_| "chat media work was interrupted".to_owned())?
}

/// Content class of a verified file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Class {
    Image,
    Audio,
    Video,
    Document,
}

impl Class {
    /// Stem of the generated basename.
    fn stem(self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::Audio => "audio",
            Self::Video => "video",
            Self::Document => "document",
        }
    }
}

/// A recognised content signature.
#[derive(Debug, Clone, Copy)]
struct Sig {
    class: Class,
    ext: &'static str,
    mime: &'static str,
}

const fn sig(class: Class, ext: &'static str, mime: &'static str) -> Sig {
    Sig { class, ext, mime }
}

/// The verified signature of `bytes` for a file claiming `file.kind`,
/// or `None` when the content is not what the kind promises. A document
/// may hold anything; unknown content is kept as text or opaque bytes.
fn verify(file: &RemoteFile, bytes: &[u8]) -> Option<Sig> {
    if bytes.is_empty() {
        return None;
    }
    let sniffed = sniff(bytes);
    match file.kind {
        FileKind::Image => sniffed.filter(|s| s.class == Class::Image),
        FileKind::Voice | FileKind::Audio => sniffed.filter(|s| s.class == Class::Audio),
        FileKind::Video => sniffed.filter(|s| s.class == Class::Video),
        FileKind::Document => Some(sniffed.unwrap_or_else(|| {
            if std::str::from_utf8(bytes).is_ok() {
                sig(Class::Document, "txt", "text/plain")
            } else {
                sig(Class::Document, "bin", "application/octet-stream")
            }
        })),
    }
}

/// Recognise a content signature from leading bytes.
fn sniff(b: &[u8]) -> Option<Sig> {
    let at = |offset: usize, magic: &[u8]| b.get(offset..offset + magic.len()) == Some(magic);
    Some(if at(0, b"\x89PNG\r\n\x1a\n") {
        sig(Class::Image, "png", "image/png")
    } else if at(0, b"\xff\xd8\xff") {
        sig(Class::Image, "jpg", "image/jpeg")
    } else if at(0, b"GIF87a") || at(0, b"GIF89a") {
        sig(Class::Image, "gif", "image/gif")
    } else if at(0, b"RIFF") && at(8, b"WEBP") {
        sig(Class::Image, "webp", "image/webp")
    } else if at(0, b"RIFF") && at(8, b"WAVE") {
        sig(Class::Audio, "wav", "audio/wav")
    } else if at(0, b"OggS") {
        sig(Class::Audio, "ogg", "audio/ogg")
    } else if at(0, b"fLaC") {
        sig(Class::Audio, "flac", "audio/flac")
    } else if at(0, b"ID3") || at(0, b"\xff\xfb") || at(0, b"\xff\xf3") || at(0, b"\xff\xf2") {
        sig(Class::Audio, "mp3", "audio/mpeg")
    } else if at(0, b"\xff\xf1") || at(0, b"\xff\xf9") {
        sig(Class::Audio, "aac", "audio/aac")
    } else if at(4, b"ftyp") {
        if at(8, b"M4A ") || at(8, b"M4B ") {
            sig(Class::Audio, "m4a", "audio/mp4")
        } else if at(8, b"qt  ") {
            sig(Class::Video, "mov", "video/quicktime")
        } else {
            sig(Class::Video, "mp4", "video/mp4")
        }
    } else if at(0, b"\x1a\x45\xdf\xa3") {
        let head = &b[..b.len().min(64)];
        if head.windows(4).any(|w| w == b"webm") {
            sig(Class::Video, "webm", "video/webm")
        } else {
            sig(Class::Video, "mkv", "video/x-matroska")
        }
    } else if at(0, b"%PDF-") {
        sig(Class::Document, "pdf", "application/pdf")
    } else if at(0, b"PK\x03\x04") {
        sig(Class::Document, "zip", "application/zip")
    } else {
        return None;
    })
}

/// Lowercase noun for a file kind, used in prompt labels.
fn kind_label(kind: FileKind) -> &'static str {
    match kind {
        FileKind::Image => "an image",
        FileKind::Voice => "a voice message",
        FileKind::Audio => "an audio file",
        FileKind::Video => "a video",
        FileKind::Document => "a document",
    }
}

fn capitalized(label: &str) -> String {
    let mut chars = label.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().chain(chars).collect(),
        None => String::new(),
    }
}

#[cfg(all(test, unix))]
mod tests {
    use std::collections::HashMap;
    use std::os::unix::fs::PermissionsExt as _;
    use std::sync::Mutex;

    use async_trait::async_trait;
    use hermes_gateway::{
        AdapterError, Download, Event, FileKind, InboundMessage, Kind, MediaSource,
        OutboundMessage, PlatformAdapter, ReceiptId, RemoteFile, Route,
    };

    use super::*;
    use crate::delivery::Part;

    const PNG: &[u8] = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR fixture";
    const OGG: &[u8] = b"OggS\0\x02 voice fixture";
    const PDF: &[u8] = b"%PDF-1.7 fixture";

    #[test]
    fn transcript_attachment_is_named_bytes_with_a_cap() {
        let document = transcript("A", "# Grüße\n".to_owned()).expect("small enough");
        assert_eq!(document.chat_id, "A");
        assert_eq!(document.file_name.as_deref(), Some("conversation.md"));
        let MediaSource::Bytes(bytes) = document.source else {
            panic!("a path was sent");
        };
        assert_eq!(bytes, "# Grüße\n".as_bytes());

        assert!(transcript("A", "x".repeat(MAX_FILE_BYTES)).is_some());
        assert!(transcript("A", "x".repeat(MAX_FILE_BYTES + 1)).is_none());
    }

    /// Adapter that serves fixture bytes by file id and records every
    /// download it was asked for, with the cap it was given.
    struct Files {
        bytes: HashMap<String, Vec<u8>>,
        asked: Mutex<Vec<(String, usize)>>,
    }

    impl Files {
        fn new(files: &[(&str, &[u8])]) -> Self {
            Self {
                bytes: files
                    .iter()
                    .map(|(id, b)| ((*id).to_owned(), b.to_vec()))
                    .collect(),
                asked: Mutex::new(Vec::new()),
            }
        }

        fn asked(&self) -> Vec<(String, usize)> {
            self.asked.lock().unwrap().clone()
        }
    }

    #[async_trait]
    impl PlatformAdapter for Files {
        fn platform(&self) -> &str {
            "telegram"
        }
        async fn send(&self, _msg: &OutboundMessage) -> Result<ReceiptId, AdapterError> {
            Err(AdapterError::unsupported("telegram", "send"))
        }
        async fn next_inbound(&self) -> Option<InboundMessage> {
            None
        }
        async fn download(&self, file: &RemoteFile, max: usize) -> Result<Download, AdapterError> {
            self.asked.lock().unwrap().push((file.id.clone(), max));
            match self.bytes.get(&file.id) {
                Some(bytes) => Ok(Download {
                    bytes: bytes.clone(),
                    mime: file.mime.clone().unwrap_or_default(),
                }),
                None => Err(AdapterError::Platform {
                    platform: "telegram".to_owned(),
                    message: "HTTP 404 at /srv/provider/secret/path".to_owned(),
                }),
            }
        }
    }

    struct Transcriber;

    #[async_trait]
    impl Speech for Transcriber {
        async fn transcribe(&self, path: &Path) -> Result<String, String> {
            let bytes = std::fs::read(path).map_err(|e| e.to_string())?;
            assert!(bytes.starts_with(b"OggS"), "speech gets the cached file");
            Ok("call me back".to_owned())
        }
    }

    fn file(id: &str, kind: FileKind, name: Option<&str>, size: usize) -> RemoteFile {
        RemoteFile {
            id: id.to_owned(),
            kind,
            name: name.map(str::to_owned),
            mime: None,
            size: Some(size as u64),
        }
    }

    fn event(text: &str, files: Vec<RemoteFile>) -> Event {
        Event {
            msg: InboundMessage {
                platform: "telegram".to_owned(),
                chat_id: "-8".to_owned(),
                user_id: "42".to_owned(),
                text: text.to_owned(),
                message_id: Some("m1".to_owned()),
                timestamp: 1.0,
            },
            route: Route {
                chat: "-8".to_owned(),
                kind: Kind::Dm,
                thread: None,
                scope: None,
            },
            event_id: "e1".to_owned(),
            files,
            addressed: true,
            callback: None,
            bot: false,
        }
    }

    fn mode(path: &Path) -> u32 {
        std::fs::metadata(path).unwrap().permissions().mode() & 0o777
    }

    #[tokio::test]
    async fn media_input() {
        let home = tempfile::tempdir().unwrap();
        let adapter = Files::new(&[("p", PNG), ("d", PDF), ("v", OGG), ("fake", b"MZ exe")]);
        let hostile = "../../.ssh/authorized_keys; rm -rf ~.png";

        // One image with a caption and a hostile provider filename.
        let e = event(
            "what is this?",
            vec![file("p", FileKind::Image, Some(hostile), PNG.len())],
        );
        let (prompt, images) = prepare(home.path(), &e, &adapter).await.unwrap();
        assert_eq!(images.len(), 1);
        let image = &images[0];
        let cache = home.path().canonicalize().unwrap().join("cache/messaging");
        assert_eq!(image.parent().unwrap().parent().unwrap(), cache);
        let name = image.file_name().unwrap().to_str().unwrap();
        assert!(name.ends_with(".png"), "{name}");
        assert!(
            !name.contains("authorized") && !name.contains(".."),
            "{name}"
        );
        assert_eq!(std::fs::read(image).unwrap(), PNG);
        assert_eq!(mode(image), 0o600);
        assert_eq!(mode(image.parent().unwrap()), 0o700);
        assert!(prompt.starts_with("what is this?"), "{prompt}");
        assert!(!prompt.contains("authorized"), "{prompt}");
        assert_eq!(adapter.asked(), vec![("p".to_owned(), MAX_FILE_BYTES)]);

        // A bare image gets the default question; every turn gets its
        // own directory.
        let e = event("  ", vec![file("p", FileKind::Image, None, PNG.len())]);
        let (prompt, again) = prepare(home.path(), &e, &adapter).await.unwrap();
        assert_eq!(prompt, "What do you see in this image?");
        assert_ne!(again[0].parent(), image.parent());

        // A document is referenced by type; speech-less voice is labelled
        // honestly; bytes that are not the image they claim are dropped.
        let e = event(
            "",
            vec![
                file("d", FileKind::Document, Some("../../report.exe"), PDF.len()),
                file("v", FileKind::Voice, None, OGG.len()),
                file("fake", FileKind::Image, Some("cat.png"), 6),
            ],
        );
        let (prompt, images) = prepare(home.path(), &e, &adapter).await.unwrap();
        assert!(images.is_empty(), "{images:?}");
        assert!(prompt.contains("[Attached document: "), "{prompt}");
        assert!(prompt.contains("application/pdf"), "{prompt}");
        assert!(!prompt.contains("report.exe"), "{prompt}");
        assert!(
            prompt.contains("[voice message could not be transcribed automatically; "),
            "{prompt}"
        );
        assert!(prompt.contains("could not be verified"), "{prompt}");
        let pdf = prompt
            .split("[Attached document: ")
            .nth(1)
            .and_then(|rest| rest.split(' ').next())
            .unwrap();
        assert!(pdf.ends_with(".pdf"), "{pdf}");
        assert_eq!(std::fs::read(pdf).unwrap(), PDF);

        // With speech, voice becomes a quoted transcript over its
        // owned cache path (plan 07 S15).
        let e = event("", vec![file("v", FileKind::Voice, None, OGG.len())]);
        let (prompt, _) = prepare_with(home.path(), &e, &adapter, Some(&Transcriber))
            .await
            .unwrap();
        assert!(
            prompt.contains("\"call me back\"\n[User sent audio: "),
            "{prompt}"
        );

        // Count and aggregate caps: never more than ten downloads, and a
        // declared size over the remaining budget is never fetched.
        let adapter = Files::new(&[("p", PNG)]);
        let many: Vec<RemoteFile> = (0..12)
            .map(|_| file("p", FileKind::Image, None, PNG.len()))
            .collect();
        let (prompt, images) = prepare(home.path(), &event("", many), &adapter)
            .await
            .unwrap();
        assert_eq!(images.len(), MAX_FILES);
        assert_eq!(adapter.asked().len(), MAX_FILES);
        assert!(prompt.contains("2 more attachments"), "{prompt}");

        let adapter = Files::new(&[("p", PNG)]);
        let big = 15 * 1024 * 1024;
        let e = event(
            "two",
            vec![
                file("p", FileKind::Image, None, big),
                file("p", FileKind::Image, None, big),
                file("p", FileKind::Image, None, MAX_FILE_BYTES + 1),
            ],
        );
        let (prompt, images) = prepare(home.path(), &e, &adapter).await.unwrap();
        assert_eq!(images.len(), 1);
        assert_eq!(
            adapter.asked().len(),
            1,
            "over-budget files are not fetched"
        );
        assert!(prompt.contains("too large"), "{prompt}");

        // A failed download is labelled without the provider's detail.
        let e = event("x", vec![file("missing", FileKind::Image, None, 10)]);
        let (prompt, images) = prepare(home.path(), &e, &Files::new(&[])).await.unwrap();
        assert!(images.is_empty());
        assert!(!prompt.contains("/srv/provider"), "{prompt}");
        assert!(prompt.contains("could not be downloaded"), "{prompt}");

        // A message without files creates nothing.
        let empty = tempfile::tempdir().unwrap();
        let (prompt, images) = prepare(empty.path(), &event("hi", vec![]), &Files::new(&[]))
            .await
            .unwrap();
        assert_eq!((prompt.as_str(), images.len()), ("hi", 0));
        assert!(!empty.path().join("cache").exists());
    }

    /// A profile home with three generated artifacts in its cache.
    struct Artifacts {
        home: tempfile::TempDir,
        png: PathBuf,
        ogg: PathBuf,
        pdf: PathBuf,
    }

    fn artifacts() -> Artifacts {
        let home = tempfile::tempdir().unwrap();
        let dir = home.path().canonicalize().unwrap().join("cache/generated");
        std::fs::create_dir_all(&dir).unwrap();
        let write = |name: &str, bytes: &[u8]| {
            let path = dir.join(name);
            std::fs::write(&path, bytes).unwrap();
            path
        };
        Artifacts {
            png: write("chart.png", PNG),
            ogg: write("reply.ogg", OGG),
            pdf: write("report.pdf", PDF),
            home,
        }
    }

    fn media(part: &Part) -> (&'static str, Vec<u8>, Option<String>) {
        match part {
            Part::Media(msg, voice) => match &msg.source {
                MediaSource::Bytes(b) => (
                    if *voice { "voice" } else { "media" },
                    b.clone(),
                    msg.file_name.clone(),
                ),
                _ => panic!("media must carry bytes"),
            },
            Part::Document(msg) => match &msg.source {
                MediaSource::Bytes(b) => ("document", b.clone(), msg.file_name.clone()),
                _ => panic!("documents must carry bytes"),
            },
            _ => panic!("not a media part"),
        }
    }

    #[test]
    fn media_directives() {
        let a = artifacts();
        let all = [a.png.clone(), a.ogg.clone(), a.pdf.clone()];
        let (png, ogg, pdf) = (a.png.display(), a.ogg.display(), a.pdf.display());

        // Duplicates collapse in order; code, quotes and JSON strings are
        // examples, not directives, and stay in the text untouched.
        let text = format!(
            "Here it is.\nMEDIA:{png}\nAgain: MEDIA:{png}\n```\nMEDIA:{ogg}\n```\n\
             Inline `MEDIA:{ogg}` too.\n> MEDIA:{pdf}\n{{\"result\": \"MEDIA:{pdf}\"}}"
        );
        let (out, parts) = extract(a.home.path(), &text, &all).unwrap();
        assert_eq!(parts.len(), 1, "{out}");
        assert_eq!(
            media(&parts[0]),
            ("media", PNG.to_vec(), Some("chart.png".to_owned()))
        );
        assert!(out.starts_with("Here it is."), "{out}");
        assert!(!out.contains(&format!("\nMEDIA:{png}")), "{out}");
        assert!(out.contains(&format!("```\nMEDIA:{ogg}\n```")), "{out}");
        assert!(out.contains(&format!("> MEDIA:{pdf}")), "{out}");
        assert!(out.contains(&format!("\"MEDIA:{pdf}\"")), "{out}");

        // Voice applies to audio only, never to the image beside it.
        let text = format!("[[audio_as_voice]]\nMEDIA:{png} MEDIA:{ogg}");
        let (out, parts) = extract(a.home.path(), &text, &all).unwrap();
        let kinds: Vec<_> = parts.iter().map(|p| media(p).0).collect();
        assert_eq!(kinds, ["media", "voice"]);
        assert_eq!(media(&parts[1]).1, OGG);
        assert!(!out.contains("[[audio_as_voice]]"), "{out}");
        assert!(out.trim().is_empty(), "{out:?}");

        // A forced document wins over photo and voice routing.
        let text = format!("[[as_document]] [[audio_as_voice]] MEDIA:\"{png}\" MEDIA:{ogg}");
        let (out, parts) = extract(a.home.path(), &text, &all).unwrap();
        let kinds: Vec<_> = parts.iter().map(|p| media(p).0).collect();
        assert_eq!(kinds, ["document", "document"]);
        assert_eq!(media(&parts[0]).2.as_deref(), Some("chart.png"));
        assert!(out.trim().is_empty(), "{out:?}");

        // A directive shown as an example is not obeyed.
        let text = format!("Use `[[as_document]]` like so. MEDIA:{png}");
        let (out, parts) = extract(a.home.path(), &text, &all).unwrap();
        assert_eq!(media(&parts[0]).0, "media");
        assert!(out.contains("`[[as_document]]`"), "{out}");

        // Plain text passes through untouched; a bare directive is only
        // removed, even where the cache could not be verified.
        let (out, parts) = extract(a.home.path(), "no media here", &all).unwrap();
        assert_eq!((out.as_str(), parts.len()), ("no media here", 0));
        let nowhere = tempfile::tempdir().unwrap();
        std::fs::write(nowhere.path().join("cache"), b"not a directory").unwrap();
        let (out, parts) = extract(nowhere.path(), "[[as_document]] done", &all).unwrap();
        assert_eq!((out.as_str(), parts.len()), ("done", 0));
    }

    #[test]
    fn media_escape() {
        let a = artifacts();
        let home = a.home.path().canonicalize().unwrap();
        let cache = home.join("cache");
        let outside = home.join("secret.png");
        std::fs::write(&outside, PNG).unwrap();

        let traversal = cache.join("generated/../../secret.png");
        let link = cache.join("generated/link.png");
        std::os::unix::fs::symlink(&outside, &link).unwrap();
        let other_turn = cache.join("messaging/other-turn");
        std::fs::create_dir_all(&other_turn).unwrap();
        let unrelated = other_turn.join("1-image.png");
        std::fs::write(&unrelated, PNG).unwrap();
        let foreign_dir = tempfile::tempdir().unwrap();
        let foreign = foreign_dir.path().join("generated.png");
        std::fs::write(&foreign, PNG).unwrap();
        let env = cache.join("generated/.env");
        std::fs::write(&env, b"KEY=1").unwrap();
        let fifo = cache.join("generated/pipe.png");
        let c_fifo = std::ffi::CString::new(fifo.as_os_str().as_encoded_bytes()).unwrap();
        // SAFETY: c_fifo is a valid NUL-terminated path owned for the call.
        assert_eq!(unsafe { libc::mkfifo(c_fifo.as_ptr(), 0o600) }, 0);
        let huge = cache.join("generated/huge.png");
        let handle = std::fs::File::create(&huge).unwrap();
        handle.set_len(MAX_FILE_BYTES as u64 + 1).unwrap();
        drop(handle);

        let trusted = vec![
            traversal.clone(),
            link.clone(),
            foreign.clone(),
            env.clone(),
            fifo.clone(),
            huge.clone(),
        ];
        for target in [
            traversal.display().to_string(),
            link.display().to_string(),
            unrelated.display().to_string(),
            foreign.display().to_string(),
            env.display().to_string(),
            fifo.display().to_string(),
            huge.display().to_string(),
            "https://example.com/cat.png".to_owned(),
            outside.display().to_string(),
        ] {
            let text = format!("Done. MEDIA:{target}");
            let (out, parts) = extract(a.home.path(), &text, &trusted).unwrap();
            assert!(parts.is_empty(), "{target} must be refused");
            assert_eq!(out, format!("Done.\n{UNAVAILABLE}"), "{target}");
            assert!(!out.contains(home.to_str().unwrap()), "{out}");
        }

        // A cache root that is itself a link is not a verified cache.
        let linked = tempfile::tempdir().unwrap();
        std::os::unix::fs::symlink(&cache, linked.path().join("cache")).unwrap();
        let text = format!("MEDIA:{}", a.png.display());
        let Err(err) = extract(linked.path(), &text, std::slice::from_ref(&a.png)) else {
            panic!("a linked cache root must be refused");
        };
        assert!(!err.contains(linked.path().to_str().unwrap()), "{err}");
    }
}
